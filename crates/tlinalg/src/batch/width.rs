//! Fast evaluation of `threadteam`'s single-section width rule (`sections = 1`).
//!
//! `threadteam::Exec::width_for` scans `k = 2..=budget`, which makes every `Auto` batch decision
//! linear in the token's budget (`tlinalg-rs#140`). Every built-in `DispatchCosts` row in
//! `threadteam` is piecewise linear over a small, fixed set of measured anchors and extrapolates
//! linearly (`floor(ns_last * k / w_last)`) above its largest anchor `w_last`.
//!
//! This module discovers the host-default rows once from `DispatchCosts::host_default()` (so it
//! never duplicates `threadteam`'s cost tables), verifies in O(1) `dispatch_cost` probes that the
//! caller's token matches one of them, and evaluates the exact same objective
//! `D(k) + est_ns / k` (with `est_ns >= 3 * D(k)`, ties to the smaller width) via closed-form
//! convex minimisation around `sqrt(est_ns / slope)` on each linear piece (with an outward
//! truncation-slack walk bounded by `O(sqrt(budget / slope))`, a handful of steps at realistic
//! budgets).
//!
//! `threadteam::Exec` exposes `dispatch_cost(width)` but not its underlying `DispatchCosts` or
//! `min_cost(kind)`. To reject custom `DispatchCosts` (including curves that match at host anchor
//! endpoints while dipping or bending at interior widths) without scanning `2..=budget`,
//! [`HostRow::matches_with`] probes every prefix width `2..=w_last` when `w_last <= 8` (17 of the
//! 18 built-in `(HostClass, DispatchKind)` rows, proving `min_{2 <= k <= w_last} D(k) == min_ns`),
//! probes `2..=8` plus every segment midpoint and endpoint when `w_last > 8` (`x86_64-avx2` team),
//! and probes `w_last + 1`, the tail midpoint, and `budget` when `budget > w_last`. Any mismatch
//! falls back to `token.width_for`. Because `Exec` does not expose `DispatchCosts` directly, an
//! adversarial custom table engineered to agree at every probed width and differ solely at an
//! unprobed width in `(w_last, budget)` (or an unprobed non-midpoint width inside a `>2`-wide
//! segment on `w_last > 8` rows) would still match the probe set.

use core::num::NonZeroUsize;
use core::time::Duration;
#[cfg(test)]
use std::cell::Cell;
use std::sync::OnceLock;

use threadteam::{DispatchCosts, DispatchKind};

use super::LANE_SECTIONS;

/// Per-call probe counters recorded under `#[cfg(test)]` so unit tests can assert deterministically
/// that the `Auto` width decision performs O(1) dispatch-cost probes and O(1) candidate width
/// evaluations, independent of the token's budget.
#[cfg(test)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct ProbeCounts {
    /// Number of `dispatch_cost` probes performed (or `budget - 1` per O(budget) fallback).
    pub(super) dispatch_probes: usize,
    /// Number of candidate widths examined inside `HostRow::width_for` (or `budget - 1` per
    /// O(budget) fallback).
    pub(super) width_evals: usize,
    /// Number of times the O(budget) `token.width_for` fallback path ran.
    pub(super) fallbacks: usize,
}

#[cfg(test)]
thread_local! {
    static PROBES: Cell<ProbeCounts> = const {
        Cell::new(ProbeCounts {
            dispatch_probes: 0,
            width_evals: 0,
            fallbacks: 0,
        })
    };
}

#[cfg(test)]
#[inline]
fn record_dispatch_probe() {
    PROBES.with(|c| {
        let mut v = c.get();
        v.dispatch_probes += 1;
        c.set(v);
    });
}

#[cfg(test)]
#[inline]
fn record_width_eval() {
    PROBES.with(|c| {
        let mut v = c.get();
        v.width_evals += 1;
        c.set(v);
    });
}

#[cfg(test)]
#[inline]
fn record_fallback(budget: usize) {
    let scanned = budget.saturating_sub(1);
    PROBES.with(|c| {
        let mut v = c.get();
        v.fallbacks += 1;
        v.dispatch_probes += scanned;
        v.width_evals += scanned;
        c.set(v);
    });
}

/// Runs `f` and returns its result together with the probe counts recorded on this thread.
#[cfg(test)]
pub(super) fn measure_probes<R>(f: impl FnOnce() -> R) -> (R, ProbeCounts) {
    PROBES.with(|c| c.set(ProbeCounts::default()));
    let result = f();
    let counts = PROBES.with(Cell::get);
    (result, counts)
}

/// Width 2, used as the first non-trivial probe width.
const TWO: NonZeroUsize = match NonZeroUsize::new(2) {
    Some(w) => w,
    None => unreachable!(),
};

/// Upper bound probed once at startup when locating the last anchor of a host-default row.
/// Every built-in `threadteam` row has its last anchor at width <= 64.
const MAX_ANCHOR_PROBE: usize = 128;

/// Extra widths beyond `MAX_ANCHOR_PROBE` checked once at startup to verify the linear tail.
const TAIL_VERIFY_WIDTHS: &[usize] = &[192, 256, 512, 1024, 4096];

/// One maximal piecewise-linear segment `[a, b]` inside a row's anchor prefix.
#[derive(Clone, Debug)]
struct Segment {
    a: usize,
    b: usize,
    da: u64,
    db: u64,
}

/// Cached piecewise-linear description of one `DispatchKind` row of `DispatchCosts`.
#[derive(Clone, Debug)]
pub(super) struct HostRow {
    w_last: usize,
    ns_last: u64,
    /// `prefix_ns[k]` is `D(k)` in nanoseconds for `2 <= k <= w_last`.
    prefix_ns: Vec<u64>,
    /// `prefix_min[k]` is `min_{2 <= j <= k} D(j)` for `2 <= k <= w_last`.
    prefix_min: Vec<u64>,
    segments: Vec<Segment>,
    /// Strictly increasing `(width, expected_ns)` probe points in `3..=w_last` checked by
    /// [`Self::matches_with`]. Covers every width in `3..=w_last` when `w_last <= 8`, and every
    /// segment endpoint plus interior midpoint (and every width in `3..=8`) when `w_last > 8`.
    probe_widths: Vec<(NonZeroUsize, u64)>,
    min_ns: u64,
    linear_tail: bool,
}

struct HostRows {
    team: HostRow,
    in_pool: HostRow,
    outside: HostRow,
}

fn host_rows() -> &'static HostRows {
    static ROWS: OnceLock<HostRows> = OnceLock::new();
    ROWS.get_or_init(|| {
        let costs = DispatchCosts::host_default();
        HostRows {
            team: HostRow::from_costs(&costs, DispatchKind::Team),
            in_pool: HostRow::from_costs(&costs, DispatchKind::InPool),
            outside: HostRow::from_costs(&costs, DispatchKind::Outside),
        }
    })
}

/// Converts a nanosecond estimate in `f64` to a `Duration` identically to `tcontract_exec`'s
/// `ns_duration`.
#[inline]
fn ns_duration(ns: f64) -> Duration {
    if ns.is_nan() || ns <= 0.0 {
        Duration::ZERO
    } else if ns >= 1e18 {
        Duration::from_secs(u64::MAX / 4)
    } else {
        Duration::from_secs_f64(ns * 1e-9)
    }
}

/// Saturating `Duration` -> integer nanoseconds, identical to `threadteam`'s `to_ns`.
#[inline]
fn duration_to_ns(d: Duration) -> u64 {
    let n = d.as_nanos();
    if n > u64::MAX as u128 {
        u64::MAX
    } else {
        n as u64
    }
}

/// Exact integer linear extrapolation `floor(ns_last * k / w_last)`, saturating at `u64::MAX`,
/// matching `threadteam::WidthCosts::ns_at` above its last anchor.
#[inline]
fn extrapolate(w_last: usize, ns_last: u64, k: usize) -> u64 {
    if let Some(p) = ns_last.checked_mul(k as u64) {
        return p / (w_last as u64);
    }
    let v = u128::from(ns_last) * (k as u128) / (w_last as u128);
    if v > u64::MAX as u128 {
        u64::MAX
    } else {
        v as u64
    }
}

/// Exact truncating linear interpolation between `(w0, c0)` and `(w1, c1)`, matching
/// `threadteam`'s `interpolate`.
fn interpolate(c0: u64, c1: u64, w0: usize, w1: usize, w: usize) -> u64 {
    let (c0, c1) = (i128::from(c0), i128::from(c1));
    let v = c0 + (c1 - c0) * (w - w0) as i128 / (w1 - w0) as i128;
    if v < 0 {
        0
    } else {
        v as u64
    }
}

impl HostRow {
    /// Inspects `costs.cost(kind, _)` once to recover its anchor prefix, piecewise-linear
    /// segments, and linear extrapolation tail.
    pub(super) fn from_costs(costs: &DispatchCosts, kind: DispatchKind) -> Self {
        let mut sample = vec![0u64; MAX_ANCHOR_PROBE + 1];
        for (k, slot) in sample.iter_mut().enumerate().skip(2) {
            let w = NonZeroUsize::new(k).expect("k >= 2");
            *slot = duration_to_ns(costs.cost(kind, w));
        }

        let mut found = None;
        for cand in 2..=MAX_ANCHOR_PROBE {
            let ns_cand = sample[cand];
            let matches_prefix =
                ((cand + 1)..=MAX_ANCHOR_PROBE).all(|k| extrapolate(cand, ns_cand, k) == sample[k]);
            if !matches_prefix {
                continue;
            }
            let matches_far = TAIL_VERIFY_WIDTHS.iter().all(|&k| {
                let w = NonZeroUsize::new(k).expect("probe width >= 2");
                extrapolate(cand, ns_cand, k) == duration_to_ns(costs.cost(kind, w))
            });
            if matches_far {
                found = Some(cand);
                break;
            }
        }

        let (w_last, linear_tail) = match found {
            Some(w) => (w, true),
            None => (MAX_ANCHOR_PROBE, false),
        };
        let ns_last = sample[w_last];
        let prefix_ns = sample[..=w_last].to_vec();

        let mut prefix_min = vec![u64::MAX; w_last + 1];
        let mut running = u64::MAX;
        for (&d, slot) in prefix_ns[2..=w_last]
            .iter()
            .zip(&mut prefix_min[2..=w_last])
        {
            running = running.min(d);
            *slot = running;
        }

        let mut segments = Vec::new();
        let mut a = 2;
        while a < w_last {
            let mut b = a + 1;
            for cand_b in ((a + 2)..=w_last).rev() {
                let linear = ((a + 1)..cand_b).all(|k| {
                    interpolate(prefix_ns[a], prefix_ns[cand_b], a, cand_b, k) == prefix_ns[k]
                });
                if linear {
                    b = cand_b;
                    break;
                }
            }
            segments.push(Segment {
                a,
                b,
                da: prefix_ns[a],
                db: prefix_ns[b],
            });
            a = b;
        }

        let mut probe_widths = Vec::new();
        if w_last <= 8 {
            for (w, &ns) in prefix_ns.iter().enumerate().skip(3) {
                probe_widths.push((NonZeroUsize::new(w).expect("probe width >= 3"), ns));
            }
        } else {
            for seg in &segments {
                if seg.b - seg.a <= 2 {
                    for (w, &ns) in prefix_ns.iter().enumerate().take(seg.b + 1).skip(seg.a + 1) {
                        probe_widths.push((NonZeroUsize::new(w).expect("probe width >= 3"), ns));
                    }
                } else {
                    let mid = seg.a + (seg.b - seg.a) / 2;
                    probe_widths.push((
                        NonZeroUsize::new(mid).expect("segment midpoint >= 3"),
                        prefix_ns[mid],
                    ));
                    probe_widths.push((
                        NonZeroUsize::new(seg.b).expect("segment endpoint > 2"),
                        seg.db,
                    ));
                }
            }
        }

        let min_ns = if linear_tail {
            debug_assert_eq!(duration_to_ns(costs.min_cost(kind)), running);
            running
        } else {
            duration_to_ns(costs.min_cost(kind)).min(running)
        };
        Self {
            w_last,
            ns_last,
            prefix_ns,
            prefix_min,
            segments,
            probe_widths,
            min_ns,
            linear_tail,
        }
    }

    #[inline]
    fn ns_at(&self, k: usize) -> u64 {
        if k <= self.w_last {
            self.prefix_ns[k]
        } else {
            extrapolate(self.w_last, self.ns_last, k)
        }
    }

    #[inline]
    fn min_ns_within(&self, budget: usize) -> u64 {
        if budget >= self.w_last {
            self.min_ns
        } else {
            self.prefix_min[budget]
        }
    }

    #[cfg(test)]
    pub(super) fn w_last(&self) -> usize {
        self.w_last
    }

    #[cfg(test)]
    pub(super) fn max_probes(&self) -> usize {
        // Width 2 (probed by caller) + precomputed prefix probes + at most 3 tail probes
        // (`w_last + 1`, tail midpoint, `budget`).
        1 + self.probe_widths.len() + 3
    }

    #[cfg(test)]
    pub(super) fn segment_endpoints(&self) -> Vec<usize> {
        self.segments.iter().map(|s| s.b).collect()
    }

    /// Analytic upper bound on the number of candidate width evaluations (`width_evals`) inside
    /// [`Self::width_for`] for a given `budget`.
    ///
    /// On a linear piece of slope `s` with truncation slack `< 1 ns`, `g(k) - g(k*) = s*(k - k*)^2 / k`
    /// exceeds `1` once `|k - k*| > sqrt(hi / s)`, so each outward walk takes at most
    /// `ceil(sqrt(hi / s)) + 1` steps plus one stopping check.
    #[cfg(test)]
    pub(super) fn analytic_max_width_evals(&self, budget: usize) -> usize {
        if budget < 2 {
            return 0;
        }
        let prefix_hi = budget.min(self.w_last);
        // Width 2 is always evaluated once inside `search_prefix`.
        let mut total = 1usize;
        for seg in &self.segments {
            if seg.a >= prefix_hi {
                break;
            }
            let b = seg.b.min(prefix_hi);
            let db = self.prefix_ns[b];
            if db <= seg.da {
                total += 1;
            } else if b - seg.a <= 4 {
                total += b - seg.a;
            } else {
                let slope = (seg.db - seg.da) as f64 / (seg.b - seg.a) as f64;
                let half_walk = (b as f64 / slope).sqrt().ceil() as usize + 1;
                // `k_lo`, `k_hi`, up to `half_walk` steps + 1 stopping check on each side.
                total += (4 + 2 * half_walk).min(b - seg.a + 2);
            }
        }
        if budget > self.w_last {
            if self.ns_last == 0 {
                total += 1;
            } else {
                let slope = self.ns_last as f64 / self.w_last as f64;
                let half_walk = (budget as f64 / slope).sqrt().ceil() as usize + 1;
                total += (4 + 2 * half_walk).min(budget - self.w_last + 2);
            }
        }
        total
    }

    /// Verifies that a cost oracle matches this cached row on `2..=budget` using an O(1)-in-budget
    /// probe set: width 2 (passed as `d2_ns`), every precomputed prefix probe `<= budget` (all
    /// widths `3..=w_last` when `w_last <= 8`, or segment endpoints and interior midpoints when
    /// `w_last > 8`), and — when `budget > w_last` — up to three tail widths (`w_last + 1`, tail
    /// midpoint, and `budget`).
    #[inline]
    pub(super) fn matches_with(
        &self,
        budget: usize,
        d2_ns: u64,
        mut cost: impl FnMut(NonZeroUsize) -> Duration,
    ) -> bool {
        if !self.linear_tail || d2_ns != self.prefix_ns[2] {
            return false;
        }
        if budget <= 2 {
            return true;
        }
        let mut last_probed = 2usize;
        for &(w_nz, expected_ns) in &self.probe_widths {
            let w = w_nz.get();
            if w > budget {
                break;
            }
            #[cfg(test)]
            record_dispatch_probe();
            if duration_to_ns(cost(w_nz)) != expected_ns {
                return false;
            }
            last_probed = w;
        }
        if budget > self.w_last {
            let tail_start = self.w_last + 1;
            let tail_mid = self.w_last + (budget - self.w_last).div_ceil(2);
            for w in [tail_start, tail_mid, budget] {
                if w <= last_probed || w > budget {
                    continue;
                }
                let w_nz = NonZeroUsize::new(w).expect("tail probe width > 2");
                #[cfg(test)]
                record_dispatch_probe();
                if duration_to_ns(cost(w_nz)) != self.ns_at(w) {
                    return false;
                }
                last_probed = w;
            }
        } else if budget > last_probed {
            let mid = last_probed + (budget - last_probed).div_ceil(2);
            for w in [mid, budget] {
                if w <= last_probed || w > budget {
                    continue;
                }
                let w_nz = NonZeroUsize::new(w).expect("prefix probe width > 2");
                #[cfg(test)]
                record_dispatch_probe();
                if duration_to_ns(cost(w_nz)) != self.prefix_ns[w] {
                    return false;
                }
                last_probed = w;
            }
        }
        true
    }

    #[inline]
    fn matches_token(&self, token: &threadteam::Exec<'_>, budget: usize, d2_ns: u64) -> bool {
        self.matches_with(budget, d2_ns, |w| token.dispatch_cost(w))
    }

    /// Whether `width_for` for `sections = 1` returns a width greater than 1.
    ///
    /// For `sections = 1`, any `k >= 2` that pays (`est_ns >= 3 * D(k)`) with `est_ns > 0`
    /// satisfies `D(k) + est_ns / k <= (1/3 + 1/2) * est_ns < est_ns`, so `width_for > 1` iff
    /// `est_ns > 0` and `est_ns >= 3 * min_{2 <= k <= budget} D(k)`.
    #[inline]
    pub(super) fn width_exceeds_one(&self, budget: usize, est_ns: u64) -> bool {
        budget >= 2
            && est_ns > 0
            && u128::from(est_ns) >= 3 * u128::from(self.min_ns_within(budget))
    }

    /// Exact single-section `width_for` on `1..=budget`, matching `threadteam::width_for_by`.
    pub(super) fn width_for(&self, budget: usize, est_ns: u64) -> usize {
        if !self.width_exceeds_one(budget, est_ns) {
            return 1;
        }
        let est = est_ns as f64;
        let mut best = 1usize;
        let mut best_obj = est;

        if budget > self.w_last {
            self.search_tail(budget, est_ns, est, &mut best, &mut best_obj);
        }

        let prefix_hi = budget.min(self.w_last);
        let prefix_lb = self.prefix_min[prefix_hi] as f64 + est / prefix_hi as f64;
        if prefix_lb <= best_obj {
            self.search_prefix(prefix_hi, est_ns, est, &mut best, &mut best_obj);
        }

        best
    }

    /// Evaluates one candidate width `k`. Deliberately compares the `f64` objective
    /// `d_ns as f64 + est / k as f64` (ties to smaller `k`), matching `threadteam::WidthScan::step`
    /// so results stay bit-for-bit identical to `threadteam::width_for_by` even above `2^53` ns.
    #[inline]
    fn consider(k: usize, d_ns: u64, est_ns: u64, est: f64, best: &mut usize, best_obj: &mut f64) {
        #[cfg(test)]
        record_width_eval();
        if u128::from(est_ns) < 3 * u128::from(d_ns) {
            return;
        }
        let obj = d_ns as f64 + est / k as f64;
        if obj < *best_obj || (obj == *best_obj && k < *best) {
            *best = k;
            *best_obj = obj;
        }
    }

    fn search_tail(
        &self,
        budget: usize,
        est_ns: u64,
        est: f64,
        best: &mut usize,
        best_obj: &mut f64,
    ) {
        let lo = self.w_last + 1;
        if self.ns_last == 0 {
            Self::consider(budget, 0, est_ns, est, best, best_obj);
            return;
        }
        let q = est_ns / 3;
        if q < self.ns_last {
            return;
        }
        let num = (u128::from(q) + 1) * (self.w_last as u128) - 1;
        let k_max = num / u128::from(self.ns_last);
        let hi = budget.min(usize::try_from(k_max).unwrap_or(usize::MAX));
        if hi < lo {
            return;
        }

        let slope = self.ns_last as f64 / self.w_last as f64;
        let k_star = (est / slope).sqrt();
        let (k_lo, k_hi) = if !k_star.is_finite() || k_star >= hi as f64 {
            (hi, hi)
        } else if k_star <= lo as f64 {
            (lo, lo)
        } else {
            let fl = (k_star.floor() as usize).clamp(lo, hi);
            let ce = (k_star.ceil() as usize).clamp(lo, hi);
            (fl, ce)
        };

        Self::consider(
            k_lo,
            extrapolate(self.w_last, self.ns_last, k_lo),
            est_ns,
            est,
            best,
            best_obj,
        );
        if k_hi != k_lo {
            Self::consider(
                k_hi,
                extrapolate(self.w_last, self.ns_last, k_hi),
                est_ns,
                est,
                best,
                best_obj,
            );
        }

        // `D(k) = floor(slope * k)` lies in `(slope * k - 1, slope * k]`, so
        // `f(k) > g(k) - 1` where `g(k) = slope * k + est / k` is strictly convex with minimum
        // at `k_star`. Once `g(k) > best_obj + 1 + eps` while walking outward, no further `k`
        // in that direction can beat or tie `best`. Because `g(k) - g(k_star) = slope * (k - k_star)^2 / k`,
        // each walk takes `O(sqrt(hi / slope))` steps (<= 6 per side on built-in rows even at `budget = 4096`).
        let mut k = k_lo;
        while k > lo {
            k -= 1;
            let g = slope * k as f64 + est / k as f64;
            if g > *best_obj + 1.0 + 1e-11 * (*best_obj) {
                #[cfg(test)]
                record_width_eval();
                break;
            }
            Self::consider(
                k,
                extrapolate(self.w_last, self.ns_last, k),
                est_ns,
                est,
                best,
                best_obj,
            );
        }
        let mut k = k_hi;
        while k < hi {
            k += 1;
            let g = slope * k as f64 + est / k as f64;
            if g > *best_obj + 1.0 + 1e-11 * (*best_obj) {
                #[cfg(test)]
                record_width_eval();
                break;
            }
            Self::consider(
                k,
                extrapolate(self.w_last, self.ns_last, k),
                est_ns,
                est,
                best,
                best_obj,
            );
        }
    }

    fn search_prefix(
        &self,
        prefix_hi: usize,
        est_ns: u64,
        est: f64,
        best: &mut usize,
        best_obj: &mut f64,
    ) {
        Self::consider(2, self.prefix_ns[2], est_ns, est, best, best_obj);
        for seg in &self.segments {
            if seg.a >= prefix_hi {
                break;
            }
            let b = seg.b.min(prefix_hi);
            let da = seg.da;
            let db = self.prefix_ns[b];

            let seg_min_d = da.min(db);
            if u128::from(est_ns) < 3 * u128::from(seg_min_d) {
                continue;
            }
            if seg_min_d as f64 + est / b as f64 > *best_obj {
                continue;
            }

            if db <= da {
                Self::consider(b, db, est_ns, est, best, best_obj);
                continue;
            }

            if b - seg.a <= 4 {
                for (k, &d_ns) in self
                    .prefix_ns
                    .iter()
                    .enumerate()
                    .take(b + 1)
                    .skip(seg.a + 1)
                {
                    Self::consider(k, d_ns, est_ns, est, best, best_obj);
                }
                continue;
            }

            let q = est_ns / 3;
            let hi = if q >= db {
                b
            } else if q < da {
                continue;
            } else {
                let num = (u128::from(q - da) + 1) * (seg.b - seg.a) as u128 - 1;
                let dw_max = num / u128::from(seg.db - seg.da);
                let k_max = seg
                    .a
                    .saturating_add(usize::try_from(dw_max).unwrap_or(usize::MAX));
                b.min(k_max)
            };
            let lo = seg.a + 1;
            if hi < lo {
                continue;
            }

            let slope = (seg.db - seg.da) as f64 / (seg.b - seg.a) as f64;
            let k_star = (est / slope).sqrt();
            let (k_lo, k_hi) = if !k_star.is_finite() || k_star >= hi as f64 {
                (hi, hi)
            } else if k_star <= lo as f64 {
                (lo, lo)
            } else {
                let fl = (k_star.floor() as usize).clamp(lo, hi);
                let ce = (k_star.ceil() as usize).clamp(lo, hi);
                (fl, ce)
            };

            Self::consider(k_lo, self.prefix_ns[k_lo], est_ns, est, best, best_obj);
            if k_hi != k_lo {
                Self::consider(k_hi, self.prefix_ns[k_hi], est_ns, est, best, best_obj);
            }
            let mut k = k_lo;
            while k > lo {
                k -= 1;
                let g = seg.da as f64 + slope * (k - seg.a) as f64 + est / k as f64;
                if g > *best_obj + 1.0 + 1e-11 * (*best_obj) {
                    #[cfg(test)]
                    record_width_eval();
                    break;
                }
                Self::consider(k, self.prefix_ns[k], est_ns, est, best, best_obj);
            }
            let mut k = k_hi;
            while k < hi {
                k += 1;
                let g = seg.da as f64 + slope * (k - seg.a) as f64 + est / k as f64;
                if g > *best_obj + 1.0 + 1e-11 * (*best_obj) {
                    #[cfg(test)]
                    record_width_eval();
                    break;
                }
                Self::consider(k, self.prefix_ns[k], est_ns, est, best, best_obj);
            }
        }
    }
}

/// Identifies the cached host-default row matching `token` on [`HostRow::matches_with`]'s O(1)
/// probe set, or `None` when the token's budget is below two or any probed width differs (e.g.,
/// custom `DispatchCosts` or an active multi-node term).
pub(super) fn resolve_host_row(token: &threadteam::Exec<'_>) -> Option<&'static HostRow> {
    let budget = token.budget().get();
    if budget < 2 {
        return None;
    }
    #[cfg(test)]
    record_dispatch_probe();
    let d2 = token.dispatch_cost(TWO);
    if d2 == Duration::MAX {
        return None;
    }
    let d2_ns = duration_to_ns(d2);
    let rows = host_rows();
    if token.carries_team() {
        rows.team
            .matches_token(token, budget, d2_ns)
            .then_some(&rows.team)
    } else if rows.in_pool.matches_token(token, budget, d2_ns) {
        Some(&rows.in_pool)
    } else if rows.outside.matches_token(token, budget, d2_ns) {
        Some(&rows.outside)
    } else {
        None
    }
}

/// Whether the single-section width rule (`sections = 1`) grants a width greater than 1.
#[inline]
pub(super) fn width_exceeds_one(
    row: Option<&HostRow>,
    token: &threadteam::Exec<'_>,
    budget: usize,
    serial_ns: f64,
) -> bool {
    let dur = ns_duration(serial_ns);
    match row {
        Some(row) => row.width_exceeds_one(budget, duration_to_ns(dur)),
        None => {
            #[cfg(test)]
            record_fallback(budget);
            token.width_for(dur, LANE_SECTIONS).get() > 1
        }
    }
}

/// Exact single-section width (`sections = 1`) in `1..=budget`.
#[inline]
pub(super) fn width_for(
    row: Option<&HostRow>,
    token: &threadteam::Exec<'_>,
    budget: usize,
    serial_ns: f64,
) -> usize {
    let dur = ns_duration(serial_ns);
    match row {
        Some(row) => row.width_for(budget, duration_to_ns(dur)),
        None => {
            #[cfg(test)]
            record_fallback(budget);
            token.width_for(dur, LANE_SECTIONS).get()
        }
    }
}
