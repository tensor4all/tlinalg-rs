//! Equivalence and O(1)-in-budget timing tests for `batch::decide` (tlinalg-rs#140).

use core::num::NonZeroUsize;
use core::time::Duration;
use std::hint::black_box;
use std::time::Instant;

use num_complex::{Complex32, Complex64};
use tcontract_exec::batch::{BatchPolicy, BatchQuery, BatchStrategy, WorkModel};
use tcontract_exec::{Exec, Pool};
use threadteam::{width_for_by, DispatchCosts, DispatchKind, HostClass, WidthCosts};

use crate::batch::width::{measure_probes, resolve_host_row, HostRow};
use crate::batch::{decide, item_ns, Route, Work, LANE_SECTIONS};

/// Exact pre-#140 `batch::decide` implementation (calling `Exec::width_for` and
/// `Exec::batch_decision`), kept as the test oracle so the cost-only invariant is directly
/// verified on a grid of budgets, shapes, work models, and token kinds.
fn decide_reference(exec: &Exec<'_>, batch: usize, work: impl Into<Work>) -> Route {
    let work = work.into();
    let team = exec.token_ref().carries_team();
    let auto = matches!(exec.batch_policy().strategy, BatchStrategy::Auto);
    if batch > 1
        && auto
        && exec.width_for(item_ns(exec, work.total) * batch as f64, LANE_SECTIONS) <= 1
    {
        return Route {
            lanes: 1,
            slots: 1,
            team,
        };
    }
    let decision =
        exec.batch_decision(&BatchQuery::new(batch, work.total).with_item_parallel(team));
    let lanes = decision.lanes.clamp(1, batch.max(1));
    let payback_width = if auto && team && work.payback_share < 1.0 {
        exec.width_for(
            item_ns(exec, work.total * work.payback_share),
            LANE_SECTIONS,
        )
        .max(1)
    } else {
        usize::MAX
    };
    let slots = if lanes > 1 && auto {
        exec.budget()
            .div_ceil(lanes)
            .min(payback_width)
            .saturating_mul(lanes)
    } else {
        lanes
            * if team {
                decision.item_threads.max(1).min(payback_width)
            } else {
                1
            }
    };
    Route { lanes, slots, team }
}

/// Checks `HostRow::width_for` and `HostRow::width_exceeds_one` against `threadteam::width_for_by`
/// for every built-in `HostClass` and `DispatchKind`, plus synthetic edge-case cost curves, over a
/// dense grid of budgets and nanosecond estimates (including exact thresholds and tie boundaries).
#[test]
fn host_row_matches_width_for_by_across_all_host_classes_and_budgets() {
    let us = Duration::from_micros;
    let ns = Duration::from_nanos;
    let synthetic_rows: Vec<(&str, DispatchCosts)> = vec![
        (
            "flat-zero",
            DispatchCosts::new(
                WidthCosts::flat(Duration::ZERO),
                WidthCosts::flat(Duration::ZERO),
                WidthCosts::flat(Duration::ZERO),
            ),
        ),
        (
            "non-monotone-custom",
            DispatchCosts::new(
                WidthCosts::from_anchors(&[(2, us(10)), (6, us(2)), (16, us(1)), (32, us(5))])
                    .unwrap(),
                WidthCosts::from_anchors(&[(4, us(8)), (12, us(3)), (24, us(6))]).unwrap(),
                WidthCosts::from_anchors(&[(2, ns(3)), (10, ns(5))]).unwrap(),
            ),
        ),
        (
            "wide-anchors",
            DispatchCosts::new(
                WidthCosts::from_anchors(&[(2, us(1)), (12, us(3)), (48, us(5)), (96, us(9))])
                    .unwrap(),
                WidthCosts::flat(us(7)),
                WidthCosts::new([us(20), us(15), us(12)]),
            ),
        ),
    ];

    let mut cost_sets: Vec<(&str, DispatchCosts)> = [
        HostClass::X86_64Avx512,
        HostClass::X86_64Avx2,
        HostClass::Aarch64Apple,
        HostClass::X86_64Scalar,
        HostClass::Aarch64,
        HostClass::Generic,
    ]
    .into_iter()
    .map(|c| (c.name(), DispatchCosts::for_class(c)))
    .collect();
    cost_sets.extend(synthetic_rows);

    let budgets: &[usize] = &[
        1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16, 24, 32, 48, 63, 64, 65, 96, 128, 256, 512,
    ];

    let mut base_estimates: Vec<u64> = vec![0, 1, 2, 3, 5, 9, 10, 15, 30, 100];
    let mut v = 150u64;
    while v <= 10_000_000_000_000 {
        base_estimates.push(v);
        v = v.saturating_mul(17) / 10;
    }
    base_estimates.extend([
        1_000_000_000_000_000,
        u64::MAX / 3 - 1,
        u64::MAX / 3,
        u64::MAX / 3 + 1,
        u64::MAX - 1,
        u64::MAX,
    ]);

    for (label, costs) in &cost_sets {
        for kind in [
            DispatchKind::Team,
            DispatchKind::InPool,
            DispatchKind::Outside,
        ] {
            let row = HostRow::from_costs(costs, kind);
            // Add exact payback thresholds and exact tie points for this specific row.
            let mut estimates = base_estimates.clone();
            for k in [2usize, 3, 4, 5, 6, 7, 8, 9, 12, 16, 24, 32, 48, 64, 96] {
                let d_k = costs.cost(kind, NonZeroUsize::new(k).unwrap()).as_nanos() as u64;
                let t = d_k.saturating_mul(3);
                estimates.extend([t.saturating_sub(1), t, t.saturating_add(1)]);
                let d_next = costs
                    .cost(kind, NonZeroUsize::new(k + 1).unwrap())
                    .as_nanos() as u64;
                if d_next > d_k {
                    let tie = (d_next - d_k)
                        .saturating_mul(k as u64)
                        .saturating_mul((k + 1) as u64);
                    estimates.extend([tie.saturating_sub(1), tie, tie.saturating_add(1)]);
                }
            }

            for &budget in budgets {
                let b_nz = NonZeroUsize::new(budget).unwrap();
                for &est_ns in &estimates {
                    let expected = width_for_by(Duration::from_nanos(est_ns), 1, b_nz, |w| {
                        costs.cost(kind, w)
                    })
                    .get();
                    let got = row.width_for(budget, est_ns);
                    assert_eq!(
                        got, expected,
                        "{label} {kind:?} budget={budget} est_ns={est_ns}"
                    );
                    assert_eq!(
                        row.width_exceeds_one(budget, est_ns),
                        expected > 1,
                        "{label} {kind:?} exceeds_one budget={budget} est_ns={est_ns}"
                    );
                }
            }
        }
    }
}

/// Verifies that `batch::decide` produces the exact same `Route` as `decide_reference` across a
/// grid of budgets (up to 96), batch counts, work magnitudes, payback shares, policies, work
/// models, and token kinds (serial, plain outside-pool, plain in-pool, team, and custom
/// `DispatchCosts`).
#[test]
fn decide_matches_reference_on_grid_of_budgets() {
    let max_budget = 96usize;
    let budgets: &[usize] = &[1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16, 24, 32, 48, 64, 96];
    let batches: &[usize] = &[0, 1, 2, 3, 4, 7, 8, 16, 64, 100];
    let works: &[Work] = &[
        Work::all(0.0),
        Work::all(-10.0),
        Work::all(f64::NAN),
        Work::all(1.0),
        Work::all(64.0),
        Work::all(crate::lu::estimate_work::<f64>(9, 15)),
        Work::all(crate::eig::estimate_work::<f64>(2)),
        Work::all(1e3),
        Work::all(1e4),
        Work::all(1e5),
        Work::all(1e6),
        Work::all(1e8),
        Work::all(1e12),
        Work::all(1e20),
        crate::svd::work_for_test::<f64>(48, 48),
        crate::svd::work_for_test::<f64>(256, 256),
        crate::svd::work_for_test::<f64>(512, 512),
        crate::qr::work_for_test::<f64>(128, 128),
        crate::qr::work_for_test::<f64>(256, 256),
        crate::qr::work_for_test::<f64>(512, 512),
        crate::eigh::work_for_test::<f64>(256),
        crate::eigh::work_for_test::<f64>(512),
        Work::paying(1e7, 0.0),
        Work::paying(1e7, 0.5),
        Work::paying(1e7, 1.0 - 1e-12),
    ];
    let policies: &[BatchPolicy] = &[
        BatchPolicy::default(),
        BatchPolicy::new(BatchStrategy::Auto)
            .with_model(WorkModel::default().with_muladds_per_ns(1e-6)),
        BatchPolicy::new(BatchStrategy::Auto).with_model(
            WorkModel::default()
                .with_min_work_per_lane_ns(50_000.0)
                .with_item_overhead_ns(500.0),
        ),
        BatchPolicy::new(BatchStrategy::Auto).with_model(
            WorkModel::default()
                .with_min_items(4)
                .with_min_items_per_lane(2),
        ),
        BatchPolicy::new(BatchStrategy::Sequential),
        BatchPolicy::new(BatchStrategy::Outer),
        BatchPolicy::new(BatchStrategy::Inner),
        BatchPolicy::new(BatchStrategy::Split {
            lanes: NonZeroUsize::new(3).unwrap(),
        }),
    ];

    let check_exec = |kind: &str, exec: &Exec<'_>, budget: usize| {
        for &batch in batches {
            for &work in works {
                let got = decide(exec, batch, work);
                let expected = decide_reference(exec, batch, work);
                assert_eq!(
                    got,
                    expected,
                    "kind={kind} budget={budget} batch={batch} work={work:?} policy={:?}",
                    exec.batch_policy()
                );
            }
        }
    };

    // 1. Serial token.
    for &policy in policies {
        let exec = Exec::serial().with_batch_policy(policy);
        check_exec("serial", &exec, 1);
    }

    // 2. Plain pool (outside-pool and in-pool).
    let plain_pool = Pool::owned(
        threadteam::Pool::builder()
            .threads(max_budget)
            .spin_polls(0)
            .build()
            .unwrap(),
    );
    for &budget in budgets {
        for &policy in policies {
            let exec = Exec::new(&plain_pool, budget)
                .unwrap()
                .with_batch_policy(policy);
            check_exec("plain-outside", &exec, budget);
        }
    }
    let mut in_pool_driver = Exec::new(&plain_pool, 2).unwrap();
    in_pool_driver.token().external(|_| {
        for &budget in &[1usize, 2, 8, 16, 48, 96] {
            let exec = Exec::new(&plain_pool, budget).unwrap();
            check_exec("plain-in-pool", &exec, budget);
        }
    });

    // 3. Team token (default host costs).
    let team = threadteam::Pool::builder()
        .threads(max_budget)
        .spin_polls(0)
        .acquire_timeout(Duration::from_secs(10))
        .build()
        .unwrap()
        .into_team(max_budget)
        .expect("96-thread default team");
    for &budget in budgets {
        for &policy in policies {
            let exec = Exec::from_token(team.exec(budget), None, policy);
            check_exec("team-default", &exec, budget);
        }
    }

    // 4. Custom `DispatchCosts` (exercises the fallback path), including a curve that agrees with
    // `host_default()` at width 2 and at the last anchor while differing at an interior anchor.
    let custom_costs = DispatchCosts::new(
        WidthCosts::from_anchors(&[
            (2, Duration::from_micros(5)),
            (16, Duration::from_micros(1)),
        ])
        .unwrap(),
        WidthCosts::flat(Duration::from_micros(12)),
        WidthCosts::flat(Duration::from_micros(30)),
    );
    let host_default = DispatchCosts::host_default();
    let d2_team = host_default.cost(DispatchKind::Team, NonZeroUsize::new(2).unwrap());
    let d8_team = host_default.cost(DispatchKind::Team, NonZeroUsize::new(8).unwrap());
    let interior_diff_costs = host_default.with(
        DispatchKind::Team,
        WidthCosts::from_anchors(&[(2, d2_team), (4, Duration::from_micros(50)), (8, d8_team)])
            .unwrap(),
    );
    for (tag, costs) in [
        ("team-custom", custom_costs),
        ("team-custom-interior", interior_diff_costs),
    ] {
        let team = threadteam::Pool::builder()
            .threads(32)
            .spin_polls(0)
            .dispatch_costs(costs)
            .acquire_timeout(Duration::from_secs(10))
            .build()
            .unwrap()
            .into_team(32)
            .expect("32-thread custom-cost team");
        for &budget in &[1usize, 2, 6, 8, 16, 32] {
            let exec = Exec::from_token(team.exec(budget), None, BatchPolicy::default());
            check_exec(tag, &exec, budget);
        }
    }
}

fn median_ns(rounds: usize, iters: usize, mut f: impl FnMut()) -> f64 {
    for _ in 0..(iters / 10).max(1) {
        f();
    }
    let mut samples = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let start = Instant::now();
        for _ in 0..iters {
            f();
        }
        samples.push(start.elapsed().as_nanos() as f64 / iters as f64);
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    samples[samples.len() / 2]
}

/// Pins the chosen route (`decide` vs `decide_reference`) for a representative table of
/// `(family, shape, dtype, batch, budget)` cases across real and complex dtypes, and confirms the
/// fast path handles every entry without falling back to the O(budget) scan.
#[test]
fn chosen_width_table_matches_reference_across_shapes_dtypes_and_budgets() {
    let max_budget = 96usize;
    let team = threadteam::Pool::builder()
        .threads(max_budget)
        .spin_polls(0)
        .acquire_timeout(Duration::from_secs(10))
        .build()
        .unwrap()
        .into_team(max_budget)
        .expect("96-thread team");

    let cases: Vec<(&str, Work)> = vec![
        (
            "lu f32 9x15",
            Work::all(crate::lu::estimate_work::<f32>(9, 15)),
        ),
        (
            "lu f64 9x15",
            Work::all(crate::lu::estimate_work::<f64>(9, 15)),
        ),
        (
            "lu c32 9x15",
            Work::all(crate::lu::estimate_work::<Complex32>(9, 15)),
        ),
        (
            "lu c64 9x15",
            Work::all(crate::lu::estimate_work::<Complex64>(9, 15)),
        ),
        (
            "lu f64 256x256",
            Work::all(crate::lu::estimate_work::<f64>(256, 256)),
        ),
        (
            "lu c64 256x256",
            Work::all(crate::lu::estimate_work::<Complex64>(256, 256)),
        ),
        (
            "lu f64 1024x1024",
            Work::all(crate::lu::estimate_work::<f64>(1024, 1024)),
        ),
        (
            "eig f64 2x2",
            Work::all(crate::eig::estimate_work::<f64>(2)),
        ),
        (
            "eig c64 133x133",
            Work::all(crate::eig::estimate_work::<Complex64>(133)),
        ),
        (
            "cholesky f64 128x128",
            Work::all(crate::cholesky::estimate_work::<f64>(128)),
        ),
        (
            "cholesky c64 256x256",
            Work::all(crate::cholesky::estimate_work::<Complex64>(256)),
        ),
        ("svd f32 48x48", crate::svd::work_for_test::<f32>(48, 48)),
        (
            "svd f64 256x256",
            crate::svd::work_for_test::<f64>(256, 256),
        ),
        (
            "svd c64 256x64",
            crate::svd::work_for_test::<Complex64>(256, 64),
        ),
        (
            "svd c64 512x512",
            crate::svd::work_for_test::<Complex64>(512, 512),
        ),
        ("qr f32 128x128", crate::qr::work_for_test::<f32>(128, 128)),
        ("qr f64 256x256", crate::qr::work_for_test::<f64>(256, 256)),
        (
            "qr c32 256x64",
            crate::qr::work_for_test::<Complex32>(256, 64),
        ),
        (
            "qr c64 512x512",
            crate::qr::work_for_test::<Complex64>(512, 512),
        ),
        ("eigh f64 256x256", crate::eigh::work_for_test::<f64>(256)),
        (
            "eigh c64 512x512",
            crate::eigh::work_for_test::<Complex64>(512),
        ),
    ];

    for &budget in &[1usize, 2, 4, 8, 16, 24, 48, 64, 96] {
        let exec = Exec::from_token(team.exec(budget), None, BatchPolicy::default());
        for &batch in &[1usize, 4, 16] {
            for &(label, work) in &cases {
                let (got, counts) = measure_probes(|| decide(&exec, batch, work));
                let expected = decide_reference(&exec, batch, work);
                assert_eq!(
                    got, expected,
                    "{label} batch={batch} budget={budget}: route changed"
                );
                assert_eq!(
                    counts.fallbacks, 0,
                    "{label} batch={batch} budget={budget}: fell back to O(budget) scan"
                );
            }
        }
    }
}

/// Deterministically verifies across all built-in `HostClass`es and `DispatchKind`s that the
/// number of `dispatch_cost` probes and candidate widths evaluated by `HostRow` is bounded by a
/// small constant and stays flat from `budget = 2` up to `budget = 4096` (so a regression to an
/// O(budget) scan fails immediately, without relying on wall-clock timing).
#[test]
fn host_row_probes_and_width_evals_stay_constant_up_to_budget_4096() {
    let classes = [
        HostClass::X86_64Avx512,
        HostClass::X86_64Avx2,
        HostClass::Aarch64Apple,
        HostClass::X86_64Scalar,
        HostClass::Aarch64,
        HostClass::Generic,
    ];
    let kinds = [
        DispatchKind::Team,
        DispatchKind::InPool,
        DispatchKind::Outside,
    ];
    let budgets: &[usize] = &[
        2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 65, 96, 128, 256, 512, 1024, 2048, 4096,
    ];
    let estimates: &[u64] = &[
        0,
        31,
        1_000,
        50_000,
        500_000,
        5_000_000,
        100_000_000,
        1_000_000_000_000,
        u64::MAX,
    ];

    for class in classes {
        let costs = DispatchCosts::for_class(class);
        for kind in kinds {
            let row = HostRow::from_costs(&costs, kind);
            let max_probes = row.max_probes();
            let d2_ns = costs.cost(kind, NonZeroUsize::new(2).unwrap()).as_nanos() as u64;

            // 1. Dispatch-cost probe count in `matches_with` is bounded by `row.max_probes()` and
            //    is identically constant for every `budget >= w_last + 3` up to 4096.
            let mut tail_probe_count: Option<usize> = None;
            for &budget in budgets {
                let mut probed = Vec::new();
                let (matched, counts) = measure_probes(|| {
                    row.matches_with(budget, d2_ns, |w| {
                        probed.push(w.get());
                        costs.cost(kind, w)
                    })
                });
                assert!(matched, "{} {kind:?} budget={budget}", class.name());
                let total_probes = 1 + probed.len();
                assert_eq!(counts.dispatch_probes, probed.len());
                assert!(
                    total_probes <= max_probes,
                    "{} {kind:?} budget={budget}: probed {total_probes} widths ({probed:?}) > {max_probes}",
                    class.name()
                );
                if budget >= row.w_last() + 3 {
                    if let Some(expected_tail) = tail_probe_count {
                        assert_eq!(
                            total_probes,
                            expected_tail,
                            "{} {kind:?} budget={budget}: probe count grew from {expected_tail} to {total_probes}",
                            class.name()
                        );
                    } else {
                        tail_probe_count = Some(total_probes);
                    }
                }
            }
            assert!(tail_probe_count.is_some());

            // 2. Candidate width evaluations inside `HostRow::width_for` stay within the analytic
            //    step bound `analytic_max_width_evals(budget)` (O(sqrt(budget / slope)), << budget)
            //    even at `budget = 4096` (vs 4095 for O(budget)), and stay exact.
            assert!(
                row.analytic_max_width_evals(4096) < 128,
                "{} {kind:?}: analytic bound {} at budget=4096 unexpectedly large",
                class.name(),
                row.analytic_max_width_evals(4096)
            );
            for &est_ns in estimates {
                let mut evals_at_256 = None;
                let mut evals_at_4096 = None;
                for &budget in budgets {
                    let (got, counts) = measure_probes(|| row.width_for(budget, est_ns));
                    let max_evals = row.analytic_max_width_evals(budget);
                    assert!(
                        counts.width_evals <= max_evals,
                        "{} {kind:?} budget={budget} est_ns={est_ns}: evaluated {} widths > analytic bound {max_evals}",
                        class.name(),
                        counts.width_evals
                    );
                    if est_ns <= 31 {
                        assert_eq!(
                            counts.width_evals,
                            0,
                            "{} {kind:?} budget={budget} est_ns={est_ns}: tiny estimate should reject in O(1)",
                            class.name()
                        );
                    }
                    if budget == 256 {
                        evals_at_256 = Some(counts.width_evals);
                    }
                    if budget == 4096 {
                        evals_at_4096 = Some(counts.width_evals);
                        let expected = width_for_by(
                            Duration::from_nanos(est_ns),
                            1,
                            NonZeroUsize::new(budget).unwrap(),
                            |w| costs.cost(kind, w),
                        )
                        .get();
                        assert_eq!(
                            got,
                            expected,
                            "{} {kind:?} budget={budget} est_ns={est_ns}",
                            class.name()
                        );
                    }
                }
                // For fixed estimates whose optimum lies well below 256 (tiny/medium) or well
                // above 4096 (huge), width evaluations at budget 4096 must not grow over 256.
                if matches!(
                    est_ns,
                    0 | 31 | 1_000 | 50_000 | 500_000 | 1_000_000_000_000
                ) {
                    assert_eq!(
                        evals_at_4096,
                        evals_at_256,
                        "{} {kind:?} est_ns={est_ns}: width evals grew between budget 256 and 4096",
                        class.name()
                    );
                }
            }
        }
    }
}

/// Deterministically verifies on real `Exec` tokens (team and plain pool) that `batch::decide`
/// never falls back to the O(budget) scan on host-default costs, keeps its probe count strictly
/// constant once `budget > w_last`, and properly records fallbacks on custom `DispatchCosts`.
#[test]
fn batch_decide_probe_counts_do_not_grow_with_budget() {
    let max_budget = 96usize;
    let host_default = DispatchCosts::host_default();
    let team_row = HostRow::from_costs(&host_default, DispatchKind::Team);
    let outside_row = HostRow::from_costs(&host_default, DispatchKind::Outside);
    let team = threadteam::Pool::builder()
        .threads(max_budget)
        .spin_polls(0)
        .acquire_timeout(Duration::from_secs(10))
        .build()
        .unwrap()
        .into_team(max_budget)
        .expect("96-thread team");

    let cases: &[(&str, usize, Work, bool)] = &[
        (
            "lu 9x15 (tiny)",
            1,
            Work::all(crate::lu::estimate_work::<f64>(9, 15)),
            true,
        ),
        (
            "eig 2x2 (tiny)",
            1,
            Work::all(crate::eig::estimate_work::<f64>(2)),
            true,
        ),
        (
            "svd 256x256 (payback cap)",
            1,
            crate::svd::work_for_test::<f64>(256, 256),
            true,
        ),
        (
            "qr 512x512 (mid width)",
            1,
            crate::qr::work_for_test::<f64>(512, 512),
            false,
        ),
        (
            "lu 1024x1024 (max width)",
            1,
            Work::all(crate::lu::estimate_work::<f64>(1024, 1024)),
            false,
        ),
        ("tiny batch=8", 8, Work::all(64.0), true),
        ("large batch=8 (payback)", 8, Work::paying(1e8, 1e-2), false),
    ];

    let team_max_probes = team_row.max_probes();
    for &(label, batch, work, expect_zero_evals) in cases {
        let mut probes_in_tail = Vec::new();
        for budget in [1usize, 2, 4, 8, 16, 24, 48, 64, 65, 68, 80, 96] {
            let exec = Exec::from_token(team.exec(budget), None, BatchPolicy::default());
            let (route, counts) = measure_probes(|| decide(&exec, batch, work));
            assert_eq!(
                route,
                decide_reference(&exec, batch, work),
                "{label} budget={budget}"
            );
            assert_eq!(
                counts.fallbacks, 0,
                "{label} budget={budget}: unexpected fallback"
            );
            assert!(
                counts.dispatch_probes <= team_max_probes,
                "{label} budget={budget}: {} dispatch probes > {team_max_probes}",
                counts.dispatch_probes
            );
            // At most two `width_for` calls on the one-lane `payback_share < 1.0` arm.
            let max_evals = 2 * team_row.analytic_max_width_evals(budget);
            assert!(
                counts.width_evals <= max_evals,
                "{label} budget={budget}: {} width evals > {max_evals}",
                counts.width_evals
            );
            if expect_zero_evals {
                assert_eq!(
                    counts.width_evals, 0,
                    "{label} budget={budget}: expected 0 width evals"
                );
            }
            if budget >= team_row.w_last() + 3 {
                probes_in_tail.push((budget, counts.dispatch_probes));
            }
        }
        // Every built-in `threadteam` row has `w_last <= 64`, so probe counts for budgets
        // `>= w_last + 3` (including 68, 80, 96) must be identical.
        assert!(probes_in_tail.len() >= 3);
        let first = probes_in_tail[0].1;
        for &(budget, probes) in &probes_in_tail {
            assert_eq!(
                probes, first,
                "{label}: dispatch_probes grew at budget={budget} ({probes_in_tail:?})"
            );
        }
    }

    // Plain pool (outside-pool): probe count at budgets 68, 80, 96 is identical and bounded by
    // `outside_row.max_probes()`.
    let plain_pool = Pool::owned(
        threadteam::Pool::builder()
            .threads(max_budget)
            .spin_polls(0)
            .build()
            .unwrap(),
    );
    let outside_max_probes = outside_row.max_probes();
    let mut plain_probes = Vec::new();
    for budget in [68usize, 80, 96] {
        let exec = Exec::new(&plain_pool, budget).unwrap();
        let (route, counts) = measure_probes(|| decide(&exec, 8, Work::all(64.0)));
        assert_eq!(route, decide_reference(&exec, 8, Work::all(64.0)));
        assert_eq!(counts.fallbacks, 0);
        assert!(
            counts.dispatch_probes <= outside_max_probes,
            "budget={budget}: {} dispatch probes > {outside_max_probes}",
            counts.dispatch_probes
        );
        plain_probes.push(counts.dispatch_probes);
    }
    assert!(plain_probes.iter().all(|&p| p == plain_probes[0]));

    // Sanity check on the instrumentation itself: a token with custom `DispatchCosts` enters the
    // fallback path and reports `fallbacks > 0` and `width_evals >= budget - 1`.
    let custom_costs = DispatchCosts::new(
        WidthCosts::from_anchors(&[
            (2, Duration::from_micros(5)),
            (16, Duration::from_micros(1)),
        ])
        .unwrap(),
        WidthCosts::flat(Duration::from_micros(12)),
        WidthCosts::flat(Duration::from_micros(30)),
    );
    let custom_team = threadteam::Pool::builder()
        .threads(32)
        .spin_polls(0)
        .dispatch_costs(custom_costs)
        .acquire_timeout(Duration::from_secs(10))
        .build()
        .unwrap()
        .into_team(32)
        .expect("32-thread custom-cost team");
    let exec = Exec::from_token(custom_team.exec(32), None, BatchPolicy::default());
    let (route, counts) = measure_probes(|| decide(&exec, 1, Work::all(1e8)));
    assert_eq!(route, decide_reference(&exec, 1, Work::all(1e8)));
    assert!(counts.fallbacks > 0, "custom costs must record fallback");
    assert!(counts.width_evals >= 31);
}

/// Regression test for custom `DispatchCosts` that agree with the host row at width 2, at every
/// host segment endpoint, and at `budget`, while differing at an inner width (lowering `min_cost`
/// or bending an interior segment). Such tables must NOT resolve as the host row and must fall
/// back so the `batch > 1` lane decision matches `decide_reference`.
#[test]
fn inner_width_custom_costs_do_not_resolve_as_host_row() {
    let nz = |w| NonZeroUsize::new(w).unwrap();
    let classes = [
        HostClass::X86_64Avx512,
        HostClass::X86_64Avx2,
        HostClass::Aarch64Apple,
        HostClass::X86_64Scalar,
        HostClass::Aarch64,
        HostClass::Generic,
    ];
    let kinds = [
        DispatchKind::Team,
        DispatchKind::InPool,
        DispatchKind::Outside,
    ];

    for class in classes {
        let host = DispatchCosts::for_class(class);
        for kind in kinds {
            let row = HostRow::from_costs(&host, kind);
            let endpoints = row.segment_endpoints();
            let host_min_ns = host.min_cost(kind).as_nanos() as u64;
            let dip = Duration::from_nanos((host_min_ns / 4).max(1));
            assert!(dip < host.min_cost(kind));
            let d2_ns = host.cost(kind, nz(2)).as_nanos() as u64;

            // 1. Inner dip at width 3, matching width 2, every host segment endpoint, and the
            //    extrapolated tail (so `min_cost` drops strictly below the host row's minimum).
            let mut anchors = vec![(2usize, host.cost(kind, nz(2))), (3, dip)];
            for &ep in &endpoints {
                anchors.push((ep, host.cost(kind, nz(ep))));
            }
            let inner_dip_row = WidthCosts::from_anchors(&anchors).unwrap();
            for &budget in &[4usize, 8, 32, 96] {
                assert!(
                    !row.matches_with(budget, d2_ns, |w| inner_dip_row.at(w)),
                    "{} {kind:?} budget={budget}: inner width-3 dip wrongly matched host row",
                    class.name()
                );
            }

            // 2. Inner dip inside the last prefix segment (`w_last - 1` when `w_last <= 8`,
            //    midpoint of the last segment when `w_last > 8`).
            let prev_ep = if endpoints.len() >= 2 {
                endpoints[endpoints.len() - 2]
            } else {
                2
            };
            let last_ep = *endpoints.last().unwrap();
            let last_inner = prev_ep + (last_ep - prev_ep) / 2;
            let mut last_anchors = vec![(2usize, host.cost(kind, nz(2)))];
            for &ep in &endpoints {
                if ep == last_ep {
                    last_anchors.push((last_inner, dip));
                }
                last_anchors.push((ep, host.cost(kind, nz(ep))));
            }
            let last_inner_row = WidthCosts::from_anchors(&last_anchors).unwrap();
            for &budget in &[last_ep, last_ep + 16, 96] {
                assert!(
                    !row.matches_with(budget, d2_ns, |w| last_inner_row.at(w)),
                    "{} {kind:?} budget={budget}: last-segment inner dip at {last_inner} wrongly matched host row",
                    class.name()
                );
            }

            // 3. Tail dip inside `(w_last, budget)` while matching the entire prefix `2..=w_last`
            //    and `budget` itself.
            let budget = 96usize;
            let tail_mid = row.w_last() + (budget - row.w_last()).div_ceil(2);
            let mut tail_anchors = vec![(2usize, host.cost(kind, nz(2)))];
            for &ep in &endpoints {
                tail_anchors.push((ep, host.cost(kind, nz(ep))));
            }
            tail_anchors.push((tail_mid, dip));
            tail_anchors.push((budget, host.cost(kind, nz(budget))));
            let tail_dip_row = WidthCosts::from_anchors(&tail_anchors).unwrap();
            assert!(
                !row.matches_with(budget, d2_ns, |w| tail_dip_row.at(w)),
                "{} {kind:?} budget={budget}: tail dip at {tail_mid} wrongly matched host row",
                class.name()
            );
        }
    }

    // 4. Curve matching `X86_64Avx512` Team at widths 2, 4, 8 and in the tail via an interior
    //    anchor at width 3: `interpolate(630, 980, 3, 8, 4) == 700 == d4`.
    {
        let host = DispatchCosts::for_class(HostClass::X86_64Avx512);
        let row = HostRow::from_costs(&host, DispatchKind::Team);
        let h2 = host.cost(DispatchKind::Team, nz(2));
        let h4 = host.cost(DispatchKind::Team, nz(4));
        let h8 = host.cost(DispatchKind::Team, nz(8));
        let custom =
            WidthCosts::from_anchors(&[(2, h2), (3, Duration::from_nanos(630)), (8, h8)]).unwrap();
        assert_eq!(custom.at(nz(4)), h4);
        assert_eq!(custom.at(nz(32)), host.cost(DispatchKind::Team, nz(32)));
        assert!(
            !row.matches_with(32, h2.as_nanos() as u64, |w| custom.at(w)),
            "custom [(2,h2),(3,630ns),(8,h8)] curve wrongly matched AVX512 Team row"
        );
    }

    // 5. Non-midpoint inner-width dips on `X86_64Avx2` Team (`[8, 12]` at 9, `[16, 24]` at 17),
    //    matching all 10 host anchors and the extrapolated tail.
    {
        let host = DispatchCosts::for_class(HostClass::X86_64Avx2);
        let row = HostRow::from_costs(&host, DispatchKind::Team);
        let endpoints = row.segment_endpoints();
        let d2_ns = host.cost(DispatchKind::Team, nz(2)).as_nanos() as u64;
        let dip = Duration::from_nanos(100);
        for inner_w in [9usize, 17usize] {
            let mut anchors = vec![(2usize, host.cost(DispatchKind::Team, nz(2)))];
            for &ep in &endpoints {
                anchors.push((ep, host.cost(DispatchKind::Team, nz(ep))));
            }
            anchors.push((inner_w, dip));
            anchors.sort_by_key(|&(w, _)| w);
            let custom = WidthCosts::from_anchors(&anchors).unwrap();
            assert!(
                !row.matches_with(96, d2_ns, |w| custom.at(w)),
                "AVX2 Team non-midpoint inner dip at {inner_w} wrongly matched host row"
            );
        }
    }

    // 6. End-to-end on real `Team` tokens for the current host: a custom `DispatchCosts` whose
    //    Team row matches width 2, every host segment endpoint, and `budget` while dipping below
    //    `host.min_cost(Team)` at an inner width (both width 3 and tail midpoint) must NOT resolve
    //    as the host row, must fall back, and must produce the exact lane fan-out (`lanes == 4`)
    //    instead of staying at `lanes == 1`.
    let host_default = DispatchCosts::host_default();
    let host_row = HostRow::from_costs(&host_default, DispatchKind::Team);
    let endpoints = host_row.segment_endpoints();
    let host_min_ns = host_default.min_cost(DispatchKind::Team).as_nanos() as u64;
    let dip_ns = (host_min_ns / 4).max(1);
    let dip = Duration::from_nanos(dip_ns);

    let mut inner3_anchors = vec![
        (2usize, host_default.cost(DispatchKind::Team, nz(2))),
        (3, dip),
    ];
    for &ep in &endpoints {
        inner3_anchors.push((ep, host_default.cost(DispatchKind::Team, nz(ep))));
    }
    let inner3_costs = host_default.with(
        DispatchKind::Team,
        WidthCosts::from_anchors(&inner3_anchors).unwrap(),
    );

    let budget = host_row.w_last().max(16) + 16;
    let tail_mid = host_row.w_last() + (budget - host_row.w_last()).div_ceil(2);
    let mut tail_anchors = vec![(2usize, host_default.cost(DispatchKind::Team, nz(2)))];
    for &ep in &endpoints {
        tail_anchors.push((ep, host_default.cost(DispatchKind::Team, nz(ep))));
    }
    tail_anchors.push((tail_mid, dip));
    tail_anchors.push((budget, host_default.cost(DispatchKind::Team, nz(budget))));
    let tail_costs = host_default.with(
        DispatchKind::Team,
        WidthCosts::from_anchors(&tail_anchors).unwrap(),
    );

    // Choose `total_ns` strictly between `3 * dip_ns` and `3 * host_min_ns` so that a misidentified
    // host row would fail `width_exceeds_one` (`lanes == 1`), whereas the custom costs pay at the
    // dipped inner width and fan out to `lanes == 4`.
    let target_total_ns = 3 * dip_ns + (3 * host_min_ns - 3 * dip_ns) / 2;
    let batch = 4usize;
    let policy = BatchPolicy::default();
    let work = Work::all((target_total_ns as f64 / batch as f64) * policy.model.muladds_per_ns);

    for (tag, custom_costs) in [
        ("inner-width-3", inner3_costs),
        ("tail-midpoint", tail_costs),
    ] {
        let team = threadteam::Pool::builder()
            .threads(budget)
            .spin_polls(0)
            .dispatch_costs(custom_costs)
            .acquire_timeout(Duration::from_secs(10))
            .build()
            .unwrap()
            .into_team(budget)
            .expect("custom-cost team");
        let exec = Exec::from_token(team.exec(budget), None, policy);
        assert!(
            resolve_host_row(exec.token_ref()).is_none(),
            "{tag}: custom inner-width costs must not resolve as host row"
        );
        let expected = decide_reference(&exec, batch, work);
        assert_eq!(
            expected.lanes, batch,
            "{tag}: expected lane fan-out at inner dip (host_min_ns={host_min_ns}, dip_ns={dip_ns})"
        );
        let (got, counts) = measure_probes(|| decide(&exec, batch, work));
        assert_eq!(got, expected, "{tag}: route diverged from decide_reference");
        assert!(
            counts.fallbacks > 0,
            "{tag}: custom inner-width costs must take the fallback path"
        );
    }
}

/// Timing check that the `Auto` decision cost does not scale with the budget: at `budget = 96` it
/// stays flat relative to `budget = 16` and beats the O(budget) reference scan. Kept `#[ignore]`
/// so CI is gated by the deterministic probe-count tests above without wall-clock flakiness.
#[test]
#[ignore = "timing check; deterministic probe-count tests gate CI"]
fn auto_decision_cost_is_independent_of_budget() {
    let max_budget = 96usize;
    let team = threadteam::Pool::builder()
        .threads(max_budget)
        .spin_polls(0)
        .acquire_timeout(Duration::from_secs(10))
        .build()
        .unwrap()
        .into_team(max_budget)
        .expect("96-thread team");

    let cases: &[(&str, usize, Work)] = &[
        (
            "lu 9x15 (tiny)",
            1,
            Work::all(crate::lu::estimate_work::<f64>(9, 15)),
        ),
        (
            "svd 256x256 (payback cap)",
            1,
            crate::svd::work_for_test::<f64>(256, 256),
        ),
        (
            "qr 512x512 (mid width)",
            1,
            crate::qr::work_for_test::<f64>(512, 512),
        ),
        (
            "lu 1024x1024 (max width)",
            1,
            Work::all(crate::lu::estimate_work::<f64>(1024, 1024)),
        ),
        ("tiny batch=8", 8, Work::all(64.0)),
    ];

    let iters = 4_000usize;
    for &(label, batch, work) in cases {
        let t1 = {
            let exec_1 = Exec::from_token(team.exec(1), None, BatchPolicy::default());
            median_ns(5, iters, || {
                black_box(decide(
                    black_box(&exec_1),
                    black_box(batch),
                    black_box(work),
                ));
            })
        };
        let t16 = {
            let exec_16 = Exec::from_token(team.exec(16), None, BatchPolicy::default());
            median_ns(5, iters, || {
                black_box(decide(
                    black_box(&exec_16),
                    black_box(batch),
                    black_box(work),
                ));
            })
        };
        let (t96, t96_ref) = {
            let exec_96 = Exec::from_token(team.exec(max_budget), None, BatchPolicy::default());
            assert_eq!(
                decide(&exec_96, batch, work),
                decide_reference(&exec_96, batch, work),
                "{label}"
            );
            let t96 = median_ns(5, iters, || {
                black_box(decide(
                    black_box(&exec_96),
                    black_box(batch),
                    black_box(work),
                ));
            });
            let t96_ref = median_ns(5, iters, || {
                black_box(decide_reference(
                    black_box(&exec_96),
                    black_box(batch),
                    black_box(work),
                ));
            });
            (t96, t96_ref)
        };

        // A 6x increase in budget (16 -> 96) must not scale the decision cost.
        // Generous 3x headroom avoids flakiness on noisy/debug CI runners while still rejecting
        // O(budget) scaling (which is ~6x from 16 -> 96).
        assert!(
            t96 <= t16 * 3.0,
            "{label}: budget 96 ({t96:.1} ns) scaled relative to budget 16 ({t16:.1} ns; b1={t1:.1} ns)"
        );
        // At budget 96, the O(1) decision must comfortably beat the O(budget) scan.
        assert!(
            t96 * 2.0 < t96_ref,
            "{label}: O(1) decide ({t96:.1} ns) did not beat reference scan ({t96_ref:.1} ns) at budget 96"
        );
    }
}

/// Prints a full before (`decide_reference`) vs after (`decide`) per-decision table across
/// budgets `[1, 2, 8, 16, 24, 48, 96]` for attributable release-mode reporting.
#[test]
#[ignore = "manual timing probe for before/after numbers"]
fn probe_decide_latency_across_budgets() {
    let max_budget = 96usize;
    let pool = threadteam::Pool::builder()
        .threads(max_budget)
        .spin_polls(0)
        .acquire_timeout(Duration::from_secs(10))
        .build()
        .unwrap();
    let team = pool.into_team(max_budget).expect("96-thread team");

    let cases: &[(&str, usize, Work)] = &[
        (
            "lu 9x15 (b=1, share=1)",
            1,
            Work::all(crate::lu::estimate_work::<f64>(9, 15)),
        ),
        (
            "eig 2x2 (b=1, share=1)",
            1,
            Work::all(crate::eig::estimate_work::<f64>(2)),
        ),
        (
            "svd 256x256 (b=1, share=6e-4)",
            1,
            crate::svd::work_for_test::<f64>(256, 256),
        ),
        (
            "qr 512x512 (b=1, share=1e-2)",
            1,
            crate::qr::work_for_test::<f64>(512, 512),
        ),
        (
            "lu 1024x1024 (b=1, share=1)",
            1,
            Work::all(crate::lu::estimate_work::<f64>(1024, 1024)),
        ),
        ("tiny batch=8 (share=1)", 8, Work::all(64.0)),
        ("large batch=8 (share=1e-2)", 8, Work::paying(1e8, 1e-2)),
    ];

    println!("host class: {}", threadteam::HostClass::detect().name());
    for (tag, use_ref) in [("BEFORE (reference)", true), ("AFTER  (O(1))", false)] {
        println!("=== {tag} ===");
        for &(label, batch, work) in cases {
            print!("{label:32}");
            for budget in [1usize, 2, 8, 16, 24, 48, 96] {
                let exec = Exec::from_token(
                    team.exec(budget),
                    None,
                    BatchPolicy::new(BatchStrategy::Auto),
                );
                let route = if use_ref {
                    decide_reference(&exec, batch, work)
                } else {
                    decide(&exec, batch, work)
                };
                let ns = median_ns(7, 20_000, || {
                    if use_ref {
                        black_box(decide_reference(
                            black_box(&exec),
                            black_box(batch),
                            black_box(work),
                        ));
                    } else {
                        black_box(decide(black_box(&exec), black_box(batch), black_box(work)));
                    }
                });
                print!(
                    "  b{budget:>2}={ns:6.1}ns(l{},s{})",
                    route.lanes, route.slots
                );
            }
            println!();
        }
    }
}
