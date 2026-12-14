//! Equivalence and O(1)-in-budget timing tests for `batch::decide` (tlinalg-rs#140).

use core::num::NonZeroUsize;
use core::time::Duration;
use std::hint::black_box;
use std::time::Instant;

use tcontract_exec::batch::{BatchPolicy, BatchQuery, BatchStrategy, WorkModel};
use tcontract_exec::{Exec, Pool};
use threadteam::{width_for_by, DispatchCosts, DispatchKind, HostClass, WidthCosts};

use crate::batch::width::HostRow;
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
    if let Ok(team) = threadteam::Pool::builder()
        .threads(max_budget)
        .spin_polls(0)
        .acquire_timeout(Duration::from_secs(10))
        .build()
        .unwrap()
        .into_team(max_budget)
    {
        for &budget in budgets {
            for &policy in policies {
                let exec = Exec::from_token(team.exec(budget), None, policy);
                check_exec("team-default", &exec, budget);
            }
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
        if let Ok(team) = threadteam::Pool::builder()
            .threads(32)
            .spin_polls(0)
            .dispatch_costs(costs)
            .acquire_timeout(Duration::from_secs(10))
            .build()
            .unwrap()
            .into_team(32)
        {
            for &budget in &[1usize, 2, 6, 8, 16, 32] {
                let exec = Exec::from_token(team.exec(budget), None, BatchPolicy::default());
                check_exec(tag, &exec, budget);
            }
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

/// Checks that the `Auto` decision cost does not scale with the budget: at `budget = 96` it stays
/// flat relative to `budget = 16` (and within a small constant of `budget = 1`), and is much
/// faster than the O(budget) reference scan at `budget = 96`.
#[test]
fn auto_decision_cost_is_independent_of_budget() {
    let max_budget = 96usize;
    let Ok(team) = threadteam::Pool::builder()
        .threads(max_budget)
        .spin_polls(0)
        .acquire_timeout(Duration::from_secs(10))
        .build()
        .unwrap()
        .into_team(max_budget)
    else {
        return;
    };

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
