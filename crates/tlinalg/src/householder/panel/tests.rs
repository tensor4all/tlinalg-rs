//! The two single-region panels against the sequential one, their failure path, and the choice.

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::time::Duration;

use num_complex::Complex32;
use tcontract_exec::Exec;
use tlinalg_testkit::{matrix, Complex64, TestScalar};

use super::super::{apply_reflectors, ReflectorShape};
use super::*;
use crate::Op;

struct Coeffs<T>(Vec<T>);

impl<T> Push<T> for Coeffs<T> {
    fn push(&mut self, value: T) {
        self.0.push(value);
    }
}

fn team_of(threads: usize) -> threadteam::Team {
    threadteam::Pool::builder()
        .threads(threads)
        .acquire_timeout(Duration::from_secs(30))
        .build()
        .unwrap()
        .into_team(threads)
        .unwrap_or_else(|_| panic!("an idle pool"))
}

/// Factor one `len x bs` panel as `way` on `team`; `Way::Reflectors` is the sequential panel.
fn factor_on<T: TestScalar + FaerScalar>(
    team: &threadteam::Team,
    threads: usize,
    way: Way,
    a: &[T],
    (len, bs): (usize, usize),
    probe: &(impl Fn(usize, usize) + Sync),
) -> (Vec<T>, Vec<T>) {
    let mut data = a.to_vec();
    let mut coeff = Coeffs(Vec::with_capacity(bs));
    let mut tile = vec![T::Entity::default(); bs * bs];
    let mut slabs: Vec<_> = (0..threads).map(|_| Slab::new()).collect();
    let qr = &mut MatMut::from_column_major_slice_mut(T::entity_slice_mut(&mut data), len, bs);
    let tile = &mut MatMut::from_column_major_slice_mut(&mut tile, bs, bs);
    let mut token = team.exec(threads);
    token
        .team(|team| {
            assert_eq!(team.size().get(), threads);
            match way {
                Way::Reflectors => {
                    let mem = &mut [MaybeUninit::uninit(); 4096];
                    compact_factor_panel::<T>(qr, tile, mem, 0, bs, &mut coeff, faer::Par::Seq)
                }
                Way::Region => region::<T>(qr, tile, 0, bs, &mut coeff, team, probe),
                Way::Rows => rows::<T>(qr, tile, &mut slabs, 0, bs, &mut coeff, team, probe),
            }
        })
        .unwrap();
    (data, coeff.0)
}

/// `‖A - Q R‖ / ‖A‖` of one packed panel.
fn residual<T: TestScalar + FaerScalar>(
    a: &[T],
    packed: &[T],
    coeff: &[T],
    len: usize,
    bs: usize,
) -> f64 {
    let mut back = packed.to_vec();
    for j in 0..bs {
        back[j * len + j + 1..(j + 1) * len].fill(T::from_c64(0.0.into()));
    }
    let shape = ReflectorShape {
        rows: len,
        a_cols: bs,
        cols: bs,
        k: bs,
    };
    let (op, exec) = (Op::HouseholderQrQColumns, &mut Exec::serial());
    apply_reflectors(op, shape, 1, packed, coeff, &mut back, false, exec).unwrap();
    let (mut err, mut norm) = (0.0f64, 0.0f64);
    for (x, y) in back.iter().zip(a) {
        err += (x.to_c64() - y.to_c64()).norm_sqr();
        norm += y.to_c64().norm_sqr();
    }
    err.sqrt() / norm.sqrt()
}

/// `(len, bs, threads)`: uneven slabs, a partial panel, a square panel, and fewer rows or fewer
/// columns than threads. `rows` runs where slab 0 can hold the triangle.
const PANELS: [(usize, usize, usize); 8] = [
    (97, 16, 2),
    (131, 16, 3),
    (513, 16, 4),
    (205, 5, 4),
    (90, 2, 4),
    (16, 16, 3),
    (17, 16, 4),
    (3, 2, 4),
];

fn both_ways_factor<T: TestScalar + FaerScalar>() {
    let mut by_rows = 0;
    for (len, bs, threads) in PANELS {
        let team = team_of(threads);
        let base = matrix::<T>(len, bs, 143);
        let mut degenerate = base.clone();
        if bs > 9 {
            // Column 5 is zero (an identity reflector), column 9 repeats column 8.
            degenerate[5 * len..6 * len].fill(T::from_c64(0.0.into()));
            degenerate.copy_within(8 * len..9 * len, 9 * len);
        }
        for a in [base, degenerate] {
            let run = |way| factor_on(&team, threads, way, &a, (len, bs), &|_, _| {});
            let want = run(Way::Reflectors);
            assert!(run(Way::Region) == want, "{len}x{bs} {threads}T: bits");
            if slab_start(len, threads, 1) >= bs {
                by_rows += 1;
                // The reflector of a dependent column is not unique to rounding, so `rows` is
                // checked on what it reconstructs.
                let (packed, coeff) = run(Way::Rows);
                let got = residual(&a, &packed, &coeff, len, bs);
                assert!(got <= T::TOL, "{len}x{bs} {threads}T: {got:e}");
            }
        }
    }
    assert_eq!(by_rows, 10);
}

#[test]
fn both_ways_factor_f32() {
    both_ways_factor::<f32>();
}
#[test]
fn both_ways_factor_f64() {
    both_ways_factor::<f64>();
}
#[test]
fn both_ways_factor_c32() {
    both_ways_factor::<Complex32>();
}
#[test]
fn both_ways_factor_c64() {
    both_ways_factor::<Complex64>();
}

/// Entries near the ends of the exponent range take faer's guarded reflector and stay finite; a
/// NaN reaches the result instead of stopping the team.
#[test]
fn row_slabs_handle_extreme_columns() {
    let (len, bs, threads) = (257, CAP, 4);
    let team = team_of(threads);
    let run = |a: &[f64], way| factor_on(&team, threads, way, a, (len, bs), &|_, _| {}).0;
    for scale in [1e-300, 1e300] {
        let mut a = matrix::<f64>(len, bs, 7);
        a.iter_mut().for_each(|x| *x *= scale);
        let (want, got) = (run(&a, Way::Reflectors), run(&a, Way::Rows));
        for j in 0..bs {
            let (w, g) = (want[j * len + j], got[j * len + j]);
            assert!(
                g.is_finite() && (w - g).abs() <= 1e-10 * w.abs(),
                "{scale:e} {j}: {w:e} {g:e}"
            );
        }
    }
    let mut a = matrix::<f64>(len, bs, 7);
    a[3 * len + 200] = f64::NAN;
    assert!(run(&a, Way::Rows)[3 * len + 3].is_nan());
}

/// A panel whose entries are subnormal keeps every reflector on the team paths (`Region` and
/// `Rows`), matching the sequential panel.
#[test]
fn team_panels_preserve_subnormal_columns() {
    let (len, bs, threads) = (1024, CAP, 4);
    let team = team_of(threads);
    let run = |a: &[f64], way| factor_on(&team, threads, way, a, (len, bs), &|_, _| {});
    let scale = f64::MIN_POSITIVE / 64.0;
    let mut subnormal = matrix::<f64>(len, bs, 7);
    subnormal.iter_mut().for_each(|x| *x *= scale);
    let mut mixed = subnormal.clone();
    for j in 0..bs {
        // A tiny-normal head with a subnormal tail, as in the scalar-state test.
        mixed[j * len] = f64::MIN_POSITIVE;
    }
    for a in [subnormal, mixed] {
        let (want_packed, want_coeff) = run(&a, Way::Reflectors);
        for way in [Way::Region, Way::Rows] {
            let (packed, coeff) = run(&a, way);
            if way == Way::Region {
                assert!(
                    packed == want_packed && coeff == want_coeff,
                    "{way:?}: bits"
                );
            }
            for j in 0..bs {
                let (d, w) = (packed[j * len + j], want_packed[j * len + j]);
                assert!(d.is_finite() && d != 0.0, "{way:?} {j}: {d:e}");
                assert!(
                    (d - w).abs() <= 1e-10 * w.abs(),
                    "{way:?} {j}: {d:e} vs {w:e}"
                );
            }
            // Scale the residual to order one before squaring: subnormal squares underflow.
            let mut back = packed.clone();
            for j in 0..bs {
                back[j * len + j + 1..(j + 1) * len].fill(0.0);
            }
            let shape = ReflectorShape {
                rows: len,
                a_cols: bs,
                cols: bs,
                k: bs,
            };
            let (op, exec) = (Op::HouseholderQrQColumns, &mut Exec::serial());
            apply_reflectors(op, shape, 1, &packed, &coeff, &mut back, false, exec).unwrap();
            let inv = 1.0 / f64::MIN_POSITIVE;
            let (mut err, mut norm) = (0.0_f64, 0.0_f64);
            for (x, y) in back.iter().zip(&a) {
                let (dx, dy) = ((x - y) * inv, y * inv);
                err += dx * dx;
                norm += dy * dy;
            }
            let got = err.sqrt() / norm.sqrt();
            assert!(got <= 1e-10, "{way:?}: residual {got:e}");
        }
    }
}

/// A panic of any participant at any barrier reaches the caller, deadlocks nobody, and leaves the
/// same team able to factor the next panel.
#[test]
fn a_panic_leaves_the_team_usable() {
    let (len, bs, threads) = (257, CAP, 3);
    let team = team_of(threads);
    let mut a = matrix::<f64>(len, bs, 11);
    // A zero column sends `rows` through its third barrier as well.
    a[5 * len..6 * len].fill(0.0);
    let run = |way, probe: &(dyn Fn(usize, usize) + Sync)| {
        factor_on(&team, threads, way, &a, (len, bs), &probe)
    };
    for way in [Way::Region, Way::Rows] {
        let want = run(way, &|_, _| {});
        for who in 0..threads {
            for at in [0, 5, bs - 2] {
                let caught = catch_unwind(AssertUnwindSafe(|| {
                    run(way, &|me, j| {
                        if (me, j) == (who, at) {
                            std::panic::panic_any("injected");
                        }
                    })
                }));
                let payload = caught.expect_err("the panic reaches the caller");
                assert_eq!(payload.downcast_ref::<&str>(), Some(&"injected"));
                assert!(run(way, &|_, _| {}) == want, "{way:?} {who} {at}: reuse");
            }
        }
    }
}

/// The rule at the middle panel of every cell tensor4all/tlinalg-benchmark#67 measured on evo2. The
/// faster way is `rows` up to some thread count and `region` above it, so each shape lists at how
/// many of 4, 8 and 16 threads `rows` was faster, for f64 and c64.
#[test]
fn the_choice_follows_the_measured_cells() {
    const CELLS: [(usize, usize, [usize; 2]); 10] = [
        (512, 256, [0, 0]),
        (1024, 64, [0, 2]),
        (1024, 256, [0, 2]),
        (1536, 256, [1, 2]),
        (2048, 64, [2, 3]),
        (2048, 256, [2, 3]),
        (3072, 256, [2, 3]),
        (4096, 64, [3, 3]),
        (4096, 256, [3, 3]),
        (8192, 256, [3, 3]),
    ];
    let mut slower = Vec::new();
    for (rows, cols, faster) in CELLS {
        let len = rows - (cols - CAP) / 2;
        for (i, threads) in [4, 8, 16].into_iter().enumerate() {
            let ways = [
                choose::<f64>(len, CAP, threads),
                choose::<Complex64>(len, CAP, threads),
            ];
            for (dtype, way) in ways.into_iter().enumerate() {
                let want = if i < faster[dtype] {
                    Way::Rows
                } else {
                    Way::Region
                };
                if way != want {
                    slower.push((rows, cols, threads, ["f64", "c64"][dtype]));
                }
            }
        }
    }
    // The two cells next to the limit on its wrong side, both within 11 % of the faster way.
    assert_eq!(slower, [(1024, 64, 4, "f64"), (1024, 256, 8, "c64")]);
}

/// One thread, one column, and shares nobody measured keep the present code, and `rows` is never
/// chosen where slab 0 cannot hold the triangle.
#[test]
fn the_choice_keeps_the_present_code_elsewhere() {
    assert_eq!(choose::<f64>(8192, CAP, 1), Way::Reflectors);
    assert_eq!(choose::<f64>(8192, 1, 8), Way::Reflectors);
    assert_eq!(
        choose::<f64>(MIN_ROWS_PER_THREAD * 8 - 1, CAP, 8),
        Way::Reflectors
    );
    assert_eq!(choose::<f64>(MIN_ROWS_PER_THREAD * 8, CAP, 8), Way::Region);
    for threads in 2..70 {
        for len in (0..20_000).step_by(37) {
            if choose::<Complex64>(len, CAP, threads) == Way::Rows {
                assert!(slab_start(len, threads, 1) >= CAP, "{len} {threads}");
            }
        }
    }
}

/// The stack buffer of a `region` participant covers faer's request for one reflector and column.
#[test]
fn the_apply_scratch_covers_faers_request() {
    fn request<E: ComplexField>() -> usize {
        faer::linalg::householder::apply_block_householder_on_the_left_in_place_scratch::<E>(
            1 << 20,
            1,
            1,
        )
        .unaligned_bytes_required()
    }
    for bytes in [
        request::<f32>(),
        request::<f64>(),
        request::<faer::c32>(),
        request::<faer::c64>(),
    ] {
        assert!(bytes <= APPLY_SCRATCH, "{bytes}");
    }
}
