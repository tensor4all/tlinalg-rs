//! `compact_factor` on a team: the single-region panels of tensor4all/tlinalg-rs#143 through the
//! public entry points.
//!
//! The factorization on a team is held to the residual and the orthogonality of the serial one, at
//! shapes that reach every way a panel can run (`src/householder/panel.rs`), and in every context a
//! host can call from: one item on the whole team, lanes on child teams, a token inside a fork, a
//! token without a team, and a borrowed workspace of exactly the queried size.

mod common;

use core::mem::MaybeUninit;
use core::num::NonZeroUsize;
use std::time::Duration;

use common::*;
use num_complex::Complex64;
use tcontract_exec::batch::BatchStrategy;
use tcontract_exec::{BatchPolicy, Exec};
use tlinalg::householder::{
    apply_reflectors, compact_factor, compact_factor_into_init, compact_factor_workspace,
    ReflectorShape,
};
use tlinalg::{FaerScalar, Op};

fn pool_of(threads: usize) -> threadteam::Pool {
    threadteam::Pool::builder()
        .threads(threads)
        .acquire_timeout(Duration::from_secs(30))
        .build()
        .unwrap()
}

fn team_of(threads: usize) -> threadteam::Team {
    pool_of(threads)
        .into_team(threads)
        .unwrap_or_else(|_| panic!("an idle pool"))
}

fn inner() -> BatchPolicy {
    BatchPolicy::new(BatchStrategy::Inner)
}

fn factor<T: FaerScalar>(
    a: &[T],
    (rows, cols, batch): (usize, usize, usize),
    exec: &mut Exec<'_>,
) -> (Vec<T>, Vec<T>) {
    let (mut data, mut coeff) = (a.to_vec(), Vec::new());
    let op = Op::HouseholderQr;
    compact_factor(op, rows, cols, batch, &mut data, &mut coeff, exec).unwrap();
    (data, coeff)
}

fn frobenius(x: impl Iterator<Item = Complex64>) -> f64 {
    x.map(|x| x.norm_sqr()).sum::<f64>().sqrt()
}

/// `‖A - Q R‖ / ‖A‖` and `‖Qᴴ Q - I‖` of one packed item, with `Q` its thin factor.
fn accuracy<T: TestScalar + FaerScalar>(
    a: &[T],
    (packed, coeff): &(Vec<T>, Vec<T>),
    rows: usize,
    cols: usize,
) -> (f64, f64) {
    let k = rows.min(cols);
    let apply = |c: &mut [T], width: usize, transpose: bool| {
        let shape = ReflectorShape {
            rows,
            a_cols: cols,
            cols: width,
            k,
        };
        let (op, exec) = (Op::HouseholderQrQColumns, &mut Exec::serial());
        apply_reflectors(op, shape, 1, packed, coeff, c, transpose, exec).unwrap();
    };
    let zero = Complex64::new(0.0, 0.0);
    let mut r = packed.clone();
    let mut q = vec![T::from_c64(zero); rows * k];
    for j in 0..cols {
        for i in j + 1..rows {
            r[i + j * rows] = T::from_c64(zero);
        }
    }
    for j in 0..k {
        q[j + j * rows] = T::from_c64(Complex64::new(1.0, 0.0));
    }
    apply(&mut r, cols, false);
    apply(&mut q, k, false);
    let (a, r, q) = (widen(a), widen(&r), widen(&q));
    let residual = frobenius(a.iter().zip(&r).map(|(x, y)| x - y)) / frobenius(a.iter().copied());
    let mut gram = matmul(&adjoint(&q, rows, k), &q, k, rows, k);
    for j in 0..k {
        gram[j + j * k] -= 1.0;
    }
    (residual, frobenius(gram.into_iter()))
}

/// The team's result is as accurate as the serial one, up to a small multiple of rounding.
fn assert_as_accurate<T: TestScalar + FaerScalar>(
    a: &[T],
    got: &(Vec<T>, Vec<T>),
    want: &(Vec<T>, Vec<T>),
    (rows, cols): (usize, usize),
    context: &str,
) {
    let ((res, orth), (res0, orth0)) =
        (accuracy(a, got, rows, cols), accuracy(a, want, rows, cols));
    let slack = T::TOL * 1e-3;
    assert!(
        res <= 2.0 * res0 + slack && orth <= 2.0 * orth0 + slack,
        "{context} {rows}x{cols}: residual {res:e} (serial {res0:e}), orthogonality {orth:e} \
         (serial {orth0:e})"
    );
}

/// `(rows, cols, threads)`. With 384 units of work per thread as the limit (a complex row counts
/// four): row slabs for the tall ones, column ownership for the short ones, the present code for
/// the shares below 48 rows, and factorizations that pass from one to the next as they shrink.
const SHAPES: [(usize, usize, usize); 8] = [
    (1201, 37, 3), // row slabs, uneven, a partial last panel
    (331, 40, 3),  // column ownership (f32, f64), row slabs (c32, c64), uneven
    (815, 48, 2),  // crosses the limit between panels in the real types
    (163, 160, 3), // `n` close to `m`: ends below 48 rows a thread
    (150, 150, 2), // square
    (1000, 3, 4),  // fewer columns than threads
    (3, 900, 4),   // fewer rows than threads
    (120, 200, 2), // wide
];

fn a_team_is_as_accurate_as_serial<T: TestScalar + FaerScalar>() {
    for (rows, cols, threads) in SHAPES {
        let team = team_of(threads);
        let a = matrix::<T>(rows, cols, 143);
        let want = factor(&a, (rows, cols, 1), &mut Exec::serial());
        let exec = &mut Exec::from_token(team.exec(threads), None, inner());
        let got = factor(&a, (rows, cols, 1), exec);
        assert_as_accurate(&a, &got, &want, (rows, cols), "team");
        assert!(
            factor(&a, (rows, cols, 1), exec) == got,
            "{rows}x{cols}: a repeated call changed bits"
        );
    }
}
for_each_scalar!(householder_team_accuracy, a_team_is_as_accurate_as_serial);

/// Lanes on child teams, and a call from inside a fork: each runs its panels on its own share.
#[test]
fn nested_teams_factor_every_item() {
    let (rows, cols, batch) = (901, 24, 4);
    let a: Vec<f64> = (0..batch).flat_map(|s| matrix(rows, cols, s)).collect();
    let item = |x: &[f64], i: usize, len: usize| x[i * len..(i + 1) * len].to_vec();
    let check = |got: &(Vec<f64>, Vec<f64>), first: usize, count: usize, context: &str| {
        for i in 0..count {
            let a = item(&a, first + i, rows * cols);
            let want = factor(&a, (rows, cols, 1), &mut Exec::serial());
            let got = (item(&got.0, i, rows * cols), item(&got.1, i, cols));
            assert_as_accurate(&a, &got, &want, (rows, cols), context);
        }
    };
    let team = team_of(4);
    let split = BatchPolicy::new(BatchStrategy::Split {
        lanes: NonZeroUsize::new(2).unwrap(),
    });
    // The call's token ends with the statement: a team lends one token at a time.
    let got = factor(
        &a,
        (rows, cols, batch),
        &mut Exec::from_token(team.exec(4), None, split),
    );
    check(&got, 0, batch, "split");

    team.exec(4).fork(2, |lane, child| {
        let half = &a[lane * 2 * rows * cols..(lane + 1) * 2 * rows * cols];
        let exec = &mut Exec::from_token(child, None, inner());
        check(&factor(half, (rows, cols, 2), exec), 2 * lane, 2, "fork");
    });
}

/// A token without a team, and a team of one, run the serial code: the same bits.
#[test]
fn a_context_without_a_team_keeps_the_serial_bits() {
    let (rows, cols) = (2049, 40);
    let a = matrix::<Complex64>(rows, cols, 3);
    let want = factor(&a, (rows, cols, 1), &mut Exec::serial());
    let pool = pool_of(4);
    let plain = threadteam::Exec::new(&pool, 4).unwrap();
    let exec = &mut Exec::from_token(plain, None, inner());
    assert!(factor(&a, (rows, cols, 1), exec) == want, "plain token");
    let team = team_of(4);
    let exec = &mut Exec::from_token(team.exec(1), None, inner());
    assert!(factor(&a, (rows, cols, 1), exec) == want, "team of one");
}

/// Exactly the queried bytes are enough on a team, at any alignment, and one byte less is refused.
#[test]
fn the_queried_workspace_is_exact_on_a_team() {
    let team = team_of(4);
    for (rows, cols) in [(1601, 37), (331, 40)] {
        let a = matrix::<Complex64>(rows, cols, 5);
        let exec = &mut Exec::from_token(team.exec(4), None, inner());
        let want = factor(&a, (rows, cols, 1), exec);
        let bytes = compact_factor_workspace::<Complex64>(rows, cols, 1, exec).unwrap();
        for offset in [0, 1, 8] {
            let mut workspace = vec![MaybeUninit::<u8>::uninit(); bytes + offset];
            let mut call = |workspace: &mut [MaybeUninit<u8>]| {
                let (mut data, mut coeff) = (a.clone(), vec![Complex64::default(); cols]);
                let op = Op::HouseholderQr;
                compact_factor_into_init(op, rows, cols, 1, &mut data, &mut coeff, workspace, exec)
                    .map(|()| (data, coeff))
            };
            assert!(call(&mut workspace[offset..]).unwrap() == want);
            assert!(call(&mut workspace[offset + 1..]).is_err());
        }
    }
}
