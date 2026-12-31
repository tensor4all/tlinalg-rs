//! The in-place gauges of `tlinalg::gauge`.
//!
//! Ported from `tenferro-linalg` (`options/gauge/tests.rs`, `options/gauge/svd/tests.rs`,
//! `eig_normalize/tests.rs` and the eigenvector tests of `cpu/linalg/faer_linalg/tests.rs`; same
//! project, MIT OR Apache-2.0) with their expected values and tolerances. Every case runs in all
//! the scalar types it makes sense for. The edge values of the QR gauge are in
//! `src/gauge/tests.rs`, next to the rule it shares with `qr_positive`.

mod common;

use common::{
    adjoint, assert_close, for_each_scalar, lanes_pool, matmul, matrix, pool_token, widen,
};
use num_complex::{Complex32, Complex64};
use strided_view::RawStridedRef;
use tcontract_exec::Exec;
use tlinalg::gauge::{
    eigh_canonical_pivot, normalize_eig_vectors, qr_positive_diagonal, svd_canonical_pivot,
};
use tlinalg::{Error, FaerScalar, NonFiniteRole, Op};
use tlinalg_testkit::TestScalar;

fn c(re: f64, im: f64) -> Complex64 {
    Complex64::new(re, im)
}

fn narrow<T: TestScalar>(values: &[Complex64]) -> Vec<T> {
    values.iter().map(|&v| T::from_c64(v)).collect()
}

fn reals<T: TestScalar>(values: &[f64]) -> Vec<T> {
    values.iter().map(|&v| T::from_c64(c(v, 0.0))).collect()
}

/// The absolute tolerance of the ported tests: `1e-12` in double, `1e-6` in single precision.
fn tol<T: TestScalar>() -> f64 {
    if T::TOL < 1e-6 {
        1e-12
    } else {
        1e-6
    }
}

fn near<T: TestScalar>(got: &[T], want: &[Complex64], scale: f64) {
    assert_eq!(got.len(), want.len());
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        let g = g.to_c64();
        // One assertion per component: `f64::max` of the two errors would drop a single NaN.
        for error in [(g.re - w.re).abs(), (g.im - w.im).abs()] {
            assert!(error <= tol::<T>() * scale, "{i}: {g} is not {w}");
        }
    }
}

fn real_signs<T: TestScalar + FaerScalar>() {
    let exec = &mut Exec::serial();

    let mut u = reals::<T>(&[1.0, -2.0, -3.0, 0.5]);
    let mut vh = reals::<T>(&[10.0, 20.0, 30.0, 40.0]);
    svd_canonical_pivot(Op::Svd, &mut u, &mut vh, 2, 2, 2, 1, exec).unwrap();
    assert_eq!(u, reals(&[-1.0, 2.0, 3.0, -0.5]));
    assert_eq!(vh, reals(&[-10.0, -20.0, -30.0, -40.0]));

    // Two items of one column each, with the pivot in a different row.
    let mut u = reals::<T>(&[-2.0, 1.0, 0.5, -3.0]);
    let mut vh = reals::<T>(&[10.0, 20.0, 30.0, 40.0]);
    svd_canonical_pivot(Op::Svd, &mut u, &mut vh, 2, 1, 2, 2, exec).unwrap();
    assert_eq!(u, reals(&[2.0, -1.0, -0.5, 3.0]));
    assert_eq!(vh, reals(&[-10.0, -20.0, -30.0, -40.0]));

    let mut v = reals::<T>(&[-0.9, 0.2, -0.8, 0.1, -0.7, 0.2, 0.5, -0.8]);
    eigh_canonical_pivot(Op::Eigh, &mut v, 2, 2, exec).unwrap();
    assert_eq!(v, reals(&[0.9, -0.2, 0.8, -0.1, 0.7, -0.2, -0.5, 0.8]));

    let mut q = reals::<T>(&[1.0, 2.0, 3.0, 4.0]);
    let mut r = reals::<T>(&[-5.0, 0.0, 6.0, -7.0]);
    qr_positive_diagonal(Op::RankRevealingQr, &mut q, &mut r, 2, 2, 2, 1, exec).unwrap();
    assert_eq!(q, reals(&[-1.0, -2.0, -3.0, -4.0]));
    assert_eq!(r, reals(&[5.0, 0.0, -6.0, 7.0]));
}

for_each_scalar!(a_negative_pivot_flips_the_sign, real_signs);

fn complex_phases<T: TestScalar + FaerScalar>() {
    let exec = &mut Exec::serial();
    let s = 2.0_f64.sqrt();

    let mut u = narrow::<T>(&[c(1.0, 1.0), c(0.1, 0.0)]);
    let mut vh = narrow::<T>(&[c(2.0, 0.0), c(3.0, 4.0)]);
    svd_canonical_pivot(Op::Svd, &mut u, &mut vh, 2, 1, 2, 1, exec).unwrap();
    near(&u, &[c(s, 0.0), c(0.1 / s, -0.1 / s)], 1.0);
    near(&vh, &[c(s, s), c(-1.0 / s, 7.0 / s)], 1.0);

    let mut u = narrow::<T>(&[c(1.0, 1.0), c(0.0, -2.0)]);
    let mut vh = narrow::<T>(&[c(2.0, 0.0), c(3.0, 0.0)]);
    svd_canonical_pivot(Op::Svd, &mut u, &mut vh, 1, 1, 1, 2, exec).unwrap();
    near(&u, &[c(s, 0.0), c(2.0, 0.0)], 1.0);
    near(&vh, &[c(s, s), c(0.0, -3.0)], 1.0);

    // The zero column has no phase and stays exactly zero.
    let mut v = narrow::<T>(&[c(1.0, 1.0), c(0.1, 0.0), c(0.0, 0.0), c(0.0, 0.0)]);
    eigh_canonical_pivot(Op::Eigh, &mut v, 2, 1, exec).unwrap();
    near(&v[..2], &[c(s, 0.0), c(0.1 / s, -0.1 / s)], 1.0);
    assert_eq!(v[2..], [T::default(); 2]);

    // The zero second diagonal entry leaves column 1 of `Q` exactly as it was.
    let mut q = narrow::<T>(&[c(2.0, 0.0), c(0.0, 1.0), c(0.5, 0.0), c(1.0, 0.0)]);
    let mut r = narrow::<T>(&[c(1.0, 1.0), c(0.0, 0.0), c(3.0, 4.0), c(0.0, 0.0)]);
    let product = matmul(&widen(&q), &widen(&r), 2, 2, 2);
    qr_positive_diagonal(Op::RankRevealingQr, &mut q, &mut r, 2, 2, 2, 1, exec).unwrap();
    near(&q[..2], &[c(s, s), c(-1.0 / s, 1.0 / s)], 1.0);
    assert_eq!(q[2..], narrow::<T>(&[c(0.5, 0.0), c(1.0, 0.0)]));
    let zero = c(0.0, 0.0);
    near(&r, &[c(s, 0.0), zero, c(7.0 / s, 1.0 / s), zero], 1.0);
    assert_close(
        &matmul(&widen(&q), &widen(&r), 2, 2, 2),
        &product,
        tol::<T>(),
        "Q R",
    );
}

#[test]
fn a_complex_pivot_becomes_real_and_positive() {
    complex_phases::<Complex32>();
    complex_phases::<Complex64>();
}

/// The larger entry sits in row 1. Its square overflows the scalar, so a search that compared
/// squares would tie at infinity and take row 0 (tenferro-rs#2953); at the tiny scale the squares
/// tie at zero.
fn extreme_pivots<T: TestScalar + FaerScalar>(scales: [f64; 2]) {
    let exec = &mut Exec::serial();
    for a in scales {
        let (small, large) = (c(a, 0.0), c(0.0, 2.0 * a));
        let (row0, row1) = (c(0.0, -a), c(2.0 * a, 0.0));

        let mut u = narrow::<T>(&[small, large]);
        let mut vh = narrow::<T>(&[c(1.0, 0.0)]);
        svd_canonical_pivot(Op::Svd, &mut u, &mut vh, 2, 1, 1, 1, exec).unwrap();
        near(&u, &[row0, row1], a);
        near(&vh, &[c(0.0, 1.0)], 1.0);

        let mut v = narrow::<T>(&[small, large, c(0.0, 0.0), c(1.0, 0.0)]);
        eigh_canonical_pivot(Op::Eigh, &mut v, 2, 1, exec).unwrap();
        near(&v[..2], &[row0, row1], a);
        assert_eq!(v[3], T::from_c64(c(1.0, 0.0)));

        let mut q = narrow::<T>(&[c(1.0, 0.0)]);
        let mut r = narrow::<T>(&[large, small]);
        qr_positive_diagonal(Op::RankRevealingQr, &mut q, &mut r, 1, 1, 2, 1, exec).unwrap();
        near(&q, &[c(0.0, 1.0)], 1.0);
        near(&r, &[row1, row0], a);
    }
}

#[test]
fn extreme_magnitudes_are_not_squared() {
    extreme_pivots::<Complex32>([1.0e30, 1.0e-30]);
    extreme_pivots::<Complex64>([2.0_f64.powi(520), 2.0_f64.powi(-600)]);
}

/// A finite complex pivot whose magnitude overflows keeps a unit phase, so the other entries of
/// its column and row are scaled rather than cleared.
fn overflowing_pivot_keeps_its_unit_phase<T: TestScalar + FaerScalar>(overflow: T, small: T) {
    let exec = &mut Exec::serial();
    let root = 0.5_f64.sqrt();
    let (phase, conj_phase) = (c(root, -root), c(root, root));
    let small_c = small.to_c64();

    let mut u = vec![overflow, small];
    let mut vh = vec![T::from_c64(c(1.0, 0.0))];
    svd_canonical_pivot(Op::Svd, &mut u, &mut vh, 2, 1, 1, 1, exec).unwrap();
    near(&u[1..], &[small_c * phase], small_c.norm());
    near(&vh, &[conj_phase], 1.0);

    let one = T::from_c64(c(1.0, 0.0));
    let mut v = vec![overflow, small, T::from_c64(c(0.0, 0.0)), one];
    eigh_canonical_pivot(Op::Eigh, &mut v, 2, 1, exec).unwrap();
    near(&v[1..2], &[small_c * phase], small_c.norm());
    assert_eq!(v[2], T::from_c64(c(0.0, 0.0)));
    assert_eq!(v[3], one);
}

#[test]
fn a_finite_overflowing_complex_pivot_keeps_its_unit_phase() {
    overflowing_pivot_keeps_its_unit_phase(
        Complex64::new(1.5e308, 1.5e308),
        Complex64::new(2.0, 0.0),
    );
    overflowing_pivot_keeps_its_unit_phase(
        Complex32::new(3.0e38, 3.0e38),
        Complex32::new(2.0, 0.0),
    );
}

/// Factorizations of this crate through the gauges: the products do not change, the pivots and
/// the diagonal are real and non-negative, and lanes and batching change no bit.
fn factorizations<T: TestScalar + FaerScalar>()
where
    T::Real: TestScalar,
{
    let (m, n, k, batch) = (5, 4, 4, 5);
    let a: Vec<T> = (0..batch).flat_map(|i| matrix::<T>(m, n, 3 + i)).collect();
    let (dims, strides) = ([m, n, batch], [1, m as isize, (m * n) as isize]);
    let view = RawStridedRef::new(&a, &dims, &strides, 0).unwrap();
    let pool = lanes_pool();
    let serial = &mut Exec::serial();
    let pooled = &mut pool_token(&pool);
    let is_gauged = |value: Complex64| value.re >= 0.0 && value.im.abs() <= T::TOL;
    let max_abs = |column: &[Complex64]| column.iter().map(|v| v.norm()).fold(0.0, f64::max);

    let (mut q, mut r, mut perm) = (Vec::new(), Vec::new(), Vec::new());
    let op = Op::RankRevealingQr;
    tlinalg::qr::rank_revealing_qr(op, view, &mut q, &mut r, &mut perm, serial).unwrap();
    let (raw_q, raw_r) = (q.clone(), r.clone());
    qr_positive_diagonal(op, &mut q, &mut r, m, k, n, batch, serial).unwrap();
    let (mut q2, mut r2) = (raw_q.clone(), raw_r.clone());
    qr_positive_diagonal(op, &mut q2, &mut r2, m, k, n, batch, pooled).unwrap();
    assert_eq!((&q, &r), (&q2, &r2), "lanes");
    for i in 0..batch {
        let (qs, rs) = (i * m * k..(i + 1) * m * k, i * k * n..(i + 1) * k * n);
        let before = matmul(
            &widen(&raw_q[qs.clone()]),
            &widen(&raw_r[rs.clone()]),
            m,
            k,
            n,
        );
        let (q1, r1) = (widen(&q[qs.clone()]), widen(&r[rs.clone()]));
        assert_close(&matmul(&q1, &r1, m, k, n), &before, T::TOL, "Q R");
        assert!((0..k).all(|j| r1[j + k * j].re >= 0.0 && r1[j + k * j].im == 0.0));
        let (mut q3, mut r3) = (raw_q[qs.clone()].to_vec(), raw_r[rs.clone()].to_vec());
        qr_positive_diagonal(op, &mut q3, &mut r3, m, k, n, 1, serial).unwrap();
        assert_eq!((&q[qs], &r[rs]), (&q3[..], &r3[..]), "item {i} alone");
    }

    // One rule in the crate: gauging the raw plain factors gives the values of `qr_positive`.
    let (mut q, mut r) = (Vec::new(), Vec::new());
    tlinalg::qr::qr(Op::Qr, view, &mut q, &mut r, serial).unwrap();
    qr_positive_diagonal(Op::Qr, &mut q, &mut r, m, k, n, batch, serial).unwrap();
    let (mut positive_q, mut positive_r) = (Vec::new(), Vec::new());
    tlinalg::qr::qr_positive(Op::Qr, view, &mut positive_q, &mut positive_r, serial).unwrap();
    assert_eq!((q, r), (positive_q, positive_r), "qr_positive");

    let (mut u, mut s, mut vh) = (Vec::new(), Vec::new(), Vec::new());
    tlinalg::svd::svd(Op::Svd, view, false, &mut u, &mut s, &mut vh, serial).unwrap();
    let (raw_u, raw_vh) = (u.clone(), vh.clone());
    svd_canonical_pivot(Op::Svd, &mut u, &mut vh, m, k, n, batch, serial).unwrap();
    let (mut u2, mut vh2) = (raw_u.clone(), raw_vh.clone());
    svd_canonical_pivot(Op::Svd, &mut u2, &mut vh2, m, k, n, batch, pooled).unwrap();
    assert_eq!((&u, &vh), (&u2, &vh2), "lanes");
    for i in 0..batch {
        let usv = |u: &[T], vh: &[T]| {
            let mut us = widen(&u[i * m * k..(i + 1) * m * k]);
            for (j, column) in us.chunks_exact_mut(m).enumerate() {
                column.iter_mut().for_each(|v| *v *= s[i * k + j].to_c64());
            }
            matmul(&us, &widen(&vh[i * k * n..(i + 1) * k * n]), m, k, n)
        };
        assert_close(&usv(&u, &vh), &usv(&raw_u, &raw_vh), T::TOL, "U S VH");
        for column in widen(&u[i * m * k..(i + 1) * m * k]).chunks_exact(m) {
            let largest = max_abs(column);
            let near_pivot = |v: &Complex64| v.norm() >= largest * (1.0 - T::TOL);
            assert!(column
                .iter()
                .filter(|v| near_pivot(v))
                .any(|v| is_gauged(*v)));
        }
    }

    // Any `n x n` columns do for the eigenvector gauge: `V Vᴴ` stands for `V Λ Vᴴ`.
    let v: Vec<T> = (0..batch).flat_map(|i| matrix::<T>(n, n, 11 + i)).collect();
    let (mut v1, mut v2) = (v.clone(), v.clone());
    eigh_canonical_pivot(Op::Eigh, &mut v1, n, batch, serial).unwrap();
    eigh_canonical_pivot(Op::Eigh, &mut v2, n, batch, pooled).unwrap();
    assert_eq!(v1, v2, "lanes");
    let gram = |v: &[T]| matmul(&widen(v), &adjoint(&widen(v), n, n), n, n, n);
    for (new, old) in v1.chunks_exact(n * n).zip(v.chunks_exact(n * n)) {
        assert_close(&gram(new), &gram(old), 100.0 * T::TOL, "V VH");
    }
}

for_each_scalar!(gauged_factorizations_keep_their_products, factorizations);

fn empty_and_malformed<T: TestScalar + FaerScalar>() {
    let exec = &mut Exec::serial();
    let one = T::from_c64(c(-1.0, 0.0));
    let inconsistent = |op| {
        Err(Error::Inconsistent {
            op,
            detail: "batch buffers describe different batches",
        })
    };
    let is_invalid = |result| matches!(result, Err(Error::InvalidArgument { .. }));
    let (svd, eigh, qr) = (Op::Svd, Op::Eigh, Op::RankRevealingQr);

    // No items, and items with a zero dimension.
    svd_canonical_pivot::<T>(svd, &mut [], &mut [], 2, 1, 2, 0, exec).unwrap();
    svd_canonical_pivot::<T>(svd, &mut [], &mut [], 0, 0, 3, 2, exec).unwrap();
    eigh_canonical_pivot::<T>(eigh, &mut [], 2, 0, exec).unwrap();
    eigh_canonical_pivot::<T>(eigh, &mut [], 0, 2, exec).unwrap();
    qr_positive_diagonal::<T>(qr, &mut [], &mut [], 2, 1, 2, 0, exec).unwrap();
    qr_positive_diagonal::<T>(qr, &mut [], &mut [], 3, 0, 0, 2, exec).unwrap();

    // A wrong length is refused before anything is written.
    let (mut a, mut b) = ([one; 1], [one; 2]);
    let result = svd_canonical_pivot(svd, &mut a, &mut b, 1, 1, 1, 2, exec);
    assert_eq!(result, inconsistent(svd));
    let result = svd_canonical_pivot(svd, &mut b, &mut a, 1, 1, 1, 2, exec);
    assert_eq!(result, inconsistent(svd));
    let result = eigh_canonical_pivot(eigh, &mut b, 2, 1, exec);
    assert_eq!(result, inconsistent(eigh));
    let result = qr_positive_diagonal(qr, &mut b, &mut a, 1, 1, 1, 2, exec);
    assert_eq!(result, inconsistent(qr));
    let result = qr_positive_diagonal(qr, &mut b, &mut [one; 2], 1, 2, 1, 1, exec);
    assert!(is_invalid(result), "a tall R");
    assert_eq!((a, b), ([one; 1], [one; 2]));

    // Element counts that overflow, in each product.
    const MAX: usize = usize::MAX;
    for (m, k, n, batch) in [
        (MAX, 2, 2, 1),
        (1, 2, MAX, 1),
        (MAX, 1, 1, 2),
        (1, 1, MAX, 2),
    ] {
        // `b` is the valid first buffer of the last case, whose second product overflows.
        let result = svd_canonical_pivot(svd, &mut b, &mut [], m, k, n, batch, exec);
        assert!(is_invalid(result), "{m} {k} {n} {batch}");
        let result = qr_positive_diagonal(qr, &mut b, &mut [], m, k, n, batch, exec);
        assert!(is_invalid(result), "{m} {k} {n} {batch}");
    }
    let result = eigh_canonical_pivot::<T>(eigh, &mut [], MAX, 1, exec);
    assert!(is_invalid(result));
}

for_each_scalar!(
    empty_items_are_accepted_and_malformed_buffers_refused,
    empty_and_malformed
);

/// Columns whose norm is known, at a scale: `(3, 4i)`, `(1, 2i)` and `(8, 15)`, `(1, 0)`.
fn unit_columns<T: TestScalar + FaerScalar<Complex = T>>(scales: &[f64]) {
    let exec = &mut Exec::serial();
    let five = 5.0_f64.sqrt();
    for &x in scales {
        let blocks = [
            [c(3.0 * x, 0.0), c(0.0, 4.0 * x), c(x, 0.0), c(0.0, 2.0 * x)],
            [c(8.0 * x, 0.0), c(15.0 * x, 0.0), c(1.0, 0.0), c(0.0, 0.0)],
        ];
        let want = [
            [
                c(0.6, 0.0),
                c(0.0, 0.8),
                c(1.0 / five, 0.0),
                c(0.0, 2.0 / five),
            ],
            [
                c(8.0 / 17.0, 0.0),
                c(15.0 / 17.0, 0.0),
                c(1.0, 0.0),
                c(0.0, 0.0),
            ],
        ];
        let mut vectors = narrow::<T>(blocks.as_flattened());
        normalize_eig_vectors(Op::Eig, &mut vectors, 2, 2, exec).unwrap();
        near(&vectors, want.as_flattened(), 1.0);
    }
}

#[test]
fn eigenvector_columns_become_unit_at_every_scale() {
    // The smallest subnormal, whose multiples are exact; and a scale where 8x and 15x are finite
    // and the column's true norm 17x is not.
    let (tiny32, huge32) = (f64::from(f32::from_bits(1)), 2.0_f64.powi(124));
    unit_columns::<Complex32>(&[1.0, 1.0e20, 1.0e-30, tiny32, huge32]);
    let (tiny64, huge64) = (f64::from_bits(1), 2.0_f64.powi(1020));
    unit_columns::<Complex64>(&[1.0, 1.0e200, 1.0e-200, tiny64, huge64]);
}

#[test]
fn a_huge_column_normalizes_to_the_exact_unit_vector() {
    let exec = &mut Exec::serial();
    let mut v = [1.0e30_f32, 1.0e30, 1.0e30, 0.0].map(|re| Complex32::new(re, 0.0));
    normalize_eig_vectors(Op::Eig, &mut v, 2, 1, exec).unwrap();
    let unit = std::f32::consts::FRAC_1_SQRT_2;
    assert_eq!(v, [unit, unit, 1.0, 0.0].map(|re| Complex32::new(re, 0.0)));

    let mut v = [1.0e300_f64, 1.0e300, 1.0e300, 0.0].map(|re| c(re, 0.0));
    normalize_eig_vectors(Op::Eig, &mut v, 2, 1, exec).unwrap();
    let unit = 1.0 / 2.0_f64.sqrt();
    assert_eq!(v, [unit, unit, 1.0, 0.0].map(|re| c(re, 0.0)));

    let x = 2.0_f64.powi(1020);
    let mut v = [8.0 * x, 15.0 * x, 1.0, 0.0].map(|re| c(re, 0.0));
    normalize_eig_vectors(Op::Eig, &mut v, 2, 1, exec).unwrap();
    assert_eq!(v, [8.0 / 17.0, 15.0 / 17.0, 1.0, 0.0].map(|re| c(re, 0.0)));
}

fn refused_columns<T: TestScalar + FaerScalar<Complex = T>>() {
    let pool = lanes_pool();
    let exec = &mut Exec::serial();
    let pooled = &mut pool_token(&pool);
    let (zero, one) = (c(0.0, 0.0), c(1.0, 0.0));
    let no_gauge = Error::NonFinite {
        op: Op::Eig,
        role: NonFiniteRole::EigenvectorColumn,
    };
    let bits = |v: &[T]| format!("{v:?}");

    // The bad column is the last one: every earlier column must still be untouched.
    for bad in [
        [zero, zero],
        [c(f64::INFINITY, 0.0), one],
        [one, c(0.0, f64::NEG_INFINITY)],
        [c(f64::NAN, 0.0), one],
        [zero, c(0.0, f64::NAN)],
    ] {
        let good = [c(3.0, 0.0), c(4.0, 0.0)];
        let columns = [good, good, good, bad];
        let mut vectors = narrow::<T>(columns.as_flattened());
        let before = bits(&vectors);
        for exec in [&mut *exec, &mut *pooled] {
            let result = normalize_eig_vectors(Op::Eig, &mut vectors, 2, 2, exec);
            assert_eq!(result.as_ref(), Err(&no_gauge));
            assert_eq!(bits(&vectors), before);
        }
    }
    assert_eq!(
        no_gauge.to_string(),
        "eig encountered non-finite eigenvector column"
    );

    let mut short = narrow::<T>(&[c(2.0, 0.0), zero]);
    let error = normalize_eig_vectors(Op::Eig, &mut short, 2, 2, exec).unwrap_err();
    assert!(error.to_string().contains("8 needed"), "{error}");
    assert_eq!(short, narrow::<T>(&[c(2.0, 0.0), zero]));
    for (n, batch) in [(0, 1), (usize::MAX, 1), (2, usize::MAX)] {
        let result = normalize_eig_vectors(Op::Eig, &mut short, n, batch, exec);
        assert!(matches!(result, Err(Error::InvalidArgument { .. })));
    }

    // Only the first `batch` blocks are touched; no blocks is no work.
    let mut long = narrow::<T>(&[c(2.0, 0.0), zero]);
    normalize_eig_vectors(Op::Eig, &mut long, 1, 1, exec).unwrap();
    assert_eq!(long, narrow::<T>(&[one, zero]));
    normalize_eig_vectors(Op::Eig, &mut long[..0], 2, 0, exec).unwrap();
}

#[test]
fn a_column_without_a_unit_gauge_is_refused_before_any_write() {
    refused_columns::<Complex32>();
    refused_columns::<Complex64>();
}
