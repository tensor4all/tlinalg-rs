//! The compact Householder state operations: append, from-factors, `R`, `Q` columns and `Q B`.
//!
//! The first part is `tenferro-linalg`'s `tests/integration/householder_qr.rs` (and the from-factors
//! reconstruction of its `faer_linalg/tests.rs`) on slices, with the same inputs and tolerances. The
//! second part holds the moved code to the host composition it replaces, bit for bit, and covers
//! what only this crate has: batches, borrowed workspaces and lanes.

mod common;

use core::mem::MaybeUninit;
use core::ops::Range;

use common::*;
use num_complex::{Complex32, Complex64};
use strided_view::RawStridedRef;
use tcontract_exec::batch::BatchStrategy;
use tcontract_exec::{BatchPolicy, Exec};
use tlinalg::householder::{
    append, append_into, append_workspace, apply_q_left, apply_q_left_into, apply_q_left_workspace,
    apply_reflectors, compact_factor, extract_r, extract_r_into, from_factors, from_factors_into,
    from_factors_workspace, q_columns, q_columns_into, q_columns_workspace, AppendShape,
    FromFactorsShape, ReflectorShape,
};
use tlinalg::{Error, FaerScalar, Op};

/// A batch of compact states and its shape, driven through the `Vec` entries.
#[derive(Clone, Debug, PartialEq)]
struct State<T> {
    rows: usize,
    cols: usize,
    batch: usize,
    packed: Vec<T>,
    coeff: Vec<T>,
}

impl<T: FaerScalar + TestScalar> State<T> {
    fn factor(a: &[T], rows: usize, cols: usize, batch: usize, exec: &mut Exec<'_>) -> Self {
        let (mut packed, mut coeff) = (a.to_vec(), Vec::new());
        let op = Op::HouseholderQr;
        compact_factor(op, rows, cols, batch, &mut packed, &mut coeff, exec).unwrap();
        Self {
            rows,
            cols,
            batch,
            packed,
            coeff,
        }
    }

    fn of(a: &[T], rows: usize, cols: usize) -> Self {
        Self::factor(a, rows, cols, 1, &mut Exec::serial())
    }

    fn from_factors(q: &[T], r: &[T], shape: FromFactorsShape) -> tlinalg::Result<Self> {
        let (mut packed, mut coeff) = (Vec::new(), Vec::new());
        let (op, exec) = (Op::HouseholderQrFromFactors, &mut Exec::serial());
        from_factors(op, shape, 1, q, r, &mut packed, &mut coeff, exec)?;
        Ok(Self {
            rows: shape.rows,
            cols: shape.cols,
            batch: 1,
            packed,
            coeff,
        })
    }

    fn append(&self, block: &[T], block_cols: usize, exec: &mut Exec<'_>) -> Self {
        let shape = AppendShape {
            rows: self.rows,
            cols: self.cols,
            block_cols,
        };
        let (mut packed, mut coeff) = (Vec::new(), Vec::new());
        append(
            Op::HouseholderQrAppend,
            shape,
            self.batch,
            &self.packed,
            &self.coeff,
            block,
            &mut packed,
            &mut coeff,
            exec,
        )
        .unwrap();
        Self {
            cols: self.cols + block_cols,
            packed,
            coeff,
            ..*self
        }
    }

    fn appended(&self, block: &[T], block_cols: usize) -> Self {
        self.append(block, block_cols, &mut Exec::serial())
    }

    fn r(&self, positive: bool) -> Vec<T> {
        let (mut r, exec) = (Vec::new(), &mut Exec::serial());
        let (rows, cols, batch) = (self.rows, self.cols, self.batch);
        let op = Op::HouseholderQrR;
        extract_r(op, rows, cols, batch, &self.packed, positive, &mut r, exec).unwrap();
        r
    }

    fn try_q(&self, columns: Range<usize>, positive: bool) -> tlinalg::Result<Vec<T>> {
        let (mut q, exec) = (Vec::new(), &mut Exec::serial());
        q_columns(
            Op::HouseholderQrQColumns,
            self.rows,
            self.cols,
            columns,
            self.batch,
            &self.packed,
            &self.coeff,
            positive,
            &mut q,
            exec,
        )?;
        Ok(q)
    }

    fn q(&self, columns: Range<usize>, positive: bool) -> Vec<T> {
        self.try_q(columns, positive).unwrap()
    }

    fn try_apply(&self, block: &[T], width: usize, positive: bool) -> tlinalg::Result<Vec<T>> {
        let (mut product, exec) = (Vec::new(), &mut Exec::serial());
        apply_q_left(
            Op::HouseholderQrApplyQLeft,
            self.rows,
            self.cols,
            width,
            self.batch,
            &self.packed,
            &self.coeff,
            block,
            positive,
            &mut product,
            exec,
        )?;
        Ok(product)
    }

    fn apply(&self, block: &[T], width: usize, positive: bool) -> Vec<T> {
        self.try_apply(block, width, positive).unwrap()
    }
}

/// The largest elementwise error, absolute as in the host suite.
fn assert_max_error<T: TestScalar>(actual: &[T], expected: &[T], tolerance: f64, what: &str) {
    assert_eq!(actual.len(), expected.len(), "{what}: length");
    let mut error = 0.0_f64;
    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        let residual = (actual.to_c64() - expected.to_c64()).norm();
        assert!(
            residual.is_finite(),
            "{what}: non-finite error {residual} at index {index}"
        );
        assert!(
            residual < tolerance,
            "{what}: error {residual} at index {index} exceeds {tolerance}"
        );
        error = error.max(residual);
    }
    assert!(error < tolerance, "{what}: maximum error {error}");
}

fn product<T: TestScalar>(a: &[T], rows: usize, inner: usize, b: &[T], cols: usize) -> Vec<T> {
    narrow(&matmul(&widen(a), &widen(b), rows, inner, cols))
}

fn values<T: TestScalar>(parts: &[(f64, f64)]) -> Vec<T> {
    parts
        .iter()
        .map(|&(re, im)| T::from_c64(Complex64::new(re, im)))
        .collect()
}

// ---------------------------------------------------------------------------------------------
// The host suite's numerics
// ---------------------------------------------------------------------------------------------

fn factor_reconstructs<T: TestScalar + FaerScalar>() {
    let a = values::<T>(&[1.0, 2.0, 3.0, 2.0, -1.0, 4.0].map(|x| (x, 0.0)));
    let state = State::of(&a, 3, 2);
    let rebuilt = product(&state.q(0..2, false), 3, 2, &state.r(false), 2);
    assert_max_error(&rebuilt, &a, 2.0e-5, "reconstruction");
}
for_each_scalar!(factor, factor_reconstructs);

fn append_reconstructs<T: TestScalar + FaerScalar>() {
    let a = values::<T>(&[(1.0, 0.5), (2.0, -1.0), (3.0, 0.25)]);
    let b = values::<T>(&[(0.5, -0.75), (-1.0, 0.5), (2.0, 1.25)]);
    let state = State::of(&a, 3, 1).appended(&b, 1);
    let rebuilt = product(&state.q(0..2, false), 3, 2, &state.r(false), 2);
    assert_max_error(&rebuilt, &[a, b].concat(), 2.0e-5, "append reconstruction");
}
for_each_scalar!(append_column, append_reconstructs);

#[test]
fn tall_append_to_a_square_state_reconstructs() {
    let a = [1.0_f64, 2.0, 3.0, 4.0, 2.0, 0.0, 1.0, 3.0];
    let b = [3.0_f64, -1.0, 2.0, 1.0, 0.5, 2.0, -2.0, 4.0];
    let state = State::of(&a, 4, 2).appended(&b, 2);
    let rebuilt = product(&state.q(0..4, false), 4, 4, &state.r(false), 4);
    assert_max_error(&rebuilt, &[a, b].concat(), 1.0e-10, "reconstruction");
}

#[test]
fn rank_deficient_empty_append_and_tall_to_wide_transition_reconstruct() {
    let a = [1.0_f64, 2.0, 3.0, 2.0, 4.0, 6.0];
    let b = [0.0_f64, 1.0, -1.0, 2.0, 0.5, 3.0];
    let first = State::of(&a, 3, 2);
    let unchanged = first.appended(&[], 0);
    assert_eq!(unchanged, first, "an empty block copies the state");
    let state = unchanged.appended(&b, 2);
    let rebuilt = product(&state.q(0..3, false), 3, 3, &state.r(false), 4);
    assert_max_error(&rebuilt, &[a, b].concat(), 1.0e-10, "reconstruction");
}

#[test]
fn from_factors_reconstructs() {
    let q = [1.0_f64, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 1.0];
    let r = [2.0_f64, 0.0, 3.0, 1.0, 4.0, 2.0];
    let shape = FromFactorsShape {
        rows: 4,
        q_cols: 2,
        cols: 3,
    };
    let state = State::from_factors(&q, &r, shape).unwrap();
    let rebuilt = product(&state.q(0..3, false), 4, 3, &state.r(false), 3);
    assert_max_error(&rebuilt, &product(&q, 4, 2, &r, 3), 1.0e-10, "Q R");
}

#[test]
fn from_factors_requires_upper_trapezoidal_r() {
    let q = [1.0_f64, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 1.0];
    let shape = FromFactorsShape {
        rows: 4,
        q_cols: 2,
        cols: 2,
    };
    for below in [1.0, f64::NAN] {
        let error = State::from_factors(&q, &[2.0, below, 3.0, 4.0], shape).unwrap_err();
        assert!(
            matches!(&error, Error::InvalidArgument { op: Op::HouseholderQrFromFactors, detail, .. }
                if detail == "R must be upper trapezoidal"),
            "{error}"
        );
    }
    // A Q wider than the product.
    let shape = FromFactorsShape {
        rows: 1,
        q_cols: 2,
        cols: 2,
    };
    let error = State::from_factors(&[1.0, 1.0], &[1.0, 0.0, 1.0, 1.0], shape).unwrap_err();
    assert!(matches!(error, Error::InvalidArgument { .. }), "{error}");
}

/// A tall, full-column-rank sample whose complement is two-dimensional.
fn tall_sample(m: usize, n: usize) -> Vec<f64> {
    (0..m * n)
        .map(|index| {
            let row = (index % m) as f64;
            let col = (index / m) as f64;
            1.0 + row * 1.25 - col * 0.5 + row * col * 0.125
        })
        .collect()
}

fn dot(left: &[f64], right: &[f64]) -> f64 {
    left.iter().zip(right).map(|(l, r)| l * r).sum()
}

#[test]
fn full_q_columns_are_orthonormal_and_complete_the_thin_factor() {
    let (m, n) = (5, 3);
    let data = tall_sample(m, n);
    let state = State::of(&data, m, n);
    let full = state.q(0..m, false);
    let column = |col: usize| &full[col * m..(col + 1) * m];
    for left in 0..m {
        for right in 0..m {
            let expected = if left == right { 1.0 } else { 0.0 };
            let inner = dot(column(left), column(right));
            assert!((inner - expected).abs() < 1.0e-10, "({left}, {right})");
        }
    }
    assert_max_error(&state.q(0..n, false), &full[..m * n], 1.0e-10, "thin Q");
    // The complement is the input's left nullspace, and is reachable directly.
    for col in n..m {
        for input in data.chunks_exact(m) {
            assert!(dot(input, column(col)).abs() < 1.0e-10, "column {col}");
        }
    }
    let complement = state.q(n..m, false);
    assert_max_error(&complement, &full[n * m..], 1.0e-10, "complement");
}

#[test]
fn the_positive_gauge_fixes_only_the_thin_columns() {
    let (m, n) = (4, 2);
    let state = State::of(&tall_sample(m, n), m, n);
    let (raw, gauged) = (state.q(0..m, false), state.q(0..m, true));
    assert_max_error(&gauged[n * m..], &raw[n * m..], 1.0e-10, "complement");
    for column in gauged.chunks_exact(m) {
        assert!((dot(column, column) - 1.0).abs() < 1.0e-10);
    }
}

/// A `1 x 2` state `[diagonal, 2]` through both gauges at an overflowing or subnormal diagonal.
fn complex_gauge_at_edge<T: TestScalar + FaerScalar>(diagonal: T, overflows: bool) {
    let two = T::from_c64(Complex64::new(2.0, 0.0));
    let a = [diagonal, two];
    let state = State::of(&a, 1, 2);

    // Ungauged: the finite diagonal is preserved, not cleared.
    let raw_q = state.q(0..1, false);
    let raw_r = state.r(false);
    assert_eq!((raw_q.len(), raw_r.len()), (1, 2));
    let raw_q = raw_q[0].to_c64();
    let raw_r = raw_r[0].to_c64();
    assert!(raw_q.re.is_finite() && raw_q.im.is_finite(), "{raw_q}");
    assert!((raw_q.norm() - 1.0).abs() <= T::TOL, "{raw_q}");
    assert_eq!(raw_r.re.to_bits(), diagonal.to_c64().re.to_bits());
    assert_eq!(raw_r.im.to_bits(), diagonal.to_c64().im.to_bits());
    assert!(raw_r.re.is_finite() && raw_r.im.is_finite(), "{raw_r}");
    assert!(raw_r.norm() > 0.0, "{raw_r}");

    // Positive gauge: `q` is finite and unitary, `r` keeps a finite nonzero row (infinite
    // diagonal where the true magnitude overflows).
    let q = state.q(0..1, true);
    let r = state.r(true);
    let q = q[0].to_c64();
    let diag = r[0].to_c64();
    let right = r[1].to_c64();
    assert!(q.re.is_finite() && q.im.is_finite(), "{q}");
    assert!((q.norm() - 1.0).abs() <= T::TOL, "{q}");
    if overflows {
        assert!(
            diag.re.is_infinite() && diag.re > 0.0 && diag.im == 0.0,
            "{diag}"
        );
    } else {
        assert!(
            diag.re.is_finite() && diag.re > 0.0 && diag.im == 0.0,
            "{diag}"
        );
    }
    assert!(right.re.is_finite() && right.im.is_finite(), "{right}");

    // `Q B` takes the same phase as the `Q` columns.
    let one = T::from_c64(Complex64::new(1.0, 0.0));
    let applied = state.apply(&[one], 1, true);
    assert_max_error(&applied, &[state.q(0..1, true)[0]], T::TOL, "Q B");
}

/// A `2 x 1` column whose head and tail are subnormal keeps a nonzero diagonal and a finite `Q`.
fn subnormal_column_with_tail_is_preserved<T: TestScalar + FaerScalar>(tiny: T) {
    let a = [tiny, tiny];
    let state = State::of(&a, 2, 1);
    let raw_r = state.r(false);
    assert!(raw_r[0].to_c64().norm() > 0.0, "{:?}", raw_r[0]);
    let q = state.q(0..1, true);
    let r = state.r(true);
    let norm: f64 = q.iter().map(|value| value.to_c64().norm_sqr()).sum();
    assert!((norm - 1.0).abs() <= T::TOL, "{norm}");
    assert!(q.iter().all(|value| {
        let value = value.to_c64();
        value.re.is_finite() && value.im.is_finite()
    }));
    let diag = r[0].to_c64();
    assert!(
        diag.re.is_finite() && diag.re > 0.0 && diag.im == 0.0,
        "{diag}"
    );
}

/// A tiny-normal head below `MIN_POSITIVE / EPSILON` with a subnormal tail keeps the tail's
/// contribution instead of falling back to the identity reflector.
fn tiny_normal_head_with_subnormal_tail_is_preserved<T: TestScalar + FaerScalar>(
    head: T,
    tail: T,
    expected_r: f64,
) {
    let state = State::of(&[head, tail], 2, 1);
    let r = state.r(true);
    let diag = r[0].to_c64();
    assert!(
        diag.re.is_finite() && diag.re > 0.0 && diag.im == 0.0,
        "{diag}"
    );
    assert!(
        (diag.re - expected_r).abs() <= T::TOL * expected_r,
        "{diag} vs {expected_r:e}"
    );
    let q = state.q(0..1, true);
    let (q0, q1) = (q[0].to_c64(), q[1].to_c64());
    let (head, tail) = (head.to_c64(), tail.to_c64());
    assert!((q0 - head / expected_r).norm() <= T::TOL, "{q0}");
    assert!((q1 - tail / expected_r).norm() <= T::TOL, "{q1}");
    assert!(
        (q0.norm_sqr() + q1.norm_sqr() - 1.0).abs() <= 4.0 * T::TOL,
        "unit Q column"
    );
}

/// The Householder state and dense `Qr` agree on the overflowing `1 x 2` diagonal.
fn state_agrees_with_dense_qr_on_overflow<T: TestScalar + FaerScalar>(diagonal: T) {
    let two = T::from_c64(Complex64::new(2.0, 0.0));
    let a = [diagonal, two];
    let state = State::of(&a, 1, 2);
    let state_q = state.q(0..1, true);
    let state_r = state.r(true);
    let view = RawStridedRef::new(&a, &[1, 2], &[1, 1], 0).unwrap();
    let (mut dense_q, mut dense_r) = (Vec::new(), Vec::new());
    let exec = &mut Exec::serial();
    tlinalg::qr::qr_positive(Op::Qr, view, &mut dense_q, &mut dense_r, exec).unwrap();
    assert_max_error(&state_q, &dense_q, T::TOL, "Q");
    assert_eq!(state_r[0].to_c64().re, f64::INFINITY);
    assert_eq!(dense_r[0].to_c64().re, f64::INFINITY);
    assert_max_error(&state_r[1..], &dense_r[1..], T::TOL, "R row");
}

#[test]
fn real_householder_state_preserves_a_subnormal_diagonal() {
    fn check<T: TestScalar + FaerScalar>(tiny: T) {
        let two = T::from_c64(Complex64::new(2.0, 0.0));
        let state = State::of(&[tiny, two], 1, 2);
        assert_eq!(state.r(false)[0].to_c64().re, tiny.to_c64().re);
        assert_eq!(state.r(true)[0].to_c64().re, tiny.to_c64().re);
        assert_eq!(state.q(0..1, true)[0].to_c64().re, 1.0);
    }
    check(f64::from_bits(1));
    check(f32::from_bits(1));
    subnormal_column_with_tail_is_preserved(f64::from_bits(1));
    subnormal_column_with_tail_is_preserved(f32::from_bits(1));
    tiny_normal_head_with_subnormal_tail_is_preserved(
        f64::MIN_POSITIVE,
        0.75 * f64::MIN_POSITIVE,
        1.25 * f64::MIN_POSITIVE,
    );
    tiny_normal_head_with_subnormal_tail_is_preserved(
        f32::MIN_POSITIVE,
        0.75 * f32::MIN_POSITIVE,
        1.25 * f32::MIN_POSITIVE as f64,
    );
}

#[test]
fn c64_householder_state_handles_overflow_and_subnormal_diagonals() {
    let tiny = f64::from_bits(1);
    let overflow = Complex64::new(1.5e308, 1.5e308);
    complex_gauge_at_edge(overflow, true);
    complex_gauge_at_edge(Complex64::new(tiny, tiny), false);
    subnormal_column_with_tail_is_preserved(Complex64::new(tiny, tiny));
    tiny_normal_head_with_subnormal_tail_is_preserved(
        Complex64::new(f64::MIN_POSITIVE, 0.0),
        Complex64::new(0.75 * f64::MIN_POSITIVE, 0.0),
        1.25 * f64::MIN_POSITIVE,
    );
    state_agrees_with_dense_qr_on_overflow(overflow);
}

#[test]
fn c32_householder_state_handles_overflow_and_subnormal_diagonals() {
    let tiny = f32::from_bits(1);
    let overflow = Complex32::new(3.0e38, 3.0e38);
    complex_gauge_at_edge(overflow, true);
    complex_gauge_at_edge(Complex32::new(tiny, tiny), false);
    subnormal_column_with_tail_is_preserved(Complex32::new(tiny, tiny));
    tiny_normal_head_with_subnormal_tail_is_preserved(
        Complex32::new(f32::MIN_POSITIVE, 0.0),
        Complex32::new(0.75 * f32::MIN_POSITIVE, 0.0),
        1.25 * f32::MIN_POSITIVE as f64,
    );
    state_agrees_with_dense_qr_on_overflow(overflow);
}

#[test]
fn square_wide_and_empty_q_ranges_have_their_shapes() {
    let square = State::of(&tall_sample(3, 3), 3, 3);
    assert_eq!(square.q(0..3, false).len(), 9);
    assert!(square.q(2..2, false).is_empty());
    let wide = State::of(&tall_sample(2, 4), 2, 4);
    assert_eq!(wide.q(0..2, false).len(), 4);
}

#[test]
fn q_column_ranges_past_the_full_width_are_rejected() {
    let state = State::of(&tall_sample(4, 2), 4, 2);
    // `Range` is built explicitly: a literal `3..1` trips the reversed-empty-range lint.
    for range in [0..5, Range { start: 3, end: 1 }] {
        let error = state.try_q(range, false).unwrap_err();
        assert!(format!("{error}").contains("range"), "{error}");
    }
}

/// A deterministic dense sample with full column rank for the `Q B` checks.
fn apply_sample<T: TestScalar>(rows: usize, cols: usize) -> Vec<T> {
    (0..rows * cols)
        .map(|index| {
            let re = ((index * 37) % 101) as f64 / 17.0 - 2.5;
            let im = ((index * 53) % 89) as f64 / 23.0 - 1.9;
            T::from_c64(Complex64::new(re, im))
        })
        .collect()
}

fn apply_matches_explicit_thin_q<T: TestScalar + FaerScalar>() {
    // `T::TOL` is the host suite's tolerance: 1e-4 in single and 1e-10 in double precision.
    let width = 3;
    for (rows, cols) in [(5, 3), (3, 5), (4, 4)] {
        let k = rows.min(cols);
        let input = apply_sample::<T>(rows, cols);
        let block = apply_sample::<T>(k, width);
        let state = State::of(&input, rows, cols);
        for positive in [false, true] {
            let q = state.q(0..k, positive);
            let r = state.r(positive);
            let applied = state.apply(&block, width, positive);
            let explicit = product(&q, rows, k, &block, width);
            assert_max_error(&applied, &explicit, T::TOL, "Q B");
            let rebuilt = state.apply(&r, cols, positive);
            assert_max_error(&rebuilt, &input, T::TOL, "Q R");
            if positive {
                for diagonal in (0..k).map(|j| r[j + j * k].to_c64()) {
                    assert!(
                        diagonal.re >= 0.0 && diagonal.im.abs() < T::TOL,
                        "{diagonal}"
                    );
                }
            }
        }
    }
}
for_each_scalar!(apply, apply_matches_explicit_thin_q);

#[test]
fn apply_q_left_accepts_an_empty_block_and_rejects_a_malformed_one() {
    let state = State::of(&apply_sample::<f64>(5, 3), 5, 3);
    assert!(state.apply(&[], 0, false).is_empty());
    let error = state.try_apply(&[1.0; 4], 1, false).unwrap_err();
    assert!(format!("{error}").contains("apply_q_left"), "{error}");
    assert!(matches!(error, Error::Inconsistent { .. }), "{error}");
}

fn svd(a: &[f64], rows: usize, cols: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let (dims, strides) = ([rows, cols], [1, rows as isize]);
    let view = RawStridedRef::new(a, &dims, &strides, 0).unwrap();
    let (mut u, mut s, mut vh) = (Vec::new(), Vec::new(), Vec::new());
    let exec = &mut Exec::serial();
    tlinalg::svd::svd(Op::Svd, view, false, &mut u, &mut s, &mut vh, exec).unwrap();
    (u, s, vh)
}

/// `(Q U_R[:, :w]) diag(s[:w]) Vᴴ[:w, :]` equals the leading part of the thin SVD of `data`.
fn check_truncated_composition(data: &[f64], rows: usize, cols: usize) {
    let truncated = |u: &[f64], s: &[f64], vh: &[f64], width: usize| {
        let us: Vec<f64> = (0..rows * width).map(|i| u[i] * s[i / rows]).collect();
        let leading: Vec<f64> = (0..width * cols)
            .map(|i| vh[(i % width) + (i / width) * cols])
            .collect();
        product(&us, rows, width, &leading, cols)
    };
    let state = State::of(data, rows, cols);
    let (u_r, s_r, vh_r) = svd(&state.r(false), cols, cols);
    let (u, s, vh) = svd(data, rows, cols);
    for width in [1, cols / 2, cols] {
        let left = state.apply(&u_r[..cols * width], width, false);
        let composed = truncated(&left, &s_r, &vh_r, width);
        let reference = truncated(&u, &s, &vh, width);
        assert_max_error(&composed, &reference, 1.0e-9, "truncated reconstruction");
        for (i, a) in left.chunks_exact(rows).enumerate() {
            for (j, b) in left.chunks_exact(rows).enumerate() {
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!((dot(a, b) - expected).abs() < 1.0e-10);
            }
        }
    }
    assert_max_error(&s_r, &s, 1.0e-10, "singular values");
}

#[test]
fn a_truncated_svd_through_apply_q_left_matches_the_thin_svd() {
    for ratio in [2, 4, 8] {
        let (long, short) = (4 * ratio, 4);
        check_truncated_composition(&apply_sample::<f64>(long, short), long, short);
        // A wide input reaches the same path through its adjoint, which is tall.
        let wide = apply_sample::<f64>(short, long);
        let adjoint: Vec<f64> = (0..long * short)
            .map(|index| wide[(index / long) + (index % long) * short])
            .collect();
        check_truncated_composition(&adjoint, long, short);
    }
}

// ---------------------------------------------------------------------------------------------
// The host composition, bit for bit
// ---------------------------------------------------------------------------------------------

/// Bit patterns, so `-0.0` and `0.0` differ.
fn bits<T: TestScalar>(values: &[T]) -> Vec<(u64, u64)> {
    values
        .iter()
        .map(|value| value.to_c64())
        .map(|value| (value.re.to_bits(), value.im.to_bits()))
        .collect()
}

fn assert_same<T: TestScalar + FaerScalar>(got: &State<T>, want: &State<T>, what: &str) {
    assert_eq!(bits(&got.packed), bits(&want.packed), "{what}: packed");
    assert_eq!(bits(&got.coeff), bits(&want.coeff), "{what}: coefficients");
}

/// `append_2d` as `tenferro-linalg` composed it from the two reflector kernels.
fn host_append<T: TestScalar + FaerScalar>(
    state: &State<T>,
    block: &[T],
    block_cols: usize,
    exec: &mut Exec<'_>,
) -> State<T> {
    let (rows, cols) = (state.rows, state.cols);
    let k = rows.min(cols);
    let mut transformed = block.to_vec();
    let shape = ReflectorShape {
        rows,
        a_cols: cols,
        cols: block_cols,
        k,
    };
    let (op, a, coeff) = (Op::HouseholderQr, &state.packed, &state.coeff);
    apply_reflectors(op, shape, 1, a, coeff, &mut transformed, true, exec).unwrap();
    let trailing: Vec<T> = (0..block_cols)
        .flat_map(|col| transformed[col * rows + k..(col + 1) * rows].to_vec())
        .collect();
    let below = State::factor(&trailing, rows - k, block_cols, 1, exec);
    let mut packed = state.packed.clone();
    for col in 0..block_cols {
        packed.extend(&transformed[col * rows..col * rows + k]);
        packed.extend(&below.packed[col * (rows - k)..(col + 1) * (rows - k)]);
    }
    State {
        cols: cols + block_cols,
        packed,
        coeff: [&coeff[..], &below.coeff].concat(),
        ..*state
    }
}

/// Shapes `(rows, cols, block_cols)`: tall, tall to wide, already wide, square, blocked, and empty
/// in every dimension.
const APPENDS: [(usize, usize, usize); 9] = [
    (7, 3, 2),
    (5, 3, 4),
    (3, 5, 2),
    (4, 4, 1),
    (96, 40, 40),
    (5, 0, 2),
    (5, 2, 0),
    (0, 2, 1),
    (1, 1, 1),
];

fn append_is_the_host_composition<T: TestScalar + FaerScalar>() {
    for (rows, cols, block_cols) in APPENDS {
        let state = State::of(&matrix::<T>(rows, cols, 1), rows, cols);
        let block = matrix::<T>(rows, block_cols, 2);
        let want = host_append(&state, &block, block_cols, &mut Exec::serial());
        let got = state.appended(&block, block_cols);
        assert_same(&got, &want, &format!("{rows}x({cols}+{block_cols})"));
    }
}
for_each_scalar!(append_bits, append_is_the_host_composition);

/// On a team each stage has the width it had in the host, so the bits are still the same.
#[test]
fn append_on_a_team_is_the_host_composition() {
    let pool = threadteam::Pool::builder()
        .threads(3)
        .acquire_timeout(std::time::Duration::from_secs(30))
        .build()
        .unwrap();
    let team = pool.into_team(3).unwrap_or_else(|_| panic!("an idle pool"));
    for policy in [
        BatchPolicy::default(),
        BatchPolicy::new(BatchStrategy::Inner),
    ] {
        let exec = &mut Exec::from_token(team.exec(3), None, policy);
        let (rows, cols, block_cols) = (300, 40, 24);
        let a = matrix::<Complex64>(rows, cols, 1);
        let block = matrix::<Complex64>(rows, block_cols, 2);
        let state = State::factor(&a, rows, cols, 1, exec);
        let want = host_append(&state, &block, block_cols, exec);
        let got = state.append(&block, block_cols, exec);
        assert_same(&got, &want, "team");
    }
}

fn from_factors_is_the_folded_state<T: TestScalar + FaerScalar>() {
    for (rows, q_cols, cols) in [
        (6, 3, 5),
        (6, 3, 3),
        (3, 3, 5),
        (4, 1, 2),
        (70, 40, 50),
        (3, 0, 2),
        (0, 0, 0),
    ] {
        let q = matrix::<T>(rows, q_cols, 1);
        let mut r = matrix::<T>(q_cols, cols, 2);
        for col in 0..cols {
            for row in (col + 1).min(q_cols)..q_cols {
                r[row + col * q_cols] = T::default();
            }
        }
        let shape = FromFactorsShape { rows, q_cols, cols };
        let what = format!("{rows}x{q_cols}x{cols}");
        let state = State::from_factors(&q, &r, shape).unwrap();
        // The reflectors are those of `Q`, padded with zeros.
        let q_state = State::of(&q, rows, q_cols);
        for col in 0..cols {
            for row in col + 1..rows {
                let want = if col < q_cols {
                    q_state.packed[row + col * rows]
                } else {
                    T::default()
                };
                let got = state.packed[row + col * rows];
                // Below `Q`'s columns, rows above `q_cols` hold the folded `R`.
                if col < q_cols || row >= q_cols {
                    assert_eq!(bits(&[got]), bits(&[want]), "{what} ({row}, {col})");
                }
            }
        }
        let mut coeff = q_state.coeff;
        coeff.resize(rows.min(cols), T::default());
        assert_eq!(bits(&state.coeff), bits(&coeff), "{what} coefficients");
        let k = rows.min(cols);
        let rebuilt = product(&state.q(0..k, false), rows, k, &state.r(false), cols);
        let want = matmul(&widen(&q), &widen(&r), rows, q_cols, cols);
        assert_close(&widen(&rebuilt), &want, T::TOL, &what);
    }
}
for_each_scalar!(from_factors_state, from_factors_is_the_folded_state);

/// The gauge multiplies whole rows and columns by the host's phase, signed zeros included, and
/// leaves a zero diagonal alone.
fn the_gauge_is_the_host_phase<T: TestScalar + FaerScalar>() {
    let (rows, cols) = (4, 3);
    let mut a = matrix::<T>(rows, cols, 3);
    // A zero column has a zero diagonal entry.
    a[rows..2 * rows].fill(T::default());
    let state = State::of(&a, rows, cols);
    let (raw_r, raw_q) = (state.r(false), state.q(0..rows, false));
    let (r, q) = (state.r(true), state.q(0..rows, true));
    for j in 0..cols {
        let diagonal = raw_r[j + j * cols].to_c64();
        let norm = diagonal.norm();
        let phase = if norm == 0.0 {
            Complex64::new(1.0, 0.0)
        } else {
            diagonal / norm
        };
        for col in 0..cols {
            let want = raw_r[j + col * cols].to_c64() * phase.conj();
            let got = r[j + col * cols].to_c64();
            assert!((got - want).norm() < T::TOL, "R ({j}, {col})");
        }
        for row in 0..rows {
            let want = raw_q[row + j * rows].to_c64() * phase;
            assert!((q[row + j * rows].to_c64() - want).norm() < T::TOL);
        }
    }
    if !T::COMPLEX {
        // The sign is applied to the whole row, so a negative one turns its zeros into `-0.0`.
        assert!(raw_r[0].to_c64().re < 0.0 && raw_r[2].to_c64().re == 0.0);
        let negative = (0..cols).find(|&j| j > 0 && raw_r[j + j * cols].to_c64().re < 0.0);
        let j = negative.expect("a negative diagonal below the first row");
        assert!(r[j].to_c64().re.is_sign_negative());
    }
}
for_each_scalar!(gauge, the_gauge_is_the_host_phase);

// ---------------------------------------------------------------------------------------------
// Batches, lanes and borrowed workspaces
// ---------------------------------------------------------------------------------------------

fn uninit<T>(len: usize) -> Vec<MaybeUninit<T>> {
    (0..len).map(|_| MaybeUninit::uninit()).collect()
}

/// Read a buffer a `*_into` call returned `Ok` for.
fn written<T: Copy>(buf: &[MaybeUninit<T>]) -> Vec<T> {
    // SAFETY: the driver rejects an item that did not fill its output, so `Ok` means every element
    // was written.
    buf.iter()
        .map(|value| unsafe { value.assume_init() })
        .collect()
}

/// Every operation of `batch` items at once gives the bits of one call per item, on one lane and on
/// several, from workspaces of exactly the queried size at an odd offset.
fn batches_match_single_calls<T: TestScalar + FaerScalar>() {
    let pool = lanes_pool();
    let (rows, cols, block_cols, batch) = (6, 3, 2, 5);
    let new_cols = cols + block_cols;
    let a = tlinalg_testkit::batch_of::<T>(rows, cols, batch, 1);
    let b = tlinalg_testkit::batch_of::<T>(rows, block_cols, batch, 9);
    let c = tlinalg_testkit::batch_of::<T>(new_cols, 2, batch, 17);
    let mut r = tlinalg_testkit::batch_of::<T>(cols, 4, batch, 21);
    for (index, value) in r.iter_mut().enumerate() {
        if index % cols > (index / cols) % 4 {
            *value = T::default();
        }
    }
    let item = |data: &[T], len: usize, index: usize| data[index * len..(index + 1) * len].to_vec();
    let singles: Vec<State<T>> = (0..batch)
        .map(|i| {
            State::of(&item(&a, rows * cols, i), rows, cols)
                .appended(&item(&b, rows * block_cols, i), block_cols)
        })
        .collect();
    let factor_shape = FromFactorsShape {
        rows,
        q_cols: cols,
        cols: 4,
    };
    let imported: Vec<State<T>> = (0..batch)
        .map(|i| {
            let (q, r) = (item(&a, rows * cols, i), item(&r, cols * 4, i));
            State::from_factors(&q, &r, factor_shape).unwrap()
        })
        .collect();
    let all = |per_item: &dyn Fn(&State<T>, usize) -> Vec<T>, states: &[State<T>]| -> Vec<T> {
        states
            .iter()
            .enumerate()
            .flat_map(|(index, state)| per_item(state, index))
            .collect()
    };

    let run = |exec: &mut Exec<'_>, what: &str| {
        let old = State::factor(&a, rows, cols, batch, exec);
        let shape = AppendShape {
            rows,
            cols,
            block_cols,
        };
        let bytes = append_workspace::<T>(shape, batch, exec).unwrap();
        let mut ws = uninit::<u8>(bytes + 3);
        let mut packed = uninit::<T>(rows * new_cols * batch);
        let mut coeff = uninit::<T>(new_cols * batch);
        let op = Op::HouseholderQrAppend;
        let (p, k, out) = (&old.packed, &old.coeff, &mut packed);
        append_into(
            op,
            shape,
            batch,
            p,
            k,
            &b,
            out,
            &mut coeff,
            &mut ws[3..],
            exec,
        )
        .unwrap();
        let (packed, coeff) = (written(&packed), written(&coeff));
        assert_eq!(
            bits(&packed),
            bits(&all(&|s, _| s.packed.clone(), &singles)),
            "{what}"
        );
        assert_eq!(
            bits(&coeff),
            bits(&all(&|s, _| s.coeff.clone(), &singles)),
            "{what}"
        );

        let mut out = uninit::<T>(new_cols * new_cols * batch);
        let op = Op::HouseholderQrR;
        extract_r_into(op, rows, new_cols, batch, &packed, true, &mut out, exec).unwrap();
        assert_eq!(
            bits(&written(&out)),
            bits(&all(&|s, _| s.r(true), &singles)),
            "{what}: R"
        );

        let bytes = q_columns_workspace::<T>(rows, new_cols, 1..rows, batch, exec).unwrap();
        let mut ws = uninit::<u8>(bytes + 3);
        let mut out = uninit::<T>(rows * (rows - 1) * batch);
        let op = Op::HouseholderQrQColumns;
        q_columns_into(
            op,
            rows,
            new_cols,
            1..rows,
            batch,
            &packed,
            &coeff,
            true,
            &mut out,
            &mut ws[3..],
            exec,
        )
        .unwrap();
        let want = all(&|s, _| s.q(1..rows, true), &singles);
        assert_eq!(bits(&written(&out)), bits(&want), "{what}: Q");

        let bytes = apply_q_left_workspace::<T>(rows, new_cols, 2, batch, exec).unwrap();
        let mut ws = uninit::<u8>(bytes + 3);
        let mut out = uninit::<T>(rows * 2 * batch);
        let op = Op::HouseholderQrApplyQLeft;
        apply_q_left_into(
            op,
            rows,
            new_cols,
            2,
            batch,
            &packed,
            &coeff,
            &c,
            true,
            &mut out,
            &mut ws[3..],
            exec,
        )
        .unwrap();
        let want = all(
            &|s, i| s.apply(&item(&c, new_cols * 2, i), 2, true),
            &singles,
        );
        assert_eq!(bits(&written(&out)), bits(&want), "{what}: Q B");

        let bytes = from_factors_workspace::<T>(factor_shape, batch, exec).unwrap();
        let mut ws = uninit::<u8>(bytes + 3);
        let mut packed = uninit::<T>(rows * 4 * batch);
        let mut coeff = uninit::<T>(4 * batch);
        let op = Op::HouseholderQrFromFactors;
        let (s, out, k) = (factor_shape, &mut packed, &mut coeff);
        from_factors_into(op, s, batch, &a, &r, out, k, &mut ws[3..], exec).unwrap();
        let want = all(&|s, _| s.packed.clone(), &imported);
        assert_eq!(bits(&written(&packed)), bits(&want), "{what}: from factors");
        let want = all(&|s, _| s.coeff.clone(), &imported);
        assert_eq!(bits(&written(&coeff)), bits(&want), "{what}: from factors");
    };
    run(&mut Exec::serial(), "serial");
    run(&mut pool_token(&pool), "lanes");
}
for_each_scalar!(batches, batches_match_single_calls);

/// An empty batch needs no workspace and writes nothing, whatever its extents.
#[test]
fn an_empty_batch_is_a_no_op() {
    let exec = &mut Exec::serial();
    let shape = AppendShape {
        rows: 1 << 40,
        cols: 1 << 40,
        block_cols: 1,
    };
    assert_eq!(append_workspace::<f64>(shape, 0, exec).unwrap(), 0);
    let (mut packed, mut coeff) = (vec![1.0_f64], vec![1.0]);
    let op = Op::HouseholderQrAppend;
    append(op, shape, 0, &[], &[], &[], &mut packed, &mut coeff, exec).unwrap_err();
    let shape = AppendShape {
        rows: 4,
        cols: 2,
        block_cols: 1,
    };
    append(op, shape, 0, &[], &[], &[], &mut packed, &mut coeff, exec).unwrap();
    assert!(packed.is_empty() && coeff.is_empty());
}

/// One `*_into` call: `call(cut, output, workspace)` drops `cut` elements of an input.
type Call<'a> = &'a mut dyn FnMut(
    usize,
    &mut [MaybeUninit<f64>],
    &mut [MaybeUninit<u8>],
) -> tlinalg::Result<()>;

/// A short workspace, a short output and a short input are refused before an output is written.
#[test]
fn refusals_leave_the_outputs_untouched() {
    let exec = &mut Exec::serial();
    let state = State::of(&matrix::<f64>(6, 3, 1), 6, 3);
    let (packed, coeff, b) = (&state.packed[..], &state.coeff[..], matrix::<f64>(6, 2, 2));
    let shape = AppendShape {
        rows: 6,
        cols: 3,
        block_cols: 2,
    };
    let q = matrix::<f64>(6, 3, 3);
    let r = [1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
    let factors = FromFactorsShape {
        rows: 6,
        q_cols: 3,
        cols: 4,
    };
    let sentinel = MaybeUninit::new(7.0_f64);
    let check = |bytes: usize, len: usize, call: Call<'_>| {
        let mut out = vec![sentinel; len];
        let mut ws = uninit::<u8>(bytes);
        assert!(bytes > 0);
        let short = call(0, &mut out, &mut ws[..bytes - 1]).unwrap_err();
        assert!(
            matches!(short, Error::InsufficientWorkspace { needed, have, .. }
                if needed == bytes && have == bytes - 1),
            "{short}"
        );
        let output = call(0, &mut out[..len - 1], &mut ws).unwrap_err();
        assert!(
            matches!(output, Error::InvalidArgument { role: "output", .. }),
            "{output}"
        );
        let input = call(1, &mut out, &mut ws).unwrap_err();
        assert!(matches!(input, Error::Inconsistent { .. }), "{input}");
        assert!(written(&out).iter().all(|&value| value == 7.0));
        call(0, &mut out, &mut ws).unwrap();
    };
    let bytes = append_workspace::<f64>(shape, 1, exec).unwrap();
    check(bytes, 30, &mut |cut, out, ws| {
        let (op, p, mut k) = (Op::HouseholderQrAppend, &packed[cut..], uninit(5));
        append_into(
            op,
            shape,
            1,
            p,
            coeff,
            &b,
            out,
            &mut k,
            ws,
            &mut Exec::serial(),
        )
    });
    let bytes = from_factors_workspace::<f64>(factors, 1, exec).unwrap();
    check(bytes, 24, &mut |cut, out, ws| {
        let (op, q, mut k) = (Op::HouseholderQrFromFactors, &q[cut..], uninit(4));
        from_factors_into(op, factors, 1, q, &r, out, &mut k, ws, &mut Exec::serial())
    });
    let bytes = q_columns_workspace::<f64>(6, 3, 0..6, 1, exec).unwrap();
    check(bytes, 36, &mut |cut, out, ws| {
        let (op, k, exec) = (
            Op::HouseholderQrQColumns,
            &coeff[cut..],
            &mut Exec::serial(),
        );
        q_columns_into(op, 6, 3, 0..6, 1, packed, k, true, out, ws, exec)
    });
    let bytes = apply_q_left_workspace::<f64>(6, 3, 2, 1, exec).unwrap();
    check(bytes, 12, &mut |cut, out, ws| {
        let (op, b, exec) = (Op::HouseholderQrApplyQLeft, &b[cut..6], &mut Exec::serial());
        apply_q_left_into(op, 6, 3, 2, 1, packed, coeff, b, true, out, ws, exec)
    });
}

/// Extents whose products overflow are typed refusals from the query and the call.
#[test]
fn overflowing_extents_are_refused() {
    let exec = &mut Exec::serial();
    let huge = usize::MAX;
    let append = |rows, cols, block_cols| AppendShape {
        rows,
        cols,
        block_cols,
    };
    for shape in [append(2, huge, 1), append(huge, 1, 1), append(2, 1, huge)] {
        let error = append_workspace::<f64>(shape, 1, exec).unwrap_err();
        assert!(matches!(error, Error::InvalidArgument { .. }), "{error}");
    }
    let shape = FromFactorsShape {
        rows: huge,
        q_cols: 2,
        cols: 2,
    };
    from_factors_workspace::<f64>(shape, 1, exec).unwrap_err();
    q_columns_workspace::<f64>(huge, 2, 0..2, 1, exec).unwrap_err();
    apply_q_left_workspace::<f64>(huge, 2, 2, 1, exec).unwrap_err();
    let mut r = vec![1.0];
    extract_r(Op::HouseholderQrR, huge, 2, 1, &[1.0], false, &mut r, exec).unwrap_err();
    assert!(r.is_empty());
}
