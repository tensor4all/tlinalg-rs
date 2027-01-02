//! Shared argument checks and descriptor-to-faer conversions for the per-matrix kernels.

use core::ops::Range;

use faer::MatRef;

use crate::batch::{Push, Sink};

use crate::scalar::ScalarEntity;
use crate::{Error, Op, Result};

/// A caller-supplied argument was invalid.
pub(crate) fn invalid(op: Op, role: &'static str, detail: impl Into<String>) -> Error {
    Error::InvalidArgument {
        op,
        role,
        detail: detail.into(),
    }
}

/// A shape product overflowed `usize`.
pub(crate) fn checked_product(op: Op, role: &'static str, shape: &[usize]) -> Result<usize> {
    shape
        .iter()
        .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))
        .ok_or_else(|| {
            invalid(
                op,
                "configuration",
                format!("{role} element count overflows usize"),
            )
        })
}

/// The work estimate a family reports to the batch policy, scaled for the scalar: four real
/// multiply-adds per complex one (see [`ScalarEntity::COMPLEX_WEIGHT`]).
pub(crate) fn weighted_muladds<T: ScalarEntity>(real_muladds: f64) -> f64 {
    real_muladds * T::COMPLEX_WEIGHT
}

/// Below this column length the factors are written element by element: a block write costs two
/// library calls per column, 16 % of a 2 x 2 LU.
///
/// The block writers (`push_*_columns`) are separate functions that are never inlined, and the
/// dispatchers in front of them always are: with both loops in one function, or with a plain
/// `#[inline]`, the optimiser leaves some of them out of line and a batch of 2 x 2 items pays one
/// call per factor.
const BLOCK_FILL_MIN_ROWS: usize = 8;

/// Push `rows x cols` elements, column-major, one by one.
#[inline(always)]
fn push_elements<T>(
    out: &mut Sink<'_, T>,
    (rows, cols): (usize, usize),
    value: impl Fn(usize, usize) -> T,
) {
    for col in 0..cols {
        for row in 0..rows {
            out.push(value(row, col));
        }
    }
}

/// Write one column of `len` elements: `column[kept]` in place, zero elsewhere.
///
/// The factors are written by whole columns. Per-element pushes make the speed of the fill depend
/// on whether the optimiser keeps the sink's position in a register and splits the loop at the
/// diagonal, which changes with the codegen units of the crate that instantiates the kernel: the
/// same source took 10 % longer for a 1024 x 1024 LU in one host build than in another.
fn push_column<'s, T: ScalarEntity>(
    out: &'s mut Sink<'_, T>,
    len: usize,
    column: &[T::Entity],
    kept: Range<usize>,
) -> &'s mut [T] {
    let region = out.fill_zeroed(len);
    T::entity_slice_mut(&mut region[kept.clone()]).copy_from_slice(&column[kept]);
    region
}

/// Column `col` of a column-major work matrix.
fn work_column<'a, E>(mat: MatRef<'a, E>, col: usize) -> &'a [E] {
    // INVARIANT: the callers pass matrices that they made with `from_column_major_slice`.
    mat.col(col)
        .try_as_col_major()
        .expect("the work matrix is column major")
        .as_slice()
}

/// Write the upper-trapezoidal `rows x cols` factor of the packed `mat`, with only the first
/// `rank` rows kept.
#[inline(always)]
pub(crate) fn push_upper<T: ScalarEntity>(
    out: &mut Sink<'_, T>,
    mat: MatRef<'_, T::Entity>,
    (rows, cols): (usize, usize),
    rank: usize,
) {
    if rows < BLOCK_FILL_MIN_ROWS {
        return push_elements(out, (rows, cols), |row, col| {
            if row <= col && row < rank {
                T::from_entity(mat[(row, col)])
            } else {
                T::default()
            }
        });
    }
    push_upper_columns(out, mat, (rows, cols), rank);
}

/// [`push_upper`] by whole columns.
#[inline(never)]
fn push_upper_columns<T: ScalarEntity>(
    out: &mut Sink<'_, T>,
    mat: MatRef<'_, T::Entity>,
    (rows, cols): (usize, usize),
    rank: usize,
) {
    for col in 0..cols {
        let kept = 0..rank.min(rows).min(col + 1);
        push_column(out, rows, work_column(mat, col), kept);
    }
}

/// Write the unit-lower-trapezoidal factor of the packed `mat` with `cols` columns; the columns
/// from `rank` on are zero.
#[inline(always)]
pub(crate) fn push_unit_lower<T: ScalarEntity>(
    out: &mut Sink<'_, T>,
    mat: MatRef<'_, T::Entity>,
    cols: usize,
    rank: usize,
) {
    let rows = mat.nrows();
    if rows < BLOCK_FILL_MIN_ROWS {
        return push_elements(out, (rows, cols), |row, col| {
            if col >= rank || row < col {
                T::default()
            } else if row == col {
                T::parity(false)
            } else {
                T::from_entity(mat[(row, col)])
            }
        });
    }
    push_unit_lower_columns(out, mat, cols, rank);
}

/// [`push_unit_lower`] by whole columns.
#[inline(never)]
fn push_unit_lower_columns<T: ScalarEntity>(
    out: &mut Sink<'_, T>,
    mat: MatRef<'_, T::Entity>,
    cols: usize,
    rank: usize,
) {
    let rows = mat.nrows();
    for col in 0..cols.min(rank) {
        push_column(out, rows, work_column(mat, col), col + 1..rows)[col] = T::parity(false);
    }
    out.fill_zeroed(rows * cols.saturating_sub(rank));
}

/// Write the `n x n` permutation matrix with a one at `(row, perm[row])`, column-major.
///
/// `perm_inv` is the inverse permutation, so column `col` has its one in row `perm_inv[col]`.
#[inline(always)]
pub(crate) fn push_permutation<T: ScalarEntity>(out: &mut Sink<'_, T>, perm_inv: &[usize]) {
    let n = perm_inv.len();
    if n < BLOCK_FILL_MIN_ROWS {
        return push_elements(out, (n, n), |row, col| {
            if row == perm_inv[col] {
                T::parity(false)
            } else {
                T::default()
            }
        });
    }
    push_permutation_columns(out, perm_inv);
}

/// [`push_permutation`] by whole columns.
#[inline(never)]
fn push_permutation_columns<T: ScalarEntity>(out: &mut Sink<'_, T>, perm_inv: &[usize]) {
    let n = perm_inv.len();
    for &one_row in perm_inv {
        out.fill_zeroed(n)[one_row] = T::parity(false);
    }
}

/// Push the column-major `n x n` identity.
pub(crate) fn push_identity<T: ScalarEntity>(out: &mut impl Push<T>, n: usize) {
    let one = T::parity(false);
    for col in 0..n {
        for row in 0..n {
            out.push(if row == col { one } else { T::default() });
        }
    }
}
