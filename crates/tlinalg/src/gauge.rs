//! In-place gauges of computed factors: the canonical-pivot gauge of SVD and Hermitian
//! eigenvectors, the positive-diagonal gauge of a given `Q R` pair, and the unit 2-norm of general
//! eigenvectors.
//!
//! Moved from `tenferro-linalg`'s `options/gauge.rs`, `options/gauge/svd.rs` and `eig_normalize.rs`
//! (same project, MIT OR Apache-2.0) with their arithmetic unchanged.
//!
//! Each routine takes the compact column-major factors of a whole batch, exactly as the matching
//! factorization of this crate writes them, and updates them in place. No routine needs a workspace,
//! and the lane count of the token does not change any bit of the result.
//!
//! # When the product is preserved
//!
//! The gauges multiply one factor by a phase and the other by its conjugate. For real factors the
//! phase is `±1` and the products they stand for (`U S Vᴴ`, `V Λ Vᴴ`, `Q R`) do not change. For
//! complex factors the phase is computed as `x / |x|` from the pivot or diagonal entry `x`, and the
//! products are unchanged up to rounding when `|x|` is zero or a finite normal number and no
//! multiplied entry overflows. Otherwise the product can change substantially, without an error and
//! even for finite input:
//!
//! * `|x|` is subnormal: it has too few bits for a phase of unit length. At the smallest subnormal
//!   `t`, `x = t (1 + i)` has the rounded magnitude `t` and the phase `1 + i`, of length `√2`:
//!   `Q = [1]`, `R = [x, 2]` becomes `Q = [1 + i]`, `R = [2 t, 2 - 2i]`, whose trailing product is
//!   `4`, not `2`.
//! * `|x|` overflows although `x` is finite: the phase is `0`, and the column and the row are lost.
//! * `x` has an infinite or NaN component: the column and the row become NaN.
//!
//! [`normalize_eig_vectors`] rescales the columns and is not a gauge in this sense.
//!
//! # Edge values of the positive-diagonal gauge
//!
//! [`qr_positive_diagonal`] acts on factors that exist already (the output of
//! [`rank_revealing_qr`](crate::qr::rank_revealing_qr)), while
//! [`qr_positive`](crate::qr::qr_positive) gauges plain QR while it forms the factors. They follow
//! two different rules at the edges:
//!
//! | `R_jj` | [`qr_positive_diagonal`] | [`qr_positive`](crate::qr::qr_positive) |
//! |---|---|---|
//! | zero with a negative sign (real `-0.0`, or either complex part) | keeps its signs | becomes `+0.0` |
//! | complex, off the real axis, `\|R_jj\|` finite and normal | `R_jj · conj(phase)`: real part `\|R_jj\|` and imaginary part zero, both up to rounding | exactly `(\|R_jj\|, 0)` |
//! | complex, off both axes, `\|R_jj\|` subnormal | the phase need not have unit length (see above); real part of `R_jj` off by the same error | the same phase, `R_jj` exactly `(\|R_jj\|, 0)` |
//! | complex, `\|R_jj\|` overflows | phase `0`: column `j` of `Q` and the finite part of row `j` of `R` become zero | the correct phase, `R_jj = +inf` |
//! | complex with an infinite or NaN component | column `j` of `Q` and row `j` of `R` become NaN | phase `±1` on the real axis, else `1`: other entries stay finite |
//!
//! Real infinities and NaN agree: `-inf` is flipped, `+inf` and NaN are left alone. The pivots of
//! [`svd_canonical_pivot`] and [`eigh_canonical_pivot`] follow the [`qr_positive_diagonal`] column.

use crate::batch::{self, in_place, ScratchArena, Work};
use crate::scalar::ScalarEntity;
use crate::util::{checked_product, invalid, weighted_muladds};
use crate::{Error, FaerScalar, NonFiniteRole, Op, Result};
use tcontract_exec::Exec;

/// Work of one item whose gauge touches `elements` entries. One item never repays a team.
fn work<T: ScalarEntity>(elements: usize) -> Work {
    Work::paying(weighted_muladds::<T>(elements as f64), 0.0)
}

/// The row of the first entry of largest magnitude. A NaN never replaces the current pivot.
fn pivot_row<T: ScalarEntity>(column: &[T]) -> usize {
    let mut pivot = 0;
    let mut largest = column[0].pivot_magnitude();
    for (row, value) in column.iter().enumerate().skip(1) {
        let candidate = value.pivot_magnitude();
        if candidate > largest {
            pivot = row;
            largest = candidate;
        }
    }
    pivot
}

fn scale<'a, T: ScalarEntity>(values: impl IntoIterator<Item = &'a mut T>, factor: T) {
    for value in values {
        *value = value.mul(factor);
    }
}

/// Canonical-pivot gauge of every compact SVD of a batch, in place.
///
/// Per item, `u` holds the column-major `m x k` left factor and `vh` the `k x n` factor `Vᴴ`. The
/// pivot of column `j` of `U` is its first entry of largest magnitude; the column is multiplied by
/// the unit phase that makes the pivot real and positive, and row `j` of `Vᴴ` by the conjugate
/// phase, so `U S Vᴴ` is unchanged up to rounding, except at the extreme complex pivots listed in
/// the [module documentation](self#when-the-product-is-preserved). A column whose pivot is zero is
/// left alone, and so is an item with a zero dimension. The singular values are not needed: no
/// gauge changes them.
///
/// # Errors
///
/// [`Error::InvalidArgument`] when an element count overflows `usize`, and [`Error::Inconsistent`]
/// when `u` does not hold `m * k * batch` or `vh` not `k * n * batch` elements. Both are reported
/// before anything is written.
///
/// # Examples
///
/// ```
/// use tcontract_exec::Exec;
/// use tlinalg::{gauge::svd_canonical_pivot, Op};
///
/// let mut u = [0.6_f64, -0.8];
/// let mut vh = [1.0_f64, 0.0];
/// svd_canonical_pivot(Op::Svd, &mut u, &mut vh, 2, 1, 2, 1, &mut Exec::serial())?;
/// assert_eq!(u, [-0.6, 0.8]);
/// assert_eq!(vh, [-1.0, 0.0]);
/// # Ok::<(), tlinalg::Error>(())
/// ```
#[allow(clippy::too_many_arguments)]
pub fn svd_canonical_pivot<T: FaerScalar>(
    op: Op,
    u: &mut [T],
    vh: &mut [T],
    m: usize,
    k: usize,
    n: usize,
    batch: usize,
    exec: &mut Exec<'_>,
) -> Result<()> {
    let u_len = checked_product(op, "U", &[m, k])?;
    let vh_len = checked_product(op, "VH", &[k, n])?;
    batch::run(
        op,
        batch,
        exec,
        work::<T>(u_len.saturating_add(vh_len)),
        &mut (in_place(u, u_len, "U"), in_place(vh, vh_len, "VH")),
        ScratchArena::new(&mut [], 0),
        |_, _| (),
        |_, (u, vh), (), _| {
            if u.is_empty() || vh.is_empty() {
                return Ok(());
            }
            for (j, column) in u.chunks_exact_mut(m).enumerate() {
                if let Some(phase) = column[pivot_row(column)].pivot_phase() {
                    scale(column, phase);
                    scale(vh[j..].iter_mut().step_by(k), phase.conj());
                }
            }
            Ok(())
        },
    )
}

/// Canonical-pivot gauge of every `n x n` eigenvector matrix of a batch, in place.
///
/// The pivot of a column is its first entry of largest magnitude; the column is multiplied by the
/// unit phase that makes the pivot real and positive, so `V Λ Vᴴ` is unchanged up to rounding,
/// except at the extreme complex pivots listed in the
/// [module documentation](self#when-the-product-is-preserved). A column whose pivot is zero is left
/// alone.
///
/// # Errors
///
/// [`Error::InvalidArgument`] when an element count overflows `usize`, and [`Error::Inconsistent`]
/// when `vectors` does not hold `n * n * batch` elements. Both are reported before anything is
/// written.
///
/// # Examples
///
/// ```
/// use tcontract_exec::Exec;
/// use tlinalg::{gauge::eigh_canonical_pivot, Op};
///
/// let mut vectors = [0.6_f64, -0.8, 0.8, 0.6];
/// eigh_canonical_pivot(Op::Eigh, &mut vectors, 2, 1, &mut Exec::serial())?;
/// assert_eq!(vectors, [-0.6, 0.8, 0.8, 0.6]);
/// # Ok::<(), tlinalg::Error>(())
/// ```
pub fn eigh_canonical_pivot<T: FaerScalar>(
    op: Op,
    vectors: &mut [T],
    n: usize,
    batch: usize,
    exec: &mut Exec<'_>,
) -> Result<()> {
    let len = checked_product(op, "eigenvector", &[n, n])?;
    batch::run(
        op,
        batch,
        exec,
        work::<T>(len),
        &mut in_place(vectors, len, "eigenvector"),
        ScratchArena::new(&mut [], 0),
        |_, _| (),
        |_, vectors, (), _| {
            // `max(1)`: an empty item has no column to visit, but a chunk length must be nonzero.
            for column in vectors.chunks_exact_mut(n.max(1)) {
                if let Some(phase) = column[pivot_row(column)].pivot_phase() {
                    scale(column, phase);
                }
            }
            Ok(())
        },
    )
}

/// Positive-diagonal gauge of every `Q R` pair of a batch, in place.
///
/// Per item, `q` holds the column-major `m x k` and `r` the `k x n` factor, `k <= n`. Column `j` of
/// `Q` is multiplied by the phase of `R_jj` and row `j` of `R` by its conjugate. The diagonal of `R`
/// becomes real and non-negative and `Q R` is unchanged, both up to rounding, as long as every
/// `|R_jj|` is zero or a finite normal number and no multiplied entry overflows. A zero diagonal
/// entry leaves its column and row alone.
///
/// For a complex `R_jj` whose magnitude is subnormal or overflows, or that is not finite, `Q R` can
/// change substantially, and no error is returned: see
/// [when the product is preserved](self#when-the-product-is-preserved), and the
/// [edge values](self#edge-values-of-the-positive-diagonal-gauge) for where this differs from
/// [`qr_positive`](crate::qr::qr_positive).
///
/// This is the gauge of a column-pivoted factorization
/// ([`rank_revealing_qr`](crate::qr::rank_revealing_qr)); its permutation and rank do not change.
///
/// # Errors
///
/// [`Error::InvalidArgument`] when `k > n` or an element count overflows `usize`, and
/// [`Error::Inconsistent`] when `q` does not hold `m * k * batch` or `r` not `k * n * batch`
/// elements. All are reported before anything is written.
///
/// # Examples
///
/// ```
/// use tcontract_exec::Exec;
/// use tlinalg::{gauge::qr_positive_diagonal, Op};
///
/// let mut q = [-0.6_f64, -0.8];
/// let mut r = [-5.0_f64, 2.0];
/// let exec = &mut Exec::serial();
/// qr_positive_diagonal(Op::RankRevealingQr, &mut q, &mut r, 2, 1, 2, 1, exec)?;
/// assert_eq!(q, [0.6, 0.8]);
/// assert_eq!(r, [5.0, -2.0]);
/// # Ok::<(), tlinalg::Error>(())
/// ```
#[allow(clippy::too_many_arguments)]
pub fn qr_positive_diagonal<T: FaerScalar>(
    op: Op,
    q: &mut [T],
    r: &mut [T],
    m: usize,
    k: usize,
    n: usize,
    batch: usize,
    exec: &mut Exec<'_>,
) -> Result<()> {
    if k > n {
        return Err(invalid(
            op,
            "R",
            format!("the {k} x {n} factor R has no diagonal entry in every row"),
        ));
    }
    let q_len = checked_product(op, "Q", &[m, k])?;
    let r_len = checked_product(op, "R", &[k, n])?;
    batch::run(
        op,
        batch,
        exec,
        work::<T>(q_len.saturating_add(r_len)),
        &mut (in_place(q, q_len, "Q"), in_place(r, r_len, "R")),
        ScratchArena::new(&mut [], 0),
        |_, _| (),
        |_, (q, r), (), _| {
            for j in 0..k {
                if let Some(phase) = r[j + k * j].pivot_phase() {
                    scale(&mut q[m * j..m * (j + 1)], phase.conj());
                    scale(r[j..].iter_mut().step_by(k), phase);
                }
            }
            Ok(())
        },
    )
}

/// Normalize the eigenvector columns of a batch of `n x n` column-major blocks to unit 2-norm, in
/// place.
///
/// [`eig`](crate::eig::eig) returns columns of arbitrary length; this is the separate step that
/// fixes it. `T` is `Complex32` or `Complex64`, the element type of those vectors. `vectors` holds
/// the blocks back to back and may be longer than the batch: only the first `batch` blocks are read
/// and written. The phase of a column is not changed.
///
/// Each column is scaled by its largest component before the squares are summed, and the unit
/// components are formed in that scaled domain, in `f64`. The true norm of a column is never
/// formed: it can exceed the element type even when every component is representable. A column of
/// huge magnitude therefore does not square to infinity and one of tiny magnitude not to zero.
///
/// # Errors
///
/// [`Error::InvalidArgument`] when `n` is zero, when `n * n * batch` overflows `usize`, or when
/// `vectors` is shorter than that; [`Error::NonFinite`] with
/// [`NonFiniteRole::EigenvectorColumn`] for a column that has no unit gauge, that is, one whose
/// components are all zero or one with a non-finite component. Every column is checked before the
/// first write, so an error leaves `vectors` untouched.
///
/// # Examples
///
/// ```
/// use num_complex::Complex64;
/// use tcontract_exec::Exec;
/// use tlinalg::{gauge::normalize_eig_vectors, Op};
///
/// // One 2x2 column-major block: columns (2, 0) and (0, 3i).
/// let mut vectors = [
///     Complex64::new(2.0, 0.0),
///     Complex64::new(0.0, 0.0),
///     Complex64::new(0.0, 0.0),
///     Complex64::new(0.0, 3.0),
/// ];
/// normalize_eig_vectors(Op::Eig, &mut vectors, 2, 1, &mut Exec::serial())?;
/// assert_eq!(vectors[0], Complex64::new(1.0, 0.0));
/// assert_eq!(vectors[3], Complex64::new(0.0, 1.0));
/// # Ok::<(), tlinalg::Error>(())
/// ```
pub fn normalize_eig_vectors<T: FaerScalar<Complex = T>>(
    op: Op,
    vectors: &mut [T],
    n: usize,
    batch: usize,
    exec: &mut Exec<'_>,
) -> Result<()> {
    if n == 0 {
        return Err(invalid(
            op,
            "vectors",
            "n must be non-zero to name a column",
        ));
    }
    let len = checked_product(op, "eigenvector", &[n, n])?;
    let needed = checked_product(op, "eigenvector", &[len, batch])?;
    if vectors.len() < needed {
        return Err(invalid(
            op,
            "vectors",
            format!(
                "{} elements hold {batch} blocks of {n}x{n}, {needed} needed",
                vectors.len()
            ),
        ));
    }
    let vectors = &mut vectors[..needed];
    let no_unit_gauge = || Error::NonFinite {
        op,
        role: NonFiniteRole::EigenvectorColumn,
    };

    // Check every column before writing any: an error leaves the caller's buffer untouched.
    let blocks = &*vectors;
    batch::run(
        op,
        batch,
        exec,
        work::<T>(len),
        &mut (),
        ScratchArena::new(&mut [], 0),
        |_, _| (),
        |index, (), (), _| {
            let block = &blocks[index * len..(index + 1) * len];
            for column in block.chunks_exact(n) {
                scaled_norm(column).ok_or_else(no_unit_gauge)?;
            }
            Ok(())
        },
    )?;
    batch::run(
        op,
        batch,
        exec,
        work::<T>(len),
        &mut in_place(vectors, len, "eigenvector"),
        ScratchArena::new(&mut [], 0),
        |_, _| (),
        |_, block, (), _| {
            for column in block.chunks_exact_mut(n) {
                let (magnitude, norm) = scaled_norm(column).ok_or_else(no_unit_gauge)?;
                for value in column {
                    let (re, im) = value.to_parts();
                    *value = T::from_parts(re / magnitude / norm, im / magnitude / norm);
                }
            }
            Ok(())
        },
    )
}

/// The largest component magnitude of a column and the column's 2-norm after division by it.
///
/// The scaled norm lies in `[1, sqrt(2 len)]`, so it cannot overflow. `None` when the column is zero
/// or has an infinite component, or a NaN one (which reaches the sum, not the maximum).
fn scaled_norm<T: ScalarEntity>(column: &[T]) -> Option<(f64, f64)> {
    let magnitude = column.iter().fold(0.0_f64, |largest, value| {
        let (re, im) = value.to_parts();
        largest.max(re.abs().max(im.abs()))
    });
    if magnitude == 0.0 || !magnitude.is_finite() {
        return None;
    }
    let sum: f64 = column
        .iter()
        .map(|value| {
            let (re, im) = value.to_parts();
            let (re, im) = (re / magnitude, im / magnitude);
            re * re + im * im
        })
        .sum();
    sum.is_finite().then(|| (magnitude, sum.sqrt()))
}

#[cfg(test)]
mod tests;
