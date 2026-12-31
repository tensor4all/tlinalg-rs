//! In-place gauges of computed factors: the canonical-pivot gauge of SVD and Hermitian
//! eigenvectors, the positive-diagonal gauge of a given `Q R` pair, and the unit 2-norm of general
//! eigenvectors.
//!
//! Moved from `tenferro-linalg`'s `options/gauge.rs`, `options/gauge/svd.rs` and `eig_normalize.rs`
//! (same project, MIT OR Apache-2.0). The arithmetic is unchanged except in
//! [`qr_positive_diagonal`], which follows the rule this crate already had in
//! [`qr_positive`](crate::qr::qr_positive).
//!
//! Each routine takes the compact column-major factors of a whole batch, exactly as the matching
//! factorization of this crate writes them, and updates them in place. No routine needs a workspace,
//! and the lane count of the token does not change any bit of the result.
//!
//! # When the product is preserved
//!
//! The gauges multiply one factor by a phase and the other by its conjugate. For real factors the
//! phase is `±1` and, when all entries of the two factors are finite and no product overflows, the
//! products they stand for (`U S Vᴴ`, `V Λ Vᴴ`, `Q R`) do not change. For
//! complex factors, an ordinary nonzero finite entry `x` selects different multipliers: the
//! canonical-pivot gauges multiply the pivot column by `conj(x) / |x|` (and row `j` of `Vᴴ` by its
//! conjugate for SVD), while the positive-diagonal gauge multiplies column `j` of `Q` by the
//! unconjugated phase `x / |x|` (and row `j` of `R` by its conjugate), under its own rules below.
//! When all entries of the two factors are finite and no product overflows, the products are
//! unchanged up to rounding. Zero pivots are left alone by the canonical-pivot gauges; the
//! positive-diagonal gauge gives a zero diagonal entry phase `1`, and its overflow and non-finite
//! cases are described below. The other cases return no error:
//!
//! * `|x|` is subnormal: the positive-diagonal gauge forms the phase from the unscaled magnitude,
//!   which has too few bits for a phase of unit length, and the product can change substantially.
//!   At the smallest subnormal `t`, `x = t (1 + i)` has the rounded magnitude `t` and the phase
//!   `1 + i`, of length `√2`: `Q = [1]`, `R = [x, 2]` becomes `Q = [1 + i]`, `R = [t, 2 - 2i]`,
//!   whose trailing product is `4`, not `2`.
//! * `|x|` overflows although `x` is finite: [`qr_positive_diagonal`] keeps a unit phase, so the
//!   contribution of this diagonal entry to `Q R`, column `j` of `Q` times row `j` of `R`, changes
//!   beyond rounding only in column `j`, the one that holds `R_jj` (next section). The guarantee
//!   holds when all entries of `Q` and `R` in the affected row and column (row `j` of `R`, column `j`
//!   of `Q`) are finite and no product overflows; otherwise nothing is promised beyond "no silent
//!   zero". It says nothing about the contributions of the other rows of `R`: each follows its own
//!   diagonal entry, and one with a subnormal `|x|` can still change `Q R` in any column from its own
//!   diagonal on. A unit phase does not rule out a further overflow: it can enlarge one component of
//!   a complex entry by up to `√2`. With `Q = [1]` and `R = [x, x]`, `x = MAX + MAX i`, the real part
//!   of the trailing entry becomes `+inf` too, so the trailing product also changes.
//! * `x` has an infinite or NaN component: [`qr_positive_diagonal`] keeps a unit phase as well, and
//!   leaves finite entries in the rest of row `j` of `R` and column `j` of `Q` finite; a non-finite
//!   entry there can still turn NaN through the phase multiplication. No product guarantee holds,
//!   because the contribution of this row to `Q R` contains the non-finite `R_jj` itself.
//! * [`svd_canonical_pivot`] and [`eigh_canonical_pivot`] keep a finite unit phase for a finite
//!   `x` whose magnitude overflows or is subnormal, formed from the larger component, so the pivot
//!   becomes real and non-negative and finite entries in the column and the row are not cleared.
//!   A non-finite `x` is not treated specially: it turns them into NaN. Finite columns of unit
//!   length have no such pivot.
//!
//! [`normalize_eig_vectors`] rescales the columns and is not a gauge in this sense.
//!
//! # Edge values of the positive-diagonal gauge
//!
//! [`qr_positive_diagonal`] acts on factors that exist already (the output of
//! [`rank_revealing_qr`](crate::qr::rank_revealing_qr)), while
//! [`qr_positive`](crate::qr::qr_positive) gauges plain QR while it forms the factors. Both follow
//! one rule: column `j` of `Q` is multiplied by the phase, row `j` of `R` by its conjugate, and
//! `R_jj` is replaced as listed.
//!
//! | `R_jj` | phase | new `R_jj` |
//! |---|---|---|
//! | real zero of either sign, or complex zero with both components zero | `1` | `+0.0` |
//! | real, or complex with a zero imaginary part; `±inf` included | the sign, `±1` | `\|R_jj\|` |
//! | complex, off the real axis, `\|R_jj\|` finite and normal | `R_jj / \|R_jj\|` | exactly `(\|R_jj\|, 0)` |
//! | complex, off the real axis, `\|R_jj\|` subnormal | `R_jj / \|R_jj\|`, which need not have unit length (see above) | exactly `(\|R_jj\|, 0)` |
//! | complex, both parts finite, `\|R_jj\|` overflows | the correct unit phase, `(1 + i) / √2` for `MAX + MAX i` | `(+inf, 0)` |
//! | complex, off the real axis, with an infinite or NaN component | `1` | unchanged |
//! | NaN, real or with a zero imaginary part | `1` | NaN |
//!
//! The phase is never zero, so finite input is not cleared, and a non-finite `R_jj` leaves finite entries in
//! the rest of its row and of its column of `Q` finite; nothing is promised for entries that are already
//! non-finite.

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
/// pivot of column `j` of `U` is its first entry of largest magnitude. The column is multiplied by
/// `-1` for a negative real pivot and by the conjugate of the pivot divided by its computed
/// magnitude for a nonzero complex magnitude; row `j` of `Vᴴ` is multiplied by the conjugate of the
/// same phase. The pivot becomes real and positive up to rounding; a finite pivot whose magnitude
/// is subnormal or overflows keeps a unit-length phase (its imaginary component need not be exactly
/// zero), while a non-finite pivot turns the column and row into NaN. The [module
/// documentation](self#when-the-product-is-preserved) describes these and the other cases, including
/// when `U S Vᴴ` is preserved up to rounding. A column whose pivot is zero is left alone, and so is
/// an item with a zero dimension. The singular values are not needed: no gauge changes them.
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
/// The pivot of a column is its first entry of largest magnitude. The column is multiplied by `-1`
/// for a negative real pivot and by the conjugate of the pivot divided by its computed magnitude for
/// a nonzero complex magnitude. The pivot becomes real and positive up to rounding; a finite pivot
/// whose magnitude is subnormal or overflows keeps a unit-length phase (its imaginary component need
/// not be exactly zero), while a non-finite pivot turns the column into NaN. The [module
/// documentation](self#when-the-product-is-preserved) describes these and the other cases,
/// including when `V Λ Vᴴ` is preserved up to rounding. A column whose pivot is zero is left alone.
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
/// `Q` is multiplied by the phase of `R_jj` and row `j` of `R` by its conjugate, by the same rule as
/// [`qr_positive`](crate::qr::qr_positive). A finite diagonal entry of `R` becomes exactly real and
/// non-negative, and `Q R` is unchanged up to rounding as long as every `|R_jj|` is zero or a finite
/// normal number, all entries of `Q` and `R` are finite and no product overflows. A zero diagonal
/// entry becomes `+0.0` and leaves the rest of its column and row alone.
///
/// When `|R_jj|` overflows, the phase is kept and `R_jj` becomes `+inf`. No error is returned for
/// this, nor for a complex `R_jj` of subnormal magnitude, where `Q R` can change substantially, nor
/// for a non-finite one: see [when the product is
/// preserved](self#when-the-product-is-preserved) and the
/// [edge values](self#edge-values-of-the-positive-diagonal-gauge).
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
            let (q, r) = (T::entity_slice_mut(q), T::entity_slice_mut(r));
            let one = <T::Entity as faer::traits::ComplexField>::one_impl();
            for j in 0..k {
                let diagonal = j + k * j;
                let (phase, conj_phase, positive) = T::positive_gauge(r[diagonal]);
                if phase != one {
                    for value in &mut q[m * j..m * (j + 1)] {
                        *value = T::entity_mul(*value, phase);
                    }
                    for value in r[j..].iter_mut().step_by(k) {
                        *value = T::entity_mul(conj_phase, *value);
                    }
                }
                r[diagonal] = positive;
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
