//! faer-backed batched thin QR and column-pivoted (rank-revealing) QR.
//!
//! Moved from `tenferro-linalg`'s faer backend (same project, MIT OR Apache-2.0).
//!
//! [`qr`] and [`rank_revealing_qr`] return the **raw** faer factors with no sign/phase gauge
//! applied, matching the pre-extraction paths. [`qr_positive`], [`qr_positive_into`] and
//! [`qr_positive_into_init`] apply the positive-diagonal gauge inside the factorization (`Q·D` and
//! `conj(D)·R` with `D = diag(phase(R_jj))` and `phase(0) = 1`, matching MatrixAlgebraKit's
//! `positive = true`), so `R` has a real non-negative diagonal with no separate post-pass over the
//! outputs. For the rank-revealing variant the rank decision (tolerances) and the non-finite screen
//! stay in the host; [`magnitude`] is the diagonal measure it was computed with. An all-zero item
//! is not factored: it gets the leading identity columns as `Q`, a zero `R` and the identity
//! permutation, exactly as `tlinalg-blas` and the pre-extraction host did.
//!
//! # Borrowed workspace
//!
//! [`qr_workspace`] reports the bytes a call needs and [`qr_into`] / [`qr_positive_into`] run from
//! caller-owned storage (the positive-diagonal gauge needs no extra workspace); [`qr`] and
//! [`qr_positive`] are the `Vec`-in/`Vec`-out wrappers (one scratch allocation per call, none once
//! the caller reserves its outputs).

use core::mem::MaybeUninit;

use faer::dyn_stack::{MemStack, StackReq};
use faer::{Conj, MatMut, MatRef};
use strided_view::RawStridedRef;

use crate::batch::{self, fixed_out, BatchedRef, FixedOut, Push, Sink, Slot, VecOut};
use crate::estimate::{Estimate, Rates};
use crate::scalar::ScalarEntity;
use crate::util::{checked_product, invalid, push_masked, weighted_muladds};
use crate::workspace::{bytes, faer_req, lane_requirement, total_of, zeros};
use crate::{FaerScalar, Op, Result};
use tcontract_exec::Exec;

/// Lane scratch for `m x n` QR factorizations, plain or column-pivoted.
struct QrScratch<'w, E: faer::traits::ComplexField> {
    m: usize,
    n: usize,
    block: usize,
    work: &'w mut [E],
    coeff: &'w mut [E],
    permutation: &'w mut [usize],
    inverse_permutation: &'w mut [usize],
    factor_mem: &'w mut [MaybeUninit<u8>],
    apply_mem: &'w mut [MaybeUninit<u8>],
}

/// The block size faer recommends for an `m x n` QR factorization.
fn block_size<E: faer::traits::ComplexField>(m: usize, n: usize) -> usize {
    faer::linalg::qr::no_pivoting::factor::recommended_block_size::<E>(m, n)
}

/// The apply scratch of the thin-`Q` formation (faer's sequence apply on the left).
fn apply_req<E: faer::traits::ComplexField>(m: usize, n: usize) -> StackReq {
    let k = m.min(n);
    let block = block_size::<E>(m, n);
    faer::linalg::householder::apply_block_householder_sequence_on_the_left_in_place_scratch::<E>(
        m, block, k,
    )
}

/// One lane's complete requirement: the work matrix, the block coefficients, the permutations and
/// faer's factor/apply scratch.
///
/// Call [`check_shape`] first: it checks every product this function multiplies, including the one
/// inside faer's block-size recommendation.
fn qr_req<E: faer::traits::ComplexField>(
    m: usize,
    n: usize,
    pivoting: bool,
    par: faer::ParShape,
) -> StackReq {
    let k = m.min(n);
    let block = block_size::<E>(m, n);
    // On 64-bit targets the permutation is written straight into the `i64` output, so only the
    // inverse needs lane storage.
    let permutation = if pivoting && !PERMUTATION_IN_OUTPUT {
        n
    } else {
        0
    };
    let inverse_permutation = if pivoting { n } else { 0 };
    StackReq::new::<E>(m * n)
        .and(StackReq::new::<E>(block * k))
        .and(StackReq::new::<usize>(permutation))
        .and(StackReq::new::<usize>(inverse_permutation))
        .and(faer_req(qr_req_factor::<E>(m, n, pivoting, par)))
        .and(faer_req(apply_req::<E>(m, n)))
}

/// Reject shapes whose products the lane requirement multiplies, before any faer helper sees them.
fn check_shape<E: faer::traits::ComplexField>(op: Op, m: usize, n: usize) -> Result<()> {
    checked_product(op, "matrix", &[m, n])?;
    // faer's recommendation multiplies the dimensions itself; the product above covers it.
    let block = block_size::<E>(m, n);
    checked_product(op, "workspace", &[block, m.min(n)])?;
    Ok(())
}

/// The output lengths and the work estimate of an `m x n` batch, with every product the lane
/// requirement multiplies checked (this is the validation the `Vec` wrappers run before they size a
/// workspace, and `_into` runs before it builds one).
fn qr_shape<T: FaerScalar>(op: Op, m: usize, n: usize) -> Result<(usize, usize, batch::Work)> {
    check_shape::<T::Entity>(op, m, n)?;
    let k = m.min(n);
    let q_len = checked_product(op, "Q", &[m, k])?;
    let r_len = checked_product(op, "R", &[k, n])?;
    Ok((q_len, r_len, qr_work::<T>(m, n)))
}

/// The share of a QR factorization's estimated work a team inside one item can pay back.
///
/// Measured width curves (`tlinalg-rs#88`, `docs/design/team-payback.md`): a team inside one `qr`
/// item is slower than serial up to `128 x 128` (`s(8)` 0.58 to 0.74) and pays from `192 x 192`
/// (`s(8)` 1.03) onward, reaching 2.16 at `512 x 512`. QR converts more of its work than SVD does
/// (its trailing update is GEMM-shaped), so its share is larger.
const PAYBACK_SHARE: f64 = 1.0e-2;

/// The work estimate a QR factorization reports to the batch policy.
fn qr_work<T: ScalarEntity>(m: usize, n: usize) -> batch::Work {
    let k = m.min(n);
    batch::Work::paying(
        weighted_muladds::<T>(m as f64 * n as f64 * k as f64 - (k as f64).powi(3) / 3.0),
        PAYBACK_SHARE,
    )
}

/// Cost of one QR or rank revealing QR item, in weighted multiply adds.
///
/// One unit is one real scalar multiply add; a complex scalar counts four.
/// This returns the planner's existing estimate. Existing formulas are evaluated
/// in `f64`; integers beyond `2^53` cannot all be represented exactly in `f64`.
/// The query is O(1), allocates nothing, and is independent of the machine,
/// batch count, thread width and execution strategy. It selects no strategy.
/// Convert to seconds as `work / rate` with the rate in weighted multiply adds per
/// second. [`crate::estimate::Rates`] measures its rates per nanosecond
/// instead, so `work / rate` with one of those is nanoseconds.
///
/// # Examples
///
/// ```
/// assert_eq!(tlinalg::qr::estimate_work::<f64>(12, 6), 360.0);
/// ```
pub fn estimate_work<T: FaerScalar>(m: usize, n: usize) -> f64 {
    qr_work::<T>(m, n).total
}

/// The work a team inside one QR or rank revealing QR item can pay back.
///
/// This is [`estimate_work`] times the planner's `payback_share`, not a parallel
/// fraction or a predicted speedup. It has the same units, independence and
/// allocation guarantees as [`estimate_work`].
///
/// # Examples
///
/// ```
/// use tlinalg::qr::{estimate_payback_work, estimate_work};
/// assert_eq!(estimate_payback_work::<f64>(12, 6), estimate_work::<f64>(12, 6) * 1.0e-2);
/// ```
pub fn estimate_payback_work<T: FaerScalar>(m: usize, n: usize) -> f64 {
    let work = qr_work::<T>(m, n);
    work.total * work.payback_share
}

/// One QR or rank revealing QR item's work, and this host's time for it when the caller calibrated.
///
/// `work` is [`estimate_work`] exactly — the same multiply-add count, unchanged by any
/// calibration. `duration` is `work` divided by [`Rates::panel`], the rate the QR probe measures,
/// and is `None` when `rates` is `None`: an uncalibrated caller never receives a made-up time. See
/// [`Rates::calibrate`] for what the probe measures, on which shape, and why the estimate is
/// advisory rather than a measurement of this item.
///
/// Pivoting and the caller's `Op` do not enter the model: neither changes the count.
///
/// # Examples
///
/// ```
/// use tlinalg::qr;
///
/// let uncalibrated = qr::estimate::<f64>(12, 6, None);
/// assert_eq!(uncalibrated.work, qr::estimate_work::<f64>(12, 6));
/// assert!(uncalibrated.duration.is_none());
/// ```
pub fn estimate<T: FaerScalar>(m: usize, n: usize, rates: Option<&Rates>) -> Estimate {
    Estimate::of(qr_work::<T>(m, n).total, rates.map(Rates::panel))
}

#[cfg(test)]
pub(crate) fn work_for_test<T: ScalarEntity>(m: usize, n: usize) -> batch::Work {
    qr_work::<T>(m, n)
}

impl<'w, E: faer::traits::ComplexField> QrScratch<'w, E> {
    /// Carve the lane's buffers from its borrowed workspace chunk.
    fn new(
        m: usize,
        n: usize,
        pivoting: bool,
        par: faer::ParShape,
        stack: &'w mut MemStack,
    ) -> QrScratch<'w, E> {
        let k = m.min(n);
        let block = block_size::<E>(m, n);
        let zero = <E as faer::traits::ComplexField>::zero_impl();
        let (work, stack) = zeros::<E>(stack, m * n, &zero);
        let (coeff, stack) = zeros::<E>(stack, block * k, &zero);
        let permutation = if pivoting && !PERMUTATION_IN_OUTPUT {
            n
        } else {
            0
        };
        let (permutation, stack) = zeros::<usize>(stack, permutation, &0);
        let (inverse_permutation, stack) = zeros::<usize>(stack, if pivoting { n } else { 0 }, &0);
        let factor_req = qr_req_factor::<E>(m, n, pivoting, par);
        let (factor_mem, stack) = bytes(stack, factor_req.unaligned_bytes_required());
        let (apply_mem, _) = bytes(stack, apply_req::<E>(m, n).unaligned_bytes_required());
        QrScratch {
            m,
            n,
            block,
            work,
            coeff,
            permutation,
            inverse_permutation,
            factor_mem,
            apply_mem,
        }
    }

    #[inline]
    fn work_ref(&self) -> MatRef<'_, E> {
        MatRef::from_column_major_slice(self.work, self.m, self.n)
    }

    #[inline]
    fn work_mut(&mut self) -> MatMut<'_, E> {
        MatMut::from_column_major_slice_mut(self.work, self.m, self.n)
    }

    /// Write the thin `Q` from the reflectors in `work`/`coeff` into the caller's output.
    fn form_q<T: FaerScalar<Entity = E>>(&mut self, q: &mut Sink<'_, T>, par: faer::Par<'_>) {
        let (m, n, block) = (self.m, self.n, self.block);
        let k = m.min(n);
        // `Q = H_1 ... H_k I`: the output region starts as the thin identity.
        let region = T::entity_slice_mut(q.fill(m * k, |index| {
            if index % m == index / m {
                T::parity(false)
            } else {
                T::default()
            }
        }));
        faer::linalg::householder::apply_block_householder_sequence_on_the_left_in_place_with_conj(
            MatRef::from_column_major_slice(self.work, m, n).subcols(0, k),
            MatRef::from_column_major_slice(self.coeff, block, k),
            Conj::No,
            MatMut::from_column_major_slice_mut(region, m, k),
            par,
            MemStack::new(&mut *self.apply_mem),
        );
    }

    /// Write the positively gauged thin `Q·D` from the reflectors in `work`/`coeff` into the
    /// caller's output by seeding the initial diagonal with `D = diag(phase(R_jj))` instead of the
    /// identity.
    fn form_q_positive<T: FaerScalar<Entity = E>>(
        &mut self,
        q: &mut Sink<'_, T>,
        par: faer::Par<'_>,
    ) where
        E: Copy,
    {
        let (m, n, block) = (self.m, self.n, self.block);
        let k = m.min(n);
        // `Q·D = H_1 ... H_k (I_{m,k}·D)`: seeding `D` takes O(k) work and avoids any post-pass
        // over the `m x k` factor.
        let region = T::entity_slice_mut(q.fill_zeroed(m * k));
        for j in 0..k {
            region[j + j * m] = T::positive_gauge(self.work[j * m + j]).0;
        }
        faer::linalg::householder::apply_block_householder_sequence_on_the_left_in_place_with_conj(
            MatRef::from_column_major_slice(self.work, m, n).subcols(0, k),
            MatRef::from_column_major_slice(self.coeff, block, k),
            Conj::No,
            MatMut::from_column_major_slice_mut(region, m, k),
            par,
            MemStack::new(&mut *self.apply_mem),
        );
    }
}

/// faer's own factor scratch for the chosen variant (shared by the query and the carve).
fn qr_req_factor<E: faer::traits::ComplexField>(
    m: usize,
    n: usize,
    pivoting: bool,
    par: faer::ParShape,
) -> StackReq {
    let block = block_size::<E>(m, n);
    if pivoting {
        faer::linalg::qr::col_pivoting::factor::qr_in_place_scratch::<usize, E>(
            m,
            n,
            block,
            par,
            Default::default(),
        )
    } else {
        faer::linalg::qr::no_pivoting::factor::qr_in_place_scratch::<E>(
            m,
            n,
            block,
            par,
            Default::default(),
        )
    }
}

fn push_factors<T: FaerScalar>(scratch: &QrScratch<'_, T::Entity>, r: &mut impl Push<T>) {
    let k = scratch.m.min(scratch.n);
    push_masked(r, scratch.work_ref(), k, scratch.n, |row, col| row <= col);
}

/// Write `conj(D)·R` into `r` directly as the upper triangle is copied out of `scratch.work`.
fn push_factors_positive<T: FaerScalar>(
    scratch: &mut QrScratch<'_, T::Entity>,
    r: &mut Sink<'_, T>,
) {
    let (m, n) = (scratch.m, scratch.n);
    let k = m.min(n);
    // `form_q_positive` has already finished with `coeff`, so its leading `k` slots hold
    // `conj(D)` contiguously without any extra workspace bytes (`block >= 1` whenever `k > 0`).
    debug_assert!(scratch.coeff.len() >= k);
    let conj_d = &mut scratch.coeff[..k];
    for (j, slot) in conj_d.iter_mut().enumerate() {
        *slot = T::positive_gauge(scratch.work[j * m + j]).1;
    }
    for col in 0..n {
        let diag = k.min(col + 1);
        let upper = col.min(k);
        let src = &scratch.work[col * m..col * m + diag];
        if upper > 0 {
            let src_upper = &src[..upper];
            let conj_upper = &conj_d[..upper];
            r.fill(upper, |row| {
                T::from_entity(T::entity_mul(conj_upper[row], src_upper[row]))
            });
        }
        if col < k {
            r.push(T::from_entity(T::positive_gauge(src[col]).2));
        }
        if k > diag {
            r.fill_zeroed(k - diag);
        }
    }
}

fn qr_item<T: FaerScalar, const POSITIVE: bool>(
    mat: MatRef<'_, T::Entity>,
    q: &mut Sink<'_, T>,
    r: &mut Sink<'_, T>,
    scratch: &mut QrScratch<'_, T::Entity>,
    mut par: faer::Par<'_>,
) {
    scratch.work_mut().copy_from(mat);
    scratch
        .coeff
        .fill(<T::Entity as faer::traits::ComplexField>::zero_impl());
    let (m, n, block) = (scratch.m, scratch.n, scratch.block);
    let k = m.min(n);
    faer::linalg::qr::no_pivoting::factor::qr_in_place(
        MatMut::from_column_major_slice_mut(scratch.work, m, n),
        MatMut::from_column_major_slice_mut(scratch.coeff, block, k),
        par.reborrow(),
        MemStack::new(&mut *scratch.factor_mem),
        Default::default(),
    );
    if POSITIVE {
        scratch.form_q_positive(q, par);
        push_factors_positive::<T>(scratch, r);
    } else {
        scratch.form_q(q, par);
        push_factors::<T>(scratch, r);
    }
}

/// Whether faer's `usize` permutation can be written straight into the `i64` output: true where
/// the two types share size and alignment (64-bit targets). Elsewhere a lane buffer is converted.
const PERMUTATION_IN_OUTPUT: bool = core::mem::size_of::<usize>() == core::mem::size_of::<i64>()
    && core::mem::align_of::<usize>() == core::mem::align_of::<i64>();

fn rank_revealing_qr_item<T: FaerScalar>(
    op: Op,
    mat: MatRef<'_, T::Entity>,
    (q, r, permutation): (&mut Sink<'_, T>, &mut impl Push<T>, &mut Sink<'_, i64>),
    scratch: &mut QrScratch<'_, T::Entity>,
    mut par: faer::Par<'_>,
) -> Result<()> {
    let (m, n) = (mat.nrows(), mat.ncols());
    let k = m.min(n);
    let all_zero = (0..n).all(|col| (0..m).all(|row| T::entity_magnitude(mat[(row, col)]) == 0.0));
    if all_zero {
        // Rank zero by the host's rule: the leading identity columns, a zero `R`, no pivoting.
        for col in 0..k {
            for row in 0..m {
                q.push(if row == col {
                    T::parity(false)
                } else {
                    T::default()
                });
            }
        }
        for _ in 0..k * n {
            r.push(T::default());
        }
        permutation.fill(n, |column| column as i64);
        return Ok(());
    }
    scratch.work_mut().copy_from(mat);
    scratch
        .coeff
        .fill(<T::Entity as faer::traits::ComplexField>::zero_impl());
    let region = permutation.fill(n, |_| 0);
    let forward: &mut [usize] = if PERMUTATION_IN_OUTPUT {
        // SAFETY: `PERMUTATION_IN_OUTPUT` holds only when `usize` and `i64` have the same size and
        // alignment, and every bit pattern is valid for both, so the initialised `i64` region is a
        // valid `[usize]` of the same length for the borrow. faer writes column indices below
        // `n <= isize::MAX`, which read back as the same non-negative `i64` values.
        unsafe {
            core::slice::from_raw_parts_mut(region.as_mut_ptr().cast::<usize>(), region.len())
        }
    } else {
        &mut *scratch.permutation
    };
    // Following faer 0.24's public column-pivoted QR factor API; the provider's forward
    // permutation is the public gather convention.
    let block = scratch.block;
    faer::linalg::qr::col_pivoting::factor::qr_in_place(
        MatMut::from_column_major_slice_mut(scratch.work, m, n),
        MatMut::from_column_major_slice_mut(scratch.coeff, block, k),
        forward,
        &mut *scratch.inverse_permutation,
        par.reborrow(),
        MemStack::new(&mut *scratch.factor_mem),
        Default::default(),
    );
    if !PERMUTATION_IN_OUTPUT {
        for (slot, &column) in region.iter_mut().zip(&*scratch.permutation) {
            *slot = i64::try_from(column).map_err(|_| {
                invalid(op, "configuration", "column permutation exceeds i64 range")
            })?;
        }
    }
    scratch.form_q(q, par);
    push_factors::<T>(scratch, r);
    Ok(())
}

/// Bytes one batched thin QR call needs in its borrowed workspace.
///
/// `m x n` matrices, `batch` of them: the resolved route's lane count times one lane's complete
/// inventory, worst-case alignment padding included. Pass the result to [`qr_into`], [`qr_into_init`],
/// [`qr_positive_into`] or [`qr_positive_into_init`]; the positive-diagonal gauge uses the same
/// workspace, and the count does not depend on the caller's buffer alignment, only on the shape and
/// the `Exec` route.
///
/// # Errors
///
/// [`Error::InvalidArgument`](crate::Error::InvalidArgument) when a size overflows (the
/// canonical `Op` is `Op::Qr`).
pub fn qr_workspace<T: FaerScalar>(
    m: usize,
    n: usize,
    batch: usize,
    exec: &Exec<'_>,
) -> Result<usize> {
    qr_bytes::<T>(Op::Qr, m, n, false, batch, exec)
}

/// [`qr_workspace`] with the caller's operation, so a wrapper reports its own `Op`.
///
/// The order matches the contract: resolve the route, return
/// zero for an empty batch, and only then check the shape products and build the requirement.
fn qr_bytes<T: FaerScalar>(
    op: Op,
    m: usize,
    n: usize,
    pivoting: bool,
    batch: usize,
    exec: &Exec<'_>,
) -> Result<usize> {
    let item_work = qr_work::<T>(m, n);
    let requirement = lane_requirement(
        op,
        exec,
        batch,
        item_work,
        || check_shape::<T::Entity>(op, m, n),
        |par| qr_req::<T::Entity>(m, n, pivoting, par),
    )?;
    match requirement {
        None => Ok(0),
        Some((lanes, per_lane)) => total_of(op, lanes, per_lane),
    }
}

/// Thin QR of every `m x n` matrix of a batch, `A = Q R`, into caller-owned storage.
///
/// `q` and `r` hold exactly `m * min(m, n)` and `min(m, n) * n` **uninitialised** elements per batch
/// item, compact column-major in batch order; `workspace` comes from [`qr_workspace`] and is
/// borrowed for the call only. Every element of `q` and `r` is written. A workspace shorter than the
/// query's answer is refused with [`crate::Error::InsufficientWorkspace`] before anything is
/// written; after an error the output buffers' contents are unspecified (items already run stay
/// written).
///
/// # Errors
///
/// [`Error::InvalidArgument`](crate::Error::InvalidArgument) for a malformed descriptor, an output
/// length that does not match the shape, or a size overflow;
/// [`crate::Error::InsufficientWorkspace`] for a short workspace.
pub fn qr_into<T: FaerScalar>(
    op: Op,
    input: RawStridedRef<'_, T>,
    q: &mut [MaybeUninit<T>],
    r: &mut [MaybeUninit<T>],
    workspace: &mut [MaybeUninit<u8>],
    exec: &mut Exec<'_>,
) -> Result<()> {
    qr_slots::<T, _, false>(op, input, q, r, workspace, exec)
}

/// Thin QR of every `m x n` matrix of a batch, `A = Q R`, into caller-owned, initialised storage.
///
/// The same call as [`qr_into`] with the outputs as `&mut [T]`: same lengths, workspace, token,
/// checks and error order. The outputs are overwritten — their contents on entry are never read —
/// and every element is written on success.
///
/// # Errors
///
/// As [`qr_into`]: [`Error::InvalidArgument`](crate::Error::InvalidArgument) for a malformed
/// descriptor, an output length that does not match the shape, or a size overflow;
/// [`crate::Error::InsufficientWorkspace`] for a short workspace. Every error is reported before
/// anything is written, so the outputs are untouched on error.
///
/// # Examples
///
/// ```
/// use strided_view::RawStridedRef;
/// use tcontract_exec::Exec;
/// use tlinalg::{qr::{qr_into_init, qr_workspace}, Op};
///
/// let a = [3.0_f64, 4.0];
/// let mut exec = Exec::serial();
/// let mut workspace =
///     vec![core::mem::MaybeUninit::uninit(); qr_workspace::<f64>(2, 1, 1, &exec).unwrap()];
/// let (mut q, mut r) = ([f64::NAN; 2], [f64::NAN; 1]);
/// qr_into_init(
///     Op::Qr, RawStridedRef::new(&a, &[2, 1], &[1, 2], 0).unwrap(), &mut q, &mut r,
///     &mut workspace, &mut exec,
/// ).unwrap();
/// assert!((r[0].abs() - 5.0).abs() < 1e-12);
/// ```
pub fn qr_into_init<T: FaerScalar>(
    op: Op,
    input: RawStridedRef<'_, T>,
    q: &mut [T],
    r: &mut [T],
    workspace: &mut [MaybeUninit<u8>],
    exec: &mut Exec<'_>,
) -> Result<()> {
    qr_slots::<T, _, false>(op, input, q, r, workspace, exec)
}

/// Thin QR in the positive-diagonal gauge of every `m x n` matrix of a batch, `A = Q R`, into
/// caller-owned storage.
///
/// Applies `Q·D` and `conj(D)·R` inside the factorization with `D = diag(phase(R_jj))` and
/// `phase(0) = 1` (matching MatrixAlgebraKit's `positive = true`), so every diagonal entry of `R`
/// is real and non-negative with no post-pass over the outputs.
///
/// `q` and `r` hold `m * min(m, n)` and `min(m, n) * n` uninitialised elements per batch item.
/// The workspace is the one [`qr_workspace`] reports for the same `m`, `n`, batch and token; the
/// positive-diagonal gauge does not change it.
///
/// # Errors
///
/// As [`qr_into`]: [`Error::InvalidArgument`](crate::Error::InvalidArgument) for a malformed
/// descriptor, an output length that does not match the shape, or a size overflow;
/// [`crate::Error::InsufficientWorkspace`] for a short workspace.
pub fn qr_positive_into<T: FaerScalar>(
    op: Op,
    input: RawStridedRef<'_, T>,
    q: &mut [MaybeUninit<T>],
    r: &mut [MaybeUninit<T>],
    workspace: &mut [MaybeUninit<u8>],
    exec: &mut Exec<'_>,
) -> Result<()> {
    qr_slots::<T, _, true>(op, input, q, r, workspace, exec)
}

/// Thin QR in the positive-diagonal gauge of every `m x n` matrix of a batch, `A = Q R`, into
/// caller-owned, initialised storage.
///
/// The same call as [`qr_positive_into`] with the outputs as `&mut [T]`: same lengths, workspace
/// ([`qr_workspace`]), token, checks and error order. The outputs are overwritten — their contents
/// on entry are never read — and every element is written on success.
///
/// # Errors
///
/// As [`qr_into_init`]: [`Error::InvalidArgument`](crate::Error::InvalidArgument) for a malformed
/// descriptor, an output length that does not match the shape, or a size overflow;
/// [`crate::Error::InsufficientWorkspace`] for a short workspace. Every error is reported before
/// anything is written, so the outputs are untouched on error.
///
/// # Examples
///
/// ```
/// use strided_view::RawStridedRef;
/// use tcontract_exec::Exec;
/// use tlinalg::{qr::{qr_positive_into_init, qr_workspace}, Op};
///
/// let a = [-3.0_f64, -4.0];
/// let mut exec = Exec::serial();
/// let mut workspace =
///     vec![core::mem::MaybeUninit::uninit(); qr_workspace::<f64>(2, 1, 1, &exec).unwrap()];
/// let (mut q, mut r) = ([f64::NAN; 2], [f64::NAN; 1]);
/// qr_positive_into_init(
///     Op::Qr, RawStridedRef::new(&a, &[2, 1], &[1, 2], 0).unwrap(), &mut q, &mut r,
///     &mut workspace, &mut exec,
/// ).unwrap();
/// assert!((r[0] - 5.0).abs() < 1e-12);
/// assert!((q[0] + 0.6).abs() < 1e-12 && (q[1] + 0.8).abs() < 1e-12);
/// ```
pub fn qr_positive_into_init<T: FaerScalar>(
    op: Op,
    input: RawStridedRef<'_, T>,
    q: &mut [T],
    r: &mut [T],
    workspace: &mut [MaybeUninit<u8>],
    exec: &mut Exec<'_>,
) -> Result<()> {
    qr_slots::<T, _, true>(op, input, q, r, workspace, exec)
}

/// The body of [`qr_into`], [`qr_into_init`], [`qr_positive_into`] and [`qr_positive_into_init`],
/// generic over the output slot type and whether the positive-diagonal gauge is applied.
fn qr_slots<T: FaerScalar, S: Slot<T>, const POSITIVE: bool>(
    op: Op,
    input: RawStridedRef<'_, T>,
    q: &mut [S],
    r: &mut [S],
    workspace: &mut [MaybeUninit<u8>],
    exec: &mut Exec<'_>,
) -> Result<()> {
    let input = BatchedRef::new(op, "input", input)?;
    let (m, n) = (input.rows(), input.cols());
    let (q_len, r_len, item_work) = qr_shape::<T>(op, m, n)?;
    let requirement = lane_requirement(
        op,
        exec,
        input.batch(),
        item_work,
        || check_shape::<T::Entity>(op, m, n),
        |par| qr_req::<T::Entity>(m, n, false, par),
    )?;
    let (lanes, per_lane) = requirement.unwrap_or((1, 0));
    batch::check_workspace(op, workspace, per_lane, lanes)?;
    batch::run(
        op,
        input.batch(),
        exec,
        item_work,
        &mut (
            FixedOut::<T, S>::new(q, q_len, "Q"),
            FixedOut::<T, S>::new(r, r_len, "R"),
        ),
        batch::ScratchArena::new(workspace, per_lane),
        |par, stack| QrScratch::<T::Entity>::new(m, n, false, par, MemStack::new(stack)),
        |index, (q, r), scratch, par| {
            qr_item::<T, POSITIVE>(input.item(index), q, r, scratch, par);
            Ok(())
        },
    )
}

/// Shared `Vec` wrapper of [`qr`] and [`qr_positive`].
fn qr_vec<T: FaerScalar, const POSITIVE: bool>(
    op: Op,
    input: RawStridedRef<'_, T>,
    q: &mut Vec<T>,
    r: &mut Vec<T>,
    exec: &mut Exec<'_>,
) -> Result<()> {
    q.clear();
    r.clear();
    // The published order: operand validation before any workspace query or allocation.
    let input = BatchedRef::new(op, "input", input)?;
    let (m, n) = (input.rows(), input.cols());
    let (q_len, r_len, _) = qr_shape::<T>(op, m, n)?;
    let batch = input.batch();
    let bytes = qr_bytes::<T>(op, m, n, false, batch, exec)?;
    let mut workspace = vec![MaybeUninit::<u8>::uninit(); bytes];
    let mut q_out = VecOut::new(q, checked_product(op, "Q", &[q_len, batch])?);
    let mut r_out = VecOut::new(r, checked_product(op, "R", &[r_len, batch])?);
    qr_slots::<T, _, POSITIVE>(
        op,
        input.raw(),
        q_out.spare(),
        r_out.spare(),
        &mut workspace,
        exec,
    )?;
    q_out.publish();
    r_out.publish();
    Ok(())
}

/// Thin QR of every `m x n` matrix of a batch, `A = Q R`.
///
/// `input` is `[m, n, b...]`. Per item, `q` receives the column-major `m x min(m, n)` factor with
/// orthonormal columns and `r` the column-major upper-trapezoidal `min(m, n) x n` factor.
///
/// This is the `Vec` wrapper of [`qr_into`]: it reserves both outputs and allocates one scratch
/// block of [`qr_workspace`] bytes per call.
///
/// # Errors
///
/// [`Error::InvalidArgument`](crate::Error::InvalidArgument) when `input` has rank below 2 or an
/// output size overflows. The outputs are empty on error.
///
/// # Examples
///
/// ```
/// use strided_view::RawStridedRef;
/// use tcontract_exec::Exec;
/// use tlinalg::{qr::qr, Op};
///
/// let a = [3.0_f64, 4.0];
/// let (mut q, mut r) = (Vec::new(), Vec::new());
/// qr(
///     Op::Qr, RawStridedRef::new(&a, &[2, 1], &[1, 2], 0).unwrap(), &mut q, &mut r,
///     &mut Exec::serial(),
/// ).unwrap();
/// assert!((r[0].abs() - 5.0).abs() < 1e-12);
/// ```
pub fn qr<T: FaerScalar>(
    op: Op,
    input: RawStridedRef<'_, T>,
    q: &mut Vec<T>,
    r: &mut Vec<T>,
    exec: &mut Exec<'_>,
) -> Result<()> {
    qr_vec::<T, false>(op, input, q, r, exec)
}

/// Thin QR in the positive-diagonal gauge of every `m x n` matrix of a batch, `A = Q R`.
///
/// `input` is `[m, n, b...]`. Per item, `q` receives the column-major `m x min(m, n)` factor with
/// orthonormal columns and `r` the column-major upper-trapezoidal `min(m, n) x n` factor whose
/// diagonal entries are real and non-negative (phase `1` on a zero diagonal entry, matching
/// MatrixAlgebraKit's `positive = true`). The gauge is applied inside the factorization rather than
/// as a post-pass.
///
/// This is the `Vec` wrapper of [`qr_positive_into`]: it reserves both outputs and allocates one
/// scratch block of [`qr_workspace`] bytes per call.
///
/// # Errors
///
/// [`Error::InvalidArgument`](crate::Error::InvalidArgument) when `input` has rank below 2 or an
/// output size overflows. The outputs are empty on error.
///
/// # Examples
///
/// ```
/// use num_complex::Complex64;
/// use strided_view::RawStridedRef;
/// use tcontract_exec::Exec;
/// use tlinalg::{qr::qr_positive, Op};
///
/// let a = [Complex64::new(3.0, 4.0)];
/// let (mut q, mut r) = (Vec::new(), Vec::new());
/// qr_positive(
///     Op::Qr, RawStridedRef::new(&a, &[1, 1], &[1, 1], 0).unwrap(), &mut q, &mut r,
///     &mut Exec::serial(),
/// ).unwrap();
/// assert!((r[0].re - 5.0).abs() < 1e-12 && r[0].im == 0.0);
/// assert!((q[0] * r[0] - a[0]).norm() < 1e-12);
/// ```
pub fn qr_positive<T: FaerScalar>(
    op: Op,
    input: RawStridedRef<'_, T>,
    q: &mut Vec<T>,
    r: &mut Vec<T>,
    exec: &mut Exec<'_>,
) -> Result<()> {
    qr_vec::<T, true>(op, input, q, r, exec)
}

/// The magnitude a rank decision compares against its tolerance: `|x|` for the real scalars and
/// `hypot(re, im)` evaluated in `f64` for the complex ones.
///
/// A host reading the diagonal of the `R` returned by [`rank_revealing_qr`] gets exactly the values
/// the pre-extraction rank decision used.
///
/// # Examples
///
/// ```
/// use num_complex::Complex64;
/// assert_eq!(tlinalg::qr::magnitude(Complex64::new(3.0, 4.0)), 5.0);
/// assert_eq!(tlinalg::qr::magnitude(-2.0_f32), 2.0);
/// ```
#[must_use]
pub fn magnitude<T: FaerScalar>(value: T) -> f64 {
    T::entity_magnitude(T::entity_slice(core::slice::from_ref(&value))[0])
}

/// Bytes one batched rank-revealing QR call needs in its borrowed workspace.
///
/// Same composition as [`qr_workspace`] with the column-pivoted factor and its permutation
/// storage; the canonical `Op` of the refusal is `Op::RankRevealingQr`.
///
/// # Errors
///
/// [`Error::InvalidArgument`](crate::Error::InvalidArgument) when a size overflows.
pub fn rank_revealing_qr_workspace<T: FaerScalar>(
    m: usize,
    n: usize,
    batch: usize,
    exec: &Exec<'_>,
) -> Result<usize> {
    qr_bytes::<T>(Op::RankRevealingQr, m, n, true, batch, exec)
}

/// Column-pivoted QR of every `m x n` matrix of a batch, `A P = Q R`, into caller-owned storage.
///
/// The output lengths are those of [`qr_into`], plus `n` `i64` column indices per item. See
/// [`rank_revealing_qr`] for the conventions and [`qr_into`] for the workspace contract.
///
/// # Errors
///
/// As [`qr_into`], plus [`Error::InvalidArgument`](crate::Error::InvalidArgument) when a column
/// index does not fit `i64`.
pub fn rank_revealing_qr_into<T: FaerScalar>(
    op: Op,
    input: RawStridedRef<'_, T>,
    q: &mut [MaybeUninit<T>],
    r: &mut [MaybeUninit<T>],
    permutation: &mut [MaybeUninit<i64>],
    workspace: &mut [MaybeUninit<u8>],
    exec: &mut Exec<'_>,
) -> Result<()> {
    let input = BatchedRef::new(op, "input", input)?;
    let (m, n) = (input.rows(), input.cols());
    let (q_len, r_len, item_work) = qr_shape::<T>(op, m, n)?;
    let requirement = lane_requirement(
        op,
        exec,
        input.batch(),
        item_work,
        || check_shape::<T::Entity>(op, m, n),
        |par| qr_req::<T::Entity>(m, n, true, par),
    )?;
    let (lanes, per_lane) = requirement.unwrap_or((1, 0));
    batch::check_workspace(op, workspace, per_lane, lanes)?;
    batch::run(
        op,
        input.batch(),
        exec,
        item_work,
        &mut (
            fixed_out(q, q_len, "Q"),
            fixed_out(r, r_len, "R"),
            fixed_out(permutation, n, "permutation"),
        ),
        batch::ScratchArena::new(workspace, per_lane),
        |par, stack| QrScratch::<T::Entity>::new(m, n, true, par, MemStack::new(stack)),
        |index, (q, r, permutation), scratch, par| {
            rank_revealing_qr_item::<T>(op, input.item(index), (q, r, permutation), scratch, par)
        },
    )
}

/// Column-pivoted QR of every `m x n` matrix of a batch, `A P = Q R`.
///
/// `input` is `[m, n, b...]`. Per item, `q` (`m x min(m, n)`) and `r` (`min(m, n) x n`, upper
/// trapezoidal) receive column-major factors, and `permutation` receives `n` column indices in the
/// public gather convention: column `j` of `A P` is column `permutation[j]` of `A`. An all-zero
/// item is not factored: it gets the leading `min(m, n)` identity columns as `Q`, a zero `R` and
/// the identity permutation (its rank is zero by the host's rule). Non-finite input is the host's
/// to screen.
///
/// This is the `Vec` wrapper of [`rank_revealing_qr_into`].
///
/// # Errors
///
/// [`Error::InvalidArgument`](crate::Error::InvalidArgument) when `input` has rank below 2, an
/// output size overflows, or a column index does not fit `i64`. The outputs are empty on error.
///
/// # Examples
///
/// ```
/// use strided_view::RawStridedRef;
/// use tcontract_exec::Exec;
/// use tlinalg::{qr::rank_revealing_qr, Op};
///
/// let a = [1.0_f64, 0.0, 0.0, 5.0];
/// let (mut q, mut r, mut perm) = (Vec::new(), Vec::new(), Vec::new());
/// rank_revealing_qr(
///     Op::RankRevealingQr, RawStridedRef::new(&a, &[2, 2], &[1, 2], 0).unwrap(),
///     &mut q, &mut r, &mut perm, &mut Exec::serial(),
/// ).unwrap();
/// assert_eq!(perm, [1, 0]);
/// ```
pub fn rank_revealing_qr<T: FaerScalar>(
    op: Op,
    input: RawStridedRef<'_, T>,
    q: &mut Vec<T>,
    r: &mut Vec<T>,
    permutation: &mut Vec<i64>,
    exec: &mut Exec<'_>,
) -> Result<()> {
    q.clear();
    r.clear();
    permutation.clear();
    // The published order: operand validation before any workspace query or allocation.
    let input = BatchedRef::new(op, "input", input)?;
    let (m, n) = (input.rows(), input.cols());
    let (q_len, r_len, _) = qr_shape::<T>(op, m, n)?;
    let batch = input.batch();
    let bytes = qr_bytes::<T>(op, m, n, true, batch, exec)?;
    let mut workspace = vec![MaybeUninit::<u8>::uninit(); bytes];
    let mut q_out = VecOut::new(q, checked_product(op, "Q", &[q_len, batch])?);
    let mut r_out = VecOut::new(r, checked_product(op, "R", &[r_len, batch])?);
    let mut perm_out = VecOut::new(
        permutation,
        checked_product(op, "permutation", &[n, batch])?,
    );
    rank_revealing_qr_into(
        op,
        input.raw(),
        q_out.spare(),
        r_out.spare(),
        perm_out.spare(),
        &mut workspace,
        exec,
    )?;
    q_out.publish();
    r_out.publish();
    perm_out.publish();
    Ok(())
}

#[cfg(test)]
mod tests {
    use num_complex::{Complex32, Complex64};

    use crate::scalar::ScalarEntity;

    #[test]
    fn positive_gauge_real_edge_cases() {
        // f64
        assert_eq!(f64::positive_gauge(3.5), (1.0, 1.0, 3.5));
        assert_eq!(f64::positive_gauge(-3.5), (-1.0, -1.0, 3.5));
        let (p, c, d) = f64::positive_gauge(-0.0);
        assert_eq!((p, c, d), (1.0, 1.0, 0.0));
        assert!(!d.is_sign_negative(), "-0.0 must canonicalise to +0.0");
        assert_eq!(f64::positive_gauge(0.0), (1.0, 1.0, 0.0));
        assert_eq!(
            f64::positive_gauge(f64::INFINITY),
            (1.0, 1.0, f64::INFINITY)
        );
        assert_eq!(
            f64::positive_gauge(f64::NEG_INFINITY),
            (-1.0, -1.0, f64::INFINITY)
        );
        let (p, c, d) = f64::positive_gauge(f64::NAN);
        assert_eq!((p, c), (1.0, 1.0));
        assert!(d.is_nan());
        // Subnormal negative
        let sub = -f64::from_bits(1);
        assert_eq!(f64::positive_gauge(sub), (-1.0, -1.0, -sub));

        // f32
        assert_eq!(f32::positive_gauge(-2.25), (-1.0, -1.0, 2.25));
        let (p, c, d) = f32::positive_gauge(-0.0);
        assert_eq!((p, c, d), (1.0, 1.0, 0.0));
        assert!(!d.is_sign_negative());
    }

    #[test]
    fn positive_gauge_complex_edge_cases() {
        // Zero and negative-zero variants
        for (re, im) in [(0.0, 0.0), (-0.0, 0.0), (0.0, -0.0), (-0.0, -0.0)] {
            let (p, c, d) = Complex64::positive_gauge(faer::c64::new(re, im));
            assert_eq!(p, faer::c64::new(1.0, 0.0));
            assert_eq!(c, faer::c64::new(1.0, 0.0));
            assert_eq!(d, faer::c64::new(0.0, 0.0));
            assert!(!d.re.is_sign_negative() && !d.im.is_sign_negative());
        }

        // Real axis
        assert_eq!(
            Complex64::positive_gauge(faer::c64::new(-5.0, 0.0)),
            (
                faer::c64::new(-1.0, 0.0),
                faer::c64::new(-1.0, 0.0),
                faer::c64::new(5.0, 0.0),
            )
        );
        // Pure imaginary
        let (p, c, d) = Complex64::positive_gauge(faer::c64::new(0.0, -4.0));
        assert_eq!(p, faer::c64::new(0.0, -1.0));
        assert_eq!(c, faer::c64::new(0.0, 1.0));
        assert_eq!(d, faer::c64::new(4.0, 0.0));

        // All four quadrants
        for (re, im) in [(3.0, 4.0), (-3.0, 4.0), (-3.0, -4.0), (3.0, -4.0)] {
            let z = faer::c64::new(re, im);
            let (p, c, d) = Complex64::positive_gauge(z);
            assert!((p.re * p.re + p.im * p.im - 1.0).abs() < 1e-15);
            assert_eq!(c, faer::c64::new(p.re, -p.im));
            assert_eq!(d.im, 0.0);
            assert!((d.re - 5.0).abs() < 1e-14);
            let prod = Complex64::entity_mul(p, d);
            assert!((prod.re - re).abs() < 1e-14 && (prod.im - im).abs() < 1e-14);
        }

        // Huge finite values where `hypot` overflows to `+inf`
        let huge = faer::c64::new(f64::MAX, f64::MAX);
        let (p, c, d) = Complex64::positive_gauge(huge);
        assert!(p.re.is_finite() && p.im.is_finite());
        assert!((p.re * p.re + p.im * p.im - 1.0).abs() < 1e-14);
        assert_eq!(c, faer::c64::new(p.re, -p.im));
        assert!(d.re.is_infinite() && d.re.is_sign_positive() && d.im == 0.0);

        // Non-finite complex keeps phase 1
        let nan = faer::c64::new(f64::NAN, 1.0);
        let (p, c, d) = Complex64::positive_gauge(nan);
        assert_eq!(p, faer::c64::new(1.0, 0.0));
        assert_eq!(c, faer::c64::new(1.0, 0.0));
        assert!(d.re.is_nan());

        // Complex32
        let (p, c, d) = Complex32::positive_gauge(faer::c32::new(-3.0, 4.0));
        assert!((p.re + 0.6).abs() < 1e-6 && (p.im - 0.8).abs() < 1e-6);
        assert_eq!(c, faer::c32::new(p.re, -p.im));
        assert_eq!(d.im, 0.0);
        assert!((d.re - 5.0).abs() < 1e-6);
    }
}
