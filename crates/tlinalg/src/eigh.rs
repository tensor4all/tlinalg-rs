//! faer-backed batched Hermitian (self-adjoint) eigendecomposition.
//!
//! Moved from `tenferro-linalg`'s faer backend (same project, MIT OR Apache-2.0).
//!
//! The decomposition reads the **lower** triangle and returns non-decreasing eigenvalues. Every
//! route, [`eigh`] and [`eigh_values`] alike, returns them in the **real** type
//! (`<T as ScalarEntity>::Real`), as [`crate::svd`] does for the singular values.
//!
//! # Borrowed workspace
//!
//! [`eigh_workspace`] reports the bytes a call needs and
//! [`eigh_into`]/[`eigh_into_init`]/[`eigh_values_into`]/[`eigh_values_into_init`] run it from
//! caller-owned storage; [`eigh`]/[`eigh_values`] are the `Vec` wrappers.

use core::mem::MaybeUninit;

use faer::diag::DiagMut;
use faer::dyn_stack::{MemStack, StackReq};
use faer::linalg::evd::ComputeEigenvectors;
use faer::{MatMut, MatRef};
use strided_view::RawStridedRef;

use crate::batch::{self, BatchedRef, FixedOut, Slot, VecOut};
use crate::estimate::{Estimate, Rates};
use crate::scalar::ScalarEntity;
use crate::util::{checked_product, weighted_muladds};
use crate::workspace::{bytes, faer_req, lane_requirement, total_of, zeros};
use crate::{Error, FaerScalar, Op, Result};
use tcontract_exec::Exec;

/// Lane scratch for `n x n` Hermitian eigendecompositions. The eigenvectors are written straight
/// into the caller's output, so only the eigenvalues and faer's workspace live here.
struct EighScratch<'w, E: faer::traits::ComplexField> {
    values: DiagMut<'w, E>,
    mem: &'w mut [MaybeUninit<u8>],
    /// Whether an earlier item has written `values`, so the next one has to be reset first.
    reused: bool,
}

/// faer's eigensolver scratch (empty for `n == 0`, which is never decomposed).
fn evd_req<E: faer::traits::ComplexField>(
    n: usize,
    vectors: ComputeEigenvectors,
    par: faer::ParShape,
) -> StackReq {
    if n == 0 {
        StackReq::EMPTY
    } else {
        faer::linalg::evd::self_adjoint_evd_scratch::<E>(n, vectors, par, Default::default())
    }
}

/// One lane's complete requirement: the eigenvalue diagonal and faer's scratch.
fn eigh_req<E: faer::traits::ComplexField>(
    n: usize,
    vectors: ComputeEigenvectors,
    par: faer::ParShape,
) -> StackReq {
    StackReq::new::<E>(n).and(faer_req(evd_req::<E>(n, vectors, par)))
}

impl<'w, E: faer::traits::ComplexField> EighScratch<'w, E> {
    fn new(
        n: usize,
        vectors: ComputeEigenvectors,
        par: faer::ParShape,
        stack: &'w mut MemStack,
    ) -> Self {
        let zero = <E as faer::traits::ComplexField>::zero_impl();
        let (values, stack) = zeros::<E>(stack, n, &zero);
        let (mem, _) = bytes(
            stack,
            evd_req::<E>(n, vectors, par).unaligned_bytes_required(),
        );
        Self {
            values: DiagMut::from_slice_mut(values),
            mem,
            reused: false,
        }
    }
}

/// Decompose one matrix into the lane scratch.
fn decompose<E: faer::traits::ComplexField>(
    op: Op,
    mat: MatRef<'_, E>,
    vectors: Option<MatMut<'_, E>>,
    scratch: &mut EighScratch<'_, E>,
    par: faer::Par<'_>,
) -> Result<()> {
    // The carved diagonal is already zeroed; only a scratch that an earlier item wrote needs
    // resetting.
    if scratch.reused {
        scratch.values.fill(E::zero_impl());
    }
    scratch.reused = true;
    faer::linalg::evd::self_adjoint_evd(
        mat,
        scratch.values.as_mut(),
        vectors,
        par,
        MemStack::new(&mut *scratch.mem),
        Default::default(),
    )
    .map_err(|_| Error::NonConvergence { op })
}

/// Bytes one batched Hermitian eigendecomposition call needs in its borrowed workspace.
///
/// `vectors` selects the decomposition: `false` sizes the values-only route. The canonical `Op` of
/// the refusal is `Op::Eigh` (`Op::EighValues` for the values-only query).
///
/// # Errors
///
/// [`Error::InvalidArgument`] when a size overflows.
pub fn eigh_workspace<T: FaerScalar>(
    n: usize,
    vectors: bool,
    batch: usize,
    exec: &Exec<'_>,
) -> Result<usize> {
    let compute = if vectors {
        ComputeEigenvectors::Yes
    } else {
        ComputeEigenvectors::No
    };
    eigh_bytes::<T>(Op::Eigh, n, compute, batch, exec)
}

/// [`eigh_workspace`] for the values-only route (the canonical `Op` is `Op::EighValues`).
///
/// # Errors
///
/// As [`eigh_workspace`].
pub fn eigh_values_workspace<T: FaerScalar>(
    n: usize,
    batch: usize,
    exec: &Exec<'_>,
) -> Result<usize> {
    eigh_bytes::<T>(Op::EighValues, n, ComputeEigenvectors::No, batch, exec)
}

/// Reject a shape whose square the lane requirement multiplies.
fn check_shape(op: Op, n: usize) -> Result<()> {
    checked_product(op, "matrix", &[n, n])?;
    Ok(())
}

/// The share of an eigendecomposition's estimated work a team inside one item can pay back.
///
/// Measured width curves (`tlinalg-rs#88`, `docs/design/team-payback.md`): a team inside one `eigh`
/// item is slower than serial up to `256 x 256` (`s(8)` 0.73 to 0.92) and first pays at
/// `512 x 512` (`s(8)` 1.17, f64) — the same boundary as SVD, whose bidiagonalization is the
/// same kind of serial wall.
const PAYBACK_SHARE: f64 = 6.0e-4;

/// The work estimate a Hermitian eigendecomposition reports to the batch policy.
fn work<T: ScalarEntity>(n: usize) -> batch::Work {
    batch::Work::paying(weighted_muladds::<T>((n as f64).powi(3)), PAYBACK_SHARE)
}

/// Cost of one Hermitian eigendecomposition item, including the values only route,
/// in weighted multiply adds: one real scalar multiply add is one unit and a
/// complex scalar counts four.
///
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
/// assert_eq!(tlinalg::eigh::estimate_work::<f64>(8), 512.0);
/// ```
pub fn estimate_work<T: FaerScalar>(n: usize) -> f64 {
    work::<T>(n).total
}

/// The work a team inside one Hermitian eigendecomposition item can pay back.
///
/// This is [`estimate_work`] times the planner's `payback_share`, not a parallel
/// fraction or a predicted speedup. It has the same units, independence and
/// allocation guarantees as [`estimate_work`].
///
/// # Examples
///
/// ```
/// use tlinalg::eigh::{estimate_payback_work, estimate_work};
/// assert_eq!(estimate_payback_work::<f64>(8), estimate_work::<f64>(8) * 6.0e-4);
/// ```
pub fn estimate_payback_work<T: FaerScalar>(n: usize) -> f64 {
    let work = work::<T>(n);
    work.total * work.payback_share
}

/// One Hermitian eigendecomposition item's work, and this host's time for it when the caller
/// calibrated.
///
/// `work` is [`estimate_work`] exactly — the same multiply-add count, unchanged by any
/// calibration. `duration` is `work` divided by [`Rates::bidiagonal`], and is `None` when `rates`
/// is `None`: an uncalibrated caller never receives a made-up time. See [`Rates::calibrate`] for
/// what the probe measures, on which shape, and why the estimate is advisory rather than a
/// measurement of this item.
///
/// The rate is a proxy: it is the `svd` probe's, since no tridiagonal reduction is timed
/// separately. It is the same kind of serial phase, which is not the same as measuring it.
///
/// The values-only route and the caller's `Op` do not enter the model: neither changes the count.
///
/// # Examples
///
/// ```
/// use tlinalg::eigh;
///
/// let uncalibrated = eigh::estimate::<f64>(8, None);
/// assert_eq!(uncalibrated.work, eigh::estimate_work::<f64>(8));
/// assert!(uncalibrated.duration.is_none());
/// ```
pub fn estimate<T: FaerScalar>(n: usize, rates: Option<&Rates>) -> Estimate {
    Estimate::of(work::<T>(n).total, rates.map(Rates::bidiagonal))
}

#[cfg(test)]
pub(crate) fn work_for_test<T: ScalarEntity>(n: usize) -> batch::Work {
    work::<T>(n)
}

/// The query with the caller's operation, so a wrapper reports its own `Op`.
fn eigh_bytes<T: FaerScalar>(
    op: Op,
    n: usize,
    vectors: ComputeEigenvectors,
    batch: usize,
    exec: &Exec<'_>,
) -> Result<usize> {
    let requirement = lane_requirement(
        op,
        exec,
        batch,
        work::<T>(n),
        || check_shape(op, n),
        |par| eigh_req::<T::Entity>(n, vectors, par),
    )?;
    match requirement {
        None => Ok(0),
        Some((lanes, per_lane)) => total_of(op, lanes, per_lane),
    }
}

/// Eigenvalues of every `n x n` Hermitian matrix of a batch, without the vectors, into
/// caller-owned storage.
///
/// `values` holds exactly `n` uninitialised real elements per batch item. Workspace contract as
/// [`crate::qr::qr_into`].
///
/// # Errors
///
/// [`Error::InvalidArgument`] when `input` is not a batch of square matrices or an output length
/// does not match, [`crate::Error::InsufficientWorkspace`] for a short workspace, and
/// [`Error::NonConvergence`] for the lowest-indexed item faer fails to converge on. A short
/// workspace is reported before anything is written; after [`Error::NonConvergence`] the output
/// contents are unspecified (items already run stay written).
pub fn eigh_values_into<T: FaerScalar>(
    op: Op,
    input: RawStridedRef<'_, T>,
    values: &mut [MaybeUninit<<T as ScalarEntity>::Real>],
    workspace: &mut [MaybeUninit<u8>],
    exec: &mut Exec<'_>,
) -> Result<()> {
    eigh_values_slots(op, input, values, workspace, exec)
}

/// Eigenvalues of every `n x n` Hermitian matrix of a batch, without the vectors, into
/// caller-owned, initialised storage.
///
/// The same call as [`eigh_values_into`] with the output initialised (`values` as
/// `&mut [<T as ScalarEntity>::Real]`, the real type also for complex input): same lengths,
/// workspace, token, checks and error order. `values` is overwritten — its contents on entry are
/// never read — and every element is written on success.
///
/// # Errors
///
/// As [`eigh_values_into`]: [`Error::InvalidArgument`] when `input` is not a batch of square
/// matrices or an output length does not match, [`crate::Error::InsufficientWorkspace`] for a short
/// workspace, and [`Error::NonConvergence`] for the lowest-indexed item faer fails to converge on.
/// Every argument error and a short workspace are reported before anything is written, so `values`
/// is untouched; after [`Error::NonConvergence`] its contents are unspecified (items already run
/// stay written).
///
/// # Examples
///
/// ```
/// use strided_view::RawStridedRef;
/// use tcontract_exec::Exec;
/// use tlinalg::{eigh::{eigh_values_into_init, eigh_values_workspace}, Op};
///
/// let a = [2.0_f64, 0.0, 0.0, 1.0];
/// let mut exec = Exec::serial();
/// let mut workspace = vec![
///     core::mem::MaybeUninit::uninit();
///     eigh_values_workspace::<f64>(2, 1, &exec).unwrap()
/// ];
/// let mut values = [f64::NAN; 2];
/// eigh_values_into_init(
///     Op::EighValues, RawStridedRef::new(&a, &[2, 2], &[1, 2], 0).unwrap(),
///     &mut values, &mut workspace, &mut exec,
/// ).unwrap();
/// assert_eq!(values, [1.0, 2.0]);
/// ```
pub fn eigh_values_into_init<T: FaerScalar>(
    op: Op,
    input: RawStridedRef<'_, T>,
    values: &mut [<T as ScalarEntity>::Real],
    workspace: &mut [MaybeUninit<u8>],
    exec: &mut Exec<'_>,
) -> Result<()> {
    eigh_values_slots(op, input, values, workspace, exec)
}

/// The body of [`eigh_values_into`] and [`eigh_values_into_init`], generic over the output slot
/// type.
fn eigh_values_slots<T: FaerScalar, R: Slot<<T as ScalarEntity>::Real>>(
    op: Op,
    input: RawStridedRef<'_, T>,
    values: &mut [R],
    workspace: &mut [MaybeUninit<u8>],
    exec: &mut Exec<'_>,
) -> Result<()> {
    let input = BatchedRef::square(op, "input", input)?;
    let n = input.rows();
    let item_work = work::<T>(n);
    let requirement = lane_requirement(
        op,
        exec,
        input.batch(),
        item_work,
        || check_shape(op, n),
        |par| eigh_req::<T::Entity>(n, ComputeEigenvectors::No, par),
    )?;
    let (lanes, per_lane) = requirement.unwrap_or((1, 0));
    batch::check_workspace(op, workspace, per_lane, lanes)?;
    batch::run(
        op,
        input.batch(),
        exec,
        item_work,
        &mut (FixedOut::<<T as ScalarEntity>::Real, R>::new(
            values,
            n,
            "eigenvalues",
        ),),
        batch::ScratchArena::new(workspace, per_lane),
        |par, stack| {
            EighScratch::<T::Entity>::new(n, ComputeEigenvectors::No, par, MemStack::new(stack))
        },
        |index, (values,), scratch, par| {
            if n == 0 {
                return Ok(());
            }
            decompose(op, input.item(index), None, scratch, par)?;
            let diagonal = scratch.values.as_ref();
            for i in 0..n {
                values.push(T::real_from_entity(diagonal[i]));
            }
            Ok(())
        },
    )
}

/// Eigenvalues of every `n x n` Hermitian matrix of a batch, without the vectors.
///
/// `input` is `[n, n, b...]`; `values` receives `n` non-decreasing real eigenvalues per item.
///
/// This is the `Vec` wrapper of [`eigh_values_into`].
///
/// # Errors
///
/// [`Error::InvalidArgument`] when `input` is not a batch of square matrices, and
/// [`Error::NonConvergence`] for the lowest-indexed item faer fails to converge on. `values` is
/// empty on error.
///
/// # Examples
///
/// ```
/// use strided_view::RawStridedRef;
/// use tcontract_exec::Exec;
/// use tlinalg::{eigh::eigh_values, Op};
///
/// let a = [2.0_f64, 0.0, 0.0, 1.0];
/// let mut w = Vec::new();
/// eigh_values(
///     Op::EighValues, RawStridedRef::new(&a, &[2, 2], &[1, 2], 0).unwrap(), &mut w,
///     &mut Exec::serial(),
/// ).unwrap();
/// assert_eq!(w, [1.0, 2.0]);
/// ```
pub fn eigh_values<T: FaerScalar>(
    op: Op,
    input: RawStridedRef<'_, T>,
    values: &mut Vec<<T as ScalarEntity>::Real>,
    exec: &mut Exec<'_>,
) -> Result<()> {
    values.clear();
    let input = BatchedRef::square(op, "input", input)?;
    let n = input.rows();
    // The published order: operand validation before any workspace query or allocation.
    check_shape(op, n)?;
    let batch = input.batch();
    let bytes = eigh_bytes::<T>(op, n, ComputeEigenvectors::No, batch, exec)?;
    let mut workspace = vec![MaybeUninit::<u8>::uninit(); bytes];
    let mut values_out = VecOut::new(values, checked_product(op, "eigenvalues", &[n, batch])?);
    eigh_values_into(op, input.raw(), values_out.spare(), &mut workspace, exec)?;
    values_out.publish();
    Ok(())
}

/// Eigendecomposition of every `n x n` Hermitian matrix of a batch into caller-owned storage,
/// `A = V diag(w) Vᴴ`.
///
/// `values` holds `n` uninitialised real elements and `vectors` `n * n` uninitialised elements per
/// batch item. Workspace
/// contract as [`crate::qr::qr_into`].
///
/// # Errors
///
/// As [`eigh_values_into`], plus [`Error::InvalidArgument`] when the vector count overflows.
pub fn eigh_into<T: FaerScalar>(
    op: Op,
    input: RawStridedRef<'_, T>,
    values: &mut [MaybeUninit<<T as ScalarEntity>::Real>],
    vectors: &mut [MaybeUninit<T>],
    workspace: &mut [MaybeUninit<u8>],
    exec: &mut Exec<'_>,
) -> Result<()> {
    eigh_slots(op, input, values, vectors, workspace, exec)
}

/// Eigendecomposition of every `n x n` Hermitian matrix of a batch into caller-owned, initialised
/// storage, `A = V diag(w) Vᴴ`.
///
/// The same call as [`eigh_into`] with the outputs initialised (`values` as
/// `&mut [<T as ScalarEntity>::Real]`, `vectors` as `&mut [T]`): same lengths, workspace, token,
/// checks and error order. The outputs are overwritten — their contents on entry are never read —
/// and every element is written on success.
///
/// # Errors
///
/// As [`eigh_into`]: [`Error::InvalidArgument`] when `input` is not a batch of square matrices, an
/// output length does not match, or the vector count overflows,
/// [`crate::Error::InsufficientWorkspace`] for a short workspace, and [`Error::NonConvergence`] for
/// the lowest-indexed item faer fails to converge on. Every argument error and a short workspace
/// are reported before anything is written, so the outputs are untouched; after
/// [`Error::NonConvergence`] their contents are unspecified (items already run stay written).
///
/// # Examples
///
/// ```
/// use strided_view::RawStridedRef;
/// use tcontract_exec::Exec;
/// use tlinalg::{eigh::{eigh_into_init, eigh_workspace}, Op};
///
/// let a = [2.0_f64, 0.0, 0.0, 1.0];
/// let mut exec = Exec::serial();
/// let mut workspace =
///     vec![core::mem::MaybeUninit::uninit(); eigh_workspace::<f64>(2, true, 1, &exec).unwrap()];
/// let (mut w, mut v) = ([f64::NAN; 2], [f64::NAN; 4]);
/// eigh_into_init(
///     Op::Eigh, RawStridedRef::new(&a, &[2, 2], &[1, 2], 0).unwrap(), &mut w, &mut v,
///     &mut workspace, &mut exec,
/// ).unwrap();
/// assert_eq!(w, [1.0, 2.0]);
/// ```
pub fn eigh_into_init<T: FaerScalar>(
    op: Op,
    input: RawStridedRef<'_, T>,
    values: &mut [<T as ScalarEntity>::Real],
    vectors: &mut [T],
    workspace: &mut [MaybeUninit<u8>],
    exec: &mut Exec<'_>,
) -> Result<()> {
    eigh_slots(op, input, values, vectors, workspace, exec)
}

/// The body of [`eigh_into`] and [`eigh_into_init`], generic over the output slot types (`R` for
/// the real eigenvalues, `S` for the vectors).
fn eigh_slots<T: FaerScalar, R: Slot<<T as ScalarEntity>::Real>, S: Slot<T>>(
    op: Op,
    input: RawStridedRef<'_, T>,
    values: &mut [R],
    vectors: &mut [S],
    workspace: &mut [MaybeUninit<u8>],
    exec: &mut Exec<'_>,
) -> Result<()> {
    let input = BatchedRef::square(op, "input", input)?;
    let n = input.rows();
    let v_len = checked_product(op, "eigenvector matrix", &[n, n])?;
    let item_work = work::<T>(n);
    let requirement = lane_requirement(
        op,
        exec,
        input.batch(),
        item_work,
        || check_shape(op, n),
        |par| eigh_req::<T::Entity>(n, ComputeEigenvectors::Yes, par),
    )?;
    let (lanes, per_lane) = requirement.unwrap_or((1, 0));
    batch::check_workspace(op, workspace, per_lane, lanes)?;
    batch::run(
        op,
        input.batch(),
        exec,
        item_work,
        &mut (
            FixedOut::<<T as ScalarEntity>::Real, R>::new(values, n, "eigenvalues"),
            FixedOut::<T, S>::new(vectors, v_len, "eigenvectors"),
        ),
        batch::ScratchArena::new(workspace, per_lane),
        |par, stack| {
            EighScratch::<T::Entity>::new(n, ComputeEigenvectors::Yes, par, MemStack::new(stack))
        },
        |index, (values, vectors), scratch, par| {
            if n == 0 {
                return Ok(());
            }
            // The output region is zeroed before faer sees it, as the lane scratch was.
            let region = vectors.fill(v_len, |_| T::default());
            let region = T::entity_slice_mut(region);
            let target = MatMut::from_column_major_slice_mut(region, n, n);
            decompose(op, input.item(index), Some(target), scratch, par)?;
            let diagonal = scratch.values.as_ref();
            for i in 0..n {
                values.push(T::real_from_entity(diagonal[i]));
            }
            Ok(())
        },
    )
}

/// Eigendecomposition of every `n x n` Hermitian matrix of a batch, `A = V diag(w) Vᴴ`.
///
/// `input` is `[n, n, b...]`. Per item, `values` receives the `n` non-decreasing real eigenvalues
/// and `vectors` the column-major `n x n`
/// eigenvectors.
///
/// This is the `Vec` wrapper of [`eigh_into`].
///
/// # Errors
///
/// [`Error::InvalidArgument`] when `input` is not a batch of square matrices or the vector count
/// overflows, and [`Error::NonConvergence`] for the lowest-indexed item faer fails to converge on.
/// The outputs are empty on error.
///
/// # Examples
///
/// ```
/// use strided_view::RawStridedRef;
/// use tcontract_exec::Exec;
/// use tlinalg::{eigh::eigh, Op};
///
/// let a = [2.0_f64, 0.0, 0.0, 1.0];
/// let (mut w, mut v) = (Vec::new(), Vec::new());
/// eigh(
///     Op::Eigh, RawStridedRef::new(&a, &[2, 2], &[1, 2], 0).unwrap(), &mut w, &mut v,
///     &mut Exec::serial(),
/// ).unwrap();
/// assert_eq!(w, [1.0, 2.0]);
/// assert_eq!(v.len(), 4);
/// ```
pub fn eigh<T: FaerScalar>(
    op: Op,
    input: RawStridedRef<'_, T>,
    values: &mut Vec<<T as ScalarEntity>::Real>,
    vectors: &mut Vec<T>,
    exec: &mut Exec<'_>,
) -> Result<()> {
    values.clear();
    vectors.clear();
    let input = BatchedRef::square(op, "input", input)?;
    let n = input.rows();
    let v_len = checked_product(op, "eigenvector matrix", &[n, n])?;
    // The published order: operand validation before any workspace query or allocation.
    check_shape(op, n)?;
    let batch = input.batch();
    let bytes = eigh_bytes::<T>(op, n, ComputeEigenvectors::Yes, batch, exec)?;
    let mut workspace = vec![MaybeUninit::<u8>::uninit(); bytes];
    let mut values_out = VecOut::new(values, checked_product(op, "eigenvalues", &[n, batch])?);
    let mut vectors_out = VecOut::new(
        vectors,
        checked_product(op, "eigenvectors", &[v_len, batch])?,
    );
    eigh_into(
        op,
        input.raw(),
        values_out.spare(),
        vectors_out.spare(),
        &mut workspace,
        exec,
    )?;
    values_out.publish();
    vectors_out.publish();
    Ok(())
}
