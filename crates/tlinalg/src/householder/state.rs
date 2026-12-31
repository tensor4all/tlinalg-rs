//! Operations on a compact Householder state: append, from-factors, `R`, `Q` columns and `Q B`.
//!
//! Moved from `tenferro-linalg` (tensor4all/tlinalg-rs#169) with their arithmetic unchanged: the
//! same kernels run in the same order on the same intermediate matrices, and every stage takes its
//! own batch decision, so a call has the width it had when the host composed the stages.
//!
//! [`append`] and [`from_factors`] run several stages over the whole batch and keep the
//! intermediate matrices of every item in the borrowed workspace, so their workspace grows with the
//! batch. The other operations have one stage.

use core::mem::MaybeUninit;
use core::ops::Range;

use faer::dyn_stack::{MemStack, StackReq};
use faer::{Accum, MatMut, MatRef};
use tcontract_exec::Exec;

use super::{
    apply_reflectors_bytes, apply_reflectors_into, apply_reflectors_item, apply_req, apply_work,
    check_apply_shape, compact_factor_bytes, compact_factor_into_init, head_one, ApplyScratch,
    ReflectorShape,
};
use crate::batch::{self, fixed_out, in_place, Outputs, ScratchArena, VecOut};
use crate::util::{checked_product, invalid};
use crate::workspace::{bytes, filled, lane_requirement, zeros};
use crate::{Error, FaerScalar, Op, Result};

/// The work a pass that only copies elements reports to the batch policy: none, so it takes no team.
const COPY_WORK: f64 = 0.0;

/// Reject a batch buffer that does not hold `batch` items of `item` elements.
fn check_len<T>(
    op: Op,
    role: &'static str,
    data: &[T],
    item: &[usize],
    batch: usize,
) -> Result<()> {
    let item_len = checked_product(op, role, item)?;
    if data.len() != checked_product(op, role, &[item_len, batch])? {
        return Err(Error::Inconsistent {
            op,
            detail: "batch buffers describe different batches",
        });
    }
    Ok(())
}

/// Reject a `rows x cols` state whose buffers do not hold `batch` items.
fn check_state<T>(
    op: Op,
    rows: usize,
    cols: usize,
    batch: usize,
    packed: &[T],
    coeff: &[T],
) -> Result<()> {
    check_len(op, "packed state", packed, &[rows, cols], batch)?;
    check_len(op, "coefficients", coeff, &[rows.min(cols)], batch)
}

/// Item `index` of a compact batch of `len` elements per item.
fn item<T>(data: &[T], len: usize, index: usize) -> &[T] {
    &data[index * len..(index + 1) * len]
}

/// A copy of `source` carved from `stack`.
fn copied<'w, T: Copy>(stack: &'w mut MemStack, source: &[T]) -> (&'w mut [T], &'w mut MemStack) {
    let mut next = 0;
    filled(stack, source.len(), || {
        next += 1;
        source[next - 1]
    })
}

/// The byte count of a requirement, or the typed refusal when it overflows.
fn requirement_bytes(op: Op, req: StackReq) -> Result<usize> {
    match req.unaligned_bytes_required() {
        usize::MAX => Err(invalid(
            op,
            "workspace",
            "the workspace requirement overflows usize",
        )),
        bytes => Ok(bytes),
    }
}

/// An uninitialised workspace of `bytes` bytes for a `Vec` wrapper.
fn workspace_of(bytes: usize) -> Vec<MaybeUninit<u8>> {
    vec![MaybeUninit::uninit(); bytes]
}

// ---------------------------------------------------------------------------------------------
// Append
// ---------------------------------------------------------------------------------------------

/// The dimensions of a batched column append.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AppendShape {
    /// Rows of the state and of the block.
    pub rows: usize,
    /// Columns the state already holds.
    pub cols: usize,
    /// Columns of the block to append.
    pub block_cols: usize,
}

/// What [`append_into`] derives from its shape: the stages and their storage.
struct AppendPlan {
    /// Reflectors of the old state.
    old_k: usize,
    /// Columns of the new state.
    new_cols: usize,
    /// Rows below the old reflectors, which the new ones factor.
    trailing_rows: usize,
    /// Elements of the transformed block, the trailing block and its coefficients, whole batch.
    block_len: usize,
    trailing_len: usize,
    trailing_coeff_len: usize,
    apply: ReflectorShape,
    /// Bytes of the larger of the two stage workspaces.
    stage_bytes: usize,
    /// Bytes of the whole call.
    bytes: usize,
}

impl AppendPlan {
    fn new<T: FaerScalar>(
        op: Op,
        shape: AppendShape,
        batch: usize,
        exec: &Exec<'_>,
    ) -> Result<Self> {
        let AppendShape {
            rows,
            cols,
            block_cols,
        } = shape;
        let new_cols = cols.checked_add(block_cols).ok_or_else(|| {
            invalid(
                op,
                "configuration",
                "shape: column count overflows usize".to_string(),
            )
        })?;
        let old_k = rows.min(cols);
        let trailing_rows = rows - old_k;
        let apply = ReflectorShape {
            rows,
            a_cols: cols,
            cols: block_cols,
            k: old_k,
        };
        let mut plan = Self {
            old_k,
            new_cols,
            trailing_rows,
            block_len: 0,
            trailing_len: 0,
            trailing_coeff_len: 0,
            apply,
            stage_bytes: 0,
            bytes: 0,
        };
        if batch == 0 {
            return Ok(plan);
        }
        checked_product(op, "packed state", &[rows, new_cols, batch])?;
        plan.block_len = checked_product(op, "transformed block", &[rows, block_cols, batch])?;
        plan.trailing_len =
            checked_product(op, "trailing block", &[trailing_rows, block_cols, batch])?;
        plan.trailing_coeff_len =
            checked_product(op, "coefficients", &[trailing_rows.min(block_cols), batch])?;
        plan.stage_bytes =
            apply_reflectors_bytes::<T>(op, apply, batch, true, exec)?.max(compact_factor_bytes::<
                T,
            >(
                op,
                trailing_rows,
                block_cols,
                batch,
                exec,
            )?);
        plan.bytes = requirement_bytes(
            op,
            StackReq::new::<T>(plan.block_len)
                .and(StackReq::new::<T>(plan.trailing_len))
                .and(StackReq::new::<T>(plan.trailing_coeff_len))
                .and(StackReq::new::<u8>(plan.stage_bytes)),
        )?;
        Ok(plan)
    }
}

/// Bytes one batched [`append_into`] call needs in its borrowed workspace.
///
/// The workspace holds the transformed blocks of the whole batch, so it grows with `batch`.
///
/// # Errors
///
/// [`Error::InvalidArgument`] when a size overflows (canonical `Op` is `Op::HouseholderQrAppend`).
///
/// # Examples
///
/// ```
/// use tcontract_exec::Exec;
/// use tlinalg::householder::{append_workspace, AppendShape};
///
/// let shape = AppendShape { rows: 4, cols: 2, block_cols: 1 };
/// // At least the transformed 4 x 1 block.
/// assert!(append_workspace::<f64>(shape, 1, &Exec::serial()).unwrap() >= 4 * 8);
/// assert_eq!(append_workspace::<f64>(shape, 0, &Exec::serial()).unwrap(), 0);
/// ```
pub fn append_workspace<T: FaerScalar>(
    shape: AppendShape,
    batch: usize,
    exec: &Exec<'_>,
) -> Result<usize> {
    Ok(AppendPlan::new::<T>(Op::HouseholderQrAppend, shape, batch, exec)?.bytes)
}

/// Append a column block to every compact state of a batch, from caller-owned workspace storage.
///
/// Per item, `packed` and `coeff` hold the state of a `rows x cols` matrix `A` and `block` a compact
/// `rows x block_cols` matrix `B`. `new_packed` receives the `rows x (cols + block_cols)` state of
/// `[A B]` and `new_coeff` its `min(rows, cols + block_cols)` coefficients. The existing columns and
/// reflectors are copied unchanged: the block is transformed by `Qᴴ`, and only its rows below the
/// old reflectors are factored. An empty block copies the state; a state with `cols >= rows` gains
/// columns of `R` and no reflector. Workspace contract as [`crate::qr::qr_into`]
/// ([`append_workspace`]).
///
/// # Errors
///
/// [`Error::InvalidArgument`] when a size overflows or an output does not hold the queried length,
/// [`Error::Inconsistent`] when an input length does not match `batch` items of its shape, and
/// [`Error::InsufficientWorkspace`] for a short workspace. Every error is reported before an output
/// is written.
// INVARIANT: shape, batch, state, block, outputs, workspace, token are distinct operands.
#[allow(clippy::too_many_arguments)]
pub fn append_into<T: FaerScalar>(
    op: Op,
    shape: AppendShape,
    batch: usize,
    packed: &[T],
    coeff: &[T],
    block: &[T],
    new_packed: &mut [MaybeUninit<T>],
    new_coeff: &mut [MaybeUninit<T>],
    workspace: &mut [MaybeUninit<u8>],
    exec: &mut Exec<'_>,
) -> Result<()> {
    let AppendShape {
        rows,
        cols,
        block_cols,
    } = shape;
    let plan = AppendPlan::new::<T>(op, shape, batch, exec)?;
    let AppendPlan {
        old_k,
        new_cols,
        trailing_rows,
        ..
    } = plan;
    check_state(op, rows, cols, batch, packed, coeff)?;
    check_len(op, "block", block, &[rows, block_cols], batch)?;
    let packed_len = checked_product(op, "packed state", &[rows, new_cols])?;
    let mut outputs = (
        fixed_out(new_packed, packed_len, "packed state"),
        fixed_out(new_coeff, rows.min(new_cols), "coefficients"),
    );
    outputs.prepare(op, batch)?;
    batch::check_workspace(op, workspace, plan.bytes, 1)?;
    if batch == 0 {
        return Ok(());
    }

    let stack = MemStack::new(workspace);
    let (transformed, stack) = copied(stack, block);
    let (trailing, stack) = zeros::<T>(stack, plan.trailing_len, &T::default());
    let (trailing_coeff, stack) = zeros::<T>(stack, plan.trailing_coeff_len, &T::default());
    let (stage, _) = bytes(stack, plan.stage_bytes);
    apply_reflectors_into(
        op,
        plan.apply,
        batch,
        packed,
        coeff,
        transformed,
        true,
        stage,
        exec,
    )?;
    if trailing_rows != 0 {
        // Columns are contiguous over the whole batch, so one walk covers every item.
        for (below, column) in trailing
            .chunks_exact_mut(trailing_rows)
            .zip(transformed.chunks_exact(rows))
        {
            below.copy_from_slice(&column[old_k..]);
        }
        compact_factor_into_init(
            op,
            trailing_rows,
            block_cols,
            batch,
            trailing,
            trailing_coeff,
            stage,
            exec,
        )?;
    }

    let (transformed, trailing, trailing_coeff) = (&*transformed, &*trailing, &*trailing_coeff);
    batch::run(
        op,
        batch,
        exec,
        COPY_WORK,
        &mut outputs,
        ScratchArena::new(&mut [], 0),
        |_, _| (),
        |index, (new_packed, new_coeff), _, _| {
            new_packed.push_slice(item(packed, rows * cols, index));
            let upper = item(transformed, rows * block_cols, index);
            let lower = item(trailing, trailing_rows * block_cols, index);
            for col in 0..block_cols {
                new_packed.push_slice(&upper[col * rows..col * rows + old_k]);
                new_packed.push_slice(item(lower, trailing_rows, col));
            }
            new_coeff.push_slice(item(coeff, old_k, index));
            new_coeff.push_slice(item(trailing_coeff, trailing_rows.min(block_cols), index));
            Ok(())
        },
    )
}

/// Append a column block to every compact state of a batch.
///
/// This is the wrapper of [`append_into`]: `new_packed` and `new_coeff` are cleared, then filled
/// with the enlarged state.
///
/// # Errors
///
/// [`Error::InvalidArgument`] when a size overflows, and [`Error::Inconsistent`] when an input
/// length does not match `batch` items of its shape. The outputs are empty on error.
///
/// # Examples
///
/// ```
/// use tcontract_exec::Exec;
/// use tlinalg::householder::{append, apply_q_left, compact_factor, extract_r, AppendShape};
/// use tlinalg::Op;
///
/// let exec = &mut Exec::serial();
/// let (mut packed, mut coeff) = (vec![3.0_f64, 4.0, 0.0], Vec::new());
/// compact_factor(Op::HouseholderQr, 3, 1, 1, &mut packed, &mut coeff, exec).unwrap();
/// // Append the column (1, 2, 2).
/// let shape = AppendShape { rows: 3, cols: 1, block_cols: 1 };
/// let (mut new_packed, mut new_coeff) = (Vec::new(), Vec::new());
/// append(
///     Op::HouseholderQrAppend, shape, 1, &packed, &coeff, &[1.0, 2.0, 2.0],
///     &mut new_packed, &mut new_coeff, exec,
/// ).unwrap();
/// // Q R is the matrix with both columns.
/// let (mut r, mut a) = (Vec::new(), Vec::new());
/// extract_r(Op::HouseholderQrR, 3, 2, 1, &new_packed, false, &mut r, exec).unwrap();
/// apply_q_left(
///     Op::HouseholderQrApplyQLeft, 3, 2, 2, 1, &new_packed, &new_coeff, &r, false, &mut a, exec,
/// ).unwrap();
/// for (got, want) in a.iter().zip([3.0, 4.0, 0.0, 1.0, 2.0, 2.0]) {
///     assert!((got - want).abs() < 1e-12);
/// }
/// ```
// INVARIANT: shape, batch, state, block, outputs, token are distinct operands.
#[allow(clippy::too_many_arguments)]
pub fn append<T: FaerScalar>(
    op: Op,
    shape: AppendShape,
    batch: usize,
    packed: &[T],
    coeff: &[T],
    block: &[T],
    new_packed: &mut Vec<T>,
    new_coeff: &mut Vec<T>,
    exec: &mut Exec<'_>,
) -> Result<()> {
    new_packed.clear();
    new_coeff.clear();
    let plan = AppendPlan::new::<T>(op, shape, batch, exec)?;
    let (rows, new_cols) = (shape.rows, plan.new_cols);
    // Before the allocations, so an inconsistent call does not size them from its shape.
    check_state(op, rows, shape.cols, batch, packed, coeff)?;
    check_len(op, "block", block, &[rows, shape.block_cols], batch)?;
    let mut workspace = workspace_of(plan.bytes);
    let mut packed_out = VecOut::new(
        new_packed,
        checked_product(op, "packed state", &[rows, new_cols, batch])?,
    );
    let mut coeff_out = VecOut::new(
        new_coeff,
        checked_product(op, "coefficients", &[rows.min(new_cols), batch])?,
    );
    append_into(
        op,
        shape,
        batch,
        packed,
        coeff,
        block,
        packed_out.spare(),
        coeff_out.spare(),
        &mut workspace,
        exec,
    )?;
    packed_out.publish();
    coeff_out.publish();
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// From factors
// ---------------------------------------------------------------------------------------------

/// The dimensions of a batched state construction from factors.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FromFactorsShape {
    /// Rows of `Q`.
    pub rows: usize,
    /// Columns of `Q` and rows of `R`, at most `min(rows, cols)`.
    pub q_cols: usize,
    /// Columns of `R`.
    pub cols: usize,
}

/// What [`from_factors_into`] derives from its shape: the storage of its stages.
struct FromFactorsPlan {
    /// Elements of the packed `Q`, its triangular factor and the folded `R`, whole batch.
    q_len: usize,
    t_len: usize,
    r_len: usize,
    q_coeff_len: usize,
    /// Bytes of the factorization of `Q`.
    stage_bytes: usize,
    /// Bytes of the whole call.
    bytes: usize,
}

impl FromFactorsPlan {
    fn new<T: FaerScalar>(
        op: Op,
        shape: FromFactorsShape,
        batch: usize,
        exec: &Exec<'_>,
    ) -> Result<Self> {
        let FromFactorsShape { rows, q_cols, cols } = shape;
        if q_cols > rows.min(cols) {
            return Err(invalid(
                op,
                "configuration",
                "shape: Q column count must not exceed min(Q rows, R columns)",
            ));
        }
        let mut plan = Self {
            q_len: 0,
            t_len: 0,
            r_len: 0,
            q_coeff_len: 0,
            stage_bytes: 0,
            bytes: 0,
        };
        if batch == 0 {
            return Ok(plan);
        }
        checked_product(op, "packed state", &[rows, cols, batch])?;
        plan.q_len = checked_product(op, "packed Q", &[rows, q_cols, batch])?;
        plan.t_len = checked_product(op, "triangular factor", &[q_cols, q_cols, batch])?;
        plan.r_len = checked_product(op, "folded R", &[q_cols, cols, batch])?;
        plan.q_coeff_len = checked_product(op, "coefficients", &[q_cols, batch])?;
        plan.stage_bytes = compact_factor_bytes::<T>(op, rows, q_cols, batch, exec)?;
        plan.bytes = requirement_bytes(
            op,
            StackReq::new::<T>(plan.q_len)
                .and(StackReq::new::<T>(plan.q_coeff_len))
                .and(StackReq::new::<T>(plan.t_len))
                .and(StackReq::new::<T>(plan.r_len))
                .and(StackReq::new::<u8>(plan.stage_bytes)),
        )?;
        Ok(plan)
    }
}

/// Bytes one batched [`from_factors_into`] call needs in its borrowed workspace.
///
/// The workspace holds the factored `Q` and the folded `R` of the whole batch, so it grows with
/// `batch`.
///
/// # Errors
///
/// [`Error::InvalidArgument`] when `q_cols` exceeds `rows` or `cols`, or a size overflows (canonical
/// `Op` is `Op::HouseholderQrFromFactors`).
///
/// # Examples
///
/// ```
/// use tcontract_exec::Exec;
/// use tlinalg::householder::{from_factors_workspace, FromFactorsShape};
///
/// let shape = FromFactorsShape { rows: 4, q_cols: 2, cols: 3 };
/// // At least the packed 4 x 2 Q and the folded 2 x 3 R.
/// assert!(from_factors_workspace::<f64>(shape, 1, &Exec::serial()).unwrap() >= (8 + 6) * 8);
/// let wide_q = FromFactorsShape { rows: 2, q_cols: 3, cols: 3 };
/// assert!(from_factors_workspace::<f64>(wide_q, 1, &Exec::serial()).is_err());
/// ```
pub fn from_factors_workspace<T: FaerScalar>(
    shape: FromFactorsShape,
    batch: usize,
    exec: &Exec<'_>,
) -> Result<usize> {
    Ok(FromFactorsPlan::new::<T>(Op::HouseholderQrFromFactors, shape, batch, exec)?.bytes)
}

/// Build the compact state of every product `Q R` of a batch, from caller-owned workspace storage.
///
/// Per item, `q` is a compact `rows x q_cols` matrix, which need not have orthonormal columns, and
/// `r` a compact, exactly upper-trapezoidal `q_cols x cols` one. `packed` receives the `rows x cols`
/// state of `Q R` and `coeff` its `min(rows, cols)` coefficients: `Q = Q_h T` is factored and `T R`
/// folded into the stored `R`, so the product `Q R` is never formed. The reflectors past `q_cols`
/// are identities, stored as zero vectors with coefficient zero. Workspace contract as
/// [`crate::qr::qr_into`] ([`from_factors_workspace`]), except for the packing buffers of `T R` and
/// of the factorization of `Q`: above 16³ multiply-adds (and for complex products on aarch64
/// without FCMA, at any size) the GEMM backend keeps those per thread, so a thread's first or
/// largest call may allocate them. On the `t4a-gemm` fallback backend a buffer above the retention
/// cap (the larger of L2 and L3, at least 32 MiB) is not retained and is allocated on every call.
/// The backend's host detection allocates as well, in the process's first such product and, on Apple
/// aarch64, in the first one of each real precision (`f32` with `Complex32`, `f64` with
/// `Complex64`).
///
/// # Errors
///
/// [`Error::InvalidArgument`] when `q_cols` exceeds `rows` or `cols`, `r` has a nonzero (or NaN)
/// entry below its diagonal, a size overflows, or an output does not hold the queried length;
/// [`Error::Inconsistent`] when an input length does not match `batch` items of its shape; and
/// [`Error::InsufficientWorkspace`] for a short workspace. Every error is reported before an output
/// is written.
// INVARIANT: shape, batch, factors, outputs, workspace, token are distinct operands.
#[allow(clippy::too_many_arguments)]
pub fn from_factors_into<T: FaerScalar>(
    op: Op,
    shape: FromFactorsShape,
    batch: usize,
    q: &[T],
    r: &[T],
    packed: &mut [MaybeUninit<T>],
    coeff: &mut [MaybeUninit<T>],
    workspace: &mut [MaybeUninit<u8>],
    exec: &mut Exec<'_>,
) -> Result<()> {
    let FromFactorsShape { rows, q_cols, cols } = shape;
    let plan = FromFactorsPlan::new::<T>(op, shape, batch, exec)?;
    check_len(op, "Q", q, &[rows, q_cols], batch)?;
    check_len(op, "R", r, &[q_cols, cols], batch)?;
    if q_cols != 0 {
        for (index, column) in r.chunks_exact(q_cols).enumerate() {
            let below = (index % cols + 1).min(q_cols);
            if column[below..].iter().any(|value| *value != T::default()) {
                return Err(invalid(op, "configuration", "R must be upper trapezoidal"));
            }
        }
    }
    let k = rows.min(cols);
    let packed_len = checked_product(op, "packed state", &[rows, cols])?;
    let mut outputs = (
        fixed_out(packed, packed_len, "packed state"),
        fixed_out(coeff, k, "coefficients"),
    );
    outputs.prepare(op, batch)?;
    batch::check_workspace(op, workspace, plan.bytes, 1)?;
    if batch == 0 {
        return Ok(());
    }

    let stack = MemStack::new(workspace);
    let (q_packed, stack) = copied(stack, q);
    let (q_coeff, stack) = zeros::<T>(stack, plan.q_coeff_len, &T::default());
    let (t, stack) = zeros::<T>(stack, plan.t_len, &T::default());
    let (folded, stack) = zeros::<T>(stack, plan.r_len, &T::default());
    let (stage, _) = bytes(stack, plan.stage_bytes);
    compact_factor_into_init(op, rows, q_cols, batch, q_packed, q_coeff, stage, exec)?;
    if q_cols != 0 {
        for (index, (upper, column)) in t
            .chunks_exact_mut(q_cols)
            .zip(q_packed.chunks_exact(rows))
            .enumerate()
        {
            let len = index % q_cols + 1;
            upper[..len].copy_from_slice(&column[..len]);
        }
        fold_r::<T>(op, shape, batch, t, r, folded, exec)?;
    }

    let (q_packed, q_coeff, folded) = (&*q_packed, &*q_coeff, &*folded);
    batch::run(
        op,
        batch,
        exec,
        COPY_WORK,
        &mut outputs,
        ScratchArena::new(&mut [], 0),
        |_, _| (),
        |index, (packed, coeff), _, _| {
            let q_packed = item(q_packed, rows * q_cols, index);
            let folded = item(folded, q_cols * cols, index);
            for col in 0..cols {
                let upper = item(folded, q_cols, col);
                if col < q_cols {
                    packed.push_slice(&upper[..col + 1]);
                    packed.push_slice(&item(q_packed, rows, col)[col + 1..]);
                } else {
                    packed.push_slice(upper);
                    packed.fill_zeroed(rows - q_cols);
                }
            }
            coeff.push_slice(item(q_coeff, q_cols, index));
            coeff.fill_zeroed(k - q_cols);
            Ok(())
        },
    )
}

/// `folded = T R` per item, for `q_cols != 0`.
fn fold_r<T: FaerScalar>(
    op: Op,
    shape: FromFactorsShape,
    batch: usize,
    t: &[T],
    r: &[T],
    folded: &mut [T],
    exec: &mut Exec<'_>,
) -> Result<()> {
    let FromFactorsShape { q_cols, cols, .. } = shape;
    let r_len = q_cols * cols;
    // Not weighted for a complex scalar: this is the count the host reported, kept so the product
    // runs at the width it had.
    let muladds = q_cols as f64 * q_cols as f64 * cols as f64;
    batch::run(
        op,
        batch,
        exec,
        muladds,
        &mut (in_place(folded, r_len, "folded R"),),
        ScratchArena::new(&mut [], 0),
        |_, _| (),
        |index, (folded,), _, par| {
            let t = T::entity_slice(item(t, q_cols * q_cols, index));
            let r = T::entity_slice(item(r, r_len, index));
            faer::linalg::matmul::matmul(
                MatMut::from_column_major_slice_mut(T::entity_slice_mut(folded), q_cols, cols),
                Accum::Replace,
                MatRef::from_column_major_slice(t, q_cols, q_cols),
                MatRef::from_column_major_slice(r, q_cols, cols),
                head_one::<T>(),
                par,
            );
            Ok(())
        },
    )
}

/// Build the compact state of every product `Q R` of a batch.
///
/// This is the wrapper of [`from_factors_into`]: `packed` and `coeff` are cleared, then filled.
///
/// # Errors
///
/// [`Error::InvalidArgument`] when `q_cols` exceeds `rows` or `cols`, `r` is not upper trapezoidal,
/// or a size overflows, and [`Error::Inconsistent`] when an input length does not match `batch`
/// items of its shape. The outputs are empty on error.
///
/// # Examples
///
/// ```
/// use tcontract_exec::Exec;
/// use tlinalg::householder::{apply_q_left, extract_r, from_factors, FromFactorsShape};
/// use tlinalg::Op;
///
/// let exec = &mut Exec::serial();
/// // Q = (3, 4), not normalized, and R = (2, 1): Q R = [6 3; 8 4].
/// let shape = FromFactorsShape { rows: 2, q_cols: 1, cols: 2 };
/// let (mut packed, mut coeff) = (Vec::new(), Vec::new());
/// from_factors(
///     Op::HouseholderQrFromFactors, shape, 1, &[3.0_f64, 4.0], &[2.0, 1.0],
///     &mut packed, &mut coeff, exec,
/// ).unwrap();
/// let (mut r, mut a) = (Vec::new(), Vec::new());
/// extract_r(Op::HouseholderQrR, 2, 2, 1, &packed, false, &mut r, exec).unwrap();
/// apply_q_left(
///     Op::HouseholderQrApplyQLeft, 2, 2, 2, 1, &packed, &coeff, &r, false, &mut a, exec,
/// ).unwrap();
/// for (got, want) in a.iter().zip([6.0, 8.0, 3.0, 4.0]) {
///     assert!((got - want).abs() < 1e-12);
/// }
/// ```
// INVARIANT: shape, batch, factors, outputs, token are distinct operands.
#[allow(clippy::too_many_arguments)]
pub fn from_factors<T: FaerScalar>(
    op: Op,
    shape: FromFactorsShape,
    batch: usize,
    q: &[T],
    r: &[T],
    packed: &mut Vec<T>,
    coeff: &mut Vec<T>,
    exec: &mut Exec<'_>,
) -> Result<()> {
    packed.clear();
    coeff.clear();
    let FromFactorsShape { rows, q_cols, cols } = shape;
    let plan = FromFactorsPlan::new::<T>(op, shape, batch, exec)?;
    // Before the allocations, so an inconsistent call does not size them from its shape.
    check_len(op, "Q", q, &[rows, q_cols], batch)?;
    check_len(op, "R", r, &[q_cols, cols], batch)?;
    let mut workspace = workspace_of(plan.bytes);
    let mut packed_out = VecOut::new(
        packed,
        checked_product(op, "packed state", &[rows, cols, batch])?,
    );
    let mut coeff_out = VecOut::new(
        coeff,
        checked_product(op, "coefficients", &[rows.min(cols), batch])?,
    );
    from_factors_into(
        op,
        shape,
        batch,
        q,
        r,
        packed_out.spare(),
        coeff_out.spare(),
        &mut workspace,
        exec,
    )?;
    packed_out.publish();
    coeff_out.publish();
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// R
// ---------------------------------------------------------------------------------------------

/// Extract the thin `R` of every compact state of a batch into caller-owned storage.
///
/// Per item, `packed` is a `rows x cols` state and `r` receives the column-major upper-trapezoidal
/// `min(rows, cols) x cols` factor. With `positive_diagonal`, row `j` is multiplied by the conjugate
/// phase of `R_jj`, which makes the diagonal real and non-negative; a zero diagonal entry keeps its
/// row. A finite diagonal whose magnitude overflows or is subnormal keeps a finite phase, so its
/// row is not cleared (the diagonal becomes `+inf` where the true magnitude overflows). The factor
/// matches [`q_columns_into`] and [`apply_q_left_into`] called with the same flag.
/// The coefficients are not needed, and neither is a workspace.
///
/// # Errors
///
/// [`Error::Inconsistent`] when `packed` does not hold `batch` items, and
/// [`Error::InvalidArgument`] when a size overflows or `r` does not hold
/// `batch * min(rows, cols) * cols` elements. Nothing is written on error.
// INVARIANT: op, shape, batch, state, gauge, output, token are distinct operands.
#[allow(clippy::too_many_arguments)]
pub fn extract_r_into<T: FaerScalar>(
    op: Op,
    rows: usize,
    cols: usize,
    batch: usize,
    packed: &[T],
    positive_diagonal: bool,
    r: &mut [MaybeUninit<T>],
    exec: &mut Exec<'_>,
) -> Result<()> {
    check_len(op, "packed state", packed, &[rows, cols], batch)?;
    let k = rows.min(cols);
    let r_len = checked_product(op, "R", &[k, cols])?;
    batch::run(
        op,
        batch,
        exec,
        COPY_WORK,
        &mut (fixed_out(r, r_len, "R"),),
        ScratchArena::new(&mut [], 0),
        |_, _| (),
        |index, (r,), _, _| {
            let packed = item(packed, rows * cols, index);
            let r = r.fill_zeroed(r_len);
            for col in 0..cols {
                let len = k.min(col + 1);
                r[col * k..col * k + len].copy_from_slice(&packed[col * rows..col * rows + len]);
            }
            if positive_diagonal {
                for diag in 0..k {
                    let (phase, _) = T::state_phases(r[diag + diag * k]);
                    for col in 0..cols {
                        r[diag + col * k] = r[diag + col * k].times(phase);
                    }
                }
            }
            Ok(())
        },
    )
}

/// Extract the thin `R` of every compact state of a batch.
///
/// This is the wrapper of [`extract_r_into`]: `r` is cleared, then filled.
///
/// # Errors
///
/// [`Error::Inconsistent`] when `packed` does not hold `batch` items, and
/// [`Error::InvalidArgument`] when a size overflows. `r` is empty on error.
///
/// # Examples
///
/// ```
/// use tcontract_exec::Exec;
/// use tlinalg::{householder::{compact_factor, extract_r}, Op};
///
/// let exec = &mut Exec::serial();
/// let (mut packed, mut coeff, mut r) = (vec![3.0_f64, 4.0], Vec::new(), Vec::new());
/// compact_factor(Op::HouseholderQr, 2, 1, 1, &mut packed, &mut coeff, exec).unwrap();
/// extract_r(Op::HouseholderQrR, 2, 1, 1, &packed, true, &mut r, exec).unwrap();
/// assert_eq!(r.len(), 1);
/// assert!((r[0] - 5.0).abs() < 1e-12);
/// ```
// INVARIANT: op, shape, batch, state, gauge, output, token are distinct operands.
#[allow(clippy::too_many_arguments)]
pub fn extract_r<T: FaerScalar>(
    op: Op,
    rows: usize,
    cols: usize,
    batch: usize,
    packed: &[T],
    positive_diagonal: bool,
    r: &mut Vec<T>,
    exec: &mut Exec<'_>,
) -> Result<()> {
    r.clear();
    // Before the reservation, so an inconsistent call does not size an output from its shape.
    check_len(op, "packed state", packed, &[rows, cols], batch)?;
    let mut r_out = VecOut::new(r, checked_product(op, "R", &[rows.min(cols), cols, batch])?);
    extract_r_into(
        op,
        rows,
        cols,
        batch,
        packed,
        positive_diagonal,
        r_out.spare(),
        exec,
    )?;
    r_out.publish();
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Q columns and Q B
// ---------------------------------------------------------------------------------------------

/// Write `Q C` per item, where `seed` builds `C` in a zeroed `rows x shape.cols` buffer and
/// `finish` updates the product.
///
/// The caller has checked the state; the output and the workspace are checked here, before
/// anything is written.
#[allow(clippy::too_many_arguments)]
fn apply_to_seed<T: FaerScalar>(
    op: Op,
    shape: ReflectorShape,
    batch: usize,
    packed: &[T],
    coeff: &[T],
    (out, role): (&mut [MaybeUninit<T>], &'static str),
    workspace: &mut [MaybeUninit<u8>],
    exec: &mut Exec<'_>,
    seed: impl Fn(usize, &mut [T]) + Sync,
    finish: impl Fn(usize, &mut [T]) + Sync,
) -> Result<()> {
    let ReflectorShape {
        rows,
        a_cols,
        cols,
        k,
    } = shape;
    let out_len = checked_product(op, role, &[rows, cols])?;
    let work = apply_work::<T>(shape);
    let requirement = lane_requirement(
        op,
        exec,
        batch,
        work,
        || check_apply_shape::<T>(op, shape),
        |_| apply_req::<T>(shape, false),
    )?;
    let (lanes, per_lane) = requirement.unwrap_or((1, 0));
    batch::check_workspace(op, workspace, per_lane, lanes)?;
    batch::run(
        op,
        batch,
        exec,
        work,
        &mut (fixed_out(out, out_len, role),),
        ScratchArena::new(workspace, per_lane),
        |_, stack| ApplyScratch::<T::Entity>::new::<T>(shape, false, MemStack::new(stack)),
        |index, (out,), scratch, par| {
            let out = out.fill_zeroed(out_len);
            seed(index, out);
            let packed = item(packed, rows * a_cols, index);
            let coeff = item(coeff, k, index);
            apply_reflectors_item::<T>(shape, packed, coeff, out, false, scratch, par);
            finish(index, out);
            Ok(())
        },
    )
}

/// The reflector application behind the columns `columns` of `Q`, after the range check.
fn q_columns_shape(
    op: Op,
    rows: usize,
    cols: usize,
    columns: &Range<usize>,
) -> Result<ReflectorShape> {
    let Range { start, end } = *columns;
    if start > end || end > rows {
        return Err(invalid(
            op,
            "configuration",
            format!("range: range {start}..{end} is outside 0..{rows}"),
        ));
    }
    Ok(ReflectorShape {
        rows,
        a_cols: cols,
        cols: end - start,
        k: rows.min(cols),
    })
}

/// Bytes one batched [`q_columns_into`] call needs in its borrowed workspace.
///
/// # Errors
///
/// [`Error::InvalidArgument`] when `columns` is inverted or reaches past `rows`, or a size overflows
/// (canonical `Op` is `Op::HouseholderQrQColumns`).
///
/// # Examples
///
/// ```
/// use tcontract_exec::Exec;
/// use tlinalg::householder::q_columns_workspace;
///
/// assert!(q_columns_workspace::<f64>(4, 2, 0..4, 1, &Exec::serial()).unwrap() > 0);
/// assert!(q_columns_workspace::<f64>(4, 2, 0..5, 1, &Exec::serial()).is_err());
/// ```
pub fn q_columns_workspace<T: FaerScalar>(
    rows: usize,
    cols: usize,
    columns: Range<usize>,
    batch: usize,
    exec: &Exec<'_>,
) -> Result<usize> {
    let op = Op::HouseholderQrQColumns;
    let shape = q_columns_shape(op, rows, cols, &columns)?;
    apply_reflectors_bytes::<T>(op, shape, batch, false, exec)
}

/// Materialize a contiguous range of `Q` columns of every compact state of a batch, from
/// caller-owned workspace storage.
///
/// Per item, `packed` and `coeff` are the state of a `rows x cols` matrix and `q` receives the
/// column-major `rows x columns.len()` block `Q[:, columns]`. The range may reach the full width
/// `rows`: with `k = min(rows, cols)`, columns `0..k` are the thin factor and columns `k..rows` span
/// the orthogonal complement of the matrix's column space. With `positive_diagonal`, column `j < k`
/// is multiplied by the phase of `R_jj`, matching [`extract_r_into`] with the same flag; a finite
/// diagonal whose magnitude overflows or is subnormal keeps a finite unit phase, so its column is
/// not cleared. A complement column has no diagonal entry and is left as the reflectors produced
/// it. Workspace contract as [`crate::qr::qr_into`] ([`q_columns_workspace`]).
///
/// # Errors
///
/// [`Error::InvalidArgument`] when `columns` is inverted or reaches past `rows`, a size overflows or
/// `q` does not hold the queried length, [`Error::Inconsistent`] when a state length does not match
/// `batch` items, and [`Error::InsufficientWorkspace`] for a short workspace. Every error is
/// reported before `q` is written.
// INVARIANT: op, shape, range, batch, state, gauge, output, workspace, token are distinct operands.
#[allow(clippy::too_many_arguments)]
pub fn q_columns_into<T: FaerScalar>(
    op: Op,
    rows: usize,
    cols: usize,
    columns: Range<usize>,
    batch: usize,
    packed: &[T],
    coeff: &[T],
    positive_diagonal: bool,
    q: &mut [MaybeUninit<T>],
    workspace: &mut [MaybeUninit<u8>],
    exec: &mut Exec<'_>,
) -> Result<()> {
    let shape = q_columns_shape(op, rows, cols, &columns)?;
    check_state(op, rows, cols, batch, packed, coeff)?;
    let Range { start, end } = columns;
    apply_to_seed(
        op,
        shape,
        batch,
        packed,
        coeff,
        (q, "Q"),
        workspace,
        exec,
        |_, q| {
            for col in 0..shape.cols {
                q[start + col + col * rows] = T::parity(false);
            }
        },
        |index, q| {
            if !positive_diagonal {
                return;
            }
            let packed = item(packed, rows * cols, index);
            for diagonal in start..end.min(shape.k) {
                let (_, phase) = T::state_phases(packed[diagonal + diagonal * rows]);
                let col = diagonal - start;
                for value in &mut q[col * rows..(col + 1) * rows] {
                    *value = value.times(phase);
                }
            }
        },
    )
}

/// Materialize a contiguous range of `Q` columns of every compact state of a batch.
///
/// This is the wrapper of [`q_columns_into`]: `q` is cleared, then filled.
///
/// # Errors
///
/// [`Error::InvalidArgument`] when `columns` is inverted or reaches past `rows`, or a size
/// overflows, and [`Error::Inconsistent`] when a state length does not match `batch` items. `q` is
/// empty on error.
///
/// # Examples
///
/// ```
/// use tcontract_exec::Exec;
/// use tlinalg::{householder::{compact_factor, q_columns}, Op};
///
/// let exec = &mut Exec::serial();
/// let (mut packed, mut coeff, mut q) = (vec![3.0_f64, 4.0], Vec::new(), Vec::new());
/// compact_factor(Op::HouseholderQr, 2, 1, 1, &mut packed, &mut coeff, exec).unwrap();
/// // The full Q: (3, 4)/5 and a unit vector orthogonal to it.
/// q_columns(
///     Op::HouseholderQrQColumns, 2, 1, 0..2, 1, &packed, &coeff, true, &mut q, exec,
/// ).unwrap();
/// assert!((q[0] - 0.6).abs() < 1e-12 && (q[1] - 0.8).abs() < 1e-12);
/// assert!((3.0 * q[2] + 4.0 * q[3]).abs() < 1e-12);
/// ```
// INVARIANT: op, shape, range, batch, state, gauge, output, token are distinct operands.
#[allow(clippy::too_many_arguments)]
pub fn q_columns<T: FaerScalar>(
    op: Op,
    rows: usize,
    cols: usize,
    columns: Range<usize>,
    batch: usize,
    packed: &[T],
    coeff: &[T],
    positive_diagonal: bool,
    q: &mut Vec<T>,
    exec: &mut Exec<'_>,
) -> Result<()> {
    q.clear();
    let shape = q_columns_shape(op, rows, cols, &columns)?;
    check_state(op, rows, cols, batch, packed, coeff)?;
    let bytes = apply_reflectors_bytes::<T>(op, shape, batch, false, exec)?;
    let mut workspace = workspace_of(bytes);
    let mut q_out = VecOut::new(q, checked_product(op, "Q", &[rows, shape.cols, batch])?);
    q_columns_into(
        op,
        rows,
        cols,
        columns,
        batch,
        packed,
        coeff,
        positive_diagonal,
        q_out.spare(),
        &mut workspace,
        exec,
    )?;
    q_out.publish();
    Ok(())
}

/// The reflector application behind a thin `Q` times a block of `width` columns.
fn apply_q_left_shape(rows: usize, cols: usize, width: usize) -> ReflectorShape {
    ReflectorShape {
        rows,
        a_cols: cols,
        cols: width,
        k: rows.min(cols),
    }
}

/// Bytes one batched [`apply_q_left_into`] call needs in its borrowed workspace.
///
/// # Errors
///
/// [`Error::InvalidArgument`] when a size overflows (canonical `Op` is
/// `Op::HouseholderQrApplyQLeft`).
///
/// # Examples
///
/// ```
/// use tcontract_exec::Exec;
/// use tlinalg::householder::apply_q_left_workspace;
///
/// assert!(apply_q_left_workspace::<f64>(4, 2, 3, 1, &Exec::serial()).unwrap() > 0);
/// // Nothing to apply to an empty block.
/// assert_eq!(apply_q_left_workspace::<f64>(4, 2, 3, 0, &Exec::serial()).unwrap(), 0);
/// ```
pub fn apply_q_left_workspace<T: FaerScalar>(
    rows: usize,
    cols: usize,
    width: usize,
    batch: usize,
    exec: &Exec<'_>,
) -> Result<usize> {
    apply_reflectors_bytes::<T>(
        Op::HouseholderQrApplyQLeft,
        apply_q_left_shape(rows, cols, width),
        batch,
        false,
        exec,
    )
}

/// Multiply the thin `Q` of every compact state of a batch by a block, `Q B`, from caller-owned
/// workspace storage.
///
/// Per item, `packed` and `coeff` are the state of a `rows x cols` matrix, `block` is a compact
/// `min(rows, cols) x width` matrix and `product` receives the column-major `rows x width` product.
/// The reflectors act on the block directly, so `Q` is never materialized. With
/// `positive_diagonal`, `Q` is the factor in the gauge of [`extract_r_into`] with the same flag, so
/// applying it to that `R` rebuilds the factored matrix. Workspace contract as
/// [`crate::qr::qr_into`] ([`apply_q_left_workspace`]).
///
/// # Errors
///
/// [`Error::Inconsistent`] when an input length does not match `batch` items of its shape,
/// [`Error::InvalidArgument`] when a size overflows or `product` does not hold the queried length,
/// and [`Error::InsufficientWorkspace`] for a short workspace. Every error is reported before
/// `product` is written.
// INVARIANT: op, shape, batch, state, block, gauge, output, workspace, token are distinct operands.
#[allow(clippy::too_many_arguments)]
pub fn apply_q_left_into<T: FaerScalar>(
    op: Op,
    rows: usize,
    cols: usize,
    width: usize,
    batch: usize,
    packed: &[T],
    coeff: &[T],
    block: &[T],
    positive_diagonal: bool,
    product: &mut [MaybeUninit<T>],
    workspace: &mut [MaybeUninit<u8>],
    exec: &mut Exec<'_>,
) -> Result<()> {
    let shape = apply_q_left_shape(rows, cols, width);
    let k = shape.k;
    check_state(op, rows, cols, batch, packed, coeff)?;
    check_len(op, "block", block, &[k, width], batch)?;
    apply_to_seed(
        op,
        shape,
        batch,
        packed,
        coeff,
        (product, "Q * B"),
        workspace,
        exec,
        |index, product| {
            let packed = item(packed, rows * cols, index);
            let block = item(block, k * width, index);
            // `Q_gauge B = Q (D B)`, so the phase of column `j` of `Q` scales row `j` of `B`.
            for row in 0..k {
                let phase = if positive_diagonal {
                    T::state_phases(packed[row + row * rows]).1
                } else {
                    T::parity(false)
                };
                for col in 0..width {
                    product[row + col * rows] = block[row + col * k].times(phase);
                }
            }
        },
        |_, _| {},
    )
}

/// Multiply the thin `Q` of every compact state of a batch by a block, `Q B`.
///
/// This is the wrapper of [`apply_q_left_into`]: `product` is cleared, then filled.
///
/// # Errors
///
/// [`Error::Inconsistent`] when an input length does not match `batch` items of its shape, and
/// [`Error::InvalidArgument`] when a size overflows. `product` is empty on error.
///
/// # Examples
///
/// ```
/// use tcontract_exec::Exec;
/// use tlinalg::{householder::{apply_q_left, compact_factor}, Op};
///
/// let exec = &mut Exec::serial();
/// let (mut packed, mut coeff, mut product) = (vec![3.0_f64, 4.0], Vec::new(), Vec::new());
/// compact_factor(Op::HouseholderQr, 2, 1, 1, &mut packed, &mut coeff, exec).unwrap();
/// // Q = (3, 4)/5 in the positive-diagonal gauge, and B = (10).
/// apply_q_left(
///     Op::HouseholderQrApplyQLeft, 2, 1, 1, 1, &packed, &coeff, &[10.0], true, &mut product, exec,
/// ).unwrap();
/// assert!((product[0] - 6.0).abs() < 1e-12 && (product[1] - 8.0).abs() < 1e-12);
/// ```
// INVARIANT: op, shape, batch, state, block, gauge, output, token are distinct operands.
#[allow(clippy::too_many_arguments)]
pub fn apply_q_left<T: FaerScalar>(
    op: Op,
    rows: usize,
    cols: usize,
    width: usize,
    batch: usize,
    packed: &[T],
    coeff: &[T],
    block: &[T],
    positive_diagonal: bool,
    product: &mut Vec<T>,
    exec: &mut Exec<'_>,
) -> Result<()> {
    product.clear();
    let shape = apply_q_left_shape(rows, cols, width);
    check_state(op, rows, cols, batch, packed, coeff)?;
    check_len(op, "block", block, &[shape.k, width], batch)?;
    let bytes = apply_reflectors_bytes::<T>(op, shape, batch, false, exec)?;
    let mut workspace = workspace_of(bytes);
    let mut product_out = VecOut::new(
        product,
        checked_product(op, "Q * B", &[rows, width, batch])?,
    );
    apply_q_left_into(
        op,
        rows,
        cols,
        width,
        batch,
        packed,
        coeff,
        block,
        positive_diagonal,
        product_out.spare(),
        &mut workspace,
        exec,
    )?;
    product_out.publish();
    Ok(())
}
