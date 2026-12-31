//! faer-backed compact Householder QR primitives.
//!
//! Moved from `tenferro-linalg`'s faer backend (same project, MIT OR Apache-2.0): the two batched
//! numerical kernels of the compact (incremental) Householder QR state, and the state operations
//! built on them.
//!
//! | operation | entry |
//! |---|---|
//! | factor a matrix in place | [`compact_factor`] |
//! | apply stored reflectors, `Q C` or `Qᴴ C` | [`apply_reflectors`] |
//! | append a column block without refactoring | [`append`] |
//! | build the state of a product `Q R` | [`from_factors`] |
//! | extract the thin `R` | [`extract_r`] |
//! | materialize a range of `Q` columns, up to the full width | [`q_columns`] |
//! | multiply the thin `Q` by a block | [`apply_q_left`] |
//!
//! There is no state type: a state is the pair of buffers below, which the host owns and stores in
//! whatever container it has. Every operation reads one state and writes a new one or a plain
//! matrix; none of them updates a state in place.
//!
//! # Compact state
//!
//! A compact factor stores, column-major `rows x cols`, `R` on and above the diagonal and the
//! Householder vectors below it (each with an implicit unit head). The coefficients are
//! `coeff[j] = 1 / τ_j` for faer's reflector `H_j = I - v_j v_jᴴ / τ_j`, a real value carried in the
//! scalar type. Faer's denominator form is rebuilt transiently where a reflector is applied.

//!
//! # Batches
//!
//! Compact state is the host's own buffer, so both kernels take compact, batch-contiguous slices:
//! item `i` of a `rows x cols` batch occupies `[i * rows * cols, (i + 1) * rows * cols)`, and the
//! coefficients `k` per item likewise.

use core::mem::MaybeUninit;

use faer::dyn_stack::{MemStack, StackReq};
use faer::prelude::{IntoConst, Reborrow, ReborrowMut};
use faer::traits::math_utils as m;
use faer::{Conj, MatMut, MatRef};

use crate::batch::{self, in_place, FixedOut, Push, Slot, VecOut};
use crate::scalar::ScalarEntity;
use crate::util::{checked_product, invalid, weighted_muladds};
use crate::workspace::{bytes, faer_req, filled, lane_requirement, total_of, zeros};
use crate::{Error, FaerScalar, Op, Result};
use tcontract_exec::Exec;

mod panel;
mod state;

pub use state::{
    append, append_into, append_workspace, apply_q_left, apply_q_left_into, apply_q_left_workspace,
    extract_r, extract_r_into, from_factors, from_factors_into, from_factors_workspace, q_columns,
    q_columns_into, q_columns_workspace, AppendShape, FromFactorsShape,
};

/// The faer entity one, the implicit head of every stored reflector.
fn head_one<T: FaerScalar>() -> T::Entity {
    T::entity_from_real(T::parity(false).real_part())
}

/// At or below this size a matrix is not blocked at all: faer's own `QrParams::blocking_threshold`,
/// the same shape rule faer applies before it sub-blocks a panel. Below it the compact-WY factor
/// costs more than the level-3 trailing update it buys, and the campaign's `medium` 32x32 cells
/// (where faer recommends a block of 4) read 1.4x slower at 1T and lose the OpenBLAS comparison they
/// used to win.
const COMPACT_BLOCKING_THRESHOLD: usize = 48 * 48;

/// faer's own recommendation, capped for this kernel: the recommendation assumes faer's recursively
/// blocked panel, and the panel here is factored one reflector at a time, so its width is what a
/// pooled row scales against. Measured at `householder_factor` 4096x256 b1 c64 (512x512 b1),
/// 1T / 8T pool: faer's own 48 gives 57.9 / 31.4 (17.3 / 5.95), 16 gives 53.6 / 19.6 (16.5 /
/// 4.41), and recursing the panel was slower still (the factor each level builds is another
/// `O(rows * block^2)`). `ponytail:` the cap is the price of the unblocked panel.
const COMPACT_BLOCK_SIZE_CAP: usize = 16;

/// The compact-WY block size for a `rows x cols` reflector panel.
///
/// It is `1` at the shapes where blocking does not pay, where the loop below degrades to the
/// unblocked one.
fn compact_block_size<E: faer::traits::ComplexField>(rows: usize, cols: usize) -> usize {
    if rows.saturating_mul(cols) <= COMPACT_BLOCKING_THRESHOLD {
        return 1;
    }
    faer::linalg::qr::no_pivoting::factor::recommended_block_size::<E>(rows, cols)
        .clamp(1, COMPACT_BLOCK_SIZE_CAP)
}

/// One lane's storage for [`compact_factor`]: the block compact-WY factor, the reflector panel's
/// own scratch, and the faer scratch for the trailing update, sized once for the widest shape the
/// lane's matrices have and reused by every one.
struct CompactFactorScratch<'w, E: faer::traits::ComplexField> {
    factor: MatMut<'w, E>,
    mem: &'w mut [MaybeUninit<u8>],
    /// What the participants of a row-slab panel publish to each other; empty without a team.
    slabs: &'w mut [panel::Slab<E>],
}

/// faer's trailing-update scratch for a `rows x cols` matrix blocked by [`compact_block_size`].
///
/// A `bs`-wide panel applies a `(rows - j) x bs` block to `cols - j - bs` columns, and faer's
/// workspace request is a `bs x (cols - j - bs)` temporary, so `bs x cols` bounds every block.
fn compact_mem_req<E: faer::traits::ComplexField>(rows: usize, cols: usize) -> StackReq {
    let block = compact_block_size::<E>(rows, cols);
    let (basis_rows, targets) = if rows.min(cols) == 0 {
        (0, 0)
    } else {
        (rows, cols)
    };
    faer::linalg::householder::apply_block_householder_transpose_on_the_left_in_place_scratch::<E>(
        basis_rows, block, targets,
    )
}

/// One lane's complete requirement for [`compact_factor`]: the block compact-WY factor, faer's
/// trailing-update scratch and one [`panel::Slab`] per thread of the lane's team.
fn compact_req<E: faer::traits::ComplexField>(
    rows: usize,
    cols: usize,
    par: faer::ParShape,
) -> StackReq {
    let block = compact_block_size::<E>(rows, cols);
    StackReq::new::<E>(block * block)
        .and(faer_req(compact_mem_req::<E>(rows, cols)))
        .and(StackReq::new::<panel::Slab<E>>(panel::slab_count(
            par, block,
        )))
}

impl<'w, E: faer::traits::ComplexField> CompactFactorScratch<'w, E> {
    /// Carve the lane's storage for a `rows x cols` matrix from its borrowed workspace chunk.
    fn new(rows: usize, cols: usize, par: faer::ParShape, stack: &'w mut MemStack) -> Self {
        let block = compact_block_size::<E>(rows, cols);
        let (factor, stack) = zeros::<E>(
            stack,
            block * block,
            &<E as faer::traits::ComplexField>::zero_impl(),
        );
        let (mem, stack) = bytes(
            stack,
            compact_mem_req::<E>(rows, cols).unaligned_bytes_required(),
        );
        let (slabs, _) = filled(stack, panel::slab_count(par, block), panel::Slab::new);
        Self {
            factor: MatMut::from_column_major_slice_mut(factor, block, block),
            mem,
            slabs,
        }
    }
}

/// Form one Householder reflector, preserving a column whose head and tail are both tiny.
///
/// faer's `make_householder_in_place` clears a subnormal head when the whole column is below the
/// smallest normal number (its QR factorization uses the tiny-preserving variant instead). When the
/// head is below `safmin = MIN_POSITIVE / EPSILON` and the tail norm is below `safmin`, lift the
/// column by `1 / safmin` before forming the reflector and scale the head back; the essential tail
/// and `tau` are invariant under the scaling. A zero tail is the identity reflector and leaves the
/// head unchanged. Ordinary columns call faer unchanged, so their bits do not move.
fn make_reflector<T: FaerScalar>(
    head: &mut T::Entity,
    mut tail: faer::ColMut<'_, T::Entity>,
) -> T::Real {
    let safmin = m::min_positive::<T::Real>() / m::eps::<T::Real>();
    if m::abs(head) < safmin {
        let tail_ref = tail.rb();
        if tail_ref.iter().all(|x| *x == m::zero::<T::Entity>()) {
            return m::infinity::<T::Real>();
        }
        // An entry of at least `safmin` already makes the tail norm too large to lift.
        if !tail_ref.iter().any(|x| m::abs(x) >= safmin) {
            let tail_norm = tail_ref.norm_l2();
            if tail_norm < safmin {
                let lift = m::recip(&safmin);
                *head = m::mul_pow2(&*head, &lift);
                faer::zip!(tail.rb_mut()).for_each(|faer::unzip!(x)| *x = m::mul_pow2(x, &lift));
                let tau = faer::linalg::householder::make_householder_in_place(head, tail).tau;
                *head = m::mul_pow2(&*head, &safmin);
                return tau;
            }
        }
    }
    faer::linalg::householder::make_householder_in_place(head, tail).tau
}

/// Factor a `bs`-wide panel of `qr` starting at column `start`, storing the reflectors in place.
///
/// Reflector `j` is applied to the rest of the panel only: the trailing columns take the whole
/// block at once, through the compact-WY factor [`upgrade_householder_factor`] builds from the
/// coefficients the panel left in `factor`'s diagonal.
fn compact_factor_panel<T: FaerScalar>(
    qr: &mut MatMut<'_, T::Entity>,
    factor: &mut MatMut<'_, T::Entity>,
    mem: &mut [MaybeUninit<u8>],
    start: usize,
    bs: usize,
    coeff: &mut impl Push<T>,
    mut par: faer::Par<'_>,
) {
    let rows = qr.nrows();
    for j in start..start + bs {
        let mut column = qr.rb_mut().col_mut(j).subrows_mut(j, rows - j);
        let (mut head, tail) = column.rb_mut().split_at_row_mut(1);
        let tau = make_reflector::<T>(&mut head[0], tail);
        let beta = head[0];
        head[0] = head_one::<T>();
        let inside = j - start;
        factor[(inside, inside)] = T::entity_from_real(tau);
        // Faer stores H = I - vv^H/tau; compact state stores 1/tau.
        coeff.push(T::from_real(T::recip_real(tau)));
        if j + 1 < start + bs {
            let basis_rows = rows - j;
            // Borrow the reflector column as the basis against the disjoint target columns: split
            // the state at column `j + 1`, keep the head+column part immutable and apply to the
            // rest of the panel. No copy and no unsafe overlap.
            let (column_part, target) = qr.rb_mut().split_at_col_mut(j + 1);
            let basis = column_part
                .into_const()
                .subcols(j, 1)
                .subrows(j, basis_rows);
            let target = target
                .subrows_mut(j, basis_rows)
                .subcols_mut(0, start + bs - j - 1);
            let tile = factor.as_ref().subrows(inside, 1).subcols(inside, 1);
            faer::linalg::householder::apply_block_householder_on_the_left_in_place_with_conj(
                basis,
                tile,
                Conj::No,
                target,
                par.reborrow(),
                MemStack::new(mem),
            );
        }
        qr[(j, j)] = beta;
    }
}

/// Factor one compact `rows x cols` matrix in place, pushing its coefficients.
fn compact_factor_item<T: FaerScalar>(
    data: &mut [T],
    rows: usize,
    cols: usize,
    coeff: &mut impl Push<T>,
    scratch: &mut CompactFactorScratch<'_, T::Entity>,
    mut par: faer::Par<'_>,
) {
    let CompactFactorScratch { factor, mem, slabs } = scratch;
    let block = factor.nrows();
    let k = rows.min(cols);
    let mut qr = MatMut::from_column_major_slice_mut(T::entity_slice_mut(data), rows, cols);
    let mut start = 0;
    while start < k {
        let bs = block.min(k - start);
        panel::factor_panel::<T>(
            &mut qr,
            factor,
            mem,
            slabs,
            start,
            bs,
            coeff,
            par.reborrow(),
        );
        if start + bs < cols {
            // Apply the panel's whole reflector sequence to the trailing columns at once, as the
            // compact-WY factor of the block. QR applies `H_0` first and `H_(bs-1)` last, so the
            // trailing columns take `H_(bs-1) ... H_0` -- the adjoint of `I - V T^-1 V^H`, which
            // is the transpose form faer's own blocked QR uses.
            let (panel, mut trailing) = qr.rb_mut().split_at_col_mut(start + bs);
            let basis = panel
                .into_const()
                .subrows(start, rows - start)
                .subcols(start, bs);
            faer::linalg::householder::upgrade_householder_factor(
                factor.rb_mut().subrows_mut(0, bs).subcols_mut(0, bs),
                basis,
                bs,
                1,
                par.reborrow(),
            );
            let factor_tile = factor.as_ref().subrows(0, bs).subcols(0, bs);
            let target = trailing.rb_mut().subrows_mut(start, rows - start);
            faer::linalg::householder::apply_block_householder_transpose_on_the_left_in_place_with_conj(
                basis,
                factor_tile,
                Conj::Yes,
                target,
                par.reborrow(),
                MemStack::new(mem),
            );
        }
        start += bs;
    }
}

/// The work estimate a compact factorization reports to the batch policy.
fn work<T: ScalarEntity>(rows: usize, cols: usize) -> f64 {
    weighted_muladds::<T>(rows as f64 * cols as f64 * rows.min(cols) as f64)
}

/// Cost of one compact Householder factorization item, in weighted multiply adds.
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
/// assert_eq!(tlinalg::householder::estimate_work::<f64>(12, 6), 432.0);
/// ```
pub fn estimate_work<T: FaerScalar>(rows: usize, cols: usize) -> f64 {
    work::<T>(rows, cols)
}

/// The work a team inside one compact Householder factorization item can pay back.
///
/// This is [`estimate_work`] times the family's share of one, with the same
/// units, independence and allocation guarantees.
///
/// # Examples
///
/// ```
/// use tlinalg::householder::{estimate_payback_work, estimate_work};
/// assert_eq!(estimate_payback_work::<f64>(12, 6), estimate_work::<f64>(12, 6));
/// ```
pub fn estimate_payback_work<T: FaerScalar>(rows: usize, cols: usize) -> f64 {
    estimate_work::<T>(rows, cols)
}

/// Reject a shape whose products the lane requirement multiplies (including the one inside faer's
/// block-size recommendation).
fn check_shape<E: faer::traits::ComplexField>(op: Op, rows: usize, cols: usize) -> Result<()> {
    checked_product(op, "matrix", &[rows, cols])?;
    let block = compact_block_size::<E>(rows, cols);
    checked_product(op, "workspace", &[block, block])?;
    Ok(())
}

fn compact_factor_bytes<T: FaerScalar>(
    op: Op,
    rows: usize,
    cols: usize,
    batch: usize,
    exec: &Exec<'_>,
) -> Result<usize> {
    let requirement = lane_requirement(
        op,
        exec,
        batch,
        work::<T>(rows, cols),
        || check_shape::<T::Entity>(op, rows, cols),
        |par| compact_req::<T::Entity>(rows, cols, par),
    )?;
    match requirement {
        None => Ok(0),
        Some((lanes, per_lane)) => total_of(op, lanes, per_lane),
    }
}

/// Bytes one batched compact-factor call needs in its borrowed workspace.
///
/// # Errors
///
/// [`Error::InvalidArgument`] when a size overflows (canonical `Op`
/// is `Op::HouseholderQr`).
pub fn compact_factor_workspace<T: FaerScalar>(
    rows: usize,
    cols: usize,
    batch: usize,
    exec: &Exec<'_>,
) -> Result<usize> {
    // faer's apply request takes no parallelism token; the width enters through the row-slab
    // panel, whose participants publish their partial results in the lane's workspace.
    compact_factor_bytes::<T>(Op::HouseholderQr, rows, cols, batch, exec)
}

/// Factor every compact column-major `rows x cols` matrix of a batch in place into the compact
/// Householder state, from caller-owned workspace storage.
///
/// `data` holds `batch` matrices; on return each holds `R` on and above the diagonal and the
/// reflector vectors below it, and `coeff` holds `min(rows, cols)` uninitialised elements per item.
/// Workspace contract as [`crate::qr::qr_into`].
///
/// # Errors
///
/// [`Error::Inconsistent`] when `data` does not hold `batch * rows * cols` elements,
/// [`Error::InvalidArgument`] when a size overflows or `coeff` does not hold the queried length, and
/// [`crate::Error::InsufficientWorkspace`] for a short workspace.
// INVARIANT: shape, batch, state buffer, coefficients, workspace, token are distinct operands.
#[allow(clippy::too_many_arguments)]
pub fn compact_factor_into<T: FaerScalar>(
    op: Op,
    rows: usize,
    cols: usize,
    batch: usize,
    data: &mut [T],
    coeff: &mut [MaybeUninit<T>],
    workspace: &mut [MaybeUninit<u8>],
    exec: &mut Exec<'_>,
) -> Result<()> {
    compact_factor_slots::<T, _>(op, rows, cols, batch, data, coeff, workspace, exec)
}

/// Factor every compact column-major `rows x cols` matrix of a batch in place into the compact
/// Householder state, into caller-owned, initialised coefficient storage.
///
/// The same call as [`compact_factor_into`] with `coeff` as `&mut [T]`: same lengths, workspace,
/// token, checks and error order. The coefficients are overwritten, and every element is written on
/// success, so a caller can keep a coefficient buffer across calls without an `assume_init` step.
///
/// # Errors
///
/// As [`compact_factor_into`]: [`Error::Inconsistent`] when `data` does not hold
/// `batch * rows * cols` elements, [`Error::InvalidArgument`] when a size overflows or `coeff` does
/// not hold the queried length, and [`crate::Error::InsufficientWorkspace`] for a short workspace.
/// Every error is reported before anything is written, so `data` and `coeff` are untouched on error.
///
/// # Examples
///
/// ```
/// use core::mem::MaybeUninit;
/// use tcontract_exec::Exec;
/// use tlinalg::{householder::{compact_factor_into_init, compact_factor_workspace}, Op};
///
/// let mut a = [3.0_f64, 4.0];
/// let mut exec = Exec::serial();
/// let mut workspace = vec![
///     MaybeUninit::uninit(); compact_factor_workspace::<f64>(2, 1, 1, &exec).unwrap()
/// ];
/// let mut coeff = [f64::NAN; 1];
/// compact_factor_into_init(
///     Op::HouseholderQr, 2, 1, 1, &mut a, &mut coeff, &mut workspace, &mut exec,
/// ).unwrap();
/// assert!((a[0].abs() - 5.0).abs() < 1e-12);
/// assert!(coeff[0].is_finite());
/// ```
// INVARIANT: shape, batch, state buffer, coefficients, workspace, token are distinct operands.
#[allow(clippy::too_many_arguments)]
pub fn compact_factor_into_init<T: FaerScalar>(
    op: Op,
    rows: usize,
    cols: usize,
    batch: usize,
    data: &mut [T],
    coeff: &mut [T],
    workspace: &mut [MaybeUninit<u8>],
    exec: &mut Exec<'_>,
) -> Result<()> {
    compact_factor_slots::<T, _>(op, rows, cols, batch, data, coeff, workspace, exec)
}

/// The body of [`compact_factor_into`] and [`compact_factor_into_init`], generic over the
/// coefficient slot type.
#[allow(clippy::too_many_arguments)]
fn compact_factor_slots<T: FaerScalar, S: Slot<T>>(
    op: Op,
    rows: usize,
    cols: usize,
    batch: usize,
    data: &mut [T],
    coeff: &mut [S],
    workspace: &mut [MaybeUninit<u8>],
    exec: &mut Exec<'_>,
) -> Result<()> {
    let matrix_len = checked_product(op, "matrix", &[rows, cols])?;
    let item_muladds = work::<T>(rows, cols);
    let requirement = lane_requirement(
        op,
        exec,
        batch,
        item_muladds,
        || check_shape::<T::Entity>(op, rows, cols),
        |par| compact_req::<T::Entity>(rows, cols, par),
    )?;
    let (lanes, per_lane) = requirement.unwrap_or((1, 0));
    batch::check_workspace(op, workspace, per_lane, lanes)?;
    batch::run(
        op,
        batch,
        exec,
        item_muladds,
        &mut (
            in_place(data, matrix_len, "matrix"),
            FixedOut::<T, S>::new(coeff, rows.min(cols), "coefficients"),
        ),
        batch::ScratchArena::new(workspace, per_lane),
        |par, stack| CompactFactorScratch::<T::Entity>::new(rows, cols, par, MemStack::new(stack)),
        |_index, (data, coeff), scratch, par| {
            compact_factor_item::<T>(data, rows, cols, coeff, scratch, par);
            Ok(())
        },
    )
}

/// Factor every compact column-major `rows x cols` matrix of a batch in place into the compact
/// Householder state.
///
/// `data` holds `batch` matrices; on return each holds `R` on and above the diagonal and the
/// reflector vectors below it, and `coeff` (cleared, then filled) holds the `min(rows, cols)`
/// coefficients per item.
///
/// This is the wrapper of [`compact_factor_into`].
///
/// # Errors
///
/// [`Error::Inconsistent`] when `data` does not hold `batch * rows * cols` elements, and
/// [`Error::InvalidArgument`] when a size overflows. `coeff` is empty on error.
///
/// # Examples
///
/// ```
/// use tcontract_exec::Exec;
/// use tlinalg::{householder::compact_factor, Op};
///
/// let mut a = [3.0_f64, 4.0];
/// let mut coeff = Vec::new();
/// compact_factor(
///     Op::HouseholderQr, 2, 1, 1, &mut a, &mut coeff, &mut Exec::serial(),
/// ).unwrap();
/// assert!((a[0].abs() - 5.0).abs() < 1e-12);
/// assert_eq!(coeff.len(), 1);
/// ```
// INVARIANT: shape, batch, state buffer, coefficients, token are distinct operands.
#[allow(clippy::too_many_arguments)]
pub fn compact_factor<T: FaerScalar>(
    op: Op,
    rows: usize,
    cols: usize,
    batch: usize,
    data: &mut [T],
    coeff: &mut Vec<T>,
    exec: &mut Exec<'_>,
) -> Result<()> {
    coeff.clear();
    // The published order: shape validation before any workspace query or allocation.
    check_shape::<T::Entity>(op, rows, cols)?;
    let bytes = compact_factor_bytes::<T>(op, rows, cols, batch, exec)?;
    let mut workspace = vec![MaybeUninit::<u8>::uninit(); bytes];
    let mut coeff_out = VecOut::new(
        coeff,
        checked_product(op, "coefficients", &[rows.min(cols), batch])?,
    );
    compact_factor_into(
        op,
        rows,
        cols,
        batch,
        data,
        coeff_out.spare(),
        &mut workspace,
        exec,
    )?;
    coeff_out.publish();
    Ok(())
}

/// The dimensions of a batched reflector application.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ReflectorShape {
    /// Rows of the state and of the target.
    pub rows: usize,
    /// Columns of the compact state.
    pub a_cols: usize,
    /// Columns of the target.
    pub cols: usize,
    /// Number of reflectors applied (at most `min(rows, a_cols)`).
    pub k: usize,
}

/// The reflector-apply dimensions shared by the query and the call.
fn apply_shape<T: FaerScalar>(shape: ReflectorShape, transpose: bool) -> (bool, usize, StackReq) {
    let ReflectorShape {
        rows,
        a_cols,
        cols,
        k,
    } = shape;
    let apply = rows != 0 && cols != 0 && k != 0;
    let block = compact_block_size::<T::Entity>(rows, a_cols).min(k).max(1);
    let req = if !apply {
        StackReq::EMPTY
    } else if transpose {
        faer::linalg::householder::apply_block_householder_sequence_transpose_on_the_left_in_place_scratch::<T::Entity>(rows, block, cols)
    } else {
        faer::linalg::householder::apply_block_householder_sequence_on_the_left_in_place_scratch::<
            T::Entity,
        >(rows, block, cols)
    };
    (apply, block, req)
}

/// One lane's complete requirement for [`apply_reflectors`]: the compact-WY factor and faer's
/// sequence-apply scratch.
fn apply_req<T: FaerScalar>(shape: ReflectorShape, transpose: bool) -> StackReq {
    let (_, block, req) = apply_shape::<T>(shape, transpose);
    StackReq::new::<T::Entity>(block * shape.k).and(faer_req(req))
}

/// Lane storage for [`apply_reflectors`].
struct ApplyScratch<'w, E: faer::traits::ComplexField> {
    mem: &'w mut [MaybeUninit<u8>],
    factors: MatMut<'w, E>,
}

impl<'w, E: faer::traits::ComplexField> ApplyScratch<'w, E> {
    /// Carve the lane's storage from its borrowed workspace chunk, sized by [`apply_req`].
    fn new<T: FaerScalar<Entity = E>>(
        shape: ReflectorShape,
        transpose: bool,
        stack: &'w mut MemStack,
    ) -> Self {
        let (_, block, req) = apply_shape::<T>(shape, transpose);
        let (mem, stack) = bytes(stack, req.unaligned_bytes_required());
        let (factors, _) = zeros::<E>(
            stack,
            block * shape.k,
            &<E as faer::traits::ComplexField>::zero_impl(),
        );
        Self {
            mem,
            factors: MatMut::from_column_major_slice_mut(factors, block, shape.k),
        }
    }
}

/// Apply the first `shape.k` reflectors of one compact state to `c` in place.
fn apply_reflectors_item<T: FaerScalar>(
    shape: ReflectorShape,
    a: &[T],
    coeff: &[T],
    c: &mut [T],
    transpose: bool,
    scratch: &mut ApplyScratch<'_, T::Entity>,
    mut par: faer::Par<'_>,
) {
    let ReflectorShape {
        rows,
        a_cols,
        cols,
        k,
    } = shape;
    if rows == 0 || cols == 0 || k == 0 {
        return;
    }
    let ApplyScratch { mem, factors } = scratch;
    let block = factors.nrows();
    let basis = MatRef::from_column_major_slice(T::entity_slice(a), rows, a_cols).subcols(0, k);
    // Rebuild faer's denominator form transiently from the state coefficients, and upgrade
    // each `block`-wide run of them into the compact-WY factor the sequence apply expects:
    // the per-reflector taus become the block's `T`, so the apply is one blocked update
    // instead of one rank-one update per reflector.
    let mut start = 0;
    while start < k {
        let bs = block.min(k - start);
        let mut tile = factors.rb_mut().subrows_mut(0, bs).subcols_mut(start, bs);
        for inside in 0..bs {
            let tau = T::recip_real(coeff[start + inside].real_part());
            tile[(inside, inside)] = T::entity_from_real(tau);
        }
        faer::linalg::householder::upgrade_householder_factor(
            tile,
            basis.subrows(start, rows - start).subcols(start, bs),
            bs,
            1,
            par.reborrow(),
        );
        start += bs;
    }
    let matrix = MatMut::from_column_major_slice_mut(T::entity_slice_mut(c), rows, cols);
    let stack = MemStack::new(mem);
    if transpose {
        // `Qᴴ`: the conjugate of the transposed sequence. The real scalars are their own
        // conjugate, so this is the plain transpose for them, as before.
        faer::linalg::householder::apply_block_householder_sequence_transpose_on_the_left_in_place_with_conj(
            basis, factors.as_ref(), Conj::Yes, matrix, par.reborrow(), stack,
        );
    } else {
        faer::linalg::householder::apply_block_householder_sequence_on_the_left_in_place_with_conj(
            basis,
            factors.as_ref(),
            Conj::No,
            matrix,
            par,
            stack,
        );
    }
}

/// The work estimate a reflector application reports to the batch policy.
fn apply_work<T: ScalarEntity>(shape: ReflectorShape) -> f64 {
    weighted_muladds::<T>(shape.rows as f64 * shape.cols as f64 * shape.k as f64)
}

/// Cost of applying reflectors to one item with the given dimensions.
///
/// Units, `f64` rounding, rate ownership and query guarantees are those of
/// [`estimate_work`]. This calls the existing reflector application model.
///
/// # Examples
///
/// ```
/// use tlinalg::householder::{estimate_apply_reflectors_work, ReflectorShape};
/// let shape = ReflectorShape { rows: 12, a_cols: 6, cols: 3, k: 6 };
/// assert_eq!(estimate_apply_reflectors_work::<f64>(shape), 216.0);
/// ```
pub fn estimate_apply_reflectors_work<T: FaerScalar>(shape: ReflectorShape) -> f64 {
    apply_work::<T>(shape)
}

/// The work a team inside one reflector application item can pay back.
///
/// This is [`estimate_apply_reflectors_work`] times the family's share of one.
///
/// # Examples
///
/// ```
/// use tlinalg::householder::{estimate_apply_reflectors_payback_work, estimate_apply_reflectors_work, ReflectorShape};
/// let shape = ReflectorShape { rows: 12, a_cols: 6, cols: 3, k: 6 };
/// assert_eq!(estimate_apply_reflectors_payback_work::<f64>(shape), estimate_apply_reflectors_work::<f64>(shape));
/// ```
pub fn estimate_apply_reflectors_payback_work<T: FaerScalar>(shape: ReflectorShape) -> f64 {
    estimate_apply_reflectors_work::<T>(shape)
}

/// Reject shapes whose products the apply requirement multiplies.
fn check_apply_shape<T: FaerScalar>(op: Op, shape: ReflectorShape) -> Result<()> {
    let ReflectorShape {
        rows,
        a_cols,
        cols,
        k,
    } = shape;
    if k > rows || k > a_cols {
        return Err(invalid(
            op,
            "configuration",
            "dimensions: reflector count exceeds matrix dimensions",
        ));
    }
    checked_product(op, "matrix", &[rows, a_cols])?;
    checked_product(op, "target", &[rows, cols])?;
    let block = compact_block_size::<T::Entity>(rows, a_cols).min(k).max(1);
    checked_product(op, "workspace", &[block, k])?;
    Ok(())
}

fn apply_reflectors_bytes<T: FaerScalar>(
    op: Op,
    shape: ReflectorShape,
    batch: usize,
    transpose: bool,
    exec: &Exec<'_>,
) -> Result<usize> {
    let requirement = lane_requirement(
        op,
        exec,
        batch,
        apply_work::<T>(shape),
        || check_apply_shape::<T>(op, shape),
        |_| apply_req::<T>(shape, transpose),
    )?;
    match requirement {
        None => Ok(0),
        Some((lanes, per_lane)) => total_of(op, lanes, per_lane),
    }
}

/// Bytes one batched reflector-apply call needs in its borrowed workspace.
///
/// # Errors
///
/// [`Error::InvalidArgument`] when a size overflows or the reflector
/// count exceeds the matrix dimensions (canonical `Op` is `Op::HouseholderQrQColumns`).
pub fn apply_reflectors_workspace<T: FaerScalar>(
    shape: ReflectorShape,
    batch: usize,
    transpose: bool,
    exec: &Exec<'_>,
) -> Result<usize> {
    apply_reflectors_bytes::<T>(Op::HouseholderQrQColumns, shape, batch, transpose, exec)
}

/// Apply the first `k` reflectors of each compact state to the matching target in place, from
/// caller-owned workspace storage: `C ← Q C`, or `C ← Qᴴ C` when `transpose`.
///
/// Per item, `a` holds the compact `rows x a_cols` state, `coeff` its `k` coefficients, and `c` the
/// compact `rows x cols` target. All three are batch-contiguous with `batch` items. Workspace
/// contract as [`crate::qr::qr_into`] (`apply_reflectors_workspace`).
///
/// # Errors
///
/// [`Error::InvalidArgument`] when `k` exceeds `rows` or `a_cols`, [`Error::Inconsistent`] when a
/// buffer length does not match `batch` items of its shape, and
/// [`crate::Error::InsufficientWorkspace`] for a short workspace.
// INVARIANT: these buffers and dimensions mirror the host reflector ABI the call replaces.
#[allow(clippy::too_many_arguments)]
pub fn apply_reflectors_into<T: FaerScalar>(
    op: Op,
    shape: ReflectorShape,
    batch: usize,
    a: &[T],
    coeff: &[T],
    c: &mut [T],
    transpose: bool,
    workspace: &mut [MaybeUninit<u8>],
    exec: &mut Exec<'_>,
) -> Result<()> {
    let ReflectorShape {
        rows,
        a_cols,
        cols,
        k,
    } = shape;
    if k > rows || k > a_cols {
        return Err(invalid(
            op,
            "configuration",
            "dimensions: reflector count exceeds matrix dimensions",
        ));
    }
    let a_len = checked_product(op, "A", &[rows, a_cols])?;
    let c_len = checked_product(op, "C", &[rows, cols])?;
    if a.len() != checked_product(op, "A", &[a_len, batch])?
        || coeff.len() != checked_product(op, "coefficients", &[k, batch])?
    {
        return Err(Error::Inconsistent {
            op,
            detail: "batch buffers describe different batches",
        });
    }
    let item_muladds = apply_work::<T>(shape);
    let requirement = lane_requirement(
        op,
        exec,
        batch,
        item_muladds,
        || check_apply_shape::<T>(op, shape),
        |_| apply_req::<T>(shape, transpose),
    )?;
    let (lanes, per_lane) = requirement.unwrap_or((1, 0));
    batch::check_workspace(op, workspace, per_lane, lanes)?;
    batch::run(
        op,
        batch,
        exec,
        item_muladds,
        &mut (in_place(c, c_len, "C"),),
        batch::ScratchArena::new(workspace, per_lane),
        |_par, stack| ApplyScratch::<T::Entity>::new::<T>(shape, transpose, MemStack::new(stack)),
        |index, (c,), scratch, par| {
            let a = &a[index * a_len..(index + 1) * a_len];
            let coeff = &coeff[index * k..(index + 1) * k];
            apply_reflectors_item::<T>(shape, a, coeff, c, transpose, scratch, par);
            Ok(())
        },
    )
}

/// Apply the first `k` reflectors of each compact state to the matching target in place:
/// `C ← Q C`, or `C ← Qᴴ C` when `transpose`.
///
/// Per item, `a` holds the compact `rows x a_cols` state, `coeff` its `k` coefficients, and `c` the
/// compact `rows x cols` target. All three are batch-contiguous with `batch` items.
///
/// This is the wrapper of [`apply_reflectors_into`].
///
/// # Errors
///
/// [`Error::InvalidArgument`] when `k` exceeds `rows` or `a_cols`, and [`Error::Inconsistent`] when
/// a buffer length does not match `batch` items of its shape.
///
/// # Examples
///
/// ```
/// use tcontract_exec::Exec;
/// use tlinalg::householder::{apply_reflectors, compact_factor, ReflectorShape};
/// use tlinalg::Op;
///
/// let mut a = [3.0_f64, 4.0];
/// let mut coeff = Vec::new();
/// compact_factor(Op::HouseholderQr, 2, 1, 1, &mut a, &mut coeff, &mut Exec::serial()).unwrap();
/// // Q applied to e1 is the first column of Q, which is ±(3, 4)/5.
/// let mut c = [1.0_f64, 0.0];
/// let shape = ReflectorShape { rows: 2, a_cols: 1, cols: 1, k: 1 };
/// apply_reflectors(
///     Op::HouseholderQrQColumns, shape, 1, &a, &coeff, &mut c, false, &mut Exec::serial(),
/// ).unwrap();
/// assert!((c[0].abs() - 0.6).abs() < 1e-12);
/// ```
// INVARIANT: these buffers and dimensions mirror the host reflector ABI the call replaces.
#[allow(clippy::too_many_arguments)]
pub fn apply_reflectors<T: FaerScalar>(
    op: Op,
    shape: ReflectorShape,
    batch: usize,
    a: &[T],
    coeff: &[T],
    c: &mut [T],
    transpose: bool,
    exec: &mut Exec<'_>,
) -> Result<()> {
    // The published order: shape and buffer validation before any workspace query or allocation.
    check_apply_shape::<T>(op, shape)?;
    let bytes = apply_reflectors_bytes::<T>(op, shape, batch, transpose, exec)?;
    let mut workspace = vec![MaybeUninit::<u8>::uninit(); bytes];
    apply_reflectors_into(
        op,
        shape,
        batch,
        a,
        coeff,
        c,
        transpose,
        &mut workspace,
        exec,
    )
}
