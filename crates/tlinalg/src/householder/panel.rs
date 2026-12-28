//! One reflector panel, and the choice of how a team factors it (tensor4all/tlinalg-rs#143).
//!
//! The sequential panel ([`compact_factor_panel`]) hands every reflector's rank-one update to faer,
//! so on a team each reflector opens its own parallel region. The two ways here open one
//! [`TeamExec::run_with`] section for the whole panel and synchronise its reflectors with the
//! section's barrier:
//!
//! * [`rows`]: fixed row slabs, two barriers per reflector (the norm, the inner products). Each
//!   participant touches the same rows for the whole panel, which is what a tall panel needs. The
//!   reductions make the last bits depend on the team size.
//! * [`region`]: static cyclic column ownership with one reflector of look-ahead, one barrier per
//!   reflector and no reduction, which is what a short panel needs. Every column is updated by the
//!   sequential rank-one kernel, so the panel's bits are the sequential panel's.
//!
//! A participant that panics cancels the section's barriers: its peers leave the section, and the
//! panic is raised again on the caller, whose team stays usable.

use core::cell::UnsafeCell;
use core::mem::{size_of, MaybeUninit};

use faer::dyn_stack::MemStack;
use faer::linalg::matmul::matmul_with_conj;
use faer::prelude::ReborrowMut;
use faer::traits::{math_utils as m, ComplexField};
use faer::{Accum, Conj, MatMut, MatRef};
use threadteam::{Participant, TeamExec};

use super::{compact_factor_panel, COMPACT_BLOCK_SIZE_CAP as CAP};
use crate::batch::Push;
use crate::FaerScalar;

/// Below this many rows per thread a panel keeps one region per reflector. It is the shortest share
/// at which the grid behind [`TALL_REALS_PER_THREAD`] ran [`region`], which took 0.47 to 0.78 of the
/// present code's panel time on 512x256 at 8 and 16 threads (64 rows per thread down to 24, and the
/// present code below). It also leaves slab 0 of [`rows`] room for the panel's triangle.
const MIN_ROWS_PER_THREAD: usize = 24;
const _: () = assert!(MIN_ROWS_PER_THREAD >= CAP + SLAB_ALIGN);

/// The real numbers per thread in one panel column (a complex entry counts two) from which a panel
/// is tall: [`rows`] at or above it, [`region`] below.
///
/// Set from the 60 evo2 cells of tensor4all/tlinalg-benchmark#67 (`p293.5-hh143-next-grid`: f64 and
/// c64, 512 to 8192 rows, 4, 8 and 16 threads). The faster way changes at 190 to 350 rows per thread
/// in f64 and at 70 to 200 in c64, by thread count, so an entry's size places the change better than
/// its multiply-adds do. 240 has the smallest worst loss against the faster way: 11 % of the panel
/// time, at f64 1024x64 on 4 threads. f32 and c32 were not measured and use the same limit.
const TALL_REALS_PER_THREAD: usize = 240;

/// Slab boundaries fall on multiples of this many rows.
const SLAB_ALIGN: usize = 8;

/// How one panel is factored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Way {
    /// One parallel region per reflector, or none: the sequential panel's code.
    Reflectors,
    /// [`region`].
    Region,
    /// [`rows`].
    Rows,
}

/// The one place that chooses how a `len x bs` panel runs on `threads` threads.
fn choose<T: FaerScalar>(len: usize, bs: usize, threads: usize) -> Way {
    let share = len / threads.max(1);
    let reals = size_of::<T::Entity>() / size_of::<T::Real>();
    if threads < 2 || bs < 2 || share < MIN_ROWS_PER_THREAD {
        Way::Reflectors
    } else if share * reals >= TALL_REALS_PER_THREAD {
        Way::Rows
    } else {
        Way::Region
    }
}

/// Factor the `bs`-wide panel of `qr` starting at column `start`, as [`compact_factor_panel`] does.
///
/// `slabs` holds [`slab_count`] entries for the shape of `par`.
// INVARIANT: state, factor, two scratch parts, panel position, coefficients, token are distinct.
#[allow(clippy::too_many_arguments)]
pub(super) fn factor_panel<T: FaerScalar>(
    qr: &mut MatMut<'_, T::Entity>,
    factor: &mut MatMut<'_, T::Entity>,
    mem: &mut [MaybeUninit<u8>],
    slabs: &mut [Slab<T::Entity>],
    start: usize,
    bs: usize,
    coeff: &mut impl Push<T>,
    par: faer::Par<'_>,
) {
    let way = choose::<T>(qr.nrows() - start, bs, par.degree());
    match (way, par) {
        (Way::Region, faer::Par::Team(team)) => {
            region::<T>(qr, factor, start, bs, coeff, team, &|_, _| {})
        }
        (Way::Rows, faer::Par::Team(team)) => {
            rows::<T>(qr, factor, slabs, start, bs, coeff, team, &|_, _| {})
        }
        (_, par) => compact_factor_panel::<T>(qr, factor, mem, start, bs, coeff, par),
    }
}

/// A column-major panel shared by the participants of one section.
#[derive(Clone, Copy)]
struct Shared<E> {
    ptr: *mut E,
    stride: isize,
}

// SAFETY: the pointer is only dereferenced through `view`/`view_mut`, whose callers uphold the
// disjointness of concurrent accesses; the entries themselves are `Send + Sync` scalars.
unsafe impl<E: Send + Sync> Sync for Shared<E> {}

impl<E: ComplexField> Shared<E> {
    /// The `len x bs` panel of `qr` whose first entry is `(start, start)`.
    fn new(qr: &mut MatMut<'_, E>, start: usize, len: usize, bs: usize) -> Self {
        let panel = qr.rb_mut().subrows_mut(start, len).subcols_mut(start, bs);
        assert!(panel.row_stride() == 1, "a compact state is column-major");
        Self {
            stride: panel.col_stride(),
            ptr: panel.as_ptr_mut(),
        }
    }

    /// # Safety
    /// The block is inside the panel and no participant writes it while the view lives.
    unsafe fn view<'a>(&self, i: usize, j: usize, rows: usize, cols: usize) -> MatRef<'a, E> {
        // SAFETY: forwarded to the caller.
        unsafe {
            let ptr = self.ptr.offset(i as isize + j as isize * self.stride);
            MatRef::from_raw_parts(ptr, rows, cols, 1, self.stride)
        }
    }

    /// # Safety
    /// The block is inside the panel and no other participant accesses it while the view lives.
    unsafe fn view_mut<'a>(&self, i: usize, j: usize, rows: usize, cols: usize) -> MatMut<'a, E> {
        // SAFETY: forwarded to the caller.
        unsafe {
            let ptr = self.ptr.offset(i as isize + j as isize * self.stride);
            MatMut::from_raw_parts_mut(ptr, rows, cols, 1, self.stride)
        }
    }
}

/// A value one participant publishes to the others, on its own cache lines.
#[repr(align(128))]
struct Slot<V>(UnsafeCell<V>);

// SAFETY: a slot is written by one participant and read by the others only across a barrier.
unsafe impl<V: Send + Sync> Sync for Slot<V> {}

impl<V: Copy> Slot<V> {
    /// # Safety
    /// No participant writes the slot concurrently.
    unsafe fn get(&self) -> V {
        // SAFETY: forwarded to the caller.
        unsafe { *self.0.get() }
    }

    /// # Safety
    /// No participant accesses the slot concurrently.
    unsafe fn set(&self, value: V) {
        // SAFETY: forwarded to the caller.
        unsafe { *self.0.get() = value };
    }
}

/// What one participant of [`rows`] publishes: its slab's share of the norm and of the inner
/// products. The two are read in different phases, so they are separate slots.
pub(super) struct Slab<E: ComplexField> {
    norm: Slot<E::Real>,
    dots: Slot<[E; CAP]>,
}

impl<E: ComplexField> Slab<E> {
    pub(super) fn new() -> Self {
        Self {
            norm: Slot(UnsafeCell::new(m::zero())),
            dots: Slot(UnsafeCell::new(core::array::from_fn(|_| m::zero()))),
        }
    }
}

/// The [`Slab`]s a lane of shape `par` needs for panels up to `block` wide.
pub(super) fn slab_count(par: faer::ParShape, block: usize) -> usize {
    if block < 2 || par.degree() < 2 {
        0
    } else {
        par.degree()
    }
}

/// A participant whose every barrier first reports `(participant, reflector)` to `probe`: empty in
/// production, a fault injected by the tests.
struct Member<'a, F> {
    participant: &'a Participant<'a>,
    probe: &'a F,
}

impl<F: Fn(usize, usize)> Member<'_, F> {
    /// Wait for the team; `false` when a peer panicked and the section must be left.
    fn barrier(&self, reflector: usize) -> bool {
        (self.probe)(self.participant.index(), reflector);
        self.participant.barrier().is_ok()
    }
}

/// One published `tau` per reflector.
type Taus<R> = [Slot<R>; CAP];

fn taus<T: FaerScalar>() -> Taus<T::Real> {
    core::array::from_fn(|_| Slot(UnsafeCell::new(T::Real::default())))
}

/// Hand the panel's `tau`s to the caller: faer's form on `factor`'s diagonal, `1 / tau` in `coeff`.
fn finish<T: FaerScalar>(
    taus: Taus<T::Real>,
    factor: &mut MatMut<'_, T::Entity>,
    bs: usize,
    coeff: &mut impl Push<T>,
) {
    for (j, tau) in taus.into_iter().enumerate().take(bs) {
        let tau = tau.0.into_inner();
        factor[(j, j)] = T::entity_from_real(tau);
        coeff.push(T::from_real(T::recip_real(tau)));
    }
}

/// Form reflector `j` of the panel in place, leave `beta` in its head and return its `tau`.
///
/// # Safety
/// No other participant accesses column `j` from row `j` on.
unsafe fn make<T: FaerScalar>(a: &Shared<T::Entity>, len: usize, j: usize) -> T::Real {
    // SAFETY: `j < bs <= len`, so the block is in the panel; exclusivity is the caller's.
    let column = unsafe { a.view_mut(j, j, len - j, 1) }.col_mut(0);
    let (mut head, tail) = column.split_at_row_mut(1);
    faer::linalg::householder::make_householder_in_place(&mut head[0], tail).tau
}

/// Bytes [`region`] keeps on each participant's stack for faer's one-column reflector apply.
const APPLY_SCRATCH: usize = 512;

/// Cyclic column ownership with one reflector of look-ahead.
///
/// Column `c` belongs to participant `c % size`, which applies every reflector to it in order and
/// then forms reflector `c`. Barrier `j` publishes reflector `j`, which nobody writes afterwards:
/// between barriers `j` and `j + 1` a participant writes only its own columns after `j`.
fn region<T: FaerScalar>(
    qr: &mut MatMut<'_, T::Entity>,
    factor: &mut MatMut<'_, T::Entity>,
    start: usize,
    bs: usize,
    coeff: &mut impl Push<T>,
    team: TeamExec<'_>,
    probe: &(impl Fn(usize, usize) + Sync),
) {
    let len = qr.nrows() - start;
    let a = &Shared::new(qr, start, len, bs);
    let taus = taus::<T>();
    let published = &taus;
    team.run_with(|participant| {
        let member = Member { participant, probe };
        let (me, size) = (participant.index(), participant.size());
        let mut mem = [MaybeUninit::<u8>::uninit(); APPLY_SCRATCH];
        let mut apply = |j: usize, c: usize| {
            // SAFETY: reflector `j` and its tau were published by barrier `j` and are not written
            // again; column `c > j` belongs to this participant.
            let (tau, basis, target) = unsafe {
                (
                    T::entity_from_real(published[j].get()),
                    a.view(j, j, len - j, 1),
                    a.view_mut(j, c, len - j, 1),
                )
            };
            // The head of `basis` holds `beta`: faer reads the basis as unit lower trapezoidal.
            faer::linalg::householder::apply_block_householder_on_the_left_in_place_with_conj(
                basis,
                MatRef::from_column_major_slice(core::slice::from_ref(&tau), 1, 1),
                Conj::No,
                target,
                faer::Par::Seq,
                MemStack::new(&mut mem),
            );
        };
        if me == 0 {
            // SAFETY: column 0 and its tau belong to participant 0 until barrier 0.
            unsafe { published[0].set(make::<T>(a, len, 0)) };
        }
        for j in 0..bs - 1 {
            if !member.barrier(j) {
                return;
            }
            if (j + 1) % size == me {
                apply(j, j + 1);
                // SAFETY: column `j + 1` and its tau belong to this participant until barrier
                // `j + 1`.
                unsafe { published[j + 1].set(make::<T>(a, len, j + 1)) };
            }
            for c in (j + 2..bs).filter(|c| c % size == me) {
                apply(j, c);
            }
        }
    });
    finish::<T>(taus, factor, bs, coeff);
}

/// The first row of slab `p` of `size` over `len` rows.
fn slab_start(len: usize, size: usize, p: usize) -> usize {
    if p == size {
        len
    } else {
        len * p / size / SLAB_ALIGN * SLAB_ALIGN
    }
}

/// Fixed row slabs with reduced norms and inner products.
///
/// Participant `p` owns the rows of slab `p` in every column; slab 0 holds the panel's triangle, so
/// participant 0 alone touches the heads. Reflector `j` takes two phases:
///
/// 1. after the first barrier everybody reads all norms and the head, scales its slab of column `j`
///    and publishes its inner products with the later columns;
/// 2. after the second barrier everybody sums all inner products, updates its slab of the later
///    columns and publishes its norm of column `j + 1`.
///
/// Every participant folds the same published values in the same order, so all of them take the same
/// branch and the same number of barriers.
// INVARIANT: state, factor, slabs, panel position, coefficients, team, probe are distinct operands.
#[allow(clippy::too_many_arguments)]
fn rows<T: FaerScalar>(
    qr: &mut MatMut<'_, T::Entity>,
    factor: &mut MatMut<'_, T::Entity>,
    slabs: &mut [Slab<T::Entity>],
    start: usize,
    bs: usize,
    coeff: &mut impl Push<T>,
    team: TeamExec<'_>,
    probe: &(impl Fn(usize, usize) + Sync),
) {
    let len = qr.nrows() - start;
    let size = team.size().get();
    assert!(
        slab_start(len, size, 1) >= bs,
        "slab 0 must hold the panel's triangle"
    );
    let slabs = &slabs[..size];
    let a = &Shared::new(qr, start, len, bs);
    let zero = m::zero::<T::Entity>();
    let taus = taus::<T>();
    let published = &taus;
    let head = &Slot(UnsafeCell::new(zero));
    // The range in which the reflector can be formed from the norms without scaling, as faer's
    // guarded construction tests it.
    let big = m::max_positive::<T::Real>();
    let safmin = m::min_positive::<T::Real>() / m::eps::<T::Real>();
    let half = m::from_f64::<T::Real>(0.5);
    let one = m::one::<T::Real>();
    team.run_with(|participant| {
        let member = Member { participant, probe };
        let me = participant.index();
        let (lo, hi) = (slab_start(len, size, me), slab_start(len, size, me + 1));
        let publish_norm = |j: usize| {
            let first = lo.max(j + 1);
            // SAFETY: rows `first..hi` are this participant's, row `j` is participant 0's; the
            // norm and head slots are read only between the next barrier and the one after it.
            unsafe {
                let own = a.view(first, j, hi - first, 1).col(0).norm_l2();
                slabs[me].norm.set(own);
                if me == 0 {
                    head.set(a.view(j, j, 1, 1)[(0, 0)]);
                }
            }
        };
        publish_norm(0);
        for (j, tau_slot) in published.iter().enumerate().take(bs) {
            if !member.barrier(j) {
                return;
            }
            // SAFETY: the head and the norms were published by the barrier and are written again
            // only after the next one.
            let (alpha, tail) = unsafe {
                let fold = |acc, slab: &Slab<T::Entity>| m::hypot(&acc, &slab.norm.get());
                (head.get(), slabs.iter().fold(T::Real::default(), fold))
            };
            let modulus = m::abs(&alpha);
            let first = lo.max(j + 1);
            let ordinary = modulus >= safmin && modulus <= big && tail >= safmin && tail <= big;
            let tau = if ordinary {
                // `beta`, the scaling and `tau` as in faer's `make_householder_imp`.
                let norm = m::hypot(&modulus, &tail);
                let signed = m::mul_real(&alpha, &(m::recip(&modulus) * norm));
                let inv = m::recip(&(alpha + signed));
                let scaled = tail * m::abs(&inv);
                let tau = half * (one + scaled * scaled);
                // SAFETY: this participant's rows of column `j`.
                let own = unsafe { a.view_mut(first, j, hi - first, 1) }.col_mut(0);
                faer::zip!(own).for_each(|faer::unzip!(x)| *x *= inv);
                if me == 0 {
                    // SAFETY: row `j` and the tau slots are participant 0's.
                    unsafe {
                        a.view_mut(j, j, 1, 1)[(0, 0)] = -signed;
                        tau_slot.set(tau);
                    }
                }
                tau
            } else {
                // A zero, tiny, huge or non-finite head or tail: faer's own guarded construction,
                // on participant 0 while the others wait.
                if me == 0 {
                    // SAFETY: nobody else touches column `j` or this tau before the barrier.
                    unsafe { tau_slot.set(make::<T>(a, len, j)) };
                }
                if !member.barrier(j) {
                    return;
                }
                // SAFETY: published by the barrier and not written again.
                unsafe { tau_slot.get() }
            };
            let targets = bs - j - 1;
            if targets == 0 {
                return;
            }
            // SAFETY: this participant's rows; column `j` is final and the later columns are
            // written by nobody before the next barrier.
            let (v, own) = unsafe {
                (
                    a.view(first, j, hi - first, 1),
                    a.view(first, j + 1, hi - first, targets),
                )
            };
            let mut dots = [zero; CAP];
            matmul_with_conj(
                MatMut::from_column_major_slice_mut(&mut dots[..targets], 1, targets),
                Accum::Replace,
                v.transpose(),
                Conj::Yes,
                own,
                Conj::No,
                m::one::<T::Entity>(),
                faer::Par::Seq,
            );
            if me == 0 {
                // SAFETY: row `j` is participant 0's; the reflector's head there is one.
                let top = unsafe { a.view(j, j + 1, 1, targets) };
                for (c, dot) in dots[..targets].iter_mut().enumerate() {
                    *dot += top[(0, c)];
                }
            }
            // SAFETY: the inner products are read only between the next barrier and the one after.
            unsafe { slabs[me].dots.set(dots) };
            if !member.barrier(j) {
                return;
            }
            let scale = -T::recip_real(tau);
            let mut row = [zero; CAP];
            for slab in slabs {
                // SAFETY: published by the barrier and written again only after the next one.
                let dots = unsafe { slab.dots.get() };
                for (sum, dot) in row[..targets].iter_mut().zip(dots) {
                    *sum += dot;
                }
            }
            for x in &mut row[..targets] {
                *x = m::mul_real(x, &scale);
            }
            if me == 0 {
                // SAFETY: row `j` is participant 0's.
                let mut top = unsafe { a.view_mut(j, j + 1, 1, targets) };
                for (c, x) in row[..targets].iter().enumerate() {
                    top[(0, c)] += *x;
                }
            }
            // SAFETY: this participant's rows of the later columns.
            let own = unsafe { a.view_mut(first, j + 1, hi - first, targets) };
            matmul_with_conj(
                own,
                Accum::Add,
                v,
                Conj::No,
                MatRef::from_column_major_slice(&row[..targets], 1, targets),
                Conj::No,
                m::one::<T::Entity>(),
                faer::Par::Seq,
            );
            publish_norm(j + 1);
        }
    });
    finish::<T>(taus, factor, bs, coeff);
}

#[cfg(test)]
mod tests;
