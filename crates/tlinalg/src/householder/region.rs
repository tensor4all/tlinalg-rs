//! Branch-only #143 prototypes: one parallel region per panel instead of one per reflector.
//!
//! Both open a single `TeamExec::run_with` section for a whole `bs`-wide panel and synchronise its
//! reflectors with the section's barrier.
//!
//! * [`columns`]: static cyclic column ownership with one reflector of look-ahead, one barrier per
//!   reflector. Every target column is updated by the sequential rank-one kernel, so the panel's
//!   bits do not depend on the team size.
//! * [`rows`]: fixed row slabs, two barriers per reflector (the norm, the inner products). Each
//!   participant touches the same rows for the whole panel. The reductions make the bits depend on
//!   the team size.
use super::*;
use core::cell::UnsafeCell;
use faer::linalg::matmul::matmul_with_conj;
use faer::traits::math_utils as m;
use faer::Accum;
use threadteam::{Participant, TeamExec};

const CAP: usize = COMPACT_BLOCK_SIZE_CAP;

/// A column-major view shared by the participants of one section.
#[derive(Clone, Copy)]
struct Shared<E> {
    ptr: *mut E,
    stride: isize,
}

// SAFETY: the pointer is only dereferenced through `view`/`view_mut`, whose callers uphold the
// disjointness of concurrent accesses; the entries themselves are `Send + Sync` scalars.
unsafe impl<E: Send + Sync> Sync for Shared<E> {}

impl<E: faer::traits::ComplexField> Shared<E> {
    /// # Safety
    /// The block is in bounds and no participant writes it while the view lives.
    unsafe fn view<'a>(&self, i: usize, j: usize, rows: usize, cols: usize) -> MatRef<'a, E> {
        // SAFETY: forwarded to the caller.
        unsafe {
            let ptr = self.ptr.offset(i as isize + j as isize * self.stride);
            MatRef::from_raw_parts(ptr, rows, cols, 1, self.stride)
        }
    }

    /// # Safety
    /// The block is in bounds and no other participant accesses it while the view lives.
    unsafe fn view_mut<'a>(&self, i: usize, j: usize, rows: usize, cols: usize) -> MatMut<'a, E> {
        // SAFETY: forwarded to the caller.
        unsafe {
            let ptr = self.ptr.offset(i as isize + j as isize * self.stride);
            MatMut::from_raw_parts_mut(ptr, rows, cols, 1, self.stride)
        }
    }
}

/// One participant's published values, on its own cache lines.
#[repr(align(128))]
struct Slot<V>(UnsafeCell<V>);

// SAFETY: a slot is written by one participant and read by the others only across a barrier.
unsafe impl<V: Send + Sync> Sync for Slot<V> {}

impl<V: Copy> Slot<V> {
    fn new(value: V) -> Self {
        Self(UnsafeCell::new(value))
    }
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

fn finish<T: FaerScalar>(
    taus: &[Slot<T::Real>; CAP],
    factor: &mut MatMut<'_, T::Entity>,
    bs: usize,
    coeff: &mut impl Push<T>,
) {
    for (j, tau) in taus.iter().enumerate().take(bs) {
        // SAFETY: the section has ended.
        let tau = unsafe { tau.get() };
        factor[(j, j)] = T::entity_from_real(tau);
        coeff.push(T::from_real(T::recip_real(tau)));
    }
}

/// Form reflector `j` of the panel in place and return its `tau`.
///
/// # Safety
/// No other participant accesses column `j`.
unsafe fn make<T: FaerScalar>(a: &Shared<T::Entity>, len: usize, j: usize) -> T::Real {
    // SAFETY: forwarded to the caller.
    let column = unsafe { a.view_mut(j, j, len - j, 1) }.col_mut(0);
    let (mut head, tail) = column.split_at_row_mut(1);
    faer::linalg::householder::make_householder_in_place(&mut head[0], tail).tau
}

/// Cyclic column ownership with look-ahead.
pub(super) fn columns<T: FaerScalar>(
    qr: &mut MatMut<'_, T::Entity>,
    factor: &mut MatMut<'_, T::Entity>,
    start: usize,
    bs: usize,
    coeff: &mut impl Push<T>,
    team: TeamExec<'_>,
) {
    let len = qr.nrows() - start;
    let panel = qr.rb_mut().subrows_mut(start, len).subcols_mut(start, bs);
    let a = Shared {
        ptr: panel.as_ptr_mut(),
        stride: panel.col_stride(),
    };
    let taus: [Slot<T::Real>; CAP] = core::array::from_fn(|_| Slot::new(T::Real::default()));
    let (a, taus_ref) = (&a, &taus);
    team.run_with(|p: &Participant<'_>| {
        let (me, size) = (p.index(), p.size());
        let mut mem = [MaybeUninit::<u8>::uninit(); 512];
        let mut apply = |j: usize, c: usize| {
            // SAFETY: reflector `j` was published by the last barrier and is not written again;
            // column `c` belongs to this participant.
            unsafe {
                let tau = T::entity_from_real(taus_ref[j].get());
                faer::linalg::householder::apply_block_householder_on_the_left_in_place_with_conj(
                    a.view(j, j, len - j, 1),
                    MatRef::from_raw_parts(&tau, 1, 1, 1, 1),
                    Conj::No,
                    a.view_mut(j, c, len - j, 1),
                    faer::Par::Seq,
                    MemStack::new(&mut mem),
                );
            }
        };
        if me == 0 {
            // SAFETY: the others wait for the barrier.
            unsafe { taus_ref[0].set(make::<T>(a, len, 0)) };
        }
        for j in 0..bs - 1 {
            if p.barrier().is_err() {
                return;
            }
            if (j + 1) % size == me {
                apply(j, j + 1);
                // SAFETY: column `j + 1` and its tau belong to this participant until the barrier.
                unsafe { taus_ref[j + 1].set(make::<T>(a, len, j + 1)) };
            }
            for c in (j + 2..bs).filter(|c| c % size == me) {
                apply(j, c);
            }
        }
    });
    finish::<T>(&taus, factor, bs, coeff);
}

/// Fixed row slabs with reduced norms and inner products.
pub(super) fn rows<T: FaerScalar>(
    qr: &mut MatMut<'_, T::Entity>,
    factor: &mut MatMut<'_, T::Entity>,
    start: usize,
    bs: usize,
    coeff: &mut impl Push<T>,
    team: TeamExec<'_>,
) {
    let len = qr.nrows() - start;
    let size = team.size().get();
    // Slab `p` is `bound(p)..bound(p + 1)`, on multiples of eight rows; slab 0 holds the triangle.
    let bound = |p: usize| {
        if p == size {
            len
        } else {
            len * p / size / 8 * 8
        }
    };
    assert!(size == 1 || bound(1) >= bs);
    let panel = qr.rb_mut().subrows_mut(start, len).subcols_mut(start, bs);
    let a = Shared {
        ptr: panel.as_ptr_mut(),
        stride: panel.col_stride(),
    };
    let zero = T::entity_from_real(T::Real::default());
    let taus: [Slot<T::Real>; CAP] = core::array::from_fn(|_| Slot::new(T::Real::default()));
    let head = Slot::new(zero);
    let norms: Vec<Slot<T::Real>> = (0..size).map(|_| Slot::new(T::Real::default())).collect();
    let dots: Vec<Slot<[T::Entity; CAP]>> = (0..size).map(|_| Slot::new([zero; CAP])).collect();
    let big = m::max_positive::<T::Real>();
    let safmin = m::min_positive::<T::Real>() / m::eps::<T::Real>();
    let half = m::from_f64::<T::Real>(0.5);
    let one = m::one::<T::Real>();
    let (a, taus_ref, head, norms, dots) = (&a, &taus, &head, &norms[..], &dots[..]);
    team.run_with(|p: &Participant<'_>| {
        let me = p.index();
        let (lo, hi) = (bound(me), bound(me + 1));
        // SAFETY (whole closure): a participant writes only its own row slab, its own slots and,
        // as participant 0, the panel's triangle; published slots are read across a barrier.
        let publish_norm = |j: usize| unsafe {
            let first = lo.max(j + 1);
            norms[me].set(a.view(first, j, hi - first, 1).col(0).norm_l2());
            if me == 0 {
                head.set(a.view(j, j, 1, 1)[(0, 0)]);
            }
        };
        publish_norm(0);
        for (j, tau_slot) in taus_ref.iter().enumerate().take(bs) {
            if p.barrier().is_err() {
                return;
            }
            let alpha = unsafe { head.get() };
            let tail = norms.iter().fold(T::Real::default(), |acc, n| {
                m::hypot(&acc, &unsafe { n.get() })
            });
            let modulus = m::abs(&alpha);
            let first = lo.max(j + 1);
            let ordinary = modulus >= safmin && modulus <= big && tail >= safmin && tail <= big;
            let tau = if ordinary {
                let norm = m::hypot(&modulus, &tail);
                let signed = m::mul_real(&alpha, &(m::recip(&modulus) * norm));
                let inv = m::recip(&(alpha + signed));
                let scaled = tail * m::abs(&inv);
                let tau = half * (one + scaled * scaled);
                let mut own = unsafe { a.view_mut(first, j, hi - first, 1) }.col_mut(0);
                faer::zip!(own.rb_mut()).for_each(|faer::unzip!(x)| *x *= inv);
                if me == 0 {
                    unsafe {
                        a.view_mut(j, j, 1, 1)[(0, 0)] = -signed;
                        tau_slot.set(tau);
                    }
                }
                tau
            } else {
                // Zero, tiny, huge or non-finite columns: faer's own guarded construction.
                if me == 0 {
                    unsafe { tau_slot.set(make::<T>(a, len, j)) };
                }
                if p.barrier().is_err() {
                    return;
                }
                unsafe { tau_slot.get() }
            };
            let targets = bs - j - 1;
            if targets == 0 {
                return;
            }
            let v = unsafe { a.view(first, j, hi - first, 1) };
            let mut own = [zero; CAP];
            matmul_with_conj(
                MatMut::from_column_major_slice_mut(&mut own[..targets], 1, targets),
                Accum::Replace,
                v.transpose(),
                Conj::Yes,
                unsafe { a.view(first, j + 1, hi - first, targets) },
                Conj::No,
                m::one::<T::Entity>(),
                faer::Par::Seq,
            );
            if me == 0 {
                let top = unsafe { a.view(j, j + 1, 1, targets) };
                for (c, dot) in own[..targets].iter_mut().enumerate() {
                    *dot += top[(0, c)];
                }
            }
            unsafe { dots[me].set(own) };
            if p.barrier().is_err() {
                return;
            }
            let scale = -T::recip_real(tau);
            let mut k = [zero; CAP];
            for (c, k) in k[..targets].iter_mut().enumerate() {
                let sum = dots
                    .iter()
                    .fold(zero, |acc, slot| acc + unsafe { &*slot.0.get() }[c]);
                *k = m::mul_real(&sum, &scale);
            }
            if me == 0 {
                let mut top = unsafe { a.view_mut(j, j + 1, 1, targets) };
                for (c, k) in k[..targets].iter().enumerate() {
                    top[(0, c)] += *k;
                }
            }
            matmul_with_conj(
                unsafe { a.view_mut(first, j + 1, hi - first, targets) },
                Accum::Add,
                v,
                Conj::No,
                MatRef::from_column_major_slice(&k[..targets], 1, targets),
                Conj::No,
                m::one::<T::Entity>(),
                faer::Par::Seq,
            );
            publish_norm(j + 1);
        }
    });
    finish::<T>(&taus, factor, bs, coeff);
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_complex::Complex32;
    use tlinalg_testkit::{matrix, Complex64, TestScalar};

    struct Coeffs<T>(Vec<T>);

    impl<T> Push<T> for Coeffs<T> {
        fn push(&mut self, value: T) {
            self.0.push(value);
        }
    }

    /// Factor one `len x bs` panel on a team of `threads`; `None` is the present sequential panel.
    fn factor<T: TestScalar + FaerScalar>(
        a: &[T],
        len: usize,
        bs: usize,
        route: Option<(bool, usize)>,
    ) -> (Vec<T>, Vec<T>) {
        let mut data = a.to_vec();
        let mut coeff = Coeffs(Vec::with_capacity(bs));
        let mut tile = vec![T::Entity::default(); bs * bs];
        {
            let mut qr =
                MatMut::from_column_major_slice_mut(T::entity_slice_mut(&mut data), len, bs);
            let mut tile = MatMut::from_column_major_slice_mut(&mut tile, bs, bs);
            match route {
                None => compact_factor_panel::<T>(
                    &mut qr,
                    &mut tile,
                    &mut [MaybeUninit::uninit(); 4096],
                    0,
                    bs,
                    &mut coeff,
                    faer::Par::Seq,
                ),
                Some((by_rows, threads)) => faer::team::with_team(threads, |par| {
                    let faer::Par::Team(team) = par else {
                        panic!("no team");
                    };
                    if by_rows {
                        rows::<T>(&mut qr, &mut tile, 0, bs, &mut coeff, team);
                    } else {
                        columns::<T>(&mut qr, &mut tile, 0, bs, &mut coeff, team);
                    }
                }),
            }
        }
        (data, coeff.0)
    }

    fn check<T: TestScalar + FaerScalar>() {
        let bs = CAP;
        for (len, threads) in [(97, 2), (131, 3), (513, 4)] {
            let base = matrix::<T>(len, bs, 143);
            // Column 5 has no tail (identity reflector), column 9 repeats column 8.
            let mut degenerate = base.clone();
            for i in 0..len {
                degenerate[5 * len + i] = T::from_c64(0.0.into());
                degenerate[9 * len + i] = degenerate[8 * len + i];
            }
            for a in [base, degenerate] {
                let (want, want_coeff) = factor(&a, len, bs, None);
                let (got, got_coeff) = factor(&a, len, bs, Some((false, threads)));
                assert!(
                    got == want && got_coeff == want_coeff,
                    "columns changed bits"
                );

                // The reflectors of a rank-deficient column are not unique to rounding, so `rows`
                // is checked on what it reconstructs: apply the reflectors to R.
                let (got, got_coeff) = factor(&a, len, bs, Some((true, threads)));
                let mut back = got.clone();
                for j in 0..bs {
                    for i in j + 1..len {
                        back[j * len + i] = T::from_c64(0.0.into());
                    }
                }
                apply_reflectors(
                    Op::HouseholderQrQColumns,
                    ReflectorShape {
                        rows: len,
                        a_cols: bs,
                        cols: bs,
                        k: bs,
                    },
                    1,
                    &got,
                    &got_coeff,
                    &mut back,
                    false,
                    &mut Exec::serial(),
                )
                .unwrap();
                let (mut err, mut norm) = (0.0f64, 0.0f64);
                for (x, y) in back.iter().zip(&a) {
                    err += (x.to_c64() - y.to_c64()).norm_sqr();
                    norm += y.to_c64().norm_sqr();
                }
                assert!(
                    err.sqrt() <= T::TOL * norm.sqrt(),
                    "{len} {threads}: {err:e}"
                );
            }
        }
    }

    #[test]
    fn single_region_panels_factor_ordinary_and_degenerate_columns() {
        check::<f32>();
        check::<f64>();
        check::<Complex32>();
        check::<Complex64>();
    }

    /// Entries near the ends of the exponent range take faer's guarded reflector and stay finite.
    #[test]
    fn row_slabs_keep_extreme_columns_finite() {
        let (len, bs) = (257, CAP);
        for scale in [1e-300, 1e300] {
            let a: Vec<f64> = matrix::<f64>(len, bs, 7)
                .iter()
                .map(|x| x * scale)
                .collect();
            let (want, _) = factor(&a, len, bs, None);
            let (got, _) = factor(&a, len, bs, Some((true, 4)));
            for j in 0..bs {
                let (w, g) = (want[j * len + j], got[j * len + j]);
                assert!(
                    g.is_finite() && (w - g).abs() <= 1e-10 * w.abs(),
                    "{scale:e} {j}: {w:e} {g:e}"
                );
            }
        }
    }
}
