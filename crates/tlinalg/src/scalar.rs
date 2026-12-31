//! Scalar types a faer-backed kernel runs on.
//!
//! The public bound is deliberately small: a kernel only needs a scalar that this crate has an
//! implementation for. The faer entity and the layout-preserving casts are crate-internal, so
//! callers never depend on how a scalar is presented to faer.
//!
//! The complex casts are moved from `tenferro-linalg`'s faer backend (same project, MIT OR
//! Apache-2.0), where they reinterpret `num_complex::Complex` as the layout-identical faer scalar.

use num_complex::{Complex32, Complex64};

/// A [`crate::Scalar`] this crate implements kernels for.
///
/// Sealed through `ScalarEntity`, which lives in this private module: implementors outside this
/// crate cannot name the faer entity, so the cast surface stays internal.
pub trait FaerScalar: crate::Scalar + Default + PartialEq + ScalarEntity + EigScalar {}

/// The faer-facing half of a [`FaerScalar`], crate-internal despite being `pub` in this private
/// module.
pub trait ScalarEntity: crate::Scalar + Default + PartialEq {
    /// The faer scalar sharing this type's memory layout.
    type Entity: faer::traits::ComplexField<Real = Self::Real> + Copy + PartialEq + Default;

    /// The real scalar this type's singular values and eigenvalues live in.
    ///
    /// A host allocates those outputs, so this is a [`crate::Scalar`] too.
    type Real: crate::Scalar + Default + PartialEq + faer::traits::RealField + Copy;

    /// The complex scalar a general eigendecomposition of this type returns.
    type Complex: crate::Scalar + Default + PartialEq;

    /// Machine epsilon of the real scalar, widened to `f64`.
    const EPSILON: f64;

    /// Weight of one multiply-add in this scalar relative to a real one: 1 for the real scalars,
    /// 4 for the complex ones (a complex multiply-add is four real ones). The work estimate every
    /// family reports to the batch policy is scaled by this, so a complex batch is not mistaken
    /// for a cheap real one.
    const COMPLEX_WEIGHT: f64;

    /// Reinterpret a slice as the faer entity type.
    fn entity_slice(data: &[Self]) -> &[Self::Entity];
    /// Reinterpret a mutable slice as the faer entity type.
    fn entity_slice_mut(data: &mut [Self]) -> &mut [Self::Entity];
    /// The permutation parity scalar: `+1`, or `-1` when `odd`.
    fn parity(odd: bool) -> Self;

    /// This scalar from its faer entity; the inverse of [`ScalarEntity::entity_slice`].
    fn from_entity(entity: Self::Entity) -> Self;

    /// This scalar from the conjugate of its faer entity.
    ///
    /// Transposing a factor into its adjoint needs this: the complex scalars conjugate, the real
    /// ones are already their own conjugate.
    fn from_entity_conj(entity: Self::Entity) -> Self;

    /// The real part of a scalar that is known to be real.
    ///
    /// A decomposition returns real singular values through the entity type, so this is the identity
    /// for the real scalars and the real part for the complex ones.
    fn real_from_entity(entity: Self::Entity) -> Self::Real;

    /// This scalar with real part `re` and a zero imaginary part.
    fn from_real(re: Self::Real) -> Self;

    /// The real part of this scalar.
    fn real_part(self) -> Self::Real;

    /// The faer entity with real part `re` and a zero imaginary part.
    fn entity_from_real(re: Self::Real) -> Self::Entity;

    /// `1 / re`, in the real scalar.
    fn recip_real(re: Self::Real) -> Self::Real;

    /// The magnitude of an entity in `f64`: `|x|` for the real scalars, `hypot(re, im)` evaluated
    /// in `f64` for the complex ones. This is the measure the pivot and rank tests were written
    /// against, so it is computed exactly as they computed it.
    fn entity_magnitude(entity: Self::Entity) -> f64;

    /// Multiply two faer entities.
    fn entity_mul(lhs: Self::Entity, rhs: Self::Entity) -> Self::Entity;

    /// Positive-diagonal gauge factors for one diagonal entry `diag = R_jj`:
    /// `(phase, conj_phase, positive_diag)`, where `phase` is the intended rotation of column `j`
    /// of `Q`, `conj_phase = conj(phase)` is the intended rotation of row `j` of `R`, and
    /// `positive_diag` is the replacement written to `R_jj`. In the ordinary finite nonzero case
    /// `phase` has unit length, and `positive_diag` is the intended result of `conj_phase * diag`
    /// and is real and non-negative (`+0.0` for zero). It is not necessarily computed by that
    /// product: for a subnormal complex magnitude the phase need not have unit length and
    /// `positive_diag` is the computed magnitude `(|diag|, 0)` written directly, while for a
    /// complex diagonal off the real axis with an infinite or NaN component `phase` is `1` and
    /// `positive_diag` is the diagonal unchanged (so it need not be real or non-negative).
    ///
    /// Zero diagonal entries receive phase `1` (no change), matching MatrixAlgebraKit's
    /// `positive = true` convention. Non-finite complex entries also keep phase `1` (except `-inf`
    /// on the real axis, which has phase `-1`) so NaN/Inf propagates rather than corrupting finite
    /// entries.
    fn positive_gauge(diag: Self::Entity) -> (Self::Entity, Self::Entity, Self::Entity);

    /// `self * rhs`.
    fn times(self, rhs: Self) -> Self;

    /// The positive-diagonal gauge of a compact Householder state for `diag = R_jj`:
    /// `(r_phase, q_phase)`, the factors of row `j` of `R` and of column `j` of `Q`.
    ///
    /// Real: the sign (`-1` for a negative diagonal, `1` otherwise). Complex: `diag / |diag|`
    /// and its conjugate for a nonzero diagonal whose magnitude is a normal finite number, `1` for
    /// a zero, and the same phase formed from a scaled magnitude (the larger component) when the
    /// magnitude overflows or is subnormal, so a finite diagonal keeps a finite unit phase. The
    /// ordinary path is the moved one, unchanged bit for bit. A non-finite complex entry propagates
    /// into the phase. [`ScalarEntity::positive_gauge`], the gauge of the one-shot QR, rounds
    /// differently and keeps phase `1` for a non-finite entry except `-1` for `-inf` on the real
    /// axis.
    fn state_phases(diag: Self) -> (Self, Self);

    /// `|x|` rounded to this scalar's own precision (`hypot` for the complex scalars), the measure
    /// the pivot search of [`crate::gauge`] compares. Not [`ScalarEntity::entity_magnitude`]: that
    /// one is evaluated in `f64`, which orders near-ties of `Complex32` entries differently.
    fn pivot_magnitude(self) -> Self::Real;

    /// The factor that turns this pivot into a real and non-negative number up to rounding when the
    /// returned factor has unit length (its imaginary component need not be exactly zero), or `None`
    /// when the canonical-pivot gauges of [`crate::gauge`] leave the pivot alone. The
    /// positive-diagonal gauge uses [`ScalarEntity::positive_gauge`] instead.
    ///
    /// Real: `-1` for `x < 0`, otherwise `None` (both zeros and NaN included). Complex:
    /// `conj(x) / |x|`, and `None` only for `|x| == 0`; a finite `x` whose magnitude overflows or
    /// is subnormal is scaled by the larger component, so it keeps a finite unit phase. A
    /// non-finite `x` is not treated specially (see the documentation of [`crate::gauge`]).
    fn pivot_phase(self) -> Option<Self>;

    /// The complex conjugate.
    fn conj(self) -> Self;

    /// Multiply two scalars.
    fn mul(self, rhs: Self) -> Self;

    /// The real and imaginary parts, widened to `f64`.
    fn to_parts(self) -> (f64, f64);

    /// This scalar from `f64` parts, each rounded to its precision; a real scalar drops `im`.
    fn from_parts(re: f64, im: f64) -> Self;
}

/// The general-eigendecomposition kernels for one scalar, crate-internal despite being `pub` in
/// this private module.
///
/// Real input runs faer's real eigensolver and converts the result to complex; complex input runs
/// the complex one. The two need different faer entry points, so each scalar implements this in
/// `crate::eig`.
pub trait EigScalar: ScalarEntity {
    /// One lane's eigensolver storage for `n x n` matrices, carved from borrowed bytes.
    type EigScratch<'w>;

    /// One lane's complete byte requirement for the route (`vectors` selects
    /// values-and-vectors or values only).
    fn eig_req(n: usize, vectors: bool, par: faer::ParShape) -> faer::dyn_stack::StackReq;

    /// Carve the lane scratch from a borrowed workspace chunk.
    fn eig_scratch<'w>(
        n: usize,
        vectors: bool,
        par: faer::ParShape,
        stack: &'w mut faer::dyn_stack::MemStack,
    ) -> Self::EigScratch<'w>;

    /// Eigenvalues (and, when `vectors` is `Some`, column-major eigenvectors) of `mat`, pushed.
    fn eig_into(
        op: crate::Op,
        mat: faer::MatRef<'_, Self::Entity>,
        values: &mut dyn crate::batch::Push<Self::Complex>,
        vectors: Option<&mut dyn crate::batch::Push<Self::Complex>>,
        scratch: &mut Self::EigScratch<'_>,
        par: faer::Par<'_>,
    ) -> crate::Result<()>;
}

macro_rules! impl_real_scalar {
    ($scalar:ty, $complex:ty) => {
        impl FaerScalar for $scalar {}

        impl ScalarEntity for $scalar {
            type Entity = $scalar;
            type Real = $scalar;
            type Complex = $complex;

            const EPSILON: f64 = <$scalar>::EPSILON as f64;

            const COMPLEX_WEIGHT: f64 = 1.0;

            fn entity_slice(data: &[Self]) -> &[Self::Entity] {
                data
            }

            fn entity_slice_mut(data: &mut [Self]) -> &mut [Self::Entity] {
                data
            }

            fn parity(odd: bool) -> Self {
                if odd {
                    -1.0
                } else {
                    1.0
                }
            }

            fn from_entity(entity: Self::Entity) -> Self {
                entity
            }

            fn from_entity_conj(entity: Self::Entity) -> Self {
                entity
            }

            fn real_from_entity(entity: Self::Entity) -> Self::Real {
                entity
            }

            fn from_real(re: Self::Real) -> Self {
                re
            }

            fn real_part(self) -> Self::Real {
                self
            }

            fn entity_from_real(re: Self::Real) -> Self::Entity {
                re
            }

            fn recip_real(re: Self::Real) -> Self::Real {
                1.0 / re
            }

            fn entity_magnitude(entity: Self::Entity) -> f64 {
                entity.abs() as f64
            }

            #[inline]
            fn entity_mul(lhs: Self::Entity, rhs: Self::Entity) -> Self::Entity {
                lhs * rhs
            }

            #[inline]
            fn positive_gauge(diag: Self::Entity) -> (Self::Entity, Self::Entity, Self::Entity) {
                if diag == 0.0 {
                    // Matches both `+0.0` and `-0.0`; canonicalises diagonal to `+0.0`.
                    (1.0, 1.0, 0.0)
                } else if diag < 0.0 {
                    (-1.0, -1.0, -diag)
                } else {
                    // `diag > 0.0` (including `+inf`) or `NaN`: phase `1`, leave unchanged.
                    (1.0, 1.0, diag)
                }
            }

            fn times(self, rhs: Self) -> Self {
                self * rhs
            }

            fn state_phases(diag: Self) -> (Self, Self) {
                let sign = if diag < 0.0 { -1.0 } else { 1.0 };
                (sign, sign)
            }

            #[inline]
            fn pivot_magnitude(self) -> Self::Real {
                self.abs()
            }

            #[inline]
            fn pivot_phase(self) -> Option<Self> {
                (self < 0.0).then_some(-1.0)
            }

            #[inline]
            fn conj(self) -> Self {
                self
            }

            #[inline]
            fn mul(self, rhs: Self) -> Self {
                self * rhs
            }

            fn to_parts(self) -> (f64, f64) {
                (self as f64, 0.0)
            }

            fn from_parts(re: f64, _: f64) -> Self {
                re as $scalar
            }
        }
    };
}

macro_rules! impl_complex_scalar {
    ($scalar:ty, $entity:ty, $real:ty) => {
        // The casts below are unsound unless the two types have the same size, alignment and field
        // offsets; these const assertions are the whole proof, and they run at compile time.
        const _: () = {
            assert!(core::mem::size_of::<$scalar>() == core::mem::size_of::<$entity>());
            assert!(core::mem::align_of::<$scalar>() == core::mem::align_of::<$entity>());
            assert!(core::mem::offset_of!($scalar, re) == core::mem::offset_of!($entity, re));
            assert!(core::mem::offset_of!($scalar, im) == core::mem::offset_of!($entity, im));
        };

        impl FaerScalar for $scalar {}

        impl ScalarEntity for $scalar {
            type Entity = $entity;
            type Real = $real;
            type Complex = $scalar;

            const EPSILON: f64 = <$real>::EPSILON as f64;

            const COMPLEX_WEIGHT: f64 = 4.0;

            fn entity_slice(data: &[Self]) -> &[Self::Entity] {
                // SAFETY: the const assertions above pin size, alignment and field offsets, so both
                // types represent one complex scalar over the same real type with the same layout.
                unsafe { core::slice::from_raw_parts(data.as_ptr().cast::<$entity>(), data.len()) }
            }

            fn entity_slice_mut(data: &mut [Self]) -> &mut [Self::Entity] {
                // SAFETY: as above; the mutable receiver guarantees exclusive access.
                unsafe {
                    core::slice::from_raw_parts_mut(data.as_mut_ptr().cast::<$entity>(), data.len())
                }
            }

            fn parity(odd: bool) -> Self {
                Self::new(if odd { -1.0 } else { 1.0 }, 0.0)
            }

            fn from_entity(entity: Self::Entity) -> Self {
                Self::new(entity.re, entity.im)
            }

            fn from_entity_conj(entity: Self::Entity) -> Self {
                Self::new(entity.re, -entity.im)
            }

            fn real_from_entity(entity: Self::Entity) -> Self::Real {
                entity.re
            }

            fn from_real(re: Self::Real) -> Self {
                Self::new(re, 0.0)
            }

            fn real_part(self) -> Self::Real {
                self.re
            }

            fn entity_from_real(re: Self::Real) -> Self::Entity {
                <$entity>::new(re, 0.0)
            }

            fn recip_real(re: Self::Real) -> Self::Real {
                1.0 / re
            }

            fn entity_magnitude(entity: Self::Entity) -> f64 {
                (entity.re as f64).hypot(entity.im as f64)
            }

            #[inline]
            fn entity_mul(lhs: Self::Entity, rhs: Self::Entity) -> Self::Entity {
                lhs * rhs
            }

            #[inline]
            fn positive_gauge(diag: Self::Entity) -> (Self::Entity, Self::Entity, Self::Entity) {
                let (re, im) = (diag.re, diag.im);
                if im == 0.0 {
                    if re == 0.0 {
                        let one = <$entity>::new(1.0, 0.0);
                        let zero = <$entity>::new(0.0, 0.0);
                        return (one, one, zero);
                    }
                    if re < 0.0 {
                        let neg_one = <$entity>::new(-1.0, 0.0);
                        return (neg_one, neg_one, <$entity>::new(-re, 0.0));
                    }
                    let one = <$entity>::new(1.0, 0.0);
                    return (one, one, <$entity>::new(re, 0.0));
                }
                if !re.is_finite() || !im.is_finite() {
                    let one = <$entity>::new(1.0, 0.0);
                    return (one, one, diag);
                }
                let mag = re.hypot(im);
                let (c, s) = if mag.is_finite() {
                    (if re == 0.0 { 0.0 } else { re / mag }, im / mag)
                } else {
                    // Both components are finite, so scaling by 0.5 avoids `hypot` overflow.
                    let (s_re, s_im) = (re * 0.5, im * 0.5);
                    let s_mag = s_re.hypot(s_im);
                    (if re == 0.0 { 0.0 } else { s_re / s_mag }, s_im / s_mag)
                };
                (
                    <$entity>::new(c, s),
                    <$entity>::new(c, -s),
                    <$entity>::new(mag, 0.0),
                )
            }

            fn times(self, rhs: Self) -> Self {
                self * rhs
            }

            fn state_phases(diag: Self) -> (Self, Self) {
                let norm = diag.norm();
                if norm == 0.0 {
                    return (Self::new(1.0, 0.0), Self::new(1.0, 0.0));
                }
                if norm.is_normal() || !diag.re.is_finite() || !diag.im.is_finite() {
                    return (diag.conj() / norm, diag / norm);
                }
                // Both components are finite and the magnitude overflows or is subnormal:
                // scale by the larger component so the phase stays finite and nonzero.
                let scale = diag.re.abs().max(diag.im.abs());
                let scaled = Self::new(diag.re / scale, diag.im / scale);
                let scaled_norm = scaled.norm();
                let phase = Self::new(scaled.re / scaled_norm, scaled.im / scaled_norm);
                (phase.conj(), phase)
            }

            #[inline]
            fn pivot_magnitude(self) -> Self::Real {
                self.norm()
            }

            #[inline]
            fn pivot_phase(self) -> Option<Self> {
                let norm = self.norm();
                if norm == 0.0 {
                    return None;
                }
                if norm.is_normal() || !self.re.is_finite() || !self.im.is_finite() {
                    return Some(Self::new(self.re / norm, -self.im / norm));
                }
                let scale = self.re.abs().max(self.im.abs());
                let scaled = Self::new(self.re / scale, self.im / scale);
                let scaled_norm = scaled.norm();
                Some(Self::new(scaled.re / scaled_norm, -scaled.im / scaled_norm))
            }

            #[inline]
            fn conj(self) -> Self {
                Self::new(self.re, -self.im)
            }

            #[inline]
            fn mul(self, rhs: Self) -> Self {
                self * rhs
            }

            fn to_parts(self) -> (f64, f64) {
                (self.re as f64, self.im as f64)
            }

            fn from_parts(re: f64, im: f64) -> Self {
                Self::new(re as $real, im as $real)
            }
        }
    };
}

impl_real_scalar!(f32, Complex32);
impl_real_scalar!(f64, Complex64);
impl_complex_scalar!(Complex32, faer::c32, f32);
impl_complex_scalar!(Complex64, faer::c64, f64);

#[cfg(test)]
mod tests {
    use super::ScalarEntity;
    use num_complex::{Complex32, Complex64};

    fn complex64_bits(value: Complex64) -> (u64, u64) {
        (value.re.to_bits(), value.im.to_bits())
    }

    fn complex32_bits(value: Complex32) -> (u32, u32) {
        (value.re.to_bits(), value.im.to_bits())
    }

    /// The formula the state gauge used before the scaled-magnitude path, for ordinary values.
    fn old_complex64_phases(diag: Complex64) -> (Complex64, Complex64) {
        let norm = diag.norm();
        if norm == 0.0 {
            (Complex64::new(1.0, 0.0), Complex64::new(1.0, 0.0))
        } else {
            (diag.conj() / norm, diag / norm)
        }
    }

    fn old_complex32_phases(diag: Complex32) -> (Complex32, Complex32) {
        let norm = diag.norm();
        if norm == 0.0 {
            (Complex32::new(1.0, 0.0), Complex32::new(1.0, 0.0))
        } else {
            (diag.conj() / norm, diag / norm)
        }
    }

    #[test]
    fn ordinary_state_phases_are_bitwise_unchanged() {
        let cases64 = [
            Complex64::new(3.0, 4.0),
            Complex64::new(-3.0, 4.0),
            Complex64::new(0.0, -4.0),
            Complex64::new(-0.0, 4.0),
            Complex64::new(1.0, 0.0),
            Complex64::new(-1.0, 0.0),
            Complex64::new(0.0, 0.0),
        ];
        for diag in cases64 {
            let got = Complex64::state_phases(diag);
            let want = old_complex64_phases(diag);
            assert_eq!(complex64_bits(got.0), complex64_bits(want.0), "{diag}");
            assert_eq!(complex64_bits(got.1), complex64_bits(want.1), "{diag}");
        }
        let cases32 = [
            Complex32::new(3.0, 4.0),
            Complex32::new(-3.0, 4.0),
            Complex32::new(0.0, -4.0),
            Complex32::new(-0.0, 4.0),
            Complex32::new(1.0, 0.0),
            Complex32::new(-1.0, 0.0),
            Complex32::new(0.0, 0.0),
        ];
        for diag in cases32 {
            let got = Complex32::state_phases(diag);
            let want = old_complex32_phases(diag);
            assert_eq!(complex32_bits(got.0), complex32_bits(want.0), "{diag}");
            assert_eq!(complex32_bits(got.1), complex32_bits(want.1), "{diag}");
        }

        for diag in [
            0.0_f64,
            -0.0,
            1.0,
            -1.0,
            f64::MIN_POSITIVE,
            -f64::MIN_POSITIVE,
            f64::from_bits(1),
            -f64::from_bits(1),
            f64::INFINITY,
            f64::NEG_INFINITY,
        ] {
            let sign = if diag < 0.0 { -1.0 } else { 1.0 };
            assert_eq!(f64::state_phases(diag), (sign, sign), "{diag}");
        }
        for diag in [
            0.0_f32,
            -0.0,
            1.0,
            -1.0,
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
            f32::from_bits(1),
            -f32::from_bits(1),
            f32::INFINITY,
            f32::NEG_INFINITY,
        ] {
            let sign = if diag < 0.0 { -1.0 } else { 1.0 };
            assert_eq!(f32::state_phases(diag), (sign, sign), "{diag}");
        }
    }

    #[test]
    fn state_phases_stay_finite_and_unit_when_the_magnitude_overflows_or_is_subnormal() {
        let tiny64 = f64::from_bits(1);
        for diag in [
            Complex64::new(1.5e308, 1.5e308),
            Complex64::new(-1.5e308, 1.5e308),
            Complex64::new(tiny64, tiny64),
            Complex64::new(-tiny64, tiny64),
            Complex64::new(tiny64, 0.0),
            Complex64::new(0.0, -tiny64),
        ] {
            let (r_phase, q_phase) = Complex64::state_phases(diag);
            assert!(
                r_phase.re.is_finite()
                    && r_phase.im.is_finite()
                    && q_phase.re.is_finite()
                    && q_phase.im.is_finite(),
                "{diag}: {r_phase} {q_phase}"
            );
            assert!(q_phase.norm() > 0.0, "{diag}");
            assert!((q_phase.norm() - 1.0).abs() <= 4.0 * f64::EPSILON, "{diag}");
            assert_eq!(complex64_bits(r_phase), complex64_bits(q_phase.conj()));
        }

        let tiny32 = f32::from_bits(1);
        for diag in [
            Complex32::new(3.0e38, 3.0e38),
            Complex32::new(-3.0e38, 3.0e38),
            Complex32::new(tiny32, tiny32),
            Complex32::new(-tiny32, tiny32),
            Complex32::new(tiny32, 0.0),
            Complex32::new(0.0, -tiny32),
        ] {
            let (r_phase, q_phase) = Complex32::state_phases(diag);
            assert!(
                r_phase.re.is_finite()
                    && r_phase.im.is_finite()
                    && q_phase.re.is_finite()
                    && q_phase.im.is_finite(),
                "{diag}: {r_phase} {q_phase}"
            );
            assert!(q_phase.norm() > 0.0, "{diag}");
            assert!((q_phase.norm() - 1.0).abs() <= 4.0 * f32::EPSILON, "{diag}");
            assert_eq!(complex32_bits(r_phase), complex32_bits(q_phase.conj()));
        }
    }
}
