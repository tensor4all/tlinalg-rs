//! The edge values of [`qr_positive_diagonal`]: the executable form of the table in the module
//! documentation, and the check that the gauge of `qr_positive` is the same rule.
//!
//! These are the CPU values. The CUDA gauge kernel gets the same rule in
//! tensor4all/t4a-cuda-kernels#92; until then it differs from them in the edge rows.

use num_complex::{Complex32, Complex64};
use tcontract_exec::Exec;

use super::qr_positive_diagonal;
use crate::{FaerScalar, Op};

/// `[q, r_diagonal, r_right]` after the gauge of `Q = 1` and the row `R = [diagonal, right]`.
///
/// `right` must be finite. The result is compared, NaN equal to NaN, with what `form_q_positive`
/// and `push_factors_positive` make of the same factors.
fn gauged<T: FaerScalar>(diagonal: T, right: T) -> [T; 3] {
    let one = T::parity(false);
    let (mut q, mut r) = ([one], [diagonal, right]);
    let exec = &mut Exec::serial();
    qr_positive_diagonal(Op::RankRevealingQr, &mut q, &mut r, 1, 1, 2, 1, exec).unwrap();

    let entity = |x: T| T::entity_slice(core::slice::from_ref(&x))[0];
    let (phase, conj_phase, positive) = T::positive_gauge(entity(diagonal));
    let while_forming = [
        T::from_entity(T::entity_mul(entity(one), phase)),
        T::from_entity(positive),
        T::from_entity(T::entity_mul(conj_phase, entity(right))),
    ];
    let result = [q[0], r[0], r[1]];
    for (a, b) in result.iter().zip(while_forming) {
        let ((a_re, a_im), (b_re, b_im)) = (a.to_parts(), b.to_parts());
        for (a, b) in [(a_re, b_re), (a_im, b_im)] {
            assert!(a == b || (a.is_nan() && b.is_nan()), "{a} is not {b}");
        }
    }
    result
}

macro_rules! edge_values {
    ($name:ident, $real:ident, $complex:ident) => {
        #[test]
        fn $name() {
            let (inf, nan, max) = ($real::INFINITY, $real::NAN, $real::MAX);
            let c = $complex::new;
            let two = c(2.0, 0.0);

            // Negative zero is cleared; the rest of the row and column stays.
            let result = gauged::<$real>(-0.0, 2.0);
            assert_eq!(result, [1.0, 0.0, 2.0]);
            assert!(result[1].is_sign_positive());
            for (re, im) in [(-0.0, -0.0), (0.0, -0.0), (-0.0, 0.0)] {
                let result = gauged(c(re, im), two);
                assert_eq!(result, [c(1.0, 0.0), c(0.0, 0.0), two]);
                assert!(result[1].re.is_sign_positive() && result[1].im.is_sign_positive());
            }

            // Real infinities and NaN.
            assert_eq!(gauged::<$real>(-inf, 2.0), [-1.0, inf, -2.0]);
            assert_eq!(gauged::<$real>(inf, 2.0), [1.0, inf, 2.0]);
            let [q, diagonal, right] = gauged::<$real>(nan, 2.0);
            assert_eq!((q, right), (1.0, 2.0));
            assert!(diagonal.is_nan());

            // An ordinary value off the real axis: the diagonal is exactly real.
            let norm = $real::from(10u8).sqrt();
            let [q, diagonal, right] = gauged(c(1.0, 3.0), two);
            assert_eq!(diagonal, c(norm, 0.0));
            assert!((q - c(1.0 / norm, 3.0 / norm)).norm() <= 4.0 * $real::EPSILON);
            assert!((right - c(2.0 / norm, -6.0 / norm)).norm() <= 8.0 * $real::EPSILON);

            // A subnormal norm has too few bits for a unit phase.
            let tiny = $real::from_bits(1);
            let [q, diagonal, right] = gauged(c(tiny, tiny), two);
            assert_eq!(
                [q, diagonal, right],
                [c(1.0, 1.0), c(tiny, 0.0), c(2.0, -2.0)]
            );
            // The product of the factors was 2.
            assert_eq!(q * right, c(4.0, 0.0));

            // The norm overflows: the phase and the row are kept, the diagonal is infinite.
            let half = $real::from(0.5f32).sqrt();
            for (re, im) in [(1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0)] {
                let [q, diagonal, right] = gauged(c(re * max, im * max), two);
                assert!((q - c(re * half, im * half)).norm() <= 4.0 * $real::EPSILON);
                assert_eq!(diagonal, c(inf, 0.0));
                let want = c(2.0 * re * half, -2.0 * im * half);
                assert!((right - want).norm() <= 8.0 * $real::EPSILON);
            }

            // Non-finite complex entries: the other entries stay finite.
            for (diagonal, sign, want) in [
                (c(inf, 0.0), 1.0, c(inf, 0.0)),
                (c(-inf, 0.0), -1.0, c(inf, 0.0)),
                (c(inf, 1.0), 1.0, c(inf, 1.0)),
            ] {
                let want = [c(sign, 0.0), want, c(2.0 * sign, 0.0)];
                assert_eq!(gauged(diagonal, two), want);
            }
            let [q, diagonal, right] = gauged(c(1.0, nan), two);
            assert_eq!((q, right), (c(1.0, 0.0), two));
            assert!(diagonal.re == 1.0 && diagonal.im.is_nan());
        }
    };
}

edge_values!(the_qr_gauge_at_edge_values_f32, f32, Complex32);
edge_values!(the_qr_gauge_at_edge_values_f64, f64, Complex64);
