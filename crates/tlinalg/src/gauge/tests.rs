//! The edge values where [`qr_positive_diagonal`] and the gauge of `qr_positive` differ, side by
//! side: the executable form of the table in the module documentation.

use num_complex::{Complex32, Complex64};
use tcontract_exec::Exec;

use super::qr_positive_diagonal;
use crate::{FaerScalar, Op};

/// `(q, r_diagonal, r_right)` of the `1 x 1` factor `Q = 1` and the row `R = [diagonal, right]`,
/// under the rule of [`qr_positive_diagonal`] and under the one of `qr_positive`.
fn both<T: FaerScalar>(diagonal: T, right: T) -> [[T; 3]; 2] {
    let one = T::parity(false);
    let (mut q, mut r) = ([one], [diagonal, right]);
    let exec = &mut Exec::serial();
    qr_positive_diagonal(Op::RankRevealingQr, &mut q, &mut r, 1, 1, 2, 1, exec).unwrap();

    // As `form_q_positive` and `push_factors_positive` apply it.
    let entity = |x: T| T::entity_slice(core::slice::from_ref(&x))[0];
    let (phase, conj_phase, positive) = T::positive_gauge(entity(diagonal));
    let plain = [
        if phase == entity(one) {
            one
        } else {
            T::from_entity(T::entity_mul(entity(one), phase))
        },
        T::from_entity(positive),
        T::from_entity(T::entity_mul(conj_phase, entity(right))),
    ];
    [[q[0], r[0], r[1]], plain]
}

macro_rules! edge_values {
    ($name:ident, $real:ident, $complex:ident) => {
        #[test]
        fn $name() {
            let (inf, nan, max) = ($real::INFINITY, $real::NAN, $real::MAX);
            let c = $complex::new;
            let is_nan = |z: $complex| z.re.is_nan() && z.im.is_nan();

            // Negative zero: kept against cleared.
            let [here, plain] = both::<$real>(-0.0, 2.0);
            assert_eq!((here, plain), ([1.0, 0.0, 2.0], [1.0, 0.0, 2.0]));
            assert!(here[1].is_sign_negative() && plain[1].is_sign_positive());

            let [here, plain] = both(c(-0.0, -0.0), c(2.0, 0.0));
            assert!(here[1].re.is_sign_negative() && here[1].im.is_sign_negative());
            assert!(plain[1].re.is_sign_positive() && plain[1].im.is_sign_positive());

            // Real infinities and NaN agree.
            assert_eq!(both::<$real>(-inf, 2.0), [[-1.0, inf, -2.0]; 2]);
            assert_eq!(both::<$real>(inf, 2.0), [[1.0, inf, 2.0]; 2]);
            for [q, diagonal, right] in both::<$real>(nan, 2.0) {
                assert_eq!((q, right), (1.0, 2.0));
                assert!(diagonal.is_nan());
            }

            // Finite values: equal up to rounding, and exactly real only in `qr_positive`.
            let [here, plain] = both(c(1.0, 3.0), c(2.0, 0.0));
            for (a, b) in here.iter().zip(plain) {
                assert!((a - b).norm() <= 4.0 * $real::EPSILON * b.norm());
            }
            assert_eq!(plain[1], c(($real::from(10u8)).sqrt(), 0.0));

            // A subnormal norm has too few bits for a unit phase, under both rules.
            let tiny = $real::from_bits(1);
            let [here, plain] = both(c(tiny, tiny), c(2.0, 0.0));
            for [phase, _, right] in [here, plain] {
                assert_eq!((phase, right), (c(1.0, 1.0), c(2.0, -2.0)));
                // The product of the factors was 2.
                assert_eq!(phase * right, c(4.0, 0.0));
            }
            assert_eq!((here[1], plain[1]), (c(2.0 * tiny, 0.0), c(tiny, 0.0)));

            // The norm overflows: the phase is zero against correct.
            let [here, plain] = both(c(max, max), c(2.0, 0.0));
            assert_eq!(here, [c(0.0, 0.0); 3]);
            let half = $real::from(0.5f32).sqrt();
            assert!((plain[0] - c(half, half)).norm() <= 4.0 * $real::EPSILON);
            assert_eq!(plain[1], c(inf, 0.0));
            assert!((plain[2] - c(2.0 * half, -2.0 * half)).norm() <= 8.0 * $real::EPSILON);

            // Non-finite complex entries: NaN spreads against the other entries stay finite.
            for (diagonal, sign) in [
                (c(inf, 0.0), 1.0),
                (c(-inf, 0.0), -1.0),
                (c(inf, 1.0), 1.0),
                (c(1.0, nan), 1.0),
            ] {
                let [here, plain] = both(diagonal, c(2.0, 0.0));
                assert!(here.iter().all(|&z| is_nan(z)), "{diagonal}: {here:?}");
                assert_eq!((plain[0], plain[2]), (c(sign, 0.0), c(2.0 * sign, 0.0)));
            }
        }
    };
}

edge_values!(the_two_qr_gauges_at_edge_values_f32, f32, Complex32);
edge_values!(the_two_qr_gauges_at_edge_values_f64, f64, Complex64);
