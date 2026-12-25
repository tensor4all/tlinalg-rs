use super::{push_real_pairs, push_real_values};
use num_complex::Complex64;

/// A tiny nonzero imaginary part is still a conjugate pair: `?geev`'s layout says a column stands
/// alone only when `WI(j) == 0`, and the values-only route reports the same pair.
#[test]
fn tiny_imaginary_part_stays_a_conjugate_pair() {
    let (w, wi) = ([1.0_f64, 1.0], [1.0e-18_f64, -1.0e-18]);
    let mut raw = Vec::new();
    push_real_values::<f64>(&w, &wi, &mut raw);
    assert_eq!(
        raw,
        vec![Complex64::new(1.0, 1.0e-18), Complex64::new(1.0, -1.0e-18)]
    );

    let mut paired = Vec::new();
    push_real_pairs::<f64>(2, &w, &wi, None, &mut paired, None);
    assert_eq!(paired, raw);
}

/// An exactly zero imaginary part is a standalone real eigenvalue.
#[test]
fn zero_imaginary_part_stays_real() {
    let (w, wi) = ([1.0_f64, 2.0], [0.0_f64, 0.0]);
    let mut raw = Vec::new();
    push_real_values::<f64>(&w, &wi, &mut raw);
    let mut paired = Vec::new();
    push_real_pairs::<f64>(2, &w, &wi, None, &mut paired, None);
    assert_eq!(
        raw,
        vec![Complex64::new(1.0, 0.0), Complex64::new(2.0, 0.0)]
    );
    assert_eq!(paired, raw);
}
