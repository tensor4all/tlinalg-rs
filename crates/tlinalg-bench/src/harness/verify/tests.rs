use super::*;

/// The naive triple loop `gemm` replaced, kept as the oracle: `out = a · b` (`conj_b` reads `bᴴ`),
/// column-major, `a` being `ar x ac` and `b`'s leading dimension `ldb`.
fn gemm_oracle(
    ar: usize,
    ac: usize,
    a: &[Complex64],
    b: &[Complex64],
    ldb: usize,
    conj_b: bool,
    bc: usize,
) -> Vec<Complex64> {
    let mut out = vec![ZERO; ar * bc];
    for j in 0..bc {
        for k in 0..ac {
            let bv = if conj_b {
                b[j + k * ldb].conj()
            } else {
                b[k + j * ldb]
            };
            for i in 0..ar {
                out[i + j * ar] += a[i + k * ar] * bv;
            }
        }
    }
    out
}

/// `(n*m + m + k)` deterministic complex entries, so shapes need not be square or equal.
fn fill(len: usize, seed: f64) -> Vec<Complex64> {
    (0..len)
        .map(|i| {
            Complex64::new(
                (i as f64 * 0.37 + seed).sin(),
                (i as f64 * 0.11 + seed).cos(),
            )
        })
        .collect()
}

#[test]
fn gemm_matches_the_naive_product() {
    for (ar, ac, bc) in [(3, 5, 7), (8, 8, 8), (1, 6, 4), (6, 1, 3), (13, 9, 17)] {
        let a = fill(ar * ac, 0.5);
        // The adjoint form is `bc x ac`; the plain form is `ac x bc`.
        let b_plain = fill(ac * bc, 1.5);
        let b_adj = fill(bc * ac, 2.5);
        let mut out = vec![ZERO; ar * bc];
        gemm(ac, &a, &b_plain, ac, false, &mut out);
        let want = gemm_oracle(ar, ac, &a, &b_plain, ac, false, bc);
        assert_eq!(out, want, "plain {ar}x{ac} · {ac}x{bc}");
        gemm(ac, &a, &b_adj, bc, true, &mut out);
        let want = gemm_oracle(ar, ac, &a, &b_adj, bc, true, bc);
        assert_eq!(out, want, "adjoint {ar}x{ac} · {bc}x{ac}ᴴ");
    }
}

#[test]
fn orth_is_the_gram_residual() {
    let (rows, cols) = (6, 4);
    // A thin, nearly orthonormal factor: the residual must be small but not zero.
    let mut q = vec![ZERO; rows * cols];
    for j in 0..cols {
        for i in 0..rows {
            q[i + j * rows] = Complex64::new((i as f64 - j as f64).cos(), (i * j) as f64 * 0.1);
        }
    }
    let got = orth(&q, rows, cols);
    let mut want: f64 = 0.0;
    for j in 0..cols {
        for k in 0..cols {
            let mut x = Complex64::new(0., 0.);
            for i in 0..rows {
                x += q[i + j * rows].conj() * q[i + k * rows];
            }
            want = want.max(
                (x - if j == k {
                    Complex64::new(1., 0.)
                } else {
                    Complex64::new(0., 0.)
                })
                .norm(),
            );
        }
    }
    assert_eq!(got, want);
}

#[test]
fn negative_controls_reject_and_exact_pass() {
    let c = Case {
        m: 2,
        n: 2,
        batch: 1,
    };
    let a = vec![
        Complex64::new(2., 0.),
        Complex64::new(0., 0.),
        Complex64::new(0., 0.),
        Complex64::new(3., 0.),
    ];
    let l = vec![
        Complex64::new(1., 0.),
        Complex64::new(0., 0.),
        Complex64::new(0., 0.),
        Complex64::new(1., 0.),
    ];
    let u = a.clone();
    let p = vec![
        Complex64::new(1., 0.),
        Complex64::new(0., 0.),
        Complex64::new(0., 0.),
        Complex64::new(1., 0.),
    ];
    let parity = vec![Complex64::new(1., 0.)];
    assert!(check_explicit(&a, &p, &l, &u, &parity, c, 1e-10).is_ok());
    let mut bad = u.clone();
    bad[0] *= 1.001;
    assert!(check_explicit(&a, &p, &l, &bad, &parity, c, 1e-10).is_err());
    let mut q = p.clone();
    q[0] = Complex64::new(0., 0.);
    assert!(check_explicit(&a, &q, &l, &u, &parity, c, 1e-10).is_err());
}

#[test]
fn solve_and_eigen_negative_controls_reject() {
    let c = Case {
        m: 2,
        n: 2,
        batch: 1,
    };
    let a = [
        Complex64::new(2., 0.),
        Complex64::new(0., 0.),
        Complex64::new(0., 0.),
        Complex64::new(3., 0.),
    ];
    let b = [
        Complex64::new(2., 0.),
        Complex64::new(3., 0.),
        Complex64::new(2., 0.),
        Complex64::new(3., 0.),
        Complex64::new(2., 0.),
        Complex64::new(3., 0.),
        Complex64::new(2., 0.),
        Complex64::new(3., 0.),
    ];
    let x = [Complex64::new(1., 0.); 8];
    assert!(check_solve(&a, &b, &x, c, 1e-10, false).is_ok());
    let mut bad = x;
    bad[0] *= 1.001;
    assert!(check_solve(&a, &b, &bad, c, 1e-10, false).is_err());
    let w = [Complex64::new(2., 0.), Complex64::new(3., 0.)];
    let v = [
        Complex64::new(1., 0.),
        Complex64::new(0., 0.),
        Complex64::new(0., 0.),
        Complex64::new(1., 0.),
    ];
    assert!(check_eigen(&a, &w, &v, c, 1e-10).is_ok());
    let mut zero = v;
    zero[0] = Complex64::new(0., 0.);
    assert!(check_eigen(&a, &w, &zero, c, 1e-10).is_err());
}

/// A consistent full-pivot LU of known parity, `A = Pᵀ (L U) Q`, so `P A Qᵀ = L U` holds exactly.
/// `P` swaps rows 0 and 1 (parity -1) and `Q` is a 3-cycle (parity +1), so the product is -1.
struct FullFixture {
    c: Case,
    a: Vec<Complex64>,
    p: Vec<Complex64>,
    l: Vec<Complex64>,
    u: Vec<Complex64>,
    q: Vec<Complex64>,
    parity: Vec<Complex64>,
}

fn perm_matrix(perm: &[usize]) -> Vec<Complex64> {
    let n = perm.len();
    let mut out = vec![ZERO; n * n];
    for (row, &col) in perm.iter().enumerate() {
        out[row + col * n] = Complex64::new(1., 0.);
    }
    out
}

fn transpose(a: &[Complex64], n: usize) -> Vec<Complex64> {
    let mut out = vec![ZERO; n * n];
    for i in 0..n {
        for j in 0..n {
            out[j + i * n] = a[i + j * n];
        }
    }
    out
}

fn full_fixture(m: usize, n: usize, batch: usize) -> FullFixture {
    let k = m.min(n);
    let mut perm_p: Vec<usize> = (0..m).collect();
    perm_p.swap(0, 1);
    let mut perm_q: Vec<usize> = (0..n).collect();
    perm_q[..3].rotate_left(1);
    let (pm, qm) = (perm_matrix(&perm_p), perm_matrix(&perm_q));
    let mut f = FullFixture {
        c: Case { m, n, batch },
        a: vec![],
        p: vec![],
        l: vec![],
        u: vec![],
        q: vec![],
        parity: vec![],
    };
    for b in 0..batch {
        let l = fill(m * k, 0.3 + b as f64);
        let u = fill(k * n, 1.7 + b as f64);
        let lu = gemm_oracle(m, k, &l, &u, k, false, n);
        let pt_lu = gemm_oracle(m, m, &transpose(&pm, m), &lu, m, false, n);
        let a = gemm_oracle(m, n, &pt_lu, &qm, n, false, n);
        f.a.extend(a);
        f.p.extend(pm.iter().copied());
        f.l.extend(l);
        f.u.extend(u);
        f.q.extend(qm.iter().copied());
        f.parity.push(Complex64::new(-1., 0.));
    }
    f
}

fn run_full(f: &FullFixture) -> Result<f64, String> {
    check_full(&f.a, &f.p, &f.l, &f.u, &f.q, &f.parity, f.c, 1e-9)
}

#[test]
fn check_full_accepts_square_tall_wide_and_batched() {
    for (m, n, batch) in [(4, 4, 1), (5, 3, 1), (3, 5, 1), (5, 3, 2), (3, 6, 3)] {
        let f = full_fixture(m, n, batch);
        let r = run_full(&f).unwrap_or_else(|e| panic!("{m}x{n}xb{batch}: {e}"));
        assert!(r < 1e-9, "{m}x{n}xb{batch}: residual {r}");
    }
}

/// Batch items to perturb: the first and the last (equal when `batch == 1`), so a check that scans
/// only one item, or reads item 0 for every item, cannot pass.
fn probe_items(batch: usize) -> Vec<usize> {
    let mut v = vec![0, batch - 1];
    v.dedup();
    v
}

#[test]
fn check_full_rejects_a_perturbed_factor_in_any_batch_item() {
    for (m, n, batch) in [(4, 4, 1), (5, 3, 2), (3, 5, 2), (5, 3, 3)] {
        let k = m.min(n);
        for item in probe_items(batch) {
            let mut f = full_fixture(m, n, batch);
            f.l[item * m * k + 1] += Complex64::new(0.5, 0.);
            assert!(run_full(&f).is_err(), "L {m}x{n}xb{batch} item {item}");
            let mut f = full_fixture(m, n, batch);
            f.u[item * k * n + k * n - 1] += Complex64::new(0., 0.5);
            assert!(run_full(&f).is_err(), "U {m}x{n}xb{batch} item {item}");
        }
    }
}

#[test]
fn check_full_rejects_a_broken_permutation_or_parity() {
    for (m, n, batch) in [(4, 4, 1), (5, 3, 2), (3, 5, 2), (5, 3, 3)] {
        for item in probe_items(batch) {
            // Swap two rows of `P` in this item: the residual is O(1) and the parity flips.
            let mut f = full_fixture(m, n, batch);
            let po = item * m * m;
            for col in 0..m {
                f.p.swap(po + col * m, po + 2 + col * m);
            }
            assert!(run_full(&f).is_err(), "P {m}x{n}xb{batch} item {item}");
            // Same for `Q`.
            let mut f = full_fixture(m, n, batch);
            let qo = item * n * n;
            for col in 0..n {
                f.q.swap(qo + 1 + col * n, qo + 2 + col * n);
            }
            assert!(run_full(&f).is_err(), "Q {m}x{n}xb{batch} item {item}");
            // A wrong reported parity alone must also fail.
            let mut f = full_fixture(m, n, batch);
            f.parity[item] = Complex64::new(1., 0.);
            assert_eq!(
                run_full(&f).unwrap_err(),
                "permutation parity mismatch",
                "parity {m}x{n}xb{batch} item {item}"
            );
        }
    }
}

#[test]
fn check_full_rejects_short_buffers_instead_of_panicking() {
    let mut f = full_fixture(5, 3, 2);
    f.l.pop();
    assert_eq!(run_full(&f).unwrap_err(), "factor buffer too short");
}
