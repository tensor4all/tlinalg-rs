//! Behavioural tests for the ported thin QR, column-pivoted QR, and compact Householder kernels.

mod common;

use common::single::{apply_reflectors, compact_factor, qr, rank_revealing_qr};
use common::*;
use num_complex::Complex64;
use strided_view::RawStridedRef;
use tcontract_exec::Exec;
use tlinalg::qr::magnitude;
use tlinalg::FaerScalar;
use tlinalg::{Error, Op};

fn assert_orthonormal_columns(q: &[Complex64], m: usize, k: usize, tol: f64) {
    let gram = matmul(&adjoint(q, m, k), q, k, m, k);
    assert_close(&gram, &identity(k), tol, "Qᴴ Q");
}

fn assert_upper(r: &[Complex64], rows: usize, cols: usize) {
    for col in 0..cols {
        for row in col + 1..rows {
            assert_eq!(
                r[row + col * rows],
                Complex64::new(0.0, 0.0),
                "below diagonal"
            );
        }
    }
}

fn qr_reconstructs<T: TestScalar + FaerScalar>() {
    for (m, n) in [(4, 4), (6, 3), (3, 6)] {
        let a = matrix::<T>(m, n, 31);
        let (storage, strides, offset) = padded(&a, m, n);
        let dims = [m, n];
        let (mut q, mut r) = (Vec::new(), Vec::new());
        qr(
            Op::Qr,
            m,
            n,
            RawStridedRef::new(&storage, &dims, &strides, offset).unwrap(),
            &mut q,
            &mut r,
            &mut Exec::serial(),
        )
        .unwrap();
        let k = m.min(n);
        let (q, r) = (widen(&q), widen(&r));
        assert_eq!((q.len(), r.len()), (m * k, k * n));
        assert_orthonormal_columns(&q, m, k, T::TOL);
        assert_upper(&r, k, n);
        assert_close(&matmul(&q, &r, m, k, n), &widen(&a), T::TOL, "Q R");
    }
}
for_each_scalar!(qr_reconstruction, qr_reconstructs);

fn rrqr_reconstructs<T: TestScalar + FaerScalar>() {
    check_rrqr::<T>(&[(4, 4), (6, 3), (3, 6)], T::TOL, &mut Exec::serial());
}

fn check_rrqr<T: TestScalar + FaerScalar>(
    shapes: &[(usize, usize)],
    tol: f64,
    exec: &mut Exec<'_>,
) {
    for &(m, n) in shapes {
        let a = matrix::<T>(m, n, 37);
        let (mut q, mut r) = (Vec::new(), Vec::new());
        let perm = rank_revealing_qr(
            Op::RankRevealingQr,
            m,
            n,
            RawStridedRef::new(&a, &[m, n], &[1, m as isize], 0).unwrap(),
            &mut q,
            &mut r,
            exec,
        )
        .unwrap();
        let k = m.min(n);
        let mut sorted = perm.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..n as i64).collect::<Vec<_>>(), "a permutation");
        // |r_ii| is non-increasing: the pivoting is rank revealing.
        let diag: Vec<f64> = (0..k).map(|i| magnitude(r[i + i * k])).collect();
        for pair in diag.windows(2) {
            assert!(pair[0] + tol >= pair[1], "{diag:?}");
        }
        let (q, r) = (widen(&q), widen(&r));
        assert_orthonormal_columns(&q, m, k, tol);
        assert_upper(&r, k, n);
        let a = widen(&a);
        let mut ap = vec![Complex64::new(0.0, 0.0); m * n];
        for (col, &source) in perm.iter().enumerate() {
            for row in 0..m {
                ap[row + col * m] = a[row + source as usize * m];
            }
        }
        assert_close(&matmul(&q, &r, m, k, n), &ap, tol, "Q R = A P");
    }
}
for_each_scalar!(rrqr_reconstruction, rrqr_reconstructs);

fn householder_roundtrip<T: TestScalar + FaerScalar>() {
    for (rows, cols) in [(5, 3), (3, 5), (4, 4)] {
        let a = matrix::<T>(rows, cols, 41);
        let mut packed = a.clone();
        let mut coeff = Vec::new();
        compact_factor(
            Op::HouseholderQr,
            &mut packed,
            rows,
            cols,
            &mut coeff,
            &mut Exec::serial(),
        )
        .unwrap();
        let k = rows.min(cols);
        assert_eq!(coeff.len(), k);
        for &c in &coeff {
            assert_eq!(c.to_c64().im, 0.0, "coefficients are real");
        }

        // Q applied to the identity is Q itself (full width).
        let mut q = narrow::<T>(&identity(rows));
        apply_reflectors(
            Op::HouseholderQrQColumns,
            &packed,
            cols,
            &coeff,
            &mut q,
            rows,
            rows,
            k,
            false,
            &mut Exec::serial(),
        )
        .unwrap();
        let q = widen(&q);
        assert_orthonormal_columns(&q, rows, rows, T::TOL);
        let packed_w = widen(&packed);
        let mut r = vec![Complex64::new(0.0, 0.0); rows * cols];
        for col in 0..cols {
            for row in 0..k.min(col + 1) {
                r[row + col * rows] = packed_w[row + col * rows];
            }
        }
        assert_close(
            &matmul(&q, &r, rows, rows, cols),
            &widen(&a),
            T::TOL,
            "Q R from compact state",
        );

        // Qᴴ A recovers R.
        let mut qha = a.clone();
        apply_reflectors(
            Op::HouseholderQrAppend,
            &packed,
            cols,
            &coeff,
            &mut qha,
            rows,
            cols,
            k,
            true,
            &mut Exec::serial(),
        )
        .unwrap();
        assert_close(&widen(&qha), &r, T::TOL, "Qᴴ A");
    }
}
for_each_scalar!(householder, householder_roundtrip);

#[test]
fn householder_rejects_bad_dimensions() {
    let mut data = [1.0_f64; 3];
    assert!(matches!(
        compact_factor(
            Op::HouseholderQr,
            &mut data,
            2,
            2,
            &mut Vec::new(),
            &mut Exec::serial()
        ),
        Err(Error::InvalidArgument { .. })
    ));
    let mut c = [1.0_f64; 4];
    assert!(matches!(
        apply_reflectors(
            Op::HouseholderQrQColumns,
            &[1.0; 4],
            2,
            &[1.0],
            &mut c,
            2,
            2,
            3,
            false,
            &mut Exec::serial()
        ),
        Err(Error::InvalidArgument { .. })
    ));
    // Empty inputs are no-ops.
    let mut coeff = vec![1.0_f64];
    compact_factor(
        Op::HouseholderQr,
        &mut [],
        0,
        3,
        &mut coeff,
        &mut Exec::serial(),
    )
    .unwrap();
    assert!(coeff.is_empty());
}

#[test]
fn rank_revealing_qr_returns_the_identity_for_an_all_zero_item() {
    use tcontract_exec::Exec;
    // Item 0 is zero, item 1 is not: the zero item is not factored, the other is.
    let (m, n) = (3, 4);
    let mut a = vec![0.0_f64; m * n];
    a.extend(matrix::<f64>(m, n, 1));
    let (mut q, mut r, mut perm) = (Vec::new(), Vec::new(), Vec::new());
    tlinalg::qr::rank_revealing_qr(
        Op::RankRevealingQr,
        RawStridedRef::new(&a, &[m, n, 2], &[1, m as isize, (m * n) as isize], 0).unwrap(),
        &mut q,
        &mut r,
        &mut perm,
        &mut Exec::serial(),
    )
    .unwrap();
    let k = m.min(n);
    assert_eq!(&q[..m * k], &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
    assert!(r[..k * n].iter().all(|&v| v == 0.0));
    assert_eq!(&perm[..n], &[0, 1, 2, 3]);
    assert!(r[k * n..].iter().any(|&v| v != 0.0));
}

fn assert_positive_real_diagonal(r: &[Complex64], k: usize) {
    for j in 0..k {
        let diag = r[j + j * k];
        assert_eq!(
            diag.im, 0.0,
            "R[{j},{j}] has non-zero imaginary part: {diag:?}"
        );
        assert!(
            diag.re >= 0.0 && !diag.re.is_sign_negative(),
            "R[{j},{j}] is not real non-negative: {diag:?}"
        );
    }
}

/// Apply the reference MatrixAlgebraKit positive-diagonal gauge post-pass to `(q, r)`.
fn post_gauge(
    q: &[Complex64],
    r: &[Complex64],
    m: usize,
    n: usize,
) -> (Vec<Complex64>, Vec<Complex64>) {
    let k = m.min(n);
    let mut phases = Vec::with_capacity(k);
    for j in 0..k {
        let d = r[j + j * k];
        let norm = d.norm();
        if norm == 0.0 {
            phases.push(Complex64::new(1.0, 0.0));
        } else {
            phases.push(d / norm);
        }
    }
    let mut q_pos = q.to_vec();
    for col in 0..k {
        for row in 0..m {
            q_pos[row + col * m] *= phases[col];
        }
    }
    let mut r_pos = r.to_vec();
    for col in 0..n {
        for row in 0..k {
            r_pos[row + col * k] *= phases[row].conj();
        }
    }
    (q_pos, r_pos)
}

fn qr_positive_shapes<T: TestScalar + FaerScalar>() {
    let mut saw_non_positive_raw_diag = false;
    for (m, n) in [
        (1, 1),
        (4, 4),
        (8, 8),
        (6, 3),
        (9, 4),
        (3, 6),
        (4, 9),
        (0, 0),
        (0, 3),
        (3, 0),
    ] {
        // Negate a deterministic matrix so raw `qr` definitely has negative/complex diagonals.
        let a: Vec<T> = matrix::<T>(m, n, 53)
            .into_iter()
            .map(|v| T::from_c64(-v.to_c64()))
            .collect();
        let k = m.min(n);
        let (storage, strides, offset) = padded(&a, m, n);
        let dims = [m, n];
        let view = RawStridedRef::new(&storage, &dims, &strides, offset).unwrap();

        let (mut q_raw, mut r_raw) = (Vec::new(), Vec::new());
        tlinalg::qr::qr(Op::Qr, view, &mut q_raw, &mut r_raw, &mut Exec::serial()).unwrap();
        let (mut q, mut r) = (Vec::new(), Vec::new());
        tlinalg::qr::qr_positive(Op::Qr, view, &mut q, &mut r, &mut Exec::serial()).unwrap();

        let (q_raw_w, r_raw_w) = (widen(&q_raw), widen(&r_raw));
        for j in 0..k {
            let d = r_raw_w[j + j * k];
            if d.re < 0.0 || d.im != 0.0 {
                saw_non_positive_raw_diag = true;
            }
        }

        let (q_w, r_w) = (widen(&q), widen(&r));
        assert_eq!((q_w.len(), r_w.len()), (m * k, k * n));
        assert_orthonormal_columns(&q_w, m, k, T::TOL);
        assert_upper(&r_w, k, n);
        assert_positive_real_diagonal(&r_w, k);
        assert_close(&matmul(&q_w, &r_w, m, k, n), &widen(&a), T::TOL, "Q R");

        // Must agree with explicit post-pass gauge on raw `qr`.
        let (q_ref, r_ref) = post_gauge(&q_raw_w, &r_raw_w, m, n);
        assert_close(&q_w, &q_ref, T::TOL, "Q_pos vs post-gauged Q");
        assert_close(&r_w, &r_ref, T::TOL, "R_pos vs post-gauged R");
    }
    assert!(
        saw_non_positive_raw_diag,
        "test inputs never produced a non-positive raw diagonal"
    );
}
for_each_scalar!(qr_positive_shapes_suite, qr_positive_shapes);

/// Shapes above faer's one-reflector-at-a-time sizes, so `Q` is formed block by block and each
/// block starts at a different column of the identity (#155). The last block is a partial one.
fn blocked_thin_q<T: TestScalar + FaerScalar>() {
    check_blocked_thin_q::<T>(&mut Exec::serial());
    let team = threadteam::Pool::builder()
        .threads(4)
        .acquire_timeout(std::time::Duration::from_secs(10))
        .build()
        .unwrap()
        .into_team(4);
    // No team on a host that cannot place four threads.
    if let Ok(team) = team {
        let policy = tcontract_exec::BatchPolicy::default();
        check_blocked_thin_q::<T>(&mut Exec::from_token(team.exec(4), None, policy));
    }
}

fn check_blocked_thin_q<T: TestScalar + FaerScalar>(exec: &mut Exec<'_>) {
    let shapes = [(150, 101), (113, 113), (107, 160)];
    check_rrqr::<T>(&shapes, T::TOL * 10.0, exec);
    for (m, n) in shapes {
        let k = m.min(n);
        let a = matrix::<T>(m, n, 211);
        let dims = [m, n];
        let strides = [1isize, m as isize];
        let view = RawStridedRef::new(&a, &dims, &strides, 0).unwrap();
        let tol = T::TOL * 10.0;

        let (mut q, mut r) = (Vec::new(), Vec::new());
        tlinalg::qr::qr(Op::Qr, view, &mut q, &mut r, exec).unwrap();
        let (q, r) = (widen(&q), widen(&r));
        assert_orthonormal_columns(&q, m, k, tol);
        assert_close(&matmul(&q, &r, m, k, n), &widen(&a), tol, "blocked Q R");

        let (mut q_pos, mut r_pos) = (Vec::new(), Vec::new());
        tlinalg::qr::qr_positive(Op::Qr, view, &mut q_pos, &mut r_pos, exec).unwrap();
        let (q_pos, r_pos) = (widen(&q_pos), widen(&r_pos));
        assert_positive_real_diagonal(&r_pos, k);
        let (q_ref, r_ref) = post_gauge(&q, &r, m, n);
        assert_close(&q_pos, &q_ref, tol, "blocked Q_pos");
        assert_close(&r_pos, &r_ref, tol, "blocked R_pos");
    }
}
for_each_scalar!(blocked_thin_q_suite, blocked_thin_q);

fn qr_positive_rank_deficient<T: TestScalar + FaerScalar>() {
    let check = |a: &[T], m: usize, n: usize, label: &str| {
        let k = m.min(n);
        let dims = [m, n];
        let strides = [1isize, m as isize];
        let view = RawStridedRef::new(a, &dims, &strides, 0).unwrap();
        let (mut q, mut r) = (Vec::new(), Vec::new());
        tlinalg::qr::qr_positive(Op::Qr, view, &mut q, &mut r, &mut Exec::serial()).unwrap();
        let (q_w, r_w) = (widen(&q), widen(&r));
        assert_orthonormal_columns(&q_w, m, k, T::TOL);
        assert_upper(&r_w, k, n);
        assert_positive_real_diagonal(&r_w, k);
        assert_close(&matmul(&q_w, &r_w, m, k, n), &widen(a), T::TOL, label);
    };

    // 1. All-zero matrices (square, tall, wide, 1x1).
    for (m, n) in [(1, 1), (4, 4), (6, 3), (3, 6)] {
        check(&vec![T::default(); m * n], m, n, "all-zero");
    }

    // 2. Negative-zero matrix: diagonal must canonicalise to +0.0 and phase to 1.
    let neg_zero = vec![T::from_c64(Complex64::new(-0.0, -0.0)); 4];
    check(&neg_zero, 2, 2, "neg-zero");

    // 3. Explicit zero columns (leading, middle, trailing) so exact R_jj == 0 occurs with
    //    non-zero superdiagonal entries in the same row (exercises `phase(0) = 1`).
    let z = T::default();
    let neg = T::from_c64(Complex64::new(-2.0, -3.0));
    let pos = T::from_c64(Complex64::new(1.5, -2.5));
    // [[0, neg], [0, 0]] (col-major: [0, 0, neg, 0])
    check(&[z, z, neg, z], 2, 2, "zero leading col 2x2");
    // [[neg, 0, pos], [0, 0, neg], [0, 0, 0]]
    check(&[neg, z, z, z, z, z, pos, neg, z], 3, 3, "zero middle col");
    // Wide with leading zero col: 2x4
    check(&[z, z, neg, z, pos, neg, z, pos], 2, 4, "wide zero col");
    // Tall with zero columns: 4x3
    check(
        &[z, z, z, z, neg, pos, z, z, z, z, z, z],
        4,
        3,
        "tall zero cols",
    );

    // 4. General low-rank matrices A = U * V (rank 2) in square, tall, and wide shapes.
    for (m, n) in [(6, 6), (8, 4), (4, 8)] {
        let u = widen(&matrix::<T>(m, 2, 71));
        let v = widen(&matrix::<T>(2, n, 79));
        let low_rank = narrow::<T>(&matmul(&u, &v, m, 2, n));
        check(&low_rank, m, n, &format!("rank-2 {m}x{n}"));
    }

    // 5. 1x1 edge scalars: negative real, pure imaginary, all four quadrants.
    for (re, im) in [
        (-5.0, 0.0),
        (5.0, 0.0),
        (0.0, 4.0),
        (0.0, -4.0),
        (3.0, 4.0),
        (-3.0, 4.0),
        (-3.0, -4.0),
        (3.0, -4.0),
    ] {
        let a = [T::from_c64(Complex64::new(re, im))];
        check(&a, 1, 1, "1x1 scalar");
    }
}
for_each_scalar!(qr_positive_rank_deficient_suite, qr_positive_rank_deficient);

fn qr_positive_batched_and_pooled<T: TestScalar + FaerScalar>() {
    use core::mem::MaybeUninit;
    use tcontract_exec::{BatchPolicy, BatchStrategy};
    use threadteam::Pool;

    let (m, n, batch) = (5, 4, 6);
    let k = m.min(n);
    let items: Vec<Vec<T>> = (0..batch)
        .map(|i| {
            if i == 2 {
                vec![T::default(); m * n]
            } else {
                matrix::<T>(m, n, 100 + i)
            }
        })
        .collect();
    let flat: Vec<T> = items.iter().flatten().copied().collect();
    let dims = [m, n, 2, 3];
    let strides = [1isize, m as isize, (m * n) as isize, (2 * m * n) as isize];
    let view = RawStridedRef::new(&flat, &dims, &strides, 0).unwrap();

    let (mut sq, mut sr) = (Vec::new(), Vec::new());
    tlinalg::qr::qr_positive(Op::Qr, view, &mut sq, &mut sr, &mut Exec::serial()).unwrap();

    let pool = Pool::builder()
        .threads(4)
        .acquire_timeout(std::time::Duration::from_secs(10))
        .build()
        .unwrap();
    let team = pool.into_team(4).expect("4T team");

    for strategy in [BatchStrategy::Outer, BatchStrategy::Inner] {
        let mut exec = Exec::from_token(
            team.exec(4),
            None,
            BatchPolicy {
                strategy,
                ..BatchPolicy::default()
            },
        );
        let ws_len = tlinalg::qr::qr_workspace::<T>(m, n, batch, &exec).unwrap();
        let mut ws = vec![MaybeUninit::<u8>::uninit(); ws_len];
        let (mut pq, mut pr) = (
            vec![T::default(); m * k * batch],
            vec![T::default(); k * n * batch],
        );
        tlinalg::qr::qr_positive_into_init(Op::Qr, view, &mut pq, &mut pr, &mut ws, &mut exec)
            .unwrap();

        for idx in 0..batch {
            let q_item = widen(&pq[idx * m * k..(idx + 1) * m * k]);
            let r_item = widen(&pr[idx * k * n..(idx + 1) * k * n]);
            assert_orthonormal_columns(&q_item, m, k, T::TOL);
            assert_upper(&r_item, k, n);
            assert_positive_real_diagonal(&r_item, k);
            assert_close(
                &matmul(&q_item, &r_item, m, k, n),
                &widen(&items[idx]),
                T::TOL,
                "pooled Q R",
            );
            // Match serial qr_positive.
            assert_close(
                &q_item,
                &widen(&sq[idx * m * k..(idx + 1) * m * k]),
                T::TOL,
                "pooled vs serial Q",
            );
            assert_close(
                &r_item,
                &widen(&sr[idx * k * n..(idx + 1) * k * n]),
                T::TOL,
                "pooled vs serial R",
            );
        }
    }
}
for_each_scalar!(
    qr_positive_batched_and_pooled_suite,
    qr_positive_batched_and_pooled
);

/// Timing probe for issue #130: 2048x2048 at 8 threads comparing `qr`, `qr` + serial post-pass
/// gauge, and `qr_positive` (in-factorization gauge), for `f64` and `Complex64`.
#[test]
#[ignore = "timing probe for issue #130; run with --release -- --ignored --nocapture --test-threads=1"]
fn probe_qr_positive_2048_timing() {
    use core::mem::MaybeUninit;
    use std::hint::black_box;
    use std::time::Instant;
    use tcontract_exec::BatchPolicy;
    use threadteam::Pool;

    fn median_ms(mut samples: Vec<f64>) -> f64 {
        samples.sort_by(|a, b| a.total_cmp(b));
        samples[samples.len() / 2]
    }

    let n = 2048usize;
    let threads = 8usize;
    let rounds = 7usize;
    let host_class = threadteam::HostClass::detect();
    println!("host_class={host_class:?}, shape={n}x{n}, threads={threads}, rounds={rounds}");

    let pool = Pool::builder()
        .threads(threads)
        .acquire_timeout(std::time::Duration::from_secs(10))
        .build()
        .unwrap();
    let team = pool.into_team(threads).expect("8T team");
    let mut exec = Exec::from_token(team.exec(threads), None, BatchPolicy::default());
    let dims = [n, n];
    let strides = [1isize, n as isize];

    // f64
    {
        let a: Vec<f64> = (0..n * n)
            .map(|i| ((i.wrapping_mul(2654435761) % 1000) as f64 / 500.0) - 1.0)
            .collect();
        let view = RawStridedRef::new(&a, &dims, &strides, 0).unwrap();
        let ws_len = tlinalg::qr::qr_workspace::<f64>(n, n, 1, &exec).unwrap();
        let mut ws = vec![MaybeUninit::<u8>::uninit(); ws_len];
        let (mut q, mut r) = (vec![0.0_f64; n * n], vec![0.0_f64; n * n]);

        // Warmup
        tlinalg::qr::qr_into_init(Op::Qr, view, &mut q, &mut r, &mut ws, &mut exec).unwrap();
        tlinalg::qr::qr_positive_into_init(Op::Qr, view, &mut q, &mut r, &mut ws, &mut exec)
            .unwrap();

        let mut qr_raw_ms = Vec::with_capacity(rounds);
        let mut qr_post_ms = Vec::with_capacity(rounds);
        let mut post_only_ms = Vec::with_capacity(rounds);
        let mut qr_pos_ms = Vec::with_capacity(rounds);

        for _ in 0..rounds {
            let t0 = Instant::now();
            tlinalg::qr::qr_into_init(Op::Qr, view, &mut q, &mut r, &mut ws, &mut exec).unwrap();
            let t1 = Instant::now();
            // Serial post-pass gauge (what downstream callers perform today).
            let mut signs = vec![1.0_f64; n];
            for j in 0..n {
                let d = r[j + j * n];
                if d < 0.0 {
                    signs[j] = -1.0;
                }
            }
            for col in 0..n {
                let s = signs[col];
                if s < 0.0 {
                    let q_col = &mut q[col * n..(col + 1) * n];
                    for v in q_col.iter_mut() {
                        *v = -*v;
                    }
                }
                let r_col = &mut r[col * n..col * n + col + 1];
                for row in 0..=col {
                    r_col[row] *= signs[row];
                }
            }
            let t2 = Instant::now();
            black_box((&q, &r));
            qr_raw_ms.push((t1 - t0).as_secs_f64() * 1e3);
            post_only_ms.push((t2 - t1).as_secs_f64() * 1e3);
            qr_post_ms.push((t2 - t0).as_secs_f64() * 1e3);

            let t3 = Instant::now();
            tlinalg::qr::qr_positive_into_init(Op::Qr, view, &mut q, &mut r, &mut ws, &mut exec)
                .unwrap();
            let t4 = Instant::now();
            black_box((&q, &r));
            qr_pos_ms.push((t4 - t3).as_secs_f64() * 1e3);
        }
        println!(
            "f64 2048x2048 ({threads}T, _into_init): qr={:.2} ms, post_gauge={:.2} ms, qr+post={:.2} ms, qr_positive={:.2} ms (delta vs qr: {:+.2} ms)",
            median_ms(qr_raw_ms.clone()),
            median_ms(post_only_ms),
            median_ms(qr_post_ms),
            median_ms(qr_pos_ms.clone()),
            median_ms(qr_pos_ms) - median_ms(qr_raw_ms),
        );
    }

    // Complex64
    {
        let a: Vec<Complex64> = (0..n * n)
            .map(|i| {
                let re = ((i.wrapping_mul(2654435761) % 1000) as f64 / 500.0) - 1.0;
                let im = ((i.wrapping_mul(1597334677) % 1000) as f64 / 500.0) - 1.0;
                Complex64::new(re, im)
            })
            .collect();
        let view = RawStridedRef::new(&a, &dims, &strides, 0).unwrap();
        let ws_len = tlinalg::qr::qr_workspace::<Complex64>(n, n, 1, &exec).unwrap();
        let mut ws = vec![MaybeUninit::<u8>::uninit(); ws_len];
        let (mut q, mut r) = (
            vec![Complex64::new(0.0, 0.0); n * n],
            vec![Complex64::new(0.0, 0.0); n * n],
        );

        // Warmup
        tlinalg::qr::qr_into_init(Op::Qr, view, &mut q, &mut r, &mut ws, &mut exec).unwrap();
        tlinalg::qr::qr_positive_into_init(Op::Qr, view, &mut q, &mut r, &mut ws, &mut exec)
            .unwrap();

        let mut qr_raw_ms = Vec::with_capacity(rounds);
        let mut qr_post_ms = Vec::with_capacity(rounds);
        let mut post_only_ms = Vec::with_capacity(rounds);
        let mut qr_pos_ms = Vec::with_capacity(rounds);

        for _ in 0..rounds {
            let t0 = Instant::now();
            tlinalg::qr::qr_into_init(Op::Qr, view, &mut q, &mut r, &mut ws, &mut exec).unwrap();
            let t1 = Instant::now();
            let mut phases = vec![Complex64::new(1.0, 0.0); n];
            let mut conj_phases = vec![Complex64::new(1.0, 0.0); n];
            for j in 0..n {
                let d = r[j + j * n];
                let norm = d.norm();
                if norm > 0.0 {
                    let p = d / norm;
                    phases[j] = p;
                    conj_phases[j] = p.conj();
                }
            }
            for col in 0..n {
                let p = phases[col];
                let q_col = &mut q[col * n..(col + 1) * n];
                for v in q_col.iter_mut() {
                    *v *= p;
                }
                let r_col = &mut r[col * n..col * n + col + 1];
                for row in 0..=col {
                    r_col[row] *= conj_phases[row];
                }
            }
            let t2 = Instant::now();
            black_box((&q, &r));
            qr_raw_ms.push((t1 - t0).as_secs_f64() * 1e3);
            post_only_ms.push((t2 - t1).as_secs_f64() * 1e3);
            qr_post_ms.push((t2 - t0).as_secs_f64() * 1e3);

            let t3 = Instant::now();
            tlinalg::qr::qr_positive_into_init(Op::Qr, view, &mut q, &mut r, &mut ws, &mut exec)
                .unwrap();
            let t4 = Instant::now();
            black_box((&q, &r));
            qr_pos_ms.push((t4 - t3).as_secs_f64() * 1e3);
        }
        println!(
            "c64 2048x2048 ({threads}T, _into_init): qr={:.2} ms, post_gauge={:.2} ms, qr+post={:.2} ms, qr_positive={:.2} ms (delta vs qr: {:+.2} ms)",
            median_ms(qr_raw_ms.clone()),
            median_ms(post_only_ms),
            median_ms(qr_post_ms),
            median_ms(qr_pos_ms.clone()),
            median_ms(qr_pos_ms) - median_ms(qr_raw_ms),
        );
    }
}
