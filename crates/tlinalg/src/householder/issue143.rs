//! Branch-only #143 experiment. Run through benchmarks/issue143/run.py, not ordinary tests.
use super::*;
use std::cell::Cell;
use std::io::{BufWriter, Write};
use std::time::{Duration, Instant};
use tlinalg_testkit::{matrix, Complex64, TestScalar};

thread_local! {
    static RECURSE: Cell<bool> = const { Cell::new(false) };
    static MEASURE: Cell<bool> = const { Cell::new(false) };
    static PANEL: Cell<(Duration, usize, usize)> = const { Cell::new((Duration::ZERO, 0, 0)) };
}

pub(super) fn active() -> bool {
    RECURSE.get() || MEASURE.get()
}

fn recursive<T: FaerScalar>(
    qr: &mut MatMut<'_, T::Entity>,
    factor: &mut MatMut<'_, T::Entity>,
    mem: &mut [MaybeUninit<u8>],
    start: usize,
    coeff: &mut impl Push<T>,
    mut par: faer::Par<'_>,
) {
    let bs = factor.nrows();
    if bs <= 4 {
        compact_factor_panel::<T>(qr, factor, mem, start, bs, coeff, par);
        return;
    }
    let mid = bs / 2;
    let (mut left, _) = factor.rb_mut().split_at_col_mut(mid);
    let mut left = left.rb_mut().subrows_mut(0, mid);
    recursive::<T>(qr, &mut left, mem, start, coeff, par.reborrow());
    // Preserve the original tau diagonal for the outer upgrade, independent of colmat's internals.
    let mut buf: [T::Entity; (COMPACT_BLOCK_SIZE_CAP / 2).pow(2)] =
        core::array::from_fn(|_| <T::Entity as faer::traits::ComplexField>::zero_impl());
    let mut wy = MatMut::from_column_major_slice_mut(&mut buf[..mid * mid], mid, mid);
    for j in 0..mid {
        wy[(j, j)] = left[(j, j)];
    }
    compact_apply_panel(qr, wy, mem, start, start + bs, par.reborrow());
    let mut right = factor
        .rb_mut()
        .subrows_mut(mid, bs - mid)
        .subcols_mut(mid, bs - mid);
    recursive::<T>(qr, &mut right, mem, start + mid, coeff, par);
}

pub(super) fn panel<T: FaerScalar>(
    qr: &mut MatMut<'_, T::Entity>,
    factor: &mut MatMut<'_, T::Entity>,
    mem: &mut [MaybeUninit<u8>],
    start: usize,
    coeff: &mut impl Push<T>,
    par: faer::Par<'_>,
) {
    let timer = MEASURE.get().then(|| (Instant::now(), par.degree()));
    if RECURSE.get() {
        recursive::<T>(qr, factor, mem, start, coeff, par);
    } else {
        compact_factor_panel::<T>(qr, factor, mem, start, factor.nrows(), coeff, par);
    }
    if let Some((timer, degree)) = timer {
        let (sum, count, old_degree) = PANEL.get();
        assert!(count == 0 || old_degree == degree);
        PANEL.set((sum + timer.elapsed(), count + 1, degree));
    }
}

fn bits<T: TestScalar>(x: T) -> [u64; 2] {
    let x = x.to_c64();
    [x.re.to_bits(), x.im.to_bits()]
}

fn check<T: TestScalar + FaerScalar>(
    a: &[T],
    packed: &[T],
    coeff: &[T],
    m: usize,
    n: usize,
) -> (f64, f64) {
    let mut q = vec![T::default(); m * n];
    for j in 0..n {
        q[j * m + j] = T::from_c64(1.0.into());
    }
    apply_reflectors(
        Op::HouseholderQrQColumns,
        ReflectorShape {
            rows: m,
            a_cols: n,
            cols: n,
            k: n,
        },
        1,
        packed,
        coeff,
        &mut q,
        false,
        &mut Exec::serial(),
    )
    .unwrap();
    let a = faer::Mat::from_fn(m, n, |i, j| a[i + j * m].to_c64());
    let q = faer::Mat::from_fn(m, n, |i, j| q[i + j * m].to_c64());
    let r = faer::Mat::from_fn(n, n, |i, j| {
        if i <= j {
            packed[i + j * m].to_c64()
        } else {
            Complex64::default()
        }
    });
    let mut residual = faer::Mat::zeros(m, n);
    let mut gram = faer::Mat::zeros(n, n);
    use faer::linalg::matmul::matmul;
    matmul(
        residual.as_mut(),
        faer::Accum::Replace,
        q.as_ref(),
        r.as_ref(),
        1.0.into(),
        faer::Par::Seq,
    );
    matmul(
        gram.as_mut(),
        faer::Accum::Replace,
        q.adjoint(),
        q.as_ref(),
        1.0.into(),
        faer::Par::Seq,
    );
    let diff = faer::Mat::from_fn(m, n, |i, j| residual[(i, j)] - a[(i, j)]);
    for j in 0..n {
        gram[(j, j)].re -= 1.0;
    }
    let residual = diff.norm_l2() / a.norm_l2();
    let orthogonality = gram.norm_l2();
    assert!(
        residual <= T::TOL && orthogonality <= T::TOL,
        "{residual:e} {orthogonality:e}"
    );
    (residual, orthogonality)
}

fn cell<T: TestScalar + FaerScalar>(m: usize, threads: usize, repeats: usize) {
    let n = 256;
    let pool = threadteam::Pool::builder()
        .threads(threads)
        .build()
        .unwrap();
    let team = pool.into_team(threads).unwrap();
    let mut exec = Exec::from_token(
        team.exec(threads),
        None,
        tcontract_exec::BatchPolicy::default(),
    );
    let a = matrix::<T>(m, n, 143);
    let mut data = a.clone();
    let mut coeff = Vec::with_capacity(n);
    let mut reference = Vec::new();
    for pass in [false, true] {
        MEASURE.set(pass);
        for rep in 0..=repeats {
            data.copy_from_slice(&a);
            PANEL.set((Duration::ZERO, 0, 0));
            let now = Instant::now();
            compact_factor(Op::HouseholderQr, m, n, 1, &mut data, &mut coeff, &mut exec).unwrap();
            let whole = now.elapsed();
            let (panel, count, degree) = PANEL.get();
            let output = data.iter().chain(&coeff).copied().map(bits);
            if reference.is_empty() {
                reference.extend(output);
            } else {
                assert!(
                    reference.iter().copied().eq(output),
                    "packed state/coeff bits changed within cell"
                );
            }
            if pass {
                assert_eq!(count, n.div_ceil(compact_block_size::<T::Entity>(m, n)));
            }
            if rep != 0 {
                let nanos = if pass { panel } else { whole }.as_nanos();
                println!(
                    "sample,{},{rep},{nanos},{degree}",
                    if pass { "panel" } else { "whole" }
                );
            }
        }
    }
    let (residual, orthogonality) = check(&a, &data, &coeff, m, n);
    println!("accuracy,{residual:.17e},{orthogonality:.17e}");
    let mut f =
        BufWriter::new(std::fs::File::create(std::env::var_os("HH143_BITS").unwrap()).unwrap());
    for pair in reference {
        for word in pair {
            f.write_all(&word.to_le_bytes()).unwrap();
        }
    }
    f.flush().unwrap();
}

#[test]
#[ignore = "benchmark for issue #143"]
fn benchmark() {
    let var = |k| std::env::var(k).unwrap();
    RECURSE.set(var("HH143_APPROACH") == "recursive");
    let m = var("HH143_ROWS").parse().unwrap();
    let threads = var("HH143_THREADS").parse().unwrap();
    let repeats = var("HH143_REPEATS").parse().unwrap();
    match var("HH143_TYPE").as_str() {
        "f64" => cell::<f64>(m, threads, repeats),
        "c64" => cell::<Complex64>(m, threads, repeats),
        _ => panic!("unsupported dtype"),
    }
}
