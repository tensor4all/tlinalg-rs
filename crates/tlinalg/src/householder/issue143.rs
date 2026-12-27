//! Branch-only #143 Householder panel benchmark driver.
//!
//! Run through `cargo test --release -p tlinalg --lib householder::issue143::benchmark -- --ignored
//! --exact --nocapture --test-threads=1`; `HH143_APPROACH` selects `control` (default),
//! `blocked`, `recursive`, or `coarse` (the control tlinalg panel with the patched colmat build).
//! The test prints per-repeat `sample` rows for the panel and the whole call, `accuracy`, and
//! `summary` rows in nanoseconds. It is not a normal test.
use super::*;
use std::cell::Cell;
use std::io::{BufWriter, Write};
use std::time::{Duration, Instant};
use tlinalg_testkit::{matrix, Complex64, TestScalar};

thread_local! {
    static MEASURE: Cell<bool> = const { Cell::new(false) };
    static PANEL: Cell<(Duration, usize, usize)> = const { Cell::new((Duration::ZERO, 0, 0)) };
}

pub(super) fn timed_panel<T: FaerScalar>(
    qr: &mut MatMut<'_, T::Entity>,
    factor: &mut MatMut<'_, T::Entity>,
    mem: &mut [MaybeUninit<u8>],
    start: usize,
    bs: usize,
    coeff: &mut impl Push<T>,
    par: faer::Par<'_>,
) {
    let degree = par.degree();
    let timer = MEASURE.get().then(|| (Instant::now(), degree));
    compact_factor_panel_selected::<T>(qr, factor, mem, start, bs, coeff, par);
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

fn median(samples: &[u128]) -> u128 {
    let mut sorted = samples.to_vec();
    sorted.sort_unstable();
    sorted[sorted.len() / 2]
}

fn summary(label: &str, samples: &[u128], threads: usize, degree: usize, blocks: Option<usize>) {
    let med = median(samples);
    let min = *samples.iter().min().unwrap();
    let max = *samples.iter().max().unwrap();
    match blocks {
        Some(blocks) => println!(
            "summary,{label},{threads},{degree},{blocks},{med},{min},{max},{:.3}",
            med as f64 / blocks as f64
        ),
        None => println!("summary,{label},{threads},{degree},0,{med},{min},{max},0"),
    }
}

fn cell<T: TestScalar + FaerScalar>(m: usize, n: usize, threads: usize, repeats: usize) {
    let pool = threadteam::Pool::builder()
        .threads(threads)
        .acquire_timeout(Duration::from_secs(10))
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
    let mut whole_samples = Vec::new();
    let mut panel_samples = Vec::new();
    let mut panel_blocks = 0usize;
    let mut degree = 0usize;
    for pass in [false, true] {
        MEASURE.set(pass);
        for rep in 0..=repeats {
            data.copy_from_slice(&a);
            PANEL.set((Duration::ZERO, 0, 0));
            let now = Instant::now();
            compact_factor(Op::HouseholderQr, m, n, 1, &mut data, &mut coeff, &mut exec).unwrap();
            let whole = now.elapsed();
            let (panel, count, observed_degree) = PANEL.get();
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
                panel_blocks = count;
                degree = observed_degree;
                assert_eq!(count, n.div_ceil(compact_block_size::<T::Entity>(m, n)));
            } else if rep > 0 {
                degree = observed_degree;
            }
            if rep != 0 {
                if pass {
                    let nanos = panel.as_nanos();
                    panel_samples.push(nanos);
                    println!("sample,panel,{rep},{nanos},{observed_degree}");
                } else {
                    let nanos = whole.as_nanos();
                    whole_samples.push(nanos);
                    println!("sample,whole,{rep},{nanos},{observed_degree}");
                }
            }
        }
    }
    let (residual, orthogonality) = check(&a, &data, &coeff, m, n);
    println!("accuracy,{residual:.17e},{orthogonality:.17e}");
    summary("whole", &whole_samples, threads, degree, None);
    summary("panel", &panel_samples, threads, degree, Some(panel_blocks));
    if let Some(path) = std::env::var_os("HH143_BITS") {
        let mut f = BufWriter::new(std::fs::File::create(path).unwrap());
        for pair in reference {
            for word in pair {
                f.write_all(&word.to_le_bytes()).unwrap();
            }
        }
        f.flush().unwrap();
    }
}

#[test]
#[ignore = "benchmark for issue #143"]
fn benchmark() {
    let var = |k: &str| std::env::var(k).unwrap();
    let approach = std::env::var("HH143_APPROACH").unwrap_or_else(|_| "control".into());
    let selected = match approach.as_str() {
        "control" | "coarse" => PanelApproach::Control,
        "blocked" => PanelApproach::Blocked,
        "recursive" => PanelApproach::Recursive,
        "region" => PanelApproach::Region,
        "rows" => PanelApproach::Rows,
        _ => panic!("HH143_APPROACH must be control, blocked, recursive, region, rows or coarse"),
    };
    set_panel_approach(selected);
    let m: usize = var("HH143_ROWS").parse().unwrap();
    let n: usize = std::env::var("HH143_COLS")
        .unwrap_or_else(|_| "256".into())
        .parse()
        .unwrap();
    let threads: usize = var("HH143_THREADS").parse().unwrap();
    let repeats: usize = std::env::var("HH143_REPEATS")
        .unwrap_or_else(|_| "5".into())
        .parse()
        .unwrap();
    match var("HH143_TYPE").as_str() {
        "f64" => cell::<f64>(m, n, threads, repeats),
        "c64" => cell::<Complex64>(m, n, threads, repeats),
        _ => panic!("unsupported dtype"),
    }
}
