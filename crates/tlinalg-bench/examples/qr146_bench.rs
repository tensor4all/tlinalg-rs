//! cargo run --release -p tlinalg-bench --example qr146_bench -- <1|8>
use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::qr::no_pivoting::{factor::*, reconstruct::*};
use faer::{Mat, MatMut, MatRef, Par, ParShape};
use std::time::Instant;
use tlinalg::householder::{ReflectorShape, apply_reflectors, compact_factor};
use tcontract_exec::Exec;
use tlinalg::{FaerScalar, Op};
use tlinalg_bench::Env;
use tlinalg_testkit::{TestScalar, matrix, widen};

fn residual<T: TestScalar>(got: &[T], a: &[T]) -> f64 {
    let a = widen(a);
    let err = widen(got).iter().zip(&a).map(|(x, y)| (x-y).norm_sqr()).sum::<f64>();
    let rel = (err / a.iter().map(|x| x.norm_sqr()).sum::<f64>()).sqrt();
    assert!(rel < 1e-12, "relative QR residual: {rel}");
    rel
}

fn samples<T: Copy>(a: &[T], mut factor: impl FnMut(&mut [T]) -> f64) -> [f64; 9] {
    let mut data = a.to_vec();
    factor(&mut data); // warm-up
    std::array::from_fn(|_| {
        data.copy_from_slice(a);
        let ms = factor(&mut data);
        std::hint::black_box(&data);
        ms
    })
}

fn case<T: FaerScalar + TestScalar>(dtype: &str, threads: usize, n: usize, aspect: usize, env: &Env) {
    let m = n * aspect;
    let a = matrix::<T>(m, n, 146);
    let mut data = a.clone();
    let mut coeff = Vec::new();
    let mut exec = if threads == 1 { Exec::serial() } else { env.par() };
    let mut compact = |data: &mut [T], coeff: &mut Vec<T>| {
        compact_factor(Op::HouseholderQr, m, n, 1, data, coeff, &mut exec).unwrap();
    };
    compact(&mut data, &mut coeff);
    let mut out = data.clone();
    for j in 0..n { out[j*m+j+1..(j+1)*m].fill(T::default()); }
    let shape = ReflectorShape { rows: m, a_cols: n, cols: n, k: n };
    apply_reflectors(Op::HouseholderQrQColumns, shape, 1, &data, &coeff, &mut out, false, &mut Exec::serial()).unwrap();
    let compact_err = residual(&out, &a);

    let mut col_exec = env.par();
    let mut token = col_exec.token();
    let b = recommended_block_size_with_degree::<T::Entity>(m, n, threads);
    let params = Default::default();
    let mut workspace = MemBuffer::new(qr_in_place_scratch::<T::Entity>(m,n,b,ParShape::Seq,params));
    let mut col_coeff = Mat::<T::Entity>::zeros(b,n);
    let mut col = |data: &mut [T], col_coeff: &mut Mat<T::Entity>| {
        let mut run = |par: Par<'_>| {
            assert_eq!(par.degree(), threads);
            let start = Instant::now();
            qr_in_place(MatMut::from_column_major_slice_mut(T::entity_slice_mut(data),m,n),col_coeff.as_mut(),par,MemStack::new(&mut workspace),params);
            start.elapsed().as_secs_f64() * 1000.0
        };
        if threads == 1 { run(Par::Seq) } else { token.team(|team| run(Par::Team(team))).unwrap() }
    };
    data.copy_from_slice(&a);
    col(&mut data, &mut col_coeff);
        let packed = MatRef::from_column_major_slice(T::entity_slice(&data),m,n);
        let mut scratch = MemBuffer::new(reconstruct_scratch::<T::Entity>(m,n,b,ParShape::Seq));
        reconstruct(MatMut::from_column_major_slice_mut(T::entity_slice_mut(&mut out),m,n),packed,col_coeff.as_ref(),packed.subrows(0,n),Par::Seq,MemStack::new(&mut scratch));
        let col_err = residual(&out, &a);
    let c = samples(&a, |x| {
        let start = Instant::now();
        compact(x, &mut coeff);
        start.elapsed().as_secs_f64() * 1000.0
    });
    let q = samples(&a, |x| col(x, &mut col_coeff));
    println!("{dtype} {threads} {n} {aspect} {compact_err:e} {col_err:e} {c:?} {q:?}");
}

fn main() {
    let threads = std::env::args().nth(1).unwrap().parse().unwrap();
    assert!(matches!(threads, 1 | 8));
    let env = Env::with_threads(std::num::NonZeroUsize::new(threads).unwrap());
    println!("dtype threads n m/n compact_relerr colmat_relerr compact_ms_samples colmat_ms_samples");
    for n in [64, 128, 256] {
        for aspect in [2, 4, 8] {
            case::<f64>("f64", threads, n, aspect, &env);
            case::<num_complex::Complex64>("c64", threads, n, aspect, &env);
        }
    }
}
