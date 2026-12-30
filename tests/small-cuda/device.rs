//! Exercise the public batched API against a sibling t4a-cuda-kernels checkout.
//! The test owns the CUDA context, stream, upload and completion.
use cudarc::driver::sys::{
    CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
    CUfunction_attribute_enum::{
        CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,
    },
};
use cudarc::{
    driver::{CudaContext, LaunchConfig, PushKernelArg},
    nvrtc::{compile_ptx_with_opts, CompileOptions},
};
use num_complex::Complex64 as C;
use t4a_cuda_kernels::{small_qr, DType};
use tlinalg_gpu::small::*;

fn check(job: Job, lq: bool, input: &[C], q: &[C], r: &[C], tol: f64) {
    // View the LQ result and input through ordinary transposes.
    let (m, n) = if lq {
        (job.cols, job.rows)
    } else {
        (job.rows, job.cols)
    };
    let k = m.min(n);
    let scale = input[job.src..job.src + m * n]
        .iter()
        .map(|v| v.norm())
        .fold(0., f64::max);
    let at = |a: &[C], offset, rows, cols, i, j| {
        a[offset + if lq { j + i * cols } else { i + j * rows }]
    };
    let qij = |i, j| at(q, job.q, m, k, i, j);
    let rij = |i, j| at(r, job.triangular, k, n, i, j);
    for j in 0..n {
        for i in 0..m {
            let x = (0..k).map(|p| qij(i, p) * rij(p, j)).sum::<C>();
            assert!(
                (x - at(input, job.src, m, n, i, j)).norm() <= tol * scale,
                "reconstruction {job:?} {lq}"
            );
        }
        for i in j + 1..k {
            assert_eq!(rij(i, j), C::ZERO);
        }
    }
    for j in 0..k {
        assert!(rij(j, j).re >= 0. && rij(j, j).im == 0.);
        for i in 0..k {
            let dot = (0..m).map(|p| qij(p, i).conj() * qij(p, j)).sum::<C>();
            assert!(
                (dot - f64::from(i == j)).norm() <= tol,
                "orthogonality {job:?} {lq}"
            );
        }
    }
}

#[test]
fn heterogeneous_batches() {
    let ctx = CudaContext::new(0).unwrap();
    let stream = ctx.new_stream().unwrap();
    let ptx = compile_ptx_with_opts(
        small_qr::SOURCE,
        CompileOptions {
            options: small_qr::OPTIONS.map(String::from).into(),
            ..Default::default()
        },
    )
    .unwrap();
    let module = ctx.load_module(ptx).unwrap();
    for (scalar, dtype) in [
        (Scalar::F32, DType::F32),
        (Scalar::F64, DType::F64),
        (Scalar::C32, DType::C32),
        (Scalar::C64, DType::C64),
    ] {
        let kernel = module
            .load_function(small_qr::symbol(dtype).unwrap())
            .unwrap();
        let complex = matches!(scalar, Scalar::C32 | Scalar::C64);
        let double = matches!(scalar, Scalar::C64 | Scalar::F64);
        let limit = ctx
            .attribute(CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)
            .unwrap()
            - kernel
                .get_attribute(CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES)
                .unwrap();
        kernel
            .set_attribute(CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, limit)
            .unwrap();
        let width = (if double { 8 } else { 4 }) * (if complex { 2 } else { 1 });
        let longest = (limit as usize - 256) / width - 2;
        let mut input = Vec::new();
        let mut jobs = Vec::new();
        for (rows, cols) in [
            (7, 3),
            (5, 5),
            (3, 8),
            (1, 1),
            (1, 6),
            (9, 1),
            (300, 2),
            (4, 4),
            (6, 3),
            (2, 5),
            (8, 3),
            (longest, 1),
        ] {
            input.push(C::ZERO);
            let src = input.len();
            jobs.push(Job {
                rows,
                cols,
                src,
                q: src + 1,
                triangular: src + 2,
            });
            for i in 0..rows * cols {
                let t = if rows == 6 {
                    (i % rows) as f64
                } else {
                    i as f64
                };
                let scale = match rows {
                    2 if double => 1e-300,
                    2 => 1e-30,
                    8 if double => 1e300,
                    8 => 1e30,
                    _ => 1.,
                };
                input.push(
                    scale
                        * if rows == 4 {
                            C::ZERO
                        } else {
                            C::new(
                                (t * t + 1.).sin(),
                                if complex { (t * 1.7).cos() } else { 0. },
                            )
                        },
                );
            }
            input.extend([C::ZERO; 3]);
        }
        let alloc = |id| Allocation {
            id,
            elements: input.len(),
        };
        let buffers = Buffers {
            src: alloc(1),
            q: alloc(2),
            triangular: alloc(3),
        };
        let mut raw = Vec::new();
        for v in &input {
            for x in [v.re, v.im].into_iter().take(if complex { 2 } else { 1 }) {
                if double {
                    raw.extend(x.to_ne_bytes())
                } else {
                    raw.extend((x as f32).to_ne_bytes())
                }
            }
        }
        let src = stream.clone_htod(&raw).unwrap();
        let decode = |bytes: &[u8]| {
            let values = bytes
                .chunks_exact(if double { 8 } else { 4 })
                .map(|x| {
                    if double {
                        f64::from_ne_bytes(x.try_into().unwrap())
                    } else {
                        f32::from_ne_bytes(x.try_into().unwrap()) as f64
                    }
                })
                .collect::<Vec<_>>();
            values
                .chunks_exact(if complex { 2 } else { 1 })
                .map(|v| C::new(v[0], v.get(1).copied().unwrap_or_default()))
                .collect::<Vec<_>>()
        };
        for lq in [false, true] {
            let mut previous = None;
            for _ in 0..2 {
                let mut result = None;
                let enqueue = |plan: Launch| {
                    assert_eq!(plan.shared_bytes, limit as u32);
                    let table = stream.clone_htod(plan.words())?;
                    let mut q = stream.alloc_zeros::<u8>(raw.len())?;
                    let mut r = stream.alloc_zeros::<u8>(raw.len())?;
                    let mut args = stream.launch_builder(&kernel);
                    args.arg(&src).arg(&mut q).arg(&mut r).arg(&table);
                    // SAFETY: distinct allocations outlive the stream work. The provider
                    // checked every offset and computed the maximum shared size.
                    unsafe {
                        args.launch(LaunchConfig {
                            grid_dim: (plan.blocks, 1, 1),
                            block_dim: (small_qr::THREADS, 1, 1),
                            shared_mem_bytes: plan.shared_bytes,
                        })
                    }?;
                    result = Some((stream.clone_dtoh(&q)?, stream.clone_dtoh(&r)?));
                    stream.synchronize()
                };
                if lq {
                    lq_batched(&jobs, scalar, limit as u32, buffers, enqueue)
                } else {
                    qr_batched(&jobs, scalar, limit as u32, buffers, enqueue)
                }
                .unwrap();
                let pair = result.unwrap();
                if let Some(before) = previous {
                    assert_eq!(before, pair);
                }
                let (q, r) = (decode(&pair.0), decode(&pair.1));
                for &job in &jobs {
                    check(job, lq, &input, &q, &r, if double { 1e-12 } else { 1e-4 });
                    assert_eq!(q[job.q - 1], C::ZERO);
                    assert_eq!(r[job.triangular - 1], C::ZERO);
                }
                previous = Some(pair);
                jobs.reverse();
            }
        }
    }
}
