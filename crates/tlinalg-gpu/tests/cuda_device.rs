//! Run with --ignored on an NVIDIA device. Set TLINALG_REQUIRE_CUDA=1 to require CUDA.
#![cfg(feature = "cuda")]

use num_complex::{Complex32, Complex64};
use std::ffi::c_void;
use std::path::PathBuf;
use tlinalg_gpu::vendor::cuda::cusolver::{CudaDataType, CusolverDnHandle, CusolverEigMode};
use tlinalg_gpu::Error;

struct Cuda {
    _lib: libloading::Library,
    malloc: unsafe extern "C" fn(*mut *mut c_void, usize) -> i32,
    free: unsafe extern "C" fn(*mut c_void) -> i32,
    memcpy: unsafe extern "C" fn(*mut c_void, *const c_void, usize, i32) -> i32,
    sync: unsafe extern "C" fn() -> i32,
}

impl Cuda {
    fn open() -> Self {
        let explicit =
            std::env::var_os("CUDA_PATH").map(|p| PathBuf::from(p).join("lib64/libcudart.so"));
        let paths = [
            "libcudart.so.13",
            "libcudart.so.12",
            "libcudart.so.11",
            "libcudart.so",
            "/usr/local/cuda/lib64/libcudart.so",
        ];
        let mut errors = Vec::new();
        for path in explicit.into_iter().chain(paths.map(PathBuf::from)) {
            // SAFETY: these are CUDA runtime library paths and the signatures match its C ABI.
            unsafe {
                match libloading::Library::new(&path) {
                    Ok(lib) => {
                        return Self {
                            malloc: *lib.get(b"cudaMalloc\0").unwrap(),
                            free: *lib.get(b"cudaFree\0").unwrap(),
                            memcpy: *lib.get(b"cudaMemcpy\0").unwrap(),
                            sync: *lib.get(b"cudaDeviceSynchronize\0").unwrap(),
                            _lib: lib,
                        }
                    }
                    Err(e) => errors.push(format!("{}: {e}", path.display())),
                }
            }
        }
        panic!("cannot load CUDA runtime: {errors:?}");
    }

    fn upload<T: Copy>(&self, host: &[T]) -> DeviceBuffer<'_, T> {
        let bytes = std::mem::size_of_val(host);
        let mut ptr = std::ptr::null_mut();
        // SAFETY: ptr is a writable allocation slot. Register ownership before copying.
        unsafe {
            assert_eq!(
                (self.malloc)(&mut ptr, bytes),
                0,
                "cudaMalloc {bytes} bytes"
            )
        };
        let buffer = DeviceBuffer {
            cuda: self,
            ptr: ptr.cast(),
            len: host.len(),
        };
        // SAFETY: both allocations cover bytes. CUDA memcpy kind 1 is host to device.
        unsafe {
            assert_eq!(
                (self.memcpy)(ptr, host.as_ptr().cast(), bytes, 1),
                0,
                "upload"
            )
        };
        buffer
    }
}

struct DeviceBuffer<'a, T> {
    cuda: &'a Cuda,
    ptr: *mut T,
    len: usize,
}

impl<T: Default + Copy> DeviceBuffer<'_, T> {
    fn download(&self) -> Vec<T> {
        let mut host = vec![T::default(); self.len];
        // SAFETY: the synchronized device allocation contains len scalars of T.
        // CUDA memcpy kind 2 copies from device to host.
        unsafe {
            assert_eq!(
                (self.cuda.memcpy)(
                    host.as_mut_ptr().cast(),
                    self.ptr.cast(),
                    std::mem::size_of_val(host.as_slice()),
                    2
                ),
                0,
                "download"
            );
        }
        host
    }
}

impl<T> Drop for DeviceBuffer<'_, T> {
    fn drop(&mut self) {
        // SAFETY: this buffer is the sole owner of the cudaMalloc allocation.
        let status = unsafe { (self.cuda.free)(self.ptr.cast()) };
        if !std::thread::panicking() {
            assert_eq!(status, 0, "cudaFree");
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct Case {
    m: usize,
    n: usize,
    batch: usize,
    rank_two: bool,
}

impl Case {
    fn input(self) -> Vec<Complex64> {
        let Self {
            m,
            n,
            batch,
            rank_two,
        } = self;
        (0..m * n * batch)
            .map(|idx| {
                let (i, j, b) = (idx % m, idx / m % n, idx / (m * n));
                if rank_two {
                    // Sum of two independent outer products. Dyadic entries preserve
                    // exact rank two in both precisions, including the real projection.
                    let x = Complex64::new([1., 2., -1., 0.][i], [1., 0., 2., -1.][i]);
                    let y = Complex64::new([0., -1., 1., 1.][i], [2., 1., 0., 1.][i]);
                    let p = [1., -1., 2., 1.][j] * (b + 1) as f64;
                    let q = [2., 1., 1., -1.][j];
                    return (x * p + y * q) / 8.;
                }
                let diag = if i == j { (i + b + 2) as f64 } else { 0. };
                let re = ((3 * i + 5 * j + 2 * b) % 11) as f64 - 5.;
                let im = ((7 * i + 2 * j + 3 * b) % 13) as f64 - 6.;
                Complex64::new(diag + re / 16., im / 16.)
            })
            .collect()
    }
}

// Matrix infinity norm, with a finite check before taking the largest row sum.
fn norm_inf(m: usize, n: usize, entry: impl Fn(usize, usize) -> Complex64) -> f64 {
    (0..m)
        .map(|i| {
            let row = (0..n).map(|j| entry(i, j).norm()).sum::<f64>();
            assert!(row.is_finite(), "non-finite row {i} in {m}x{n}: {row}");
            row
        })
        .reduce(f64::max)
        .unwrap()
}

fn orthogonality(q: &[Complex64], n: usize) -> f64 {
    norm_inf(n, n, |i, j| {
        let dot = (0..n)
            .map(|k| q[k + i * n].conj() * q[k + j * n])
            .sum::<Complex64>();
        dot - if i == j { 1. } else { 0. }
    })
}

struct Svd {
    s: Vec<f64>,
    u: Vec<Complex64>,
    v: Vec<Complex64>,
}

fn check_dtype<T: Copy + Default, R: Copy + Default + Into<f64>>(
    cuda: &Cuda,
    handle: &CusolverDnHandle,
    dtype: CudaDataType,
    encode: fn(Complex64) -> T,
    decode: fn(T) -> Complex64,
    tol: f64,
) {
    let params = handle.create_gesvdj_info("device test").unwrap();
    let solve = |case: Case, input: &[T], mode| -> Svd {
        let Case { m, n, batch, .. } = case;
        let vectors = matches!(mode, CusolverEigMode::Vector);
        // Use fresh input for each run because cuSOLVER overwrites A.
        assert_eq!(input.len(), m * n * batch);
        let a = cuda.upload(input);
        let s = cuda.upload(&vec![R::default(); m.min(n) * batch]);
        // Keep valid device addresses even when cuSOLVER ignores U and V.
        let u = cuda.upload(&vec![T::default(); if vectors { m * m * batch } else { 1 }]);
        let v = cuda.upload(&vec![T::default(); if vectors { n * n * batch } else { 1 }]);
        let info = cuda.upload(&vec![-1i32; batch]);
        let (m, n, batch) = (m as i32, n as i32, batch as i32);
        let lwork = handle
            .gesvdj_batched_buffer_size(
                dtype,
                mode,
                m,
                n,
                a.ptr.cast(),
                m,
                s.ptr.cast(),
                u.ptr.cast(),
                m,
                v.ptr.cast(),
                n,
                &params,
                batch,
                "query",
            )
            .unwrap();
        assert!(lwork > 0, "{dtype:?} {case:?} {mode:?} lwork={lwork}");
        let work = cuda.upload(&vec![T::default(); lwork as usize]);
        // SAFETY: each call below pairs T and R with the matching dtype. The packed
        // allocations and queried workspace stay live through synchronization.
        unsafe {
            handle
                .gesvdj_batched(
                    dtype,
                    mode,
                    m,
                    n,
                    a.ptr.cast(),
                    m,
                    s.ptr.cast(),
                    u.ptr.cast(),
                    m,
                    v.ptr.cast(),
                    n,
                    work.ptr.cast(),
                    lwork,
                    info.ptr,
                    &params,
                    batch,
                    "execute",
                )
                .unwrap();
            assert_eq!((cuda.sync)(), 0, "cudaDeviceSynchronize");
        }
        for (b, code) in info.download().into_iter().enumerate() {
            assert_eq!(code, 0, "{dtype:?} {case:?} {mode:?} info[{b}]");
        }
        Svd {
            s: s.download().into_iter().map(Into::into).collect(),
            u: u.download().into_iter().map(decode).collect(),
            v: v.download().into_iter().map(decode).collect(),
        }
    };

    for (m, n, batch, rank_two) in [
        (4, 4, 3, false),
        (5, 3, 2, false),
        (3, 5, 2, false),
        (3, 3, 1, false),
        (4, 4, 2, true),
    ] {
        let case = Case {
            m,
            n,
            batch,
            rank_two,
        };
        let input: Vec<T> = case.input().into_iter().map(encode).collect();
        let full = solve(case, &input, CusolverEigMode::Vector);
        let values = solve(case, &input, CusolverEigMode::NoVector);
        let k = m.min(n);
        for b in 0..batch {
            let label = format!("{dtype:?} {case:?} b={b}");
            let a = &input[b * m * n..(b + 1) * m * n];
            let u = &full.u[b * m * m..(b + 1) * m * m];
            let v = &full.v[b * n * n..(b + 1) * n * n];
            let s = &full.s[b * k..(b + 1) * k];
            let other = &values.s[b * k..(b + 1) * k];
            for spectrum in [s, other] {
                assert!(
                    spectrum.windows(2).all(|pair| pair[0] >= pair[1]) && spectrum[k - 1] >= 0.,
                    "{label} spectrum={spectrum:?}"
                );
                if rank_two {
                    assert!(
                        spectrum[1] > tol && spectrum[2] < tol && spectrum[3] < tol,
                        "{label} rank-two spectrum={spectrum:?}"
                    );
                }
            }
            let mut delta = 0.0_f64;
            for (i, (x, y)) in s.iter().zip(other).enumerate() {
                let diff = (x - y).abs();
                assert!(
                    diff < tol,
                    "{label} singular value {i}: {x} vs {y}, error={diff}"
                );
                delta = delta.max(diff);
            }
            let du = orthogonality(u, m);
            let dv = orthogonality(v, n);
            let norm = norm_inf(m, n, |i, j| decode(a[i + j * m]));
            let residual = norm_inf(m, n, |i, j| {
                let entry = (0..k)
                    .map(|r| u[i + r * m] * s[r] * v[j + r * n].conj())
                    .sum::<Complex64>();
                decode(a[i + j * m]) - entry
            }) / norm;
            println!(
                "{label} U={du:e} V={dv:e} reconstruction={residual:e} delta_s={delta:e} S={s:?}"
            );
            assert!(
                du < tol && dv < tol && residual < tol,
                "{label} U={du:e} V={dv:e} reconstruction={residual:e} tolerance={tol:e}"
            );
        }
    }

    // Size all buffers for a valid 4x4 problem so only lda is invalid.
    let a = cuda.upload(&[T::default(); 16]);
    let s = cuda.upload(&[R::default(); 4]);
    let u = cuda.upload(&[T::default(); 16]);
    let v = cuda.upload(&[T::default(); 16]);
    let info = cuda.upload(&[-1i32]);
    let lwork = handle
        .gesvdj_batched_buffer_size(
            dtype,
            CusolverEigMode::Vector,
            4,
            4,
            a.ptr.cast(),
            4,
            s.ptr.cast(),
            u.ptr.cast(),
            4,
            v.ptr.cast(),
            4,
            &params,
            1,
            "query",
        )
        .unwrap();
    assert!(lwork > 0, "{dtype:?} 4x4 lwork={lwork}");
    let work = cuda.upload(&vec![T::default(); lwork as usize]);
    // On CUDA 13.2 cuSOLVER defers dimension and lda validation to execution.
    // tests/cuda_gesvdj_batched_stub.rs checks workspace query error propagation.
    // SAFETY: all device buffers cover the valid problem. An undersized
    // leading dimension must be rejected before cuSOLVER accesses the matrices.
    let execution = unsafe {
        handle.gesvdj_batched(
            dtype,
            CusolverEigMode::Vector,
            4,
            4,
            a.ptr.cast(),
            2,
            s.ptr.cast(),
            u.ptr.cast(),
            4,
            v.ptr.cast(),
            4,
            work.ptr.cast(),
            lwork,
            info.ptr,
            &params,
            1,
            "execute",
        )
    };
    println!("{dtype:?} lda=2 execute={execution:?}");
    assert!(
        matches!(
            execution,
            Err(Error::ProviderStatus {
                op: "execute",
                library: "cuSOLVER",
                call: "cusolverDn*gesvdjBatched",
                status: 3,
            })
        ),
        "{dtype:?} unexpected execution result: {execution:?}"
    );
}

#[test]
#[ignore = "needs CUDA and an NVIDIA device; run with --ignored (TLINALG_REQUIRE_CUDA=1 makes absence a failure)"]
fn gesvdj_batched_on_a_real_device() {
    let selection = tlinalg_gpu::vendor::cuda::probe();
    println!("probe: {selection:?}");
    if !selection.is_available() {
        assert!(
            std::env::var_os("TLINALG_REQUIRE_CUDA").is_none(),
            "TLINALG_REQUIRE_CUDA is set but CUDA is unavailable: {selection:?}"
        );
        println!("SKIPPED (CUDA unavailable): {selection:?}");
        return;
    }
    let cuda = Cuda::open();
    let handle = CusolverDnHandle::load().unwrap();
    check_dtype::<f32, f32>(
        &cuda,
        &handle,
        CudaDataType::F32,
        |z| z.re as f32,
        |x| Complex64::from(x as f64),
        1e-5,
    );
    check_dtype::<f64, f64>(
        &cuda,
        &handle,
        CudaDataType::F64,
        |z| z.re,
        Complex64::from,
        1e-12,
    );
    check_dtype::<Complex32, f32>(
        &cuda,
        &handle,
        CudaDataType::Complex32,
        |z| Complex32::new(z.re as f32, z.im as f32),
        |z| Complex64::new(z.re as f64, z.im as f64),
        1e-5,
    );
    check_dtype::<Complex64, f64>(&cuda, &handle, CudaDataType::Complex64, |z| z, |z| z, 1e-12);
}
