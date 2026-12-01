//! The `rocm` provider on a real AMD device: rocBLAS GEMM and rocSOLVER Cholesky/LU through the
//! run-time-loaded bindings, against a host reference.
//!
//! `#[ignore]`d by default, so it shows as *ignored* (never as passed) on a machine without ROCm.
//! Run with `cargo test -p tlinalg-gpu --features rocm --test rocm_device -- --ignored`; with
//! `TLINALG_REQUIRE_ROCM=1` a missing device fails the test instead of ending it early.
#![cfg(feature = "rocm")]

use std::ffi::c_void;
use tlinalg_gpu::vendor::rocm::rocblas::{RocblasFill, RocblasOperation};
use tlinalg_gpu::vendor::rocm::{DeviceInfo, RocmLinalgHandles};

struct Hip {
    _lib: libloading::Library,
    malloc: unsafe extern "C" fn(*mut *mut c_void, usize) -> i32,
    free: unsafe extern "C" fn(*mut c_void) -> i32,
    memcpy: unsafe extern "C" fn(*mut c_void, *const c_void, usize, i32) -> i32,
    sync: unsafe extern "C" fn() -> i32,
}

impl Hip {
    fn open() -> Self {
        // SAFETY: the HIP runtime's documented ABI.
        unsafe {
            let lib = libloading::Library::new("libamdhip64.so").expect("libamdhip64");
            let malloc = *lib.get(b"hipMalloc\0").unwrap();
            let free = *lib.get(b"hipFree\0").unwrap();
            let memcpy = *lib.get(b"hipMemcpy\0").unwrap();
            let sync = *lib.get(b"hipDeviceSynchronize\0").unwrap();
            Self {
                _lib: lib,
                malloc,
                free,
                memcpy,
                sync,
            }
        }
    }
    fn upload<T>(&self, host: &[T]) -> *mut T {
        let bytes = std::mem::size_of_val(host);
        let mut p = std::ptr::null_mut();
        // SAFETY: `p` is an out pointer; the copy is host->device of `bytes`.
        unsafe {
            assert_eq!((self.malloc)(&mut p, bytes.max(4)), 0);
            assert_eq!((self.memcpy)(p, host.as_ptr().cast(), bytes, 1), 0);
        }
        p.cast()
    }
    fn download<T: Copy>(&self, dev: *const T, host: &mut [T]) {
        // SAFETY: device->host of the host slice's size.
        unsafe {
            assert_eq!((self.sync)(), 0);
            assert_eq!(
                (self.memcpy)(
                    host.as_mut_ptr().cast(),
                    dev.cast(),
                    std::mem::size_of_val(host),
                    2
                ),
                0
            );
        }
    }
    fn release<T>(&self, p: *mut T) {
        // SAFETY: `p` came from `upload`.
        unsafe { assert_eq!((self.free)(p.cast()), 0) };
    }
}

#[test]
#[ignore = "needs ROCm and an AMD device; run with --ignored (TLINALG_REQUIRE_ROCM=1 makes absence a failure)"]
fn gemm_potrf_getrf_on_a_real_device() {
    let selection = tlinalg_gpu::vendor::rocm::probe();
    println!("probe: {selection:?}");
    if !selection.is_available() {
        assert!(
            std::env::var_os("TLINALG_REQUIRE_ROCM").is_none(),
            "TLINALG_REQUIRE_ROCM is set but no ROCm device: {selection:?}"
        );
        println!("SKIPPED (no ROCm device): {selection:?}");
        return;
    }
    let hip = Hip::open();
    let handles = RocmLinalgHandles::load().unwrap();
    println!(
        "rocBLAS {}",
        handles.rocblas().library().version_string().unwrap()
    );

    // sgemm: C = A(2x3) * B(3x2), column-major.
    let a = [1f32, 4., 2., 5., 3., 6.]; // [[1,2,3],[4,5,6]]
    let b = [7f32, 9., 11., 8., 10., 12.]; // [[7,8],[9,10],[11,12]]
    let (da, db, dc) = (hip.upload(&a), hip.upload(&b), hip.upload(&[0f32; 4]));
    // SAFETY: device pointers with the stated extents.
    unsafe {
        handles
            .rocblas()
            .sgemm(
                "test",
                RocblasOperation::N,
                RocblasOperation::N,
                2,
                2,
                3,
                1.0,
                da,
                2,
                db,
                3,
                0.0,
                dc,
                2,
            )
            .unwrap();
    }
    let mut c = [0f32; 4];
    hip.download(dc, &mut c);
    assert_eq!(c, [58., 139., 64., 154.]); // [[58,64],[139,154]]

    // dpotrf of SPD [[4,2],[2,3]] (lower): L = [[2,0],[1,sqrt 2]]; info is a DEVICE pointer.
    let spd = [4f64, 2., 2., 3.];
    let (dm, dinfo) = (hip.upload(&spd), hip.upload(&[-1i32]));
    // SAFETY: `dinfo` is device memory for one i32.
    unsafe {
        let info = DeviceInfo::from_device_ptr(dinfo);
        handles
            .rocsolver()
            .dpotrf(
                handles.rocblas(),
                "test",
                RocblasFill::Lower,
                2,
                dm,
                2,
                info,
            )
            .unwrap();
    }
    let (mut l, mut info) = ([0f64; 4], [-1i32]);
    hip.download(dm, &mut l);
    hip.download(dinfo, &mut info);
    assert_eq!(info[0], 0);
    assert!(
        (l[0] - 2.0).abs() < 1e-12
            && (l[1] - 1.0).abs() < 1e-12
            && (l[3] - 2f64.sqrt()).abs() < 1e-12,
        "{l:?}"
    );

    // dgetrf of [[1,2],[3,4]]: pivot row 2 first.
    let m = [1f64, 3., 2., 4.];
    let (dm2, dpiv, dinfo2) = (hip.upload(&m), hip.upload(&[0i32; 2]), hip.upload(&[-1i32]));
    // SAFETY: device pointers with the stated extents.
    unsafe {
        let info = DeviceInfo::from_device_ptr(dinfo2);
        handles
            .rocsolver()
            .dgetrf(handles.rocblas(), "test", 2, 2, dm2, 2, dpiv, info)
            .unwrap();
    }
    let (mut lu, mut piv, mut info2) = ([0f64; 4], [0i32; 2], [-1i32]);
    hip.download(dm2, &mut lu);
    hip.download(dpiv, &mut piv);
    hip.download(dinfo2, &mut info2);
    assert_eq!(info2[0], 0);
    assert_eq!(piv[0], 2, "first pivot is row 2 (1-based)");
    assert!(
        (lu[0] - 3.0).abs() < 1e-12 && (lu[2] - 4.0).abs() < 1e-12,
        "{lu:?}"
    );

    for p in [da, db, dc] {
        hip.release(p);
    }
    hip.release(dm);
    hip.release(dinfo);
    hip.release(dm2);
    hip.release(dpiv);
    hip.release(dinfo2);
}
