//! Exercise the cached cuSOLVER loader in its own process, without a CUDA installation.
#![cfg(feature = "cuda")]

use std::path::{Path, PathBuf};
use tlinalg_gpu::vendor::cuda::cusolver::{CudaDataType, CusolverDnHandle, CusolverEigMode};
use tlinalg_gpu::Error;

// The standalone cdylib has no dependencies. A pair of real components represents
// each complex scalar. Only the host lwork and the test's info array are written.
const STUB: &str = r#"
use std::ffi::c_void;
type Handle = *mut c_void;

#[no_mangle]
pub unsafe extern "C" fn cusolverGetVersion(version: *mut i32) -> i32 {
    // SAFETY: the loader supplies a writable version slot.
    *version = 12000;
    0
}

macro_rules! handle {
    ($create:ident, $destroy:ident, $id:expr) => {
        #[no_mangle]
        pub unsafe extern "C" fn $create(out: *mut Handle) -> i32 {
            // SAFETY: the loader supplies a writable handle slot.
            *out = $id as Handle;
            0
        }
        #[no_mangle]
        pub extern "C" fn $destroy(value: Handle) -> i32 {
            if value as usize == $id { 0 } else { 3 }
        }
    }
}
handle!(cusolverDnCreate, cusolverDnDestroy, 0x100);
handle!(cusolverDnCreateParams, cusolverDnDestroyParams, 0x200);
handle!(cusolverDnCreateGesvdjInfo, cusolverDnDestroyGesvdjInfo, 0x300);

// Return a distinct failure status on mismatch so the test can report it
// without unwinding across the C ABI.
macro_rules! batched {
    ($query:ident, $run:ident, $t:ty, $real:ty, $tag:expr) => {
        #[no_mangle]
        pub unsafe extern "C" fn $query(
            h: Handle, jobz: i32, m: i32, n: i32, a: *const $t, lda: i32,
            s: *const $real, u: *const $t, ldu: i32, v: *const $t, ldv: i32,
            lwork: *mut i32, params: Handle, batch: i32,
        ) -> i32 {
            if !matches!(jobz, 0 | 1) || (h as usize, n, a as usize, lda, s as usize, u as usize, ldu,
                v as usize, ldv, params as usize, batch)
                != (0x100, 5, 0x400, 37, 0x500, 0x600, 41, 0x700, 43, 0x300, 2)
                || lwork.is_null() { return 91; }
            if m == -1 { return 3; }
            if m != 7 { return 92; }
            // SAFETY: the wrapper passes its local workspace size slot.
            *lwork = 1000 + 10 * $tag + jobz;
            0
        }
        #[no_mangle]
        pub unsafe extern "C" fn $run(
            h: Handle, jobz: i32, m: i32, n: i32, a: *mut $t, lda: i32,
            s: *mut $real, u: *mut $t, ldu: i32, v: *mut $t, ldv: i32,
            work: *mut $t, lwork: i32, info: *mut i32, params: Handle, batch: i32,
        ) -> i32 {
            if !matches!(jobz, 0 | 1) || (h as usize, n, a as usize, lda, s as usize, u as usize, ldu,
                v as usize, ldv, params as usize, batch)
                != (0x100, 5, 0x400, 37, 0x500, 0x600, 41, 0x700, 43, 0x300, 2)
                { return 93; }
            if (work as usize, lwork, info as usize) != (0x800, 1000 + 10 * $tag + jobz, INFO) {
                return 94;
            }
            if m == -1 { return 3; }
            if m != 7 { return 95; }
            // SAFETY: INFO identifies the test's live two-element output.
            *info = $tag;
            *info.add(1) = jobz;
            0
        }
    }
}
batched!(cusolverDnSgesvdjBatched_bufferSize, cusolverDnSgesvdjBatched, f32, f32, 11);
batched!(cusolverDnDgesvdjBatched_bufferSize, cusolverDnDgesvdjBatched, f64, f64, 12);
batched!(cusolverDnCgesvdjBatched_bufferSize, cusolverDnCgesvdjBatched, [f32; 2], f32, 13);
batched!(cusolverDnZgesvdjBatched_bufferSize, cusolverDnZgesvdjBatched, [f64; 2], f64, 14);
"#;

struct StubDir(PathBuf);

impl Drop for StubDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn build_stub(dir: &Path, info: *mut i32) -> PathBuf {
    let mut code = format!("{STUB}\nconst INFO: usize = {};\n", info as usize);
    let source = include_str!("../src/vendor/cuda/cusolver.rs");
    for literal in source.split("b\"cusolver").skip(1) {
        let name = format!("cusolver{}", literal.split_once("\\0\"").unwrap().0);
        if !STUB
            .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
            .any(|word| word == name)
        {
            code.push_str(&format!("#[no_mangle] pub extern \"C\" fn {name}() {{}}\n"));
        }
    }
    let src = dir.join("cusolver_stub.rs");
    let lib = dir.join("libcusolver_stub.so");
    std::fs::write(&src, code).unwrap();
    let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
    let result = std::process::Command::new(rustc)
        .args(["--crate-type=cdylib", "--edition=2021", "-o"])
        .arg(&lib)
        .arg(src)
        .status()
        .unwrap();
    assert!(result.success(), "failed to compile cuSOLVER stub");
    lib
}

#[test]
fn batched_jacobi_dispatch_preserves_every_abi_slot_and_status() {
    let exe = std::env::current_exe().unwrap();
    let dir = exe
        .parent()
        .unwrap()
        .join(format!("gesvdj-stub-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let dir = StubDir(dir);
    let mut info = [-1; 2];
    let lib = build_stub(&dir.0, info.as_mut_ptr());
    std::env::set_var("TENFERRO_CUSOLVER_PATH", lib);
    let handle = CusolverDnHandle::load().unwrap();
    let params = handle.create_gesvdj_info("setup").unwrap();
    let [a, s, u, v, work] =
        [0x400, 0x500, 0x600, 0x700, 0x800].map(std::ptr::without_provenance_mut);
    for (dtype, tag) in [
        (CudaDataType::F32, 11),
        (CudaDataType::F64, 12),
        (CudaDataType::Complex32, 13),
        (CudaDataType::Complex64, 14),
    ] {
        for (mode, jobz) in [(CusolverEigMode::Vector, 1), (CusolverEigMode::NoVector, 0)] {
            let query = |m| {
                handle.gesvdj_batched_buffer_size(
                    dtype, mode, m, 5, a, 37, s, u, 41, v, 43, &params, 2, "query",
                )
            };
            let lwork = query(7).unwrap();
            assert_eq!(lwork, 1000 + 10 * tag + jobz, "{dtype:?} {mode:?}");
            assert!(matches!(
                query(-1),
                Err(Error::ProviderStatus {
                    op: "query",
                    library: "cuSOLVER",
                    call: "cusolverDn*gesvdjBatched_bufferSize",
                    status: 3,
                })
            ));
            // SAFETY: the loaded stub only compares device addresses and writes two live info slots.
            let run = |m, out| unsafe {
                handle.gesvdj_batched(
                    dtype, mode, m, 5, a, 37, s, u, 41, v, 43, work, lwork, out, &params, 2,
                    "execute",
                )
            };
            info.fill(-1);
            run(7, info.as_mut_ptr()).unwrap();
            assert_eq!(info, [tag, jobz], "{dtype:?} {mode:?}");
            assert!(matches!(
                run(-1, info.as_mut_ptr()),
                Err(Error::ProviderStatus {
                    op: "execute",
                    library: "cuSOLVER",
                    call: "cusolverDn*gesvdjBatched",
                    status: 3,
                })
            ));
        }
    }
}
