//! The `rocm` feature's run-time loading and provider probe, exercised on a fake machine: stub
//! libraries standing in for HIP, rocBLAS and rocSOLVER, and a library path that does not exist.
//! No ROCm installation and no AMD device are needed, and nothing here links a ROCm library.
//!
//! Everything runs in one test function because the loaders cache a successful load process-wide
//! and read the `TENFERRO_*_PATH` overrides until then; one process, one ordered scenario.
#![cfg(feature = "rocm")]

use tlinalg_gpu::vendor::{rocm, Availability};

/// Symbols the three vendor sources resolve, read back from the sources so a stub cannot drift
/// from the vtables.
fn symbols() -> Vec<String> {
    let mut names = Vec::new();
    for source in [
        include_str!("../src/vendor/rocm/hip.rs"),
        include_str!("../src/vendor/rocm/rocblas.rs"),
        include_str!("../src/vendor/rocm/rocsolver.rs"),
    ] {
        for prefix in [
            "\"rocblas_",
            "\"rocsolver_",
            "\"hipGetDeviceCount",
            "\"hipRuntimeGetVersion",
        ] {
            let mut rest = source;
            while let Some(start) = rest.find(prefix) {
                rest = &rest[start + 1..];
                let end = rest.find('"').expect("unterminated symbol literal");
                let name = rest[..end].to_owned();
                if !names.contains(&name) && !name.contains(' ') {
                    names.push(name);
                }
            }
        }
    }
    names
}

fn build_stub(
    dir: &std::path::Path,
    file: &str,
    names: &[String],
    hand_written: &str,
    skip: &[&str],
) -> std::path::PathBuf {
    let mut code = String::from(hand_written);
    for name in names {
        if !skip.contains(&name.as_str()) {
            code.push_str(&format!(
                "#[no_mangle]\npub extern \"C\" fn {name}() {{}}\n"
            ));
        }
    }
    let src = dir.join(format!("{file}.rs"));
    std::fs::write(&src, code).unwrap();
    let lib = dir.join(format!("lib{file}.so"));
    let rustc = std::env::var("RUSTC").unwrap_or_else(|_| "rustc".to_owned());
    let status = std::process::Command::new(rustc)
        .args([
            "--crate-type=cdylib",
            "--edition=2021",
            "--crate-name",
            file,
            "-o",
        ])
        .arg(&lib)
        .arg(&src)
        .status()
        .unwrap();
    assert!(status.success(), "stub {file} did not build");
    lib
}

#[test]
fn probe_follows_the_machine_not_the_build() {
    let exe = std::env::current_exe().unwrap();
    let dir = exe
        .parent()
        .unwrap()
        .join(format!("rocm-stubs-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let names = symbols();
    for expected in [
        "hipGetDeviceCount",
        "rocblas_sgemm",
        "rocsolver_dpotrf",
        "rocblas_create_handle",
    ] {
        assert!(
            names.iter().any(|n| n == expected),
            "symbol scan missed {expected}"
        );
    }

    // 1. Nothing installed: every override names a missing file. The probe says which library,
    //    and the selection refuses to reroute.
    let missing = dir.join("absent.so");
    for var in [
        "TENFERRO_HIP_PATH",
        "TENFERRO_ROCBLAS_PATH",
        "TENFERRO_ROCSOLVER_PATH",
    ] {
        std::env::set_var(var, &missing);
    }
    let found = rocm::probe();
    match &found {
        Availability::Unavailable { reason } => {
            assert!(reason.contains("HIP runtime"), "{reason}");
            assert!(reason.contains("absent.so"), "{reason}");
        }
        other => panic!("a missing HIP runtime must be Unavailable, got {other:?}"),
    }
    println!("[no libraries]   {found:?}");

    // 2. The libraries exist, the machine has no device: the stub HIP reports the device count
    //    from STUB_HIP_DEVICES at call time, and the (stubbed) rocBLAS creates a handle.
    let hip = build_stub(
        &dir,
        "hipstub",
        &names,
        r#"
        #[no_mangle]
        pub unsafe extern "C" fn hipGetDeviceCount(n: *mut i32) -> i32 {
            let count = std::env::var("STUB_HIP_DEVICES").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
            *n = count;
            0
        }
        #[no_mangle]
        pub unsafe extern "C" fn hipRuntimeGetVersion(v: *mut i32) -> i32 { *v = 70_200_000 + 0; 0 }
        "#,
        &["hipGetDeviceCount", "hipRuntimeGetVersion"],
    );
    let blas = build_stub(
        &dir,
        "rocblasstub",
        &names,
        r#"
        #[no_mangle]
        pub unsafe extern "C" fn rocblas_create_handle(h: *mut *mut std::ffi::c_void) -> i32 { *h = 0x10 as *mut _; 0 }
        #[no_mangle]
        pub unsafe extern "C" fn rocblas_destroy_handle(_h: *mut std::ffi::c_void) -> i32 { 0 }
        #[no_mangle]
        pub unsafe extern "C" fn rocblas_get_version_string(buf: *mut u8, len: usize) -> i32 {
            let s = b"9.9.9-stub\0";
            if len < s.len() { return 1; }
            std::ptr::copy_nonoverlapping(s.as_ptr(), buf, s.len());
            0
        }
        "#,
        &[
            "rocblas_create_handle",
            "rocblas_destroy_handle",
            "rocblas_get_version_string",
        ],
    );
    let solver = build_stub(&dir, "rocsolverstub", &names, "", &[]);
    std::env::set_var("TENFERRO_HIP_PATH", &hip);
    std::env::set_var("TENFERRO_ROCBLAS_PATH", &blas);
    std::env::set_var("TENFERRO_ROCSOLVER_PATH", &solver);

    std::env::set_var("STUB_HIP_DEVICES", "0");
    let found = rocm::probe();
    match &found {
        Availability::Unavailable { reason } => assert!(reason.contains("0 devices"), "{reason}"),
        other => panic!("0 devices must be Unavailable, got {other:?}"),
    }
    println!("[libs, 0 devices] {found:?}");

    // 3. Two (fake) devices: the same binary, the same libraries, now available.
    std::env::set_var("STUB_HIP_DEVICES", "2");
    let found = rocm::probe();
    match &found {
        Availability::Available { detail } => assert!(detail.contains("2 device(s)"), "{detail}"),
        other => panic!("2 devices must be Available, got {other:?}"),
    }
    println!("[libs, 2 devices] {found:?}");

    // The handle path goes through the stub rocBLAS, so the vtable resolved and called through.
    let handles = tlinalg_gpu::vendor::rocm::RocmLinalgHandles::load().expect("stub handles load");
    assert_eq!(
        handles.rocblas().library().version_string().unwrap(),
        "9.9.9-stub"
    );
    drop(handles);

    std::fs::remove_dir_all(&dir).ok();
}
