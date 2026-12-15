//! Source-text contracts of the cuSOLVER/cuBLAS binding layer. They moved here with the code from
//! tenferro-linalg (tenferro-rs#2489, tlinalg-rs#102). The destroy-status assertions are the original
//! test; the symbol list gathers the assertions that were made about this file from other tests there.
//! They are text-drift checks, not behaviour checks.
#![cfg(feature = "cuda")]

use std::path::Path;

fn cusolver_source() -> String {
    std::fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("src/vendor/cuda/cusolver.rs"),
    )
    .unwrap_or_else(|err| panic!("cuSOLVER binding source should be readable: {err}"))
}

fn source_section<'a>(source: &'a str, start: &str, end: &str) -> &'a str {
    let start_idx = source
        .find(start)
        .unwrap_or_else(|| panic!("source should contain section start {start:?}"));
    let remaining = &source[start_idx..];
    let end_idx = remaining
        .find(end)
        .map(|offset| start_idx + offset)
        .unwrap_or_else(|| panic!("source should contain section end {end:?}"));
    &source[start_idx..end_idx]
}

fn assert_before(section: &str, earlier: &str, later: &str) {
    let earlier_idx = section
        .find(earlier)
        .unwrap_or_else(|| panic!("source section should contain {earlier:?}"));
    let later_idx = section
        .find(later)
        .unwrap_or_else(|| panic!("source section should contain {later:?}"));
    assert!(
        earlier_idx < later_idx,
        "{earlier:?} should appear before {later:?}"
    );
}

#[test]
fn cuda_linalg_drop_paths_report_destroy_status() {
    let source = cusolver_source();
    for banned in [
        "let _ = unsafe { (self.lib.vtable.destroy)(self.raw) };",
        "(self.handle.lib.vtable.destroy_gesvdj_info)(self.raw);",
    ] {
        assert!(
            !source.contains(banned),
            "CUDA linalg Drop paths must inspect destroy status instead of discarding it: found {banned}"
        );
    }
    let handle_drop = source_section(
        &source,
        "impl Drop for CusolverDnHandle",
        "pub struct CublasHandle",
    );
    assert_before(handle_drop, "destroy_params", "vtable.destroy)(self.raw)");
    assert!(source.contains("if let Err(error) = lib.check_status"));
    assert!(source.contains("let destroy_status = unsafe { (lib.vtable.destroy)(raw) }"));

    for helper in [
        "report_cusolver_destroy_status",
        "report_cublas_destroy_status",
    ] {
        assert!(
            source.contains(helper),
            "CUDA linalg Drop paths should report non-success destroy statuses through {helper}"
        );
    }
}

#[test]
fn bindings_expose_the_symbols_the_drivers_call() {
    let ffi = cusolver_source();
    for symbol in [
        "cusolverDnCreateParams",
        "cusolverDnDestroyParams",
        "cusolverDnXlarft_bufferSize",
        "cusolverDnXlarft",
        "cublasSgemm_v2",
        "cublasDgemm_v2",
        "cublasCgemm_v2",
        "cublasZgemm_v2",
        "cublasSetPointerMode_v2",
        "cusolverDnXgesvdp_bufferSize\\0",
        "cusolverDnXgesvdp\\0",
        "self.lib.vtable.xgesvdp)(",
        "pub struct GesvdjInfo",
        "cusolverDnCreateGesvdjInfo",
        "cusolverDnDestroyGesvdjInfo",
        "cusolverDnSgesvdj_bufferSize",
        "cusolverDnDgesvdj_bufferSize",
        "cusolverDnCgesvdj_bufferSize",
        "cusolverDnZgesvdj_bufferSize",
        "cusolverDnSgesvdj",
        "cusolverDnDgesvdj",
        "cusolverDnCgesvdj",
        "cusolverDnZgesvdj",
        "pub fn gesvdj_buffer_size",
        "pub unsafe fn gesvdj",
        "cusolverDnSgesvdjBatched_bufferSize\\0",
        "cusolverDnDgesvdjBatched_bufferSize\\0",
        "cusolverDnCgesvdjBatched_bufferSize\\0",
        "cusolverDnZgesvdjBatched_bufferSize\\0",
        "cusolverDnSgesvdjBatched\\0",
        "cusolverDnDgesvdjBatched\\0",
        "cusolverDnCgesvdjBatched\\0",
        "cusolverDnZgesvdjBatched\\0",
        "pub fn gesvdj_batched_buffer_size(",
        "pub unsafe fn gesvdj_batched(",
        "NoVector = 0",
        "trsm_batched",
    ] {
        assert!(ffi.contains(symbol), "missing CUDA FFI symbol {symbol}");
    }
}
