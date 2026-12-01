//! `vendor::cuda::probe` on a machine whose CUDA libraries are absent or named wrongly: the answer
//! is `Unavailable` and says which library and which path. Its own process, because a successful
//! library load is cached process-wide and the `TENFERRO_*_PATH` override is read until then.
#![cfg(feature = "cuda")]

use tlinalg_gpu::vendor::{cuda, Availability};

#[test]
fn probe_names_the_missing_library_and_path() {
    let missing = std::env::temp_dir().join("tlinalg-gpu-no-such-libcusolver.so");
    std::env::set_var("TENFERRO_CUSOLVER_PATH", &missing);
    match cuda::probe() {
        Availability::Unavailable { reason } => {
            assert!(reason.contains("cuSOLVER"), "{reason}");
            assert!(reason.contains("no-such-libcusolver"), "{reason}");
        }
        other => panic!("a missing cuSOLVER must be Unavailable, got {other:?}"),
    }
}
