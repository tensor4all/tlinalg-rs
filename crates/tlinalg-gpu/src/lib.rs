//! GPU linear algebra provider for the Tensor4all stack: tensor-free bindings to the solver and BLAS
//! libraries of each GPU vendor, one Cargo feature per vendor.
//!
//! * `cuda` — cuSOLVER and cuBLAS, loaded at run time (`vendor::cuda`), and explicit
//!   compact QR/LQ batch submission through `small` with caller-owned launch bindings.
//! * `rocm` — rocSOLVER and rocBLAS, loaded at run time (`vendor::rocm`), with the HIP runtime
//!   queried for the device count only.
//!
//! The vendors share one seam, `vendor::loader`, which opens and reports libraries for both. Each
//! vendor module answers `probe()` for itself; this crate never picks between them.
//!
//! The crate knows device pointers, streams, extents and strides. It does not know a tensor type,
//! and it does not choose between vendors: the host decides which vendor a call goes to, from what
//! it detects at run time. With no vendor feature the crate holds no vendor code, only the error
//! vocabulary.
//!
//! The interface a host requires of its providers belongs to the host, so there is still no shared
//! solver trait: the two vendors' routine sets are not yet the same shape (`rocm` covers GEMM and
//! the LU/Cholesky/QR entries first), and a trait is cut from what both implement, not ahead of it.

#![warn(missing_docs)]

mod error;
#[cfg(feature = "cuda")]
pub mod small;
pub mod vendor;

pub use error::{Error, Result};
