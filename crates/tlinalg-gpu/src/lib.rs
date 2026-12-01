//! GPU vendor-library provider for the Tensor4all stack: tensor-free bindings to the solver and BLAS
//! libraries of each GPU vendor, one Cargo feature per vendor.
//!
//! * `cuda` — cuSOLVER and cuBLAS, loaded at run time (`vendor::cuda`).
//!
//! The crate knows device pointers, streams, extents and strides. It does not know a tensor type,
//! and it does not choose between vendors: the host decides which vendor a call goes to, from what
//! it detects at run time. With no vendor feature the crate holds no vendor code, only the error
//! vocabulary.
//!
//! The interface a host requires of its providers belongs to the host, so there is no shared trait
//! here yet; a vendor trait is added when a second vendor gives it a second implementation to be
//! shaped by.

#![warn(missing_docs)]

mod error;
pub mod vendor;

pub use error::{Error, Result};
