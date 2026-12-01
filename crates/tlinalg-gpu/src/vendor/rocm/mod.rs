//! Runtime-loaded rocBLAS and rocSOLVER bindings (feature `rocm`), plus the HIP runtime's
//! device-count query.
//!
//! The shape is `vendor::cuda`'s: nothing here links a ROCm library; each is opened through the
//! shared [`crate::vendor::loader`] when first asked for, and a missing library or symbol is a typed
//! [`crate::Error::Load`]. Availability is a run-time question the consumer asks.
//!
//! Scope of this first slice: library loading, handles, `gemm` for the four dtypes, and the
//! `potrf` / `getrf` / `geqrf` entries of rocSOLVER. No kernel is ported, and the routine set is
//! deliberately smaller than `vendor::cuda`'s.
//!
//! # Pointer classes
//!
//! rocSOLVER's `info` argument is a **device** pointer: a kernel writes it. Passing a host address
//! does not return an error; the GPU faults and the HIP runtime then waits forever. [`DeviceInfo`]
//! makes that class part of the signature for `info`, so a host pointer cannot be passed there by
//! accident. The other pointer arguments (`a`, `ipiv`, `tau`, the GEMM operands) are device
//! pointers of the same class but stay raw `unsafe` arguments, as in `vendor::cuda`; their safety
//! contract says so.

use std::ffi::c_void;

use crate::vendor::Availability;

pub mod hip;
pub mod rocblas;
pub mod rocsolver;

pub use hip::HipLibrary;
pub use rocblas::{RocblasHandle, RocblasLibrary};
pub use rocsolver::{DeviceInfo, RocmLinalgHandles, RocsolverLibrary};

/// A HIP stream handle (`hipStream_t`).
pub type HipStream = *mut c_void;

/// Whether this machine can run the ROCm provider: the HIP runtime, rocBLAS and rocSOLVER load and
/// HIP sees at least one device. Touches no other vendor's library.
pub fn probe() -> Availability {
    let hip = match HipLibrary::load() {
        Ok(hip) => hip,
        Err(e) => {
            return Availability::Unavailable {
                reason: e.to_string(),
            }
        }
    };
    let devices = match hip.device_count() {
        Ok(n) => n,
        Err(e) => {
            return Availability::Unavailable {
                reason: e.to_string(),
            }
        }
    };
    if devices == 0 {
        return Availability::Unavailable {
            reason: "HIP runtime loaded but reports 0 devices".to_owned(),
        };
    }
    if let Err(e) = RocblasLibrary::load() {
        return Availability::Unavailable {
            reason: e.to_string(),
        };
    }
    if let Err(e) = RocsolverLibrary::load() {
        return Availability::Unavailable {
            reason: e.to_string(),
        };
    }
    Availability::Available {
        detail: format!(
            "HIP runtime {}, {devices} device(s); rocBLAS and rocSOLVER load",
            hip.runtime_version_string()
        ),
    }
}

#[cfg(test)]
mod tests;
