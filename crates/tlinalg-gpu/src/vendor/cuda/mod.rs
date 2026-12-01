//! Runtime-loaded cuSOLVER and cuBLAS bindings (feature `cuda`).
//!
//! Nothing here links a CUDA library: every library is opened with `libloading` when first asked
//! for, and a missing library or symbol is a typed [`crate::Error::Load`] value, never a link
//! failure. Availability is therefore a run-time question that the consumer asks, not a property of
//! the machine that built this crate.

// The raw ABI mirror (handles, enums, one wrapper per vendor routine) is documented by the vendor
// headers; the per-item docs that exist are the contracts this crate adds. Removing this allow means
// documenting each routine wrapper and is a separate piece of work.
#[allow(missing_docs)]
pub mod cusolver;

#[cfg(test)]
mod tests;

/// Whether this machine can run the CUDA provider: cuSOLVER and cuBLAS load. Touches no other
/// vendor's library.
///
/// Device enumeration belongs to the host's runtime crate, so this does not claim a device.
pub fn probe() -> super::Availability {
    use cusolver::{CublasLibrary, CusolverLibrary};
    match (CusolverLibrary::load(), CublasLibrary::load()) {
        (Ok(_), Ok(_)) => super::Availability::Available {
            detail: "cuSOLVER and cuBLAS load".to_owned(),
        },
        (Err(e), _) | (_, Err(e)) => super::Availability::Unavailable {
            reason: e.to_string(),
        },
    }
}
