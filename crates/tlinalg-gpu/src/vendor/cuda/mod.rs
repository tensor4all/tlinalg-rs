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

/// The search paths for one library: the colon-separated `env_var` when it is set, else
/// `default_paths`.
fn library_search_paths(env_var: &str, default_paths: &[&str]) -> Vec<String> {
    if let Ok(val) = std::env::var(env_var) {
        val.split(':')
            .filter(|s| !s.is_empty())
            .map(String::from)
            .collect()
    } else {
        default_paths.iter().map(|s| s.to_string()).collect()
    }
}
