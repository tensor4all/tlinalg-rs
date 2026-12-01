//! The error vocabulary of this crate. It carries no tensor types: a host adapts it to its own.

#[cfg(any(feature = "cuda", feature = "rocm"))]
use crate::vendor::loader::LoadError;

/// A failure at the vendor-library boundary.
///
/// Every variant carries an `op` label. Most are the operation the call site passed in; a few
/// load paths keep the module-level label they had before the move (`cuda_linalg`,
/// `triangular_solve`), so a host should not attribute a load failure to one routine by it.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// A vendor library or one of its required symbols could not be loaded.
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    #[error("{op}: {source}")]
    Load {
        /// The operation that needed the library.
        op: &'static str,
        /// What failed to load.
        #[source]
        source: LoadError,
    },
    /// The loaded library does not offer what the call needs (for example an optional symbol that
    /// an older release does not export).
    #[error("{op}: {detail}")]
    RuntimeState {
        /// The operation that was refused.
        op: &'static str,
        /// What is missing.
        detail: String,
    },
    /// A vendor routine returned a non-success status.
    #[error("{op}: {library} call {call} returned status {status}")]
    ProviderStatus {
        /// The operation that made the call.
        op: &'static str,
        /// The vendor library, for example `cuSOLVER`.
        library: &'static str,
        /// The routine that failed.
        call: &'static str,
        /// The raw status the routine returned.
        status: i32,
    },
}

impl Error {
    /// The operation label the call site passed in (a few load paths use a module-level label such as
    /// `cuda_linalg`, as before the move).
    #[must_use]
    pub fn op(&self) -> &'static str {
        match self {
            #[cfg(any(feature = "cuda", feature = "rocm"))]
            Self::Load { op, .. } => op,
            Self::RuntimeState { op, .. } | Self::ProviderStatus { op, .. } => op,
        }
    }

    #[cfg(any(feature = "cuda", feature = "rocm"))]
    pub(crate) fn load(op: &'static str, source: impl Into<LoadError>) -> Self {
        Self::Load {
            op,
            source: source.into(),
        }
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn runtime_state(op: &'static str, detail: impl Into<String>) -> Self {
        Self::RuntimeState {
            op,
            detail: detail.into(),
        }
    }

    #[cfg(any(feature = "cuda", feature = "rocm"))]
    pub(crate) fn provider_status(
        op: &'static str,
        library: &'static str,
        call: &'static str,
        status: i32,
    ) -> Self {
        Self::ProviderStatus {
            op,
            library,
            call,
            status,
        }
    }
}

/// Result type of this crate.
pub type Result<T> = std::result::Result<T, Error>;
