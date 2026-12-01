//! The run-time library loader both vendors go through (features `cuda` and `rocm`).
//!
//! This is the shared half of the seam: how a vendor library is found and opened, and how a failure
//! to do so is reported. A vendor module owns only what is vendor-specific, namely the soname list,
//! the environment override, and the symbols it resolves from the opened library.
//!
//! Libraries are opened with `libloading::Library::new`, which uses `RTLD_LAZY | RTLD_LOCAL` on
//! Unix. Local symbol scope is what keeps NVRTC and AMD comgr/hiprtc, which both bundle LLVM, from
//! interposing on each other when both stacks live in one process (tenferro-rs#2489, M0 point 6).

use libloading::Library;

use crate::{Error, Result};

/// Why a vendor library or one of its symbols could not be loaded.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum LoadError {
    /// A required symbol is absent from an opened library.
    #[error("failed to load {library} symbol {name}: {source}")]
    Symbol {
        /// The library the symbol was looked up in.
        library: &'static str,
        /// The symbol name.
        name: String,
        /// The loader's error.
        #[source]
        source: libloading::Error,
    },
    /// No candidate path opened.
    #[error("failed to load {library} library (tried {paths}): {source}; attempts: {attempts}")]
    Library {
        /// The library that was looked for.
        library: &'static str,
        /// The candidate paths, comma separated.
        paths: String,
        /// One `path: error` entry per candidate, semicolon separated.
        attempts: String,
        /// The last loader error.
        #[source]
        source: libloading::Error,
    },
    /// No search path was configured for the library.
    #[error(transparent)]
    Io(#[from] std::io::Error),
}

/// What identifies one vendor library to the loader.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LibrarySpec {
    /// Display name used in errors, for example `cuSOLVER`.
    pub(crate) library: &'static str,
    /// The `op` label a load failure carries.
    pub(crate) op: &'static str,
    /// Environment variable holding a colon-separated list that replaces `default_paths`.
    pub(crate) env_var: &'static str,
    /// Candidate paths or sonames, tried in order.
    pub(crate) default_paths: &'static [&'static str],
}

/// The search paths for one library: the colon-separated `env_var` when it is set, else
/// `default_paths`.
pub(crate) fn library_search_paths(env_var: &str, default_paths: &[&str]) -> Vec<String> {
    if let Ok(val) = std::env::var(env_var) {
        val.split(':')
            .filter(|s| !s.is_empty())
            .map(String::from)
            .collect()
    } else {
        default_paths.iter().map(|s| s.to_string()).collect()
    }
}

/// Open the first candidate path that loads. Symbol resolution is the caller's: a library that
/// opens but lacks a symbol is an error of that vendor, not a reason to try the next path.
pub(crate) fn open_first(spec: &LibrarySpec) -> Result<Library> {
    let paths = library_search_paths(spec.env_var, spec.default_paths);
    let mut errors = Vec::new();
    let mut last_source = None;
    for path in &paths {
        // SAFETY: opening a shared object runs its initialisers; the paths are the vendor library
        // names (or the operator's override) this crate is configured to load.
        match unsafe { Library::new(path) } {
            Ok(lib) => return Ok(lib),
            Err(err) => {
                errors.push(format!("{path}: {err}"));
                last_source = Some(err);
            }
        }
    }
    match last_source {
        Some(source) => Err(Error::load(
            spec.op,
            LoadError::Library {
                library: spec.library,
                paths: paths.join(", "),
                attempts: errors.join("; "),
                source,
            },
        )),
        None => Err(Error::load(
            spec.op,
            std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("no {} library search paths configured", spec.library),
            ),
        )),
    }
}
