//! The HIP runtime, for the device-count and version queries only. Memory, streams and launches
//! belong to the host's runtime crate; this crate takes pointers and streams from it.

use std::sync::Arc;

use libloading::Library;

use crate::vendor::loader::{open_first, LibrarySpec, LoadError};
use crate::{Error, Result};

const HIP_SPEC: LibrarySpec = LibrarySpec {
    library: "HIP runtime",
    op: "rocm_linalg",
    env_var: "TENFERRO_HIP_PATH",
    default_paths: &["libamdhip64.so.7", "libamdhip64.so.6", "libamdhip64.so"],
};

type GetDeviceCountFn = unsafe extern "C" fn(*mut i32) -> i32;
type RuntimeGetVersionFn = unsafe extern "C" fn(*mut i32) -> i32;

/// A loaded HIP runtime.
pub struct HipLibrary {
    _lib: Library,
    get_device_count: GetDeviceCountFn,
    runtime_get_version: RuntimeGetVersionFn,
}

// SAFETY: the struct owns the loaded library and plain function pointers that stay valid while
// `_lib` lives; the functions are thread-safe by the HIP runtime's contract.
unsafe impl Send for HipLibrary {}
// SAFETY: shared access only reads the immutable function pointers.
unsafe impl Sync for HipLibrary {}

/// Resolve `name` from `lib` as a function pointer of type `F`.
///
/// # Safety
/// `F` must be the symbol's real signature.
pub(super) unsafe fn symbol<F: Copy>(
    lib: &Library,
    library: &'static str,
    name: &'static str,
) -> Result<F> {
    let c_name = format!("{name}\0");
    // SAFETY: forwarded to the caller.
    match unsafe { lib.get::<F>(c_name.as_bytes()) } {
        Ok(sym) => Ok(*sym),
        Err(source) => Err(Error::load(
            "rocm_linalg",
            LoadError::Symbol {
                library,
                name: name.to_owned(),
                source,
            },
        )),
    }
}

impl HipLibrary {
    /// The process-wide HIP runtime, loaded on first success. A failed load is not cached.
    pub fn load() -> Result<Arc<Self>> {
        static LOADED: std::sync::OnceLock<Arc<HipLibrary>> = std::sync::OnceLock::new();
        if let Some(library) = LOADED.get() {
            return Ok(Arc::clone(library));
        }
        let library = Self::load_uncached()?;
        Ok(Arc::clone(LOADED.get_or_init(|| library)))
    }

    fn load_uncached() -> Result<Arc<Self>> {
        let lib = open_first(&HIP_SPEC)?;
        // SAFETY: both are declared with their HIP signatures.
        let (get_device_count, runtime_get_version) = unsafe {
            (
                symbol::<GetDeviceCountFn>(&lib, "HIP runtime", "hipGetDeviceCount")?,
                symbol::<RuntimeGetVersionFn>(&lib, "HIP runtime", "hipRuntimeGetVersion")?,
            )
        };
        Ok(Arc::new(Self {
            _lib: lib,
            get_device_count,
            runtime_get_version,
        }))
    }

    /// Number of AMD devices HIP sees. A machine with the runtime installed but no AMD device
    /// answers `Ok(0)`: `hipErrorNoDevice` (100) and `hipErrorInvalidDevice` (101) are "none", not a
    /// failure.
    pub fn device_count(&self) -> Result<i32> {
        let mut n = 0i32;
        // SAFETY: `n` is a valid out pointer.
        let status = unsafe { (self.get_device_count)(&mut n) };
        match status {
            0 => Ok(n),
            100 | 101 => Ok(0),
            status => Err(Error::provider_status(
                "rocm_linalg",
                "HIP runtime",
                "hipGetDeviceCount",
                status,
            )),
        }
    }

    /// `hipRuntimeGetVersion` as the HIP-encoded integer (`major * 10_000_000 + minor * 100_000 +
    /// patch`), or 0 when the call fails.
    #[must_use]
    pub fn runtime_version(&self) -> i32 {
        let mut v = 0i32;
        // SAFETY: `v` is a valid out pointer.
        let status = unsafe { (self.runtime_get_version)(&mut v) };
        if status == 0 {
            v
        } else {
            0
        }
    }

    /// The runtime version as `major.minor`, for messages.
    #[must_use]
    pub fn runtime_version_string(&self) -> String {
        let v = self.runtime_version();
        format!("{}.{}", v / 10_000_000, v / 100_000 % 100)
    }
}
