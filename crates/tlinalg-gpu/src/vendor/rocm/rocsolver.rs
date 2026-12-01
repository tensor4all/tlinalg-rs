//! rocSOLVER: library and the `potrf` / `getrf` / `geqrf` entries.

use std::sync::Arc;

use libloading::Library;
use num_complex::{Complex32, Complex64};

use super::hip::symbol;
use super::rocblas::{RocblasFill, RocblasHandle, RocblasHandleRaw};
use super::HipStream;
use crate::vendor::loader::{open_first, LibrarySpec};
use crate::{Error, Result};

const ROCSOLVER_SPEC: LibrarySpec = LibrarySpec {
    library: "rocSOLVER",
    op: "rocm_linalg",
    env_var: "TENFERRO_ROCSOLVER_PATH",
    default_paths: &["librocsolver.so.0", "librocsolver.so"],
};

/// The `info` output of a rocSOLVER routine: a **device** `i32`.
///
/// A routine writes it from a kernel. A host address here makes the GPU fault and the runtime wait
/// forever instead of returning an error, so the pointer class is part of the type.
#[derive(Clone, Copy, Debug)]
pub struct DeviceInfo(*mut i32);

impl DeviceInfo {
    /// Wrap a device pointer to one `i32`.
    ///
    /// # Safety
    /// `ptr` must be device memory of the device the call runs on, valid for one `i32`, and must
    /// not be a host address.
    #[must_use]
    pub unsafe fn from_device_ptr(ptr: *mut i32) -> Self {
        Self(ptr)
    }
}

type PotrfFn<T> =
    unsafe extern "C" fn(RocblasHandleRaw, RocblasFill, i32, *mut T, i32, *mut i32) -> i32;
type GetrfFn<T> =
    unsafe extern "C" fn(RocblasHandleRaw, i32, i32, *mut T, i32, *mut i32, *mut i32) -> i32;
type GeqrfFn<T> = unsafe extern "C" fn(RocblasHandleRaw, i32, i32, *mut T, i32, *mut T) -> i32;

struct Vtable {
    spotrf: PotrfFn<f32>,
    dpotrf: PotrfFn<f64>,
    cpotrf: PotrfFn<Complex32>,
    zpotrf: PotrfFn<Complex64>,
    sgetrf: GetrfFn<f32>,
    dgetrf: GetrfFn<f64>,
    cgetrf: GetrfFn<Complex32>,
    zgetrf: GetrfFn<Complex64>,
    sgeqrf: GeqrfFn<f32>,
    dgeqrf: GeqrfFn<f64>,
    cgeqrf: GeqrfFn<Complex32>,
    zgeqrf: GeqrfFn<Complex64>,
}

impl Vtable {
    /// # Safety
    /// The library must export the documented rocSOLVER ABI.
    unsafe fn load(lib: &Library) -> Result<Self> {
        const L: &str = "rocSOLVER";
        // SAFETY: each type is that symbol's rocSOLVER signature.
        unsafe {
            Ok(Self {
                spotrf: symbol(lib, L, "rocsolver_spotrf")?,
                dpotrf: symbol(lib, L, "rocsolver_dpotrf")?,
                cpotrf: symbol(lib, L, "rocsolver_cpotrf")?,
                zpotrf: symbol(lib, L, "rocsolver_zpotrf")?,
                sgetrf: symbol(lib, L, "rocsolver_sgetrf")?,
                dgetrf: symbol(lib, L, "rocsolver_dgetrf")?,
                cgetrf: symbol(lib, L, "rocsolver_cgetrf")?,
                zgetrf: symbol(lib, L, "rocsolver_zgetrf")?,
                sgeqrf: symbol(lib, L, "rocsolver_sgeqrf")?,
                dgeqrf: symbol(lib, L, "rocsolver_dgeqrf")?,
                cgeqrf: symbol(lib, L, "rocsolver_cgeqrf")?,
                zgeqrf: symbol(lib, L, "rocsolver_zgeqrf")?,
            })
        }
    }
}

/// A loaded rocSOLVER.
pub struct RocsolverLibrary {
    _lib: Library,
    vtable: Vtable,
}

// SAFETY: owns the library and copied function pointers valid while `_lib` lives.
unsafe impl Send for RocsolverLibrary {}
// SAFETY: shared access only reads the immutable vtable.
unsafe impl Sync for RocsolverLibrary {}

impl RocsolverLibrary {
    /// The process-wide rocSOLVER, loaded on first success. A failed load is not cached, and
    /// `TENFERRO_ROCSOLVER_PATH` is read until the first success.
    pub fn load() -> Result<Arc<Self>> {
        static LOADED: std::sync::OnceLock<Arc<RocsolverLibrary>> = std::sync::OnceLock::new();
        if let Some(library) = LOADED.get() {
            return Ok(Arc::clone(library));
        }
        let library = Self::load_uncached()?;
        Ok(Arc::clone(LOADED.get_or_init(|| library)))
    }

    fn load_uncached() -> Result<Arc<Self>> {
        let lib = open_first(&ROCSOLVER_SPEC)?;
        // SAFETY: the vtable declares rocSOLVER's own signatures.
        let vtable = unsafe { Vtable::load(&lib) }?;
        Ok(Arc::new(Self { _lib: lib, vtable }))
    }
}

fn check(status: i32, op: &'static str, call: &'static str) -> Result<()> {
    if status == 0 {
        return Ok(());
    }
    Err(Error::provider_status(op, "rocSOLVER", call, status))
}

macro_rules! potrf {
    ($name:ident, $field:ident, $t:ty, $call:literal) => {
        /// Cholesky factorisation in place; `info` is written on the device.
        ///
        /// # Safety
        /// `a` is a device pointer to an `n x n` column-major matrix with leading dimension `lda`.
        #[allow(clippy::too_many_arguments)]
        pub unsafe fn $name(
            &self,
            handle: &RocblasHandle,
            op: &'static str,
            uplo: RocblasFill,
            n: i32,
            a: *mut $t,
            lda: i32,
            info: DeviceInfo,
        ) -> Result<()> {
            // SAFETY: forwarded to the caller.
            let status = unsafe { (self.vtable.$field)(handle.raw, uplo, n, a, lda, info.0) };
            check(status, op, $call)
        }
    };
}
macro_rules! getrf {
    ($name:ident, $field:ident, $t:ty, $call:literal) => {
        /// LU factorisation with partial pivoting in place; `ipiv` and `info` are device memory.
        ///
        /// # Safety
        /// `a` is a device pointer to an `m x n` column-major matrix, `ipiv` a device pointer to
        /// `min(m, n)` `i32`.
        #[allow(clippy::too_many_arguments)]
        pub unsafe fn $name(
            &self,
            handle: &RocblasHandle,
            op: &'static str,
            m: i32,
            n: i32,
            a: *mut $t,
            lda: i32,
            ipiv: *mut i32,
            info: DeviceInfo,
        ) -> Result<()> {
            // SAFETY: forwarded to the caller.
            let status = unsafe { (self.vtable.$field)(handle.raw, m, n, a, lda, ipiv, info.0) };
            check(status, op, $call)
        }
    };
}
macro_rules! geqrf {
    ($name:ident, $field:ident, $t:ty, $call:literal) => {
        #[allow(clippy::too_many_arguments)]
        /// Householder QR in place; `tau` is device memory for `min(m, n)` scalars. rocSOLVER's
        /// `geqrf` has no `info` output.
        ///
        /// # Safety
        /// `a` is a device pointer to an `m x n` column-major matrix.
        pub unsafe fn $name(
            &self,
            handle: &RocblasHandle,
            op: &'static str,
            m: i32,
            n: i32,
            a: *mut $t,
            lda: i32,
            tau: *mut $t,
        ) -> Result<()> {
            // SAFETY: forwarded to the caller.
            let status = unsafe { (self.vtable.$field)(handle.raw, m, n, a, lda, tau) };
            check(status, op, $call)
        }
    };
}

impl RocsolverLibrary {
    potrf!(spotrf, spotrf, f32, "rocsolver_spotrf");
    potrf!(dpotrf, dpotrf, f64, "rocsolver_dpotrf");
    potrf!(cpotrf, cpotrf, Complex32, "rocsolver_cpotrf");
    potrf!(zpotrf, zpotrf, Complex64, "rocsolver_zpotrf");
    getrf!(sgetrf, sgetrf, f32, "rocsolver_sgetrf");
    getrf!(dgetrf, dgetrf, f64, "rocsolver_dgetrf");
    getrf!(cgetrf, cgetrf, Complex32, "rocsolver_cgetrf");
    getrf!(zgetrf, zgetrf, Complex64, "rocsolver_zgetrf");
    geqrf!(sgeqrf, sgeqrf, f32, "rocsolver_sgeqrf");
    geqrf!(dgeqrf, dgeqrf, f64, "rocsolver_dgeqrf");
    geqrf!(cgeqrf, cgeqrf, Complex32, "rocsolver_cgeqrf");
    geqrf!(zgeqrf, zgeqrf, Complex64, "rocsolver_zgeqrf");
}

/// rocBLAS handle and rocSOLVER library, the pair a host holds for one stream: the ROCm analogue
/// of `vendor::cuda::cusolver::CudaLinalgHandles`.
pub struct RocmLinalgHandles {
    blas: RocblasHandle,
    solver: Arc<RocsolverLibrary>,
}

impl std::fmt::Debug for RocmLinalgHandles {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RocmLinalgHandles").finish_non_exhaustive()
    }
}

impl RocmLinalgHandles {
    /// Load rocBLAS and rocSOLVER and create the handle.
    pub fn load() -> Result<Self> {
        Ok(Self {
            blas: RocblasHandle::load()?,
            solver: RocsolverLibrary::load()?,
        })
    }

    /// Bind to a stream.
    #[allow(clippy::not_unsafe_ptr_arg_deref)]
    pub fn set_stream(&self, stream: HipStream, op: &'static str) -> Result<()> {
        self.blas.set_stream(stream, op)
    }

    /// The rocBLAS handle (also the handle rocSOLVER takes).
    #[must_use]
    pub fn rocblas(&self) -> &RocblasHandle {
        &self.blas
    }

    /// The rocSOLVER routines.
    #[must_use]
    pub fn rocsolver(&self) -> &RocsolverLibrary {
        &self.solver
    }
}
