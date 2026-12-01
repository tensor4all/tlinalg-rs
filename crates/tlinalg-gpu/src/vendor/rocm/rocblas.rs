//! rocBLAS: library, handle and GEMM.

use std::ffi::c_void;
use std::fmt;
use std::sync::Arc;

use libloading::Library;
use num_complex::{Complex32, Complex64};

use super::hip::symbol;
use super::HipStream;
use crate::vendor::loader::{open_first, LibrarySpec};
use crate::{Error, Result};

const ROCBLAS_SPEC: LibrarySpec = LibrarySpec {
    library: "rocBLAS",
    op: "rocm_linalg",
    env_var: "TENFERRO_ROCBLAS_PATH",
    default_paths: &["librocblas.so.5", "librocblas.so.4", "librocblas.so"],
};

/// `rocblas_handle`.
pub type RocblasHandleRaw = *mut c_void;
type RocblasStatus = i32;
const ROCBLAS_STATUS_SUCCESS: RocblasStatus = 0;

/// `rocblas_operation`.
#[repr(i32)]
#[derive(Clone, Copy, Debug)]
pub enum RocblasOperation {
    /// No transpose.
    N = 111,
    /// Transpose.
    T = 112,
    /// Conjugate transpose.
    C = 113,
}

/// `rocblas_fill`.
#[repr(i32)]
#[derive(Clone, Copy, Debug)]
pub enum RocblasFill {
    /// Upper triangle.
    Upper = 121,
    /// Lower triangle.
    Lower = 122,
}

/// `rocblas_pointer_mode`: where scalar arguments (`alpha`, `beta`) are read from.
#[repr(i32)]
#[derive(Clone, Copy, Debug)]
pub enum RocblasPointerMode {
    /// Scalars are host values. The rocBLAS default, and what the `*gemm` wrappers here assume.
    Host = 0,
    /// Scalars are device pointers.
    Device = 1,
}

type CreateFn = unsafe extern "C" fn(*mut RocblasHandleRaw) -> RocblasStatus;
type DestroyFn = unsafe extern "C" fn(RocblasHandleRaw) -> RocblasStatus;
type SetStreamFn = unsafe extern "C" fn(RocblasHandleRaw, HipStream) -> RocblasStatus;
type SetPointerModeFn = unsafe extern "C" fn(RocblasHandleRaw, RocblasPointerMode) -> RocblasStatus;
type GetVersionStringFn = unsafe extern "C" fn(*mut std::os::raw::c_char, usize) -> RocblasStatus;
type GemmFn<T> = unsafe extern "C" fn(
    RocblasHandleRaw,
    RocblasOperation,
    RocblasOperation,
    i32,
    i32,
    i32,
    *const T,
    *const T,
    i32,
    *const T,
    i32,
    *const T,
    *mut T,
    i32,
) -> RocblasStatus;

struct Vtable {
    create: CreateFn,
    destroy: DestroyFn,
    set_stream: SetStreamFn,
    set_pointer_mode: SetPointerModeFn,
    get_version_string: GetVersionStringFn,
    sgemm: GemmFn<f32>,
    dgemm: GemmFn<f64>,
    cgemm: GemmFn<Complex32>,
    zgemm: GemmFn<Complex64>,
}

impl Vtable {
    /// # Safety
    /// The library must export the documented rocBLAS ABI.
    unsafe fn load(lib: &Library) -> Result<Self> {
        const L: &str = "rocBLAS";
        // SAFETY: each type is that symbol's rocBLAS signature.
        unsafe {
            Ok(Self {
                create: symbol(lib, L, "rocblas_create_handle")?,
                destroy: symbol(lib, L, "rocblas_destroy_handle")?,
                set_stream: symbol(lib, L, "rocblas_set_stream")?,
                set_pointer_mode: symbol(lib, L, "rocblas_set_pointer_mode")?,
                get_version_string: symbol(lib, L, "rocblas_get_version_string")?,
                sgemm: symbol(lib, L, "rocblas_sgemm")?,
                dgemm: symbol(lib, L, "rocblas_dgemm")?,
                cgemm: symbol(lib, L, "rocblas_cgemm")?,
                zgemm: symbol(lib, L, "rocblas_zgemm")?,
            })
        }
    }
}

/// A loaded rocBLAS.
pub struct RocblasLibrary {
    _lib: Library,
    vtable: Vtable,
}

// SAFETY: owns the library and copied function pointers valid while `_lib` lives.
unsafe impl Send for RocblasLibrary {}
// SAFETY: shared access only reads the immutable vtable.
unsafe impl Sync for RocblasLibrary {}

impl RocblasLibrary {
    /// The process-wide rocBLAS, loaded on first success. A failed load is not cached, and
    /// `TENFERRO_ROCBLAS_PATH` is read until the first success.
    pub fn load() -> Result<Arc<Self>> {
        static LOADED: std::sync::OnceLock<Arc<RocblasLibrary>> = std::sync::OnceLock::new();
        if let Some(library) = LOADED.get() {
            return Ok(Arc::clone(library));
        }
        let library = Self::load_uncached()?;
        Ok(Arc::clone(LOADED.get_or_init(|| library)))
    }

    fn load_uncached() -> Result<Arc<Self>> {
        let lib = open_first(&ROCBLAS_SPEC)?;
        // SAFETY: the vtable declares rocBLAS's own signatures.
        let vtable = unsafe { Vtable::load(&lib) }?;
        Ok(Arc::new(Self { _lib: lib, vtable }))
    }

    /// The library's version string, for example `5.2.0.70204-93`.
    pub fn version_string(&self) -> Result<String> {
        let mut buf = [0 as std::os::raw::c_char; 128];
        // SAFETY: `buf` is a writable buffer of the stated length.
        let status = unsafe { (self.vtable.get_version_string)(buf.as_mut_ptr(), buf.len()) };
        self.check_status(status, "rocm_linalg", "rocblas_get_version_string")?;
        // SAFETY: rocBLAS NUL-terminates within the given length on success.
        Ok(unsafe { std::ffi::CStr::from_ptr(buf.as_ptr()) }
            .to_string_lossy()
            .into_owned())
    }

    pub(super) fn check_status(
        &self,
        status: RocblasStatus,
        op: &'static str,
        call: &'static str,
    ) -> Result<()> {
        if status == ROCBLAS_STATUS_SUCCESS {
            return Ok(());
        }
        Err(Error::provider_status(op, "rocBLAS", call, status))
    }
}

/// A rocBLAS handle. rocSOLVER routines take this same handle.
pub struct RocblasHandle {
    pub(super) lib: Arc<RocblasLibrary>,
    pub(super) raw: RocblasHandleRaw,
}

// SAFETY: a handle may move between threads; concurrent use of one handle is the caller's to
// serialise, as for cuBLAS (the type is `Send`, not `Sync`).
unsafe impl Send for RocblasHandle {}

impl fmt::Debug for RocblasHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RocblasHandle").finish_non_exhaustive()
    }
}

macro_rules! gemm {
    ($name:ident, $field:ident, $t:ty, $call:literal) => {
        /// `C = alpha * op(A) * op(B) + beta * C`, column-major, with host `alpha` and `beta`
        /// (pointer mode [`RocblasPointerMode::Host`]).
        ///
        /// # Safety
        /// `a`, `b`, `c` are device pointers with the extents and leading dimensions the call
        /// states, valid on the stream bound to this handle.
        #[allow(clippy::too_many_arguments)]
        pub unsafe fn $name(
            &self,
            op: &'static str,
            trans_a: RocblasOperation,
            trans_b: RocblasOperation,
            m: i32,
            n: i32,
            k: i32,
            alpha: $t,
            a: *const $t,
            lda: i32,
            b: *const $t,
            ldb: i32,
            beta: $t,
            c: *mut $t,
            ldc: i32,
        ) -> Result<()> {
            self.set_pointer_mode(RocblasPointerMode::Host, op)?;
            // SAFETY: forwarded to the caller; the scalars outlive the call.
            let status = unsafe {
                (self.lib.vtable.$field)(
                    self.raw, trans_a, trans_b, m, n, k, &alpha, a, lda, b, ldb, &beta, c, ldc,
                )
            };
            self.lib.check_status(status, op, $call)
        }
    };
}

impl RocblasHandle {
    /// Create a handle on the process-wide rocBLAS.
    pub fn load() -> Result<Self> {
        let lib = RocblasLibrary::load()?;
        let mut raw: RocblasHandleRaw = std::ptr::null_mut();
        // SAFETY: `raw` is a valid out pointer.
        let status = unsafe { (lib.vtable.create)(&mut raw) };
        lib.check_status(status, "rocm_linalg", "rocblas_create_handle")?;
        Ok(Self { lib, raw })
    }

    /// The library this handle was created on.
    #[must_use]
    pub fn library(&self) -> &Arc<RocblasLibrary> {
        &self.lib
    }

    /// Bind the handle to a stream. The stream is stored, not dereferenced, by this crate.
    #[allow(clippy::not_unsafe_ptr_arg_deref)]
    pub fn set_stream(&self, stream: HipStream, op: &'static str) -> Result<()> {
        // SAFETY: `raw` is a live handle; the stream is the host's.
        let status = unsafe { (self.lib.vtable.set_stream)(self.raw, stream) };
        self.lib.check_status(status, op, "rocblas_set_stream")
    }

    /// Choose where scalars are read from.
    pub fn set_pointer_mode(&self, mode: RocblasPointerMode, op: &'static str) -> Result<()> {
        // SAFETY: `raw` is a live handle.
        let status = unsafe { (self.lib.vtable.set_pointer_mode)(self.raw, mode) };
        self.lib
            .check_status(status, op, "rocblas_set_pointer_mode")
    }

    gemm!(sgemm, sgemm, f32, "rocblas_sgemm");
    gemm!(dgemm, dgemm, f64, "rocblas_dgemm");
    gemm!(cgemm, cgemm, Complex32, "rocblas_cgemm");
    gemm!(zgemm, zgemm, Complex64, "rocblas_zgemm");
}

impl Drop for RocblasHandle {
    fn drop(&mut self) {
        // SAFETY: `raw` is a live handle, destroyed once.
        let status = unsafe { (self.lib.vtable.destroy)(self.raw) };
        if status != ROCBLAS_STATUS_SUCCESS {
            eprintln!("tenferro-linalg: rocblas_destroy_handle returned status {status}");
        }
    }
}
