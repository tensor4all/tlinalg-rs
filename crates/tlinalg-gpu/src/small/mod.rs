//! Explicit compact CUDA QR/LQ for heterogeneous batches. No vendor fallback.
//!
//! The host supplies the effective dynamic shared-memory limit of the prepared
//! function and owns the stream, allocations, upload and launch binding.
//! Offsets and capacities are in elements of the selected type. Input is finite
//! and compact column-major. Zero the triangular factor's output before enqueue.
//!
//! Table format derived from Ryo-wtnb11/symtn-rs, symtn-dense/src/cuda_small_factor_table.rs
//! at f830579b068721c446fb6e4bb6d667f877dbf4cc. Copyright (c) 2026 Ryo-wtnb11.
//! See LICENSE-SYMTN-MIT. Only compact QR and its transpose are supported here.

use std::cmp::Reverse;

/// Scalar representation of every matrix in one launch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scalar {
    /// Real single precision.
    F32,
    /// Real double precision.
    F64,
    /// Interleaved complex single precision.
    C32,
    /// Interleaved complex double precision.
    C64,
}

impl Scalar {
    fn bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F64 | Self::C32 => 8,
            Self::C64 => 16,
        }
    }
}

/// A stored M by N matrix. LQ callers also pass the original, untransposed dimensions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Job {
    /// Stored rows.
    pub rows: usize,
    /// Stored columns.
    pub cols: usize,
    /// Input offset.
    pub src: usize,
    /// Q offset (M by k for QR, k by N for LQ).
    pub q: usize,
    /// R (k by N) or L (M by k) offset, where k = min(M, N).
    pub triangular: usize,
}

/// Role of a device allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Operand {
    /// Input.
    Source,
    /// Orthogonal or unitary factor.
    Q,
    /// Upper or lower trapezoidal factor.
    Triangular,
}

/// Why a job cannot run.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Rejection {
    /// Empty matrices are not dispatched.
    #[error("zero matrix dimension")]
    Empty,
    /// An index or size exceeds the kernel's representation.
    #[error("index or byte size overflow")]
    Overflow,
    /// The shape needs more dynamic shared memory than available.
    #[error("requires {required} shared bytes, limit {limit}")]
    SharedMemory {
        /// Bytes required by one block.
        required: usize,
        /// Available dynamic bytes per block.
        limit: u32,
    },
    /// The matrix extends past the allocation.
    #[error("{0:?} range exceeds capacity")]
    Bounds(Operand),
    /// An output conflicts with another original job index.
    #[error("{0:?} overlaps job {1}")]
    Overlap(Operand, usize),
}

/// Limits and allocation identities supplied by the host.
#[derive(Clone, Copy, Debug)]
pub struct Allocation {
    /// Identity of the whole allocation, including for subviews.
    pub id: u64,
    /// Capacity from the address passed to the kernel.
    pub elements: usize,
}

/// Operand metadata in kernel argument order, including for LQ.
#[derive(Clone, Copy, Debug)]
pub struct Buffers {
    /// Input.
    pub src: Allocation,
    /// Q.
    pub q: Allocation,
    /// R or L.
    pub triangular: Allocation,
}

/// Validated device table for a single asynchronous upload and launch.
#[derive(Debug)]
pub struct Launch {
    words: Vec<i64>,
    /// Type of the kernel to enqueue.
    pub scalar: Scalar,
    /// Dynamic shared bytes per block.
    pub shared_bytes: u32,
    /// Number of 256-thread blocks.
    pub blocks: u32,
}

impl Launch {
    /// Upload to a separate 8-byte aligned device allocation before the kernel.
    /// Keep the host staging memory alive until the upload completes.
    pub fn words(&self) -> &[i64] {
        &self.words
    }
}

/// A batch is rejected before submission or the host fails to enqueue it.
#[derive(Debug, thiserror::Error)]
pub enum BatchError<E> {
    /// Jobs are reported in input order, independent of launch order.
    #[error("invalid jobs: {0:?}")]
    Invalid(Vec<(usize, Rejection)>),
    /// Operands must occupy distinct allocations.
    #[error("source, Q and triangular output must use separate allocations")]
    Aliased,
    /// Grid or table cannot be represented.
    #[error("batch too large")]
    TooLarge,
    /// Host upload or kernel launch failed.
    #[error("enqueue failed: {0}")]
    Enqueue(E),
}

/// Required device table capacity in i64 words, or None for an unsupported grid.
pub fn table_words(count: usize) -> Option<usize> {
    if count == 0 {
        return Some(0);
    }
    if count > i32::MAX as usize {
        return None;
    }
    let words = count.checked_mul(10)?.checked_add(4)?;
    (words <= isize::MAX as usize / 8).then_some(words)
}

/// Per-job shape check shared by compact QR and LQ. Returns bytes in caller order.
/// Output bounds and aliasing are checked separately at submission.
pub fn eligibility(
    jobs: &[Job],
    scalar: Scalar,
    limit: u32,
) -> impl Iterator<Item = Result<u32, Rejection>> + '_ {
    jobs.iter().map(move |job| {
        let (m, n) = (job.rows, job.cols);
        if m == 0 || n == 0 {
            return Err(Rejection::Empty);
        }
        let elements = m.checked_mul(n).ok_or(Rejection::Overflow)?;
        // The device uses signed int loop counters incremented by up to 256.
        if elements > i32::MAX as usize - 256 {
            return Err(Rejection::Overflow);
        }
        let required = elements
            .checked_add(2 * m.min(n))
            .and_then(|x| x.checked_mul(scalar.bytes()))
            .and_then(|x| x.checked_add(256))
            .ok_or(Rejection::Overflow)?;
        if required > limit as usize {
            return Err(Rejection::SharedMemory { required, limit });
        }
        Ok(required as u32)
    })
}

/// Submit compact QR. The host callback receives one owned table for the entire
/// batch and must enqueue on the caller's stream. Retain all device buffers until
/// completion. Success indicates submission only. An empty batch is a no-op.
///
/// # Errors
/// Returns all invalid job indices, allocation or grid errors before enqueue,
/// or the host's submission error.
pub fn qr_batched<E>(
    jobs: &[Job],
    scalar: Scalar,
    limit: u32,
    buffers: Buffers,
    enqueue: impl FnOnce(Launch) -> Result<(), E>,
) -> Result<(), BatchError<E>> {
    submit(jobs, scalar, limit, buffers, false, enqueue)
}

/// Submit compact LQ via QR of the ordinary transpose. The binding still takes
/// Q first and L second. See [qr_batched] for ownership and completion rules.
///
/// # Errors
/// Returns validation or submission errors as in [qr_batched].
pub fn lq_batched<E>(
    jobs: &[Job],
    scalar: Scalar,
    limit: u32,
    buffers: Buffers,
    enqueue: impl FnOnce(Launch) -> Result<(), E>,
) -> Result<(), BatchError<E>> {
    submit(jobs, scalar, limit, buffers, true, enqueue)
}

fn submit<E>(
    jobs: &[Job],
    scalar: Scalar,
    limit: u32,
    buffers: Buffers,
    transpose: bool,
    enqueue: impl FnOnce(Launch) -> Result<(), E>,
) -> Result<(), BatchError<E>> {
    if jobs.is_empty() {
        return Ok(());
    }
    let len = table_words(jobs.len()).ok_or(BatchError::TooLarge)?;
    let Buffers { src, q, triangular } = buffers;
    if src.id == q.id || src.id == triangular.id || q.id == triangular.id {
        return Err(BatchError::Aliased);
    }
    let mut words = Vec::with_capacity(len);
    words.extend([jobs.len() as i64, 30, 0, i64::from(transpose)]);
    let mut order = Vec::with_capacity(jobs.len());
    let mut outputs = [
        Vec::with_capacity(jobs.len()),
        Vec::with_capacity(jobs.len()),
    ];
    let mut errors = Vec::new();
    for (i, (job, size)) in jobs
        .iter()
        .zip(eligibility(jobs, scalar, limit))
        .enumerate()
    {
        let bytes = match size {
            Ok(bytes) => bytes,
            Err(e) => {
                errors.push((i, e));
                continue;
            }
        };
        let (m, n) = if transpose {
            (job.cols, job.rows)
        } else {
            (job.rows, job.cols)
        };
        let k = m.min(n);
        for (slot, (role, offset, count, capacity)) in [
            (Operand::Q, job.q, m * k, q.elements),
            (
                Operand::Triangular,
                job.triangular,
                k * n,
                triangular.elements,
            ),
            (Operand::Source, job.src, m * n, src.elements),
        ]
        .into_iter()
        .enumerate()
        {
            match offset.checked_add(count) {
                Some(end) if end <= isize::MAX as usize / scalar.bytes() => {
                    if end > capacity {
                        errors.push((i, Rejection::Bounds(role)));
                    } else if let Some(ranges) = outputs.get_mut(slot) {
                        ranges.push((offset, end, i));
                    }
                }
                _ => errors.push((i, Rejection::Overflow)),
            }
        }
        words.extend([
            job.src as i64,
            m as i64,
            n as i64,
            job.q as i64,
            job.triangular as i64,
            0,
            0,
            0,
        ]);
        order.push((Reverse(bytes), i));
    }
    for (role, mut ranges) in [Operand::Q, Operand::Triangular].into_iter().zip(outputs) {
        ranges.sort_unstable();
        let mut previous = (0, 0);
        for (start, end, i) in ranges {
            if start < previous.0 {
                errors.push((i, Rejection::Overlap(role, previous.1)));
                errors.push((previous.1, Rejection::Overlap(role, i)));
            }
            if end > previous.0 {
                previous = (end, i);
            }
        }
    }
    if !errors.is_empty() {
        errors.sort_by_key(|e| e.0);
        return Err(BatchError::Invalid(errors));
    }
    order.sort_unstable();
    let (Reverse(shared_bytes), _) = order[0];
    words[2] = i64::from(shared_bytes);
    words.extend(order.into_iter().map(|(_, i)| i as i64));
    words.resize(len, 0);
    enqueue(Launch {
        words,
        scalar,
        shared_bytes,
        blocks: jobs.len() as u32,
    })
    .map_err(BatchError::Enqueue)
}
