//! Symmetric-heap helpers for one-sided RMA windows.
//!
//! One-sided benchmarks allocate their RMA target windows from OpenSHMEM's
//! symmetric heap ([`openshmem::symheap::malloc`] + a local write pointer
//! via [`openshmem::symheap::malloc_local_ptr`]), addressing peers by byte
//! offset from the heap base — the same address arithmetic every openshmem
//! RMA operation uses internally.

use openshmem::symheap::{self, SymPtr};

/// openshmem's default symmetric heap size, mirrored so the reservation
/// below never shrinks it (`SHMEM_SYMMETRIC_SIZE` overrides it; see
/// `openshmem::symheap::SymHeap::new`).
const DEFAULT_HEAP_SIZE: usize = 64 * 1024 * 1024;

/// Headroom on top of the requested allocation so the heap always has slack
/// for the 8-byte allocation rounding and any small extra buffers.
const HEAP_SLACK: usize = 1024 * 1024;

/// Reserve symmetric-heap room before [`openshmem::init`].
///
/// * `SHMEM_SYMMETRIC_HEAP_ALLOCATE` is forced to `ucx` when unset, so the
///   heap is a UCX-allocated segment (`UCP_MEM_MAP_ALLOCATE |
///   UCP_MEM_MAP_SYMMETRIC_RKEY`): required for cross-process reachability
///   on transports without RDMA (sysv/posix hosts), and harmless on RDMA
///   hosts — the gups-rs pattern. An explicit user setting (including the
///   private-heap default) is honored as-is.
/// * `SHMEM_SYMMETRIC_SIZE` is raised to cover `bytes` when the current
///   setting cannot. An explicit user setting that already covers the
///   request is left untouched.
///
/// Both variables are read once inside `openshmem::init`, so this must be
/// called before it.
pub fn reserve_symmetric_heap(bytes: usize) {
    // SAFETY: process-global environment mutation, performed before any
    // threads exist and before openshmem::init reads the variables; the
    // benchmarks are single-threaded at startup by construction.
    unsafe {
        if std::env::var(symheap::SYMMETRIC_HEAP_ALLOCATE_ENV).is_err() {
            std::env::set_var(symheap::SYMMETRIC_HEAP_ALLOCATE_ENV, "ucx");
        }
    }
    if bytes == 0 {
        return;
    }
    let needed = bytes.saturating_add(HEAP_SLACK);
    let current = std::env::var("SHMEM_SYMMETRIC_SIZE")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(DEFAULT_HEAP_SIZE);
    if current < needed {
        eprintln!(
            "[osu] raising SHMEM_SYMMETRIC_SIZE to cover the {bytes}-byte window \
             ({current} -> {needed} bytes)"
        );
        // SAFETY: as above — pre-init, single-threaded startup.
        unsafe {
            std::env::set_var("SHMEM_SYMMETRIC_SIZE", needed.to_string());
        }
    }
}

/// A symmetric allocation usable as a one-sided RMA window.
///
/// The allocation is symmetric: the same byte offset from the heap base
/// addresses this PE's copy and every peer's copy, which is exactly how the
/// RMA operations address the remote window (`dst_offset = window.offset()
/// + within-window offset`).
pub struct SymWindow {
    ptr: SymPtr,
    len: usize,
    offset: usize,
    local: *mut u8,
}

impl SymWindow {
    /// Allocate a `len`-byte window from the symmetric heap.
    ///
    /// Requires an initialized OpenSHMEM runtime
    /// ([`crate::runtime::OsUContext::init_with_heap`]); the reservation
    /// made there is what guarantees the allocation fits.
    pub fn alloc(len: usize) -> Self {
        let ptr = symheap::malloc(len)
            .unwrap_or_else(|error| panic!("symmetric window malloc failed: {error}"));
        let offset = ptr
            .offset_from(
                symheap::heap_base()
                    .unwrap_or_else(|error| panic!("symmetric heap base failed: {error}")),
            )
            .unwrap_or_else(|error| panic!("symmetric window offset failed: {error}"));
        let local = symheap::malloc_local_ptr(ptr)
            .unwrap_or_else(|error| panic!("symmetric window local pointer failed: {error}"));
        Self {
            ptr,
            len,
            offset,
            local,
        }
    }

    /// This window's byte offset in the symmetric heap — identical on every
    /// PE, so the same value addresses any peer's window copy.
    pub fn offset(&self) -> usize {
        self.offset
    }

    /// The window's length in bytes.
    pub fn len(&self) -> usize {
        self.len
    }

    /// True when the window is a zero-length allocation.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// This PE's local view of the window, for initialization and reads.
    pub fn local(&self) -> &[u8] {
        // SAFETY: `local` is the process-local pointer of this PE's own heap
        // allocation, valid while the OpenSHMEM runtime lives; the window
        // owns the allocation and hands out only one view at a time.
        unsafe { std::slice::from_raw_parts(self.local, self.len) }
    }

    /// This PE's local, mutable view of the window, for initialization.
    pub fn local_mut(&mut self) -> &mut [u8] {
        // SAFETY: as `local`, with the mutable view confined to this call.
        unsafe { std::slice::from_raw_parts_mut(self.local, self.len) }
    }
}

impl Drop for SymWindow {
    fn drop(&mut self) {
        // Best-effort: the heap is reclaimed wholesale at finalize anyway.
        let _ = symheap::free(self.ptr);
    }
}
