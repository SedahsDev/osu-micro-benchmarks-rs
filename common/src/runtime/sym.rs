//! Page-aligned buffers in OpenSHMEM's symmetric heap.

use openshmem::addr::SymAddr;
use openshmem::symheap::{self, SymMut, SymRef, SymSlice};
use std::ops::{Deref, DerefMut, Range};

/// The C reference aligns its buffers to a page. The alignment matters: a copy
/// between buffers at different offsets in a page can be several times slower.
const PAGE: usize = 4096;

/// openshmem's default symmetric heap size, mirrored so the reservation
/// below never shrinks it (`SHMEM_SYMMETRIC_SIZE` overrides it; see
/// `openshmem::symheap::SymHeap::new`).
const DEFAULT_HEAP_SIZE: usize = 64 * 1024 * 1024;

/// Headroom on top of the requested allocation for page alignment and small
/// extra buffers.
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
        if std::env::var("PMIX_RANK").as_deref() == Ok("0") {
            eprintln!(
                "[osu] raising SHMEM_SYMMETRIC_SIZE to cover {bytes} bytes of buffers \
                 ({current} -> {needed} bytes)"
            );
        }
        // SAFETY: as above — pre-init, single-threaded startup.
        unsafe {
            std::env::set_var("SHMEM_SYMMETRIC_SIZE", needed.to_string());
        }
    }
}

/// A page-aligned buffer in the symmetric heap.
///
/// Every rank must allocate the same buffers in the same order. Then a buffer
/// has the same [`addr`](Self::addr) on all ranks, which is how RMA
/// addresses a peer's copy.
pub struct SymBuffer {
    memory: SymSlice<u8>,
    start: usize,
    len: usize,
}

impl SymBuffer {
    /// Allocate `len` bytes. Needs an [`OsUContext`](crate::runtime::OsUContext).
    pub fn alloc(len: usize) -> Self {
        let memory = symheap::malloc_slice::<u8>(len + PAGE).unwrap_or_else(|error| {
            panic!(
                "no room for a buffer of {len} bytes in the symmetric heap ({error}). \
                 Set SHMEM_SYMMETRIC_SIZE to a larger number of bytes"
            )
        });
        let start = memory.as_ptr().addr().wrapping_neg() % PAGE;
        Self { memory, start, len }
    }

    fn range(&self, range: Range<usize>) -> Range<usize> {
        assert!(range.end <= self.len, "{range:?} is outside {}", self.len);
        self.start + range.start..self.start + range.end
    }

    /// The address of this buffer on every rank.
    pub fn addr(&self) -> SymAddr {
        self.addr_at(0)
    }

    /// The address of the byte at `offset` on every rank.
    pub fn addr_at(&self, offset: usize) -> SymAddr {
        self.memory.sym_addr_at(self.start + offset)
    }

    /// Part of this rank's copy, as the source of an operation.
    pub fn sym(&self, range: Range<usize>) -> SymRef<'_, u8> {
        self.memory.sym(self.range(range))
    }

    /// Part of this rank's copy, as the destination of an operation.
    pub fn sym_mut(&mut self, range: Range<usize>) -> SymMut<'_, u8> {
        let range = self.range(range);
        self.memory.sym_mut(range)
    }
}

impl Deref for SymBuffer {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        &self.memory[self.range(0..self.len)]
    }
}

impl DerefMut for SymBuffer {
    fn deref_mut(&mut self) -> &mut [u8] {
        let range = self.range(0..self.len);
        &mut self.memory[range]
    }
}
