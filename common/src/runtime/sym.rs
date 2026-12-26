//! Page-aligned buffers in OpenSHMEM's symmetric heap.

use openshmem::addr::SymAddr;
use openshmem::env::SYMMETRIC_SIZE;
use openshmem::symheap::{self, AllocMode, HeapConfig, SymMut, SymRef, SymSlice};
use std::ffi::OsStr;
use std::ops::{Deref, DerefMut, Range};

/// The C reference aligns its buffers to a page. The alignment matters: a copy
/// between buffers at different offsets in a page can be several times slower.
const PAGE: usize = 4096;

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
///   setting cannot. A setting that already covers the request is left
///   untouched, and so is an invalid one, which `openshmem::init` refuses.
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
    let size = |name| std::env::var_os(name);
    let shmem = size(SYMMETRIC_SIZE.name);
    let sma = size(SYMMETRIC_SIZE.deprecated);
    if let Some((current, needed)) = too_small(shmem.as_deref(), sma.as_deref(), bytes) {
        if std::env::var("PMIX_RANK").as_deref() == Ok("0") {
            eprintln!(
                "[osu] raising SHMEM_SYMMETRIC_SIZE to cover {bytes} bytes of buffers \
                 ({current} -> {needed} bytes)"
            );
        }
        // SAFETY: as above — pre-init, single-threaded startup.
        unsafe {
            std::env::set_var(SYMMETRIC_SIZE.name, needed.to_string());
        }
    }
}

/// The current and the needed heap size, if the heap that openshmem would
/// create with these values of its two size variables cannot hold `bytes`.
fn too_small(shmem: Option<&OsStr>, sma: Option<&OsStr>, bytes: usize) -> Option<(usize, usize)> {
    let current = HeapConfig::from_values(shmem, sma, AllocMode::Allocate)
        .ok()?
        .size;
    let needed = bytes.saturating_add(HEAP_SLACK);
    (current < needed).then_some((current, needed))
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

#[cfg(test)]
mod tests {
    use super::*;

    /// The heap grows only if it is too small, whichever way openshmem lets the
    /// user give its size.
    #[test]
    fn heap_size_settings_are_read_like_openshmem_does() {
        const MIB: usize = 1 << 20;
        let check = |shmem: Option<&str>, sma: Option<&str>, mib: usize| {
            too_small(shmem.map(OsStr::new), sma.map(OsStr::new), mib * MIB)
                .map(|(current, needed)| (current / MIB, needed / MIB))
        };
        assert_eq!(check(None, None, 63), None);
        assert_eq!(check(None, None, 64), Some((64, 65)));
        assert_eq!(check(Some("128M"), None, 64), None);
        assert_eq!(check(Some("134217728"), None, 64), None);
        assert_eq!(check(Some("2M"), None, 33), Some((2, 34)));
        assert_eq!(check(None, Some("128M"), 64), None);
        assert_eq!(check(Some("2M"), Some("128M"), 64), Some((2, 65)));
        assert_eq!(check(Some("lots"), None, 64), None);
    }
}
