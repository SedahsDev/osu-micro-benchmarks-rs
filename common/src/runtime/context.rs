//! `OsUContext` — the OpenSHMEM process context and the OSU collective veneer.
//!
//! The context owns exactly one OpenSHMEM lifecycle per process:
//! [`OsUContext::init`] bootstraps PMIx, UCX, the symmetric heap, and the UCC
//! team behind [`openshmem::init`], and `Drop` runs [`openshmem::finalize`]
//! (collectives runtime first, then endpoints, heap, and PMIx — the
//! fence-ordered teardown openshmem enforces).
//!
//! The collective methods are a thin veneer over `openshmem::coll`. Ops that
//! take a reduction operand in openshmem (`reduce`, `reduce_rooted`,
//! `reduce_scatter`) are not callable here: their `ucc::UccReductionOp`
//! operand type is not re-exported by openshmem, and this workspace must not
//! name the binding crates. Reductions are instead expressed over the
//! nameable surface — allgather/gather plus a local combine — the same
//! expression the previous tag fallback used (see the port notes in the PR).

use openshmem::coll;

use crate::runtime::request::OsURequest;
use crate::runtime::sym;

/// Unified OSU benchmark context over OpenSHMEM.
///
/// Created once at startup and dropped when the benchmark exits; `Drop`
/// finalizes OpenSHMEM.
///
/// ## Usage
///
/// ```rust,ignore
/// let ctx = OsUContext::init();
/// let partner = 1 - ctx.rank();
/// ctx.barrier();
/// // ... openshmem rma / coll operations ...
/// drop(ctx); // finalizes OpenSHMEM
/// ```
pub struct OsUContext {
    rank: usize,
    size: usize,
}

impl OsUContext {
    /// Initialize OpenSHMEM with openshmem's default symmetric heap.
    pub fn init() -> Self {
        Self::init_with_heap(0)
    }

    /// Initialize OpenSHMEM, first reserving room for a symmetric allocation
    /// of at least `bytes` bytes (0 keeps openshmem's default heap size).
    ///
    /// One-sided benchmarks call this with their window size so the
    /// symmetric heap is guaranteed to hold the RMA target buffers.
    pub fn init_with_heap(bytes: usize) -> Self {
        // Binaries REQUIRE a PMIx launcher: openshmem's bootstrap is
        // PMIx-native (worker addresses and heap rkeys are exchanged via
        // PMIx KVS) and there is no standalone fallback. Fail loudly
        // instead of silently benchmarking nothing (the gups-rs pattern).
        if std::env::var("PMIX_RANK").is_err() {
            eprintln!(
                "osu binaries must be launched under a PMIx launcher (e.g. prterun -np 2 <bin>)."
            );
            eprintln!("PMIX_RANK is not set, so no job rank could be determined.");
            std::process::exit(1);
        }
        sym::reserve_symmetric_heap(bytes);
        openshmem::init::init().unwrap_or_else(|error| panic!("OpenSHMEM init failed: {error}"));
        let rank = openshmem::init::my_pe()
            .unwrap_or_else(|error| panic!("shmem_my_pe failed: {error}"))
            as usize;
        let size =
            openshmem::init::n_pes().unwrap_or_else(|error| panic!("shmem_n_pes failed: {error}"));
        eprintln!("[osu] OpenSHMEM ready (pe={rank}, npes={size})");
        Self { rank, size }
    }

    /// Get the rank of this process.
    pub fn rank(&self) -> usize {
        self.rank
    }

    /// Get the total number of processes.
    pub fn size(&self) -> usize {
        self.size
    }

    // ── Blocking collectives (openshmem::coll) ─────────────────────────────

    /// Synchronize all ranks.
    pub fn barrier(&self) {
        coll::barrier().unwrap_or_else(|error| panic!("shmem barrier failed: {error}"));
    }

    /// In-place broadcast of `buf` from `root`.
    ///
    /// openshmem's broadcast is in-place: the root's `buf` is the source and
    /// every other rank's `buf` receives it.
    pub fn bcast(&self, buf: &mut [u8], root: usize) {
        coll::broadcast::<u8>(root, buf)
            .unwrap_or_else(|error| panic!("shmem broadcast failed: {error}"));
    }

    /// Allgather equal-sized contributions; the result holds every rank's
    /// bytes in rank order.
    pub fn allgather(&self, send: &[u8]) -> Vec<u8> {
        coll::collect::<u8>(send).unwrap_or_else(|error| panic!("shmem allgather failed: {error}"))
    }

    /// Gather equal-sized contributions at `root`; non-roots get an empty
    /// `Vec`.
    pub fn gather(&self, send: &[u8], root: usize) -> Vec<u8> {
        coll::gather::<u8>(root, send)
            .unwrap_or_else(|error| panic!("shmem gather failed: {error}"))
    }

    /// Scatter `count`-byte blocks from `root`; the root's `send` must hold
    /// `size * count` bytes, and the result is this rank's own block.
    pub fn scatter(&self, send: &[u8], count: usize, root: usize) -> Vec<u8> {
        coll::scatter::<u8>(root, count, send)
            .unwrap_or_else(|error| panic!("shmem scatter failed: {error}"))
    }

    /// All-to-all exchange of equal-sized blocks; `send` must hold
    /// `size * count` bytes and the result holds the received blocks in
    /// source-rank order.
    pub fn alltoall(&self, send: &[u8]) -> Vec<u8> {
        coll::alltoall::<u8>(send).unwrap_or_else(|error| panic!("shmem alltoall failed: {error}"))
    }

    // ── Reductions, expressed over the nameable collective surface ─────────
    //
    // Byte-wise SUM combinations of equal contributions. These mirror the
    // tag-fallback expressions the benchmarks previously used (allgather or
    // gather + a local combine), now carried by openshmem's UCC-backed
    // collectives.

    /// Allreduce (byte-wise SUM over all ranks' contributions).
    ///
    /// Every rank contributes `send.len()` bytes and receives the summed
    /// bytes. Expressed as allgather + local combine, matching the
    /// previous tag fallback.
    pub fn allreduce_sum_u8(&self, send: &[u8]) -> Vec<u8> {
        let gathered = self.allgather(send);
        sum_blocks(&gathered, send.len(), self.size)
    }

    /// Rooted reduce (byte-wise SUM at `root`).
    ///
    /// Non-roots get an empty `Vec`. Expressed as gather + local combine at
    /// the root.
    pub fn reduce_sum_u8(&self, send: &[u8], root: usize) -> Vec<u8> {
        let gathered = self.gather(send, root);
        if gathered.is_empty() {
            Vec::new()
        } else {
            sum_blocks(&gathered, send.len(), self.size)
        }
    }

    /// Reduce-scatter with uniform blocks (byte-wise SUM).
    ///
    /// Every rank contributes `send.len()` bytes (divisible by the job
    /// size); rank `r` receives the reduced block
    /// `r * block..(r + 1) * block` where `block = len / size`. Expressed
    /// as allgather + local combine + block slice.
    pub fn reduce_scatter_sum_u8(&self, send: &[u8]) -> Vec<u8> {
        let block = send.len() / self.size;
        let reduced = self.allreduce_sum_u8(send);
        let start = self.rank * block;
        reduced[start..start + block].to_vec()
    }

    // ── f64 timing reductions (min/max/sum across ranks) ────────────────────

    /// Minimum of `value` across all ranks.
    pub fn allreduce_min_f64(&self, value: f64) -> f64 {
        self.reduce_f64_bits(value, f64::INFINITY, f64::min)
    }

    /// Maximum of `value` across all ranks.
    pub fn allreduce_max_f64(&self, value: f64) -> f64 {
        self.reduce_f64_bits(value, f64::NEG_INFINITY, f64::max)
    }

    /// Sum of `value` across all ranks.
    pub fn allreduce_sum_f64(&self, value: f64) -> f64 {
        self.reduce_f64_bits(value, 0.0, |acc, item| acc + item)
    }

    /// Allgather `value`'s bits and combine them locally with `combine`.
    ///
    /// The f64 values travel as their `u64` bit patterns (allgather is
    /// typed, not float-aware), so every rank's value is available for a
    /// local min/max/sum.
    /// `as_chunks` (clippy 1.100's suggested replacement for `chunks_exact`)
    /// is newer than this repo's oldest supported toolchain, so the idiom
    /// stays and the lint is scoped off here rather than at workspace level.
    /// `unknown_lints` is allowed first: toolchains older than the lint's
    /// introduction reject the bare scoped allow as an unknown lint.
    #[allow(unknown_lints)]
    #[allow(clippy::chunks_exact_to_as_chunks)]
    fn reduce_f64_bits(&self, value: f64, seed: f64, combine: impl Fn(f64, f64) -> f64) -> f64 {
        let gathered = self.allgather(&value.to_bits().to_ne_bytes());
        gathered
            .chunks_exact(8)
            .map(|chunk| f64::from_bits(u64::from_ne_bytes(chunk.try_into().unwrap())))
            .fold(seed, combine)
    }

    // ── Non-blocking collectives (openshmem::coll `_nb` variants) ──────────

    /// Post a non-blocking barrier.
    pub fn ibarrier(&self) -> OsURequest<'static> {
        OsURequest::new(
            coll::barrier_nb().unwrap_or_else(|error| panic!("shmem ibarrier failed: {error}")),
        )
    }

    /// Post a non-blocking in-place broadcast of `buf` from `root`; `buf`
    /// is borrowed until the request completes.
    pub fn ibcast<'a>(&self, buf: &'a mut [u8], root: usize) -> OsURequest<'a> {
        OsURequest::new(
            coll::broadcast_nb::<u8>(root, buf)
                .unwrap_or_else(|error| panic!("shmem ibcast failed: {error}")),
        )
    }

    /// Post a non-blocking allgather of equal contributions.
    pub fn iallgather(&self, send: &[u8]) -> OsURequest<'static> {
        OsURequest::new(
            coll::collect_nb::<u8>(send)
                .unwrap_or_else(|error| panic!("shmem iallgather failed: {error}")),
        )
    }

    /// Post a non-blocking gather at `root`.
    pub fn igather(&self, send: &[u8], root: usize) -> OsURequest<'static> {
        OsURequest::new(
            coll::gather_nb::<u8>(root, send)
                .unwrap_or_else(|error| panic!("shmem igather failed: {error}")),
        )
    }

    /// Post a non-blocking scatter of `count`-byte blocks from `root`.
    pub fn iscatter(&self, send: &[u8], count: usize, root: usize) -> OsURequest<'static> {
        OsURequest::new(
            coll::scatter_nb::<u8>(root, count, send)
                .unwrap_or_else(|error| panic!("shmem iscatter failed: {error}")),
        )
    }

    /// Post a non-blocking all-to-all exchange of equal-sized blocks.
    pub fn ialltoall(&self, send: &[u8]) -> OsURequest<'static> {
        OsURequest::new(
            coll::alltoall_nb::<u8>(send)
                .unwrap_or_else(|error| panic!("shmem ialltoall failed: {error}")),
        )
    }

    /// Post a non-blocking allreduce (byte-wise SUM).
    ///
    /// Expressed as allgather; the request's result holds every rank's
    /// bytes in rank order, so the caller runs the same local
    /// [`sum_blocks`] combine the blocking bins use — inside the timed
    /// wait, not after it.
    pub fn iallreduce(&self, send: &[u8]) -> OsURequest<'static> {
        self.iallgather(send)
    }

    /// Post a non-blocking rooted reduce (byte-wise SUM at `root`).
    ///
    /// Expressed as gather; the request's result holds the gathered blocks
    /// on the root (empty elsewhere) for the local combine.
    pub fn ireduce(&self, send: &[u8], root: usize) -> OsURequest<'static> {
        OsURequest::new(
            coll::gather_nb::<u8>(root, send)
                .unwrap_or_else(|error| panic!("shmem ireduce failed: {error}")),
        )
    }

    /// Post a non-blocking reduce-scatter (byte-wise SUM, uniform blocks).
    ///
    /// Expressed as allgather; the request's result holds every rank's
    /// contribution for the local combine and block slice.
    pub fn ireduce_scatter(&self, send: &[u8]) -> OsURequest<'static> {
        self.iallgather(send)
    }
}

/// Byte-wise SUM of `ranks` equal blocks of `block_len` bytes, wrapping like
/// an unsigned char reduction.
///
/// Public so the non-blocking reduction bins can run the same combine inside
/// their timed wait that the blocking bins run inline.
pub fn sum_blocks(gathered: &[u8], block_len: usize, ranks: usize) -> Vec<u8> {
    debug_assert_eq!(gathered.len(), block_len * ranks);
    let mut out = vec![0u8; block_len];
    for (i, slot) in out.iter_mut().enumerate() {
        let sum: usize = (0..ranks)
            .map(|rank| gathered[rank * block_len + i] as usize)
            .sum();
        *slot = (sum % 256) as u8;
    }
    out
}

impl Drop for OsUContext {
    fn drop(&mut self) {
        openshmem::init::finalize()
            .unwrap_or_else(|error| panic!("OpenSHMEM finalize failed: {error}"));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The local combine must wrap like an unsigned-char reduction and
    /// preserve the block layout.
    #[test]
    fn sum_blocks_wraps_like_uchar_sum() {
        // Three ranks each contributing [200, 1]: 200*3 = 600 % 256 = 88.
        let gathered = [200u8, 1, 200, 1, 200, 1];
        assert_eq!(sum_blocks(&gathered, 2, 3), vec![88u8, 3]);
    }
}
