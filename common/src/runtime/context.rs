//! `OsUContext` — the OpenSHMEM process context and the OSU collective veneer.
//!
//! The context owns exactly one OpenSHMEM lifecycle per process:
//! [`OsUContext::init`] bootstraps PMIx, UCX, the symmetric heap, and the UCC
//! team behind [`openshmem::init`], and `Drop` runs [`openshmem::finalize`]
//! (collectives runtime first, then endpoints, heap, and PMIx — the
//! fence-ordered teardown openshmem enforces).
//!
//! The collective methods are a thin veneer over `openshmem::coll`. They work on
//! symmetric memory in place, so nothing is copied or allocated in a timed loop.

use openshmem::coll::{self, UccReductionOp};
use openshmem::symheap::{self, SymMut, SymRef};

use crate::runtime::request::OsURequest;
use crate::runtime::sym;

/// The number of ranks for which [`OsUContext::init_for_collective`] makes room.
/// The heap is sized before the job size is known.
const HEAP_RANKS: usize = 32;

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

    /// Initialize OpenSHMEM for a collective on messages of up to `max_size`
    /// bytes, with room for a source and a destination that both hold one
    /// message per rank, for up to 32 ranks.
    pub fn init_for_collective(max_size: usize) -> Self {
        Self::init_with_heap(max_size.saturating_mul(2 * HEAP_RANKS))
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

    /// Broadcast the root's `values` into `values` on every other rank.
    pub fn bcast(&self, values: SymMut<'_, u8>, root: usize) {
        coll::broadcast(root, values)
            .unwrap_or_else(|error| panic!("shmem broadcast failed: {error}"));
    }

    /// Gather every rank's `source` into every rank's `dest`, in rank order.
    pub fn allgather(&self, source: SymRef<'_, u8>, dest: SymMut<'_, u8>) {
        coll::collect(source, dest)
            .unwrap_or_else(|error| panic!("shmem allgather failed: {error}"));
    }

    /// Gather every rank's `source` into `dest` at `root`, in rank order.
    pub fn gather(&self, source: SymRef<'_, u8>, dest: SymMut<'_, u8>, root: usize) {
        coll::gather(root, source, dest)
            .unwrap_or_else(|error| panic!("shmem gather failed: {error}"));
    }

    /// Scatter equal blocks of `source` at `root`; `dest` receives this rank's.
    pub fn scatter(&self, source: SymRef<'_, u8>, dest: SymMut<'_, u8>, root: usize) {
        coll::scatter(root, source, dest)
            .unwrap_or_else(|error| panic!("shmem scatter failed: {error}"));
    }

    /// Exchange equal blocks between all ranks, in rank order.
    pub fn alltoall(&self, source: SymRef<'_, u8>, dest: SymMut<'_, u8>) {
        coll::alltoall(source, dest)
            .unwrap_or_else(|error| panic!("shmem alltoall failed: {error}"));
    }

    /// Sum `values` over all ranks, in place on every rank.
    pub fn allreduce_sum(&self, values: SymMut<'_, u8>) {
        coll::reduce(UccReductionOp::Sum, values)
            .unwrap_or_else(|error| panic!("shmem allreduce failed: {error}"));
    }

    /// Sum `values` over all ranks, in place at `root`.
    pub fn reduce_sum(&self, values: SymMut<'_, u8>, root: usize) {
        coll::reduce_rooted(UccReductionOp::Sum, root, values)
            .unwrap_or_else(|error| panic!("shmem reduce failed: {error}"));
    }

    /// Sum `source` over all ranks; `dest` receives this rank's equal block.
    pub fn reduce_scatter_sum(&self, source: SymRef<'_, u8>, dest: SymMut<'_, u8>) {
        coll::reduce_scatter(UccReductionOp::Sum, source, dest)
            .unwrap_or_else(|error| panic!("shmem reduce-scatter failed: {error}"));
    }

    // ── f64 timing reductions (min/max/sum across ranks) ────────────────────

    /// Minimum of `value` across all ranks.
    pub fn allreduce_min_f64(&self, value: f64) -> f64 {
        self.reduce_value(UccReductionOp::Min, value)
    }

    /// Maximum of `value` across all ranks.
    pub fn allreduce_max_f64(&self, value: f64) -> f64 {
        self.reduce_value(UccReductionOp::Max, value)
    }

    /// Sum of `value` across all ranks.
    pub fn allreduce_sum_f64(&self, value: f64) -> f64 {
        self.reduce_value(UccReductionOp::Sum, value)
    }

    fn reduce_value(&self, op: UccReductionOp, value: f64) -> f64 {
        let mut values = symheap::malloc_slice(1)
            .unwrap_or_else(|error| panic!("no room in the symmetric heap: {error}"));
        values[0] = value;
        coll::reduce(op, &mut values)
            .unwrap_or_else(|error| panic!("shmem allreduce failed: {error}"));
        values[0]
    }

    // ── Non-blocking collectives (openshmem::coll `_nb` variants) ──────────

    /// Post a non-blocking barrier.
    pub fn ibarrier(&self) -> OsURequest<'static> {
        OsURequest::new(
            coll::barrier_nb().unwrap_or_else(|error| panic!("shmem ibarrier failed: {error}")),
        )
    }

    /// Post [`bcast`](Self::bcast) without waiting.
    pub fn ibcast<'a>(&self, values: SymMut<'a, u8>, root: usize) -> OsURequest<'a> {
        OsURequest::new(
            coll::broadcast_nb(root, values)
                .unwrap_or_else(|error| panic!("shmem ibcast failed: {error}")),
        )
    }

    /// Post [`allgather`](Self::allgather) without waiting.
    pub fn iallgather<'a>(&self, source: SymRef<'a, u8>, dest: SymMut<'a, u8>) -> OsURequest<'a> {
        OsURequest::new(
            coll::collect_nb(source, dest)
                .unwrap_or_else(|error| panic!("shmem iallgather failed: {error}")),
        )
    }

    /// Post [`gather`](Self::gather) without waiting.
    pub fn igather<'a>(
        &self,
        source: SymRef<'a, u8>,
        dest: SymMut<'a, u8>,
        root: usize,
    ) -> OsURequest<'a> {
        OsURequest::new(
            coll::gather_nb(root, source, dest)
                .unwrap_or_else(|error| panic!("shmem igather failed: {error}")),
        )
    }

    /// Post [`scatter`](Self::scatter) without waiting.
    pub fn iscatter<'a>(
        &self,
        source: SymRef<'a, u8>,
        dest: SymMut<'a, u8>,
        root: usize,
    ) -> OsURequest<'a> {
        OsURequest::new(
            coll::scatter_nb(root, source, dest)
                .unwrap_or_else(|error| panic!("shmem iscatter failed: {error}")),
        )
    }

    /// Post [`alltoall`](Self::alltoall) without waiting.
    pub fn ialltoall<'a>(&self, source: SymRef<'a, u8>, dest: SymMut<'a, u8>) -> OsURequest<'a> {
        OsURequest::new(
            coll::alltoall_nb(source, dest)
                .unwrap_or_else(|error| panic!("shmem ialltoall failed: {error}")),
        )
    }

    /// Post [`allreduce_sum`](Self::allreduce_sum) without waiting.
    pub fn iallreduce_sum<'a>(&self, values: SymMut<'a, u8>) -> OsURequest<'a> {
        OsURequest::new(
            coll::reduce_nb(UccReductionOp::Sum, values)
                .unwrap_or_else(|error| panic!("shmem iallreduce failed: {error}")),
        )
    }

    /// Post [`reduce_sum`](Self::reduce_sum) without waiting.
    pub fn ireduce_sum<'a>(&self, values: SymMut<'a, u8>, root: usize) -> OsURequest<'a> {
        OsURequest::new(
            coll::reduce_rooted_nb(UccReductionOp::Sum, root, values)
                .unwrap_or_else(|error| panic!("shmem ireduce failed: {error}")),
        )
    }

    /// Post [`reduce_scatter_sum`](Self::reduce_scatter_sum) without waiting.
    pub fn ireduce_scatter_sum<'a>(
        &self,
        source: SymRef<'a, u8>,
        dest: SymMut<'a, u8>,
    ) -> OsURequest<'a> {
        OsURequest::new(
            coll::reduce_scatter_nb(UccReductionOp::Sum, source, dest)
                .unwrap_or_else(|error| panic!("shmem ireduce-scatter failed: {error}")),
        )
    }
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
    use crate::runtime::SymBuffer;

    /// Every collective the benchmarks time, blocking and not, moves the right
    /// data, and a [`SymBuffer`] has the same address on every rank. This is one
    /// test because OpenSHMEM initializes once per process.
    #[test]
    #[ignore = "requires a PMIx launcher, for example prterun -np 2"]
    fn operations_move_the_right_data() {
        const LEN: usize = 100;
        let ctx = OsUContext::init_for_collective(LEN);
        let (me, n) = (ctx.rank(), ctx.size());
        let root = n - 1;
        // The byte that `rank` sends to `to`
        let byte = |rank: usize, to: usize| (rank * 16 + to + 1) as u8;
        let sum = |to: usize| (0..n).map(|rank| byte(rank, to)).fold(0, u8::wrapping_add);

        for blocking in [true, false] {
            let mut one = SymBuffer::alloc(LEN);
            let mut all = SymBuffer::alloc(LEN * n);
            let mut out = SymBuffer::alloc(LEN);
            let mut out_all = SymBuffer::alloc(LEN * n);
            assert_eq!(one.as_ptr().addr() % 4096, 0);
            let blocks = |buffer: &[u8], expected: &dyn Fn(usize) -> u8| {
                let mut blocks = buffer.chunks(LEN).enumerate();
                blocks.all(|(at, block)| block.iter().all(|&byte| byte == expected(at)))
            };
            // Runs one form of an operation
            macro_rules! run {
                ($now:ident, $later:ident, $($arg:expr),+) => {
                    if blocking { ctx.$now($($arg),+) } else { ctx.$later($($arg),+).wait() }
                };
            }

            one.fill(byte(me, 0));
            for (to, block) in all.chunks_mut(LEN).enumerate() {
                block.fill(byte(me, to));
            }

            run!(
                allgather,
                iallgather,
                one.sym(0..LEN),
                out_all.sym_mut(0..LEN * n)
            );
            assert!(blocks(&out_all, &|rank| byte(rank, 0)), "allgather");

            out_all.fill(0);
            run!(
                gather,
                igather,
                one.sym(0..LEN),
                out_all.sym_mut(0..LEN * n),
                root
            );
            let gathered = |rank| if me == root { byte(rank, 0) } else { 0 };
            assert!(blocks(&out_all, &gathered), "gather");

            run!(
                scatter,
                iscatter,
                all.sym(0..LEN * n),
                out.sym_mut(0..LEN),
                root
            );
            assert!(blocks(&out, &|_| byte(root, me)), "scatter");

            run!(
                alltoall,
                ialltoall,
                all.sym(0..LEN * n),
                out_all.sym_mut(0..LEN * n)
            );
            assert!(blocks(&out_all, &|rank| byte(rank, me)), "alltoall");

            run!(
                reduce_scatter_sum,
                ireduce_scatter_sum,
                all.sym(0..LEN * n),
                out.sym_mut(0..LEN)
            );
            assert!(blocks(&out, &|_| sum(me)), "reduce-scatter");

            run!(reduce_sum, ireduce_sum, one.sym_mut(0..LEN), root);
            let reduced = if me == root { sum(0) } else { byte(me, 0) };
            assert!(blocks(&one, &|_| reduced), "reduce");

            one.fill(byte(me, 0));
            run!(allreduce_sum, iallreduce_sum, one.sym_mut(0..LEN));
            assert!(blocks(&one, &|_| sum(0)), "allreduce");

            one.fill(byte(me, 0));
            run!(bcast, ibcast, one.sym_mut(0..LEN), root);
            assert!(blocks(&one, &|_| byte(root, 0)), "bcast");
        }

        // Different lengths, so that the buffers start at different offsets
        let (mut from, mut to) = (SymBuffer::alloc(LEN), SymBuffer::alloc(3 * LEN));
        from.fill(byte(me, 0));
        to.fill(0);
        ctx.barrier();
        let next = (me + 1) % n;
        openshmem::rma::put_nb(next, from.sym(0..LEN), to.addr_at(LEN))
            .and_then(|mut request| request.wait())
            .and_then(|()| openshmem::rma::quiet_pe(next))
            .unwrap();
        ctx.barrier();
        let previous = byte((me + n - 1) % n, 0);
        let received = |byte: usize| if byte / LEN == 1 { previous } else { 0 };
        assert!((0..3 * LEN).all(|at| to[at] == received(at)), "put");

        let (value, last) = (me as f64 + 0.5, n as f64 - 0.5);
        assert_eq!(ctx.allreduce_min_f64(value), 0.5);
        assert_eq!(ctx.allreduce_max_f64(value), last);
        assert_eq!(ctx.allreduce_sum_f64(value), (n * n) as f64 / 2.0);
    }
}
