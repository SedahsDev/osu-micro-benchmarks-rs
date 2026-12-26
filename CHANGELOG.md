# Changelog

## Unreleased (openshmem-only port)

- **No benchmark copies message data any more.** Ported to the zero-copy
  openshmem-rs API. All message buffers are page-aligned symmetric memory
  (`runtime::SymBuffer`, which replaces `SymWindow`), and results arrive in the
  destination instead of a new `Vec`.
- **The reduction benchmarks measure a reduction.** `osu_reduce`,
  `osu_allreduce` (also `_bw` and `_latency`), `osu_reduce_scatter`,
  `osu_reduce_scatter_block` and their non-blocking forms used an allgather or a
  gather and summed locally. They now call UCC's reductions. Reduce and allreduce
  are in place, like `MPI_IN_PLACE`.
- Collective benchmarks size the symmetric heap for `-M` and up to 32 ranks.
- The non-blocking collective benchmarks measure overlap like OSU 7.5.2. They
  compute between post and wait for as long as the operation takes alone,
  average over all ranks, and print the C columns. "Overlap" was the total time
  of rank 0 without any computation. `-f` adds the init, test, wait, minimum
  and maximum columns.
- `-t` sets the number of test calls during that computation. It was ignored,
  and its default is now 0 as in C. `-n`, which was ignored too, is removed.
- The non-blocking collective benchmarks, except `osu_ibarrier`, measure every
  message size from `-m` to `-M`. They only measured 8 bytes (per process).
  `osu_ialltoall` now reports the bytes per peer, and the
  `osu_ireduce_scatter` pair the bytes per contribution, like the blocking
  benchmarks. They share one loop, `osu_common::nbc::run`.
- Message sizes keep multiplying by `-e` above 8192 bytes. They grew by adding
  it, so a default run of any benchmark had over 500,000 sizes.
- The default iteration counts are those of OSU 7.5.2. They depend on the kind
  of benchmark and are lower above 8192 bytes. Every benchmark used 10000, and
  100 for warmup, at every size. `CliArgs::iterations` and `skip` are now
  `Option`; use `get_iterations` and `get_skip`, which take a `BenchClass`.
- `-i 0` and an increment below 2 are refused.
- Ported the workspace to depend **only** on openshmem-rs (onesided +
  collectives scope): `osu-common` wraps `openshmem::init`/`finalize`, the
  symmetric heap, `openshmem::rma`, and `openshmem::coll`. `ucx-sys`, `pmix`,
  and `ucc` are no longer workspace dependencies (openshmem's own transitive
  deps only).
- One-sided family on `openshmem::rma`: symmetric-heap windows,
  blocking put/get, non-blocking `put_nb`/`get_nb` request windows for the
  bandwidth bins, and remote atomics (`atomic_add`/`atomic_fadd`/`atomic_cswap`) for
  acc/fop/cas/get-accumulate.
- Collective family on `openshmem::coll`: barrier, broadcast, allgather,
  gather, scatter, alltoall, and their `_nb` variants, and the
  reductions.
- Dropped from the workspace on this branch: `pt2pt`, `congestion`,
  `startup`, and the collective `v`/`w`/neighbor/persistent bins — SHMEM has
  no tag matching; they return with a future SHMEM tag-extension proposal.
- Binaries now require a PMIx launcher (`PMIX_RANK` check, gups-rs pattern);
  the `--ucc`/`--no-ucc` backend flags are removed (openshmem always
  provides the collectives runtime).
- Device seam: `MemKind`/`DeviceBuffer` map onto openshmem's `MemoryType`
  (`device` feature) instead of `ucx_sys::MemoryType`.

## 0.1.0

- README status tables aligned with implementation reality (~50/66)
- Portable env-based native lib discovery via dependency crates
- LICENSE / packaging metadata pass
