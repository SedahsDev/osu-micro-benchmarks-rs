# Changelog

## Unreleased (openshmem-only port)

- Ported the workspace to depend **only** on openshmem-rs (onesided +
  collectives scope): `osu-common` wraps `openshmem::init`/`finalize`, the
  symmetric heap, `openshmem::rma`, and `openshmem::coll`. `ucx-sys`, `pmix`,
  and `ucc` are no longer workspace dependencies (openshmem's own transitive
  deps only).
- One-sided family on `openshmem::rma`: symmetric-heap windows
  (`symheap::malloc` + `malloc_local_ptr`), blocking put/get, non-blocking
  `putmem_nb`/`getmem_nb` request windows for the bandwidth bins, and remote
  atomics (`atomic_add`/`atomic_fadd`/`atomic_cswap`) for
  acc/fop/cas/get-accumulate.
- Collective family on `openshmem::coll`: barrier, broadcast, allgather,
  gather, scatter, alltoall, and their `_nb` variants; reductions expressed
  as allgather/gather + local byte-wise SUM (openshmem's reduction-op operand
  is not re-exported and this workspace must not name `ucc`).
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
