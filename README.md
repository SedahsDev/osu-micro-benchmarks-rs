# OSU Micro-Benchmarks in Rust

Rust reimplementation of the [OSU Micro-Benchmarks 7.5.2](https://mvapich.cse.ohio-state.edu/benchmarks/) suite.

Stack: **openshmem-rs** is the workspace's only communication dependency (PMIx
bootstrap, UCX transport, symmetric heap, and UCC collectives all live behind
`openshmem::init`). `ucx-sys`, `pmix`, and `ucc` remain only as openshmem's own
transitive dependencies — no osu crate names them.

Scope (openshmem-only port): **onesided + collectives**. SHMEM has no tag
matching, so the tag-marching families — `pt2pt`, `congestion`, `startup` —
are not workspace members on this branch; they return with a future SHMEM
tag-extension proposal. The collective `v`/`w`/neighbor/persistent bins are
dropped for the same reason (git history retains them).

Full code review: [`REVIEW.md`](./REVIEW.md).

## Build

```bash
export PMIX_PREFIX=/path/to/pmix-or-prrte
export UCX_PREFIX=/path/to/ucx
export UCC_PREFIX=/path/to/ucc
export LD_LIBRARY_PATH=$PMIX_PREFIX/lib:$UCX_PREFIX/lib:$UCC_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}

cargo build --release --workspace
```

Workspace members: `common`, `collective`, `onesided`.

The build command above can be run from the workspace root; the sibling path
dependency (`../openshmem-rs`) must be available at the path configured in
`Cargo.toml`.

### OpenSHMEM runtime model

`osu-common` owns exactly one OpenSHMEM lifecycle per process: binaries
require a PMIx launcher (`PMIX_RANK` must be set — the context fails loudly
otherwise, like gups-rs) and `OsUContext::init` wraps `openshmem::init`.
Drop of the context runs `openshmem::finalize` (fence-ordered teardown).

One-sided benchmarks allocate their RMA target windows from the OpenSHMEM
symmetric heap (`symheap::malloc` + `malloc_local_ptr`) and address peers by
byte offset. `OsUContext::init_with_heap` reserves the heap
(`SHMEM_SYMMETRIC_SIZE`) and selects UCX-allocated segments
(`SHMEM_SYMMETRIC_HEAP_ALLOCATE=ucx`) so the windows are reachable
cross-process on transports without RDMA; explicit user settings are honored.

Collectives map onto `openshmem::coll` (barrier, broadcast, allgather
`collect`, gather, scatter, alltoall, plus the `_nb` variants). openshmem's
reduction-taking entry points (`reduce`/`reduce_rooted`/`reduce_scatter`)
take a `ucc::UccReductionOp` operand that openshmem does not re-export, and
this workspace must not name the binding crates — so reductions are
expressed over the nameable surface (allgather/gather + local byte-wise SUM),
the same expression the previous tag fallback used. When openshmem re-exports
its reduction-op enum, these map 1:1 onto the native operations.

## Status (truthful snapshot)

**31 binaries** on this branch (9 one-sided, 22 collective), all with real
logic on the OpenSHMEM surface.

### Collectives (`collective/`)

| Class | Status |
|---|---|
| Blocking (barrier, bcast, allgather, gather, scatter, alltoall, reduce, reduce_scatter(_block), allreduce, allreduce_bw, allreduce_latency) | Implemented on `openshmem::coll` |
| Non-blocking `osu_i*` (ibarrier, ibcast, iallgather, igather, iscatter, ialltoall, iallreduce, ireduce, ireduce_scatter(_block)) | Implemented on the `coll` `_nb` variants |
| `v`/`w`/neighbor/persistent bins | Dropped on this branch (need tag messaging; return with the SHMEM tag-extension proposal) |

### One-sided (`onesided/`)

| Class | Status |
|---|---|
| put/get latency & bandwidth (incl. bidirectional, non-blocking request windows) | Implemented on `openshmem::rma` + symmetric-heap windows |
| acc / fop / cas / get_acc latency | Implemented on `openshmem::rma` remote atomics (`atomic_add` / `atomic_fadd` / `atomic_cswap`) |

### Point-to-point, congestion, startup

Not workspace members on this branch — SHMEM has no tag matching. The crates
remain in the tree (unbuilt) and return with a future SHMEM tag-extension
proposal.

## Running

Needs a PMIx-aware launcher (`prterun` / `srun`):

```bash
# Collectives: 2+ processes
prterun -np 4 ./target/release/osu_allreduce

# Onesided RMA: 2 processes (works on sm transports via the
# UCX-allocated symmetric heap; remote atomics need an AMO-capable transport)
prterun -np 2 ./target/release/osu_put_latency
```

CLI options match OSU-style flags where implemented (see each binary `--help`).
Message sizes go from `-m` (default 1 byte) to `-M` (default 1 MiB), multiplied by
`-e` (default 2). Default iteration counts are those of OSU 7.5.2.

The `osu_i*` benchmarks print the share of the communication time that can overlap
with computation. openshmem-rs progresses collectives only inside its calls, so
use `-t <calls>` to test the request during the computation, and `-f` for all
columns.

## License

BSD-style (see `LICENSE`). Upstream OSU benchmarks have their own license; this is an independent Rust reimplementation.
