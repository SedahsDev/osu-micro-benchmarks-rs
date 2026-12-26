//! OSU MPI Non-blocking Allreduce Latency Test (v7.5.2)
//!
//! Measures non-blocking collective iallreduce latency on the OpenSHMEM UCC
//! non-blocking collectives (`openshmem::coll` `_nb` variants), reporting
//! the overall, compute and pure communication time in microseconds and the
//! overlap in percent. See `osu_common::nbc::run`.
//!
//! Each rank contributes `size` bytes, and the timed wait includes the local
//! byte-wise SUM.
//!
//! Requires at least 2 processes.
//!
//! # Usage
//!
//! ```bash
//! prterun -np 2 ./target/release/osu_iallreduce
//! ```
use osu_common::cli::message_sizes;
use osu_common::nbc;
use osu_common::runtime::sum_blocks;

fn main() {
    nbc::run(
        "Non-blocking Allreduce",
        |_, args| message_sizes(args),
        |ctx, size| vec![(ctx.rank() + 1) as u8; size],
        |ctx, buf, _| ctx.iallreduce(buf),
        |ctx, request, size| sum_blocks(&request.result::<u8>(), size, ctx.size()),
    );
}
