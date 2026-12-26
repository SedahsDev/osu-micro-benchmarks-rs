//! OSU MPI Non-blocking Reduce Latency Test (v7.5.2)
//!
//! Measures non-blocking collective ireduce latency on the OpenSHMEM UCC
//! non-blocking collectives (`openshmem::coll` `_nb` variants), reporting
//! the overall, compute and pure communication time in microseconds and the
//! overlap in percent. See `osu_common::nbc::run`.
//!
//! Each rank contributes `size` bytes, and the root's timed wait includes the
//! local byte-wise SUM.
//!
//! Requires at least 2 processes.
//!
//! # Usage
//!
//! ```bash
//! prterun -np 2 ./target/release/osu_ireduce
//! ```
use osu_common::cli::message_sizes;
use osu_common::nbc;
use osu_common::runtime::sum_blocks;

fn main() {
    nbc::run(
        "Non-blocking Reduce",
        |_, args| message_sizes(args),
        |ctx, size| vec![(ctx.rank() + 1) as u8; size],
        |ctx, buf, _| ctx.ireduce(buf, 0),
        |ctx, request, size| {
            // Local byte-wise SUM at the root
            let gathered = request.result::<u8>();
            (ctx.rank() == 0).then(|| sum_blocks(&gathered, size, ctx.size()))
        },
    );
}
