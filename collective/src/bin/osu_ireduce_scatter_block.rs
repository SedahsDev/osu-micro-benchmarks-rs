//! OSU MPI Non-blocking Reduce_scatter_block Latency Test (v7.5.2)
//!
//! Measures non-blocking collective ireduce_scatter_block latency on the OpenSHMEM UCC
//! non-blocking collectives (`openshmem::coll` `_nb` variants), reporting
//! the overall, compute and pure communication time in microseconds and the
//! overlap in percent. See `osu_common::nbc::run`.
//!
//! Each rank contributes `size` bytes. Sizes that are not divisible by the
//! number of processes are skipped.
//!
//! Requires at least 2 processes.
//!
//! # Usage
//!
//! ```bash
//! prterun -np 2 ./target/release/osu_ireduce_scatter_block
//! ```
use osu_common::cli::message_sizes;
use osu_common::nbc;

fn main() {
    nbc::run(
        "Non-blocking Reduce Scatter Block",
        |ctx, args| {
            // Uniform blocks: the size must be divisible by the job size
            let mut sizes = message_sizes(args);
            sizes.retain(|size| size % ctx.size() == 0);
            sizes
        },
        |ctx, size| (size, size / ctx.size()),
        |ctx, source, dest| ctx.ireduce_scatter_sum(source, dest),
    );
}
