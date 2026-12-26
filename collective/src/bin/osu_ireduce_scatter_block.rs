//! OSU MPI Non-blocking Reduce_scatter_block Latency Test (v7.5.2)
//!
//! Measures non-blocking collective ireduce_scatter_block latency on the OpenSHMEM UCC
//! non-blocking collectives (`openshmem::coll` `_nb` variants), reporting
//! Overlap, CPU, Communication, Wait, and Init times in microseconds.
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
use osu_common::runtime::sum_blocks;

fn main() {
    nbc::run(
        "Non-blocking Reduce Scatter Block",
        |ctx, args| {
            // Uniform blocks: the size must be divisible by the job size
            let mut sizes = message_sizes(args);
            sizes.retain(|size| size % ctx.size() == 0);
            sizes
        },
        |ctx, size| vec![(ctx.rank() + 1) as u8; size],
        |ctx, buf, _| ctx.ireduce_scatter(buf),
        |ctx, request, size| {
            // Local byte-wise SUM, keeping this rank's block
            let reduced = sum_blocks(&request.result::<u8>(), size, ctx.size());
            let block = size / ctx.size();
            reduced[ctx.rank() * block..][..block].to_vec()
        },
    );
}
