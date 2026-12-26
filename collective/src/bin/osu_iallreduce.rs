//! OSU MPI Non-blocking Allreduce Latency Test (v7.5.2)
//!
//! Measures non-blocking collective iallreduce latency on the OpenSHMEM UCC
//! non-blocking collectives (`openshmem::coll` `_nb` variants), reporting
//! the overall, compute and pure communication time in microseconds and the
//! overlap in percent. See `osu_common::nbc::run`.
//!
//! Each rank contributes `size` bytes. The byte-wise SUM is in place, like
//! `MPI_IN_PLACE`.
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

fn main() {
    nbc::run(
        "Non-blocking Allreduce",
        |_, args| message_sizes(args),
        |_, size| (0, size),
        |ctx, _, values| ctx.iallreduce_sum(values),
    );
}
