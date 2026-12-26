//! OSU MPI Non-blocking Reduce Latency Test (v7.5.2)
//!
//! Measures non-blocking collective ireduce latency on the OpenSHMEM UCC
//! non-blocking collectives (`openshmem::coll` `_nb` variants), reporting
//! the overall, compute and pure communication time in microseconds and the
//! overlap in percent. See `osu_common::nbc::run`.
//!
//! Each rank contributes `size` bytes. The byte-wise SUM is in place at the root,
//! like `MPI_IN_PLACE`.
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

fn main() {
    nbc::run(
        "Non-blocking Reduce",
        |_, args| message_sizes(args),
        |_, size| (0, size),
        |ctx, _, values| ctx.ireduce_sum(values, 0),
    );
}
