//! OSU MPI Non-blocking Scatter Latency Test (v7.5.2)
//!
//! Measures non-blocking collective iscatter latency on the OpenSHMEM UCC
//! non-blocking collectives (`openshmem::coll` `_nb` variants), reporting
//! the overall, compute and pure communication time in microseconds and the
//! overlap in percent. See `osu_common::nbc::run`.
//!
//! Each rank receives `size` bytes from the root.
//!
//! Requires at least 2 processes.
//!
//! # Usage
//!
//! ```bash
//! prterun -np 2 ./target/release/osu_iscatter
//! ```
use osu_common::cli::message_sizes;
use osu_common::nbc;

fn main() {
    nbc::run(
        "Non-blocking Scatter",
        |_, args| message_sizes(args),
        |ctx, size| (size * ctx.size(), size),
        |ctx, source, dest| ctx.iscatter(source, dest, 0),
    );
}
