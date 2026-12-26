//! OSU MPI Non-blocking Gather Latency Test (v7.5.2)
//!
//! Measures non-blocking collective igather latency on the OpenSHMEM UCC
//! non-blocking collectives (`openshmem::coll` `_nb` variants), reporting
//! the overall, compute and pure communication time in microseconds and the
//! overlap in percent. See `osu_common::nbc::run`.
//!
//! Each rank sends `size` bytes to the root.
//!
//! Requires at least 2 processes.
//!
//! # Usage
//!
//! ```bash
//! prterun -np 2 ./target/release/osu_igather
//! ```
use osu_common::cli::message_sizes;
use osu_common::nbc;

fn main() {
    nbc::run(
        "Non-blocking Gather",
        |_, args| message_sizes(args),
        |ctx, size| vec![(ctx.rank() + 1) as u8; size],
        |ctx, buf, _| ctx.igather(buf, 0),
        |_, _, _| (),
    );
}
