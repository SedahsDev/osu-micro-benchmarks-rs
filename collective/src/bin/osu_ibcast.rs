//! OSU MPI Non-blocking Bcast Latency Test (v7.5.2)
//!
//! Measures non-blocking collective ibcast latency on the OpenSHMEM UCC
//! non-blocking collectives (`openshmem::coll` `_nb` variants), reporting
//! the overall, compute and pure communication time in microseconds and the
//! overlap in percent. See `osu_common::nbc::run`.
//!
//! The root sends `size` bytes to every rank.
//!
//! Requires at least 2 processes.
//!
//! # Usage
//!
//! ```bash
//! prterun -np 2 ./target/release/osu_ibcast
//! ```
use osu_common::cli::message_sizes;
use osu_common::nbc;

fn main() {
    nbc::run(
        "Non-blocking Bcast",
        |_, args| message_sizes(args),
        |ctx, size| vec![if ctx.rank() == 0 { 0xA5 } else { 0 }; size],
        |ctx, buf, _| ctx.ibcast(buf, 0),
        |_, _, _| (),
    );
}
