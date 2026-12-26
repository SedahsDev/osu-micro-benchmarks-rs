//! OSU MPI Non-blocking Allgather Latency Test (v7.5.2)
//!
//! Measures non-blocking collective iallgather latency on the OpenSHMEM UCC
//! non-blocking collectives (`openshmem::coll` `_nb` variants), reporting
//! the overall, compute and pure communication time in microseconds and the
//! overlap in percent. See `osu_common::nbc::run`.
//!
//! Each rank contributes `size` bytes.
//!
//! Requires at least 2 processes.
//!
//! # Usage
//!
//! ```bash
//! prterun -np 2 ./target/release/osu_iallgather
//! ```
use osu_common::cli::message_sizes;
use osu_common::nbc;

fn main() {
    nbc::run(
        "Non-blocking Allgather",
        |_, args| message_sizes(args),
        |ctx, size| vec![(ctx.rank() + 1) as u8; size],
        |ctx, buf, _| ctx.iallgather(buf),
        |_, _, _| (),
    );
}
