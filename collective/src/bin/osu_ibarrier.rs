//! OSU MPI Non-blocking Barrier Latency Test (v7.5.2)
//!
//! Measures non-blocking collective ibarrier latency on the OpenSHMEM UCC
//! non-blocking collectives (`openshmem::coll` `_nb` variants), reporting
//! the overall, compute and pure communication time in microseconds and the
//! overlap in percent. See `osu_common::nbc::run`.
//!
//! A barrier has no message, so there is a single row.
//!
//! Requires at least 2 processes.
//!
//! # Usage
//!
//! ```bash
//! prterun -np 2 ./target/release/osu_ibarrier
//! ```
use osu_common::nbc;

fn main() {
    nbc::run(
        "Non-blocking Barrier",
        |_, _| vec![0],
        |_, _| Vec::new(),
        |ctx, _, _| ctx.ibarrier(),
        |_, _, _| (),
    );
}
