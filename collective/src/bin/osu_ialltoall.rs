//! OSU MPI Non-blocking Alltoall Latency Test (v7.5.2)
//!
//! Measures non-blocking collective ialltoall latency on the OpenSHMEM UCC
//! non-blocking collectives (`openshmem::coll` `_nb` variants), reporting
//! the overall, compute and pure communication time in microseconds and the
//! overlap in percent. See `osu_common::nbc::run`.
//!
//! Each rank sends `size` bytes to every rank.
//!
//! Requires at least 2 processes.
//!
//! # Usage
//!
//! ```bash
//! prterun -np 2 ./target/release/osu_ialltoall
//! ```
use osu_common::cli::message_sizes;
use osu_common::nbc;

fn main() {
    nbc::run(
        "Non-blocking Alltoall",
        |_, args| message_sizes(args),
        |ctx, size| {
            // One block per peer
            (0..ctx.size())
                .flat_map(|peer| vec![(peer + 1) as u8; size])
                .collect()
        },
        |ctx, buf, _| ctx.ialltoall(buf),
        |_, _, _| (),
    );
}
