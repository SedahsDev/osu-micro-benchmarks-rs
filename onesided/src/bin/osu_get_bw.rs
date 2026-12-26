//! OSU MPI_Get Bandwidth Test
//!
//! Measures one-sided Get bandwidth using OpenSHMEM non-blocking RMA
//! primitives.
//!
//! Matches C reference behavior: `window_size` gets are posted per
//! iteration (each an `rma::get_nb` request), then the whole window is
//! drained — so the gets overlap, which is the concurrency the bandwidth number is defined on.
//!
//! Requires exactly 2 processes.
//!
//! # Usage
//!
//! ```bash
//! prterun -np 2 ./target/release/osu_get_bw
//! ```

use openshmem::rma;
use osu_common::cli::{BenchClass, CliArgs, message_sizes};
use osu_common::output::{self, BenchmarkType};
use osu_common::runtime::{OsUContext, SymBuffer};
use osu_common::timing::Wtime;
use std::io;
use std::process;

/// Run the Get bandwidth benchmark.
///
/// Rank 0 posts a full window of gets from Rank 1's symmetric window and
/// drains it; Rank 1 is passive.
fn run_benchmark(ctx: &OsUContext, win: &SymBuffer, args: &CliArgs) {
    let rank = ctx.rank();
    let size = ctx.size();

    if size != 2 {
        if rank == 0 {
            eprintln!("Error: This test requires exactly 2 processes.");
        }
        process::exit(1);
    }

    let partner = 1 - rank;
    let window_size = args.window_size;

    let mut recv_buf = SymBuffer::alloc(args.max_message_size * window_size);

    for msg_size in message_sizes(args) {
        let iterations = args.get_iterations(BenchClass::Bandwidth, msg_size);
        let skip = args.get_skip(BenchClass::Bandwidth, msg_size);

        // Skip warmup iterations
        for _ in 0..skip {
            if rank == 0 {
                do_get_window(partner, win, &mut recv_buf, msg_size, window_size);
            }
        }

        // Hold the passive target PE here until the origin's warmup for
        // this size is done — it must not race ahead through the sizes.
        ctx.barrier();

        // Timed iterations
        let mut total_us: f64 = 0.0;
        for _ in 0..iterations {
            let start = Wtime::new();
            if rank == 0 {
                do_get_window(partner, win, &mut recv_buf, msg_size, window_size);
            }
            total_us += start.elapsed_us();
        }

        // Collective sync before the bandwidth is reported: the target PE
        // stays in the job until the origin's timed window completes (and,
        // for bibw, both directions are known complete before the *2).
        ctx.barrier();

        if rank == 0 {
            let total_bytes = msg_size as f64 * window_size as f64 * iterations as f64;
            let total_time_s = total_us / 1_000_000.0;
            let bandwidth_mbps = total_bytes / total_time_s / 1_000_000.0;

            let stdout = io::stdout();
            let mut out = stdout.lock();
            output::print_bandwidth_avg(&mut out, msg_size, bandwidth_mbps);
            output::print_newline(&mut out);
        }
    }
}

/// Post a full window of non-blocking gets, then drain it.
fn do_get_window(
    partner: usize,
    win: &SymBuffer,
    buf: &mut SymBuffer,
    msg_size: usize,
    window_size: usize,
) {
    let mut requests = Vec::with_capacity(window_size);
    let mut rest = buf.sym_mut(0..msg_size * window_size);
    for slot in 0..window_size {
        let (block, tail) = rest.split_at_mut(msg_size);
        rest = tail;
        requests
            .push(rma::get_nb(partner, win.addr_at(slot * msg_size), block).expect("shmem get_nb"));
    }
    for request in &mut requests {
        request.wait().expect("get_nb wait");
    }
}

fn main() {
    let args = CliArgs::parse();

    // The window and the local buffer must each hold window_size copies of the
    // largest message
    let window_bytes = args.max_message_size * args.window_size;
    let ctx = OsUContext::init_with_heap(2 * window_bytes);
    let win = SymBuffer::alloc(window_bytes);

    // Print header (only rank 0)
    if ctx.rank() == 0 {
        let stdout = io::stdout();
        let mut out = stdout.lock();
        output::print_header(&mut out, "MPI_Get Bandwidth", BenchmarkType::Bandwidth);
        output::print_bandwidth_header(&mut out);
    }

    run_benchmark(&ctx, &win, &args);
}
