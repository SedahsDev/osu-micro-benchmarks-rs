//! OSU MPI_Put Bandwidth Test
//!
//! Measures one-sided Put bandwidth using OpenSHMEM non-blocking RMA
//! primitives.
//!
//! Matches C reference behavior: `window_size` puts are posted per
//! iteration (each an `rma::put_nb` request), then the whole window is
//! drained — so the puts overlap, which is the concurrency the bandwidth number is defined on.
//!
//! Requires exactly 2 processes.
//!
//! # Usage
//!
//! ```bash
//! prterun -np 2 ./target/release/osu_put_bw
//! ```

use openshmem::rma;
use osu_common::cli::{BenchClass, CliArgs, message_sizes};
use osu_common::output::{self, BenchmarkType};
use osu_common::runtime::{OsUContext, SymBuffer};
use osu_common::timing::Wtime;
use std::io;
use std::process;

/// Run the Put bandwidth benchmark.
///
/// Rank 0 posts a full window of puts into Rank 1's symmetric window and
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

    let mut send_buf = SymBuffer::alloc(args.max_message_size * window_size);

    for msg_size in message_sizes(args) {
        let iterations = args.get_iterations(BenchClass::Bandwidth, msg_size);
        let skip = args.get_skip(BenchClass::Bandwidth, msg_size);

        // One block per window slot
        for (slot, block) in send_buf.chunks_mut(msg_size).take(window_size).enumerate() {
            for (i, byte) in block.iter_mut().enumerate() {
                *byte = ((slot + i) % 256) as u8;
            }
        }

        // Skip warmup iterations
        for _ in 0..skip {
            if rank == 0 {
                do_put_window(partner, win, &send_buf, msg_size, window_size);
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
                do_put_window(partner, win, &send_buf, msg_size, window_size);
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

/// Post a full window of non-blocking puts, drain it, then remotely
/// complete it.
///
/// The `put_nb` waits only reach local completion; `quiet_pe` is the
/// remote flush, so the timed window includes it — the bandwidth then
/// measures remotely-complete puts, as the C reference's `MPI_Win_flush`
/// loop does.
fn do_put_window(
    partner: usize,
    win: &SymBuffer,
    buf: &SymBuffer,
    msg_size: usize,
    window_size: usize,
) {
    let mut requests = Vec::with_capacity(window_size);
    for slot in 0..window_size {
        let at = slot * msg_size;
        let block = buf.sym(at..at + msg_size);
        requests.push(rma::put_nb(partner, block, win.addr_at(at)).expect("shmem put_nb"));
    }
    for request in &mut requests {
        request.wait().expect("put_nb wait");
    }
    rma::quiet_pe(partner).expect("shmem quiet_pe");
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
        output::print_header(&mut out, "MPI_Put Bandwidth", BenchmarkType::Bandwidth);
        output::print_bandwidth_header(&mut out);
    }

    run_benchmark(&ctx, &win, &args);
}
