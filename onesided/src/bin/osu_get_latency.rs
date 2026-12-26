//! OSU MPI_Get Latency Test
//!
//! Measures one-sided Get latency using OpenSHMEM RMA primitives.
//!
//! `rma::getmem` is a blocking get — it drives the transfer to completion
//! internally (OpenSHMEM's progress guarantee), matching the "post + wait"
//! latency the C reference measures with `MPI_Get` + `MPI_Win_flush`.
//!
//! Requires exactly 2 processes.
//!
//! # Usage
//!
//! ```bash
//! prterun -np 2 ./target/release/osu_get_latency
//! ```

use openshmem::addr::SymAddr;
use openshmem::rma;
use osu_common::cli::{BenchClass, CliArgs, message_sizes};
use osu_common::output::{self, BenchmarkType};
use osu_common::runtime::{OsUContext, SymBuffer};
use osu_common::timing::{TimingResult, Wtime};
use std::io;
use std::process;

/// Run the Get latency benchmark.
///
/// Rank 0 gets from Rank 1's symmetric window; Rank 1 is passive.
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
    let source = win.addr();

    let mut recv_buf = SymBuffer::alloc(args.max_message_size);

    for msg_size in message_sizes(args) {
        let iterations = args.get_iterations(BenchClass::Latency, msg_size);
        let skip = args.get_skip(BenchClass::Latency, msg_size);

        let mut result = TimingResult::new();

        // Skip warmup iterations
        for _ in 0..skip {
            if rank == 0 {
                do_get(partner, source, &mut recv_buf[..msg_size]);
            }
        }

        // Hold the passive target PE here until the origin's warmup for
        // this size is done — it must not race ahead through the sizes.
        ctx.barrier();

        // Timed iterations
        for _ in 0..iterations {
            let start = Wtime::new();
            if rank == 0 {
                do_get(partner, source, &mut recv_buf[..msg_size]);
            }
            let elapsed = start.elapsed_us();
            result.add(elapsed);
        }

        // Keep the target PE in the job until the origin's timed window
        // for this size completes; neither rank may drop the symmetric
        // window or finalize while the other is still timing.
        ctx.barrier();

        if rank == 0 {
            let stdout = io::stdout();
            let mut out = stdout.lock();
            output::print_latency_row(
                &mut out,
                msg_size,
                result.avg_us,
                result.min_us,
                result.max_us,
            );
            output::print_newline(&mut out);
        }
    }
}

/// Blocking get from the partner's window at `source` into `buf`.
fn do_get(partner: usize, source: SymAddr, buf: &mut [u8]) {
    rma::getmem(partner, source, buf).expect("shmem getmem");
}

fn main() {
    let args = CliArgs::parse();

    // The window and the local buffer must each hold the largest message
    let window_bytes = args.max_message_size;
    let ctx = OsUContext::init_with_heap(2 * window_bytes);
    let win = SymBuffer::alloc(window_bytes);

    // Print header (only rank 0)
    if ctx.rank() == 0 {
        let stdout = io::stdout();
        let mut out = stdout.lock();
        output::print_header(&mut out, "MPI_Get Latency", BenchmarkType::Latency);
        output::print_latency_header(&mut out);
    }

    run_benchmark(&ctx, &win, &args);
}
