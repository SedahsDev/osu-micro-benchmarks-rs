//! OSU MPI_Put Latency Test
//!
//! Measures one-sided Put latency using OpenSHMEM RMA primitives.
//!
//! The RMA target is a symmetric-heap window (`shmem_malloc`-style): every
//! PE allocates the same-sized window, so a byte offset from the heap base
//! addresses the partner's copy directly. `rma::putmem` is a blocking put —
//! it drives the transfer to completion internally (OpenSHMEM's progress
//! guarantee), matching the "post + wait" latency the C reference measures
//! with `MPI_Put` + `MPI_Win_flush`.
//!
//! Requires exactly 2 processes.
//!
//! # Usage
//!
//! ```bash
//! prterun -np 2 ./target/release/osu_put_latency
//! ```

use openshmem::rma;
use osu_common::cli::{CliArgs, message_sizes};
use osu_common::output::{self, BenchmarkType};
use osu_common::runtime::{OsUContext, SymWindow};
use osu_common::timing::{TimingResult, Wtime};
use std::io;
use std::process;

/// Run the Put latency benchmark.
///
/// Rank 0 puts to Rank 1's symmetric window; Rank 1 is passive (the fence
/// sync model — the target performs no per-iteration work).
fn run_benchmark(ctx: &OsUContext, win: &SymWindow, args: &CliArgs) {
    let rank = ctx.rank();
    let size = ctx.size();

    if size != 2 {
        if rank == 0 {
            eprintln!("Error: This test requires exactly 2 processes.");
        }
        process::exit(1);
    }

    let partner = 1 - rank;
    let target = win.offset();

    for msg_size in message_sizes(args) {
        let iterations = args.get_iterations(msg_size);
        let skip = args.get_skip(msg_size);

        // Allocate send buffer with a pattern
        let mut send_buf = vec![0u8; msg_size];
        for (i, byte) in send_buf.iter_mut().enumerate() {
            *byte = (i % 256) as u8;
        }

        let mut result = TimingResult::new();

        // Skip warmup iterations
        for _ in 0..skip {
            if rank == 0 {
                do_put(partner, target, &send_buf);
            }
        }

        // Timed iterations
        for _ in 0..iterations {
            let start = Wtime::new();
            if rank == 0 {
                do_put(partner, target, &send_buf);
            }
            let elapsed = start.elapsed_us();
            result.add(elapsed);
        }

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

/// Blocking put of `buf` into the partner's window at offset `target`.
fn do_put(partner: usize, target: usize, buf: &[u8]) {
    rma::putmem(partner, buf, target).expect("shmem putmem");
}

fn main() {
    let args = CliArgs::parse();

    // The symmetric window must hold the largest message
    let window_bytes = args.max_message_size;
    let ctx = OsUContext::init_with_heap(window_bytes);
    let win = SymWindow::alloc(window_bytes);

    // Print header (only rank 0)
    if ctx.rank() == 0 {
        let stdout = io::stdout();
        let mut out = stdout.lock();
        output::print_header(&mut out, "MPI_Put Latency", BenchmarkType::Latency);
        output::print_latency_header(&mut out);
    }

    run_benchmark(&ctx, &win, &args);
}
