//! OSU MPI_Put Latency Test
//!
//! Measures one-sided Put latency using OpenSHMEM RMA primitives.
//!
//! The RMA target is a symmetric-heap window (`shmem_malloc`-style): every
//! PE allocates the same-sized window, so a byte offset from the heap base
//! addresses the partner's copy directly. `rma::putmem` only drives the put
//! request to *local* completion; `rma::quiet_pe` is OpenSHMEM's remote
//! flush (the analogue of `MPI_Win_flush`), so each timed iteration is
//! putmem + quiet_pe — the latency the C reference measures with `MPI_Put`
//! + `MPI_Win_flush`.
//!
//! Requires exactly 2 processes.
//!
//! # Usage
//!
//! ```bash
//! prterun -np 2 ./target/release/osu_put_latency
//! ```

use openshmem::addr::SymAddr;
use openshmem::rma;
use osu_common::cli::{BenchClass, CliArgs, message_sizes};
use osu_common::output::{self, BenchmarkType};
use osu_common::runtime::{OsUContext, SymBuffer};
use osu_common::timing::{TimingResult, Wtime};
use std::io;
use std::process;

/// Run the Put latency benchmark.
///
/// Rank 0 puts to Rank 1's symmetric window; Rank 1 is passive (the fence
/// sync model — the target performs no per-iteration work).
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
    let target = win.addr();

    let mut send_buf = SymBuffer::alloc(args.max_message_size);

    for msg_size in message_sizes(args) {
        let iterations = args.get_iterations(BenchClass::Latency, msg_size);
        let skip = args.get_skip(BenchClass::Latency, msg_size);

        // Fill the send buffer with a pattern
        for (i, byte) in send_buf[..msg_size].iter_mut().enumerate() {
            *byte = (i % 256) as u8;
        }

        let mut result = TimingResult::new();

        // Skip warmup iterations
        for _ in 0..skip {
            if rank == 0 {
                do_put(partner, target, &send_buf[..msg_size]);
            }
        }

        // Hold the passive target PE here until the origin's warmup for
        // this size is done — it must not race ahead through the sizes.
        ctx.barrier();

        // Timed iterations
        for _ in 0..iterations {
            let start = Wtime::new();
            if rank == 0 {
                do_put(partner, target, &send_buf[..msg_size]);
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

/// Put `buf` into the partner's window at `target`, then remotely
/// complete it.
///
/// `putmem` returns when the put request is locally complete; `quiet_pe`
/// is the remote flush, so the timed window covers the full put RTT
/// (the `MPI_Put` + `MPI_Win_flush` the C reference times).
fn do_put(partner: usize, target: SymAddr, buf: &[u8]) {
    rma::putmem(partner, buf, target).expect("shmem putmem");
    rma::quiet_pe(partner).expect("shmem quiet_pe");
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
        output::print_header(&mut out, "MPI_Put Latency", BenchmarkType::Latency);
        output::print_latency_header(&mut out);
    }

    run_benchmark(&ctx, &win, &args);
}
