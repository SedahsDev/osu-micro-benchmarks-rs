//! OSU MPI_Accumulate Latency Test
//!
//! Measures one-sided Accumulate latency using OpenSHMEM remote atomics.
//!
//! The C reference does `MPI_Accumulate(sbuf, count, MPI_INT, 1, 0, count,
//! MPI_INT, MPI_SUM, win)` — a byte-range SUM into the target window. SHMEM
//! atomics operate per word, so the accumulate is expressed as one
//! `rma::atomic_add::<u64>` per 8-byte chunk of the message (a padded
//! final op covers the remainder), advancing through the target window
//! exactly like the C reference's contiguous accumulate.
//!
//! Remote atomics require an AMO-capable transport (e.g. rc/ib); on
//! shared-memory-only transports the op fails loudly at the first call.
//!
//! Requires exactly 2 processes.
//!
//! # Usage
//!
//! ```bash
//! prterun -np 2 ./target/release/osu_acc_latency
//! ```

use openshmem::rma;
use osu_common::cli::{BenchClass, CliArgs, message_sizes};
use osu_common::output::{self, BenchmarkType};
use osu_common::runtime::{OsUContext, SymWindow};
use osu_common::timing::{TimingResult, Wtime};
use std::io;
use std::process;

/// Run the Accumulate latency benchmark.
///
/// Rank 0 accumulates into Rank 1's symmetric window; Rank 1 is passive.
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
        let iterations = args.get_iterations(BenchClass::Latency, msg_size);
        let skip = args.get_skip(BenchClass::Latency, msg_size);

        // Send buffer with pattern data — the accumulate operands
        let send_buf = vec![1u8; msg_size];

        let mut result = TimingResult::new();

        // Skip warmup iterations
        for _ in 0..skip {
            if rank == 0 {
                do_accumulate(partner, target, &send_buf);
            }
        }

        // Hold the passive target PE here until the origin's warmup for
        // this size is done — it must not race ahead through the sizes.
        ctx.barrier();

        // Timed iterations
        for _ in 0..iterations {
            let start = Wtime::new();
            if rank == 0 {
                do_accumulate(partner, target, &send_buf);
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

/// Accumulate `buf` into the partner's window with one atomic add per
/// 8-byte chunk (padded remainder included), advancing through the window.
// `chunks_exact` with a constant size trips clippy 1.100's
// chunks_exact_to_as_chunks; as_chunks is newer than this repo's
// oldest supported toolchain, so scope the lint off (unknown_lints
// first: older toolchains reject the bare scoped allow).
#[allow(unknown_lints)]
#[allow(clippy::chunks_exact_to_as_chunks)]
fn do_accumulate(partner: usize, target: usize, buf: &[u8]) {
    if buf.is_empty() {
        return;
    }
    let chunks = buf.chunks_exact(8);
    let remainder = chunks.remainder();
    for (i, chunk) in chunks.enumerate() {
        let operand = u64::from_le_bytes(chunk.try_into().unwrap());
        rma::atomic_add::<u64>(partner, target + i * 8, operand).expect("shmem atomic_add");
    }
    if !remainder.is_empty() {
        let mut padded = [0u8; 8];
        padded[..remainder.len()].copy_from_slice(remainder);
        let operand = u64::from_le_bytes(padded);
        let offset = buf.len() / 8 * 8;
        rma::atomic_add::<u64>(partner, target + offset, operand).expect("shmem atomic_add");
    }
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
        output::print_header(&mut out, "MPI_Accumulate Latency", BenchmarkType::Latency);
        output::print_latency_header(&mut out);
    }

    run_benchmark(&ctx, &win, &args);
}
