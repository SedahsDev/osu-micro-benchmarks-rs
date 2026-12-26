//! OSU MPI_Fetch_and_op Latency Test
//!
//! Measures one-sided Fetch-and-Op latency using OpenSHMEM remote atomics.
//!
//! The C reference does `MPI_Fetch_and_op(sbuf, tbuf, datatype, 1, disp,
//! MPI_SUM, win)`: atomically add `sbuf` to the remote value and return the
//! old value. This maps to `rma::atomic_fadd::<u64>` (fetch-and-add), one
//! per 8-byte chunk of the message, advancing through the target window;
//! the fetched old values are the reply the benchmark discards.
//!
//! Remote atomics require an AMO-capable transport (e.g. rc/ib); on
//! shared-memory-only transports the op fails loudly at the first call.
//!
//! Requires exactly 2 processes.
//!
//! # Usage
//!
//! ```bash
//! prterun -np 2 ./target/release/osu_fop_latency
//! ```

use openshmem::rma;
use osu_common::cli::{BenchClass, CliArgs, message_sizes};
use osu_common::output::{self, BenchmarkType};
use osu_common::runtime::{OsUContext, SymWindow};
use osu_common::timing::{TimingResult, Wtime};
use std::io;
use std::process;

/// Run the FOP latency benchmark.
///
/// Rank 0 fetch-and-adds into Rank 1's symmetric window; Rank 1 is passive.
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

        // Send buffer with pattern data — the fetch-and-add operands
        let send_buf = vec![1u8; msg_size];

        let mut result = TimingResult::new();

        // Skip warmup iterations
        for _ in 0..skip {
            if rank == 0 {
                do_fop(partner, target, &send_buf);
            }
        }

        // Hold the passive target PE here until the origin's warmup for
        // this size is done — it must not race ahead through the sizes.
        ctx.barrier();

        // Timed iterations
        for _ in 0..iterations {
            let start = Wtime::new();
            if rank == 0 {
                do_fop(partner, target, &send_buf);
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

/// Fetch-and-add `buf` into the partner's window, one atomic per 8-byte
/// chunk (padded remainder included); the fetched old values are discarded,
/// as the benchmark only measures the round trip.
// `chunks_exact` with a constant size trips clippy 1.100's
// chunks_exact_to_as_chunks; as_chunks is newer than this repo's
// oldest supported toolchain, so scope the lint off (unknown_lints
// first: older toolchains reject the bare scoped allow).
#[allow(unknown_lints)]
#[allow(clippy::chunks_exact_to_as_chunks)]
fn do_fop(partner: usize, target: usize, buf: &[u8]) {
    if buf.is_empty() {
        return;
    }
    let chunks = buf.chunks_exact(8);
    let remainder = chunks.remainder();
    for (i, chunk) in chunks.enumerate() {
        let operand = u64::from_le_bytes(chunk.try_into().unwrap());
        let _old =
            rma::atomic_fadd::<u64>(partner, target + i * 8, operand).expect("shmem atomic_fadd");
    }
    if !remainder.is_empty() {
        let mut padded = [0u8; 8];
        padded[..remainder.len()].copy_from_slice(remainder);
        let operand = u64::from_le_bytes(padded);
        let offset = buf.len() / 8 * 8;
        let _old =
            rma::atomic_fadd::<u64>(partner, target + offset, operand).expect("shmem atomic_fadd");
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
        output::print_header(&mut out, "MPI_Fetch_and_op Latency", BenchmarkType::Latency);
        output::print_latency_header(&mut out);
    }

    run_benchmark(&ctx, &win, &args);
}
