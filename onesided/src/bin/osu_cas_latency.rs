//! OSU MPI_Compare_and_swap Latency Test
//!
//! Measures one-sided Compare-and-Swap latency using OpenSHMEM remote
//! atomics.
//!
//! The C reference does `MPI_Compare_and_swap(sbuf, cbuf, tbuf, datatype,
//! 1, disp, win)`: compare the remote value with `cbuf` and replace it with
//! `sbuf` when equal. This maps to `rma::atomic_cswap::<u64>` (no-fetch
//! compare-and-swap), one per 8-byte chunk of the message, advancing
//! through the target window. The compare values are the zero-initialized
//! `cbuf` pattern, so the swap always succeeds against the zeroed window.
//!
//! Remote atomics require an AMO-capable transport (e.g. rc/ib); on
//! shared-memory-only transports the op fails loudly at the first call.
//!
//! Requires exactly 2 processes.
//!
//! # Usage
//!
//! ```bash
//! prterun -np 2 ./target/release/osu_cas_latency
//! ```

use openshmem::rma;
use osu_common::cli::{BenchClass, CliArgs, message_sizes};
use osu_common::output::{self, BenchmarkType};
use osu_common::runtime::{OsUContext, SymWindow};
use osu_common::timing::{TimingResult, Wtime};
use std::io;
use std::process;

/// Run the CAS latency benchmark.
///
/// Rank 0 compare-and-swaps into Rank 1's symmetric window; Rank 1 is
/// passive.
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

        // sbuf = replacement values, cbuf = compare (expected) values
        let mut send_buf = vec![0u8; msg_size];
        let compare_buf = vec![0u8; msg_size];
        for (i, byte) in send_buf.iter_mut().enumerate() {
            *byte = (i % 256) as u8;
        }

        let mut result = TimingResult::new();

        // Skip warmup iterations
        for _ in 0..skip {
            if rank == 0 {
                do_cas(partner, target, &send_buf, &compare_buf);
            }
        }

        // Hold the passive target PE here until the origin's warmup for
        // this size is done — it must not race ahead through the sizes.
        ctx.barrier();

        // Timed iterations
        for _ in 0..iterations {
            let start = Wtime::new();
            if rank == 0 {
                do_cas(partner, target, &send_buf, &compare_buf);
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

/// Compare-and-swap `replacement` (where equal to `expected`) into the
/// partner's window, one atomic per 8-byte chunk (padded remainder
/// included).
// `chunks_exact` with a constant size trips clippy 1.100's
// chunks_exact_to_as_chunks; as_chunks is newer than this repo's
// oldest supported toolchain, so scope the lint off (unknown_lints
// first: older toolchains reject the bare scoped allow).
#[allow(unknown_lints)]
#[allow(clippy::chunks_exact_to_as_chunks)]
fn do_cas(partner: usize, target: usize, replacement: &[u8], expected: &[u8]) {
    if replacement.is_empty() {
        return;
    }
    let rep_chunks = replacement.chunks_exact(8);
    let exp_chunks = expected.chunks_exact(8);
    let rep_rem = rep_chunks.remainder();
    let exp_rem = exp_chunks.remainder();
    for (i, (rep_chunk, exp_chunk)) in rep_chunks.zip(exp_chunks).enumerate() {
        let rep = u64::from_le_bytes(rep_chunk.try_into().unwrap());
        let exp = u64::from_le_bytes(exp_chunk.try_into().unwrap());
        rma::atomic_cswap::<u64>(partner, target + i * 8, exp, rep).expect("shmem atomic_cswap");
    }
    if !rep_rem.is_empty() || !exp_rem.is_empty() {
        let mut rep_padded = [0u8; 8];
        let mut exp_padded = [0u8; 8];
        rep_padded[..rep_rem.len()].copy_from_slice(rep_rem);
        exp_padded[..exp_rem.len()].copy_from_slice(exp_rem);
        let rep = u64::from_le_bytes(rep_padded);
        let exp = u64::from_le_bytes(exp_padded);
        let offset = replacement.len() / 8 * 8;
        rma::atomic_cswap::<u64>(partner, target + offset, exp, rep).expect("shmem atomic_cswap");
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
        output::print_header(
            &mut out,
            "MPI_Compare_and_swap Latency",
            BenchmarkType::Latency,
        );
        output::print_latency_header(&mut out);
    }

    run_benchmark(&ctx, &win, &args);
}
