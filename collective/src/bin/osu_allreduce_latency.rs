//! OSU MPI Allreduce Latency Test
//!
//! Measures allreduce latency with a byte-wise SUM. openshmem's
//! reduction-taking entry points are not nameable from this workspace
//! (their `UccReductionOp` operand is not re-exported by openshmem), so
//! the allreduce is expressed as an allgather plus a local byte-wise SUM
//! — the same expression the previous tag fallback used.
//!
//! Requires at least 2 processes.
//!
//! # Usage
//!
//! ```bash
//! prterun -np 2 ./target/release/osu_allreduce_latency
//! ```
use osu_common::cli::{BenchClass, CliArgs, message_sizes};
use osu_common::output::{self, BenchmarkType};
use osu_common::runtime::OsUContext;
use osu_common::timing::Wtime;
use std::io;
use std::process;

/// Perform a blocking allreduce (allgather + local byte-wise SUM).
fn allreduce_blocking(ctx: &OsUContext, sendbuf: &[u8], recvbuf: &mut [u8]) {
    let reduced = ctx.allreduce_sum_u8(sendbuf);
    recvbuf.copy_from_slice(&reduced);
}

/// Run the allreduce latency benchmark.
fn run_benchmark(ctx: &OsUContext, args: &CliArgs) {
    let rank = ctx.rank();
    let size = ctx.size();

    if size < 2 {
        if rank == 0 {
            eprintln!("This test requires at least two processes");
        }
        process::exit(1);
    }

    // Allocate the maximum buffer needed
    let max_buf_size = args.max_message_size;
    let mut sendbuf = vec![0u8; max_buf_size];
    let mut recvbuf = vec![0u8; max_buf_size];

    // Barrier so all processes are ready
    ctx.barrier();

    for msg_size in message_sizes(args) {
        let iterations = args.get_iterations(BenchClass::Collective, msg_size);
        let skip = args.get_skip(BenchClass::Collective, msg_size);

        // Initialize send buffer
        for item in sendbuf.iter_mut().take(msg_size) {
            *item = (rank + 1) as u8;
        }

        // Use the slice for this message size
        let send_slice = &sendbuf[..msg_size];
        let recv_slice = &mut recvbuf[..msg_size];

        // Warmup iterations
        for _ in 0..skip {
            allreduce_blocking(ctx, send_slice, recv_slice);
            ctx.barrier();
        }

        let mut timer: f64 = 0.0;

        // Timed iterations
        for _ in 0..iterations {
            let t_start = Wtime::new();
            allreduce_blocking(ctx, send_slice, recv_slice);
            let elapsed_us = t_start.elapsed_us();
            // Barrier after each iteration to synchronize
            ctx.barrier();

            timer += elapsed_us;
        }

        let latency = timer / iterations as f64;

        // Reduce to get min/max/avg across all ranks
        let min_time = ctx.allreduce_min_f64(latency);
        let max_time = ctx.allreduce_max_f64(latency);
        let sum_time = ctx.allreduce_sum_f64(latency);
        let avg_time = sum_time / size as f64;

        if rank == 0 {
            let stdout = io::stdout();
            let mut out = stdout.lock();
            output::print_latency_row(&mut out, msg_size, avg_time, min_time, max_time);
            output::print_newline(&mut out);
        }
    }
}

fn main() {
    let args = CliArgs::parse();

    let ctx = OsUContext::init();

    // Print header (only rank 0)
    if ctx.rank() == 0 {
        let stdout = io::stdout();
        let mut out = stdout.lock();
        output::print_header(
            &mut out,
            "Allreduce Latency",
            BenchmarkType::CollectiveLatency,
        );
        output::print_latency_header(&mut out);
    }

    run_benchmark(&ctx, &args);

    // ctx dropped here — finalizes OpenSHMEM
}
