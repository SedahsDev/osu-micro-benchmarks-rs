//! OSU MPI Allreduce Bandwidth Test
//!
//! Measures allreduce bandwidth with a byte-wise SUM. openshmem's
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
//! prterun -np 2 ./target/release/osu_allreduce_bw
//! ```

use osu_common::cli::{BenchClass, CliArgs, message_sizes};
use osu_common::output::{self, BenchmarkType};
use osu_common::runtime::OsUContext;
use osu_common::timing::Wtime;
use std::io;
use std::process;

/// Run the allreduce bandwidth benchmark.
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
    let sendbuf = vec![1u8; max_buf_size];
    let mut recvbuf = vec![0u8; max_buf_size];

    // Barrier so all processes are ready
    ctx.barrier();

    for msg_size in message_sizes(args) {
        let iterations = args.get_iterations(BenchClass::Collective, msg_size);
        let skip = args.get_skip(BenchClass::Collective, msg_size);

        // Use the slice for this message size
        let send_slice = &sendbuf[..msg_size];
        let recv_slice = &mut recvbuf[..msg_size];

        // Warmup iterations
        for _ in 0..skip {
            let reduced = ctx.allreduce_sum_u8(send_slice);
            recv_slice.copy_from_slice(&reduced);
            ctx.barrier();
        }

        let mut timer: f64 = 0.0;

        // Timed iterations
        for _ in 0..iterations {
            let t_start = Wtime::new();
            let reduced = ctx.allreduce_sum_u8(send_slice);
            let elapsed_us = t_start.elapsed_us();
            recv_slice.copy_from_slice(&reduced);
            // Barrier after each iteration to synchronize
            ctx.barrier();

            timer += elapsed_us;
        }

        // Calculate bandwidth: msg_size bytes per iteration, timer in
        // microseconds. Bandwidth (MB/s) = msg_size * iterations / timer
        let bandwidth = (msg_size as f64 * iterations as f64) / timer;

        // Reduce to get min/max/avg across all ranks
        let min_bw = ctx.allreduce_min_f64(bandwidth);
        let max_bw = ctx.allreduce_max_f64(bandwidth);
        let sum_bw = ctx.allreduce_sum_f64(bandwidth);
        let avg_bw = sum_bw / size as f64;

        if rank == 0 {
            let stdout = io::stdout();
            let mut out = stdout.lock();
            output::print_bandwidth_row(&mut out, msg_size, avg_bw, min_bw, max_bw);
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
        output::print_header(&mut out, "Allreduce BW", BenchmarkType::CollectiveBandwidth);
        output::print_bandwidth_header(&mut out);
    }

    run_benchmark(&ctx, &args);

    // ctx dropped here — finalizes OpenSHMEM
}
