//! OSU MPI Alltoall Latency Test (v7.5.2)
//!
//! Measures all-to-all exchange latency on the OpenSHMEM UCC alltoall
//! (`openshmem::coll::alltoall`); each rank sends `msg_size` bytes to
//! every rank and receives the same in source-rank order.
//!
//! Requires at least 2 processes.
//!
//! # Usage
//!
//! ```bash
//! prterun -np 2 ./target/release/osu_alltoall
//! ```

use osu_common::cli::{BenchClass, CliArgs, message_sizes};
use osu_common::output::{self, BenchmarkType};
use osu_common::runtime::{OsUContext, SymBuffer};
use osu_common::timing::Wtime;
use std::io;
use std::process;

/// Run the alltoall latency benchmark.
fn run_benchmark(ctx: &OsUContext, args: &CliArgs) {
    let rank = ctx.rank();
    let size = ctx.size();

    if size < 2 {
        if rank == 0 {
            eprintln!("This test requires at least two processes");
        }
        process::exit(1);
    }

    // Allocate buffers — send/recv need size * max_message_size
    let max_buf_size = args.max_message_size;
    let total_buf_size = max_buf_size * size;
    let mut sendbuf = SymBuffer::alloc(total_buf_size);
    let mut recvbuf = SymBuffer::alloc(total_buf_size);

    // Barrier so all processes are ready
    ctx.barrier();

    for msg_size in message_sizes(args) {
        let iterations = args.get_iterations(BenchClass::Collective, msg_size);
        let skip = args.get_skip(BenchClass::Collective, msg_size);

        // Initialize send buffer: piece for peer p has bytes = p + 1
        for peer in 0..size {
            for i in 0..msg_size {
                sendbuf[peer * msg_size + i] = (peer + 1) as u8;
            }
        }

        // Warmup iterations
        for _ in 0..skip {
            ctx.alltoall(
                sendbuf.sym(0..msg_size * size),
                recvbuf.sym_mut(0..msg_size * size),
            );
            ctx.barrier();
        }

        let mut timer: f64 = 0.0;

        // Timed iterations
        for _ in 0..iterations {
            let t_start = Wtime::new();
            ctx.alltoall(
                sendbuf.sym(0..msg_size * size),
                recvbuf.sym_mut(0..msg_size * size),
            );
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

    let ctx = OsUContext::init_for_collective(args.max_message_size);

    // Print header (only rank 0)
    if ctx.rank() == 0 {
        let stdout = io::stdout();
        let mut out = stdout.lock();
        output::print_header(
            &mut out,
            "Alltoall Latency",
            BenchmarkType::CollectiveLatency,
        );
        output::print_latency_header(&mut out);
    }

    run_benchmark(&ctx, &args);

    // ctx dropped here — finalizes OpenSHMEM
}
