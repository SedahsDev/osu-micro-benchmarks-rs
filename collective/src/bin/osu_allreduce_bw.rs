//! OSU MPI Allreduce Bandwidth Test
//!
//! Measures allreduce bandwidth with a byte-wise SUM on the OpenSHMEM UCC
//! allreduce (`openshmem::coll::reduce`). It is in place, like
//! `MPI_IN_PLACE`; the C reference uses separate buffers by default.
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
use osu_common::runtime::{OsUContext, SymBuffer};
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
    let mut buf = SymBuffer::alloc(max_buf_size);
    buf.fill(1);

    // Barrier so all processes are ready
    ctx.barrier();

    for msg_size in message_sizes(args) {
        let iterations = args.get_iterations(BenchClass::Collective, msg_size);
        let skip = args.get_skip(BenchClass::Collective, msg_size);

        // Warmup iterations
        for _ in 0..skip {
            ctx.allreduce_sum(buf.sym_mut(0..msg_size));
            ctx.barrier();
        }

        let mut timer: f64 = 0.0;

        // Timed iterations
        for _ in 0..iterations {
            let t_start = Wtime::new();
            ctx.allreduce_sum(buf.sym_mut(0..msg_size));
            let elapsed_us = t_start.elapsed_us();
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

    let ctx = OsUContext::init_for_collective(args.max_message_size);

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
