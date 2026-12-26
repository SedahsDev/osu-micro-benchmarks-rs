//! The measurement loop shared by the non-blocking collective benchmarks.

use crate::cli::{BenchClass, CliArgs, LARGE_MESSAGE_SIZE};
use crate::output::{self, BenchmarkType};
use crate::runtime::{OsUContext, OsURequest};
use crate::timing::Wtime;
use std::hint::black_box;
use std::io;
use std::process;

/// Run a non-blocking collective benchmark and print one row per message size.
///
/// * `sizes` returns the message sizes to measure.
/// * `buffer` creates the send buffer for a message size.
/// * `post` starts the collective on that buffer.
/// * `finish` does the local work that completes the operation. It runs inside
///   the timed wait, as the blocking benchmarks time it too.
pub fn run<T>(
    name: &str,
    sizes: impl Fn(&OsUContext, &CliArgs) -> Vec<usize>,
    buffer: impl Fn(&OsUContext, usize) -> Vec<u8>,
    post: impl for<'a> Fn(&OsUContext, &'a mut [u8], usize) -> OsURequest<'a>,
    finish: impl Fn(&OsUContext, &OsURequest<'_>, usize) -> T,
) {
    let args = CliArgs::parse();
    let ctx = OsUContext::init();
    let rank = ctx.rank();

    if rank == 0 {
        let mut out = io::stdout().lock();
        output::print_header(&mut out, name, BenchmarkType::NonBlockingCollective);
    }
    if ctx.size() < 2 {
        if rank == 0 {
            eprintln!("This test requires at least two processes");
        }
        process::exit(1);
    }
    if rank == 0 {
        output::print_nbc_header(&mut io::stdout().lock());
    }

    for size in sizes(&ctx, &args) {
        // The C reference uses the counts for large messages for the barrier,
        // which has no size
        let count_size = if size == 0 {
            LARGE_MESSAGE_SIZE + 1
        } else {
            size
        };
        let iterations = args.get_iterations(BenchClass::Collective, count_size);
        let skip = args.get_skip(BenchClass::Collective, count_size);
        let mut buf = buffer(&ctx, size);

        let mut timer: f64 = 0.0;
        let mut tcomp_total: f64 = 0.0;
        let mut wait_total: f64 = 0.0;
        let mut init_total: f64 = 0.0;

        ctx.barrier();
        for i in 0..(iterations + skip) {
            let t_start = Wtime::new();

            // Init time: start the non-blocking operation
            let init_start = Wtime::new();
            let mut request = post(&ctx, &mut buf, size);
            let init_time = init_start.elapsed_us();

            // CPU/compute time: no real dummy compute yet
            let comp_start = Wtime::new();
            let comp_time = comp_start.elapsed_us();

            // Wait time: complete the operation
            let wait_start = Wtime::new();
            request.wait();
            black_box(finish(&ctx, &request, size));
            let wait_time = wait_start.elapsed_us();

            let elapsed_us = t_start.elapsed_us();

            if i >= skip {
                timer += elapsed_us;
                tcomp_total += comp_time;
                wait_total += wait_time;
                init_total += init_time;
            }

            // Barrier after each iteration to synchronize
            ctx.barrier();
        }

        if rank == 0 {
            let average = |total: f64| total / iterations as f64;
            let overlap = average(timer);
            let init = average(init_total);
            let mut out = io::stdout().lock();
            output::print_nbc_row(
                &mut out,
                size,
                overlap,
                average(tcomp_total),
                // Communication: the time after init
                overlap - init,
                average(wait_total),
                init,
            );
            output::print_newline(&mut out);
        }
    }

    // ctx dropped here — finalizes OpenSHMEM
}
