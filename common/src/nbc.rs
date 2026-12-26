//! The measurement loop shared by the non-blocking collective benchmarks.

use crate::cli::{BenchClass, CliArgs, LARGE_MESSAGE_SIZE};
use crate::output::{self, BenchmarkType, NbcTimes};
use crate::runtime::{OsUContext, OsURequest, SymBuffer};
use crate::timing::Wtime;
use openshmem::symheap::{SymMut, SymRef};
use std::hint::black_box;
use std::io;
use std::process;

/// Run a non-blocking collective benchmark and print one row per message size.
///
/// Like the C reference, this first measures the operation alone (the pure
/// communication time), and then again with a computation of that length
/// between post and wait. The overlap is the share of the pure communication
/// time that the computation hid. Times are averages over all ranks.
///
/// * `sizes` returns the message sizes to measure.
/// * `lengths` returns the lengths of the source and the destination for a
///   message size. An operation that works in place only has a destination.
/// * `post` starts the collective on those buffers.
pub fn run(
    name: &str,
    sizes: impl Fn(&OsUContext, &CliArgs) -> Vec<usize>,
    lengths: impl Fn(&OsUContext, usize) -> (usize, usize),
    post: impl for<'a> Fn(&OsUContext, SymRef<'a, u8>, SymMut<'a, u8>) -> OsURequest<'a>,
) {
    let args = CliArgs::parse();
    let ctx = OsUContext::init_for_collective(args.max_message_size);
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
        output::print_nbc_header(&mut io::stdout().lock(), args.full);
    }

    let mut dummy = DummyCompute::new();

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
        let (source_len, dest_len) = lengths(&ctx, size);
        let mut source = SymBuffer::alloc(source_len);
        let mut dest = SymBuffer::alloc(dest_len);
        source.fill((rank + 1) as u8);
        dest.fill((rank + 1) as u8);

        // Pure communication time: the operation without any computation
        let mut pure = 0.0;
        ctx.barrier();
        for i in 0..(iterations + skip) {
            let start = Wtime::new();
            let mut request = post(&ctx, source.sym(0..source_len), dest.sym_mut(0..dest_len));
            request.wait();
            let elapsed = start.elapsed_us();

            if i >= skip {
                pure += elapsed;
            }
            ctx.barrier();
        }
        let pure = pure / iterations as f64;

        // The same operation, computing for that long between post and wait
        let mut overall = 0.0;
        let mut init = 0.0;
        let mut compute = 0.0;
        let mut test = 0.0;
        let mut wait = 0.0;
        ctx.barrier();
        for i in 0..(iterations + skip) {
            let start = Wtime::new();

            let init_start = Wtime::new();
            let mut request = post(&ctx, source.sym(0..source_len), dest.sym_mut(0..dest_len));
            let init_time = init_start.elapsed_us();

            let compute_start = Wtime::new();
            let test_time = dummy.run(pure, args.num_test_calls, || {
                request.test();
            });
            let compute_time = compute_start.elapsed_us() - test_time;

            let wait_start = Wtime::new();
            request.wait();
            let wait_time = wait_start.elapsed_us();

            let overall_time = start.elapsed_us();

            if i >= skip {
                overall += overall_time;
                init += init_time;
                compute += compute_time;
                test += test_time;
                wait += wait_time;
            }
            ctx.barrier();
        }

        // Every rank takes part in these reductions
        let ranks = ctx.size() as f64;
        let average = |total: f64| ctx.allreduce_sum_f64(total / iterations as f64) / ranks;
        let times = NbcTimes {
            overall: average(overall),
            compute: average(compute),
            init: average(init),
            test: average(test),
            wait: average(wait),
            pure: ctx.allreduce_sum_f64(pure) / ranks,
            pure_min: ctx.allreduce_min_f64(pure),
            pure_max: ctx.allreduce_max_f64(pure),
        };
        if rank == 0 {
            output::print_nbc_row(&mut io::stdout().lock(), size, &times, args.full);
        }
    }

    // ctx dropped here — finalizes OpenSHMEM
}

const DIM: usize = 25;

/// The computation that runs while a collective is in flight, the same as the
/// CPU one of the C reference (`compute_on_host`).
struct DummyCompute {
    a: [[f32; DIM]; DIM],
    x: [f32; DIM],
    y: [f32; DIM],
}

impl DummyCompute {
    fn new() -> Self {
        Self {
            a: [[2.0; DIM]; DIM],
            x: [1.0; DIM],
            y: [1.0; DIM],
        }
    }

    fn step(&mut self) {
        // The compiler must assume that all values are read and changed here
        let Self { a, x, y } = black_box(self);
        for (i, x) in x.iter_mut().enumerate() {
            for (j, y) in y.iter().enumerate() {
                *x += a[i][j] * a[j][i] + y;
            }
        }
    }

    /// Compute for at least `target` microseconds.
    fn compute(&mut self, target: f64) {
        let mut elapsed = 0.0;
        while elapsed < target {
            let start = Wtime::new();
            self.step();
            elapsed += start.elapsed_us();
        }
    }

    /// Compute for at least `target` microseconds in total, split into `tests`
    /// equal parts with a call of `test` after each. Returns the time spent in
    /// `test`, in microseconds.
    fn run(&mut self, target: f64, tests: usize, mut test: impl FnMut()) -> f64 {
        if tests == 0 {
            self.compute(target);
            return 0.0;
        }
        let mut test_time = 0.0;
        for _ in 0..tests {
            self.compute(target / tests as f64);
            let start = Wtime::new();
            test();
            test_time += start.elapsed_us();
        }
        test_time
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn dummy_compute_lasts_as_long_as_asked() {
        let mut dummy = DummyCompute::new();
        for tests in [0, 4] {
            let start = Wtime::new();
            dummy.run(2_000.0, tests, || ());
            assert!(start.elapsed_us() >= 2_000.0, "{tests} tests");
        }
    }

    #[test]
    fn only_the_tests_count_as_test_time() {
        let mut dummy = DummyCompute::new();
        let mut calls = 0;
        assert_eq!(dummy.run(100.0, 0, || calls += 1), 0.0);
        assert_eq!(calls, 0);

        let start = Wtime::new();
        let test_time = dummy.run(20_000.0, 5, || {
            calls += 1;
            std::thread::sleep(Duration::from_millis(2));
        });
        assert_eq!(calls, 5);
        assert!(test_time >= 10_000.0);
        assert!(start.elapsed_us() - test_time >= 20_000.0);
    }
}
