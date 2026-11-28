//! OSU MPI_Get Bandwidth Test
//!
//! Measures one-sided Get bandwidth using UCX RMA primitives.
//! Rank 0 performs window_size rma_get operations per iteration to Rank 1's
//! registered memory region, using flush for fence-like synchronization.
//!
//! Matches C reference behavior:
//!   for j in 0..window_size:
//!       MPI_Get(rbuf + j*size, size, MPI_CHAR, 1, disp + j*size, size, MPI_CHAR, win)
//!   MPI_Win_flush(1, win)
//!
//! Requires exactly 2 processes.
//!
//! # Usage
//!
//! ```bash
//! prterun -np 2 ./target/release/osu_get_bw
//! ```

use osu_common::cli::{CliArgs, message_sizes};
use osu_common::output::{self, BenchmarkType};
use osu_common::runtime::OsUContext;
use osu_common::timing::Wtime;
use std::io;
use std::process;

/// Run the Get bandwidth benchmark.
///
/// Rank 0 performs RMA Gets from Rank 1's registered memory region.
/// Uses flush for fence-like synchronization.
fn run_benchmark(ctx: &OsUContext, args: &CliArgs) {
    let rank = ctx.rank();
    let size = ctx.size();

    if size != 2 {
        if rank == 0 {
            eprintln!("Error: This test requires exactly 2 processes.");
        }
        process::exit(1);
    }

    let partner = 1 - rank;
    let ep = ctx.endpoint(partner);
    let worker = ctx.worker();

    // Unpack the peers' remote keys once (a live RemoteKey borrows its
    // endpoint; hold `keys` for as long as RMA/AMO operations are issued).
    let keys = ctx.unpack_remote_keys();

    let rma_param = ucx_sys::RequestParamBuilder::new().no_imm_cmpl().build();
    let flush_param = ucx_sys::RequestParamBuilder::new().no_imm_cmpl().build();

    let window_size = args.window_size;

    for msg_size in message_sizes(args) {
        let iterations = args.get_iterations(msg_size);
        let skip = args.get_skip(msg_size);

        // One buffer per window slot: a posted RMA request owns its buffer
        // until it completes, so `window_size` gets in flight need
        // `window_size` live buffers.
        let mut recv_slots: Vec<Option<Vec<u8>>> = (0..window_size)
            .map(|_| Some(vec![0u8; msg_size]))
            .collect();

        let remote_addr = ctx.remote_mem_addr(partner);
        let rkey = keys
            .rkey(partner)
            .expect("RMA context required for one-sided benchmark");

        // Skip warmup iterations
        for _ in 0..skip {
            if rank == 0 {
                flush_blocking(worker, &flush_param);
                do_get_bw(
                    ep,
                    worker,
                    &mut recv_slots,
                    msg_size,
                    window_size,
                    remote_addr,
                    rkey,
                    &rma_param,
                );
                flush_blocking(worker, &flush_param);
            } else {
                flush_blocking(worker, &flush_param);
                flush_blocking(worker, &flush_param);
            }
        }

        // Timed iterations
        let mut total_us: f64 = 0.0;
        for _ in 0..iterations {
            let start = Wtime::new();
            if rank == 0 {
                flush_blocking(worker, &flush_param);
                do_get_bw(
                    ep,
                    worker,
                    &mut recv_slots,
                    msg_size,
                    window_size,
                    remote_addr,
                    rkey,
                    &rma_param,
                );
                flush_blocking(worker, &flush_param);
            } else {
                flush_blocking(worker, &flush_param);
                flush_blocking(worker, &flush_param);
            }
            total_us += start.elapsed_us();
        }

        if rank == 0 {
            let total_bytes = msg_size as f64 * window_size as f64 * iterations as f64;
            let total_time_s = total_us / 1_000_000.0;
            let bandwidth_mbps = total_bytes / total_time_s / 1_000_000.0;

            let stdout = io::stdout();
            let mut out = stdout.lock();
            output::print_bandwidth_avg(&mut out, msg_size, bandwidth_mbps);
            output::print_newline(&mut out);
        }
    }
}

/// Perform window_size Get operations, one per slot buffer.
///
/// The whole window is posted first (each request owns its slot's buffer
/// until completion) so the gets overlap, then drained.
#[allow(clippy::too_many_arguments)]
fn do_get_bw(
    ep: &ucx_sys::ep::Ep,
    worker: &ucx_sys::worker::Worker,
    recv_slots: &mut [Option<Vec<u8>>],
    msg_size: usize,
    window_size: usize,
    remote_addr: u64,
    rkey: &ucx_sys::rma::RemoteKey,
    param: &ucx_sys::RequestParam,
) {
    let mut pending: Vec<(usize, ucx_sys::OwningRequest<'_, Vec<u8>>)> =
        Vec::with_capacity(window_size);
    for (slot, slot_buf) in recv_slots.iter_mut().enumerate().take(window_size) {
        let data = slot_buf.take().expect("populated recv slot");
        let remote_offset = (remote_addr as i64 + (slot * msg_size) as i64) as u64;
        match ep
            .rma_get(worker, data, remote_offset, rkey, param)
            .expect("rma_get")
        {
            ucx_sys::Completion::Immediate(data) => *slot_buf = Some(data),
            ucx_sys::Completion::Pending(req) => pending.push((slot, req)),
        }
    }
    for (slot, req) in pending {
        recv_slots[slot] = Some(osu_common::runtime::send_wait(worker, req));
    }
}

/// Flush the worker until all outstanding operations complete.
fn flush_blocking(worker: &ucx_sys::worker::Worker, param: &ucx_sys::RequestParam) {
    osu_common::runtime::flush_blocking(worker, param);
}

fn main() {
    let args = CliArgs::parse();

    // Allocate a target buffer for RMA registration
    // Buffer needs to be large enough for max_message_size * window_size
    let max_size = args.max_message_size * args.window_size;
    let mut rma_target = vec![0u8; max_size];

    // Create the unified runtime context with RMA support
    let ctx = OsUContext::init_with_rma(args.ucc_backend(), Some(&mut rma_target));

    // Print header (only rank 0)
    if ctx.rank() == 0 {
        let stdout = io::stdout();
        let mut out = stdout.lock();
        output::print_header(&mut out, "MPI_Get Bandwidth", BenchmarkType::Bandwidth);
        output::print_bandwidth_header(&mut out);
    }

    run_benchmark(&ctx, &args);
}
