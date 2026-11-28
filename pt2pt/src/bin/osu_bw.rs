//! OSU MPI Bandwidth Test (v7.5.2)
//!
//! Measures point-to-point message bandwidth using UCX tag matching with
//! a windowed send/recv pattern.
//!
//! Protocol (matches C reference exactly):
//! - Rank 0: posts `window_size` tag_sends → waits for all → receives 1-byte ACK
//! - Rank 1: posts `window_size` tag_recvs → waits for all → sends 1-byte ACK
//!
//! # Usage
//!
//! ```bash
//! prterun -np 2 ./target/release/osu_bw
//! ```

use osu_common::cli::{CliArgs, message_sizes};
use osu_common::output::{self, BenchmarkType};
use osu_common::runtime::OsUContext;
use osu_common::timing::{TimingResult, Wtime};
use std::io;
use std::process;

/// UCX tag used for data messages (matches C tag 100).
const DATA_TAG: u64 = 100;
/// UCX tag used for ACK messages (matches C tag 101).
const ACK_TAG: u64 = 101;

/// Run the bandwidth benchmark using UCX tag matching with windowed sends.
fn run_benchmark(ctx: &OsUContext, args: &CliArgs) {
    let rank = ctx.rank();
    let size = ctx.size();

    if size < 2 {
        eprintln!("Error: This test requires exactly two processes.");
        process::exit(1);
    }
    if rank >= 2 {
        // Only ranks 0 and 1 participate.
        return;
    }

    let partner = 1 - rank;
    let ep = ctx.endpoint(partner);
    let worker = ctx.worker();

    // Build request params for tag send/recv
    let tag_param = ucx_sys::RequestParamBuilder::new().no_imm_cmpl().build();

    // Window size controls how many messages are in flight at once.
    let window_size = args.window_size;

    // Barrier so both sides are ready
    ctx.barrier();

    for msg_size in message_sizes(args) {
        let iterations = args.get_iterations(msg_size);
        let skip = args.get_skip(msg_size);

        // One buffer per window slot: a posted request owns its buffer until
        // it completes (the ucx-rs ownership model), so `window_size`
        // messages in flight need `window_size` live buffers. The C
        // reference re-sends one buffer; the slot contents are identical
        // zero-filled bytes either way.
        let mut send_slots: Vec<Option<Vec<u8>>> = (0..window_size)
            .map(|_| Some(vec![0u8; msg_size]))
            .collect();
        let mut recv_slots: Vec<Option<Vec<u8>>> = (0..window_size)
            .map(|_| Some(vec![0u8; msg_size]))
            .collect();

        let mut result = TimingResult::new();

        // Skip warmup iterations
        for _ in 0..skip {
            do_bw_iteration(
                rank,
                ep,
                worker,
                &tag_param,
                &mut send_slots,
                &mut recv_slots,
                window_size,
            );
        }

        // Timed iterations
        for _ in 0..iterations {
            let start = Wtime::new();

            do_bw_iteration(
                rank,
                ep,
                worker,
                &tag_param,
                &mut send_slots,
                &mut recv_slots,
                window_size,
            );

            let elapsed_us = start.elapsed_us();
            result.add(elapsed_us);
        }

        // Rank 0 prints results
        if rank == 0 {
            // Bandwidth = (msg_size * window_size * iterations) / total_time
            // Result in MB/s
            let total_bytes = msg_size as f64 * window_size as f64 * iterations as f64;
            let total_time_s = result.total_us / 1_000_000.0;
            let bandwidth_mbps = total_bytes / total_time_s / 1_000_000.0;

            let stdout = io::stdout();
            let mut out = stdout.lock();
            output::print_bandwidth_avg(&mut out, msg_size, bandwidth_mbps);
            output::print_newline(&mut out);
        }
    }
}

/// Perform a single bandwidth iteration.
///
/// Rank 0: sends window_size messages, waits, receives ACK.
/// Rank 1: receives window_size messages, waits, sends ACK.
#[allow(clippy::too_many_arguments)]
fn do_bw_iteration(
    rank: usize,
    ep: &ucx_sys::ep::Ep,
    worker: &ucx_sys::worker::Worker,
    tag_param: &ucx_sys::RequestParam,
    send_slots: &mut [Option<Vec<u8>>],
    recv_slots: &mut [Option<Vec<u8>>],
    window_size: usize,
) {
    if rank == 0 {
        // Sender: post the window of sends (each request owns its slot's
        // buffer until completion)
        let mut send_reqs: Vec<(usize, ucx_sys::OwningRequest<'_, Vec<u8>>)> =
            Vec::with_capacity(window_size);
        for (slot, slot_buf) in send_slots.iter_mut().enumerate().take(window_size) {
            let data = slot_buf.take().expect("populated send slot");
            match ep
                .tag_send(worker, data, DATA_TAG, tag_param)
                .expect("tag_send")
            {
                ucx_sys::Completion::Immediate(data) => *slot_buf = Some(data),
                ucx_sys::Completion::Pending(req) => send_reqs.push((slot, req)),
            }
        }

        // Wait for all sends to complete and put the buffers back
        for (slot, req) in send_reqs {
            send_slots[slot] = Some(osu_common::runtime::send_wait(worker, req));
        }

        // Receive 1-byte ACK from rank 1
        osu_common::runtime::recv_blocking(worker, vec![0u8; 1], ACK_TAG, u64::MAX, tag_param)
            .expect("ack_recv");
    } else {
        // Receiver: post the window of receives (each request owns its
        // slot's buffer until completion)
        let mut recv_reqs: Vec<(usize, ucx_sys::TagRecvRequest<'_, Vec<u8>>)> =
            Vec::with_capacity(window_size);
        for (slot, slot_buf) in recv_slots.iter_mut().enumerate().take(window_size) {
            let data = slot_buf.take().expect("populated recv slot");
            match worker
                .tag_recv(data, DATA_TAG, u64::MAX, tag_param)
                .expect("tag_recv")
            {
                ucx_sys::Completion::Immediate((data, _info)) => *slot_buf = Some(data),
                ucx_sys::Completion::Pending(req) => recv_reqs.push((slot, req)),
            }
        }

        // Wait for all receives to complete and put the buffers back
        for (slot, req) in recv_reqs {
            let (data, _info) = osu_common::runtime::recv_wait(worker, req);
            recv_slots[slot] = Some(data);
        }

        // Send 1-byte ACK back to rank 0
        osu_common::runtime::send_blocking(ep, worker, vec![0u8; 1], ACK_TAG, tag_param)
            .expect("ack_send");
    }
}

fn main() {
    let args = CliArgs::parse();

    // Create the unified runtime context
    let ctx = OsUContext::init(args.ucc_backend());

    // Print header (only rank 0)
    if ctx.rank() == 0 {
        let stdout = io::stdout();
        let mut out = stdout.lock();
        output::print_header(&mut out, "Bandwidth", BenchmarkType::Bandwidth);
        output::print_bandwidth_header(&mut out);
    }

    run_benchmark(&ctx, &args);

    // ctx dropped here — finalizes UCX → PMIx in order
}
