//! OSU MPI Bi-Directional Bandwidth Persistent Test (v7.5.2)
//!
//! Measures bidirectional point-to-point bandwidth using persistent requests.
//! Both ranks simultaneously send and receive a window of messages.
//! Persistent requests are created once per message size with
//! MPI_Send_init/MPI_Recv_init, then replayed each iteration with
//! MPI_Startall/MPI_Waitall.
//!
//! Protocol (matches C reference exactly):
//! - Rank 0: posts window of recv(from 1, tag=10) -> posts window of send(to 1, tag=100) -> waits all sends -> waits all receives
//! - Rank 1: posts window of recv(from 0, tag=100) -> posts window of send(to 0, tag=10) -> waits all receives -> waits all sends
//!
//! Bandwidth = (msg_size * iterations * window_size * 2) / total_time / 1e6  (MB/s)
//! The "* 2" accounts for both directions of traffic.
//!
//! # Usage
//!
//! ```bash
//! prterun -np 2 ./target/release/osu_bibw_persistent
//! ```

use osu_common::cli::{CliArgs, message_sizes};
use osu_common::output::{self, BenchmarkType};
use osu_common::runtime::OsUContext;
use osu_common::timing::Wtime;
use std::io;
use std::process;

/// UCX tag for rank 0 -> rank 1 data messages (matches C tag 100).
const TAG_0_TO_1: u64 = 100;
/// UCX tag for rank 1 -> rank 0 data messages (matches C tag 10).
const TAG_1_TO_0: u64 = 10;

/// Run the persistent bidirectional bandwidth benchmark.
fn run_benchmark(ctx: &OsUContext, args: &CliArgs) {
    let rank = ctx.rank();
    let size = ctx.size();

    if size < 2 {
        eprintln!("Error: This test requires exactly two processes.");
        process::exit(1);
    }
    if rank >= 2 {
        return;
    }

    let partner = 1 - rank;
    let ep = ctx.endpoint(partner);
    let worker = ctx.worker();

    // Build request params once — reused across all iterations (persistent pattern)
    let tag_param = ucx_sys::RequestParamBuilder::new().no_imm_cmpl().build();
    let window_size = args.window_size;

    ctx.barrier();

    for msg_size in message_sizes(args) {
        let iterations = args.get_iterations(msg_size);
        let skip = args.get_skip(msg_size);

        // One buffer per window slot in each direction: a posted request
        // owns its buffer until it completes (the ucx-rs ownership model),
        // so `window_size` messages in flight per direction need
        // `window_size` live buffers.
        let mut send_slots: Vec<Option<Vec<u8>>> = (0..window_size)
            .map(|_| Some(vec![0u8; msg_size]))
            .collect();
        let mut recv_slots: Vec<Option<Vec<u8>>> = (0..window_size)
            .map(|_| Some(vec![0u8; msg_size]))
            .collect();

        // Barrier before timing
        ctx.barrier();

        // Warmup
        for _ in 0..skip {
            do_bibw_iteration(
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
        let start = Wtime::new();
        for _ in 0..iterations {
            do_bibw_iteration(
                rank,
                ep,
                worker,
                &tag_param,
                &mut send_slots,
                &mut recv_slots,
                window_size,
            );
        }
        let elapsed_us = start.elapsed_us();

        if rank == 0 {
            // Bandwidth = (msg_size * iterations * window_size * 2) / total_time / 1e6 (MB/s)
            let total_bytes = msg_size as f64 * iterations as f64 * window_size as f64 * 2.0;
            let total_time_s = elapsed_us / 1_000_000.0;
            let bandwidth_mbps = total_bytes / total_time_s / 1_000_000.0;

            let stdout = io::stdout();
            let mut out = stdout.lock();
            output::print_bandwidth_avg(&mut out, msg_size, bandwidth_mbps);
            output::print_newline(&mut out);
        }
    }
}

/// Single persistent bidirectional bandwidth iteration.
///
/// Both ranks post receives first, then sends, then wait for all.
/// Matches the C reference pattern exactly:
/// - Rank 0: recv from rank 1 (tag=10), send to rank 1 (tag=100)
/// - Rank 1: recv from rank 0 (tag=100), send to rank 0 (tag=10)
fn do_bibw_iteration(
    rank: usize,
    ep: &ucx_sys::ep::Ep,
    worker: &ucx_sys::worker::Worker,
    tag_param: &ucx_sys::RequestParam,
    send_slots: &mut [Option<Vec<u8>>],
    recv_slots: &mut [Option<Vec<u8>>],
    window_size: usize,
) {
    let recv_tag = if rank == 0 { TAG_1_TO_0 } else { TAG_0_TO_1 };
    let send_tag = if rank == 0 { TAG_0_TO_1 } else { TAG_1_TO_0 };

    // Post window of receives (each request owns its slot's buffer)
    let mut recv_reqs: Vec<(usize, ucx_sys::TagRecvRequest<'_, Vec<u8>>)> =
        Vec::with_capacity(window_size);
    for (slot, slot_buf) in recv_slots.iter_mut().enumerate().take(window_size) {
        let data = slot_buf.take().expect("populated recv slot");
        match worker
            .tag_recv(data, recv_tag, u64::MAX, tag_param)
            .expect("tag_recv")
        {
            ucx_sys::Completion::Immediate((data, _info)) => *slot_buf = Some(data),
            ucx_sys::Completion::Pending(req) => recv_reqs.push((slot, req)),
        }
    }

    // Post window of sends (each request owns its slot's buffer)
    let mut send_reqs: Vec<(usize, ucx_sys::OwningRequest<'_, Vec<u8>>)> =
        Vec::with_capacity(window_size);
    for (slot, slot_buf) in send_slots.iter_mut().enumerate().take(window_size) {
        let data = slot_buf.take().expect("populated send slot");
        match ep
            .tag_send(worker, data, send_tag, tag_param)
            .expect("tag_send")
        {
            ucx_sys::Completion::Immediate(data) => *slot_buf = Some(data),
            ucx_sys::Completion::Pending(req) => send_reqs.push((slot, req)),
        }
    }

    // Wait for all sends
    for (slot, req) in send_reqs {
        send_slots[slot] = Some(osu_common::runtime::send_wait(worker, req));
    }

    // Wait for all receives
    for (slot, req) in recv_reqs {
        let (data, _info) = osu_common::runtime::recv_wait(worker, req);
        recv_slots[slot] = Some(data);
    }
}

fn main() {
    let args = CliArgs::parse();

    let ctx = OsUContext::init(args.ucc_backend());

    if ctx.rank() == 0 {
        let stdout = io::stdout();
        let mut out = stdout.lock();
        output::print_header(
            &mut out,
            "Bi-Directional Bandwidth",
            BenchmarkType::BiBandwidth,
        );
        output::print_bandwidth_header(&mut out);
    }

    run_benchmark(&ctx, &args);
}
