//! OSU MPI Bandwidth Fan-in Test (v7.5.2)
//!
//! Measures bandwidth of fan-in communication pattern across multiple nodes.
//! Non-parent nodes send data to the parent node in a windowed pattern.
//!
//! Protocol (matches C reference osu_bw_fan_in.c):
//! - Each non-parent node: sends `window_size` messages → receives 1-byte ACK
//! - Parent node: receives from all non-parent nodes → sends 1-byte ACK to each
//!
//! Requires at least 2 nodes with equal PPn (processes per node).
//! On single-node runs, prints warning and exits gracefully.
//!
//! # Usage
//!
//! ```bash
//! prterun -np 4 ./target/release/osu_bw_fan_in
//! ```

use osu_common::cli::{CliArgs, message_sizes};
use osu_common::output::{self, BenchmarkType};
use osu_common::runtime::OsUContext;
use osu_common::timing::Wtime;
use osu_congestion::fan_util::{ACK_TAG, DATA_TAG, TAG_MASK, fan_init};
use std::io;
use std::process;

/// Run the fan-in bandwidth benchmark.
fn run_benchmark(ctx: &OsUContext, args: &CliArgs) {
    let rank = ctx.rank();
    let size = ctx.size();

    if size < 2 {
        eprintln!("Error: This test requires at least two processes.");
        process::exit(1);
    }

    let topology = fan_init(ctx);
    let is_parent = topology.is_parent;
    let ranks_queue = &topology.ranks_queue;
    let ppn = topology.ppn;
    let total_nodes = topology.total_nodes;

    let worker = ctx.worker();
    let tag_param = ucx_sys::RequestParamBuilder::new().no_imm_cmpl().build();

    let window_size = args.window_size;

    // Barrier so all nodes are ready
    ctx.barrier();

    for msg_size in message_sizes(args) {
        let iterations = args.get_iterations(msg_size);
        let skip = args.get_skip(msg_size);

        // One buffer per window slot: a posted request owns its buffer until
        // it completes, so `window_size` messages in flight need
        // `window_size` live buffers.
        let mut send_slots: Vec<Option<Vec<u8>>> = (0..window_size)
            .map(|_| Some(vec![0u8; msg_size]))
            .collect();
        let mut recv_slots: Vec<Option<Vec<u8>>> = (0..window_size)
            .map(|_| Some(vec![0u8; msg_size]))
            .collect();

        ctx.barrier();

        // Skip warmup iterations
        for _ in 0..skip {
            if !is_parent {
                run_fan_in_send(
                    ctx,
                    worker,
                    &mut send_slots,
                    ranks_queue,
                    window_size,
                    &tag_param,
                );
            } else {
                run_fan_in_recv(
                    ctx,
                    worker,
                    &mut recv_slots,
                    ranks_queue,
                    window_size,
                    &tag_param,
                );
            }
        }

        // Timed iterations
        let mut t_total: f64 = 0.0;
        for _ in 0..iterations {
            let start = Wtime::new();

            if !is_parent {
                run_fan_in_send(
                    ctx,
                    worker,
                    &mut send_slots,
                    ranks_queue,
                    window_size,
                    &tag_param,
                );
            } else {
                run_fan_in_recv(
                    ctx,
                    worker,
                    &mut recv_slots,
                    ranks_queue,
                    window_size,
                    &tag_param,
                );
            }

            let elapsed_us = start.elapsed_us();
            t_total += elapsed_us;
        }

        // Reduce t_total across all processes (SUM), then normalize
        let t_total_reduced = ctx.allreduce_sum_f64(t_total);

        // Normalize: divide by ppn (aggregate across parents on same node)
        // and by (total_nodes - 1) (number of child nodes)
        let normalized_time = t_total_reduced / ppn as f64 / (total_nodes - 1) as f64;

        // Rank 0 prints results
        if rank == 0 {
            let total_bytes = msg_size as f64
                * ppn as f64
                * iterations as f64
                * window_size as f64
                * (total_nodes - 1) as f64;
            let total_time_s = normalized_time / 1_000_000.0;
            let bandwidth_mbps = total_bytes / total_time_s / 1_000_000.0;

            let stdout = io::stdout();
            let mut out = stdout.lock();
            output::print_bandwidth_avg(&mut out, msg_size, bandwidth_mbps);
            output::print_newline(&mut out);
        }
    }
}

/// Non-parent side of fan-in: send window_size messages, receive ACK.
#[allow(clippy::too_many_arguments)]
fn run_fan_in_send(
    ctx: &OsUContext,
    worker: &ucx_sys::worker::Worker,
    slots: &mut [Option<Vec<u8>>],
    ranks_queue: &[usize],
    window_size: usize,
    tag_param: &ucx_sys::RequestParam,
) {
    let parent_rank = ranks_queue[0];
    let ep = ctx.endpoint(parent_rank);

    // Send window_size messages to parent (each request owns its slot's
    // buffer until completion)
    let mut send_reqs: Vec<(usize, ucx_sys::OwningRequest<'_, Vec<u8>>)> =
        Vec::with_capacity(window_size);
    for (slot, slot_buf) in slots.iter_mut().enumerate().take(window_size) {
        let data = slot_buf.take().expect("populated slot");
        match ep
            .tag_send(worker, data, DATA_TAG, tag_param)
            .expect("tag_send")
        {
            ucx_sys::Completion::Immediate(data) => *slot_buf = Some(data),
            ucx_sys::Completion::Pending(req) => send_reqs.push((slot, req)),
        }
    }
    for (slot, req) in send_reqs {
        slots[slot] = Some(osu_common::runtime::send_wait(worker, req));
    }

    // Receive ACK from parent
    osu_common::runtime::recv_blocking(worker, vec![0u8; 1], ACK_TAG, TAG_MASK, tag_param)
        .expect("ack_recv");
}

/// Parent side of fan-in: receive from each child, send ACK.
#[allow(clippy::too_many_arguments)]
fn run_fan_in_recv(
    ctx: &OsUContext,
    worker: &ucx_sys::worker::Worker,
    slots: &mut [Option<Vec<u8>>],
    ranks_queue: &[usize],
    window_size: usize,
    tag_param: &ucx_sys::RequestParam,
) {
    for &child_rank in ranks_queue {
        // Receive window_size messages from child (each request owns its
        // slot's buffer until completion)
        let mut recv_reqs: Vec<(usize, ucx_sys::TagRecvRequest<'_, Vec<u8>>)> =
            Vec::with_capacity(window_size);
        for (slot, slot_buf) in slots.iter_mut().enumerate().take(window_size) {
            let data = slot_buf.take().expect("populated slot");
            match worker
                .tag_recv(data, DATA_TAG, TAG_MASK, tag_param)
                .expect("tag_recv")
            {
                ucx_sys::Completion::Immediate((data, _info)) => *slot_buf = Some(data),
                ucx_sys::Completion::Pending(req) => recv_reqs.push((slot, req)),
            }
        }
        for (slot, req) in recv_reqs {
            let (data, _info) = osu_common::runtime::recv_wait(worker, req);
            slots[slot] = Some(data);
        }

        // Send ACK back to child
        osu_common::runtime::send_blocking(
            ctx.endpoint(child_rank),
            worker,
            vec![0u8; 1],
            ACK_TAG,
            tag_param,
        )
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
        output::print_header(&mut out, "Bandwidth Fan-in", BenchmarkType::CongestionBw);
        output::print_bandwidth_header(&mut out);
    }

    run_benchmark(&ctx, &args);

    // ctx dropped here — finalizes UCX → PMIx in order
}
