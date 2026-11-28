//! OSU MPI Allreduce Bandwidth Test
//!
//! Measures allreduce bandwidth using UCX tag-matching fallback.
//!
//! Requires at least 2 processes. Runs allreduce with MPI_SUM for each
//! message size from min to max, reporting bandwidth in MB/s.
//!
//! # Usage
//!
//! ```bash
//! prterun -np 2 ./target/release/osu_allreduce_bw
//! ```

use osu_common::cli::{CliArgs, message_sizes};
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
    let mut sendbuf = vec![1u8; max_buf_size];
    let mut recvbuf = vec![0u8; max_buf_size];

    // Barrier so all processes are ready
    ctx.barrier();

    for msg_size in message_sizes(args) {
        let iterations = args.get_iterations(msg_size);
        let skip = args.get_skip(msg_size);

        // Use the slice for this message size
        let send_slice = &mut sendbuf[..msg_size];
        let recv_slice = &mut recvbuf[..msg_size];

        // Warmup iterations
        for _ in 0..skip {
            allreduce_ucx_fallback(ctx, send_slice, recv_slice, msg_size);
            ctx.barrier();
        }

        let mut timer: f64 = 0.0;

        // Timed iterations
        for _ in 0..iterations {
            let t_start = Wtime::new();
            allreduce_ucx_fallback(ctx, send_slice, recv_slice, msg_size);
            let elapsed_us = t_start.elapsed_us();
            // Barrier after each iteration to synchronize
            ctx.barrier();

            timer += elapsed_us;
        }

        // Calculate bandwidth: msg_size bytes per iteration, timer in microseconds
        // Bandwidth (MB/s) = msg_size * iterations / timer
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

/// UCX-based allreduce using all-gather + local sum.
fn allreduce_ucx_fallback(ctx: &OsUContext, sendbuf: &[u8], recvbuf: &mut [u8], msg_size: usize) {
    let rank = ctx.rank();
    let size = ctx.size();

    if size <= 1 {
        recvbuf.copy_from_slice(sendbuf);
        return;
    }

    let tag_param = ucx_sys::RequestParamBuilder::new().no_imm_cmpl().build();
    const ALLREDUCE_TAG: u64 = 0xBADDEF00;
    const TAG_MASK: u64 = u64::MAX;

    let total_size = msg_size * size;
    let mut gathered = vec![0u8; total_size];

    let my_offset = rank * msg_size;
    gathered[my_offset..my_offset + msg_size].copy_from_slice(sendbuf);

    let worker = ctx.worker();

    // Post every recv before any send: above the rendezvous threshold a
    // blocking send cannot finish until the peer posts its matching recv,
    // so a send-first order deadlocks symmetric collectives.
    let mut recv_reqs: Vec<Option<ucx_sys::TagRecvRequest<'_, Vec<u8>>>> = Vec::with_capacity(size);
    for peer in 0..size {
        if peer == rank {
            recv_reqs.push(None);
            continue;
        }
        let buf = vec![0u8; msg_size];
        match worker.tag_recv(buf, ALLREDUCE_TAG, TAG_MASK, &tag_param) {
            Ok(ucx_sys::Completion::Pending(req)) => recv_reqs.push(Some(req)),
            Ok(ucx_sys::Completion::Immediate((data, _info))) => {
                let peer_offset = peer * msg_size;
                gathered[peer_offset..peer_offset + msg_size].copy_from_slice(&data);
                recv_reqs.push(None);
            }
            Err(_) => recv_reqs.push(None),
        }
    }

    // Send our data to all peers
    for peer in 0..size {
        if peer != rank {
            osu_common::runtime::send_blocking(
                ctx.endpoint(peer),
                worker,
                sendbuf.to_vec(),
                ALLREDUCE_TAG,
                &tag_param,
            )
            .expect("allreduce bw send");
        }
    }

    // Wait for the posted recvs and copy into place
    for (peer, slot) in recv_reqs.iter_mut().enumerate() {
        if peer == rank {
            continue;
        }
        if let Some(req) = slot.take() {
            let (data, _info) = osu_common::runtime::recv_wait(worker, req);
            let peer_offset = peer * msg_size;
            gathered[peer_offset..peer_offset + msg_size].copy_from_slice(&data);
        }
    }

    // Perform local sum
    for (i, item) in recvbuf.iter_mut().enumerate().take(msg_size) {
        let sum: u16 = (0..size).map(|r| gathered[r * msg_size + i] as u16).sum();
        *item = (sum % 256) as u8;
    }
}

fn main() {
    let args = CliArgs::parse();

    let ctx = OsUContext::init(args.ucc_backend());

    // Print header (only rank 0)
    if ctx.rank() == 0 {
        let stdout = io::stdout();
        let mut out = stdout.lock();
        output::print_header(&mut out, "Allreduce BW", BenchmarkType::CollectiveBandwidth);
        output::print_bandwidth_header(&mut out);
    }

    run_benchmark(&ctx, &args);
}
