//! Blocking tag-matching I/O helpers over the ownership-based ucx-rs API.
//!
//! ucx-rs replaced its borrow-based tag send/recv with an ownership model
//! (the `Completion` API): a posted operation owns its buffer until UCX hands
//! it back, which makes the use-after-free of the old `&mut` posts a compile
//! error. These wrappers restore the blocking send/recv ergonomics the OSU
//! runtime and benchmarks are written against, while keeping the ownership
//! honest — the buffer is moved in and handed back on completion so callers
//! can reuse the same allocation across benchmark iterations.

use ucx_sys::ep::Ep;
use ucx_sys::rma::RemoteKey;
use ucx_sys::worker::Worker;
use ucx_sys::{
    Completion, OwnedBuf, OwnedBufMut, OwningRequest, RequestParam, Status, TagRecvRequest,
};

/// Receive metadata (sender tag, received length) handed back by
/// [`recv_blocking`] / [`recv_wait`].
pub use ucx_sys::tag::TagInfo;

/// Post a tagged send and block until UCX is done reading `data`.
///
/// Returns the buffer so benchmark loops can thread the same allocation
/// through iteration after iteration.
///
/// * `Ok(data)` — send completed; the buffer is reusable.
/// * `Err(status)` — the send failed (or completed with an error after
///   cancel); the buffer is returned inside [`Failed::data`] on the
///   `Completion::Pending` path via `try_complete`, and dropped from the
///   fail-safe on drop.
pub fn send_blocking<D: OwnedBuf>(
    ep: &Ep,
    worker: &Worker,
    data: D,
    tag: u64,
    param: &RequestParam,
) -> Result<D, Status> {
    match ep.tag_send(worker, data, tag, param)? {
        Completion::Immediate(data) => Ok(data),
        Completion::Pending(pending) => Ok(send_wait(worker, pending)),
    }
}

/// Drain an in-flight tag send until its buffer comes back.
///
/// Panics if the send completes with an error status (the buffer is
/// dropped with the failed request; see the fail-safe on drop).
pub fn send_wait<'w, D: OwnedBuf>(worker: &Worker, pending: OwningRequest<'w, D>) -> D {
    let mut pending = pending;
    loop {
        match pending.try_complete() {
            Ok(Ok(data)) => return data,
            Ok(Err(failed)) => panic!("tag send failed: {}", failed),
            Err(in_flight) => {
                pending = in_flight;
                worker.progress();
            }
        }
    }
}

/// Post a tagged receive and block until the buffer comes back filled.
///
/// Returns `(buffer, TagInfo)`; the sender tag and received length are in
/// the [`TagInfo`] when a benchmark needs them.
pub fn recv_blocking<D: OwnedBufMut>(
    worker: &Worker,
    data: D,
    tag: u64,
    mask: u64,
    param: &RequestParam,
) -> Result<(D, TagInfo), Status> {
    match worker.tag_recv(data, tag, mask, param)? {
        Completion::Immediate(done) => Ok(done),
        Completion::Pending(pending) => Ok(recv_wait(worker, pending)),
    }
}

/// Drain an in-flight tag receive until its buffer comes back filled.
pub fn recv_wait<'w, D: OwnedBufMut>(
    worker: &Worker,
    pending: TagRecvRequest<'w, D>,
) -> (D, TagInfo) {
    let mut pending = pending;
    loop {
        match pending.try_complete() {
            Ok(Ok(done)) => return done,
            Ok(Err(failed)) => panic!("tag receive failed: {}", failed),
            Err(in_flight) => {
                pending = in_flight;
                worker.progress();
            }
        }
    }
}

/// Flush the worker and block until the flush completes.
///
/// A UCX flush covers outstanding RMA/AMO operations on this worker at both
/// ends, which is what the one-sided (fence-synchronized) benchmarks use it
/// for.
pub fn flush_blocking(worker: &Worker, param: &RequestParam) {
    match worker.flush(param) {
        Ok(Completion::Immediate(())) => {}
        Ok(Completion::Pending(pending)) => {
            let mut pending = pending;
            loop {
                match pending.try_complete() {
                    Ok(Ok(())) => break,
                    // A flush that completes with an error status is a
                    // failure, not a success (same contract as send_wait).
                    Ok(Err(failed)) => panic!("worker flush failed: {}", failed),
                    Err(in_flight) => {
                        pending = in_flight;
                        worker.progress();
                    }
                }
            }
        }
        Err(status) => panic!("worker flush failed: {:?}", status),
    }
}

/// Post an RMA put and block until UCX is done reading `data`.
///
/// Returns the buffer so benchmark loops can thread the same allocation
/// through iteration after iteration.
pub fn rma_put_blocking<D: OwnedBuf>(
    ep: &Ep,
    worker: &Worker,
    data: D,
    remote_addr: u64,
    rkey: &RemoteKey,
    param: &RequestParam,
) -> Result<D, Status> {
    match ep.rma_put(worker, data, remote_addr, rkey, param)? {
        Completion::Immediate(data) => Ok(data),
        Completion::Pending(pending) => Ok(send_wait(worker, pending)),
    }
}

/// Post an RMA get and block until the buffer comes back filled.
pub fn rma_get_blocking<D: OwnedBufMut>(
    ep: &Ep,
    worker: &Worker,
    data: D,
    remote_addr: u64,
    rkey: &RemoteKey,
    param: &RequestParam,
) -> Result<D, Status> {
    match ep.rma_get(worker, data, remote_addr, rkey, param)? {
        Completion::Immediate(data) => Ok(data),
        Completion::Pending(pending) => Ok(send_wait(worker, pending)),
    }
}

/// Blocking 64-bit atomic add (no fetch): post and drive to completion.
pub fn amo_add64_blocking(
    ep: &Ep,
    worker: &Worker,
    operand: u64,
    remote_addr: u64,
    rkey: &RemoteKey,
    param: &RequestParam,
) -> Result<(), Status> {
    match ep.amo_add64(worker, operand, remote_addr, rkey, param)? {
        Completion::Immediate(()) => Ok(()),
        Completion::Pending(pending) => {
            let mut pending = pending;
            loop {
                match pending.try_complete() {
                    Ok(outcome) => return outcome,
                    Err(in_flight) => {
                        pending = in_flight;
                        worker.progress();
                    }
                }
            }
        }
    }
}

/// Blocking 64-bit compare-and-swap: post and drive to completion.
///
/// The remote value is replaced with `replacement` only when it equals
/// `expected`; the old value is discarded (as in the CAS benchmark).
pub fn amo_cswap64_blocking(
    ep: &Ep,
    worker: &Worker,
    expected: u64,
    replacement: u64,
    remote_addr: u64,
    rkey: &RemoteKey,
    param: &RequestParam,
) -> Result<(), Status> {
    match ep.amo_cswap64(worker, expected, replacement, remote_addr, rkey, param)? {
        Completion::Immediate(()) => Ok(()),
        Completion::Pending(pending) => {
            let mut pending = pending;
            loop {
                match pending.try_complete() {
                    Ok(outcome) => return outcome,
                    Err(in_flight) => {
                        pending = in_flight;
                        worker.progress();
                    }
                }
            }
        }
    }
}

/// Blocking 64-bit fetch-and-add: post, drive to completion, return the old
/// remote value.
pub fn amo_fadd64_blocking(
    ep: &Ep,
    worker: &Worker,
    operand: u64,
    remote_addr: u64,
    rkey: &RemoteKey,
) -> Result<u64, Status> {
    match ep.amo_fadd64(worker, operand, remote_addr, rkey)? {
        Completion::Immediate(old) => Ok(old),
        Completion::Pending(pending) => {
            let mut pending = pending;
            loop {
                match pending.try_complete() {
                    Ok(outcome) => return outcome,
                    Err(in_flight) => {
                        pending = in_flight;
                        worker.progress();
                    }
                }
            }
        }
    }
}
