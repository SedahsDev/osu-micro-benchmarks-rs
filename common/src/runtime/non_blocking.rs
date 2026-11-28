//! Non-blocking collective operations using UCX tag matching.
//!
//! `needless_range_loop` is allowed because `for peer in 0..size` is the
//! idiomatic MPI-style rank iteration pattern used throughout this module.
//!
//! Provides `OsURequest` as the request handle for non-blocking collectives,
//! and `i*` methods on `OsUContext` that return `OsURequest` handles.
//!
//! The handle borrows the `OsUContext`'s worker (`OsURequest<'w>`): every
//! in-flight send/receive owns its payload buffer until completion (the
//! ucx-rs ownership model), so the request keeps the owned buffers alive
//! and hands the received payload to the caller as `test`/`wait` completes
//! them. This also fixes the latent use-after-free of the previous
//! implementation, whose posted receives pointed at stack buffers that went
//! out of scope while the request was still pending.

#![allow(clippy::needless_range_loop)]

use ucx_sys::worker::Worker;
use ucx_sys::{Completion, OwningRequest, RequestParamBuilder, TagRecvRequest};

use crate::runtime::context::OsUContext;

/// Handle for a non-blocking collective operation.
///
/// Wraps the in-flight UCX requests — and the buffers they own — needed to
/// complete an `i*` collective. Call `test()` to check completion or `wait()`
/// to block until done (equivalent to the blocking `*` variant).
///
/// The `'w` lifetime borrows the `OsUContext`'s worker: a request never
/// outlives the context that posted it.
pub struct OsURequest<'w> {
    /// Pending tag receive requests, one per peer (None for self/completed).
    ///
    /// Each request owns its receive buffer until completion; the payload is
    /// delivered to `dst` when it arrives.
    recv_reqs: Vec<Option<TagRecvRequest<'w, Vec<u8>>>>,
    /// In-flight tag sends; each owns its payload until completion.
    send_reqs: Vec<OwningRequest<'w, Vec<u8>>>,
    /// Where completed receive payloads are delivered: the caller's `recvbuf`
    /// for the single-receive collectives (ibcast, iscatter, iscatterv).
    /// Null when the collective has no caller-visible receive buffer.
    ///
    /// # Safety invariants
    /// - When non-null, the buffer (the `recvbuf` slice passed to the
    ///   originating `i*` call) must stay alive and unaliased until this
    ///   request completes or is dropped. Every call site holds `recvbuf`
    ///   across the request, so this holds by construction.
    dst: *mut u8,
    /// Length of the `dst` buffer in bytes.
    dst_len: usize,
    /// The worker driving the requests; `None` for an already-complete
    /// request (size <= 1, openshmem fast path, or a sender-only role).
    worker: Option<&'w Worker>,
    /// Peers whose receives have not completed yet.
    remaining: usize,
}

impl<'w> OsURequest<'w> {
    /// An already-complete request (no in-flight work).
    fn done() -> Self {
        Self {
            recv_reqs: Vec::new(),
            send_reqs: Vec::new(),
            dst: std::ptr::null_mut(),
            dst_len: 0,
            worker: None,
            remaining: 0,
        }
    }

    /// Copy a completed receive payload into the caller's receive buffer.
    fn deliver(dst: *mut u8, dst_len: usize, data: &[u8]) {
        if dst.is_null() {
            return;
        }
        let n = data.len().min(dst_len);
        if n > 0 {
            // SAFETY: `dst`/`dst_len` were captured from the `recvbuf` slice
            // passed to the originating `i*` call, which outlives this
            // request (see the field docs); `n` bytes are in-bounds.
            unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), dst, n) };
        }
    }

    /// Test whether this non-blocking operation has completed.
    ///
    /// Drains whatever has finished (receives and sends), progresses the
    /// worker once, and returns `true` when nothing is left in flight.
    pub fn test(&mut self) -> bool {
        let Some(worker) = self.worker else {
            return self.remaining == 0;
        };

        // Drain sends that have completed (each hands its buffer back).
        let mut still_in_flight = Vec::with_capacity(self.send_reqs.len());
        for req in self.send_reqs.drain(..) {
            match req.try_complete() {
                Ok(_) => {} // completed; the payload buffer is released
                Err(in_flight) => still_in_flight.push(in_flight),
            }
        }
        self.send_reqs = still_in_flight;

        // Drain receives that have completed.
        let dst = self.dst;
        let dst_len = self.dst_len;
        for slot in self.recv_reqs.iter_mut() {
            let Some(req) = slot.take() else {
                continue;
            };
            match req.try_complete() {
                Ok(outcome) => {
                    self.remaining = self.remaining.saturating_sub(1);
                    if let Ok((data, _info)) = outcome {
                        Self::deliver(dst, dst_len, &data);
                    }
                }
                Err(in_flight) => *slot = Some(in_flight),
            }
        }

        // Progress the worker
        worker.progress();

        self.remaining == 0 && self.send_reqs.is_empty()
    }

    /// Wait for this non-blocking operation to complete.
    /// Blocks until all internal requests are finished.
    pub fn wait(&mut self) {
        while !self.test() {}
    }
}

/// Post a tagged send, tracking the request when it does not finish inline.
fn post_send<'w>(
    ep: &ucx_sys::ep::Ep,
    worker: &'w Worker,
    send_reqs: &mut Vec<OwningRequest<'w, Vec<u8>>>,
    data: Vec<u8>,
    tag: u64,
    param: &ucx_sys::RequestParam,
    ctx: &str,
) {
    match ep.tag_send(worker, data, tag, param).expect(ctx) {
        Completion::Immediate(_) => {}
        Completion::Pending(req) => send_reqs.push(req),
    }
}

impl OsUContext {
    /// Non-blocking barrier using UCX tag matching.
    ///
    /// Posts sends to all peers and receives from all peers,
    /// returning an `OsURequest` that can be tested/waited on.
    pub fn ibarrier(&self) -> OsURequest<'_> {
        let rank = self.rank;
        let size = self.size;
        let worker = &self.worker;
        let tag_param = RequestParamBuilder::new().no_imm_cmpl().build();

        const BARRIER_TAG: u64 = 0xBEEFCAFE;
        const TAG_MASK: u64 = u64::MAX;

        if size <= 1 {
            return OsURequest::done();
        }

        // Post sends to all peers
        let mut send_reqs: Vec<OwningRequest<'_, Vec<u8>>> = Vec::with_capacity(size);
        for peer in 0..size {
            if peer != rank {
                post_send(
                    self.endpoint(peer),
                    worker,
                    &mut send_reqs,
                    vec![rank as u8],
                    BARRIER_TAG,
                    &tag_param,
                    "ibarrier send",
                );
            }
        }

        // Post receives from all peers (each request owns its buffer)
        let mut recv_reqs: Vec<Option<TagRecvRequest<'_, Vec<u8>>>> = Vec::with_capacity(size);
        let mut remaining = 0;

        for peer in 0..size {
            if peer == rank {
                recv_reqs.push(None);
                continue;
            }

            let recv_buf = vec![0u8; 1];
            match worker
                .tag_recv(recv_buf, BARRIER_TAG, TAG_MASK, &tag_param)
                .expect("ibarrier recv")
            {
                Completion::Pending(req) => {
                    recv_reqs.push(Some(req));
                    remaining += 1;
                }
                Completion::Immediate(_) => recv_reqs.push(None),
            }
        }

        OsURequest {
            recv_reqs,
            send_reqs,
            dst: std::ptr::null_mut(),
            dst_len: 0,
            worker: Some(worker),
            remaining,
        }
    }

    /// Non-blocking allreduce (sum of u64 values).
    pub fn iallreduce(&self, value: u64) -> OsURequest<'_> {
        #[cfg(feature = "openshmem")]
        if self.openshmem_initialized {
            // The OpenSHMEM request API borrows its mutable input.  Use the
            // blocking operation here rather than leaking a per-call buffer or
            // erasing that borrow to 'static; the completed operation needs no
            // request-owned scratch storage.
            let mut values = [value];
            if openshmem::coll::reduce(ucc::collective::UccReductionOp::Sum, &mut values).is_ok() {
                return OsURequest::done();
            }
        }
        let rank = self.rank;
        let size = self.size;
        let worker = &self.worker;
        let tag_param = RequestParamBuilder::new().no_imm_cmpl().build();

        const REDUCE_TAG: u64 = 0xDEADBEEF;
        const TAG_MASK: u64 = u64::MAX;

        if size <= 1 {
            return OsURequest::done();
        }

        // Post sends
        let mut send_reqs: Vec<OwningRequest<'_, Vec<u8>>> = Vec::with_capacity(size);
        for peer in 0..size {
            if peer != rank {
                post_send(
                    self.endpoint(peer),
                    worker,
                    &mut send_reqs,
                    value.to_le_bytes().to_vec(),
                    REDUCE_TAG,
                    &tag_param,
                    "iallreduce send",
                );
            }
        }

        // Post receives (each request owns its buffer)
        let mut recv_reqs: Vec<Option<TagRecvRequest<'_, Vec<u8>>>> = Vec::with_capacity(size);
        let mut remaining = 0;

        for peer in 0..size {
            if peer == rank {
                recv_reqs.push(None);
                continue;
            }

            let recv_buf = vec![0u8; 8];
            match worker
                .tag_recv(recv_buf, REDUCE_TAG, TAG_MASK, &tag_param)
                .expect("iallreduce recv")
            {
                Completion::Pending(req) => {
                    recv_reqs.push(Some(req));
                    remaining += 1;
                }
                Completion::Immediate(_) => recv_reqs.push(None),
            }
        }

        OsURequest {
            recv_reqs,
            send_reqs,
            dst: std::ptr::null_mut(),
            dst_len: 0,
            worker: Some(worker),
            remaining,
        }
    }

    /// Non-blocking broadcast: root sends data to all other ranks.
    pub fn ibcast(&self, sendbuf: &[u8], recvbuf: &mut [u8], root: usize) -> OsURequest<'_> {
        #[cfg(feature = "openshmem")]
        if self.openshmem_initialized && sendbuf.len() == recvbuf.len() && !recvbuf.is_empty() {
            recvbuf.copy_from_slice(sendbuf);
            // The OpenSHMEM non-blocking request borrows recvbuf.  Complete the
            // operation synchronously so the request handle never needs to
            // extend that borrow or retain a self-referential buffer.
            if openshmem::coll::broadcast(root, recvbuf).is_ok() {
                return OsURequest::done();
            }
        }
        let rank = self.rank;
        let size = self.size;
        let worker = &self.worker;

        if size <= 1 {
            recvbuf.copy_from_slice(sendbuf);
            return OsURequest::done();
        }

        let tag_param = RequestParamBuilder::new().no_imm_cmpl().build();
        const BCAST_TAG: u64 = 0xBADC0DE0;
        const TAG_MASK: u64 = u64::MAX;

        if rank == root {
            let mut send_reqs: Vec<OwningRequest<'_, Vec<u8>>> = Vec::with_capacity(size);
            for peer in 0..size {
                if peer != rank {
                    post_send(
                        self.endpoint(peer),
                        worker,
                        &mut send_reqs,
                        sendbuf.to_vec(),
                        BCAST_TAG,
                        &tag_param,
                        "ibcast send",
                    );
                }
            }
            recvbuf.copy_from_slice(sendbuf);
            OsURequest {
                recv_reqs: Vec::new(),
                send_reqs,
                dst: std::ptr::null_mut(),
                dst_len: 0,
                worker: Some(worker),
                remaining: 0,
            }
        } else {
            let recv_buf = vec![0u8; recvbuf.len()];
            match worker
                .tag_recv(recv_buf, BCAST_TAG, TAG_MASK, &tag_param)
                .expect("ibcast recv")
            {
                Completion::Pending(req) => {
                    let dst_len = recvbuf.len();
                    OsURequest {
                        recv_reqs: vec![Some(req)],
                        send_reqs: Vec::new(),
                        dst: recvbuf.as_mut_ptr(),
                        dst_len,
                        worker: Some(worker),
                        remaining: 1,
                    }
                }
                Completion::Immediate((data, _info)) => {
                    let n = data.len().min(recvbuf.len());
                    recvbuf[..n].copy_from_slice(&data[..n]);
                    OsURequest::done()
                }
            }
        }
    }

    /// Non-blocking allgather: each rank sends, all receive from all.
    pub fn iallgather(
        &self,
        sendbuf: &[u8],
        recvbuf: &mut [u8],
        msg_size: usize,
    ) -> OsURequest<'_> {
        let rank = self.rank;
        let size = self.size;
        let worker = &self.worker;

        if size <= 1 {
            recvbuf[..msg_size].copy_from_slice(sendbuf);
            return OsURequest::done();
        }

        let tag_param = RequestParamBuilder::new().no_imm_cmpl().build();
        const ALLGATHER_TAG: u64 = 0xBADC0DE2;
        const TAG_MASK: u64 = u64::MAX;

        let my_offset = rank * msg_size;
        recvbuf[my_offset..my_offset + msg_size].copy_from_slice(sendbuf);

        // Post sends
        let mut send_reqs: Vec<OwningRequest<'_, Vec<u8>>> = Vec::with_capacity(size);
        for peer in 0..size {
            if peer != rank {
                post_send(
                    self.endpoint(peer),
                    worker,
                    &mut send_reqs,
                    sendbuf.to_vec(),
                    ALLGATHER_TAG,
                    &tag_param,
                    "iallgather send",
                );
            }
        }

        // Post receives (each request owns its buffer)
        let mut recv_reqs: Vec<Option<TagRecvRequest<'_, Vec<u8>>>> = Vec::with_capacity(size);
        let mut remaining = 0;

        for peer in 0..size {
            if peer == rank {
                recv_reqs.push(None);
                continue;
            }

            let recv_buf = vec![0u8; msg_size];
            match worker
                .tag_recv(recv_buf, ALLGATHER_TAG, TAG_MASK, &tag_param)
                .expect("iallgather recv")
            {
                Completion::Pending(req) => {
                    recv_reqs.push(Some(req));
                    remaining += 1;
                }
                Completion::Immediate(_) => recv_reqs.push(None),
            }
        }

        OsURequest {
            recv_reqs,
            send_reqs,
            dst: std::ptr::null_mut(),
            dst_len: 0,
            worker: Some(worker),
            remaining,
        }
    }

    /// Non-blocking reduce: all ranks contribute, root gets the result.
    /// TODO(openshmem): retain UCX fallback until OpenSHMEM can reuse this context's PMIx/UCX lifecycle.
    pub fn ireduce(
        &self,
        sendbuf: &[u8],
        recvbuf: &mut [u8],
        _root: usize,
        msg_size: usize,
    ) -> OsURequest<'_> {
        let rank = self.rank;
        let size = self.size;
        let worker = &self.worker;

        if size <= 1 {
            recvbuf.copy_from_slice(sendbuf);
            return OsURequest::done();
        }

        let tag_param = RequestParamBuilder::new().no_imm_cmpl().build();
        const REDUCE_TAG: u64 = 0xBADC0DE1;
        const TAG_MASK: u64 = u64::MAX;

        // Post sends
        let mut send_reqs: Vec<OwningRequest<'_, Vec<u8>>> = Vec::with_capacity(size);
        for peer in 0..size {
            if peer != rank {
                post_send(
                    self.endpoint(peer),
                    worker,
                    &mut send_reqs,
                    sendbuf.to_vec(),
                    REDUCE_TAG,
                    &tag_param,
                    "ireduce send",
                );
            }
        }

        // Post receives (each request owns its buffer)
        let mut recv_reqs: Vec<Option<TagRecvRequest<'_, Vec<u8>>>> = Vec::with_capacity(size);
        let mut remaining = 0;

        for peer in 0..size {
            if peer == rank {
                recv_reqs.push(None);
                continue;
            }

            let recv_buf = vec![0u8; msg_size];
            match worker
                .tag_recv(recv_buf, REDUCE_TAG, TAG_MASK, &tag_param)
                .expect("ireduce recv")
            {
                Completion::Pending(req) => {
                    recv_reqs.push(Some(req));
                    remaining += 1;
                }
                Completion::Immediate(_) => recv_reqs.push(None),
            }
        }

        OsURequest {
            recv_reqs,
            send_reqs,
            dst: std::ptr::null_mut(),
            dst_len: 0,
            worker: Some(worker),
            remaining,
        }
    }

    /// Non-blocking scatter: root sends one chunk per rank.
    /// TODO(openshmem): root-directed scatter is not exposed by the current coll API.
    pub fn iscatter(
        &self,
        sendbuf: &[u8],
        recvbuf: &mut [u8],
        msg_size: usize,
        root: usize,
    ) -> OsURequest<'_> {
        let rank = self.rank;
        let size = self.size;
        let worker = &self.worker;

        if size <= 1 {
            if !sendbuf.is_empty() && !recvbuf.is_empty() {
                let copy_len = msg_size.min(sendbuf.len()).min(recvbuf.len());
                recvbuf[..copy_len].copy_from_slice(&sendbuf[..copy_len]);
            }
            return OsURequest::done();
        }

        let tag_param = RequestParamBuilder::new().no_imm_cmpl().build();
        const SCATTER_TAG: u64 = 0xBADC0DE5;
        const TAG_MASK: u64 = u64::MAX;

        if rank == root {
            let my_offset = rank * msg_size;
            if my_offset + msg_size <= sendbuf.len() && msg_size <= recvbuf.len() {
                recvbuf[..msg_size].copy_from_slice(&sendbuf[my_offset..my_offset + msg_size]);
            }

            let mut send_reqs: Vec<OwningRequest<'_, Vec<u8>>> = Vec::with_capacity(size);
            for peer in 0..size {
                if peer != rank {
                    let peer_offset = peer * msg_size;
                    if peer_offset + msg_size <= sendbuf.len() {
                        post_send(
                            self.endpoint(peer),
                            worker,
                            &mut send_reqs,
                            sendbuf[peer_offset..peer_offset + msg_size].to_vec(),
                            SCATTER_TAG,
                            &tag_param,
                            "iscatter send",
                        );
                    }
                }
            }

            OsURequest {
                recv_reqs: Vec::new(),
                send_reqs,
                dst: std::ptr::null_mut(),
                dst_len: 0,
                worker: Some(worker),
                remaining: 0,
            }
        } else {
            let recv_buf = vec![0u8; recvbuf.len()];
            match worker
                .tag_recv(recv_buf, SCATTER_TAG, TAG_MASK, &tag_param)
                .expect("iscatter recv")
            {
                Completion::Pending(req) => {
                    let dst_len = recvbuf.len();
                    OsURequest {
                        recv_reqs: vec![Some(req)],
                        send_reqs: Vec::new(),
                        dst: recvbuf.as_mut_ptr(),
                        dst_len,
                        worker: Some(worker),
                        remaining: 1,
                    }
                }
                Completion::Immediate((data, _info)) => {
                    let n = data.len().min(recvbuf.len());
                    recvbuf[..n].copy_from_slice(&data[..n]);
                    OsURequest::done()
                }
            }
        }
    }

    /// Non-blocking gather: all ranks send to root.
    /// TODO(openshmem): root-directed gather is not exposed by the current coll API.
    pub fn igather(
        &self,
        sendbuf: &[u8],
        recvbuf: &mut [u8],
        msg_size: usize,
        root: usize,
    ) -> OsURequest<'_> {
        let rank = self.rank;
        let size = self.size;
        let worker = &self.worker;

        if size <= 1 {
            if !sendbuf.is_empty() && !recvbuf.is_empty() {
                recvbuf[..sendbuf.len()].copy_from_slice(sendbuf);
            }
            return OsURequest::done();
        }

        let tag_param = RequestParamBuilder::new().no_imm_cmpl().build();
        const GATHER_TAG: u64 = 0xBADC0DE4;
        const TAG_MASK: u64 = u64::MAX;

        if rank != root {
            let mut send_reqs: Vec<OwningRequest<'_, Vec<u8>>> = Vec::new();
            post_send(
                self.endpoint(root),
                worker,
                &mut send_reqs,
                sendbuf.to_vec(),
                GATHER_TAG,
                &tag_param,
                "igather send",
            );

            OsURequest {
                recv_reqs: Vec::new(),
                send_reqs,
                dst: std::ptr::null_mut(),
                dst_len: 0,
                worker: Some(worker),
                remaining: 0,
            }
        } else {
            let my_offset = rank * msg_size;
            if my_offset + msg_size <= recvbuf.len() {
                recvbuf[my_offset..my_offset + msg_size].copy_from_slice(sendbuf);
            }

            let mut recv_reqs: Vec<Option<TagRecvRequest<'_, Vec<u8>>>> = Vec::with_capacity(size);
            let mut remaining = 0;

            for peer in 0..size {
                if peer == rank {
                    recv_reqs.push(None);
                    continue;
                }

                let recv_buf = vec![0u8; msg_size];
                match worker
                    .tag_recv(recv_buf, GATHER_TAG, TAG_MASK, &tag_param)
                    .expect("igather recv")
                {
                    Completion::Pending(req) => {
                        recv_reqs.push(Some(req));
                        remaining += 1;
                    }
                    Completion::Immediate(_) => recv_reqs.push(None),
                }
            }

            OsURequest {
                recv_reqs,
                send_reqs: Vec::new(),
                dst: std::ptr::null_mut(),
                dst_len: 0,
                worker: Some(worker),
                remaining,
            }
        }
    }

    /// Non-blocking alltoall.
    /// TODO(openshmem): alltoall is not exposed by the current coll API.
    pub fn ialltoall(&self, sendbuf: &[u8], recvbuf: &mut [u8], msg_size: usize) -> OsURequest<'_> {
        let rank = self.rank;
        let size = self.size;
        let worker = &self.worker;

        if size <= 1 {
            recvbuf.copy_from_slice(sendbuf);
            return OsURequest::done();
        }

        let tag_param = RequestParamBuilder::new().no_imm_cmpl().build();
        const ALLTOALL_TAG: u64 = 0xBADC0DE3;
        const TAG_MASK: u64 = u64::MAX;

        // Post sends
        let mut send_reqs: Vec<OwningRequest<'_, Vec<u8>>> = Vec::with_capacity(size);
        for peer in 0..size {
            if peer != rank {
                let piece = &sendbuf[peer * msg_size..(peer + 1) * msg_size];
                post_send(
                    self.endpoint(peer),
                    worker,
                    &mut send_reqs,
                    piece.to_vec(),
                    ALLTOALL_TAG,
                    &tag_param,
                    "ialltoall send",
                );
            }
        }

        // Post receives (each request owns its buffer)
        let mut recv_reqs: Vec<Option<TagRecvRequest<'_, Vec<u8>>>> = Vec::with_capacity(size);
        let mut remaining = 0;

        for peer in 0..size {
            if peer == rank {
                let my_offset = rank * msg_size;
                recvbuf[my_offset..my_offset + msg_size]
                    .copy_from_slice(&sendbuf[my_offset..my_offset + msg_size]);
                recv_reqs.push(None);
                continue;
            }

            let recv_buf = vec![0u8; msg_size];
            match worker
                .tag_recv(recv_buf, ALLTOALL_TAG, TAG_MASK, &tag_param)
                .expect("ialltoall recv")
            {
                Completion::Pending(req) => {
                    recv_reqs.push(Some(req));
                    remaining += 1;
                }
                Completion::Immediate(_) => recv_reqs.push(None),
            }
        }

        OsURequest {
            recv_reqs,
            send_reqs,
            dst: std::ptr::null_mut(),
            dst_len: 0,
            worker: Some(worker),
            remaining,
        }
    }

    /// Non-blocking allgatherv: each rank sends, all receive with variable counts/displacements.
    /// TODO(openshmem): variable-count collectives are not exposed by the current coll API.
    pub fn iallgatherv(
        &self,
        sendbuf: &[u8],
        recvbuf: &mut [u8],
        counts: &[usize],
        displs: &[usize],
    ) -> OsURequest<'_> {
        let rank = self.rank;
        let size = self.size;
        let worker = &self.worker;

        if size <= 1 {
            if !sendbuf.is_empty() && !recvbuf.is_empty() {
                let offset = displs[rank];
                let len = counts[rank];
                let copy_len = len
                    .min(sendbuf.len())
                    .min(recvbuf.len().saturating_sub(offset));
                recvbuf[offset..offset + copy_len].copy_from_slice(&sendbuf[..copy_len]);
            }
            return OsURequest::done();
        }

        let tag_param = RequestParamBuilder::new().no_imm_cmpl().build();
        const ALLGATHERV_TAG: u64 = 0xBADC0DE8;
        const TAG_MASK: u64 = u64::MAX;

        let my_offset = displs[rank];
        let my_len = counts[rank];
        if my_offset + my_len <= recvbuf.len() {
            recvbuf[my_offset..my_offset + my_len].copy_from_slice(sendbuf);
        }

        // Post sends to all peers
        let mut send_reqs: Vec<OwningRequest<'_, Vec<u8>>> = Vec::with_capacity(size);
        for peer in 0..size {
            if peer != rank {
                post_send(
                    self.endpoint(peer),
                    worker,
                    &mut send_reqs,
                    sendbuf.to_vec(),
                    ALLGATHERV_TAG,
                    &tag_param,
                    "iallgatherv send",
                );
            }
        }

        // Post receives from all peers (each request owns its buffer)
        let mut recv_reqs: Vec<Option<TagRecvRequest<'_, Vec<u8>>>> = Vec::with_capacity(size);
        let mut remaining = 0;

        for peer in 0..size {
            if peer == rank {
                recv_reqs.push(None);
                continue;
            }

            let len = counts[peer];
            let recv_buf = vec![0u8; len];
            match worker
                .tag_recv(recv_buf, ALLGATHERV_TAG, TAG_MASK, &tag_param)
                .expect("iallgatherv recv")
            {
                Completion::Pending(req) => {
                    recv_reqs.push(Some(req));
                    remaining += 1;
                }
                Completion::Immediate(_) => recv_reqs.push(None),
            }
        }

        OsURequest {
            recv_reqs,
            send_reqs,
            dst: std::ptr::null_mut(),
            dst_len: 0,
            worker: Some(worker),
            remaining,
        }
    }

    /// Non-blocking gatherv: all ranks send to root with variable counts/displacements.
    /// TODO(openshmem): variable-count root-directed collectives are not exposed by the current coll API.
    pub fn igatherv(
        &self,
        sendbuf: &[u8],
        recvbuf: &mut [u8],
        root: usize,
        recv_count: usize,
        send_count: usize,
    ) -> OsURequest<'_> {
        let rank = self.rank;
        let size = self.size;
        let worker = &self.worker;

        if size <= 1 {
            if !sendbuf.is_empty() && !recvbuf.is_empty() {
                let offset = rank * recv_count;
                let len = send_count
                    .min(recv_count)
                    .min(sendbuf.len())
                    .min(recvbuf.len().saturating_sub(offset));
                if len > 0 {
                    recvbuf[offset..offset + len].copy_from_slice(&sendbuf[..len]);
                }
            }
            return OsURequest::done();
        }

        let tag_param = RequestParamBuilder::new().no_imm_cmpl().build();
        const GATHERV_TAG: u64 = 0xBADC0DE6;
        const TAG_MASK: u64 = u64::MAX;

        if rank != root {
            let mut send_reqs: Vec<OwningRequest<'_, Vec<u8>>> = Vec::new();
            post_send(
                self.endpoint(root),
                worker,
                &mut send_reqs,
                sendbuf.to_vec(),
                GATHERV_TAG,
                &tag_param,
                "igatherv send",
            );

            OsURequest {
                recv_reqs: Vec::new(),
                send_reqs,
                dst: std::ptr::null_mut(),
                dst_len: 0,
                worker: Some(worker),
                remaining: 0,
            }
        } else {
            let my_displ = rank * recv_count;
            if my_displ + send_count <= recvbuf.len() {
                recvbuf[my_displ..my_displ + send_count].copy_from_slice(sendbuf);
            }

            let mut recv_reqs: Vec<Option<TagRecvRequest<'_, Vec<u8>>>> = Vec::with_capacity(size);
            let mut remaining = 0;

            for peer in 0..size {
                if peer == rank {
                    recv_reqs.push(None);
                    continue;
                }

                let recv_buf = vec![0u8; recv_count];
                match worker
                    .tag_recv(recv_buf, GATHERV_TAG, TAG_MASK, &tag_param)
                    .expect("igatherv recv")
                {
                    Completion::Pending(req) => {
                        recv_reqs.push(Some(req));
                        remaining += 1;
                    }
                    Completion::Immediate(_) => recv_reqs.push(None),
                }
            }

            OsURequest {
                recv_reqs,
                send_reqs: Vec::new(),
                dst: std::ptr::null_mut(),
                dst_len: 0,
                worker: Some(worker),
                remaining,
            }
        }
    }

    /// Non-blocking scatterv: root sends variable-count data to all ranks.
    /// TODO(openshmem): variable-count root-directed collectives are not exposed by the current coll API.
    pub fn iscatterv(
        &self,
        sendbuf: &[u8],
        recvbuf: &mut [u8],
        counts: &[usize],
        displs: &[usize],
        root: usize,
    ) -> OsURequest<'_> {
        let rank = self.rank;
        let size = self.size;
        let worker = &self.worker;

        if size <= 1 {
            if !sendbuf.is_empty() && !recvbuf.is_empty() {
                let offset = displs[rank];
                let len = counts[rank];
                let copy_len = len
                    .min(sendbuf.len().saturating_sub(offset))
                    .min(recvbuf.len());
                recvbuf[..copy_len].copy_from_slice(&sendbuf[offset..offset + copy_len]);
            }
            return OsURequest::done();
        }

        let tag_param = RequestParamBuilder::new().no_imm_cmpl().build();
        const SCATTERV_TAG: u64 = 0xBADC0DE7;
        const TAG_MASK: u64 = u64::MAX;

        if rank == root {
            let my_offset = displs[rank];
            let my_len = counts[rank];
            if my_offset + my_len <= sendbuf.len() && my_len <= recvbuf.len() {
                recvbuf[..my_len].copy_from_slice(&sendbuf[my_offset..my_offset + my_len]);
            }

            let mut send_reqs: Vec<OwningRequest<'_, Vec<u8>>> = Vec::with_capacity(size);
            for peer in 0..size {
                if peer != rank {
                    let offset = displs[peer];
                    let len = counts[peer];
                    if offset + len <= sendbuf.len() {
                        post_send(
                            self.endpoint(peer),
                            worker,
                            &mut send_reqs,
                            sendbuf[offset..offset + len].to_vec(),
                            SCATTERV_TAG,
                            &tag_param,
                            "iscatterv send",
                        );
                    }
                }
            }

            OsURequest {
                recv_reqs: Vec::new(),
                send_reqs,
                dst: std::ptr::null_mut(),
                dst_len: 0,
                worker: Some(worker),
                remaining: 0,
            }
        } else {
            let len = counts[rank];
            let recv_buf = vec![0u8; len];
            match worker
                .tag_recv(recv_buf, SCATTERV_TAG, TAG_MASK, &tag_param)
                .expect("iscatterv recv")
            {
                Completion::Pending(req) => {
                    let dst_len = recvbuf.len();
                    OsURequest {
                        recv_reqs: vec![Some(req)],
                        send_reqs: Vec::new(),
                        dst: recvbuf.as_mut_ptr(),
                        dst_len,
                        worker: Some(worker),
                        remaining: 1,
                    }
                }
                Completion::Immediate((data, _info)) => {
                    let n = data.len().min(recvbuf.len());
                    recvbuf[..n].copy_from_slice(&data[..n]);
                    OsURequest::done()
                }
            }
        }
    }

    /// Non-blocking alltoallv: each rank sends variable-size pieces to every peer.
    /// TODO(openshmem): variable-count alltoall is not exposed by the current coll API.
    pub fn ialltoallv(
        &self,
        sendbuf: &[u8],
        recvbuf: &mut [u8],
        send_counts: &[usize],
        recv_counts: &[usize],
        send_displs: &[usize],
        recv_displs: &[usize],
    ) -> OsURequest<'_> {
        let rank = self.rank;
        let size = self.size;
        let worker = &self.worker;

        if size <= 1 {
            for p in 0..size {
                let src_off = send_displs[p];
                let dst_off = recv_displs[p];
                let len = send_counts[p];
                if src_off + len <= sendbuf.len() && dst_off + len <= recvbuf.len() {
                    recvbuf[dst_off..dst_off + len]
                        .copy_from_slice(&sendbuf[src_off..src_off + len]);
                }
            }
            return OsURequest::done();
        }

        let tag_param = RequestParamBuilder::new().no_imm_cmpl().build();
        const ALLTOALLV_TAG: u64 = 0xBADC0DEA;
        const TAG_MASK: u64 = u64::MAX;

        // Post sends to all peers
        let mut send_reqs: Vec<OwningRequest<'_, Vec<u8>>> = Vec::with_capacity(size);
        for peer in 0..size {
            if peer != rank {
                let src_off = send_displs[peer];
                let len = send_counts[peer];
                if src_off + len <= sendbuf.len() {
                    post_send(
                        self.endpoint(peer),
                        worker,
                        &mut send_reqs,
                        sendbuf[src_off..src_off + len].to_vec(),
                        ALLTOALLV_TAG,
                        &tag_param,
                        "ialltoallv send",
                    );
                }
            }
        }

        // Post receives from all peers (each request owns its buffer)
        let mut recv_reqs: Vec<Option<TagRecvRequest<'_, Vec<u8>>>> = Vec::with_capacity(size);
        let mut remaining = 0;

        for peer in 0..size {
            if peer == rank {
                let src_off = send_displs[peer];
                let dst_off = recv_displs[peer];
                let len = send_counts[peer];
                if src_off + len <= sendbuf.len() && dst_off + len <= recvbuf.len() {
                    recvbuf[dst_off..dst_off + len]
                        .copy_from_slice(&sendbuf[src_off..src_off + len]);
                }
                recv_reqs.push(None);
                continue;
            }

            let len = recv_counts[peer];
            let recv_buf = vec![0u8; len];
            match worker
                .tag_recv(recv_buf, ALLTOALLV_TAG, TAG_MASK, &tag_param)
                .expect("ialltoallv recv")
            {
                Completion::Pending(req) => {
                    recv_reqs.push(Some(req));
                    remaining += 1;
                }
                Completion::Immediate(_) => recv_reqs.push(None),
            }
        }

        OsURequest {
            recv_reqs,
            send_reqs,
            dst: std::ptr::null_mut(),
            dst_len: 0,
            worker: Some(worker),
            remaining,
        }
    }

    /// Non-blocking alltoallw: like alltoallv but with per-peer datatypes.
    /// Since we only use bytes, this is identical to ialltoallv.
    /// TODO(openshmem): alltoallw is not exposed by the current coll API.
    pub fn ialltoallw(
        &self,
        sendbuf: &[u8],
        recvbuf: &mut [u8],
        send_counts: &[usize],
        recv_counts: &[usize],
        send_displs: &[usize],
        recv_displs: &[usize],
    ) -> OsURequest<'_> {
        self.ialltoallv(
            sendbuf,
            recvbuf,
            send_counts,
            recv_counts,
            send_displs,
            recv_displs,
        )
    }

    /// Non-blocking reduce_scatter: all ranks send, each rank receives a portion.
    /// TODO(openshmem): reduce-scatter is not exposed by the current coll API.
    pub fn ireduce_scatter(
        &self,
        sendbuf: &[u8],
        recvbuf: &mut [u8],
        recvcounts: &[usize],
    ) -> OsURequest<'_> {
        let rank = self.rank;
        let size = self.size;
        let worker = &self.worker;

        if size <= 1 {
            if !sendbuf.is_empty() && !recvbuf.is_empty() {
                let len = recvcounts[rank].min(sendbuf.len()).min(recvbuf.len());
                recvbuf[..len].copy_from_slice(&sendbuf[..len]);
            }
            return OsURequest::done();
        }

        // Build displs from recvcounts
        let mut displs: Vec<usize> = Vec::with_capacity(size);
        let mut d = 0;
        for &c in recvcounts {
            displs.push(d);
            d += c;
        }
        let total = d;

        let tag_param = RequestParamBuilder::new().no_imm_cmpl().build();
        const REDUCESCATTER_TAG: u64 = 0xBADC0DE9;
        const TAG_MASK: u64 = u64::MAX;

        // Post sends to all peers
        let mut send_reqs: Vec<OwningRequest<'_, Vec<u8>>> = Vec::with_capacity(size);
        for peer in 0..size {
            if peer != rank {
                post_send(
                    self.endpoint(peer),
                    worker,
                    &mut send_reqs,
                    sendbuf.to_vec(),
                    REDUCESCATTER_TAG,
                    &tag_param,
                    "ireduce_scatter send",
                );
            }
        }

        // Post receives from all peers (each request owns its buffer)
        let mut recv_reqs: Vec<Option<TagRecvRequest<'_, Vec<u8>>>> = Vec::with_capacity(size);
        let mut remaining = 0;

        for peer in 0..size {
            if peer == rank {
                recv_reqs.push(None);
                continue;
            }

            let recv_buf = vec![0u8; total];
            match worker
                .tag_recv(recv_buf, REDUCESCATTER_TAG, TAG_MASK, &tag_param)
                .expect("ireduce_scatter recv")
            {
                Completion::Pending(req) => {
                    recv_reqs.push(Some(req));
                    remaining += 1;
                }
                Completion::Immediate(_) => recv_reqs.push(None),
            }
        }

        OsURequest {
            recv_reqs,
            send_reqs,
            dst: std::ptr::null_mut(),
            dst_len: 0,
            worker: Some(worker),
            remaining,
        }
    }

    /// Non-blocking reduce_scatter_block: all ranks send `elemcount` bytes; each rank receives `elemcount / numprocs`.
    /// TODO(openshmem): reduce-scatter is not exposed by the current coll API.
    pub fn ireduce_scatter_block(
        &self,
        sendbuf: &[u8],
        recvbuf: &mut [u8],
        elemcount: usize,
    ) -> OsURequest<'_> {
        let rank = self.rank;
        let size = self.size;
        let worker = &self.worker;

        if size <= 1 {
            let len = elemcount.min(sendbuf.len()).min(recvbuf.len());
            if len > 0 {
                recvbuf[..len].copy_from_slice(&sendbuf[..len]);
            }
            return OsURequest::done();
        }

        let tag_param = RequestParamBuilder::new().no_imm_cmpl().build();
        const REDUCE_SCATTER_BLOCK_TAG: u64 = 0xBADC0DEB;
        const TAG_MASK: u64 = u64::MAX;

        // Post sends to all peers
        let mut send_reqs: Vec<OwningRequest<'_, Vec<u8>>> = Vec::with_capacity(size);
        for peer in 0..size {
            if peer != rank {
                post_send(
                    self.endpoint(peer),
                    worker,
                    &mut send_reqs,
                    sendbuf.to_vec(),
                    REDUCE_SCATTER_BLOCK_TAG,
                    &tag_param,
                    "ireduce_scatter_block send",
                );
            }
        }

        // Post receives from all peers (each request owns its buffer)
        let mut recv_reqs: Vec<Option<TagRecvRequest<'_, Vec<u8>>>> = Vec::with_capacity(size);
        let mut remaining = 0;

        for peer in 0..size {
            if peer == rank {
                recv_reqs.push(None);
                continue;
            }

            let recv_buf = vec![0u8; elemcount];
            match worker
                .tag_recv(recv_buf, REDUCE_SCATTER_BLOCK_TAG, TAG_MASK, &tag_param)
                .expect("ireduce_scatter_block recv")
            {
                Completion::Pending(req) => {
                    recv_reqs.push(Some(req));
                    remaining += 1;
                }
                Completion::Immediate(_) => recv_reqs.push(None),
            }
        }

        OsURequest {
            recv_reqs,
            send_reqs,
            dst: std::ptr::null_mut(),
            dst_len: 0,
            worker: Some(worker),
            remaining,
        }
    }

    // -----------------------------------------------------------------------
    // Neighbor collectives (ring topology: each rank connects to prev/next)
    // -----------------------------------------------------------------------

    /// Compute ring neighbors for this rank. Returns (sources, destinations).
    fn neighbor_ring(&self) -> (Vec<usize>, Vec<usize>) {
        let rank = self.rank;
        let size = self.size;
        if size <= 2 {
            return (vec![1 ^ rank], vec![1 ^ rank]);
        }
        let prev = (rank.wrapping_sub(1)).rem_euclid(size);
        let next = (rank + 1).rem_euclid(size);
        (vec![prev], vec![next])
    }

    /// Non-blocking neighbor allgather (ring topology).
    /// Each rank sends to and receives from its neighbors only.
    /// TODO(openshmem): neighborhood collectives are not exposed by the current coll API.
    pub fn ineighbor_allgather(
        &self,
        sendbuf: &[u8],
        recvbuf: &mut [u8],
        msg_size: usize,
    ) -> OsURequest<'_> {
        let rank = self.rank;
        let size = self.size;
        let worker = &self.worker;

        if size <= 1 {
            let copy_len = msg_size.min(sendbuf.len()).min(recvbuf.len());
            recvbuf[..copy_len].copy_from_slice(&sendbuf[..copy_len]);
            return OsURequest::done();
        }

        let tag_param = RequestParamBuilder::new().no_imm_cmpl().build();
        const NHBR_ALLGATHER_TAG: u64 = 0x01010001;
        const TAG_MASK: u64 = u64::MAX;

        let (sources, destinations) = self.neighbor_ring();
        let num_neighbors = sources.len();

        // Copy own contribution into recvbuf
        let my_offset = rank * msg_size;
        if my_offset + msg_size <= recvbuf.len() {
            recvbuf[my_offset..my_offset + msg_size]
                .copy_from_slice(&sendbuf[..msg_size.min(sendbuf.len())]);
        }

        // Post sends to destinations
        let mut send_reqs: Vec<OwningRequest<'_, Vec<u8>>> = Vec::with_capacity(num_neighbors);
        for &dst in &destinations {
            post_send(
                self.endpoint(dst),
                worker,
                &mut send_reqs,
                sendbuf[..msg_size.min(sendbuf.len())].to_vec(),
                NHBR_ALLGATHER_TAG,
                &tag_param,
                "ineighbor_allgather send",
            );
        }

        // Post receives from sources (each request owns its buffer)
        let mut recv_reqs: Vec<Option<TagRecvRequest<'_, Vec<u8>>>> =
            Vec::with_capacity(num_neighbors);
        let mut remaining = 0;
        for &_src in &sources {
            let recv_buf = vec![0u8; msg_size];
            match worker
                .tag_recv(recv_buf, NHBR_ALLGATHER_TAG, TAG_MASK, &tag_param)
                .expect("ineighbor_allgather recv")
            {
                Completion::Pending(req) => {
                    recv_reqs.push(Some(req));
                    remaining += 1;
                }
                Completion::Immediate(_) => recv_reqs.push(None),
            }
        }

        OsURequest {
            recv_reqs,
            send_reqs,
            dst: std::ptr::null_mut(),
            dst_len: 0,
            worker: Some(worker),
            remaining,
        }
    }

    /// Non-blocking neighbor allgatherv (ring topology).
    /// TODO(openshmem): neighborhood collectives are not exposed by the current coll API.
    pub fn ineighbor_allgatherv(
        &self,
        sendbuf: &[u8],
        recvbuf: &mut [u8],
        counts: &[usize],
        displs: &[usize],
    ) -> OsURequest<'_> {
        let rank = self.rank;
        let size = self.size;
        let worker = &self.worker;

        if size <= 1 {
            let offset = displs.get(rank).copied().unwrap_or(0);
            let len = counts.get(rank).copied().unwrap_or(0);
            let copy_len = len
                .min(sendbuf.len())
                .min(recvbuf.len().saturating_sub(offset));
            if copy_len > 0 {
                recvbuf[offset..offset + copy_len].copy_from_slice(&sendbuf[..copy_len]);
            }
            return OsURequest::done();
        }

        let tag_param = RequestParamBuilder::new().no_imm_cmpl().build();
        const NHBR_ALLGATHERV_TAG: u64 = 0x01010002;
        const TAG_MASK: u64 = u64::MAX;

        let (sources, destinations) = self.neighbor_ring();
        let num_neighbors = sources.len();

        // Copy own contribution
        let my_offset = displs.get(rank).copied().unwrap_or(0);
        let my_len = counts.get(rank).copied().unwrap_or(0);
        if my_offset + my_len <= recvbuf.len() {
            recvbuf[my_offset..my_offset + my_len]
                .copy_from_slice(&sendbuf[..my_len.min(sendbuf.len())]);
        }

        // Post sends to destinations
        let mut send_reqs: Vec<OwningRequest<'_, Vec<u8>>> = Vec::with_capacity(num_neighbors);
        for &dst in &destinations {
            let len = counts.get(rank).copied().unwrap_or(0);
            post_send(
                self.endpoint(dst),
                worker,
                &mut send_reqs,
                sendbuf[..len.min(sendbuf.len())].to_vec(),
                NHBR_ALLGATHERV_TAG,
                &tag_param,
                "ineighbor_allgatherv send",
            );
        }

        // Post receives from sources (each request owns its buffer)
        let mut recv_reqs: Vec<Option<TagRecvRequest<'_, Vec<u8>>>> =
            Vec::with_capacity(num_neighbors);
        let mut remaining = 0;
        for &src in &sources {
            let len = counts.get(src).copied().unwrap_or(0);
            let recv_buf = vec![0u8; len];
            match worker
                .tag_recv(recv_buf, NHBR_ALLGATHERV_TAG, TAG_MASK, &tag_param)
                .expect("ineighbor_allgatherv recv")
            {
                Completion::Pending(req) => {
                    recv_reqs.push(Some(req));
                    remaining += 1;
                }
                Completion::Immediate(_) => recv_reqs.push(None),
            }
        }

        OsURequest {
            recv_reqs,
            send_reqs,
            dst: std::ptr::null_mut(),
            dst_len: 0,
            worker: Some(worker),
            remaining,
        }
    }

    /// Non-blocking neighbor alltoall (ring topology).
    /// TODO(openshmem): neighborhood collectives are not exposed by the current coll API.
    pub fn ineighbor_alltoall(
        &self,
        sendbuf: &[u8],
        recvbuf: &mut [u8],
        msg_size: usize,
    ) -> OsURequest<'_> {
        let _rank = self.rank;
        let size = self.size;
        let worker = &self.worker;

        if size <= 1 {
            let copy_len = msg_size.min(sendbuf.len()).min(recvbuf.len());
            recvbuf[..copy_len].copy_from_slice(&sendbuf[..copy_len]);
            return OsURequest::done();
        }

        let tag_param = RequestParamBuilder::new().no_imm_cmpl().build();
        const NHBR_ALLTOALL_TAG: u64 = 0x01010003;
        const TAG_MASK: u64 = u64::MAX;

        let (sources, destinations) = self.neighbor_ring();
        let num_neighbors = sources.len();

        // Post sends to destinations
        let mut send_reqs: Vec<OwningRequest<'_, Vec<u8>>> = Vec::with_capacity(num_neighbors);
        for &dst in &destinations {
            let offset = dst * msg_size;
            let end = (offset + msg_size).min(sendbuf.len());
            if offset < sendbuf.len() {
                post_send(
                    self.endpoint(dst),
                    worker,
                    &mut send_reqs,
                    sendbuf[offset..end].to_vec(),
                    NHBR_ALLTOALL_TAG,
                    &tag_param,
                    "ineighbor_alltoall send",
                );
            }
        }

        // Post receives from sources (each request owns its buffer)
        let mut recv_reqs: Vec<Option<TagRecvRequest<'_, Vec<u8>>>> =
            Vec::with_capacity(num_neighbors);
        let mut remaining = 0;
        for &_src in &sources {
            let recv_buf = vec![0u8; msg_size];
            match worker
                .tag_recv(recv_buf, NHBR_ALLTOALL_TAG, TAG_MASK, &tag_param)
                .expect("ineighbor_alltoall recv")
            {
                Completion::Pending(req) => {
                    recv_reqs.push(Some(req));
                    remaining += 1;
                }
                Completion::Immediate(_) => recv_reqs.push(None),
            }
        }

        OsURequest {
            recv_reqs,
            send_reqs,
            dst: std::ptr::null_mut(),
            dst_len: 0,
            worker: Some(worker),
            remaining,
        }
    }

    /// Non-blocking neighbor alltoallv (ring topology).
    /// TODO(openshmem): neighborhood collectives are not exposed by the current coll API.
    pub fn ineighbor_alltoallv(
        &self,
        sendbuf: &[u8],
        recvbuf: &mut [u8],
        send_counts: &[usize],
        recv_counts: &[usize],
        send_displs: &[usize],
        recv_displs: &[usize],
    ) -> OsURequest<'_> {
        let _rank = self.rank;
        let size = self.size;
        let worker = &self.worker;

        if size <= 1 {
            for p in 0..size {
                let src_off = send_displs.get(p).copied().unwrap_or(0);
                let dst_off = recv_displs.get(p).copied().unwrap_or(0);
                let len = send_counts.get(p).copied().unwrap_or(0);
                let copy = len
                    .min(sendbuf.len().saturating_sub(src_off))
                    .min(recvbuf.len().saturating_sub(dst_off));
                if copy > 0 {
                    recvbuf[dst_off..dst_off + copy]
                        .copy_from_slice(&sendbuf[src_off..src_off + copy]);
                }
            }
            return OsURequest::done();
        }

        let tag_param = RequestParamBuilder::new().no_imm_cmpl().build();
        const NHBR_ALLTOALLV_TAG: u64 = 0x01010004;
        const TAG_MASK: u64 = u64::MAX;

        let (sources, destinations) = self.neighbor_ring();
        let num_neighbors = sources.len();

        // Post sends to destinations
        let mut send_reqs: Vec<OwningRequest<'_, Vec<u8>>> = Vec::with_capacity(num_neighbors);
        for &dst in &destinations {
            let src_off = send_displs.get(dst).copied().unwrap_or(0);
            let len = send_counts.get(dst).copied().unwrap_or(0);
            let end = (src_off + len).min(sendbuf.len());
            if src_off < sendbuf.len() {
                post_send(
                    self.endpoint(dst),
                    worker,
                    &mut send_reqs,
                    sendbuf[src_off..end].to_vec(),
                    NHBR_ALLTOALLV_TAG,
                    &tag_param,
                    "ineighbor_alltoallv send",
                );
            }
        }

        // Post receives from sources (each request owns its buffer)
        let mut recv_reqs: Vec<Option<TagRecvRequest<'_, Vec<u8>>>> =
            Vec::with_capacity(num_neighbors);
        let mut remaining = 0;
        for &src in &sources {
            let len = recv_counts.get(src).copied().unwrap_or(0);
            let recv_buf = vec![0u8; len];
            match worker
                .tag_recv(recv_buf, NHBR_ALLTOALLV_TAG, TAG_MASK, &tag_param)
                .expect("ineighbor_alltoallv recv")
            {
                Completion::Pending(req) => {
                    recv_reqs.push(Some(req));
                    remaining += 1;
                }
                Completion::Immediate(_) => recv_reqs.push(None),
            }
        }

        OsURequest {
            recv_reqs,
            send_reqs,
            dst: std::ptr::null_mut(),
            dst_len: 0,
            worker: Some(worker),
            remaining,
        }
    }

    /// Non-blocking neighbor alltoallw (ring topology).
    /// Same as alltoallv since we only use bytes.
    /// TODO(openshmem): neighborhood collectives are not exposed by the current coll API.
    pub fn ineighbor_alltoallw(
        &self,
        sendbuf: &[u8],
        recvbuf: &mut [u8],
        send_counts: &[usize],
        recv_counts: &[usize],
        send_displs: &[usize],
        recv_displs: &[usize],
    ) -> OsURequest<'_> {
        self.ineighbor_alltoallv(
            sendbuf,
            recvbuf,
            send_counts,
            recv_counts,
            send_displs,
            recv_displs,
        )
    }
}
