//! UCC initialization and OOB (out-of-band) callbacks.
//!
//! `needless_range_loop` is allowed because `for peer in 0..n_eps` is the
//! idiomatic MPI-style rank iteration pattern used throughout this module.
//!
//! Wires UCC library → context → team with UCX-based OOB allgather callbacks.
//! The context is created through `UccContext::with_params` with the OOB
//! callbacks (context-level address exchange) and the team carries the same
//! OOB for team creation (#12).

#![allow(clippy::needless_range_loop)]

use std::cell::RefCell;
use std::os::raw::c_void;

use ucx_sys::ep;
use ucx_sys::worker;
use ucx_sys::{Completion, RequestParamBuilder, TagRecvRequest};

use ucc::context::{UccContext, UccContextParams};
use ucc::lib_init::UccLib;
use ucc::team::{UccOobColl, UccTeam, UccTeamParams};

use crate::runtime::constants::*;

/// Set to `1` to trace the OOB allgather on stderr (rank/peer/tag only —
/// no raw pointer values). Off by default so benchmark startup is quiet (#12).
fn oob_debug_enabled() -> bool {
    // A UCC callback may run before std's lazy env cache is warm on some
    // platforms; read the flag directly each time.
    std::env::var("OSU_OOB_DEBUG")
        .map(|v| v == "1")
        .unwrap_or(false)
}

/// Write a debug trace to stderr when `OSU_OOB_DEBUG=1`.
fn oob_dbg(msg: std::fmt::Arguments<'_>) {
    if oob_debug_enabled() {
        eprint!("{}", msg);
    }
}

/// Initialize UCC library, context, and team.
///
/// Steps:
/// 1. Store UCX worker + endpoints in thread-local OOB state
/// 2. Initialize UCC library
/// 3. Create UCC context with OOB allgather callback (uses UCX tag matching)
/// 4. Create UCC team with OOB callback for multi-process team setup
///
/// Returns None gracefully if any step fails — benchmarks fall back to UCX.
pub fn init_ucc(
    worker: &worker::Worker,
    endpoints: &[ep::Ep],
    rank: usize,
    size: usize,
) -> Option<ucc::team::UccTeam> {
    oob_dbg(format_args!(
        "[osu] Initializing UCC — rank={}, size={}\n",
        rank, size
    ));

    // 1. Store worker + endpoints in thread-local state for OOB callbacks
    OOB_STATE.with(|state| {
        let mut s = state.borrow_mut();
        s.worker = worker as *const worker::Worker;
        s.endpoints_ptr = endpoints.as_ptr();
        s.endpoints_len = endpoints.len();
        s.rank = rank;
    });

    // 2. Build OOB callback descriptor (safe wrapper; same C type feeds both
    //    the context and the team — ucc_context_oob_coll_t is an alias of
    //    ucc_oob_coll_t)
    let oob_coll = build_oob_coll(rank, size);

    // 3. Initialize UCC library
    let lib = match UccLib::init() {
        Ok(l) => l,
        Err(e) => {
            eprintln!("[osu] UCC lib init failed: {:?} — falling back to UCX", e);
            return None;
        }
    };

    // 4. Create UCC context WITH the OOB callbacks (#12): the params built
    //    with `with_oob` are now actually passed through `with_params`, so
    //    the context gets the OOB allgather for its address exchange instead
    //    of silently dropping it.
    let mut ctx_params = UccContextParams::default();
    ctx_params.with_oob(oob_coll);
    let ctx = match UccContext::with_params(lib, ctx_params) {
        Ok(c) => c,
        Err(e) => {
            eprintln!(
                "[osu] UCC context create failed: {:?} — falling back to UCX",
                e
            );
            return None;
        }
    };

    // 5. Create UCC team (team-level OOB is used by ucc_team_create)
    let mut team_params = UccTeamParams::default();
    team_params.with_team_size(size as u64);
    // For single-process mode, use EP=rank + team_size=size
    team_params.with_ep(rank as u64);
    team_params.with_oob(oob_coll);

    let team = match UccTeam::with_params(ctx, team_params) {
        Ok(t) => t,
        Err(e) => {
            eprintln!(
                "[osu] UCC team create failed: {:?} — falling back to UCX",
                e
            );
            return None;
        }
    };

    oob_dbg(format_args!(
        "[osu] UCC ready — rank={}, size={}\n",
        rank, size
    ));
    Some(team)
}

/// Build the OOB callback descriptor with proper function pointers and metadata.
fn build_oob_coll(rank: usize, size: usize) -> UccOobColl {
    UccOobColl {
        allgather: Some(ucc_oob_allgather),
        req_test: Some(ucc_oob_req_test),
        req_free: Some(ucc_oob_req_free),
        coll_info: std::ptr::null_mut(),
        n_oob_eps: size,
        oob_ep: rank,
    }
}

// ── Thread-local state for OOB callbacks ──
//
// UCC OOB callbacks are invoked synchronously during ucc_context_create /
// ucc_team_create_post. We stash the worker and endpoints in thread-local
// storage so the callbacks can access them without unsafe static lifetimes.

thread_local! {
    static OOB_STATE: RefCell<OobState> = const { RefCell::new(OobState::new()) };
}

struct OobState {
    worker: *const worker::Worker,
    endpoints_ptr: *const ep::Ep,
    endpoints_len: usize,
    rank: usize,
}

impl OobState {
    const fn new() -> Self {
        Self {
            worker: std::ptr::null(),
            endpoints_ptr: std::ptr::null(),
            endpoints_len: 0,
            rank: 0,
        }
    }
}

// ── UCC OOB Callbacks ──
//
// These callbacks implement the allgather primitive that UCC needs for
// context/team creation. We use UCX tag matching.

/// UCC OOB allgather callback.
///
/// Returns raw `ucc_status_t` (`i32`): `UCC_OK` on success,
/// `UCC_ERR_NO_MESSAGE` on failure.
unsafe extern "C" fn ucc_oob_allgather(
    src_buf: *mut c_void,
    recv_buf: *mut c_void,
    size: usize,
    _allgather_info: *mut c_void,
    request: *mut *mut c_void,
) -> i32 {
    if size == 0 || src_buf.is_null() || recv_buf.is_null() || request.is_null() {
        unsafe {
            if !request.is_null() {
                *request = std::ptr::null_mut();
            }
        }
        return ucc::UccError::Ok as i32;
    }

    let result = OOB_STATE.with(|state| {
        let s = state.borrow();
        let worker_ptr = s.worker;
        let endpoints_ptr = s.endpoints_ptr;
        let n_eps = s.endpoints_len;
        let my_rank = s.rank;

        if worker_ptr.is_null() || endpoints_ptr.is_null() || n_eps == 0 {
            return Err(());
        }

        unsafe {
            let worker = &*worker_ptr;
            let endpoints = std::slice::from_raw_parts(endpoints_ptr, n_eps);

            oob_dbg(format_args!(
                "[OOB] rank={} size={} n_eps={}\n",
                my_rank, size, n_eps
            ));

            // Place our own data at offset (my_rank * size)
            let my_offset = my_rank * size;
            std::ptr::copy_nonoverlapping(
                src_buf as *const u8,
                (recv_buf as *mut u8).add(my_offset),
                size,
            );

            let tag_param = RequestParamBuilder::new().no_imm_cmpl().build();

            // Phase 1: Post recv buffers for all peers (each request owns
            // its buffer until completion)
            let mut recv_reqs: Vec<Option<TagRecvRequest<'_, Vec<u8>>>> = Vec::with_capacity(n_eps);
            let mut recv_data: Vec<Option<Vec<u8>>> = Vec::with_capacity(n_eps);

            for peer in 0..n_eps {
                if peer == my_rank {
                    recv_reqs.push(None);
                    recv_data.push(None);
                    continue;
                }
                let buf = vec![0u8; size];
                let peer_tag = UCC_OOB_TAG_BASE + peer as u64;

                oob_dbg(format_args!(
                    "[OOB] rank={} posting recv from peer={} tag=0x{:x}\n",
                    my_rank, peer, peer_tag
                ));

                match worker.tag_recv(buf, peer_tag, UCC_OOB_TAG_MASK, &tag_param) {
                    Ok(Completion::Pending(req)) => {
                        recv_reqs.push(Some(req));
                        recv_data.push(None);
                    }
                    Ok(Completion::Immediate((data, _info))) => {
                        // Completed inline (no message expected yet, but be
                        // correct anyway): keep the payload for phase 3.
                        recv_reqs.push(None);
                        recv_data.push(Some(data));
                    }
                    Err(_) => {
                        recv_reqs.push(None);
                        recv_data.push(None);
                        return Err(());
                    }
                }
            }

            // Phase 2: Send our data to all peers (each send owns its copy
            // of the payload until it completes)
            for peer in 0..n_eps {
                if peer == my_rank {
                    continue;
                }
                let tag = UCC_OOB_TAG_BASE + my_rank as u64;
                let mut payload = Vec::with_capacity(size);
                std::ptr::copy_nonoverlapping(src_buf as *const u8, payload.as_mut_ptr(), size);
                // SAFETY: `size` bytes were just initialized above.
                payload.set_len(size);

                match endpoints[peer].tag_send(worker, payload, tag, &tag_param) {
                    Ok(Completion::Immediate(_)) => {}
                    Ok(Completion::Pending(mut pending)) => {
                        // Drive the send to completion before returning.
                        loop {
                            match pending.try_complete() {
                                Ok(_) => break,
                                Err(in_flight) => {
                                    pending = in_flight;
                                    let _ = worker.progress();
                                }
                            }
                        }
                    }
                    Err(_) => return Err(()),
                }
            }

            // Phase 3: Wait for all recv requests to complete and gather
            for peer in 0..n_eps {
                if peer == my_rank {
                    continue;
                }
                let data = if let Some(req) = recv_reqs[peer].take() {
                    let mut pending = req;
                    loop {
                        match pending.try_complete() {
                            Ok(outcome) => match outcome {
                                Ok((data, _info)) => break Some(data),
                                Err(_) => break None,
                            },
                            Err(in_flight) => {
                                pending = in_flight;
                                let _ = worker.progress();
                            }
                        }
                    }
                } else {
                    recv_data[peer].take()
                };

                if let Some(data) = data {
                    let peer_offset = peer * size;
                    let dst_ptr = (recv_buf as *mut u8).add(peer_offset);
                    std::ptr::copy_nonoverlapping(data.as_ptr(), dst_ptr, size);
                } else if peer != my_rank {
                    return Err(());
                }
            }

            *request = std::ptr::null_mut();
        }

        Ok(())
    });

    match result {
        Ok(()) => ucc::UccError::Ok as i32,
        Err(()) => ucc::UccError::ErrNoMessage as i32,
    }
}

/// UCC OOB request test callback.
///
/// The allgather completes synchronously and hands back a null request, so
/// every test reports completion.
unsafe extern "C" fn ucc_oob_req_test(_request: *mut c_void) -> i32 {
    ucc::UccError::Ok as i32
}

/// UCC OOB request free callback.
///
/// The allgather hands back a null request, so there is nothing to free.
unsafe extern "C" fn ucc_oob_req_free(_request: *mut c_void) -> i32 {
    ucc::UccError::Ok as i32
}
