//! Helper functions for the runtime module.

use ucx_sys::ep;
use ucx_sys::worker;

use crate::runtime::ucx_io::flush_blocking;

/// Flush an endpoint by flushing the worker.
///
/// `Worker::flush` flushes all AM/RMA on this worker, which is what the
/// fence-synchronized one-sided benchmarks need; the endpoint argument is
/// kept for call-site clarity about which peer's operations are in flight.
pub fn flush_ep_blocking(worker: &worker::Worker, _ep: &ep::Ep, param: &ucx_sys::RequestParam) {
    flush_blocking(worker, param);
}
