//! One-sided RMA benchmarks for the OSU Micro-Benchmarks suite.
//!
//! Implements the one-sided family (`osu_put_latency`, `osu_put_bw`,
//! `osu_put_bibw`, `osu_get_latency`, `osu_get_bw`, `osu_acc_latency`,
//! `osu_fop_latency`, `osu_cas_latency`, `osu_get_acc_latency`) on
//! OpenSHMEM primitives: symmetric-heap RMA windows addressed by
//! symmetric address, `openshmem::rma` puts/gets (blocking and non-blocking request
//! windows for the bandwidth bins), and `openshmem::rma` remote atomics for
//! the accumulate/fetch-and-op/compare-and-swap bins.
