//! Shared utilities for the OSU Micro-Benchmarks Rust reimplementation.
//!
//! Provides CLI argument parsing, output formatting, timing utilities,
//! runtime initialization (OpenSHMEM: PMIx bootstrap, UCX transport,
//! symmetric heap, UCC collectives), and library path helpers.

pub mod cli;
pub mod device;
pub mod libp;
pub mod nbc;
pub mod output;
pub mod runtime;
pub mod timing;
