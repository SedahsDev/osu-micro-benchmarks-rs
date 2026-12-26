//! CLI argument parsing for OSU Micro-Benchmarks.
//!
//! Matches the C reference flag set from `osu_util_options.h`.

use clap::{Parser, ValueEnum};

/// Minimum message size (bytes). Default: 1
pub const DEFAULT_MIN_MSG_SIZE: usize = 1;
/// Maximum message size (bytes). Default: 1048576 (1 MiB)
pub const DEFAULT_MAX_MSG_SIZE: usize = 1_048_576;
/// Message size increment (multiply by this each step). Default: 2
pub const DEFAULT_MSG_SIZE_INCR: usize = 2;
/// Cutoff between small and large message sizes. Default: 8192
pub const LARGE_MESSAGE_SIZE: usize = 8192;

/// The kind of benchmark, which sets the default iteration counts. They are
/// those of the C reference (`LAT_*`, `BW_*` and `COLL_*` in `osu_util.h`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BenchClass {
    Latency,
    Bandwidth,
    Collective,
}

impl BenchClass {
    /// Default iterations and warmup iterations for a message size.
    fn counts(self, msg_size: usize) -> (usize, usize) {
        match (self, msg_size > LARGE_MESSAGE_SIZE) {
            (Self::Latency, false) => (10_000, 100),
            (Self::Latency, true) => (1_000, 10),
            (Self::Bandwidth, false) => (100, 10),
            (Self::Bandwidth, true) => (20, 2),
            (Self::Collective, false) => (1_000, 100),
            (Self::Collective, true) => (100, 10),
        }
    }
}

/// Accelerator type matching C reference.
#[derive(Debug, Clone, Copy, Default, ValueEnum, PartialEq)]
#[clap(rename_all = "lower")]
pub enum AccelType {
    #[default]
    None,
    Cuda,
    Managed,
    Openacc,
    Rocm,
    Sycl,
}

/// MPI data type for benchmark operations.
#[derive(Debug, Clone, Copy, Default, ValueEnum, PartialEq)]
#[clap(rename_all = "lower")]
pub enum MpiDataType {
    #[default]
    All,
    MpiChar,
    MpiInt,
    MpiFloat,
    MpiDouble,
}

/// Benchmark CLI arguments matching the C reference implementation.
#[derive(Parser, Debug, Clone)]
#[command(
    version = "7.5.2",
    about = "OSU Micro-Benchmarks",
    disable_version_flag = true
)]
pub struct CliArgs {
    /// Minimum message size (bytes)
    #[arg(short = 'm', long = "message-size", default_value_t = 1)]
    pub min_message_size: usize,

    /// Maximum message size (bytes)
    #[arg(short = 'M', long = "max-message-size", default_value_t = 1_048_576)]
    pub max_message_size: usize,

    /// Number of iterations for timing [default: as in OSU 7.5.2, fewer above 8192 bytes]
    #[arg(short = 'i', long = "iterations", value_parser = parse_iterations)]
    pub iterations: Option<usize>,

    /// Message size increment (multiplier)
    #[arg(short = 'e', long = "increment", default_value_t = 2, value_parser = parse_increment)]
    pub message_size_incr: usize,

    /// Number of warmup iterations to skip before timing [default: as in OSU 7.5.2, fewer above 8192 bytes]
    #[arg(short = 'x', long = "skip")]
    pub skip: Option<usize>,

    /// Enable DDT (Derived Data Types) support
    #[arg(short = 'd', long = "ddt")]
    pub ddt: bool,

    /// Number of probes
    #[arg(short = 'n', long = "num-probes", default_value_t = 0)]
    pub num_probes: usize,

    /// Print rate (0 or 1)
    #[arg(short = 'r', long = "print-rate", default_value_t = 0)]
    pub print_rate: usize,

    /// Test type (e.g., "all")
    #[arg(long = "test", default_value = "all")]
    pub test: String,

    /// Accelerator type (cuda, managed, openacc, rocm, sycl)
    #[arg(long = "accel", value_enum, default_value_t = AccelType::None)]
    pub accel: AccelType,

    /// Source memory location
    #[arg(long = "src", default_value = "M")]
    pub src: char,

    /// Destination memory location
    #[arg(long = "dst", default_value = "M")]
    pub dst: char,

    /// Enable data validation
    #[arg(long = "validate")]
    pub validate: bool,

    /// Statistics percentile list (e.g., "99,90,50")
    #[arg(long = "stat")]
    pub stat: Option<String>,

    /// Output file path
    #[arg(long = "file")]
    pub file: Option<String>,

    /// MPI data type (all, mpi_char, mpi_int, mpi_float, mpi_double)
    #[arg(long = "dtype", value_enum, default_value_t = MpiDataType::All)]
    pub dtype: MpiDataType,

    /// Root rank for collective operations
    #[arg(long = "root", default_value_t = 0)]
    pub root: usize,

    /// Enable MPI_IN_PLACE support
    #[arg(long = "enable-inplace")]
    pub enable_inplace: bool,

    /// Enable session-based MPI initialization
    #[arg(long = "enable-session")]
    pub enable_session: bool,

    /// Enable tail latency reporting (P99, P90, P50)
    #[arg(long = "enable-tail-latency")]
    pub enable_tail_latency: bool,

    /// Enable graph output
    #[arg(long = "enable-graph")]
    pub enable_graph: bool,

    /// Enable terminal graph output
    #[arg(long = "enable-graph-term")]
    pub enable_graph_term: bool,

    /// Enable PNG graph output
    #[arg(long = "enable-graph-png")]
    pub enable_graph_png: bool,

    /// Enable PDF graph output
    #[arg(long = "enable-graph-pdf")]
    pub enable_graph_pdf: bool,

    /// Enable log validation
    #[arg(long = "enable-log-validation")]
    pub enable_log_validation: bool,

    /// Log validation directory path
    #[arg(long = "enable-log-validation-dir")]
    pub enable_log_validation_dir: Option<String>,

    /// Print full format listing (MIN/MAX latency in addition to AVERAGE)
    #[arg(short = 'f', long = "full")]
    pub full: bool,

    /// Array size for device (GPU) allocation
    #[arg(short = 'a', long = "array-size", default_value_t = 32)]
    pub array_size: usize,

    /// Number of test calls (for non-blocking collectives)
    #[arg(short = 't', long = "num-test-calls", default_value_t = 100)]
    pub num_test_calls: usize,

    /// Window size (number of messages before sync)
    #[arg(short = 'W', long = "window-size", default_value_t = 64)]
    pub window_size: usize,

    /// Number of pairs involved
    #[arg(short = 'p', long = "num-pairs")]
    pub num_pairs: Option<usize>,

    /// Vary the window size
    #[arg(short = 'V', long = "vary-window")]
    pub vary_window: bool,

    /// Buffer number (single or multiple)
    #[arg(short = 'b', long = "buffer-num", default_value = "single")]
    pub buffer_num: String,

    /// Validation warmup iterations
    #[arg(short = 'u', long = "validation-warmup", default_value_t = 5)]
    pub validation_warmup: usize,

    /// Graph output format (tty, png, pdf)
    #[arg(short = 'G', long = "graph")]
    pub graph: Option<String>,

    /// PAPI events and path
    #[arg(short = 'P', long = "papi")]
    pub papi: Option<String>,

    /// DDT type and parameters
    #[arg(short = 'D', long = "derived-data-type")]
    pub ddt_type: Option<String>,

    /// Neighborhood collective configuration
    #[arg(short = 'N', long = "neighborhood")]
    pub neighborhood: Option<String>,

    /// MPI type for data transfer
    #[arg(short = 'T', long = "type")]
    pub mpi_type: Option<String>,

    /// Sync option for one-sided operations
    #[arg(short = 's', long = "sync-option")]
    pub sync_option: Option<String>,

    /// Window option for one-sided operations
    #[arg(short = 'w', long = "win-options")]
    pub win_option: Option<String>,

    /// CUDA target for dummy computation
    #[arg(short = 'R', long = "cuda-target")]
    pub cuda_target: Option<String>,

    /// Number of partitions
    #[arg(short = 'q', long = "partitions", default_value_t = 8)]
    pub num_partitions: usize,

    /// Root rank configuration (fixed:N or rotate)
    #[arg(short = 'k', long = "root-rank", default_value = "fixed:0")]
    pub root_rank: String,

    /// Tail latency percentiles
    #[arg(short = 'z', long = "tail-lat", num_args = 0..=1, default_missing_value = "")]
    pub tail_lat: Option<String>,

    /// Validation flag (with optional log:dir)
    #[arg(short = 'c', long = "validation", num_args = 0..=1, default_missing_value = "")]
    pub validation: Option<String>,

    /// Session-based MPI initialization
    #[arg(short = 'I', long = "session")]
    pub session: bool,

    /// Run with MPI_IN_PLACE
    #[arg(short = 'l', long = "inplace")]
    pub inplace: bool,
}

impl CliArgs {
    /// Parse CLI arguments from std::env::args().
    pub fn parse() -> Self {
        Self::parse_from(std::env::args_os())
    }

    /// Get iterations for a given message size (small vs large cutoff). A value
    /// from the command line applies to all sizes, as in the C reference.
    pub fn get_iterations(&self, class: BenchClass, msg_size: usize) -> usize {
        self.iterations.unwrap_or(class.counts(msg_size).0)
    }

    /// Get skip count for a given message size, like [`Self::get_iterations`].
    pub fn get_skip(&self, class: BenchClass, msg_size: usize) -> usize {
        self.skip.unwrap_or(class.counts(msg_size).1)
    }
}

/// A timing average needs at least one iteration.
fn parse_iterations(value: &str) -> Result<usize, String> {
    parse_at_least(1, value)
}

/// Sizes would never grow with a smaller multiplier.
fn parse_increment(value: &str) -> Result<usize, String> {
    parse_at_least(2, value)
}

fn parse_at_least(min: usize, value: &str) -> Result<usize, String> {
    match value.parse() {
        Ok(value) if value >= min => Ok(value),
        Ok(_) => Err(format!("must be at least {min}")),
        Err(error) => Err(error.to_string()),
    }
}

/// Generate the list of message sizes to benchmark, from min to max using the increment.
///
/// Logic matches the C reference:
/// - Start at min_message_size (clamped to at least 1 byte — the
///   collectives reject empty buffers, so size 0 would panic).
/// - While <= max: push current size, then multiply it by the increment.
pub fn message_sizes(args: &CliArgs) -> Vec<usize> {
    let first = args.min_message_size.max(1);
    std::iter::successors(Some(first), |size| size.checked_mul(args.message_size_incr))
        .take_while(|size| *size <= args.max_message_size)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    /// `-m 0` must clamp to 1 byte instead of emitting size 0, which the
    /// collectives reject (empty buffers).
    #[test]
    fn message_sizes_clamps_zero_min_to_one() {
        let args = CliArgs::parse_from(["bin", "-m", "0", "-M", "8", "-e", "2"]);
        assert_eq!(message_sizes(&args), vec![1, 2, 4, 8]);
    }

    /// The default range has one size per power of two, also above
    /// `LARGE_MESSAGE_SIZE`.
    #[test]
    fn message_sizes_keep_doubling_up_to_the_maximum() {
        let args = CliArgs::parse_from(["bin"]);
        let expected: Vec<usize> = (0..=20).map(|power| 1 << power).collect();
        assert_eq!(message_sizes(&args), expected);

        let args = CliArgs::parse_from(["bin", "-m", "3", "-M", "50000", "-e", "10"]);
        assert_eq!(message_sizes(&args), vec![3, 30, 300, 3000, 30000]);
    }

    #[test]
    fn message_sizes_stop_before_they_overflow() {
        let max = usize::MAX.to_string();
        let args = CliArgs::parse_from(["bin", "-M", &max]);
        assert_eq!(message_sizes(&args).last(), Some(&(1 << (usize::BITS - 1))));
    }

    /// `LAT_*`, `BW_*` and `COLL_*` in the C reference's `osu_util.h`.
    #[test]
    fn default_counts_are_those_of_the_c_reference() {
        use BenchClass::*;
        let args = CliArgs::parse_from(["bin"]);
        for (class, small, large) in [
            (Latency, (10_000, 100), (1_000, 10)),
            (Bandwidth, (100, 10), (20, 2)),
            (Collective, (1_000, 100), (100, 10)),
        ] {
            let counts = |size| (args.get_iterations(class, size), args.get_skip(class, size));
            assert_eq!(counts(LARGE_MESSAGE_SIZE), small, "{class:?}");
            assert_eq!(counts(LARGE_MESSAGE_SIZE + 1), large, "{class:?}");
        }
    }

    #[test]
    fn explicit_counts_apply_to_all_sizes() {
        let args = CliArgs::parse_from(["bin", "-i", "7", "-x", "0"]);
        for size in [1, LARGE_MESSAGE_SIZE + 1] {
            let class = BenchClass::Collective;
            let counts = (args.get_iterations(class, size), args.get_skip(class, size));
            assert_eq!(counts, (7, 0));
        }
    }

    #[test]
    fn values_that_cannot_be_measured_are_refused() {
        for bad in [["bin", "-i", "0"], ["bin", "-e", "0"], ["bin", "-e", "1"]] {
            assert!(CliArgs::try_parse_from(bad).is_err(), "{bad:?}");
        }
    }
}
