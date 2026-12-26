//! Output formatting matching the C reference implementation.
//!
//! The C reference uses `FIELD_WIDTH = 20` and `FLOAT_PRECISION = 2`.
//! Column headers are printed with `#` prefix. Data rows use fixed-width
//! formatting: `{:<10}` for size, `{:>20.2}` for values.

use std::io::Write;

/// Field width for output columns (matches C FIELD_WIDTH).
pub const FIELD_WIDTH: usize = 20;
/// Float precision for output values (matches C FLOAT_PRECISION).
pub const FLOAT_PRECISION: usize = 2;
/// Size column width.
pub const SIZE_WIDTH: usize = 10;
/// OMB version string.
pub const VERSION: &str = "7.5.2";

/// Benchmark output type.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BenchmarkType {
    /// Point-to-point latency test.
    Latency,
    /// Point-to-point bandwidth test.
    Bandwidth,
    /// Bidirectional bandwidth test.
    BiBandwidth,
    /// Multi-buffer multi-region bandwidth.
    MbwMr,
    /// Collective latency test.
    CollectiveLatency,
    /// Collective bandwidth test.
    CollectiveBandwidth,
    /// Non-blocking collective test.
    NonBlockingCollective,
    /// Startup test.
    Startup,
    /// Congestion bandwidth test.
    CongestionBw,
}

/// Print the benchmark header line.
///
/// Format: `# OSU MPI <Name> Test (v7.5.2)`
pub fn print_header<W: Write>(writer: &mut W, name: &str, bench_type: BenchmarkType) {
    let title = match bench_type {
        BenchmarkType::Latency => format!("OSU MPI Latency Test (v{})", VERSION),
        BenchmarkType::Bandwidth => format!("OSU MPI Bandwidth Test (v{})", VERSION),
        BenchmarkType::BiBandwidth => {
            format!("OSU MPI Bidirectional Bandwidth Test (v{})", VERSION)
        }
        BenchmarkType::MbwMr => format!(
            "OSU MPI Multi-Buffer and Multi-Region Bandwidth Test (v{})",
            VERSION
        ),
        BenchmarkType::CollectiveLatency => {
            format!("OSU MPI Collective Latency Test (v{})", VERSION)
        }
        BenchmarkType::CollectiveBandwidth => {
            format!("OSU MPI Collective Bandwidth Test (v{})", VERSION)
        }
        BenchmarkType::NonBlockingCollective => format!(
            "OSU MPI Non-Blocking Collective Latency Test (v{})",
            VERSION
        ),
        BenchmarkType::Startup => format!("OSU MPI Startup Test (v{})", VERSION),
        BenchmarkType::CongestionBw => format!("OSU MPI Congestion Bandwidth Test (v{})", VERSION),
    };
    let _ = writeln!(writer, "# {}", title);
    let _ = writer.flush();
    let _ = name; // used for benchmark_name tracking
}

/// Print the column header for latency benchmarks.
///
/// Format: `# Size               Latency (usec)`
pub fn print_latency_header<W: Write>(writer: &mut W) {
    let _ = writeln!(writer, "# {:<10} {:>20}", "Size", "Latency (usec)");
    let _ = writer.flush();
}

/// Print the column header for bandwidth benchmarks.
///
/// Format: `# Size              Bandwidth (MB/s)`
pub fn print_bandwidth_header<W: Write>(writer: &mut W) {
    let _ = writeln!(writer, "# {:<10} {:>20}", "Size", "Bandwidth (MB/s)");
    let _ = writer.flush();
}

/// Print the column header for bidirectional bandwidth benchmarks.
///
/// Format: `# Size              BW (MB/s)      Message Rate (Mmsg/s)`
pub fn print_bibw_header<W: Write>(writer: &mut W) {
    let _ = writeln!(
        writer,
        "# {:<10} {:>20} {:>23}",
        "Size", "BW (MB/s)", "Message Rate (Mmsg/s)"
    );
    let _ = writer.flush();
}

/// Print a latency data row.
///
/// Format: `<size>    <avg>    <min>    <max>`
/// Uses C-matching format: `{:<10}` for size, `{:>20.2}` for latency values.
pub fn print_latency_row<W: Write>(writer: &mut W, size: usize, avg: f64, min: f64, max: f64) {
    let _ = write!(
        writer,
        "{:<10} {:>20.2} {:>20.2} {:>20.2}",
        size, avg, min, max
    );
    let _ = writer.flush();
}

/// Print a latency data row (average only).
///
/// Format: `<size>    <avg>`
pub fn print_latency_avg<W: Write>(writer: &mut W, size: usize, avg: f64) {
    let _ = write!(writer, "{:<10} {:>20.2}", size, avg);
    let _ = writer.flush();
}

/// Print a bandwidth data row.
///
/// Format: `<size>    <avg>    <min>    <max>`
pub fn print_bandwidth_row<W: Write>(writer: &mut W, size: usize, avg: f64, min: f64, max: f64) {
    let _ = write!(
        writer,
        "{:<10} {:>20.2} {:>20.2} {:>20.2}",
        size, avg, min, max
    );
    let _ = writer.flush();
}

/// Print a bandwidth data row (average only).
pub fn print_bandwidth_avg<W: Write>(writer: &mut W, size: usize, avg: f64) {
    let _ = write!(writer, "{:<10} {:>20.2}", size, avg);
    let _ = writer.flush();
}

/// Print a newline after a data row.
pub fn print_newline<W: Write>(writer: &mut W) {
    let _ = writeln!(writer);
    let _ = writer.flush();
}

/// Print a latency data row with validation status.
pub fn print_latency_row_validate<W: Write>(writer: &mut W, size: usize, avg: f64, errors: usize) {
    let status = if errors > 0 { "Fail" } else { "Pass" };
    let _ = write!(writer, "{:<10} {:>20.2} {:>20}", size, avg, status);
    let _ = writer.flush();
}

/// Times of a non-blocking collective in microseconds, averaged over all ranks.
#[derive(Debug, Clone, Copy)]
pub struct NbcTimes {
    /// From before the post until after the wait, with the computation.
    pub overall: f64,
    /// The computation, without the calls that test the request.
    pub compute: f64,
    /// Posting the operation.
    pub init: f64,
    /// Testing the request during the computation.
    pub test: f64,
    /// Waiting for the operation after the computation.
    pub wait: f64,
    /// Pure communication time: the operation without computation.
    pub pure: f64,
    /// `pure` of the fastest rank.
    pub pure_min: f64,
    /// `pure` of the slowest rank.
    pub pure_max: f64,
}

impl NbcTimes {
    /// The share of the pure communication time that the computation hid, in
    /// percent. 0 if the operation took longer than without computation.
    pub fn overlap(&self) -> f64 {
        (100.0 - (self.overall - self.compute) / self.pure * 100.0).max(0.0)
    }
}

/// Print the column header of the non-blocking collectives, with the column
/// names of the C reference. `full` adds the columns of `-f`.
pub fn print_nbc_header<W: Write>(writer: &mut W, full: bool) {
    let columns: &[&str] = if full {
        &[
            "Overall(us)",
            "Compute(us)",
            "Coll. Init(us)",
            "MPI_Test(us)",
            "MPI_Wait(us)",
            "Pure Comm.(us)",
            "Min Comm.(us)",
            "Max Comm.(us)",
            "Overlap(%)",
        ]
    } else {
        &["Overall(us)", "Compute(us)", "Pure Comm.(us)", "Overlap(%)"]
    };
    let _ = writeln!(
        writer,
        "# Overall = Coll. Init + Compute + MPI_Test + MPI_Wait\n"
    );
    let _ = write!(writer, "{:<SIZE_WIDTH$}", "# Size");
    for column in columns {
        let _ = write!(writer, "{column:>FIELD_WIDTH$}");
    }
    print_newline(writer);
}

/// Print a data row for the columns of [`print_nbc_header`].
pub fn print_nbc_row<W: Write>(writer: &mut W, size: usize, times: &NbcTimes, full: bool) {
    let t = times;
    let values: &[f64] = if full {
        &[
            t.overall,
            t.compute,
            t.init,
            t.test,
            t.wait,
            t.pure,
            t.pure_min,
            t.pure_max,
            t.overlap(),
        ]
    } else {
        &[t.overall, t.compute, t.pure, t.overlap()]
    };
    let _ = write!(writer, "{size:<SIZE_WIDTH$}");
    for value in values {
        let _ = write!(writer, "{value:>FIELD_WIDTH$.FLOAT_PRECISION$}");
    }
    print_newline(writer);
}

/// Print startup test output.
pub fn print_startup<W: Write>(writer: &mut W, label: &str, time_ms: f64) {
    let _ = writeln!(writer, "{:<30} {:>12.4} ms", label, time_ms);
    let _ = writer.flush();
}

/// Print a newline-terminated data row for simple output.
pub fn print_data_line<W: Write>(writer: &mut W, size: usize, value: f64) {
    let _ = writeln!(writer, "{:<10} {:>20.2}", size, value);
    let _ = writer.flush();
}

#[cfg(test)]
mod tests {
    use super::*;

    const TIMES: NbcTimes = NbcTimes {
        overall: 130.0,
        compute: 100.0,
        init: 5.0,
        test: 10.0,
        wait: 15.0,
        pure: 80.0,
        pure_min: 70.0,
        pure_max: 90.0,
    };

    #[test]
    fn overlap_is_the_hidden_share_of_the_pure_communication_time() {
        // 30 of 80 us remain visible next to the computation
        assert_eq!(TIMES.overlap(), 62.5);
        let with_overall = |overall| NbcTimes { overall, ..TIMES }.overlap();
        assert_eq!(with_overall(100.0), 100.0);
        assert_eq!(with_overall(180.0), 0.0);
        assert_eq!(with_overall(250.0), 0.0);
    }

    #[test]
    fn nbc_values_are_below_their_column_names() {
        let table = |full| {
            let mut buf = Vec::new();
            print_nbc_header(&mut buf, full);
            print_nbc_row(&mut buf, 1024, &TIMES, full);
            let text = String::from_utf8(buf).unwrap();
            let lines: Vec<&str> = text.lines().collect();
            let [_, _, header, row] = lines[..] else {
                panic!("{text}");
            };
            assert_eq!(header.len(), row.len());
            // Names can contain spaces, so split by column width
            let cells = |line: &str| -> Vec<String> {
                let (size, rest) = line.split_at(SIZE_WIDTH);
                let rest = rest.as_bytes().chunks(FIELD_WIDTH);
                std::iter::once(size.as_bytes())
                    .chain(rest)
                    .map(|cell| String::from_utf8_lossy(cell).trim().to_string())
                    .collect()
            };
            let pairs = cells(header).into_iter().zip(cells(row));
            pairs
                .map(|(name, value)| format!("{name}={value}"))
                .collect::<Vec<_>>()
                .join(" ")
        };
        assert_eq!(
            table(false),
            "# Size=1024 Overall(us)=130.00 Compute(us)=100.00 Pure Comm.(us)=80.00 \
             Overlap(%)=62.50"
        );
        assert_eq!(
            table(true),
            "# Size=1024 Overall(us)=130.00 Compute(us)=100.00 Coll. Init(us)=5.00 \
             MPI_Test(us)=10.00 MPI_Wait(us)=15.00 Pure Comm.(us)=80.00 \
             Min Comm.(us)=70.00 Max Comm.(us)=90.00 Overlap(%)=62.50"
        );
    }

    #[test]
    fn test_latency_header() {
        let mut buf = Vec::new();
        print_latency_header(&mut buf);
        let output = String::from_utf8(buf).unwrap();
        assert!(output.contains("Size"));
        assert!(output.contains("Latency (usec)"));
    }

    #[test]
    fn test_bandwidth_header() {
        let mut buf = Vec::new();
        print_bandwidth_header(&mut buf);
        let output = String::from_utf8(buf).unwrap();
        assert!(output.contains("Size"));
        assert!(output.contains("Bandwidth (MB/s)"));
    }

    #[test]
    fn test_latency_row_format() {
        let mut buf = Vec::new();
        print_latency_avg(&mut buf, 65536, 1.234);
        print_newline(&mut buf);
        let output = String::from_utf8(buf).unwrap();
        assert!(output.contains("65536"));
        assert!(output.contains("1.23"));
    }
}
