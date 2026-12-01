//! Process-wide Metal memory census: peak / steady-state aggregation.
//!
//! T1.5 slice C. The live sample source is [`crate::Device::current_allocated_size`]
//! (the device-level `MTLDevice.currentAllocatedSize`); this module is pure
//! bookkeeping so the aggregation and the log-line parsing are unit-testable
//! without a GPU. The backend (`victory-gpu` Metal backend) owns a
//! `MemoryCensus`, records samples on the residency commit path, and emits a
//! stable `metal memory census` key=value line that
//! `metal-backend/tools/run_summary.py` parses into
//! `peak_allocated_bytes` / `steady_allocated_bytes` JSON fields.
//!
//! The steady-state estimate is the median of the retained samples after
//! dropping a small warm-up prefix (at most a quarter of the window, so a
//! short run still keeps most samples). The sample window is bounded so a
//! long run cannot grow memory unboundedly.

/// Maximum retained samples for the steady-state median (bounded memory).
const MAX_SAMPLES: usize = 8192;
/// Upper bound on the warm-up prefix dropped before the median.
const WARMUP_SAMPLES: usize = 8;

/// One parsed `metal memory census` line.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CensusReading {
    pub samples: u64,
    pub peak_allocated_bytes: u64,
    pub steady_allocated_bytes: u64,
    pub last_allocated_bytes: u64,
    pub recommended_max_working_set_bytes: Option<u64>,
}

/// Aggregates allocated-bytes samples into a peak and a steady-state median.
#[derive(Debug, Clone, Default)]
pub struct MemoryCensus {
    /// Bounded sample window (oldest dropped once [`MAX_SAMPLES`] is reached).
    samples: Vec<u64>,
    /// Maximum sample ever recorded (survives ring-buffer eviction).
    peak: u64,
    /// Most recent sample.
    last: u64,
    /// Monotonic count of every recorded sample (including evicted ones).
    total: u64,
}

impl MemoryCensus {
    pub fn new() -> Self {
        Self::default()
    }

    /// Record one allocated-bytes sample; updates the peak.
    pub fn record(&mut self, allocated_bytes: u64) {
        self.total = self.total.saturating_add(1);
        self.last = allocated_bytes;
        if allocated_bytes > self.peak {
            self.peak = allocated_bytes;
        }
        if self.samples.len() >= MAX_SAMPLES {
            self.samples.remove(0);
        }
        self.samples.push(allocated_bytes);
    }

    /// Peak allocated bytes across all recorded samples.
    pub fn peak_allocated_bytes(&self) -> u64 {
        self.peak
    }

    /// Steady-state allocated bytes: median of the retained samples after
    /// dropping a bounded warm-up prefix. Returns 0 with no samples.
    pub fn steady_allocated_bytes(&self) -> u64 {
        if self.samples.is_empty() {
            return 0;
        }
        // Drop at most WARMUP_SAMPLES, and never more than a quarter of the
        // window, so a short run still keeps the majority of its samples.
        let skip = WARMUP_SAMPLES.min(self.samples.len() / 4);
        let mut values: Vec<u64> = self.samples[skip..].to_vec();
        if values.is_empty() {
            values = self.samples.clone();
        }
        values.sort_unstable();
        values[values.len() / 2]
    }

    /// Most recently recorded sample.
    pub fn last_allocated_bytes(&self) -> u64 {
        self.last
    }

    /// Total samples recorded (including ring-buffer evicted ones).
    pub fn sample_count(&self) -> u64 {
        self.total
    }

    /// Format the stable log line consumed by `run_summary.py`.
    pub fn format_line(&self, recommended_max_working_set_bytes: Option<u64>) -> String {
        let mut line = format!(
            "metal memory census samples={} peak_allocated_bytes={} \
             steady_allocated_bytes={} last_allocated_bytes={}",
            self.total,
            self.peak,
            self.steady_allocated_bytes(),
            self.last
        );
        if let Some(recommended) = recommended_max_working_set_bytes {
            line.push_str(&format!(" recommended_max_working_set_bytes={recommended}"));
        }
        line
    }

    /// Parse a `metal memory census ...` line into its key fields. Returns
    /// `None` for unrelated lines or a marker line with no numeric fields.
    pub fn parse_line(line: &str) -> Option<CensusReading> {
        if !line.contains("metal memory census") {
            return None;
        }
        let mut reading = CensusReading::default();
        let mut seen = false;
        for token in line.split_whitespace() {
            let Some((key, value)) = token.split_once('=') else {
                continue;
            };
            let Ok(n) = value.parse::<u64>() else {
                continue;
            };
            seen = true;
            match key {
                "samples" => reading.samples = n,
                "peak_allocated_bytes" => reading.peak_allocated_bytes = n,
                "steady_allocated_bytes" => reading.steady_allocated_bytes = n,
                "last_allocated_bytes" => reading.last_allocated_bytes = n,
                "recommended_max_working_set_bytes" => {
                    reading.recommended_max_working_set_bytes = Some(n)
                }
                _ => {}
            }
        }
        seen.then_some(reading)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn peak_tracks_max_and_last() {
        let mut c = MemoryCensus::new();
        c.record(100);
        c.record(300);
        c.record(200);
        assert_eq!(c.peak_allocated_bytes(), 300);
        assert_eq!(c.last_allocated_bytes(), 200);
        assert_eq!(c.sample_count(), 3);
    }

    #[test]
    fn steady_is_median_after_warmup_prefix() {
        let mut c = MemoryCensus::new();
        // 10 samples; skip = min(8, 10/4=2) = 2 -> median of [3..10] = 7.
        for v in 1..=10u64 {
            c.record(v * 100);
        }
        assert_eq!(c.steady_allocated_bytes(), 700);
    }

    #[test]
    fn steady_constant_window_is_that_value() {
        let mut c = MemoryCensus::new();
        for _ in 0..40 {
            c.record(512 << 20);
        }
        assert_eq!(c.steady_allocated_bytes(), 512 << 20);
    }

    #[test]
    fn sample_window_is_bounded_but_peak_survives() {
        let mut c = MemoryCensus::new();
        for i in 0..(MAX_SAMPLES as u64 + 500) {
            c.record(i);
        }
        assert!(c.samples.len() <= MAX_SAMPLES);
        assert_eq!(c.peak_allocated_bytes(), MAX_SAMPLES as u64 + 499);
        assert_eq!(c.sample_count(), MAX_SAMPLES as u64 + 500);
    }

    #[test]
    fn format_and_parse_round_trip() {
        let mut c = MemoryCensus::new();
        c.record(8_000_000_000);
        c.record(9_000_000_000);
        let line = c.format_line(Some(10_000_000_000));
        let parsed = MemoryCensus::parse_line(&line).expect("census line parses");
        assert_eq!(parsed.samples, 2);
        assert_eq!(parsed.peak_allocated_bytes, 9_000_000_000);
        assert_eq!(parsed.last_allocated_bytes, 9_000_000_000);
        assert_eq!(parsed.recommended_max_working_set_bytes, Some(10_000_000_000));
        // The emitted line is stable and carries the required field names.
        assert!(line.contains("peak_allocated_bytes="));
        assert!(line.contains("steady_allocated_bytes="));
    }

    #[test]
    fn parse_ignores_unrelated_lines() {
        assert!(MemoryCensus::parse_line("CBTRACE q=0 seq=1 label=x").is_none());
        assert!(MemoryCensus::parse_line("metal memory census").is_none());
    }
}
