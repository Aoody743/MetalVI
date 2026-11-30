//! The guest clock shared by the GPU and HLE (the native macOS host's QPC
//! and UTC; on Windows the host's own QPC).
//!
//! From LakshanSivakumar/Native-Victory-macOS 2681728
//! `crates/victory-gpu/src/clock.rs`, GPL-3.0. MetalVI: without the
//! `VICTORY_CLOCK_SLOW` rate switch (no new behaviour switches): guest time
//! runs at the host's rate.

use std::sync::LazyLock;
#[cfg(not(windows))]
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

#[cfg(not(windows))]
const NANOS_PER_SECOND: u64 = 1_000_000_000;

#[cfg(not(windows))]
struct Clock {
    start: Instant,
    utc_at_start: Duration,
}

#[cfg(not(windows))]
static CLOCK: LazyLock<Clock> = LazyLock::new(|| Clock {
    start: Instant::now(),
    utc_at_start: SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default(),
});

/// Capture the origin before starting the native title.
#[cfg(not(windows))]
pub fn initialize() {
    LazyLock::force(&CLOCK);
}

#[cfg(not(windows))]
pub fn counter_frequency() -> u64 {
    NANOS_PER_SECOND
}

#[cfg(not(windows))]
pub fn counter() -> u64 {
    CLOCK.start.elapsed().as_nanos().min(i64::MAX as u128) as u64
}

/// Native UTC, projected from the same origin as QPC.
#[cfg(not(windows))]
pub fn unix_time() -> Duration {
    CLOCK.utc_at_start + Duration::from_nanos(counter())
}

#[cfg(windows)]
pub fn counter_frequency() -> u64 {
    static FREQUENCY: LazyLock<u64> = LazyLock::new(|| {
        let mut frequency = 0;
        // SAFETY: writable local. QPF is available on all supported Windows hosts.
        unsafe {
            windows_sys::Win32::System::Performance::QueryPerformanceFrequency(&mut frequency)
        };
        frequency as u64
    });
    *FREQUENCY
}

#[cfg(windows)]
pub fn counter() -> u64 {
    let mut count = 0;
    // SAFETY: writable local.
    unsafe { windows_sys::Win32::System::Performance::QueryPerformanceCounter(&mut count) };
    count as u64
}

pub(crate) fn ticks_from_counter(count: u64, frequency: u64) -> u64 {
    let ticks = u128::from(count) * u128::from(frequency) / u128::from(counter_frequency());
    ticks.min(u128::from(u64::MAX)) as u64
}

pub fn ticks(frequency: u64) -> u64 {
    ticks_from_counter(counter(), frequency)
}
