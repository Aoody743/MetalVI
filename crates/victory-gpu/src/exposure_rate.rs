//! Optional exposure timing, adapted from ApplePickerVI@0449dff9 (GPL-3.0).
//! The title's other timers are unchanged.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Instant;

const TITLE_STEP: f32 = 1.0 / 15.0;
static STEP: AtomicU32 = AtomicU32::new(TITLE_STEP.to_bits());
static LAST: OnceLock<std::sync::Mutex<Option<Instant>>> = OnceLock::new();

fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("VICTORY_EXPOSURE_REALTIME")
            .ok().is_some_and(|v| v.trim() == "1");
        if on {
            tracing::info!("experimental exposure timing uses time between presents");
        }
        on
    })
}

fn step(seconds: f64) -> f32 {
    (seconds as f32).clamp(1.0 / 60.0, 1.0)
}

pub(crate) fn presented() {
    if !enabled() {
        return;
    }
    let mut last = LAST.get_or_init(|| std::sync::Mutex::new(None)).lock().unwrap();
    let now = Instant::now();
    if let Some(previous) = *last {
        STEP.store(step(now.duration_since(previous).as_secs_f64()).to_bits(), Ordering::Relaxed);
    }
    *last = Some(now);
}

pub(crate) fn step_bits() -> u32 {
    STEP.load(Ordering::Relaxed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_time_is_bounded() {
        assert_eq!(step(0.001), 1.0 / 60.0);
        assert_eq!(step(0.5), 0.5);
        assert_eq!(step(10.0), 1.0);
    }
}
