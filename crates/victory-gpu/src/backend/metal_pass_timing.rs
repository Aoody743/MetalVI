//! `VICTORY_METAL_PASS_TIMING`: the GPU passes that took the most time.
//!
//! Off unless the variable is set to something other than empty or `0`.
//! About every 10 seconds one line names the 15 passes with the most GPU
//! time since the last line, then a second line ranks the pipelines.
//!
//! A command buffer is one sample (`GPUEndTime - GPUStartTime`). Compute and
//! render encoders here have no stage-boundary counter attachment, so a
//! buffer that holds several pipelines shares that sample by operation
//! count. The share is an estimate; a buffer of one pipeline keeps its time.

use std::collections::HashMap;
#[cfg(windows)]
use std::sync::Mutex;
#[cfg(windows)]
use std::time::Duration;
use std::time::Instant;

/// How often a line is logged.
#[cfg(windows)]
const EVERY: Duration = Duration::from_secs(10);
/// How many passes a line names. The plan asks for the first 15.
const TOP: usize = 15;
/// How many pipelines the second line names.
const TOP_PROGRAMS: usize = 40;

/// Whether `v` turns timing on: anything but unset, empty, or `0`.
pub(crate) fn asked_value(v: Option<&str>) -> bool {
    v.is_some_and(|v| !matches!(v.trim(), "" | "0"))
}

#[cfg(windows)]
fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| asked_value(std::env::var("VICTORY_METAL_PASS_TIMING").ok().as_deref()))
}

/// What a pass is filed under.
struct Key {
    text: String,
    programs: Vec<(String, usize)>,
}

/// The key of one command buffer: its kind, how many operations, and up to
/// four pipeline names. A buffer with no pipeline is filed under its kind.
fn key(kind: &str, what: &str, count: usize, pipes: &[(String, usize)]) -> Key {
    let mut text = format!("{kind} {count} {what}");
    for (name, n) in pipes.iter().take(4) {
        text.push_str(&format!(" {name}x{n}"));
    }
    if pipes.len() > 4 {
        text.push_str(&format!(" +{}", pipes.len() - 4));
    }
    let programs = if pipes.is_empty() {
        vec![(format!("{kind} (no pipeline)"), count.max(1))]
    } else {
        pipes.to_vec()
    };
    Key { text, programs }
}

/// One command buffer as a pass: the kind of its operations, and each
/// pipeline with its operation count. Mixed kinds are `mixed` / `ops`.
fn pass_key<'a>(ops: impl Iterator<Item = (&'static str, Option<&'a str>)>) -> Option<Key> {
    let mut n = 0usize;
    let mut kind: Option<&'static str> = None;
    let mut mixed = false;
    let mut what = "ops";
    let mut pipes: Vec<(String, usize)> = Vec::new();
    for (k, name) in ops {
        n += 1;
        match kind {
            None => {
                kind = Some(k);
                what = if k.starts_with("dispatch") {
                    "dispatches"
                } else if k.starts_with("draw") {
                    "draws"
                } else {
                    "ops"
                };
            }
            Some(prev) if prev != k => {
                mixed = true;
                what = "ops";
            }
            Some(_) => {}
        }
        if let Some(name) = name.filter(|s| !s.is_empty()) {
            if let Some((_, c)) = pipes.iter_mut().find(|(p, _)| p == name) {
                *c += 1;
            } else {
                pipes.push((name.to_owned(), 1));
            }
        }
    }
    if n == 0 {
        return None;
    }
    let kind = if mixed { "mixed" } else { kind.unwrap_or("ops") };
    Some(key(kind, what, n, &pipes))
}

/// What the timed passes added up to since the last line.
#[derive(Default)]
struct Totals {
    passes: HashMap<String, (u64, u64)>,
    programs: HashMap<String, (u64, f64)>,
    /// Nanoseconds from buffers that named more than one pipeline.
    shared: u64,
    /// Command-buffer GPU time in seconds, and how many buffers.
    buffers: (f64, u64),
    #[cfg_attr(not(windows), allow(dead_code))]
    since: Option<Instant>,
}

impl Totals {
    fn add(&mut self, key: &Key, ns: u64) {
        let e = self.passes.entry(key.text.clone()).or_default();
        e.0 += 1;
        e.1 += ns;
        let all = key.programs.iter().map(|p| p.1).sum::<usize>().max(1) as f64;
        if key.programs.len() > 1 {
            self.shared += ns;
        }
        for (name, n) in &key.programs {
            let share = ns as f64 * *n as f64 / all;
            match self.programs.get_mut(name) {
                Some(e) => *e = (e.0 + *n as u64, e.1 + share),
                None => {
                    self.programs.insert(name.clone(), (*n as u64, share));
                }
            }
        }
    }
}

/// The two lines for `t`. `ns_per_tick` is 1 when `ticks` are already nanoseconds.
fn report(t: &Totals, ns_per_tick: f64) -> (String, String) {
    let ms = |ticks: f64| ticks * ns_per_tick / 1e6;
    let mut passes: Vec<(&String, u64, f64)> = t.passes.iter().map(|(k, &(n, ticks))| (k, n, ms(ticks as f64))).collect();
    passes.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.cmp(b.0)));
    let total: f64 = passes.iter().map(|p| p.2).sum();
    let buffers_ms = t.buffers.0 * 1e3;
    let share = if buffers_ms > 0.0 { 100.0 * total / buffers_ms } else { 0.0 };
    let mut line = format!(
        "{total:.1} ms in {} passes over {} command buffers ({buffers_ms:.1} ms, {share:.0}% covered); top {TOP}:",
        passes.iter().map(|p| p.1).sum::<u64>(),
        t.buffers.1,
    );
    for (k, n, ms) in passes.iter().take(TOP) {
        line.push_str(&format!(" [{ms:.2} ms x{n}: {k}]"));
    }
    let mut programs: Vec<(&String, u64, f64)> = t.programs.iter().map(|(k, &(n, ticks))| (k, n, ms(ticks))).collect();
    programs.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.cmp(b.0)));
    let named: f64 = programs.iter().take(TOP_PROGRAMS).map(|p| p.2).sum();
    let pct = |part: f64| if total > 0.0 { 100.0 * part / total } else { 0.0 };
    let mut by = format!(
        "{} programs; the top {} hold {:.0}% of {total:.1} ms; {:.0}% is from passes of several programs, shared by count:",
        programs.len(),
        programs.len().min(TOP_PROGRAMS),
        pct(named),
        pct(ms(t.shared as f64)),
    );
    for (k, n, ms) in programs.iter().take(TOP_PROGRAMS) {
        by.push_str(&format!(" [{ms:.2} ms x{n}: {k}]"));
    }
    (line, by)
}

#[cfg(windows)]
fn totals() -> &'static Mutex<Totals> {
    static TOTALS: std::sync::LazyLock<Mutex<Totals>> = std::sync::LazyLock::new(|| Mutex::new(Totals::default()));
    &TOTALS
}

/// File one completed command buffer. `ops` is `(kind, pipeline name)`.
#[cfg(windows)]
pub(crate) fn note_buffer<'a>(gpu_ns: u64, ops: impl Iterator<Item = (&'static str, Option<&'a str>)>) {
    if gpu_ns == 0 || !on() {
        return;
    }
    let Some(key) = pass_key(ops) else { return };
    let mut t = totals().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    t.add(&key, gpu_ns);
    t.buffers.0 += gpu_ns as f64 / 1e9;
    t.buffers.1 += 1;
    let since = *t.since.get_or_insert_with(Instant::now);
    if since.elapsed() < EVERY {
        return;
    }
    let (line, programs) = report(&t, 1.0);
    *t = Totals { since: Some(Instant::now()), ..Totals::default() };
    drop(t);
    tracing::info!("pass timing: {line}");
    tracing::info!("pass timing by program: {programs}");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_is_on_for_any_value_but_zero() {
        assert!(!asked_value(None));
        assert!(!asked_value(Some("")));
        assert!(!asked_value(Some("0")));
        assert!(!asked_value(Some(" 0 ")));
        assert!(asked_value(Some("1")));
        assert!(asked_value(Some("12")));
        assert!(asked_value(Some("true")));
    }

    #[test]
    fn the_report_ranks_passes_by_time() {
        let mut t = Totals::default();
        let slow = key("compute", "dispatches", 1, &[("slow".into(), 1)]);
        t.add(&slow, 1_500_000);
        t.add(&slow, 1_500_000);
        t.add(&key("blit", "ops", 1, &[]), 1_000_000);
        t.buffers = (0.004, 3);
        let (line, _) = report(&t, 1.0);
        assert!(line.starts_with("4.0 ms in 3 passes over 3 command buffers (4.0 ms, 100% covered); top 15:"), "{line}");
        let slow_at = line.find("slowx1").unwrap();
        let blit_at = line.find("blit 1 ops").unwrap();
        assert!(slow_at < blit_at, "{line}");
    }

    #[test]
    fn every_pass_adds_to_its_programs_shared_by_count() {
        let mut t = Totals::default();
        t.add(&key("compute", "dispatches", 4, &[("a".into(), 3), ("b".into(), 1)]), 4_000_000);
        t.add(&key("compute", "dispatches", 2, &[("b".into(), 2)]), 2_000_000);
        t.add(&key("blit", "ops", 5, &[]), 1_000_000);
        let (_, by) = report(&t, 1.0);
        assert!(
            by.starts_with("3 programs; the top 3 hold 100% of 7.0 ms; 57% is from passes of several programs"),
            "{by}"
        );
        let a = by.find("[3.00 ms x3: a]").expect(&by);
        let b = by.find("[3.00 ms x3: b]").expect(&by);
        let blit = by.find("[1.00 ms x5: blit (no pipeline)]").expect(&by);
        assert!(a < b && b < blit, "{by}");
    }

    #[test]
    fn a_buffer_of_one_pipeline_keeps_its_name_and_a_mix_is_shared() {
        let one = pass_key([("dispatch", Some("water"))].into_iter()).unwrap();
        assert_eq!(one.text, "dispatch 1 dispatches waterx1");
        assert_eq!(one.programs, vec![("water".into(), 1)]);
        let mix = pass_key([("dispatch", Some("a")), ("draw", Some("a")), ("draw", Some("b"))].into_iter()).unwrap();
        assert_eq!(mix.text, "mixed 3 ops ax2 bx1");
        assert_eq!(mix.programs, vec![("a".into(), 2), ("b".into(), 1)]);
        let bare = pass_key([("clear", None)].into_iter()).unwrap();
        assert_eq!(bare.programs, vec![("clear (no pipeline)".into(), 1)]);
        assert!(pass_key(std::iter::empty()).is_none());
    }

    #[test]
    fn only_fifteen_passes_are_named() {
        let mut t = Totals::default();
        for i in 0..20 {
            t.add(&key("compute", "dispatches", 1, &[(format!("p{i:02}"), 1)]), (20 - i) as u64 * 1_000_000);
        }
        let (line, _) = report(&t, 1.0);
        assert!(line.contains("p00"), "{line}");
        assert!(line.contains("p14"), "{line}");
        assert!(!line.contains("p15"), "{line}");
        assert!(line.find("p00").unwrap() < line.find("p14").unwrap(), "{line}");
    }
}
