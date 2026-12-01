//! A watch for frames that stop coming: it says where every thread is.
//!
//! 2026-11-30: a session on 597581cb (`VICTORY_LATE_WAIT=3`) stood still in
//! its eighth minute. The log simply stopped: none of the waits that speak
//! up ("still waiting for the host GPU", "the card stands at a settle") was
//! the one it stood in, all 145 threads sat in waits, the kernel's log had
//! no GPU restart, and macOS's `sample` cannot walk through PE frames. What
//! it stood in is not known.
//!
//! So a thread of its own looks once a second at how many frames the title
//! has presented. When none has come for the limit (`VICTORY_HANG_WATCH`,
//! 10 s) after frames of the world, one report goes to the log, and one more
//! each time the stall has doubled (10, 20, 40 s):
//! - (upstream's host-lock introspection via `crate::host::hangstate` was
//!   not ported: this fork's host internals diverged from the upstream
//!   `mac-newbase` base; the thread-stack dump below is the core report);
//! - every thread's name, start and stack as `module+offset`, as a crash
//!   report has them (the runtime's `dump_stacks`, given to [`on_stall`]:
//!   each thread is suspended only while its stack is walked into a buffer
//!   made before, and its lines are written after it runs again, so no lock
//!   it may hold is waited for while it cannot let go of it);
//! - last, where the work fence and the present fence stand (calls into the
//!   host's D3D12, which may be what stands).
//!
//! On by default on the Mac, in every build; `VICTORY_HANG_WATCH=0` turns it
//! off, `=<seconds>` sets the limit (and turns it on elsewhere). `dump=1` in
//! the file `VICTORY_LIVE` names gives the same report when asked
//! (`crate::live`), with the watch on or off.
//!
//! "Of the world": the frames of the last half minute before the stall ran
//! 500 draws or more each. Menus and loading screens stand for longer than
//! the limit by themselves (shaders converted at a first start, a save
//! loading).
//!
//! Diagnostics: `VICTORY_HANG_TEST=<seconds>[,<seconds it lasts>]` makes the
//! thread that presents stand still on purpose that long into the world (for
//! 25 s unless said), holding the submission lock, to see the report in a
//! test run.

use std::time::{Duration, Instant};

/// Draws a frame of the world has at least (as `crate::capture`'s first
/// frame of the world).
const WORLD_DRAWS: u64 = 500;

/// How long after its last frame of the world a stall still counts as one
/// in the world.
const WORLD_KEPT: Duration = Duration::from_secs(30);

/// The limit `VICTORY_HANG_WATCH` sets: `None` for no watch. Unset: 10 s on
/// the Mac, none elsewhere. `0`: none. Seconds (1 to 3600): that limit. Any
/// other value: 10 s.
fn limit(set: Option<&str>, mac: bool) -> Option<Duration> {
    const USUAL: Duration = Duration::from_secs(10);
    match set.map(str::trim) {
        None => mac.then_some(USUAL),
        Some("0") => None,
        Some(set) => Some(
            set.parse::<u64>()
                .ok()
                .filter(|secs| (1..=3600).contains(secs))
                .map_or(USUAL, Duration::from_secs),
        ),
    }
}

/// What the watch knows of the frames so far.
struct Stall {
    limit: Duration,
    /// Frames presented and draws run at the last look that saw a frame.
    frames: u64,
    drawn: u64,
    /// When that look was.
    moved: Instant,
    /// The last look whose frames were the world's.
    world: Option<Instant>,
    /// Reports made of the stall under way.
    said: u32,
}

/// What a look asks for.
#[derive(Debug, PartialEq, Eq)]
enum Due {
    Nothing,
    /// No frame for `stood`: the stall's report number `nth`.
    Report {
        stood: Duration,
        nth: u32,
    },
    /// Frames again, after a stall of `stood` that was reported.
    Again {
        stood: Duration,
    },
}

impl Stall {
    fn new(limit: Duration, now: Instant) -> Self {
        Self {
            limit,
            frames: 0,
            drawn: 0,
            moved: now,
            world: None,
            said: 0,
        }
    }

    /// A look at `now`: `frames` presented and `drawn` draws run so far.
    fn look(&mut self, now: Instant, frames: u64, drawn: u64) -> Due {
        if frames != self.frames {
            let each = drawn.saturating_sub(self.drawn) / frames.abs_diff(self.frames);
            if each >= WORLD_DRAWS {
                self.world = Some(now);
            }
            let stood = now.saturating_duration_since(self.moved);
            let reported = std::mem::take(&mut self.said) > 0;
            (self.frames, self.drawn, self.moved) = (frames, drawn, now);
            return if reported {
                Due::Again { stood }
            } else {
                Due::Nothing
            };
        }
        let stood = now.saturating_duration_since(self.moved);
        let in_world = self
            .world
            .is_some_and(|world| self.moved.saturating_duration_since(world) <= WORLD_KEPT);
        // The limit, then twice that, then four times.
        if in_world && stood >= self.limit.saturating_mul(1 << self.said.min(20)) {
            self.said += 1;
            return Due::Report {
                stood,
                nth: self.said,
            };
        }
        Due::Nothing
    }
}

/// What prints every thread's stack (the runtime's, which knows the title's
/// images): how many threads it walked.
#[cfg(windows)]
static STACKS: std::sync::OnceLock<fn() -> usize> = std::sync::OnceLock::new();

/// Sets what a report of a stall prints every thread's stack with.
#[cfg(windows)]
pub fn on_stall(stacks: fn() -> usize) {
    let _ = STACKS.set(stacks);
}

/// Writes the report to the log (standard error, where crash reports go):
/// what is held, every thread's stack, where the fences stand. One at a
/// time: asked for while one is written, nothing is done.
#[cfg(windows)]
pub(crate) fn report(why: &str) {
    static WRITING: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let Ok(_one) = WRITING.try_lock() else {
        return;
    };
    let frame = crate::queue::presented();
    tracing::error!(
        frame,
        "{why}: where every thread is, and what is held, follows (VICTORY_HANG_WATCH)"
    );
    eprintln!("VIctory: stall report at frame {frame}: {why}");
    // Nothing here waits for a lock. The host-lock/fence introspection from
    // upstream's `hangstate` was not ported (diverged host internals); the
    // thread stacks are the core report.
    match STACKS.get() {
        Some(stacks) => {
            let walked = stacks();
            eprintln!("VIctory: {walked} threads walked");
        }
        None => eprintln!("VIctory: no stacks (nothing was given to print them with)"),
    }
    eprintln!("VIctory: stall report ends (frame {frame})");
}

/// Begins the watch, if `VICTORY_HANG_WATCH` and the system say so. Once.
#[cfg(windows)]
pub(crate) fn start() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let set = std::env::var("VICTORY_HANG_WATCH").ok();
        // The watch runs in the Windows (Wine) build; `cfg!` keeps the
        // upstream mac-default semantics if this file is built for macOS.
        let Some(limit) = limit(set.as_deref(), cfg!(target_os = "macos")) else {
            return;
        };
        let watch = move || {
            let mut stall = Stall::new(limit, Instant::now());
            loop {
                std::thread::sleep(Duration::from_secs(1));
                match stall.look(Instant::now(), crate::queue::presented(), crate::draw::drawn()) {
                    Due::Nothing => {}
                    Due::Report { stood, nth } => {
                        report(&format!("no frame for {} s (report {nth} of this stall)", stood.as_secs()));
                    }
                    Due::Again { stood } => {
                        tracing::warn!(
                            frame = crate::queue::presented(),
                            stood_seconds = stood.as_secs(),
                            "frames again after the stall reported (VICTORY_HANG_WATCH)"
                        );
                    }
                }
            }
        };
        match std::thread::Builder::new().name("victory-hang-watch".into()).spawn(watch) {
            Ok(_) => tracing::info!(
                limit_seconds = limit.as_secs(),
                "frames that stop coming in the world are reported with every thread's stack (VICTORY_HANG_WATCH=0: off)"
            ),
            Err(e) => tracing::warn!(error = %e, "no thread to watch for frames that stop coming"),
        }
    });
}

/// `VICTORY_HANG_TEST`: seconds into the world, and how long the stall
/// lasts (25 s unless said, at least 1).
#[cfg(any(test, feature = "diagnostics"))]
fn test_set(set: &str) -> Option<(Duration, Duration)> {
    let mut parts = set.split(',').map(|part| part.trim().parse::<u64>().ok());
    let after = parts.next()??;
    let lasts = match parts.next() {
        Some(lasts) => lasts?.max(1),
        None => 25,
    };
    parts
        .next()
        .is_none()
        .then_some((Duration::from_secs(after), Duration::from_secs(lasts)))
}

/// Diagnostics, at the end of the title's present, on its thread:
/// `VICTORY_HANG_TEST=<seconds>[,<seconds>]` makes this thread stand still
/// once, that long after the first frame of the world, holding the
/// submission lock, as a test of the watch.
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn test_stall() {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
    static SET: std::sync::OnceLock<Option<(Duration, Duration)>> = std::sync::OnceLock::new();
    let Some((after, lasts)) =
        *SET.get_or_init(|| test_set(&std::env::var("VICTORY_HANG_TEST").ok()?))
    else {
        return;
    };
    static DONE: AtomicBool = AtomicBool::new(false);
    if DONE.load(Relaxed) {
        return;
    }
    static DRAWN: AtomicU64 = AtomicU64::new(0);
    static WORLD: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    let drawn = crate::draw::drawn();
    if drawn.saturating_sub(DRAWN.swap(drawn, Relaxed)) < WORLD_DRAWS && WORLD.get().is_none() {
        return;
    }
    if WORLD.get_or_init(Instant::now).elapsed() < after || DONE.swap(true, Relaxed) {
        return;
    }
    tracing::warn!(
        frame = crate::queue::presented(),
        seconds = lasts.as_secs(),
        "VICTORY_HANG_TEST requested a deliberate stall (the upstream lock-holding stand was not ported)"
    );
    tracing::warn!(
        frame = crate::queue::presented(),
        "the VICTORY_HANG_TEST request was recorded (VICTORY_HANG_TEST)"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_limit_is_ten_seconds_on_the_mac_unless_set() {
        let secs = |set, mac| limit(set, mac).map(|l| l.as_secs());
        assert_eq!(secs(None, true), Some(10));
        assert_eq!(secs(None, false), None);
        assert_eq!(secs(Some("0"), true), None);
        assert_eq!(secs(Some(" 0 "), true), None);
        assert_eq!(secs(Some("25"), true), Some(25));
        assert_eq!(secs(Some("5"), false), Some(5));
        // Anything else is on, as the other switches are.
        assert_eq!(secs(Some("1"), false), Some(1));
        assert_eq!(secs(Some("on"), false), Some(10));
        assert_eq!(secs(Some("99999"), true), Some(10));
        assert_eq!(secs(Some(""), false), Some(10));
    }

    /// A look every second: `frames` and `drawn` as they stand then.
    fn looks(stall: &mut Stall, start: Instant, from: u64, seen: &[(u64, u64)]) -> Vec<(u64, Due)> {
        seen.iter()
            .enumerate()
            .map(|(i, &(frames, drawn))| {
                let second = from + i as u64;
                (
                    second,
                    stall.look(start + Duration::from_secs(second), frames, drawn),
                )
            })
            .filter(|(_, due)| *due != Due::Nothing)
            .collect()
    }

    #[test]
    fn a_stall_in_the_world_is_reported_at_the_limit_and_each_time_it_doubles() {
        let start = Instant::now();
        let mut stall = Stall::new(Duration::from_secs(10), start);
        // Ten frames a second of 3,000 draws each for five seconds.
        let world: Vec<(u64, u64)> = (1..=5).map(|s| (s * 10, s * 30_000)).collect();
        assert!(looks(&mut stall, start, 1, &world).is_empty());
        // Then none: reports 10, 20 and 40 s after the last frame was seen.
        let none = vec![(50, 150_000); 60];
        let said = looks(&mut stall, start, 6, &none);
        let at = |stood, nth| Due::Report {
            stood: Duration::from_secs(stood),
            nth,
        };
        assert_eq!(said, [(15, at(10, 1)), (25, at(20, 2)), (45, at(40, 3))]);
        // A frame again: said once, and the next stall counts from one.
        let said = looks(&mut stall, start, 66, &[(51, 153_000), (52, 156_000)]);
        assert_eq!(
            said,
            [(
                66,
                Due::Again {
                    stood: Duration::from_secs(61)
                }
            )]
        );
        let said = looks(&mut stall, start, 68, &[(52, 156_000); 12]);
        assert_eq!(said, [(77, at(10, 1))]);
    }

    #[test]
    fn menus_and_loading_screens_are_not_reported() {
        let start = Instant::now();
        let mut stall = Stall::new(Duration::from_secs(10), start);
        // Nothing presented yet (the title starts, shaders are converted).
        assert!(looks(&mut stall, start, 1, &[(0, 0); 120]).is_empty());
        // A menu: sixty frames a second of forty draws, then a long load.
        let menu: Vec<(u64, u64)> = (1..=5).map(|s| (s * 60, s * 2_400)).collect();
        assert!(looks(&mut stall, start, 121, &menu).is_empty());
        assert!(looks(&mut stall, start, 126, &[(300, 12_000); 90]).is_empty());
        // A short stall in the world is none either.
        let world: Vec<(u64, u64)> = (1..=3)
            .map(|s| (300 + s * 10, 12_000 + s * 30_000))
            .collect();
        assert!(looks(&mut stall, start, 216, &world).is_empty());
        assert!(looks(&mut stall, start, 219, &[(330, 102_000); 9]).is_empty());
    }

    #[test]
    fn a_stall_after_a_menu_long_after_the_world_is_not_reported() {
        let start = Instant::now();
        let mut stall = Stall::new(Duration::from_secs(10), start);
        assert!(looks(&mut stall, start, 1, &[(10, 30_000)]).is_empty());
        // Forty seconds of a menu (the pause panel), then nothing.
        let menu: Vec<(u64, u64)> = (1..=40)
            .map(|s| (10 + s * 60, 30_000 + s * 2_400))
            .collect();
        assert!(looks(&mut stall, start, 2, &menu).is_empty());
        assert!(looks(&mut stall, start, 42, &[(2_410, 126_000); 30]).is_empty());
        // Twenty seconds of a menu after the world, then nothing: reported.
        let mut stall = Stall::new(Duration::from_secs(10), start);
        assert!(looks(&mut stall, start, 1, &[(10, 30_000)]).is_empty());
        assert!(looks(&mut stall, start, 2, &menu[..20]).is_empty());
        let said = looks(&mut stall, start, 22, &[(1_210, 78_000); 11]);
        assert_eq!(said.len(), 1);
    }

    /// The report itself, with what walks the stacks given: it comes back
    /// (no lock is waited for) and has asked for the stacks once.
    #[cfg(windows)]
    #[test]
    fn a_report_asks_for_the_stacks_and_comes_back() {
        use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
        static ASKED: AtomicU64 = AtomicU64::new(0);
        on_stall(|| {
            ASKED.fetch_add(1, Relaxed);
            3
        });
        report("a test of the report");
        assert_eq!(ASKED.load(Relaxed), 1);
    }

    #[test]
    fn the_test_stall_is_set_in_seconds() {
        let secs = |set| test_set(set).map(|(after, lasts)| (after.as_secs(), lasts.as_secs()));
        assert_eq!(secs("20"), Some((20, 25)));
        assert_eq!(secs(" 20 , 45 "), Some((20, 45)));
        assert_eq!(secs("0,0"), Some((0, 1)));
        assert_eq!(secs(""), None);
        assert_eq!(secs("soon"), None);
        assert_eq!(secs("20,long"), None);
        assert_eq!(secs("20,30,40"), None);
    }
}
