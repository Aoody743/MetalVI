//! P4 (plan v3, "C. Pass 规划层"), first part: runs of draws to the same
//! targets in one render pass and one command buffer, and whole-view clears
//! folded into that pass's load action (`VICTORY_METAL_PASS_MERGE`).
//!
//! Why draws were alone (PASS-C, 2026-11-29): `run_batch` already puts
//! consecutive draws to the same attachments into one render pass, but only
//! inside one command buffer, and command buffers are cut by the estimate
//! window (`work::prefix`). An indirect draw's estimate is the whole 50 ms
//! window unless every solo kind learns (`VICTORY_METAL_INDIRECT_LEARN=1`,
//! off by default), so each indirect draw ran alone: its own command buffer
//! (timeline: `general_segments` chunk; replay / old path: `planned_end`),
//! its own render pass loading and storing every attachment, its own depth
//! companion / stencil twin load and store. 409 of the 412 indirect draws of
//! framepkg-f001115-32 (883 of 885 in f941) sit in runs of same-target draws
//! (the 180 tiled-lighting draws are one run).
//!
//! With the switch on, a chunk that starts with such a run takes the whole
//! run (up to [`cap`] draws), and `run_batch` folds whole-view clears right
//! before it into `loadAction=Clear`. A run ([`group`]) is:
//!
//! * optional whole-view clears (no rectangles), each of a distinct
//!   attachment of the run's targets, same view, size and sample count as the
//!   pass (a stencil clear only when the pass has a stencil attachment);
//! * then consecutive draws whose targets are the same attachments (the test
//!   `run_batch` uses for one pass); nothing else between them (a dispatch, a
//!   copy, a clear, a resolve ends it, so nothing in between reads or writes
//!   the attachments);
//! * ended before a draw recorded after a title barrier (`MetalDraw::
//!   after_barrier`): an indirect draw's records are translated before its
//!   pass opens, which would hoist them over the barrier, and a render pass
//!   does not order one draw's shader writes before the next draw's reads;
//! * ended before a draw that does not write depth after one that did (D3D's
//!   read-only depth view next to a shader read of that depth: Metal does not
//!   let a pass sample what it just wrote as attachment), and the same for
//!   the stencil (`MetalGraphics::stencil_write`: a stencil-sampling draw
//!   reads the stencil twin, given what the pass wrote only after the pass);
//! * at most [`cap`] draws. A merged command buffer measured over
//!   `VICTORY_METAL_PASS_MERGE_SLOW_MS` (default 25) halves the cap (down to
//!   2) for the rest of the run, so its GPU time stays far from the 250 ms
//!   fuse; the clamp, the loop budget and the fuse do not change.
//!   With `VICTORY_METAL_PASS_MERGE_RECOVER=on` (HOT-1, off by default) the
//!   cap grows back ([`adapt`]): after [`RECOVER_AFTER`] merged command
//!   buffers in a row that were full (as many draws as the cap) and ran under
//!   a quarter of the slow limit, it doubles, up to the configured cap. Twice
//!   the draws of a run under a quarter of the limit project under half of
//!   it, so the limit (and the fuse) still bound it. Why (HOT-HANDOFF): in
//!   game a merged command buffer's GPU interval also holds other queues'
//!   work and slow clocks, and one long interval at a time ratcheted the cap
//!   from 64 to 8 for the rest of the run; the frame package replays draw
//!   the same frame at cap 8 with more passes and more GPU time.
//!
//! Merging only extends a command buffer past the estimate cut; nothing that
//! shared a command buffer before is cut apart, and with the switch off
//! nothing changes.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use super::MetalOp;
use crate::backend::metal_draw::{DrawKind, MetalClear, Targets};

/// Draws per merged run by default (`VICTORY_METAL_PASS_MERGE_DRAWS`, 2..=1024).
pub(crate) const DEFAULT_DRAWS: usize = 64;
/// Leading clears one run may fold (one per attachment at most).
const MAX_CLEARS: usize = 9;

/// Tests: 1 on, 2 off, 0 the environment (process-wide: the timeline's
/// encoder thread sees it too; the tests that set it run one per process).
#[cfg(test)]
pub(crate) static ON_FOR_TEST: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// `VICTORY_METAL_PASS_MERGE=on|1` merges; `off|0` or unset does not.
pub(crate) fn on() -> bool {
    #[cfg(test)]
    match ON_FOR_TEST.load(Ordering::Relaxed) {
        1 => return true,
        2 => return false,
        _ => {}
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_on(std::env::var("VICTORY_METAL_PASS_MERGE").ok().as_deref()))
}

pub(crate) fn parse_on(v: Option<&str>) -> bool {
    matches!(v.map(str::trim), Some("1" | "on" | "ON" | "On"))
}

static CAP: AtomicUsize = AtomicUsize::new(0);
/// Merged command buffers in a row that count toward growing the cap back.
static FAST_RUNS: AtomicU64 = AtomicU64::new(0);
/// Full merged command buffers under a quarter of the slow limit, in a row,
/// before the cap doubles (`VICTORY_METAL_PASS_MERGE_RECOVER=on`).
pub(crate) const RECOVER_AFTER: u64 = 4;

/// Tests: 1 on, 2 off, 0 the environment.
#[cfg(test)]
pub(crate) static RECOVER_FOR_TEST: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// `VICTORY_METAL_PASS_MERGE_RECOVER=on|1`: a halved cap grows back ([`adapt`]).
pub(crate) fn recover_on() -> bool {
    #[cfg(test)]
    match RECOVER_FOR_TEST.load(Ordering::Relaxed) {
        1 => return true,
        2 => return false,
        _ => {}
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_on(std::env::var("VICTORY_METAL_PASS_MERGE_RECOVER").ok().as_deref()))
}

/// The cap the run starts with (`VICTORY_METAL_PASS_MERGE_DRAWS`), the most
/// [`adapt`] grows it back to.
fn configured_cap() -> usize {
    #[cfg(test)]
    if let n @ 1.. = MAX_FOR_TEST.load(Ordering::Relaxed) {
        return n;
    }
    static MAX: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MAX.get_or_init(|| parse_cap(std::env::var("VICTORY_METAL_PASS_MERGE_DRAWS").ok().as_deref()))
}

#[cfg(test)]
static MAX_FOR_TEST: AtomicUsize = AtomicUsize::new(0);

/// The most draws one merged run takes now.
pub(crate) fn cap() -> usize {
    match CAP.load(Ordering::Relaxed) {
        0 => {
            let n = configured_cap();
            let _ = CAP.compare_exchange(0, n, Ordering::Relaxed, Ordering::Relaxed);
            CAP.load(Ordering::Relaxed)
        }
        n => n,
    }
}

pub(crate) fn parse_cap(v: Option<&str>) -> usize {
    v.and_then(|v| v.trim().parse::<usize>().ok()).map_or(DEFAULT_DRAWS, |n| n.clamp(2, 1024))
}

fn slow_ns() -> u64 {
    static NS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *NS.get_or_init(|| {
        std::env::var("VICTORY_METAL_PASS_MERGE_SLOW_MS").ok().and_then(|v| v.trim().parse::<u64>().ok()).map_or(25, |v| v.clamp(1, 200)) * 1_000_000
    })
}

/// Why a run ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Stop {
    /// Not a draw to the same targets (or the end of the ops).
    Other,
    /// A draw recorded after a title barrier.
    Barrier,
    /// A draw without depth (or stencil) writes after one with.
    DepthRead,
    /// [`cap`] draws.
    Cap,
}

/// The run of draws (with folded clears) that `ops` start with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Group {
    /// Ops in the run, clears included (0: no run of two or more ops).
    pub(crate) len: usize,
    /// Leading clears folded into the pass's load actions.
    pub(crate) clears: usize,
    pub(crate) stop: Stop,
}

impl Group {
    const NONE: Self = Self { len: 0, clears: 0, stop: Stop::Other };

    pub(crate) fn draws(&self) -> usize {
        self.len - self.clears
    }
}

/// Which attachment of a pass a clear becomes the load action of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Slot {
    Color(usize),
    Depth,
}

/// Where clear `c` folds into a pass on `t`: a whole-view clear of one of
/// its attachments (the same view: texture handle, level, slice), at the
/// pass's size and sample count. A stencil clear needs the pass's stencil
/// attachment.
pub(crate) fn fold_slot(c: &MetalClear, t: &Targets) -> Option<Slot> {
    if !c.rects.is_empty() || c.target.width != t.width || c.target.height != t.height || c.target.samples.max(1) != t.samples.max(1) {
        return None;
    }
    if c.color.is_some() {
        return t.colors.iter().position(|a| a.as_ref().is_some_and(|a| a.same(&c.target))).map(Slot::Color);
    }
    let d = t.depth.as_ref()?;
    if !d.same(&c.target) || (c.stencil.is_some() && !t.stencil) || (c.depth.is_none() && c.stencil.is_none()) {
        return None;
    }
    Some(Slot::Depth)
}

/// The run `ops` start with ([`Group`]; see the module notes), at most
/// `cap` draws. Does not look at the switch.
pub(crate) fn group_capped(ops: &[Arc<MetalOp>], cap: usize) -> Group {
    let clears = ops.iter().take(MAX_CLEARS).take_while(|o| matches!(&***o, MetalOp::Clear(c) if c.rects.is_empty())).count();
    let Some(MetalOp::Draw(first)) = ops.get(clears).map(|o| &**o) else { return Group::NONE };
    let t = &*first.targets;
    // Every leading clear folds, each into its own attachment.
    let mut slots = Vec::with_capacity(clears);
    for o in &ops[..clears] {
        let MetalOp::Clear(c) = &**o else { unreachable!("counted as clears") };
        match fold_slot(c, t) {
            Some(s) if !slots.contains(&s) => slots.push(s),
            _ => return Group::NONE,
        }
    }
    let mut draws = 0;
    let (mut depth_written, mut stencil_written) = (false, false);
    let mut stop = Stop::Other;
    for o in &ops[clears..] {
        let MetalOp::Draw(d) = &**o else { break };
        if !d.targets.same(t) {
            break;
        }
        if draws >= cap {
            stop = Stop::Cap;
            break;
        }
        if draws > 0 && d.after_barrier {
            stop = Stop::Barrier;
            break;
        }
        if t.depth.is_some() && ((depth_written && !d.pso.depth_write) || (stencil_written && !d.pso.stencil_write)) {
            stop = Stop::DepthRead;
            break;
        }
        depth_written |= d.pso.depth_write;
        stencil_written |= d.pso.stencil_write && t.stencil;
        draws += 1;
    }
    let len = clears + draws;
    if len < 2 {
        return Group::NONE;
    }
    Group { len, clears, stop }
}

/// [`group_capped`] at the current [`cap`].
pub(crate) fn group(ops: &[Arc<MetalOp>]) -> Group {
    group_capped(ops, cap())
}

/// Runs merged past the estimate cut, their draws, clears folded, and runs
/// ended by a barrier, a depth read and the cap; times the cap was halved,
/// times it grew back.
pub(crate) static STATS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
/// Render passes the runs folded clears saved, counted by `run_batch`.
pub(crate) static FOLDED: AtomicU64 = AtomicU64::new(0);

/// A run the planner merged past the estimate cut.
pub(crate) fn note(g: &Group) {
    let n = STATS[0].fetch_add(1, Ordering::Relaxed) + 1;
    STATS[1].fetch_add(g.draws() as u64, Ordering::Relaxed);
    STATS[2].fetch_add(g.clears as u64, Ordering::Relaxed);
    match g.stop {
        Stop::Barrier => STATS[3].fetch_add(1, Ordering::Relaxed),
        Stop::DepthRead => STATS[4].fetch_add(1, Ordering::Relaxed),
        Stop::Cap => STATS[5].fetch_add(1, Ordering::Relaxed),
        Stop::Other => 0,
    };
    if n.is_power_of_two() && n >= 16 {
        let s: Vec<u64> = STATS.iter().map(|v| v.load(Ordering::Relaxed)).collect();
        tracing::info!(runs = s[0], draws = s[1], clears = s[2], ended_by_barrier = s[3], ended_by_depth_read = s[4], ended_by_cap = s[5],
            cap_halved = s[6], cap_grown = s[7], cap = cap(), "Metal: pass merge (draws to the same targets in one render pass)");
    }
}

/// The in-flight estimate of a merged chunk: what it holds, at most one
/// window (each of its indirect draws alone reserved a whole window and ran
/// with others in flight; the merged command buffer is bounded by [`cap`]
/// and its slow rule).
pub(crate) fn reservation(ops: &[Arc<MetalOp>]) -> u64 {
    super::work::reservation(ops).min(super::work::WINDOW_NS)
}

/// Whether `ops` (one command buffer) is a merged run: clears, then draws
/// to the same targets, at least one of them indirect (what the estimate cut
/// kept alone before).
fn merged(ops: &[Arc<MetalOp>]) -> bool {
    ops.len() >= 2
        && group_capped(ops, usize::MAX).len == ops.len()
        && ops.iter().any(|o| matches!(&**o, MetalOp::Draw(d) if matches!(d.kind, DrawKind::Indirect { .. })))
}

/// What one merged command buffer's GPU time does to the cap.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Adapt {
    /// The cap from now on.
    pub(crate) cap: usize,
    /// Fast full runs in a row after this one.
    pub(crate) fast_runs: u64,
}

/// The cap after a merged command buffer of `draws` draws ran `ns` on the
/// GPU, with the cap at `cap` (configured `max`), `fast_runs` fast full
/// runs before it, the slow limit `slow_ns`, and growing back on or off
/// (`recover`). Over the limit: halved (not below 2). With `recover`: a full
/// run (`draws >= cap`) under a quarter of the limit counts, anything else
/// over a quarter starts the count again, and the [`RECOVER_AFTER`]-th in a
/// row doubles the cap (not above `max`).
pub(crate) fn adapt(cap: usize, max: usize, draws: usize, ns: u64, slow_ns: u64, fast_runs: u64, recover: bool) -> Adapt {
    if ns > slow_ns {
        return Adapt { cap: (cap / 2).max(2), fast_runs: 0 };
    }
    if !recover || cap >= max {
        return Adapt { cap, fast_runs: 0 };
    }
    if ns > slow_ns / 4 {
        return Adapt { cap, fast_runs: 0 };
    }
    if draws < cap {
        // (a short run says nothing about a full one; the count stays)
        return Adapt { cap, fast_runs };
    }
    if fast_runs + 1 >= RECOVER_AFTER {
        return Adapt { cap: (cap * 2).min(max), fast_runs: 0 };
    }
    Adapt { cap, fast_runs: fast_runs + 1 }
}

/// After a command buffer of `ops` ran `ns` on the GPU: a merged one over
/// the slow limit halves the cap (not below 2); with
/// `VICTORY_METAL_PASS_MERGE_RECOVER=on` fast full ones grow it back
/// ([`adapt`]).
pub(crate) fn observe(ops: &[Arc<MetalOp>], ns: u64) {
    if !on() || !(ns > slow_ns() || recover_on()) || !merged(ops) {
        return;
    }
    let old = cap();
    let draws = group_capped(ops, usize::MAX).draws();
    let a = adapt(old, configured_cap(), draws, ns, slow_ns(), FAST_RUNS.load(Ordering::Relaxed), recover_on());
    FAST_RUNS.store(a.fast_runs, Ordering::Relaxed);
    if a.cap == old || CAP.compare_exchange(old, a.cap, Ordering::Relaxed, Ordering::Relaxed).is_err() {
        return;
    }
    if a.cap < old {
        let n = STATS[6].fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 50 {
            tracing::warn!(gpu_ns = ns, ops = ops.len(), cap = a.cap, what = %super::inflight::describe(ops),
                "Metal: a merged render pass ran long; fewer draws per merged pass from now on");
        }
    } else {
        let n = STATS[7].fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 50 || n.is_power_of_two() {
            tracing::info!(gpu_ns = ns, draws, cap = a.cap, grown = n, "Metal: merged render passes ran fast; more draws per merged pass again");
        }
    }
}

#[cfg(test)]
pub(crate) fn set_cap_for_test(n: usize) {
    CAP.store(n, Ordering::Relaxed);
}

/// Tests: the configured cap [`adapt`] grows back to (0: the environment's),
/// and the fast-run count cleared.
#[cfg(test)]
pub(crate) fn set_max_for_test(n: usize) {
    MAX_FOR_TEST.store(n, Ordering::Relaxed);
    FAST_RUNS.store(0, Ordering::Relaxed);
}

#[cfg(test)]
#[path = "metal_pass_merge_tests.rs"]
mod tests;
