//! P4 (plan v3, "C. Pass 规划层"), first part: runs of draws to the same
//! targets in one render pass and one command buffer, and whole-view clears
//! folded into that pass's load action. Always on in the title.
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
//! * ended before a draw recorded after a title barrier, a console pipeline
//!   sync or a wait for a memory value (`MetalDraw::after_barrier`; syncs
//!   and waits since PASS-D: the console orders draws with syncs, which
//!   were not counted before): an indirect draw's records are translated
//!   before its pass opens, which would hoist them over the ordering, and a
//!   render pass does not order one draw's shader writes before the next
//!   draw's reads;
//! * ended before a draw that does not write depth after one that did (D3D's
//!   read-only depth view next to a shader read of that depth: Metal does not
//!   let a pass sample what it just wrote as attachment), and the same for
//!   the stencil (`MetalGraphics::stencil_write`: a stencil-sampling draw
//!   reads the stencil twin, given what the pass wrote only after the pass);
//! * at most [`cap`] draws. A merged command buffer measured over
//!   `VICTORY_METAL_PASS_MERGE_SLOW_MS` (default 25) halves the cap (down to
//!   2) for the rest of the run, so its GPU time stays far from the 250 ms
//!   fuse; the clamp, the loop budget and the fuse do not change.
//!
//! Merging only extends a command buffer past the estimate cut; nothing that
//! shared a command buffer before is cut apart. The barrier and depth-read
//! rules ([`PassState`]) also end render passes inside any command buffer
//! (`run_batch`), merged run or not: before 2026-11-30 they held only for
//! runs merged past the cut.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use super::MetalOp;
use crate::backend::metal_draw::{DrawKind, MetalClear, MetalDraw, Targets};

/// Draws per merged run by default (`VICTORY_METAL_PASS_MERGE_DRAWS`, 2..=1024).
pub(crate) const DEFAULT_DRAWS: usize = 64;
/// Leading clears one run may fold (one per attachment at most).
const MAX_CLEARS: usize = 9;

/// Tests: 1 on, 2 off, 0 the environment (process-wide: the timeline's
/// encoder thread sees it too; the tests that set it run one per process).
#[cfg(test)]
pub(crate) static ON_FOR_TEST: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Whether same-target draws merge. Always in the title (on by default
/// since 2026-11-29: in game 1.16-1.37 s a frame against 2.4-2.7 s, five
/// runs). Unit tests keep it off unless they set it ([`ON_FOR_TEST`]); the
/// frame package replay harness (a test) takes `VICTORY_METAL_PASS_MERGE=1`
/// to replay as the title runs.
pub(crate) fn on() -> bool {
    #[cfg(test)]
    {
        match ON_FOR_TEST.load(Ordering::Relaxed) {
            1 => return true,
            2 => return false,
            _ => {}
        }
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| parse_on(std::env::var("VICTORY_METAL_PASS_MERGE").ok().as_deref()))
    }
    #[cfg(not(test))]
    true
}

/// The replay harness's `VICTORY_METAL_PASS_MERGE`: `1` / `on` merges,
/// anything else does not.
#[cfg(test)]
pub(crate) fn parse_on(v: Option<&str>) -> bool {
    matches!(v.map(str::trim), Some("1" | "on" | "ON" | "On"))
}

static CAP: AtomicUsize = AtomicUsize::new(0);

/// The most draws one merged run takes now.
pub(crate) fn cap() -> usize {
    match CAP.load(Ordering::Relaxed) {
        0 => {
            let n = parse_cap(std::env::var("VICTORY_METAL_PASS_MERGE_DRAWS").ok().as_deref());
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
    let mut pass = PassState::default();
    let mut stop = Stop::Other;
    for o in &ops[clears..] {
        let MetalOp::Draw(d) = &**o else { break };
        if !d.targets.same(t) {
            break;
        }
        if pass.draws >= cap {
            stop = Stop::Cap;
            break;
        }
        if let Some(s) = pass.stop(d) {
            stop = s;
            break;
        }
        pass.add(d);
    }
    let len = clears + pass.draws;
    if len < 2 {
        return Group::NONE;
    }
    Group { len, clears, stop }
}

/// What the draws of one render pass have done so far, for whether the
/// next draw to the same targets may join that pass. The rule of
/// [`group_capped`], and of `run_batch`'s encoding of every render pass:
/// before, `run_batch` put every same-target draw of a command buffer into
/// one pass and checked only runs merged past the estimate cut, so a draw
/// that samples the depth (or stencil) an earlier draw of its pass wrote
/// read what the attachment held before the pass (Metal stores an
/// attachment, and gives its depth companion and stencil twin what was
/// written, only after the pass), and a draw recorded after a title barrier
/// was not ordered after the earlier draws' shader writes.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct PassState {
    pub(crate) draws: usize,
    depth_written: bool,
    stencil_written: bool,
}

impl PassState {
    /// Why draw `d` (to the pass's targets) may not join the pass, if so:
    /// it was recorded after a title barrier, a console pipeline sync or a
    /// memory wait ([`Stop::Barrier`]; not the pass's first draw), or it
    /// does not write the depth (stencil) an earlier draw of the pass
    /// wrote, so it may sample it ([`Stop::DepthRead`]).
    pub(crate) fn stop(&self, d: &MetalDraw) -> Option<Stop> {
        if self.draws > 0 && d.after_barrier {
            return Some(Stop::Barrier);
        }
        if d.targets.depth.is_some() && ((self.depth_written && !d.pso.depth_write) || (self.stencil_written && !d.pso.stencil_write)) {
            return Some(Stop::DepthRead);
        }
        None
    }

    /// Draw `d` joins the pass.
    pub(crate) fn add(&mut self, d: &MetalDraw) {
        self.depth_written |= d.pso.depth_write;
        self.stencil_written |= d.pso.stencil_write && d.targets.stencil;
        self.draws += 1;
    }
}

/// Render passes `run_batch` ended inside a command buffer by
/// [`PassState::stop`]: at a draw after a barrier, at a draw that may read
/// the depth or stencil written before it.
pub(crate) static SPLITS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// `run_batch` ended a render pass for `stop` (logged at powers of two).
pub(crate) fn note_split(stop: Stop) {
    let k = match stop {
        Stop::Barrier => 0,
        Stop::DepthRead => 1,
        Stop::Other | Stop::Cap => return,
    };
    let n = SPLITS[k].fetch_add(1, Ordering::Relaxed) + 1;
    if n.is_power_of_two() {
        tracing::info!(
            at_barrier = SPLITS[0].load(Ordering::Relaxed),
            at_depth_read = SPLITS[1].load(Ordering::Relaxed),
            "Metal: render passes ended inside a command buffer (a draw after a barrier, a draw that may read the depth or stencil its pass wrote)"
        );
    }
}

/// [`group_capped`] at the current [`cap`].
pub(crate) fn group(ops: &[Arc<MetalOp>]) -> Group {
    group_capped(ops, cap())
}

/// Runs merged past the estimate cut, their draws, clears folded, and runs
/// ended by a barrier, a depth read and the cap; times the cap was halved.
pub(crate) static STATS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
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
        let o = &crate::draw::DRAW_ORDERINGS;
        tracing::info!(runs = s[0], draws = s[1], clears = s[2], ended_by_barrier = s[3], ended_by_depth_read = s[4], ended_by_cap = s[5],
            cap_halved = s[6], cap = cap(), syncs_after_draws = o[0].load(Ordering::Relaxed), waits_after_draws = o[1].load(Ordering::Relaxed),
            "Metal: pass merge (draws to the same targets in one render pass)");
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
pub(crate) fn is_merged(ops: &[Arc<MetalOp>]) -> bool {
    ops.len() >= 2
        && group_capped(ops, usize::MAX).len == ops.len()
        && ops.iter().any(|o| matches!(&**o, MetalOp::Draw(d) if matches!(d.kind, DrawKind::Indirect { .. })))
}

/// After a command buffer of `ops` ran `ns` on the GPU: a merged one over
/// the slow limit halves the cap (not below 2).
pub(crate) fn observe(ops: &[Arc<MetalOp>], ns: u64) {
    if !on() || ns <= slow_ns() || !is_merged(ops) {
        return;
    }
    let old = cap();
    let new = (old / 2).max(2);
    if new < old && CAP.compare_exchange(old, new, Ordering::Relaxed, Ordering::Relaxed).is_ok() {
        let n = STATS[6].fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 50 {
            tracing::warn!(gpu_ns = ns, ops = ops.len(), cap = new, what = %super::inflight::describe(ops),
                "Metal: a merged render pass ran long; fewer draws per merged pass from now on");
        }
    }
}

#[cfg(test)]
pub(crate) fn set_cap_for_test(n: usize) {
    CAP.store(n, Ordering::Relaxed);
}

#[cfg(test)]
#[path = "metal_pass_merge_tests.rs"]
mod tests;
