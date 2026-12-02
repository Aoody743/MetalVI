use crate::backend::metal_draw::DrawKind;
use super::MetalOp;
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

// Diagnostic thresholds, not admission limits or measured GPU time.
const GROUPS: u64 = 4096;
const INPUTS: u64 = 65536;
pub(super) const WINDOW_NS: u64 = 50_000_000;
pub(super) fn report_large(label: &str, work: victory_metal::EncodedWork) {
    if work.groups > GROUPS || work.draw_inputs > INPUTS ||
        work.attachment_samples > 32 * 1024 * 1024 || work.blit_bytes > 16 * 1024 * 1024 ||
        work.blit_texels > 8 * 1024 * 1024 || work.resolve_pixels > 8 * 1024 * 1024
    {
        static LARGE: AtomicU64 = AtomicU64::new(0);
        let total = LARGE.fetch_add(1, Ordering::Relaxed) + 1;
        tracing::info!(label, ?work, total, "Metal: large encoded workload");
    }
}
pub(super) static REJECTIONS: AtomicU64 = AtomicU64::new(0);
pub(super) static SPLITS: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
thread_local! {
    pub(super) static FAULT: std::cell::Cell<Option<&'static str>> = const { std::cell::Cell::new(None) };
}

pub(super) fn reject(reason: &'static str) -> bool {
    super::fuse::stop();
    let rejected = REJECTIONS.fetch_add(1, Ordering::Relaxed) + 1;
    tracing::error!(reason, rejected, "Metal: encoding stopped before commit");
    false
}

fn profile(op: &MetalOp) -> Option<(&AtomicU64, u64)> {
    let budget = victory_metal::indirect::record_budget();
    let (groups_per_record, mesh_groups_per_record, inputs_per_record) = (budget.groups, budget.mesh_groups, budget.inputs);
    let product = |g: &[u64; 3]| g.iter().copied().fold(1u64, u64::saturating_mul);
    let (cost, units) = match op {
        MetalOp::Dispatch(c) => (&c.pso.cost_ns, product(&c.groups)),
        MetalOp::DispatchIndirect(c) => (&c.pso.cost_ns, u64::from(c.max) * u64::from(groups_per_record)),
        MetalOp::Draw(d) => (&d.pso.cost_ns, match &d.kind {
            DrawKind::Mesh { groups } => product(groups),
            DrawKind::Geometry { draw, .. } => product(&draw.groups),
            DrawKind::Indirect { max, .. } => u64::from(*max) * u64::from(if d.pso.mesh || d.pso.geometry.is_some() { mesh_groups_per_record } else { inputs_per_record }),
            DrawKind::Vertices { count, instances, .. } | DrawKind::Indexed { count, instances, .. } => u64::from(*count) * u64::from(*instances),
            DrawKind::Generated { indices, instances, .. } => (indices.len() as u64).saturating_mul(u64::from(*instances)),
        }),
        _ => return None,
    };
    Some((cost, units.max(1)))
}

fn indirect(op: &MetalOp) -> bool {
    matches!(op, MetalOp::DispatchIndirect(_)) || matches!(op, MetalOp::Draw(d) if matches!(d.kind, DrawKind::Indirect { .. }))
}

/// A short name of an operation's kind, for the split log.
fn pipe_name(op: &MetalOp) -> Option<&str> {
    let name = match op {
        MetalOp::Dispatch(c) => c.pso.name.as_str(),
        MetalOp::DispatchIndirect(c) => c.pso.name.as_str(),
        MetalOp::Draw(d) => d.pso.name.as_str(),
        _ => return None,
    };
    (!name.is_empty()).then_some(name)
}

pub(super) fn kind(op: &MetalOp) -> &'static str {
    match op {
        MetalOp::Dispatch(_) => "dispatch",
        MetalOp::DispatchIndirect(_) => "dispatch indirect",
        MetalOp::Draw(d) if matches!(d.kind, DrawKind::Indirect { .. }) => "draw indirect",
        MetalOp::Draw(_) => "draw",
        MetalOp::Clear(_) => "clear",
        MetalOp::Copy(_) => "texture copy",
        MetalOp::FloatRowReadback { .. } => "readback",
        MetalOp::BufferCopy { .. } => "CPU buffer copy",
        MetalOp::Resolve(_) => "resolve",
        MetalOp::Ambient(_) => "ambient",
    }
}

/// Operations whose cost is not a per-unit time: indirect ones (their count
/// comes from the GPU) by pipeline (its `cost_ns` cell's address) and
/// record-count bucket ([`records_bucket`]), and
/// clears, texture copies, resolves and readbacks by kind (small keys no
/// address takes). Their longest GPU time seen alone in a command buffer.
///
/// Without this they kept the bootstrap estimate (a whole window) for ever
/// and each ran alone in a command buffer, waited for: ~250,000 one-operation
/// command buffers at ~0.6 ms each made the 150 s loading stalls before 3D
/// (stage-r-m4-trace1200-20261128-042456: 76 slow batches, 75 s encoding and
/// waiting, 0.26 s GPU). The estimate is twice the longest time seen (four
/// times for indirect operations under the [`Guard`]); the clamp bounds
/// indirect records and the fuse every measured time.
/// Off by default since 2026-11-28 (`VICTORY_METAL_INDIRECT_LEARN=1` turns
/// it on): with it, command buffers held many operations and ran for tens
/// of ms, and four runs ended with the game stuck in a residency-set commit
/// in the kernel (see `IN_FLIGHT` in metal.rs); ~20 runs before had none.
static SOLO_MAX_NS: std::sync::Mutex<Option<HashMap<usize, Solo>>> = std::sync::Mutex::new(None);

/// What is known of one solo key.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Solo {
    /// The longest GPU time seen alone in a command buffer.
    max_ns: u64,
    /// The same without the first time (a first run carries one-time
    /// costs: 6.3 ms for a 50 us dispatch in `pack_tests`), and how many
    /// were seen. The guard learns from these.
    warm_max_ns: u64,
    samples: u32,
    /// Was in a packed command buffer that ran far over its estimate
    /// ([`Guard::overran`]): alone from then on.
    heavy: bool,
}

/// Which solo operations learn their estimate: unset (default since the
/// timeline batches command buffers, 2026-11-30) the fixed-cost kinds and
/// indirect dispatches; `1` indirect draws too; `fixed` only the
/// fixed-cost kinds (clears, texture copies, resolves, readbacks, ambient),
/// whose cost does not depend on GPU-written data; `0` none. Indirect
/// operations learned without the [`Guard`] packed command buffers that
/// ran 491-495 ms on the GPU (fuse, then a title assert: 11-29 runs learn3,
/// learnclean-a); unlearned, each indirect dispatch ran alone (about half
/// of the 1,000-1,600 command buffers a 3D frame, M4 trace). Learned
/// indirect operations are packed only under the [`Guard`], and the
/// timeline keeps its packed budget for the whole command buffer
/// ([`pack_cap`]). Indirect draws stay unlearned by default: learned, a run
/// of them on one target shares a render pass in `run_batch` with no check
/// of a depth target sampled after being written (`pass_merge`'s stop).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Learn {
    Off,
    Fixed,
    Dispatches,
    All,
}

/// Tests: 1 learns every solo kind (as `VICTORY_METAL_INDIRECT_LEARN=1`).
#[cfg(test)]
pub(super) static LEARN_FOR_TEST: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

fn learn_mode() -> Learn {
    #[cfg(test)]
    if LEARN_FOR_TEST.load(Ordering::Relaxed) == 1 {
        return Learn::All;
    }
    static MODE: std::sync::OnceLock<Learn> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_METAL_INDIRECT_LEARN").as_deref() {
        Ok("1") => Learn::All,
        Ok("fixed") => Learn::Fixed,
        Ok("0") => Learn::Off,
        _ => Learn::Dispatches,
    })
}

fn solo_learn() -> bool {
    learn_mode() != Learn::Off
}

/// How learned indirect operations may share a command buffer (PACK-C,
/// 2026-11-29). An indirect operation's cost depends on GPU-written
/// arguments, so a time seen alone is no bound on its next one; these rules
/// bound what packing can add, without dropping or reordering anything (a
/// command buffer is only cut earlier):
///
/// * **estimate**: `safety` x the longest solo time (after the first: a
///   first run carries one-time costs; alone until seen twice), at least
///   `min_ns`;
/// * **heavy**: an operation seen alone at `heavy_ns` or more runs alone
///   (it gains little from sharing: a command buffer costs ~0.25 ms);
/// * **packed budget**: a command buffer holding a learned (packed)
///   indirect operation is cut at `pack_ns` of estimates, not the 50 ms
///   window. Its measured time can reach the 250 ms fuse only if it ran
///   over 30x its estimate: over 120x the longest solo times of its
///   indirect operations;
/// * **overrun**: a packed command buffer measured over `overrun` x its
///   estimate (and over `floor_ns`) makes every indirect operation in it
///   heavy: alone from then on.
///
/// `VICTORY_METAL_PACK_GUARD=0` packs as before (the 11-29 learn runs);
/// `VICTORY_METAL_PACK_MS` (default 8, 1..=50) and
/// `VICTORY_METAL_PACK_HEAVY_US` (default 2000, 100..=50000) tune it. The
/// clamp, the loop budget and the fuse do not change.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Guard {
    pub on: bool,
    pub safety: u64,
    pub min_ns: u64,
    pub heavy_ns: u64,
    pub pack_ns: u64,
    pub overrun: u64,
    pub floor_ns: u64,
}

impl Guard {
    pub const DEFAULT: Self = Self { on: true, safety: 4, min_ns: 200_000, heavy_ns: 2_000_000, pack_ns: 8_000_000, overrun: 2, floor_ns: 2_000_000 };

    pub fn parse(get: impl Fn(&str) -> Option<String>) -> Self {
        let num = |name: &str, default: u64, lo: u64, hi: u64| {
            get(name).and_then(|v| v.trim().parse::<u64>().ok()).map_or(default, |v| v.clamp(lo, hi))
        };
        let d = Self::DEFAULT;
        Self {
            on: get("VICTORY_METAL_PACK_GUARD").as_deref().map(str::trim) != Some("0"),
            pack_ns: num("VICTORY_METAL_PACK_MS", d.pack_ns / 1_000_000, 1, 50) * 1_000_000,
            heavy_ns: num("VICTORY_METAL_PACK_HEAVY_US", d.heavy_ns / 1000, 100, 50_000) * 1000,
            ..d
        }
    }

    /// Whether a packed command buffer estimated at `estimate_ns` that ran
    /// `ns` overran.
    pub fn overran(&self, estimate_ns: u64, ns: u64) -> bool {
        ns > estimate_ns.saturating_mul(self.overrun).max(self.floor_ns)
    }

    /// The estimate of a learned solo key.
    fn estimate(&self, solo: Solo, indirect: bool) -> u64 {
        if solo.heavy {
            WINDOW_NS
        } else if indirect && self.on {
            // Alone until seen twice; then from the times after the first.
            let ns = solo.warm_max_ns;
            if solo.samples < 2 || ns >= self.heavy_ns { WINDOW_NS } else { ns.saturating_mul(self.safety).max(self.min_ns) }
        } else {
            solo.max_ns.saturating_mul(2).max(100_000)
        }
    }
}

/// Command buffers of the old path whose encoders were ordered by a fence
/// (all of them: Metal does not order a command buffer's encoders over
/// untracked memory unless both are compute passes; PACK-C measurements:
/// render then compute, compute then render and render then render all ran
/// out of order).
pub(super) static FENCED_BUFFERS: AtomicU64 = AtomicU64::new(0);

pub(super) fn guard() -> Guard {
    static GUARD: std::sync::OnceLock<Guard> = std::sync::OnceLock::new();
    *GUARD.get_or_init(|| Guard::parse(|k| std::env::var(k).ok()))
}

/// The record-count bucket of an indirect operation's CPU maximum (0: one
/// record, then one per doubling, 7: 256 or more).
fn records_bucket(max: u32) -> usize {
    (u32::BITS - max.max(1).leading_zeros() - 1).min(7) as usize
}

fn solo_key(op: &MetalOp) -> Option<usize> {
    if indirect(op) {
        // By pipeline and record-count bucket (the cell is 8-byte aligned:
        // its low three bits are free): a pipeline drawn with one record
        // and with 64 is learned apart.
        let max = match op {
            MetalOp::DispatchIndirect(c) => c.max,
            MetalOp::Draw(d) => match &d.kind {
                DrawKind::Indirect { max, .. } => *max,
                _ => 1,
            },
            _ => 1,
        };
        return profile(op).map(|(cost, _)| std::ptr::from_ref(cost) as usize | records_bucket(max));
    }
    match op {
        MetalOp::Clear(_) => Some(1),
        MetalOp::Copy(_) => Some(2),
        MetalOp::Resolve(_) => Some(3),
        MetalOp::FloatRowReadback { .. } => Some(4),
        MetalOp::Ambient(_) => Some(5),
        _ => None,
    }
}

/// An operation's solo estimate, and whether it is a learned indirect
/// operation that may share a command buffer (the packed budget applies).
fn solo_estimate(op: &MetalOp) -> Option<(u64, bool)> {
    let key = solo_key(op)?;
    let ind = indirect(op);
    let learns = match learn_mode() {
        Learn::All => true,
        Learn::Dispatches => !ind || matches!(op, MetalOp::DispatchIndirect(_)),
        Learn::Fixed => !ind,
        Learn::Off => false,
    };
    if !learns {
        return Some((WINDOW_NS, false));
    }
    let ns = solo_estimate_with(key, ind, guard());
    Some((ns, ind && ns < WINDOW_NS))
}

fn solo_of(key: usize) -> Option<Solo> {
    SOLO_MAX_NS.lock().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|m| m.get(&key).copied())
}

#[cfg(test)]
fn solo_estimate_of(key: usize) -> u64 {
    solo_estimate_with(key, false, guard())
}

#[cfg(test)]
fn direct_solo_learn_test(cell: &AtomicU64, ns: u64) {
    learn_direct_solo(cell, ns);
}

#[cfg(test)]
fn direct_timeline_ns_test(cell: &AtomicU64, units: u64) -> u64 {
    direct_timeline_ns(cell, units)
}

fn solo_estimate_with(key: usize, indirect: bool, g: Guard) -> u64 {
    solo_of(key).filter(|s| s.max_ns != 0 || s.heavy).map_or(WINDOW_NS, |s| g.estimate(s, indirect))
}

fn solo_learn_time(key: usize, ns: u64) {
    let mut map = SOLO_MAX_NS.lock().unwrap_or_else(|e| e.into_inner());
    let e = map.get_or_insert_with(HashMap::new).entry(key).or_default();
    if e.heavy {
        // Revisit the heavy mark: this program just completed a healthy solo
        // command buffer (under the heavy threshold). The packed overrun it
        // was blamed for was sharing/context rather than this operation, so
        // shed the mark. Keep the learned linear cost instead of clearing
        // back to the bootstrap window: the prior warm max stands unless
        // this sighting is longer, and the sample count is retained, so the
        // entry does not pay a second cold-start window. A solo back over
        // `heavy_ns` keeps the mark, and a packed overrun marks it heavy
        // again.
        if ns < guard().heavy_ns {
            e.heavy = false;
            e.warm_max_ns = e.warm_max_ns.max(ns);
        }
        e.max_ns = e.max_ns.max(ns);
        return;
    }
    e.max_ns = e.max_ns.max(ns);
    if e.samples > 0 {
        e.warm_max_ns = e.warm_max_ns.max(ns);
    }
    e.samples = e.samples.saturating_add(1);
}

/// Tests: makes `op` heavy as an overrun would.
#[cfg(test)]
pub(super) fn make_heavy_op(op: &MetalOp) -> bool {
    solo_key(op).is_some_and(make_heavy)
}

/// Makes `key` heavy (alone from now on); whether it was not already.
fn make_heavy(key: usize) -> bool {
    let mut map = SOLO_MAX_NS.lock().unwrap_or_else(|e| e.into_inner());
    let e = map.get_or_insert_with(HashMap::new).entry(key).or_default();
    !std::mem::replace(&mut e.heavy, true)
}

/// An operation's estimate, and whether it is packed (see [`solo_estimate`]).
pub(super) fn cost(op: &MetalOp) -> (u64, bool) {
    if let Some(c) = solo_estimate(op) {
        return c;
    }
    let Some((cost, units)) = profile(op) else { return (WINDOW_NS, false) };
    if matches!(op, MetalOp::Dispatch(_)) {
        return (direct_reservation_ns(cost, units), false);
    }
    let measured = cost.load(Ordering::Relaxed);
    // Bootstrap only. Neither an estimate nor an observed time is a WCET.
    (if measured == 0 { WINDOW_NS } else { units.saturating_mul(measured).max(100_000) }, false)
}

fn estimate(op: &MetalOp) -> Option<u64> {
    Some(cost(op).0)
}

/// The smallest timeline estimate of an operation with a known cost: a
/// command buffer of a few short operations costs tens of us, not 100 us
/// each (m26: 3D command buffers ran 0.7 ms on average against estimates
/// of about 25 ms; `cut_time` made 300-420 command buffers a frame).
const TIMELINE_FLOOR_NS: u64 = 20_000;

/// Per direct-draw pipeline (its `cost_ns` cell's address): the longest
/// GPU time per operation of a command buffer that held only direct draws
/// (each of its pipelines is charged the average). Caps the per-input
/// estimate, which a short draw of the pipeline (a full-screen triangle)
/// makes huge for its long draws.
static DRAW_OP_NS: std::sync::Mutex<Option<HashMap<usize, u64>>> = std::sync::Mutex::new(None);

fn draw_op_ns(cell: &AtomicU64) -> Option<u64> {
    DRAW_OP_NS.lock().unwrap_or_else(|e| e.into_inner()).as_ref()?.get(&(std::ptr::from_ref(cell) as usize)).copied()
}

fn learn_draw_ops(ops: &[Arc<MetalOp>], ns: u64) {
    if ops.is_empty() || !ops.iter().all(|op| matches!(&**op, MetalOp::Draw(d) if !matches!(d.kind, DrawKind::Indirect { .. }))) {
        return;
    }
    let per_op = ns / ops.len() as u64;
    let mut map = DRAW_OP_NS.lock().unwrap_or_else(|e| e.into_inner());
    let map = map.get_or_insert_with(HashMap::new);
    for op in ops {
        if let Some((cell, _)) = profile(op) {
            let e = map.entry(std::ptr::from_ref(cell) as usize).or_default();
            *e = (*e).max(per_op);
        }
    }
}

/// Per direct-dispatch pipeline (its `cost_ns` cell's address): the whole GPU
/// time of a command buffer that held only that one dispatch.
///
/// The per-group cost is learned from healthy solo samples and extrapolated
/// linearly to the planned group count; a divergent kernel whose groups spin
/// to their loop budget does not move that per-group number, so the linear
/// estimate collapses to milliseconds (half-wave runaways: a 708 ms command
/// buffer was estimated at 12 ms). The longest solo whole-buffer time seen
/// for the pipeline is a lower bound the linear model cannot erode: a program
/// once measured alone at N ms cannot be planned below N ms per dispatch.
#[derive(Default)]
struct DirectCost {
    max_solo_ns: u64,
    suspect: bool,
}

static DIRECT_SOLO_MAX_NS: std::sync::Mutex<Option<HashMap<usize, DirectCost>>> = std::sync::Mutex::new(None);

fn direct_solo_max(cell: &AtomicU64) -> Option<u64> {
    let map = DIRECT_SOLO_MAX_NS.lock().unwrap_or_else(|e| e.into_inner());
    let cost = map.as_ref()?.get(&(std::ptr::from_ref(cell) as usize))?;
    Some(if cost.suspect { cost.max_solo_ns.max(WINDOW_NS) } else { cost.max_solo_ns })
}

fn learn_direct_solo(cell: &AtomicU64, ns: u64) {
    if ns == 0 { return; }
    let mut map = DIRECT_SOLO_MAX_NS.lock().unwrap_or_else(|e| e.into_inner());
    let e = map.get_or_insert_with(HashMap::new).entry(std::ptr::from_ref(cell) as usize).or_default();
    e.max_solo_ns = e.max_solo_ns.max(ns);
    e.suspect = false;
}

/// An over-fuse mixed buffer cannot identify the slow pipeline. Give each
/// direct dispatch a solo observation before allowing it to share again.
fn suspect_direct(ops: &[Arc<MetalOp>]) {
    let mut map = DIRECT_SOLO_MAX_NS.lock().unwrap_or_else(|e| e.into_inner());
    let mut newly = 0;
    for op in ops {
        if let MetalOp::Dispatch(c) = &**op {
            let entry = map.get_or_insert_with(HashMap::new)
                .entry(std::ptr::from_ref(&c.pso.cost_ns) as usize)
                .or_default();
            newly += usize::from(!std::mem::replace(&mut entry.suspect, true));
        }
    }
    drop(map);
    if newly != 0 {
        tracing::warn!(newly, what = %super::inflight::describe(ops),
            "Metal: direct dispatches in an over-fuse buffer will run alone for measurement");
    }
}

fn needs_direct_solo(ns: u64, fuse_ns: u64, shared: usize, ops: usize) -> bool {
    fuse_ns != 0 && ns > fuse_ns && (shared > 1 || ops > 1)
}

/// Direct dispatch cost on the timeline: per-unit cost times units, floored by
/// the longest solo whole-buffer time recorded for this pipeline.
fn direct_timeline_ns(cell: &AtomicU64, units: u64) -> u64 {
    let measured = cell.load(Ordering::Relaxed);
    if measured == 0 {
        return WINDOW_NS;
    }
    let mut ns = units.saturating_mul(measured).max(TIMELINE_FLOOR_NS);
    if let Some(max_solo) = direct_solo_max(cell) {
        ns = ns.max(max_solo);
    }
    ns
}

/// Direct dispatch cost on the old reservation path: same lower bound, the
/// old 100 µs per-op floor.
fn direct_reservation_ns(cell: &AtomicU64, units: u64) -> u64 {
    let measured = cell.load(Ordering::Relaxed);
    let mut ns = if measured == 0 { WINDOW_NS } else { units.saturating_mul(measured).max(100_000) };
    if let Some(max_solo) = direct_solo_max(cell) {
        ns = ns.max(max_solo);
    }
    ns
}

/// An operation's estimate for the execution timeline's batching
/// (`exec::Segment::estimate_ns`), and whether it is a learned indirect
/// operation (the packing guard's budget then holds for its whole command
/// buffer). Chunks and render passes are still cut by [`cost`]: this only
/// says how many segments share a command buffer.
/// * Indirect operations, draws included: the packing guard's estimate from
///   their solo times (alone until seen twice; heavy ones alone).
/// * Clears, copies, resolves, readbacks: twice the longest solo time.
/// * Direct operations: per-input cost times inputs; direct draws at most
///   four times their pipeline's longest time per draw.
/// * At least [`TIMELINE_FLOOR_NS`]; unknown costs take the whole window
///   (alone).
pub(super) fn timeline_cost(op: &MetalOp) -> (u64, bool) {
    if learn_mode() == Learn::Off {
        return cost(op);
    }
    if let Some(key) = solo_key(op) {
        if indirect(op) {
            let ns = solo_estimate_with(key, true, guard());
            return (ns, ns < WINDOW_NS);
        }
        return solo_of(key)
            .filter(|s| s.max_ns != 0 && !s.heavy)
            .map_or((WINDOW_NS, false), |s| (s.max_ns.saturating_mul(2).max(TIMELINE_FLOOR_NS), false));
    }
    let Some((cell, units)) = profile(op) else { return (WINDOW_NS, false) };
    if matches!(op, MetalOp::Dispatch(_)) {
        return (direct_timeline_ns(cell, units), false);
    }
    let measured = cell.load(Ordering::Relaxed);
    if measured == 0 {
        return (WINDOW_NS, false);
    }
    let mut ns = units.saturating_mul(measured).max(TIMELINE_FLOOR_NS);
    if matches!(op, MetalOp::Draw(_))
        && let Some(per_op) = draw_op_ns(cell)
    {
        ns = ns.min(per_op.saturating_mul(4).max(TIMELINE_FLOOR_NS));
    }
    (ns, false)
}

/// [`timeline_cost`] of `ops`, summed, and the command buffer cap their
/// segment carries (the guard's packed budget if one is a learned indirect
/// operation, else 0).
pub(super) fn timeline_estimate(ops: &[Arc<MetalOp>]) -> (u64, u64) {
    if ops.is_empty() {
        return (WINDOW_NS, 0);
    }
    let g = guard();
    let (ns, packed) = ops.iter().fold((0u64, false), |(n, p), op| {
        let (c, q) = timeline_cost(op);
        (n.saturating_add(c), p || q)
    });
    (ns, if packed && g.on { g.pack_ns } else { 0 })
}

pub(super) fn reservation(ops: &[Arc<MetalOp>]) -> u64 {
    // `VICTORY_METAL_COUNT_WATCH` (diagnostic, off): loop bounds read as the command buffer is planned.
    super::count_watch::note_encode(ops);
    if ops.is_empty() { return WINDOW_NS; }
    ops.iter().fold(0u64, |n, op| n.saturating_add(estimate(op).unwrap_or(WINDOW_NS)))
}

/// Command buffers measured over [`LOG_NS`] (or packed ones over their
/// estimate, see [`Guard`]) with their operations: the first lines, so a
/// fuse names what ran (the fused command buffer, and those running beside
/// it on other queues, whose times include the sharing).
const LOG_NS: u64 = 100_000_000;
pub(super) static OVERRUNS: AtomicU64 = AtomicU64::new(0);

/// What a segment's command buffer measured: learned from only when the
/// segment had it alone (`seen.shared == 1`); shared, the overrun guard
/// still judges the whole command buffer against its estimate.
pub(super) fn observe(ops: &[Arc<MetalOp>], seen: victory_metal::exec::Observed) {
    let ns = seen.gpu_ns;
    if needs_direct_solo(ns, super::fuse_limit_ns(), seen.shared, ops.len()) {
        suspect_direct(ops);
    }
    // (A failed command buffer is logged below whether shared or not.)
    if seen.shared > 1 && ns != 0 {
        observe_shared(ops, ns, seen.estimate_ns);
        return;
    }
    // `VICTORY_METAL_COUNT_WATCH` (diagnostic, off): the same bounds read again.
    super::count_watch::note_complete(ops, ns);
    if ns == 0 {
        // A command buffer that failed (a GPU fault: the timeline calls
        // its observers with no time) or measured nothing: name what it
        // held, so a fault can be traced to its operations.
        static FAILED: AtomicU64 = AtomicU64::new(0);
        let n = FAILED.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 16 {
            tracing::warn!(n, ops = ops.len(), merged = super::pass_merge::is_merged(ops), what = %super::inflight::describe(ops),
                "Metal: a command buffer that failed or measured no GPU time held these operations");
        }
        return;
    }
    super::pass_merge::observe(ops, ns);
    learn_draw_ops(ops, ns);
    // A one-op direct dispatch: remember its whole solo time as that pipeline's
    // lower bound (the direct-dispatch floor in `direct_timeline_ns`). Mixed
    // command buffers do not teach it: their time is not the operation's own.
    if let [op] = ops
        && ns != 0
        && solo_learn()
        && let MetalOp::Dispatch(c) = &**op
    {
        learn_direct_solo(&c.pso.cost_ns, ns);
    }
    if ns >= LOG_NS {
        static LINES: AtomicU64 = AtomicU64::new(0);
        if LINES.fetch_add(1, Ordering::Relaxed) < 100 {
            tracing::warn!(gpu_ns = ns, estimate_ns = reservation(ops), ops = ops.len(), what = %super::inflight::describe(ops),
                "Metal: long command buffer");
        }
    }
    // An operation without a per-unit cost alone in its command buffer: its whole time.
    if let [op] = ops
        && ns != 0
        && solo_learn()
        && let Some(key) = solo_key(op)
    {
        solo_learn_time(key, ns);
        return;
    }
    let g = guard();
    if g.on && ns != 0 && ops.len() > 1 && ops.iter().any(|op| cost(op).1) {
        let estimate_ns = reservation(ops);
        if g.overran(estimate_ns, ns) {
            let mut newly = 0;
            for op in ops.iter().filter(|op| indirect(op)) {
                if let Some(key) = solo_key(op) {
                    newly += usize::from(make_heavy(key));
                }
            }
            let total = OVERRUNS.fetch_add(1, Ordering::Relaxed) + 1;
            if total <= 200 {
                tracing::warn!(gpu_ns = ns, estimate_ns, ops = ops.len(), newly_heavy = newly, total, what = %super::inflight::describe(ops),
                    "Metal: packed command buffer over its estimate; its indirect operations run alone from now on");
            }
        }
    }
    let Some((cost, _)) = ops.first().and_then(|op| profile(op)) else { return };
    // Do not attribute a mixed command buffer's time to a particular pipeline,
    // or learn from a GPU argument count that was only a reserved maximum.
    let units = ops.iter().try_fold(0u64, |sum, op| {
        if indirect(op) {
            return None;
        }
        let (key, n) = profile(op)?;
        std::ptr::eq(key, cost).then(|| sum.saturating_add(n))
    });
    if let Some(n) = units && ns != 0 { cost.store(ns.div_ceil(n), Ordering::Relaxed); }
}

/// Split a shared command buffer's measured `ns` over the candidate keys by
/// their current estimates, and feed each its share to the Solo table. The
/// shared time is not an operation's own: the share is a loose proportion, the
/// warm max takes the max, and the first-sighting alone gate still applies.
/// Heavy-marked operations are filtered by the caller.
fn feed_shared(ns: u64, candidates: &[(usize, u64)]) {
    let total: u64 = candidates.iter().map(|(_, est)| *est).fold(0u64, u64::saturating_add);
    if total == 0 {
        return;
    }
    for &(key, est) in candidates {
        let share = ns.saturating_mul(est) / total;
        if share != 0 {
            solo_learn_time(key, share);
        }
    }
}

/// A command buffer this segment's `ops` shared with others: if it holds a
/// learned indirect operation and ran far over the estimate of the whole
/// command buffer, every indirect operation in it runs alone from now on
/// (each segment's observer makes its own heavy); long ones are logged.
fn observe_shared(ops: &[Arc<MetalOp>], ns: u64, estimate_ns: u64) {
    super::count_watch::note_complete(ops, ns);
    if ns == 0 {
        return;
    }
    if ns >= LOG_NS {
        static LINES: AtomicU64 = AtomicU64::new(0);
        if LINES.fetch_add(1, Ordering::Relaxed) < 100 {
            tracing::warn!(gpu_ns = ns, estimate_ns, ops = ops.len(), what = %super::inflight::describe(ops),
                "Metal: long batched command buffer (these operations were in it)");
        }
    }
    let g = guard();
    if g.on && ops.iter().any(|op| timeline_cost(op).1) && g.overran(estimate_ns, ns) {
        let mut newly = 0;
        for op in ops.iter().filter(|op| indirect(op)) {
            if let Some(key) = solo_key(op) {
                newly += usize::from(make_heavy(key));
            }
        }
        let total = OVERRUNS.fetch_add(1, Ordering::Relaxed) + 1;
        if total <= 200 {
            tracing::warn!(gpu_ns = ns, estimate_ns, ops = ops.len(), newly_heavy = newly, total, what = %super::inflight::describe(ops),
                "Metal: batched command buffer over its estimate; its indirect operations run alone from now on");
        }
    }
    // Conservative shared-CB feed: split the measured GPU time over the
    // non-heavy indirect operations by their current estimates, so a packed
    // command buffer no longer leaves its indirect operations without any Solo
    // sample. The overrun heavy mark above still stands for marked entries.
    if solo_learn() {
        let candidates: Vec<(usize, u64)> = ops.iter().filter_map(|op| {
            if !indirect(op) { return None; }
            let key = solo_key(op)?;
            if solo_of(key).is_some_and(|s| s.heavy) { return None; }
            Some((key, timeline_cost(op).0))
        }).collect();
        feed_shared(ns, &candidates);
    }
}

/// GPU time against wall time, logged every 5 s: whether a slow stretch is
/// the GPU's work or time spent elsewhere (encoding, waiting, the title).
/// Wall time spent in `run_batch` (encoding, submitting, waiting).
pub(super) static RUN_NS: AtomicU64 = AtomicU64::new(0);

pub(super) fn gpu_busy(gpu_ns: u64, ops: &[Arc<MetalOp>]) {
    crate::backend::metal_pass_timing::note_buffer(gpu_ns, ops.iter().map(|op| (kind(op), pipe_name(op))));
    gpu_busy_as(gpu_ns, ops.len() as u64, ops.first().map(|op| kind(op)));
}

/// [`gpu_busy`] for a command buffer of `ops` operations whose first is of
/// kind `first` (the execution timeline's: `"timeline"`).
pub(super) fn gpu_busy_as(gpu_ns: u64, ops: u64, first: Option<&'static str>) {
    struct Busy { since: std::time::Instant, gpu_ns: u64, buffers: u64, ops: u64, top: HashMap<&'static str, u64> }
    static BUSY: std::sync::Mutex<Option<Busy>> = std::sync::Mutex::new(None);
    let mut guard = BUSY.lock().unwrap_or_else(|e| e.into_inner());
    let b = guard.get_or_insert_with(|| Busy { since: std::time::Instant::now(), gpu_ns: 0, buffers: 0, ops: 0, top: HashMap::new() });
    b.gpu_ns = b.gpu_ns.saturating_add(gpu_ns);
    b.buffers += 1;
    b.ops += ops;
    // A buffer's time by the kind of its first operation.
    if let Some(k) = first {
        *b.top.entry(k).or_insert(0) += gpu_ns;
    }
    let wall = b.since.elapsed();
    if wall >= std::time::Duration::from_secs(5) {
        let mut top: Vec<_> = b.top.iter().map(|(k, ns)| format!("{k}:{}ms", ns / 1_000_000)).collect();
        top.sort();
        tracing::info!(wall_ms = wall.as_millis() as u64, gpu_ms = b.gpu_ns / 1_000_000,
            busy_pct = (b.gpu_ns as f64 / wall.as_nanos().max(1) as f64 * 100.0) as u64,
            run_batch_ms = RUN_NS.swap(0, Ordering::Relaxed) / 1_000_000, buffers = b.buffers, ops = b.ops, by_first = %top.join(","), frame = crate::frame::current(),
            "Metal: GPU busy share");
        *guard = None;
    }
}

/// Indirect dispatches of programs with a group base are cut in segments
/// (`victory_metal::indirect::DispatchSegments`); `VICTORY_METAL_DISPATCH_SEGMENTS=0`
/// clamps them to the group budget as before.
pub(super) fn dispatch_segments_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_METAL_DISPATCH_SEGMENTS").as_deref() != Ok("0"))
}

/// An over-window operation runs alone. Replan after each completion so
/// observed costs can inform the next boundary.
/// A learned (packed) indirect operation lowers the budget to the guard's
/// `pack_ns` for the command buffer it joins ([`Guard`]).
pub(super) fn prefix(ops: &[Arc<MetalOp>], max_ops: usize) -> usize {
    fit_packed(ops.iter().take(max_ops).map(|op| cost(op)), guard().pack_ns)
}

pub(super) fn trace_ops(batch: u64, ops: &[Arc<MetalOp>]) {
    if !tracing::enabled!(tracing::Level::DEBUG) { return; }
    let frame = crate::frame::current();
    for (op_index, op) in ops.iter().enumerate() {
        let kind = match &**op {
            MetalOp::Dispatch(c) => {
                tracing::debug!(frame, batch, op_index, kind = "dispatch",
                    pipeline = %c.pso.name, groups = ?c.groups, threads = ?c.pso.threadgroup, "Metal: recorded operation");
                continue;
            }
            MetalOp::DispatchIndirect(c) => {
                tracing::debug!(frame, batch, op_index, kind = "dispatch indirect",
                    pipeline = %c.pso.name, threads = ?c.pso.threadgroup, max_records = c.max,
                    stride = c.stride, counted = c.count.is_some(), records_va = c.records_va,
                    count_va = ?c.count_va, "Metal: recorded operation");
                continue;
            }
            MetalOp::Draw(d) => {
                let (kind, groups, count, instances, max_records) = match &d.kind {
                    DrawKind::Vertices { count, instances, .. } => ("draw", None, Some(u64::from(*count)), Some(*instances), None),
                    DrawKind::Indexed { count, instances, .. } => ("draw indexed", None, Some(u64::from(*count)), Some(*instances), None),
                    DrawKind::Generated { indices, instances, .. } => ("draw generated", None, Some(indices.len() as u64), Some(*instances), None),
                    DrawKind::Mesh { groups } => ("draw mesh", Some(*groups), None, None, None),
                    DrawKind::Geometry { draw, .. } => ("draw geometry", Some(draw.groups),
                        Some(u64::from(u32::from_le_bytes(draw.args[..4].try_into().unwrap()))),
                        Some(u32::from_le_bytes(draw.args[4..8].try_into().unwrap())), None),
                    DrawKind::Indirect { max, .. } => ("draw indirect", None, None, None, Some(*max)),
                };
                tracing::debug!(frame, batch, op_index, kind, pipeline = %d.pso.name,
                    ?groups, ?count, ?instances, ?max_records, width = d.targets.width, height = d.targets.height,
                    layers = 1, samples = d.targets.samples, "Metal: recorded operation");
                continue;
            }
            MetalOp::Clear(_) => "clear",
            MetalOp::Copy(_) => "texture copy",
            MetalOp::FloatRowReadback { .. } => "readback",
            MetalOp::BufferCopy { .. } => "CPU buffer copy",
            MetalOp::Resolve(_) => "resolve",
            MetalOp::Ambient(_) => "ambient",
        };
        tracing::debug!(frame, batch, op_index, kind, "Metal: recorded operation");
    }
}

#[cfg(test)]
fn fit(costs: impl Iterator<Item = u64>) -> usize {
    fit_packed(costs.map(|c| (c, false)), WINDOW_NS)
}

/// How many of `costs` (estimate, packed) one command buffer takes: at
/// least one; then while the estimates fit the window, or `pack_ns` once a
/// packed operation is among them.
fn fit_packed(costs: impl Iterator<Item = (u64, bool)>, pack_ns: u64) -> usize {
    let mut used = 0u64;
    let mut budget = WINDOW_NS;
    costs.enumerate().take_while(|&(i, (cost, packed))| {
        used = used.saturating_add(cost);
        if packed {
            budget = budget.min(pack_ns);
        }
        i == 0 || used <= budget
    }).count()
}

pub(super) fn trace_indirect(pipeline: &str) -> bool {
    static FILTER: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    FILTER.get_or_init(|| std::env::var("VICTORY_METAL_TRACE_INDIRECT").unwrap_or_default()
        .split(',').map(str::trim).filter(|p| !p.is_empty()).map(str::to_owned).collect())
        .iter().any(|id| pipeline.contains(id))
}

pub(super) fn trace_indirect_writer(pipeline: &str) -> bool {
    static FILTER: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    FILTER.get_or_init(|| std::env::var("VICTORY_METAL_TRACE_INDIRECT_WRITER").ok().filter(|s| !s.is_empty()))
        .as_ref().is_some_and(|s| pipeline.contains(s))
}

pub(super) fn a1f6_count_offsets(root: u32, view_bytes: u64) -> Option<[u64; 2]> {
    let offsets = [4, 0x374].map(|n| u64::from(root.wrapping_add(n)));
    offsets.iter().all(|&n| n % 4 == 0 && n + 4 <= view_bytes).then_some(offsets)
}

#[test]
fn a1f6_loop_count_offsets_match_scalar_loads() {
    assert_eq!(a1f6_count_offsets(0x400, 0x778), Some([0x404, 0x774]));
    assert_eq!(a1f6_count_offsets(0x400, 0x777), None);
    assert_eq!(a1f6_count_offsets(1, 0x800), None);
    assert_eq!(a1f6_count_offsets(u32::MAX - 3, 0x374), Some([0, 0x370]));
}

pub(super) fn snapshot_words<const N: usize>(
    device: &victory_metal::Device,
    queue: &victory_metal::Queue,
    sources: &[(&victory_metal::Buffer, u64)],
) -> victory_metal::Result<Vec<[u32; N]>> {
    let record = N * 4;
    let size = sources.len() * record;
    let (dst, mapped) = device.shared_buffer_mapped(&vec![0; size])?;
    let cb = queue.command_buffer()?;
    let mut blit = cb.blit_encoder()?;
    for (i, &(src, offset)) in sources.iter().enumerate() {
        if offset % 4 != 0 || offset.checked_add(record as u64).is_none_or(|end| end > src.len) {
            return Err(victory_metal::Error("invalid indirect snapshot window".into()));
        }
        blit.copy_buffer(src, offset, &dst, (i * record) as u64, record as u64);
    }
    blit.finish();
    super::submit_checked(&cb, &[], true, "indirect writer snapshot")?;
    // SAFETY: the buffer is still owned here and submit_checked waited successfully.
    let bytes = unsafe { std::slice::from_raw_parts(mapped, size) };
    Ok(bytes.chunks_exact(record).map(|record| {
        std::array::from_fn(|i| u32::from_le_bytes(record[i * 4..i * 4 + 4].try_into().unwrap()))
    }).collect())
}

#[test]
fn snapshot_indirect_arguments_reads_gpu_writes() {
    victory_metal::require_metal!();
    use victory_metal::{Compute, Device, Pool};
    let _pool = Pool::new();
    let device = Device::first().unwrap();
    let queue = device.new_queue(1).unwrap();
    let buffer = device.shared_buffer(&[0; 16]).unwrap();
    let sources = [(&buffer, 4)];
    assert_eq!(snapshot_words::<3>(&device, &queue, &sources).unwrap(), [[0; 3]]);
    let pipeline = device.compute_pipeline_msl(
        "#include <metal_stdlib>\nkernel void write_args(device uint *p [[buffer(0)]]) { p[1]=2; p[2]=1; p[3]=1; }",
        "write_args",
    ).unwrap();
    let cb = queue.command_buffer().unwrap();
    cb.compute(&[
        Compute::Pipeline { pipeline: &pipeline, threads_per_group: [1, 1, 1] },
        Compute::Buffer { buffer: &buffer, offset: 0, index: 0 },
        Compute::Dispatch { groups: [1, 1, 1] },
    ]).unwrap();
    super::submit_checked(&cb, &[], true, "synthetic argument producer").unwrap();
    assert_eq!(snapshot_words::<3>(&device, &queue, &sources).unwrap(), [[2, 1, 1]]);
    assert_eq!(snapshot_words::<1>(&device, &queue, &[(&buffer, 4), (&buffer, 12)]).unwrap(), [[2], [1]]);
}

pub(super) fn report(cb: &victory_metal::CommandBuffer, counter: Option<victory_metal::indirect::ClampCounter>,
    batch: u64, traces: &mut Vec<(usize, String, victory_metal::indirect::IndirectTrace)>, ops: &[Arc<MetalOp>]) {
    if let Some(counter) = counter {
        use victory_metal::sys;
        // SAFETY: the buffer is owned; never read GPU output after an error or non-commit.
        if unsafe { sys::MTLCommandBuffer_status(cb.handle()) } != sys::WMTCommandBufferStatus::WMTCommandBufferStatusCompleted {
            tracing::warn!("Metal: no completed indirect clamp count for failed buffer");
            traces.clear();
            return;
        }
        let records = unsafe { counter.completed_count() };
        if records != 0 {
            static CLAMPED: AtomicU64 = AtomicU64::new(0);
            let total = CLAMPED.fetch_add(u64::from(records), Ordering::Relaxed) + u64::from(records);
            // Which indirect work the clamp cut (the counter is per buffer):
            // its pipelines, by kind, for the first lines.
            static LINES: AtomicU64 = AtomicU64::new(0);
            let pipelines = if LINES.fetch_add(1, Ordering::Relaxed) < 400 {
                let mut names: Vec<String> = ops.iter().filter_map(|op| match &**op {
                    MetalOp::DispatchIndirect(c) => Some(format!("dispatch:{}:max{}", c.pso.name, c.max)),
                    MetalOp::Draw(d) => match &d.kind {
                        DrawKind::Indirect { max, .. } => Some(format!("{}:{}:max{max}",
                            if d.pso.geometry.is_some() { "rects" } else if d.pso.mesh { "mesh" } else { "draw" }, d.pso.name)),
                        _ => None,
                    },
                    _ => None,
                }).collect();
                names.sort();
                names.dedup();
                names.join(",")
            } else {
                String::new()
            };
            tracing::warn!(records, total, pipelines, "Metal: indirect arguments clamped; not a correctness sample");
            // A clamped stage of the ray-tracing structure builder ran in
            // part: the stages after it would build from what it never
            // wrote. The builder stops (what is already recorded still runs).
            // shortcut: the counter is per buffer, so any clamp in a buffer
            // with a builder dispatch counts as the builder's.
            if ops.iter().any(|op| matches!(&**op, MetalOp::DispatchIndirect(c) if crate::pipeline::is_builder_name(&c.pso.name))) {
                crate::pipeline::builder_off("its indirect dispatch was clamped (VICTORY_METAL_INDIRECT_GROUPS)");
            }
        }
        for (op_index, pipeline, trace) in traces.drain(..) {
            // SAFETY: the owning command buffer completed successfully above.
            for (record, args) in unsafe { trace.completed_records() }.enumerate() {
                // Records the clamp changed, at info (`VICTORY_METAL_TRACE_INDIRECT`
                // picks the pipelines); the rest at debug.
                static CHANGED: AtomicU64 = AtomicU64::new(0);
                if args.active && args.before != args.after && CHANGED.fetch_add(1, Ordering::Relaxed) < 4000 {
                    tracing::info!(batch, op_index, %pipeline, record, raw_count = args.raw_count,
                        before = ?args.before, after = ?args.after, "Metal: indirect record clamped");
                } else {
                    tracing::debug!(batch, op_index, %pipeline, record, raw_count = args.raw_count, active = args.active,
                        before = ?args.before, after = ?args.after, "Metal: indirect trace record");
                }
            }
        }
    }
}

#[test]
fn an_operation_seen_alone_is_estimated_from_its_longest_time() {
    // A key no operation kind or pipeline address uses.
    const KEY: usize = 99;
    assert_eq!(solo_estimate_of(KEY), WINDOW_NS);
    solo_learn_time(KEY, 30_000);
    solo_learn_time(KEY, 20_000);
    // Twice the longest, at least 100 us: many such operations share a window.
    assert_eq!(solo_estimate_of(KEY), 100_000);
    solo_learn_time(KEY, 1_000_000);
    assert_eq!(solo_estimate_of(KEY), 2_000_000);
    assert_eq!(fit(std::iter::repeat_n(solo_estimate_of(KEY), 40)), 25);
}

#[test]
fn budget_prefix_never_rejects_oversized_first_operation() {
    assert_eq!(fit(std::iter::empty()), 0);
    assert_eq!(fit([u64::MAX, 1].into_iter()), 1);
    assert_eq!(fit([WINDOW_NS / 2, WINDOW_NS / 2, 1].into_iter()), 2);
    assert_eq!(fit([1, WINDOW_NS + 1].into_iter()), 1);
}

#[cfg(test)]
pub(crate) use crate::backend::metal_phase::profile;

#[test]
fn pack_guard_switches_parse_with_bounds() {
    let env = |pairs: &'static [(&'static str, &'static str)]| move |k: &str| pairs.iter().find(|(n, _)| *n == k).map(|(_, v)| v.to_string());
    assert_eq!(Guard::parse(env(&[])), Guard::DEFAULT);
    const { assert!(Guard::DEFAULT.on) };
    assert!(!Guard::parse(env(&[("VICTORY_METAL_PACK_GUARD", "0")])).on);
    assert!(Guard::parse(env(&[("VICTORY_METAL_PACK_GUARD", "1")])).on);
    let g = Guard::parse(env(&[("VICTORY_METAL_PACK_MS", "999"), ("VICTORY_METAL_PACK_HEAVY_US", "5")]));
    assert_eq!((g.pack_ns, g.heavy_ns), (WINDOW_NS, 100_000));
    let g = Guard::parse(env(&[("VICTORY_METAL_PACK_MS", "0"), ("VICTORY_METAL_PACK_HEAVY_US", "junk")]));
    assert_eq!((g.pack_ns, g.heavy_ns), (1_000_000, Guard::DEFAULT.heavy_ns));
    // The packed budget stays far under the fuse (250 ms) and the window.
    const { assert!(Guard::DEFAULT.pack_ns * 30 < 250_000_000 && Guard::DEFAULT.pack_ns < WINDOW_NS) };
}

#[test]
fn guarded_indirect_estimates_and_heavy_operations() {
    let g = Guard::DEFAULT;
    let solo = |max_ns| Solo { max_ns, warm_max_ns: max_ns, samples: 2, heavy: false };
    // Four times the longest solo time, at least 200 us.
    assert_eq!(g.estimate(solo(30_000), true), 200_000);
    assert_eq!(g.estimate(solo(300_000), true), 1_200_000);
    // Seen alone at 2 ms or more: heavy, alone (the whole window).
    assert_eq!(g.estimate(solo(1_999_999), true), 7_999_996);
    assert_eq!(g.estimate(solo(2_000_000), true), WINDOW_NS);
    assert_eq!(g.estimate(Solo { heavy: true, ..solo(10_000) }, true), WINDOW_NS);
    // Fixed-cost kinds keep twice the longest, at least 100 us, and no heavy rule.
    assert_eq!(g.estimate(solo(30_000), false), 100_000);
    assert_eq!(g.estimate(solo(5_000_000), false), 10_000_000);
    // Guard off: as before.
    let off = Guard { on: false, ..g };
    assert_eq!(off.estimate(solo(30_000), true), 100_000);
    assert_eq!(off.estimate(solo(5_000_000), true), 10_000_000);
    assert_eq!(off.estimate(Solo { heavy: true, ..solo(10_000) }, true), WINDOW_NS);
    // Learned keys and heavy marks.
    const KEY: usize = 0x5_0000_0000_0008;
    assert_eq!(solo_estimate_with(KEY, true, g), WINDOW_NS, "unseen: alone");
    // The first time (one-time costs) is not learned from: alone until seen twice.
    solo_learn_time(KEY, 6_300_000);
    assert_eq!(solo_estimate_with(KEY, true, g), WINDOW_NS, "seen once");
    assert_eq!(solo_estimate_with(KEY, false, g), 12_600_000, "unguarded kinds learn from the first");
    solo_learn_time(KEY, 50_000);
    assert_eq!(solo_estimate_with(KEY, true, g), 200_000);
    assert!(make_heavy(KEY));
    assert!(!make_heavy(KEY), "already heavy");
    assert_eq!(solo_estimate_with(KEY, true, g), WINDOW_NS);
    // A healthy solo revisits the heavy mark: it sheds heavy, retaining the
    // learned warm cost instead of a second cold-start window.
    solo_learn_time(KEY, 10_000);
    assert_eq!(solo_estimate_with(KEY, true, g), 200_000, "revoked: retained warm cost");
    solo_learn_time(KEY, 20_000);
    assert_eq!(solo_estimate_with(KEY, true, g), 200_000, "healthy sighting holds the warm cost");
    // A solo back over the heavy threshold keeps the mark.
    make_heavy(KEY);
    solo_learn_time(KEY, 3_000_000);
    assert_eq!(solo_estimate_with(KEY, true, g), WINDOW_NS, "heavy solo keeps the mark");
}

#[test]
fn overrun_needs_twice_the_estimate_and_two_ms() {
    let g = Guard::DEFAULT;
    assert!(!g.overran(1_000_000, 1_900_000), "under the 2 ms floor");
    assert!(g.overran(1_000_000, 2_100_000));
    assert!(!g.overran(5_000_000, 9_000_000));
    assert!(g.overran(5_000_000, 10_000_001));
    assert!(g.overran(200_000, 491_512_250), "the 11-29 fuse would have overrun");
}

#[test]
fn records_buckets_by_doubling() {
    let b: Vec<usize> = [0u32, 1, 2, 3, 4, 63, 64, 255, 256, u32::MAX].iter().map(|&m| records_bucket(m)).collect();
    assert_eq!(b, [0, 0, 1, 1, 2, 5, 6, 7, 7, 7]);
}

/// The packing rules over random cost sequences, cut the way command
/// buffers are cut (`fit_packed` from each boundary): every op lands in
/// exactly one chunk, in order; a chunk of more than one op that holds a
/// packed op is within the packed budget, any other within the window; a
/// heavy op (window estimate) is alone.
#[test]
fn packed_chunks_keep_order_and_bound_estimates() {
    let pack = Guard::DEFAULT.pack_ns;
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for _ in 0..200 {
        let n = 1 + (next() % 300) as usize;
        // (id, estimate, packed): packed 200 us - 8 ms; heavy (window);
        // per-unit ops 0.1 - 30 ms; fixed kinds 0.1 - 2 ms.
        let ops: Vec<(usize, u64, bool)> = (0..n)
            .map(|id| match next() % 10 {
                0..=4 => (id, 200_000 + next() % 7_800_000, true),
                5 => (id, WINDOW_NS, false),
                6 | 7 => (id, 100_000 + next() % 29_900_000, false),
                _ => (id, 100_000 + next() % 1_900_000, false),
            })
            .collect();
        let mut chunks: Vec<&[(usize, u64, bool)]> = Vec::new();
        let mut i = 0;
        while i < ops.len() {
            let k = fit_packed(ops[i..].iter().map(|&(_, c, p)| (c, p)), pack);
            assert!(k >= 1);
            chunks.push(&ops[i..i + k]);
            i += k;
        }
        let ids: Vec<usize> = chunks.iter().flat_map(|c| c.iter().map(|o| o.0)).collect();
        assert_eq!(ids, (0..n).collect::<Vec<_>>(), "nothing dropped or reordered");
        for c in &chunks {
            let sum: u64 = c.iter().map(|o| o.1).sum();
            if c.len() > 1 {
                let budget = if c.iter().any(|o| o.2) { pack } else { WINDOW_NS };
                assert!(sum <= budget, "chunk of {} ops: {sum} ns over {budget}", c.len());
                assert!(c.iter().all(|o| o.1 < WINDOW_NS), "a heavy op shares a command buffer");
            }
        }
    }
    // Small packed ops share up to the packed budget; unpacked ones the window.
    assert_eq!(fit_packed(std::iter::repeat_n((200_000, true), 100), pack), 40);
    assert_eq!(fit_packed(std::iter::repeat_n((200_000, false), 300), pack), 250);
    // 30 ms of draws, then a packed op: cut before it.
    assert_eq!(fit_packed([(30_000_000, false), (200_000, true)].into_iter(), pack), 1);
}

/// Defect 甲 (underestimate): a per-group cost learned from healthy small solo
/// samples must not be linearly extrapolated to thousands of groups below the
/// longest whole solo time seen for that pipeline.
#[test]
fn direct_dispatch_floored_by_longest_solo_time() {
    // Two pipelines with a healthy per-group cost of 1 ns/group.
    let a = AtomicU64::new(1);
    let b = AtomicU64::new(1);
    // Earlier solo whole-buffer times: A ~21 µs; B (CollectTriangles class) up
    // to 21.282 ms on 1–11 groups.
    direct_solo_learn_test(&a, 21_000);
    direct_solo_learn_test(&b, 21_282_000);
    // A at 4608 groups: linear extrapolation is 4608 ns, but the solo floor
    // (21 µs) holds the estimate up.
    let a_ns = direct_timeline_ns_test(&a, 4608);
    assert!(a_ns >= 21_000, "A estimate {a_ns} ns below its solo floor");
    // B at 32 groups: linear is 32 ns; the 21.282 ms solo floor dominates.
    let b_ns = direct_timeline_ns_test(&b, 32);
    assert_eq!(b_ns, 21_282_000);
    // An unlearned cell still takes the whole window bootstrap.
    let fresh = AtomicU64::new(0);
    assert_eq!(direct_timeline_ns_test(&fresh, 4608), WINDOW_NS);
}

#[test]
fn over_fuse_mixed_direct_dispatches_wait_for_a_solo_sample() {
    static CELL: AtomicU64 = AtomicU64::new(1);
    let fuse = 250_000_000;
    assert!(!needs_direct_solo(fuse, fuse, 1, 2));
    assert!(!needs_direct_solo(fuse + 1, 0, 1, 2));
    assert!(!needs_direct_solo(fuse + 1, fuse, 1, 1));
    assert!(needs_direct_solo(fuse + 1, fuse, 1, 2));
    assert!(needs_direct_solo(fuse + 1, fuse, 2, 1));

    learn_direct_solo(&CELL, 30_000);
    {
        let mut map = DIRECT_SOLO_MAX_NS.lock().unwrap();
        map.as_mut().unwrap().get_mut(&(std::ptr::from_ref(&CELL) as usize)).unwrap().suspect = true;
    }
    let isolated = direct_timeline_ns(&CELL, 1);
    assert_eq!(isolated, WINDOW_NS);
    assert_eq!(fit_packed([(isolated, false), (20_000, false)].into_iter(), Guard::DEFAULT.pack_ns), 1);
    learn_direct_solo(&CELL, 3_000_000);
    assert_eq!(direct_timeline_ns(&CELL, 1), 3_000_000);
}

/// The m41 runaway chunk (seq=49066) replayed at the cost-model level:
/// 18× A @4608, 12× B @32, 4 small dispatches. The fixed estimate must stay
/// in the hundreds-of-ms band instead of collapsing to the 12 ms linear sum.
#[test]
fn runaway_chunk_estimate_stays_in_hundreds_of_ms() {
    let a = AtomicU64::new(1);
    let b = AtomicU64::new(1);
    direct_solo_learn_test(&a, 21_000);
    direct_solo_learn_test(&b, 21_282_000);
    let mut total = 0u64;
    for _ in 0..18 { total += direct_timeline_ns_test(&a, 4608); }
    for _ in 0..12 { total += direct_timeline_ns_test(&b, 32); }
    for _ in 0..4 { total += direct_timeline_ns_test(&a, 1); }
    println!("runaway chunk estimate: {:.3} ms", total as f64 / 1e6);
    // Every B op keeps its 21.282 ms solo floor.
    assert!(total >= 12 * 21_282_000, "B solo floor not applied");
    // Not the 12 ms linear collapse anymore: at least 100 ms.
    assert!(total >= 100_000_000, "estimate still collapsed to milliseconds");
    // Still within 6× the 707.967 ms GPU time.
    assert!(total <= 6 * 707_967_000, "estimate over 6× GPU");
}

/// Defect 乙 (overestimate): a heavy mark sheds on a later healthy solo, but
/// re-learns from scratch; a relapsing solo back over the threshold re-locks.
#[test]
fn heavy_mark_revokes_on_healthy_solo_and_relocks_on_relapse() {
    const KEY: usize = 0x7_0000_0000_0001;
    let g = Guard::DEFAULT;
    assert_eq!(solo_estimate_with(KEY, true, g), WINDOW_NS, "unseen: alone");
    solo_learn_time(KEY, 500_000); // first sighting
    solo_learn_time(KEY, 400_000); // second: healthy, packable
    assert_eq!(solo_estimate_with(KEY, true, g), 1_600_000); // 400 µs × 4 (first sighting kept out of warm_max)
    make_heavy(KEY);
    assert_eq!(solo_estimate_with(KEY, true, g), WINDOW_NS, "heavy: alone");
    // Healthy solo later: mark sheds; the prior 400 µs warm cost is retained.
    solo_learn_time(KEY, 300_000);
    assert_eq!(solo_estimate_with(KEY, true, g), 1_600_000, "revoked: retained 400 µs warm cost");
    solo_learn_time(KEY, 350_000);
    assert_eq!(solo_estimate_with(KEY, true, g), 1_600_000, "healthy sighting holds the warm cost");
    // Relapse: a heavy solo keeps / remakes the mark.
    make_heavy(KEY);
    solo_learn_time(KEY, 3_000_000);
    assert_eq!(solo_estimate_with(KEY, true, g), WINDOW_NS, "heavy solo relocks");
}

/// Shared-CB feed (P1): the measured GPU time is split over candidates by
/// their current estimates; the first sighting keeps out of the warm max as
/// usual, the second enters it.
#[test]
fn shared_feed_splits_time_by_estimate() {
    const A: usize = 0xA_0000_0000_0001;
    const B: usize = 0xA_0000_0000_0002;
    // Estimates 300 µs and 100 µs: a 10 ms shared buffer splits 7.5 / 2.5 ms.
    feed_shared(10_000_000, &[(A, 300_000), (B, 100_000)]);
    let a = solo_of(A).unwrap();
    let b = solo_of(B).unwrap();
    assert_eq!(a.max_ns, 7_500_000);
    assert_eq!(b.max_ns, 2_500_000);
    // Second sighting: the share enters the warm max.
    feed_shared(10_000_000, &[(A, 300_000), (B, 100_000)]);
    let a = solo_of(A).unwrap();
    let b = solo_of(B).unwrap();
    assert_eq!(a.warm_max_ns, 7_500_000);
    assert_eq!(b.warm_max_ns, 2_500_000);
    assert_eq!(a.samples, 2);
    assert_eq!(b.samples, 2);
}

/// A batch whose estimates sum to zero feeds nothing (no division into a
/// record).
#[test]
fn shared_feed_zero_total_feeds_nothing() {
    const C: usize = 0xA_0000_0000_0003;
    feed_shared(10_000_000, &[(C, 0)]);
    assert!(solo_of(C).is_none());
}
