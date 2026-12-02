//! Stage 4 start: a submission's compute ops as execution-timeline segments
//! (`victory_metal::exec`), instead of [`super::MetalBackend::run`].
//!
//! * Direct dispatches: runs of them become [`Work::Compute`] segments, cut
//!   at the estimate window (`work::prefix`); the timeline batches segments
//!   into command buffers (`exec::Encoder::gather`). Inside a segment the
//!   dispatches share one concurrent encoder, with a barrier only before a
//!   dispatch recorded after a title barrier (or anything that orders like
//!   one: [`super::MetalCmd::after_barrier`]). `VICTORY_METAL_SERIAL=1` puts
//!   one before every dispatch, as the old path does.
//! * Root one-view tables go in the timeline's ring (given back when the
//!   command buffer completed), their addresses into the top-level bytes.
//! * Indirect dispatches: a [`Work::Encode`] segment each, through
//!   `IndirectTranslator::encode_bounded` (GPU clamp, counted as before).
//! * Each segment's measured GPU time trains the same per-pipeline estimates
//!   as the old path (`work::observe`).
//!
//! The record side is unchanged: the ops still come from `draw.rs`'s
//! `metal_stage`, which still syncs the Metal heaps from the D3D12-era
//! descriptor mirror and bounds root views by the shadow copies
//! (`crate::draw::metal_prep` counts those calls).
//!
//! [`plan`] cuts one submission part into runs by how each op can run:
//! dispatches straight into timeline compute command buffers, draws /
//! clears / copies / resolves through `run_batch`'s encoding
//! ([`general_segments`]), and only what the CPU must see finished (buffer
//! copies, read-backs, the ambient stand-in, traced dispatches) through the
//! old synchronous `MetalBackend::run`. V0 (runs v0-r3/r4) logged
//! `timeline_dispatches=0`: the title's compute is recorded into the same
//! submissions as its draws, and every compute part also carried texture
//! checks, so no part was ever "compute only" and every dispatch went
//! through `run_batch`.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

static EXTERNAL_PHASE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
thread_local! {
    static EXTERNAL_ACTIVE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(super) fn external_phase_set(phase: u8) {
    EXTERNAL_PHASE.store(phase, Ordering::Relaxed);
}

pub(crate) fn external_phase_detail(phase: u8) {
    if EXTERNAL_ACTIVE.get() {
        external_phase_set(phase);
    }
}

pub(crate) fn external_phase_name() -> &'static str {
    match EXTERNAL_PHASE.load(Ordering::Relaxed) {
        1 => "pre-callback",
        2 => "reserve ring",
        3 => "external entry",
        4 => "inspect chunks",
        5 => "prewire",
        6 => "retire mirrors",
        7 => "drain remaps",
        8 => "sync slots",
        9 => "flush uploads",
        10 => "commit residency",
        11 => "lock backend ring",
        12 => "prepare operations",
        20 => "encode dispatch",
        21 => "encode draw",
        22 => "encode other operation",
        23 => "finish external result",
        30 => "slots: independent prep",
        31 => "slots: collect dirty",
        32 => "slots: select heaps",
        33 => "slots: sync heap",
        34 => "slots: resolve descriptors",
        35 => "slots: flush uploads",
        36 => "slots: ensure heap",
        37 => "slots: write heap",
        40 => "prep: apply remaps",
        41 => "prep: collect pending",
        42 => "prep: resolve descriptors",
        43 => "prep: commit descriptors",
        44 => "prep: get descriptor handle",
        45 => "prep: resolve descriptor",
        46 => "prep: read descriptor words",
        47 => "view: decode descriptor",
        48 => "view: resolve sampler",
        49 => "view: resolve texture",
        50 => "view: resolve placed texture",
        51 => "view: resolve buffer",
        52 => "view: resolve typed buffer",
        53 => "prep: descriptor dependency",
        54 => "placed: lock resource table",
        55 => "placed: inspect resource table",
        56 => "placed: create resource",
        57 => "placed: resource bookkeeping",
        58 => "placed: texture entry",
        60 => "texture entry: refill partial",
        61 => "texture entry: view cache lookup",
        62 => "texture entry: view allocation gate",
        63 => "texture entry: texture lookup",
        64 => "texture entry: texture allocation gate",
        65 => "texture entry: make texture",
        66 => "texture entry: texture refill",
        67 => "texture entry: texture bind",
        68 => "texture entry: make view",
        70 => "make texture: source memory",
        71 => "make texture: alias lookup",
        72 => "make texture: allocate Metal texture",
        73 => "make texture: residency",
        74 => "make texture: allocation bookkeeping",
        75 => "make texture: fill",
        76 => "make texture: fill bookkeeping",
        77 => "alias: find writer",
        78 => "alias: get writer texture",
        79 => "alias: create view",
        80 => "fill: calculate layout",
        81 => "fill: initial mapping read gate",
        82 => "fill: committed extent",
        83 => "fill: small snapshot read gate",
        84 => "fill: copy small snapshot",
        85 => "fill: pending uploads lock",
        86 => "fill: flush upload arena",
        87 => "fill: CPU detile",
        88 => "fill: large snapshot read gate",
        89 => "fill: submit large upload",
        90 => "fill: record snapshot",
        _ => "inactive",
    }
}

use victory_metal::exec::{ComputeItem, Config, Dispatch, Encoding, Observe, Segment, Work};
use victory_metal::indirect::{ClampCounter, DispatchSegments, IndirectKind, IndirectSource, IndirectTranslator};
use victory_metal::ir::DescriptorEntry;
use victory_metal::{Compute, Error, msc};

use super::{MetalCmd, MetalOp, work};

/// Ops encoded through here: direct dispatches, indirect dispatches,
/// segments made.
/// (and extra parts of indirect dispatches split at `RECORD_LIMIT`).
pub(crate) static ENCODED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Moves Metal ops (and Metal objects without `Send`) to the encoder and
/// completion threads; each is used by one thread at a time.
struct Sendable<T>(T);
// SAFETY: see above.
unsafe impl<T> Send for Sendable<T> {}
unsafe impl<T> Sync for Sendable<T> {}

/// Whether every op is a compute dispatch this path encodes (diagnostic
/// tracing that needs the old path's snapshots keeps it there).
pub(crate) fn compute_only(ops: &[Arc<MetalOp>]) -> bool {
    !ops.is_empty()
        && !super::super::metal_draw::trace_scene()
        && ops.iter().all(|o| match &**o {
            MetalOp::Dispatch(c) => c.loop_counts.is_none() && !work::trace_indirect_writer(&c.pso.name),
            MetalOp::DispatchIndirect(c) => !work::trace_indirect(&c.pso.name),
            _ => false,
        })
}

fn entry_bytes(e: &DescriptorEntry) -> Vec<u8> {
    [e.gpu_va, e.texture_view_id, e.metadata].iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn item(c: &MetalCmd) -> Dispatch {
    let mut buffers = Vec::new();
    if let Some(b) = &c.heap {
        buffers.push((b.clone(), 0, msc::DESCRIPTOR_HEAP_BIND_POINT));
    }
    if let Some(b) = &c.sampler_heap {
        buffers.push((b.clone(), 0, msc::SAMPLER_HEAP_BIND_POINT));
    }
    Dispatch {
        pipeline: c.pso.pso.clone(),
        threads_per_group: c.pso.threadgroup,
        groups: c.groups,
        buffers,
        bytes: (!c.top.is_empty()).then(|| (c.top.clone(), msc::ARGUMENT_BUFFER_BIND_POINT)),
        ring: None,
        patches: c.tables.iter().map(|(at, e)| (*at, entry_bytes(e))).collect(),
        reads: Vec::new(),
        writes: Vec::new(),
    }
}

/// `top` with its one-view tables put in the ring and their addresses
/// written in (as the old path's ring does).
fn patched_top(e: &mut Encoding<'_>, top: &[u8], tables: &[(u32, DescriptorEntry)]) -> victory_metal::Result<Vec<u8>> {
    let mut top = top.to_vec();
    if tables.is_empty() {
        return Ok(top);
    }
    let data: Vec<u8> = tables.iter().flat_map(|(_, en)| entry_bytes(en)).collect();
    let base = e.ring.buffer.gpu_address + e.ring.put(&data).ok_or_else(|| Error("ring slice too small for tables".into()))?;
    for (k, (at, _)) in tables.iter().enumerate() {
        let at = *at as usize;
        if at + 8 <= top.len() {
            top[at..at + 8].copy_from_slice(&(base + 24 * k as u64).to_le_bytes());
        }
    }
    Ok(top)
}

/// A safety stop's description of `ops` ([`Segment::describe`]).
fn describe(ops: &[Arc<MetalOp>], extra: String) -> victory_metal::exec::Describe {
    let ops = Sendable(ops.to_vec());
    Arc::new(move || {
        let ops = &ops;
        format!("{}{extra}", describe_ops(&ops.0))
    })
}

/// What `ops` are: kinds and programs by count (the 8 most frequent), with
/// direct dispatches' groups and indirect dispatches' records.
pub(crate) fn describe_ops(ops: &[Arc<MetalOp>]) -> String {
    let mut by: std::collections::HashMap<String, (u32, u64)> = std::collections::HashMap::new();
    for op in ops {
        let (key, n) = match &**op {
            MetalOp::Dispatch(c) => (format!("dispatch {}", c.pso.name), c.groups.iter().product::<u64>()),
            MetalOp::DispatchIndirect(c) => (format!("indirect {}", c.pso.name), u64::from(c.max)),
            MetalOp::Draw(d) => (format!("draw {}", d.pso.name), 0),
            MetalOp::Clear(_) => ("clear".into(), 0),
            MetalOp::Copy(_) => ("texture copy".into(), 0),
            MetalOp::FloatRowReadback { .. } => ("readback".into(), 0),
            MetalOp::BufferCopy { .. } => ("buffer copy".into(), 0),
            MetalOp::Resolve(_) => ("resolve".into(), 0),
            MetalOp::Ambient(_) => ("ambient".into(), 0),
        };
        let e = by.entry(key).or_default();
        e.0 += 1;
        e.1 = e.1.saturating_add(n);
    }
    let mut kinds: Vec<(String, (u32, u64))> = by.into_iter().collect();
    kinds.sort_by(|a, b| b.1.0.cmp(&a.1.0).then_with(|| a.0.cmp(&b.0)));
    let parts: Vec<String> = kinds
        .iter()
        .take(8)
        .map(|(k, (c, n))| match (*n, k.starts_with("indirect")) {
            (0, _) => format!("{c}x {k}"),
            (n, true) => format!("{c}x {k} ({n} records)"),
            (n, false) => format!("{c}x {k} ({n} groups)"),
        })
        .collect();
    let more = if kinds.len() > 8 { format!(", +{} more kinds", kinds.len() - 8) } else { String::new() };
    format!("{} ops: {}{more}", ops.len(), parts.join(", "))
}

/// Plan-side per-segment diagnostic (gated by `VICTORY_METAL_CB_TRACE`, same
/// switch as the completion CBTRACE line): names segments that carry a heavy
/// group total or a long op run, so the next validation局 can tell whether a
/// mixed chunk was split in the plan or joined back in the gather layer.
/// No behaviour change; only logged when the trace switch is on.
fn plan_trace(label: &str, groups: u64, ops: &[Arc<MetalOp>]) {
    static ON: OnceLock<bool> = OnceLock::new();
    let on = *ON.get_or_init(|| std::env::var("VICTORY_METAL_CB_TRACE").as_deref() == Ok("1"));
    if !on {
        return;
    }
    let cap = Config::default().max_groups_per_cb;
    if groups < cap / 2 && ops.len() < 16 {
        return;
    }
    eprintln!(
        "PLANTRACE label={label} groups={groups} ops={} what={}",
        ops.len(),
        describe_ops(ops)
    );
}

fn observer(ops: Vec<Arc<MetalOp>>) -> Observe {
    let ops = Sendable(ops);
    Box::new(move |seen| {
        let ops = ops;
        work::observe(&ops.0, seen);
        // What its shaders counted (half-wave sync timeouts, loop budget
        // cuts with the loop's header), named by its ops: before, only the
        // old path's command buffers read the counters, so a timeline
        // dispatch's showed up under whichever came next (2026-11-30: the
        // CS_CollectTriangles_Meshlets runaways were never attributed). With
        // two queues completing at once, a count may land on the other
        // queue's segment.
        crate::backend::metal::diag::report("timeline", 0, || describe_ops(&ops.0));
    })
}

/// The segments that run `ops` (all compute: [`compute_only`]), in order.
pub(crate) fn segments(ops: &[Arc<MetalOp>]) -> Vec<Segment> {
    crate::backend::metal_trace::dump_compute(ops);
    let mut out = Vec::new();
    let mut i = 0;
    while i < ops.len() {
        match &*ops[i] {
            MetalOp::Dispatch(_) => {
                let run = ops[i..].iter().take_while(|o| matches!(&***o, MetalOp::Dispatch(_))).count();
                let k = work::prefix(&ops[i..i + run], usize::MAX).max(1);
                let chunk = &ops[i..i + k];
                // The merge path refuses to join a segment past the group
                // budget, but a segment already over it would still run alone
                // as one oversized command buffer. Split the chunk at dispatch
                // boundaries so every segment stays under the cap; order within
                // the queue is unchanged.
                let group_cap = Config::default().max_groups_per_cb;
                for sub in split_by_groups(chunk, group_cap) {
                    let mut items = Vec::with_capacity(2 * sub.len());
                    for (j, op) in sub.iter().enumerate() {
                        let MetalOp::Dispatch(c) = &**op else { unreachable!("a run of dispatches") };
                        if j > 0 && c.after_barrier {
                            items.push(ComputeItem::Barrier);
                        }
                        items.push(ComputeItem::Dispatch(item(c)));
                    }
                    ENCODED[0].fetch_add(sub.len() as u64, Ordering::Relaxed);
                    let (estimate, cap_ns) = work::timeline_estimate(sub);
                    let groups = sub.iter().map(op_groups).fold(0u64, u64::saturating_add);
                    let mut seg = Segment::new("title compute", Work::Compute(items)).estimate(estimate);
                    seg.cap_ns = cap_ns;
                    seg.observe = Some(observer(sub.to_vec()));
                    seg.describe = Some(describe(sub, String::new()));
                    plan_trace("title compute", groups, sub);
                    out.push(seg);
                }
                i += k;
            }
            MetalOp::DispatchIndirect(c) => {
                ENCODED[1].fetch_add(1, Ordering::Relaxed);
                // More records than one bounded translation takes: in parts,
                // each a command buffer of its own (not cut off).
                let limit = victory_metal::indirect::RECORD_LIMIT;
                let mut first = 0;
                loop {
                    let part = c.max.saturating_sub(first).min(limit);
                    out.push(indirect(ops[i].clone(), c.tables.len(), first, part));
                    first += part;
                    if part == 0 || first >= c.max {
                        break;
                    }
                    ENCODED[3].fetch_add(1, Ordering::Relaxed);
                }
                i += 1;
            }
            _ => unreachable!("compute_only checked"),
        }
    }
    ENCODED[2].fetch_add(out.len() as u64, Ordering::Relaxed);
    out
}

/// Greedy group-budget split: indexes `(start, end)` of sub-ranges whose
/// combined groups stay at or under `cap`. Pure, so it is covered by host
/// unit tests without Metal.
fn split_groups_by_cap(counts: &[u64], cap: u64) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut start = 0;
    let mut acc = 0u64;
    for (idx, &g) in counts.iter().enumerate() {
        if acc > 0 && acc.saturating_add(g) > cap {
            out.push((start, idx));
            start = idx;
            acc = 0;
        }
        acc = acc.saturating_add(g);
    }
    if start < counts.len() {
        out.push((start, counts.len()));
    }
    out
}

/// Thread groups one op contributes to the per-command-buffer group budget:
/// the direct dispatch's three-way product, or the indirect dispatch's record
/// count times its groups per record and group-base segments. Non-compute
/// ops contribute zero and stay with their neighbours in a split.
fn op_groups(op: &Arc<MetalOp>) -> u64 {
    match &**op {
        MetalOp::Dispatch(c) => c.groups.iter().product::<u64>(),
        MetalOp::DispatchIndirect(c) => u64::from(c.max)
            .saturating_mul(u64::from(victory_metal::indirect::GROUPS_PER_RECORD))
            .saturating_mul(segments_of(op)),
        _ => 0,
    }
}

/// Split a chunk into sub-slices whose combined thread groups stay at or under
/// the per-command-buffer group budget. A single op whose own groups exceed the
/// cap is left as its own slice (it cannot be split further); the timeline
/// still runs it alone. Order within the queue is unchanged: this only adds
/// command-buffer boundaries.
fn split_by_groups(chunk: &[Arc<MetalOp>], cap: u64) -> Vec<&[Arc<MetalOp>]> {
    let counts: Vec<u64> = chunk.iter().map(op_groups).collect();
    split_groups_by_cap(&counts, cap)
        .into_iter()
        .map(|(s, e)| &chunk[s..e])
        .collect()
}

/// Output records per source record of an indirect dispatch: its group-base
/// segments (main's `DispatchSegments`), or 1.
fn segments_of(op: &MetalOp) -> u64 {
    match op {
        MetalOp::DispatchIndirect(c) if c.group_base_at.is_some() && work::dispatch_segments_on() => u64::from(DispatchSegments::DEFAULT.segments),
        _ => 1,
    }
}

/// Records `first..first + max` of an indirect dispatch.
fn indirect(op: Arc<MetalOp>, tables: usize, first: u32, max: u32) -> Segment {
    static TRANSLATOR: OnceLock<Option<Sendable<IndirectTranslator>>> = OnceLock::new();
    // the structure builder's own budget (`VICTORY_RT_INDIRECT_GROUPS`)
    static BUILDER_TRANSLATOR: OnceLock<Option<Sendable<IndirectTranslator>>> = OnceLock::new();
    let (estimate, cap_ns) = work::timeline_estimate(std::slice::from_ref(&op));
    let counter: Arc<OnceLock<Sendable<ClampCounter>>> = Arc::new(OnceLock::new());
    let for_encode = counter.clone();
    let for_report = counter;
    // A clamped stage of the ray-tracing structure builder ran in part.
    let builder = matches!(&*op, MetalOp::DispatchIndirect(c) if crate::pipeline::is_builder_name(&c.pso.name));
    let builder_budget = crate::pipeline::builder_indirect_budget().filter(|_| builder);
    let encoded = Sendable(op.clone());
    let encode = Box::new(move |e: &mut Encoding<'_>| -> victory_metal::Result<()> {
        let op = &encoded.0;
        let MetalOp::DispatchIndirect(c) = &**op else { unreachable!("an indirect dispatch") };
        let tr = match builder_budget {
            Some(b) => BUILDER_TRANSLATOR.get_or_init(|| IndirectTranslator::with_budget(e.device, b).ok().map(Sendable)),
            None => TRANSLATOR.get_or_init(|| IndirectTranslator::new(e.device).ok().map(Sendable)),
        }
        .as_ref()
        .ok_or_else(|| Error("indirect translator unavailable".into()))?;
        if for_encode.get().is_none() {
            let _ = for_encode.set(Sendable(ClampCounter::new(e.device)?));
        }
        let counter = &for_encode.get().expect("set above").0;
        let top = patched_top(e, &c.top, &c.tables)?;
        // A program that adds a group base: each record cut in segments, each
        // with its own base in its top bytes (as `run_batch` does).
        let segments = c.group_base_at.filter(|_| work::dispatch_segments_on()).map(|_| DispatchSegments::DEFAULT);
        let seg_tops: Vec<Vec<u8>> = match (segments, c.group_base_at) {
            (Some(d), Some(at)) if at + 4 <= top.len() => (0..d.segments)
                .map(|k| {
                    let mut t = top.clone();
                    t[at..at + 4].copy_from_slice(&(k * d.groups).to_le_bytes());
                    t
                })
                .collect(),
            _ => Vec::new(),
        };
        let source = IndirectSource {
            dispatch_segments: segments.filter(|_| !seg_tops.is_empty()),
            kind: IndirectKind::Dispatch,
            records: (&c.records, c.records_offset + u64::from(first) * u64::from(c.stride)),
            stride: c.stride,
            max_count: max,
            count: c.count.as_ref().map(|(b, o)| (b, *o)),
        };
        let Some(batch) = tr.0.encode_bounded_part(e.device, e.cb, &source, counter, first)? else { return Ok(()) };
        let mut steps = Vec::new();
        for r in 0..batch.record_count() {
            let Some(rec) = batch.record(r) else { continue };
            if !steps.is_empty() {
                steps.push(Compute::Barrier);
            }
            steps.push(Compute::Pipeline { pipeline: &c.pso.pso, threads_per_group: c.pso.threadgroup });
            if let Some(b) = &c.heap {
                steps.push(Compute::Buffer { buffer: b, offset: 0, index: msc::DESCRIPTOR_HEAP_BIND_POINT });
            }
            if let Some(b) = &c.sampler_heap {
                steps.push(Compute::Buffer { buffer: b, offset: 0, index: msc::SAMPLER_HEAP_BIND_POINT });
            }
            let top = if seg_tops.is_empty() { &top } else { &seg_tops[(r as usize) % seg_tops.len()] };
            if !top.is_empty() {
                steps.push(Compute::Bytes { bytes: top, index: msc::ARGUMENT_BUFFER_BIND_POINT });
            }
            steps.push(Compute::DispatchIndirect { arguments: rec.buffer, offset: rec.offset });
        }
        if steps.is_empty() { Ok(()) } else { e.cb.compute(&steps) }
    });
    // A record not cut in segments keeps the uncut budget
    // (`VICTORY_METAL_INDIRECT_UNCUT`; the dispatch budget when off).
    let per_record = builder_budget.map_or_else(|| {
        let b = victory_metal::indirect::record_budget();
        b.uncut.max(b.groups)
    }, |b| b.groups);
    let groups = u64::from(max).saturating_mul(u64::from(per_record)).saturating_mul(segments_of(&op));
    // Its command buffer holds it alone: its time is its own (learned as a
    // solo time with `VICTORY_METAL_INDIRECT_LEARN=1`, which only changes
    // its in-flight reservation; logged when long, so a fuse names it).
    // What the clamp line names: the pipeline, and whether its records
    // could be cut in segments (a group base) or keep the record budget.
    let (pipeline, segmented) = match &*op {
        MetalOp::DispatchIndirect(c) => (c.pso.name.clone(), c.group_base_at.is_some() && work::dispatch_segments_on()),
        _ => (String::new(), false),
    };
    let mut seg = Segment::new("title indirect compute", Work::Encode { ring_bytes: tables * 24, groups, encode });
    seg.cap_ns = cap_ns;
    seg.observe = Some(observer(vec![op.clone()]));
    seg.describe = Some(describe(std::slice::from_ref(&op), format!(", records {first}..{}", first + max)));
    seg.estimate(estimate)
        .write(None, move || {
            if let Some(c) = for_report.get() {
                // SAFETY: the write runs after the command buffer completed.
                let records = unsafe { c.0.completed_count() };
                if records != 0 {
                    static CLAMPED: AtomicU64 = AtomicU64::new(0);
                    let total = CLAMPED.fetch_add(u64::from(records), Ordering::Relaxed) + u64::from(records);
                    tracing::warn!(records, total, %pipeline, segmented, uncut = victory_metal::indirect::record_budget().uncut,
                        "Metal: indirect arguments clamped; not a correctness sample");
                    if builder {
                        crate::pipeline::builder_off("its indirect dispatch was clamped (VICTORY_METAL_INDIRECT_GROUPS)");
                    }
                }
            }
        })
}

/// Whether `ops` (not all compute) can be encoded into timeline command
/// buffers through `MetalBackend::encode_external`: nothing in them is read
/// by the CPU right after it ran, and no diagnostic needs the old path's
/// cuts and snapshots.
pub(crate) fn encodable(ops: &[Arc<MetalOp>]) -> bool {
    !ops.is_empty()
        && !super::super::metal_draw::trace_scene()
        && ops.iter().all(|o| match &**o {
            MetalOp::BufferCopy { .. } | MetalOp::FloatRowReadback { .. } => false,
            // The ambient stand-in writes an image by address (untracked)
            // and needs the old path's "ambient order" command buffer cuts.
            MetalOp::Ambient(_) => false,
            MetalOp::Dispatch(c) => c.loop_counts.is_none() && !work::trace_indirect_writer(&c.pso.name),
            MetalOp::DispatchIndirect(c) => !work::trace_indirect(&c.pso.name),
            MetalOp::Draw(_) | MetalOp::Clear(_) | MetalOp::Copy(_) | MetalOp::Resolve(_) => true,
        })
}

/// How an op runs on the timeline ([`plan`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Route {
    /// Straight into timeline compute command buffers ([`segments`]).
    Compute,
    /// `run_batch`'s encoding into timeline command buffers
    /// ([`general_segments`]).
    Encode,
    /// The old synchronous `MetalBackend::run`, on the encoder thread, once
    /// the queue has nothing in flight: the CPU reads or writes what these
    /// touch right after they ran, or a diagnostic needs the old path.
    Host,
}

/// Dispatches go straight to the timeline; draws and the like through
/// `run_batch`'s encoding; what the CPU must see finished on the old path.
pub(crate) fn route(op: &MetalOp) -> Route {
    match op {
        MetalOp::Dispatch(c) if c.loop_counts.is_none() && !work::trace_indirect_writer(&c.pso.name) => Route::Compute,
        MetalOp::DispatchIndirect(c) if !work::trace_indirect(&c.pso.name) => Route::Compute,
        MetalOp::Draw(_) | MetalOp::Clear(_) | MetalOp::Copy(_) | MetalOp::Resolve(_) => Route::Encode,
        // Buffer copies (the CPU copies after the GPU work before it),
        // read-backs, the ambient stand-in (its own command buffer, in
        // "ambient order"), traced dispatches (snapshots).
        _ => Route::Host,
    }
}

/// `ops` cut into maximal runs of one [`Route`], in order. While a frame
/// is traced (`VICTORY_METAL_TRACE_FRAMES`) everything runs on the old
/// path, which takes the snapshots.
pub(crate) fn pieces(ops: &[Arc<MetalOp>]) -> Vec<(Route, std::ops::Range<usize>)> {
    if super::super::metal_draw::trace_scene() {
        return if ops.is_empty() { Vec::new() } else { vec![(Route::Host, 0..ops.len())] };
    }
    let mut out: Vec<(Route, std::ops::Range<usize>)> = Vec::new();
    for (i, op) in ops.iter().enumerate() {
        let r = route(op);
        match out.last_mut() {
            Some((last, range)) if *last == r => range.end = i + 1,
            _ => out.push((r, i..i + 1)),
        }
    }
    out
}

/// Whether some op of `ops` runs straight on the timeline ([`Route::Compute`]).
pub(crate) fn has_direct(ops: &[Arc<MetalOp>]) -> bool {
    !super::super::metal_draw::trace_scene() && ops.iter().any(|op| route(op) == Route::Compute)
}

/// Ops planned by [`plan`], by route: direct compute, `run_batch` encoding,
/// old path.
pub(crate) static ROUTED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// The timeline segments of one submission part's ops, in order (see the
/// module notes). `before` (the part's deferred texture checks) runs on the
/// encoder thread before the first of them; `host` makes the segment that
/// runs a run of ops on the old path. When dispatches went straight to the
/// timeline and textures are waiting to be written back (F44), a last
/// segment writes them back, as `run_batch` does after a batch's dispatches;
/// only if `writeback` (a submission writes back once, after its last part
/// with such dispatches: each writes back every texture, whole).
pub(crate) fn plan(
    m: &'static super::MetalBackend,
    ops: &[Arc<MetalOp>],
    writeback: bool,
    before: Option<Box<dyn FnOnce() + Send>>,
    mut host: impl FnMut(Vec<Arc<MetalOp>>) -> Segment,
) -> Vec<Segment> {
    let mut out: Vec<Segment> = Vec::new();
    let mut direct = false;
    for (r, range) in pieces(ops) {
        let run = &ops[range];
        let k = match r {
            Route::Compute => 0,
            Route::Encode => 1,
            Route::Host => 2,
        };
        ROUTED[k].fetch_add(run.len() as u64, Ordering::Relaxed);
        match r {
            Route::Compute => {
                direct = true;
                out.extend(segments(run));
            }
            Route::Encode => out.extend(general_segments(m, run, None)),
            Route::Host => out.push(host(run.to_vec())),
        }
    }
    if direct && writeback && m.writeback_wanted() {
        out.push(self::writeback(m));
    }
    if let Some(first) = out.first_mut() {
        first.before = before;
    }
    out
}

/// F44's writeback after dispatches that ran on the timeline. Its command
/// buffer always holds GPU work (a 4-byte fill of its ring region): one that
/// held none (nothing left to write back by the time it is encoded) would
/// read as a GPU fault (no GPU time).
fn writeback(m: &'static super::MetalBackend) -> Segment {
    let encode = Box::new(move |e: &mut Encoding<'_>| -> victory_metal::Result<()> {
        let t = std::time::Instant::now();
        let textures = m.writeback_all(e.cb).map_err(|err| Error(format!("writeback: {err}")))?;
        note_writeback(textures, t.elapsed());
        let (_, offset) = e.ring.reserve(4).ok_or_else(|| Error("ring slice too small for the writeback marker".into()))?;
        let mut blit = e.cb.blit_encoder()?;
        blit.fill_buffer(&e.ring.buffer, offset, 4, 0);
        blit.finish();
        Ok(())
    });
    let mut seg = Segment::new("title writeback", Work::Encode { ring_bytes: victory_metal::exec::ring::ALIGN, groups: 0, encode });
    seg.describe = Some(Arc::new(|| "F44 writeback of the whitelisted UAV textures".into()));
    seg
}

/// Timeline writebacks (F44): how many, the encoder thread's time in
/// `writeback_all` (ns), textures encoded. LAT-1: in the CB traces each
/// took the encoder ~8 ms, with neither queue committing meanwhile.
pub(crate) static WRITEBACKS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

fn note_writeback(textures: usize, took: std::time::Duration) {
    let ns = took.as_nanos() as u64;
    let n = WRITEBACKS[0].fetch_add(1, Ordering::Relaxed) + 1;
    let total = WRITEBACKS[1].fetch_add(ns, Ordering::Relaxed) + ns;
    WRITEBACKS[2].fetch_add(textures as u64, Ordering::Relaxed);
    if n <= 8 || n.is_power_of_two() {
        tracing::info!(
            n,
            textures,
            encode_us = ns / 1000,
            mean_us = total / n / 1000,
            "Metal: timeline writeback encoded on the encoder thread (F44; no commits meanwhile)"
        );
    }
}

/// Ops per segment through [`general_segments`]. V0 R3 encoded one batch
/// of 4,772 ops for 2.8 s as one unit: no GPU work could start before the
/// whole batch was encoded. At the measured 70–100 µs of encoding per op,
/// 256 ops is about 20–25 ms of encoder time.
const CHUNK_OPS: usize = 256;

/// Parts of indirect draws over `RECORD_LIMIT` records translated one
/// after the other by `run_batch` on the timeline (instead of rejected).
pub(crate) static DRAW_PARTS: AtomicU64 = AtomicU64::new(0);

pub(crate) fn note_draw_parts(n: u32) {
    DRAW_PARTS.fetch_add(u64::from(n), Ordering::Relaxed);
}

/// Op counts encoded through [`general_segments`]: ops, chunks.
pub(crate) static GENERAL: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The segments that run `ops` ([`encodable`]) through `run_batch`'s
/// encoding, a segment per chunk, cut at the estimate window
/// (`work::prefix`) and at most [`CHUNK_OPS`] ops per chunk; the timeline
/// batches them into command buffers.
/// `before` runs on the encoder thread right before the first chunk is
/// encoded (the part's deferred texture checks).
pub(crate) fn general_segments(m: &'static super::MetalBackend, ops: &[Arc<MetalOp>], before: Option<Box<dyn FnOnce() + Send>>) -> Vec<Segment> {
    general_segments_capped(m, ops, before, CHUNK_OPS)
}

/// How many of `ops` (at least one) the next chunk of
/// [`general_segments_capped`] takes: the estimate budget (`work::prefix`,
/// the packing guard's included) and at most `max_ops` ops.
pub(crate) fn chunk_len(ops: &[Arc<MetalOp>], max_ops: usize) -> usize {
    chunk_plan(ops, max_ops).0
}

/// [`chunk_len`], and whether the chunk is a run of same-target draws
/// merged past the estimate cut (`VICTORY_METAL_PASS_MERGE`: the run, up to
/// `max_ops`, in one command buffer and one render pass; see `pass_merge`).
pub(crate) fn chunk_plan(ops: &[Arc<MetalOp>], max_ops: usize) -> (usize, bool) {
    let end = chunk_len_unmerged(ops, max_ops);
    if super::pass_merge::on() {
        let g = super::pass_merge::group(ops);
        let len = g.len.min(max_ops.max(1));
        if len > end {
            super::pass_merge::note(&g);
            return (len, true);
        }
    }
    (end, false)
}

fn chunk_len_unmerged(ops: &[Arc<MetalOp>], max_ops: usize) -> usize {
    work::prefix(ops, max_ops.max(1)).max(1).min(ops.len())
}

/// [`general_segments`] with `max_ops` ops per chunk at most.
pub(crate) fn general_segments_capped(m: &'static super::MetalBackend, ops: &[Arc<MetalOp>], before: Option<Box<dyn FnOnce() + Send>>, max_ops: usize) -> Vec<Segment> {
    let mut before = before;
    let mut out = Vec::new();
    let mut i = 0;
    while i < ops.len() {
        let (n, merged) = chunk_plan(&ops[i..], max_ops);
        let end = i + n;
        let chunk: Vec<Arc<MetalOp>> = ops[i..end].to_vec();
        i = end;
        GENERAL[0].fetch_add(chunk.len() as u64, Ordering::Relaxed);
        GENERAL[1].fetch_add(1, Ordering::Relaxed);
        // The Encode route cuts by op count / time; the group budget is a
        // separate bound (G2): split any chunk whose dispatches would run past
        // `max_groups_per_cb` at op boundaries, order unchanged, extra CB
        // boundaries only.
        let group_cap = Config::default().max_groups_per_cb;
        let subs = split_by_groups(&chunk, group_cap);
        let mut first = before.take();
        for sub in subs {
            let ring_bytes = super::MetalBackend::ring_bytes(sub);
            // The chunk is cut by `work::cost` (its render passes are what they
            // were); how many chunks share a command buffer goes by the
            // timeline estimate (a merged run's at most the window).
            let (estimate, cap_ns) = work::timeline_estimate(sub);
            let estimate = if merged { estimate.min(work::WINDOW_NS) } else { estimate };
            let groups = sub.iter().map(op_groups).fold(0u64, u64::saturating_add);
            // What run_batch leaves for after completion, and the command buffer
            // to check it against.
            let deferred: Arc<std::sync::Mutex<Option<Sendable<(super::Deferred, victory_metal::CommandBuffer)>>>> = Default::default();
            let for_encode = deferred.clone();
            let encoded_ops = Sendable(sub.to_vec());
            let pre = first.take();
            let encode = Box::new(move |e: &mut Encoding<'_>| -> victory_metal::Result<()> {
                struct ResetPhase;
                impl Drop for ResetPhase {
                    fn drop(&mut self) {
                        EXTERNAL_ACTIVE.set(false);
                        external_phase_set(0);
                    }
                }
                let _reset = ResetPhase;
                EXTERNAL_ACTIVE.set(true);
                external_phase_set(1);
                if let Some(f) = pre {
                    f();
                }
                let ops = &encoded_ops.0;
                // The timeline orders every encoder of the command buffer by its
                // queue's fence (`serialize_encoders`): draws, clears, copies and
                // dispatches packed together run in order over untracked memory.
                external_phase_set(2);
                let (cpu, offset) = e.ring.reserve(ring_bytes).ok_or_else(|| Error("ring slice too small for a chunk".into()))?;
                let mut ext = super::External {
                    cb: e.cb.clone(),
                    ring_buffer: e.ring.buffer.clone(),
                    ring_offset: offset,
                    ring_cpu: cpu,
                    ring_len: ring_bytes,
                    done: None,
                };
                external_phase_set(3);
                if !m.encode_external(ops, &mut ext) {
                    return Err(Error("run_batch refused an externally encoded chunk".into()));
                }
                external_phase_set(23);
                if let Some(d) = ext.done {
                    *for_encode.lock().unwrap_or_else(|p| p.into_inner()) = Some(Sendable((d, e.cb.clone())));
                }
                Ok(())
            });
            let report_ops = Sendable(sub.to_vec());
            let mut seg = Segment::new("title ops", Work::Encode { ring_bytes, groups, encode })
                .estimate(estimate)
                .write(None, move || {
                    let report_ops = report_ops;
                    if let Some(Sendable((d, cb))) = deferred.lock().unwrap_or_else(|p| p.into_inner()).take() {
                        d.report(&cb, &report_ops.0);
                    }
                });
            seg.cap_ns = cap_ns;
            seg.describe = Some(describe(sub, String::new()));
            seg.observe = Some(observer(sub.to_vec()));
            plan_trace("title ops", groups, sub);
            out.push(seg);
        }
    }
    out
}

#[cfg(test)]
#[path = "metal_exec_compute_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "metal_pack_tests.rs"]
mod pack_tests;
