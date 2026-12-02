//! The stage 3 execution timeline (`victory_metal::exec`) behind the title's
//! queues, for the Metal path with a null host GPU (`VICTORY_GPU_NULL=1`).
//! On by default (since 2026-11-29); the synchronous path in `queue.rs`
//! remains for frame package recording, unit tests and hosts without the
//! null GPU or Metal.
//!
//! What it changes when on:
//! * `ExecuteCommandLists` only queues: each part of a submission (as
//!   `list::detach_parts` cuts it at its waits for memory values) becomes a
//!   timeline segment on the queue's timeline (graphics or compute). The game
//!   thread no longer waits for the GPU.
//! * A part's waits for memory values are timeline tag waits; its Metal ops
//!   run on the encoder thread through the existing `MetalBackend::run`
//!   (still one synchronous command buffer at a time inside it), and its
//!   bottom-of-pipe writes are done after that, in queue order.
//! * Queue `Signal` and `Wait` are timeline signals and waits; the title's
//!   fence object is set when the signal completes, and a CPU `Signal` on a
//!   fence is passed to the timeline.
//! * Page-mapping changes and presents first wait for every queue to drain:
//!   nothing in flight may read memory being remapped, and the present reads
//!   what the frame drew (the present itself is not on the timeline yet).
//!   What stands at a wait not met is carried over to the next frame, never
//!   forced (S3a); each title queue has its own FIFO on its timeline queue.
//!
//! * Stage 4: each part's ops are cut by how they can run
//!   (`metal::exec_compute::plan`): runs of dispatches are encoded straight
//!   into timeline command buffers (no `MetalBackend::run`, no submission
//!   lock, no wait per command buffer, concurrent dispatch between title
//!   barriers, overlap between the queues); draws, clears, copies and
//!   resolves go through `run_batch`'s encoding into timeline command
//!   buffers, at most 256 ops a segment; only buffer copies, read-backs,
//!   the ambient stand-in and traced dispatches run through
//!   `MetalBackend::run` on the encoder thread.
//! * The timeline batches consecutive ready segments into one command
//!   buffer (every encoder ordered by the queue's fence) and cuts only
//!   where the CPU must see a result (a fence signal, a value others wait
//!   for, host work), before a GPU wait or a wait held on the CPU, or at
//!   the estimated GPU time budget (`exec::Cut`; counted in the frame
//!   split).
//!
//! Real title submissions have run on this module in the V0 runs only,
//! when every dispatch still went through `run_batch` (fixed since).

use std::sync::OnceLock;
use std::time::Duration;

use victory_metal::exec::{self, Config, FenceId, Hooks, QueueId, Segment, Timeline, Work};

use crate::object::This;

/// Whether the timeline takes the title's queues.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        // On since 2026-11-29 (validated in game with the independent
        // preparation: no fuse or hang over 240 s runs, ~18% faster 3D
        // frames), except while a frame package is recorded (the timeline's
        // encoding bypasses the recorder) and in unit tests.
        let wanted = !cfg!(test) && !super::metal::package::recording_requested();
        let on = wanted && crate::host::null_gpu() && super::metal::backend().is_some() && timeline().is_some();
        if on {
            tracing::warn!("Metal: queues run on the execution timeline");
        }
        on
    })
}

static TIMELINE: OnceLock<Option<Timeline>> = OnceLock::new();
static PREPARE_PHASE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

fn timeline() -> Option<&'static Timeline> {
    TIMELINE
        .get_or_init(|| {
            let m = super::metal::backend()?;
            let mut cfg = Config::from_env();
            cfg.fuse_ns = super::metal::fuse_limit_ns();
            let hooks = Hooks {
                stopped: Box::new(super::metal::fuse_tripped),
                stop: Box::new(|reason| {
                    // Stop first (it raises the GPU stop word), log after:
                    // check-intro ends the process as soon as it reads the
                    // safety stop in the log. The held-wait ledger first
                    // (it is cheap), so it is in the log before the stop.
                    let ledger = TIMELINE.get().and_then(Option::as_ref).map(Timeline::ledger).unwrap_or_default();
                    tracing::warn!(frame = crate::frame::current(), %ledger, "Metal: held-wait ledger at the stop");
                    super::metal::stop_submissions("execution timeline");
                    tracing::error!(%reason, "Metal safety stop: execution timeline");
                }),
                // The fence is alive: the segment that signals it keeps a
                // reference until after this (`signal`).
                fence_reached: Box::new(|fence, value| crate::fence::set(fence as This, value)),
                // What `run_batch` does before encoding: pending remaps and
                // uploads, then residency.
                prepare: Box::new(|| {
                    use std::sync::atomic::Ordering::Relaxed;
                    struct Reset;
                    impl Drop for Reset {
                        fn drop(&mut self) { PREPARE_PHASE.store(0, Relaxed); }
                    }
                    let _reset = Reset;
                    let Some(m) = super::metal::backend() else { return false };
                    PREPARE_PHASE.store(1, Relaxed);
                    m.prewire_pending();
                    PREPARE_PHASE.store(2, Relaxed);
                    m.retire_mirrors();
                    PREPARE_PHASE.store(3, Relaxed);
                    super::metal_texture::drain_remap_partial();
                    PREPARE_PHASE.store(4, Relaxed);
                    if !m.flush_uploads() {
                        return false;
                    }
                    PREPARE_PHASE.store(5, Relaxed);
                    m.commit_residency();
                    true
                }),
                // GPU busy: the frame split, and the periodic busy-share line
                // (which showed 0% under EXEC=1 before: V0b, run 2).
                completed: Box::new(|_q, start, end| {
                    super::metal_split::gpu(start, end);
                    super::metal::timeline_gpu_busy(end.saturating_sub(start));
                }),
                // The watchdog's question: which fences title threads wait
                // for on the CPU (`SetEventOnCompletion`).
                cpu_fence_waits: Box::new(|| crate::fence::pending_waits().into_iter().map(|(f, v)| (f as FenceId, v)).collect()),
                // A command buffer completed past the fuse (under the stop):
                // a long frame, not a hang; the run goes on.
                over_fuse: Box::new(|what, gpu_ns| {
                    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                    if n <= 32 || n.is_power_of_two() {
                        tracing::warn!(n, frame = crate::frame::current(), gpu_ms = gpu_ns / 1_000_000, timeline = %what,
                            "Metal: a command buffer completed past the fuse (a long frame; the run goes on)");
                    }
                }),
            };
            match Timeline::new(m.device.clone(), cfg, hooks) {
                Ok(t) => {
                    for q in 0..2 {
                        t.queue(q).add_residency_set(m.chunks().residency());
                    }
                    // Tables in the ring are read by GPU address.
                    let rings: Vec<_> = t.ring_buffers().iter().map(|b| b.handle()).collect();
                    m.add_resident(&rings);
                    m.commit_residency();
                    stall_watch();
                    Some(t)
                }
                Err(e) => {
                    tracing::error!(error = %e, "Metal: execution timeline could not start");
                    None
                }
            }
        })
        .as_ref()
}

/// A thread that names what the timeline waits for once it has made no
/// progress for 5 s while it holds work, again every 15 s while that lasts
/// (the builder runs rtK1/rtK2 of 11-29 went silent: no fuse, no hang stop,
/// no host phase). With it, the title fences the CPU waits for
/// ([`crate::fence::cpu_waits`]). Log-only (all builds since S3a; the
/// timeline's own watchdog stops an unproducible wait).
fn stall_watch() {
    let _ = std::thread::Builder::new().name("metal-timeline-stall-watch".into()).spawn(|| {
        let mut told: Option<std::time::Instant> = None;
        loop {
            std::thread::sleep(Duration::from_secs(1));
            let Some(t) = TIMELINE.get().and_then(Option::as_ref) else { continue };
            if t.stopped().is_some() {
                return;
            }
            let (idle, busy) = t.stall();
            let waits = crate::fence::cpu_waits(Duration::from_secs(5));
            if (!busy || idle < Duration::from_secs(5)) && waits.is_empty() {
                told = None;
                continue;
            }
            if told.is_some_and(|at| at.elapsed() < Duration::from_secs(15)) {
                continue;
            }
            told = Some(std::time::Instant::now());
            let report = if busy { t.report(Duration::from_millis(500)) } else { "no work held".to_owned() };
            let prepare = match PREPARE_PHASE.load(std::sync::atomic::Ordering::Relaxed) {
                1 => "prewire",
                2 => "retire mirrors",
                3 => "remap textures",
                4 => "flush uploads",
                5 => "commit residency",
                _ => "inactive",
            };
            tracing::warn!(
                idle_ms = idle.as_millis() as u64,
                frame = crate::frame::current(),
                builder = crate::pipeline::builder_on(),
                timeline = %report,
                prepare,
                cpu_fence_waits = %waits.join(", "),
                "Metal: still waiting: the execution timeline made no progress, or the title waits for a fence"
            );
        }
    });
}

/// Main's rule (`metal::IN_FLIGHT`): residency-set wiring and commits never
/// overlap this backend's GPU work. The old path holds `IN_FLIGHT` from
/// commit to completion; timeline command buffers complete on other
/// threads, so each wiring (after `IN_FLIGHT`) also pauses the timeline's
/// commits and waits, bounded, for what it already committed. `None` when
/// the timeline is off or still starting (nothing of it is in flight then).
/// Lock order: the mapping gate, `IN_FLIGHT`, then this.
pub(crate) fn gpu_idle_for_wiring() -> Option<victory_metal::exec::GpuIdle<'static>> {
    // `get`, not `timeline()`: called while the timeline starts (its first
    // residency commit), when initializing it again would deadlock.
    let t = TIMELINE.get()?.as_ref()?;
    let idle = t.gpu_idle(std::time::Duration::from_secs(2));
    if !idle.idle() {
        static SEEN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 8 {
            tracing::error!("Metal: the execution timeline did not go idle before wiring (stopped); wiring anyway");
        }
    }
    Some(idle)
}

/// The timeline queue for a title queue type (D3D12_COMMAND_LIST_TYPE):
/// compute (2) runs on the asynchronous compute queue, everything else on
/// the graphics queue.
pub(crate) fn queue_of(kind: u32) -> QueueId {
    if kind == 2 { 1 } else { 0 }
}

/// Moves what the closure owns to the encoder or completion thread. The
/// title's detached host lists hold D3D12 objects, which are not marked
/// `Send`; with a null host GPU they are not used by the host, only kept
/// until the part has run and then recycled, one thread at a time.
struct Owned<T>(T);
// SAFETY: see above; each value is touched by one thread at a time.
unsafe impl<T> Send for Owned<T> {}

/// The timeline tag of a memory value at `address`: a 64-bit one (`wide`)
/// is a tag apart from a 32-bit one at the same address (bit 63 set; title
/// addresses are below 2^47). A 32-bit wait compared its low half with the
/// value of a 64-bit write before: a GPU wait could pass on a high half
/// alone. A 32-bit wait whose only writes are 64-bit ones now has no
/// tracked producer and is held on the CPU until memory holds the value.
fn tag_key(address: u64, wide: bool) -> u64 {
    address | (u64::from(wide) << 63)
}

/// `ExecuteCommandLists` on the timeline (see the module comment), on
/// title queue `queue` (its address, for the frame split's counts).
pub(crate) fn execute(queue: usize, kind: u32, lists: &[This]) {
    let Some(t) = timeline() else { return };
    let q = queue_of(kind);
    // Each part carries the Metal ops recorded into it and runs them behind
    // its own waits only (`crate::list::part_ops`).
    let parts = crate::list::detach_parts(lists);
    super::metal_split::executed(queue, kind, lists.len(), parts.iter().map(|p| p.3.commands.len()).sum());
    let n = parts.len();
    // The one part that writes back (F44): the last with direct dispatches.
    let writes_back = parts
        .iter()
        .rposition(|p| super::metal::exec_compute::has_direct(&p.3.commands));
    let mut segments = Vec::with_capacity(n);
    for (k, (waits, taken, order, ops)) in parts.into_iter().enumerate() {
        // The part's ops cut by how each can run (`exec_compute::plan`):
        // dispatches straight into timeline command buffers, draws and the
        // like through run_batch's encoding, the rest on the old path. Its
        // texture checks run before the first. The part's waits go on its
        // first segment, its writes on its last.
        let mut segs: Vec<Segment> = match super::metal::backend() {
            Some(m) if !ops.commands.is_empty() => {
                let before: Option<Box<dyn FnOnce() + Send>> = (!ops.textures.is_empty()).then(|| {
                    let textures = Owned(ops.textures.clone());
                    Box::new(move || {
                        let textures = textures;
                        for t in &textures.0 {
                            t.refresh();
                        }
                    }) as Box<dyn FnOnce() + Send>
                });
                let host = |commands: Vec<std::sync::Arc<super::metal::MetalOp>>| {
                    let mine = Owned(crate::queue::MetalOps { commands, textures: Vec::new() });
                    Segment::new("title part", Work::Host(Box::new(move || {
                        let mine = mine;
                        crate::queue::run_metal_checked(&mine.0)
                    })))
                };
                super::metal::exec_compute::plan(m, &ops.commands, writes_back == Some(k), before, host)
            }
            // Nothing for Metal (or no backend): only its waits and writes.
            // (An empty part used to be host work: it held its queue until
            // everything before it had completed, for nothing.)
            _ => vec![Segment::new("title part", Work::None)],
        };
        let mut seg = segs.pop().expect("at least one segment");
        {
            let first = segs.first_mut().unwrap_or(&mut seg);
            for w in waits {
                let (address, value, ge) = w.as_tag();
                let address = tag_key(address, w.wide());
                let info = exec::TagInfo { cmp: w.cmp_name(), wide: w.wide(), read: Box::new(move || w.current()) };
                first.waits.push(exec::Wait::Tag {
                    tag: address,
                    value,
                    ge,
                    met: std::sync::Arc::new(move || w.timeline_met()),
                    info: Some(std::sync::Arc::new(info)),
                });
            }
        }
        for &i in &order {
            for (at, what, bytes) in taken[i].host().bottom_writes() {
                let tag = match what {
                    crate::queue::Written::Value(v) => Some((tag_key(at as u64, bytes == 8), if bytes == 4 { v & 0xFFFF_FFFF } else { v })),
                    _ => None,
                };
                seg = seg.write(tag, move || what.write(at as *mut u8, bytes));
            }
        }
        // The host lists come back once the part has run.
        let lists = Owned((taken, order));
        seg = seg.write(None, move || {
            // The whole wrapper moves in (not its fields, which are not Send).
            let lists = lists;
            let Owned((taken, order)) = lists;
            crate::list::recycle(taken, &order);
        });
        segments.extend(segs);
        segments.push(seg);
    }
    for segment in &mut segments {
        segment.source_queue = Some(queue);
    }
    // Blocks only when this timeline queue reaches its pending budget.
    let _split = super::metal_split::scope(super::metal_split::B::Wait);
    if let Err(e) = t.submit(q, segments) {
        tracing::warn!(error = %e, "Metal: submission refused by the execution timeline");
    }
}

/// A queue's `Signal` on title queue `queue` (its address: the segment goes
/// to that queue's FIFO, behind its submissions). The segment keeps a
/// reference to the fence until it retires: its completion sets the fence
/// after the title's call returned, and no other fence may be given its
/// address meanwhile.
pub(crate) fn signal(queue: usize, kind: u32, fence: This, value: u64) {
    let Some(t) = timeline() else { return };
    // SAFETY: the title's fence argument, which it holds during this call.
    let kept = unsafe { crate::fence::FenceRef::new(fence) };
    let id = kept.address() as FenceId;
    let mut segment = Segment::new("signal", Work::None).signal(id, value).keep(kept);
    segment.source_queue = Some(queue);
    if let Err(e) = t.submit(queue_of(kind), vec![segment]) {
        tracing::warn!(error = %e, "Metal: signal refused by the execution timeline");
    }
}

/// A queue's `Wait` on title queue `queue` (its address: what the queue is
/// given later waits behind it in its FIFO). The segment keeps a reference
/// to the fence until it retires, so its address names this fence for as
/// long as it waits.
pub(crate) fn wait(queue: usize, kind: u32, fence: This, value: u64) {
    let Some(t) = timeline() else { return };
    if crate::fence::completed(fence) >= value {
        return;
    }
    // SAFETY: the title's fence argument, which it holds during this call.
    let kept = unsafe { crate::fence::FenceRef::new(fence) };
    let id = kept.address() as FenceId;
    let mut segment = Segment::new("wait", Work::None).wait_fence(id, value).keep(kept);
    segment.source_queue = Some(queue);
    if let Err(e) = t.submit(queue_of(kind), vec![segment]) {
        tracing::warn!(error = %e, "Metal: wait refused by the execution timeline");
    }
}

/// A fence's last reference went (`fence.rs`), before its memory is freed:
/// the timeline forgets its state, so a fence made later at the same address
/// starts fresh. No segment names it (each keeps a reference while it
/// does). `TIMELINE.get()`, not `timeline()` or `on()`: a release never
/// starts the timeline. May run on a completion or the encoder thread
/// (dropping a segment's reference) with no timeline lock held.
pub(crate) fn fence_destroyed(fence: This) {
    if let Some(Some(t)) = TIMELINE.get() {
        t.forget_fence(fence as FenceId);
    }
}

/// The title signalled a fence from the CPU.
pub(crate) fn cpu_signal(fence: This, value: u64) {
    if !on() {
        return;
    }
    if let Some(t) = timeline() {
        let _ = t.cpu_signal(fence as FenceId, value);
    }
}

/// The present's drain (S3a: never forced): everything that can run runs;
/// segments standing at waits not met (and those behind them in their
/// title queue's FIFO) are carried over to the next frame and counted. A
/// graphics FIFO held at the present is counted
/// (`present_with_graphics_held`) and the frame is presented anyway.
pub(crate) fn present_drain() {
    if !on() {
        return;
    }
    let Some(t) = timeline() else { return };
    let left = {
        let _split = super::metal_split::scope(super::metal_split::B::Wait);
        drained(t, "present")
    };
    let presents = t.presented(left.as_ref());
    if let Some(d) = &left
        && !d.done
    {
        static SEEN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 16 {
            tracing::info!(
                frame = crate::frame::current(),
                carried = d.carried,
                held = ?d.held.iter().map(|(q, src)| format!("q{q}:{}", src.map_or("-".into(), |s| format!("{s:#x}")))).collect::<Vec<_>>(),
                graphics_held = d.held.iter().any(|&(q, _)| q == 0),
                "Metal: present carries work held at waits over to the next frame (not forced)"
            );
        }
    }
    if presents.is_multiple_of(64) {
        let silent = crate::list::silent_passes();
        tracing::info!(
            frame = crate::frame::current(),
            presents,
            silent_passes = ?silent,
            ledger = %t.ledger(),
            "Metal: held-wait ledger"
        );
        tracing::info!(
            frame = crate::frame::current(),
            presents,
            stale_label_holds = t.counters().stale_label_holds,
            graph = %t.wait_graph(),
            "Metal: wait graph (waiting title queue <- last tracked writer: how its waits passed)"
        );
        // Where the title threads' list calls spent their time (the frame
        // split's `t_record_ms`), by the list method's call site.
        #[cfg(feature = "diagnostics")]
        tracing::info!(frame = crate::frame::current(), presents, sites = %crate::copystat::record_sites(), "Metal: list-call time by site (last 64 presents)");
    }
    if presents.is_power_of_two() {
        log_stats(t);
    }
}

/// Waits until everything given to the queues has run, or what is left
/// stands at waits not met (none of it on the GPU): before page-mapping
/// changes. Never forces.
pub(crate) fn drain(why: &'static str) {
    if !on() {
        return;
    }
    let Some(t) = timeline() else { return };
    let _split = super::metal_split::scope(super::metal_split::B::Wait);
    if let Some(d) = drained(t, why)
        && !d.done
    {
        static SEEN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 16 {
            tracing::info!(why, carried = d.carried, "Metal: execution timeline holds work at waits (none in flight)");
        }
    }
}

/// One drain: what it left, or `None` after a safety stop.
fn drained(t: &Timeline, why: &'static str) -> Option<exec::Drained> {
    match t.drain_frame(Duration::from_secs(5)) {
        Ok(d) => Some(d),
        // Stopped, or committed work made no GPU progress for 5 s (hung), or
        // the timeline made no progress at all for `VICTORY_METAL_ENCODER_
        // STALL_MS` (default 60 s). Encoder time alone (a big batch, host
        // work) is not a hang (V0 R3). What comes next (a page remap, a
        // present) must not run beside a hang, so everything stops; the
        // timeline releases its events so nothing it committed waits forever.
        Err(e) => {
            tracing::error!(why, error = %e, in_flight = ?t.in_flight(), "Metal safety stop: execution timeline did not drain");
            super::metal::stop_submissions("execution timeline did not drain");
            t.stop(why);
            None
        }
    }
}

fn log_stats(t: &Timeline) {
    let s = t.stats();
    tracing::info!(
        committed = ?s.committed,
        host_runs = s.host_runs,
        cpu_held = s.cpu_held,
        carried_over = s.carried_over,
        presents_with_held = s.presents_with_held,
        fronts_held_at_present = s.fronts_held_at_present,
        present_with_graphics_held = s.present_with_graphics_held,
        gpu_tag_waits = s.gpu_tag_waits,
        gpu_fence_waits = s.gpu_fence_waits,
        stale_label_holds = s.stale_label_holds,
        segments = s.segments,
        cb_gpu_hist = ?s.cb_gpu_hist,
        cb_gpu_max_ms = s.cb_gpu_max_ns / 1_000_000,
        cb_est_over_gpu = format_args!("{:.1}", s.cb_est_ns as f64 / s.cb_gpu_ns.max(1) as f64),
        cuts = %exec::Cut::ALL.iter().map(|&c| format!("{}:{}", c.name(), s.cuts[c as usize])).collect::<Vec<_>>().join(","),
        budget_stalls = s.budget_stalls,
        blocked_ms = %exec::Blocked::ALL.iter().map(|&c| format!("{}:{}", c.name(), s.blocked.ns[c as usize] / 1_000_000)).collect::<Vec<_>>().join(","),
        blocked_n = %exec::Blocked::ALL.iter().map(|&c| format!("{}:{}", c.name(), s.blocked.stretches[c as usize])).collect::<Vec<_>>().join(","),
        barriers = s.barriers,
        barriers_elided = s.barriers_elided,
        // LAT-1: command buffers ordered by the queue's fence instead of
        // a chain event wait (`VICTORY_METAL_FENCE_CHAIN=all` makes this
        // most of them), and the fence-chained ones that had no encoder.
        chain_waits_skipped = s.chain_waits_skipped,
        chain_waits_late = s.chain_waits_late,
        max_in_flight = ?s.max_in_flight,
        writebacks = super::metal::exec_compute::WRITEBACKS[0].load(std::sync::atomic::Ordering::Relaxed),
        writeback_ms = super::metal::exec_compute::WRITEBACKS[1].load(std::sync::atomic::Ordering::Relaxed) / 1_000_000,
        writeback_textures = super::metal::exec_compute::WRITEBACKS[2].load(std::sync::atomic::Ordering::Relaxed),
        timeline_dispatches = super::metal::exec_compute::ENCODED[0].load(std::sync::atomic::Ordering::Relaxed),
        timeline_indirect = super::metal::exec_compute::ENCODED[1].load(std::sync::atomic::Ordering::Relaxed),
        timeline_other_ops = super::metal::exec_compute::GENERAL[0].load(std::sync::atomic::Ordering::Relaxed),
        routed = ?super::metal::exec_compute::ROUTED.each_ref().map(|c| c.load(std::sync::atomic::Ordering::Relaxed)),
        d3d12_prep = ?crate::draw::metal_prep(),
        indirect_sites = ?crate::draw::indirect_sites(),
        bind_cache = ?crate::draw::bind_cache_stats(),
        "Metal: execution timeline"
    );
}

/// The timeline's counters for the frame split (`None` when it is off).
pub(crate) fn split_counters() -> Option<super::metal_split::Timeline> {
    if !on() {
        return None;
    }
    let s = timeline()?.counters();
    let at = |v: &[u64], i: usize| v.get(i).copied().unwrap_or(0);
    Some(super::metal_split::Timeline {
        encode_ns: s.encode_ns,
        callback_ns: s.callback_ns,
        commit_gate_ns: s.commit_gate_ns,
        host_ns: s.host_ns,
        blocked_ns: s.blocked.ns,
        blocked_n: s.blocked.stretches,
        budget_stalls: s.budget_stalls,
        committed: [at(&s.committed, 0), at(&s.committed, 1)],
        segments: s.segments,
        cuts: s.cuts,
        cb_gpu_hist: s.cb_gpu_hist,
        cb_est_ns: s.cb_est_ns,
        cb_gpu_ns: s.cb_gpu_ns,
        gpu_waits: s.gpu_fence_waits + s.gpu_tag_waits,
        cpu_held: s.cpu_held,
        fronts_held: s.fronts_held_at_present,
        carried_over: s.carried_over,
        silent_passes: crate::list::silent_passes().iter().sum(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_causes_match_the_timeline() {
        assert_eq!(exec::Blocked::ALL.map(exec::Blocked::name), crate::backend::metal_split::CAUSES);
        assert_eq!(exec::Cut::ALL.map(exec::Cut::name), crate::backend::metal_split::CUTS);
    }

    #[test]
    fn wide_and_narrow_values_are_separate_tags() {
        assert_eq!(tag_key(0x1045_7fa70, false), 0x1045_7fa70);
        assert_eq!(tag_key(0x1045_7fa70, true), 0x8000_0001_0457_fa70);
        assert_ne!(tag_key(0x40, false), tag_key(0x40, true));
    }

    #[test]
    fn queue_kinds_map_to_timelines() {
        // DIRECT 0, BUNDLE 1, COMPUTE 2, COPY 3.
        assert_eq!([0, 1, 2, 3].map(queue_of), [0, 0, 1, 0]);
    }
}
