//! The Metal backend's state (DESIGN.md "P1 implementation path", step 1):
//! the device and queue, title memory as GPU memory ([`Chunks`], sparse over
//! the whole address space: Metal Shader Converter's shaders get addresses
//! through descriptors and root parameters), and Metal pipelines for title
//! pipelines.
//!
//! Selected with `VICTORY_METAL` (`compute`: compute dispatches run on
//! Metal; meant for null-GPU runs while draws still go nowhere). Nothing
//! here runs unless it is set.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use victory_metal::chunks::Chunks;
use victory_metal::ir::{DescriptorEntry, TopLevel};
use victory_metal::msc::{RootParam, StaticSampler};
use victory_metal::{Buffer, ComputePipeline, Device, Queue};
use victory_shader::emit::{HostShader, ROOT_CBV_SPACE, USER_DATA_SPACE};

use super::metal_budget::{Budgets, WorkingSet, parse_cap_mib};
use super::metal_phase::{self, Phase};
use crate::pipeline::host::HostPipeline;

/// What `VICTORY_METAL` asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    Compute,
}

/// `VICTORY_METAL=compute` on, `0` (or any other value) off; unset: on
/// where victorymetal gives a Metal device ([`super::metal_defaults`]).
pub(crate) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let set = std::env::var("VICTORY_METAL").ok();
        let on = super::metal_defaults::metal_compute(set.as_deref(), super::metal_defaults::metal_by_default());
        match (on, set.as_deref().map(str::trim)) {
            (true, Some("compute")) => tracing::warn!("VICTORY_METAL=compute: compute dispatches run on Metal"),
            (true, _) => tracing::info!("Metal path by default (VICTORY_METAL unset): compute dispatches run on Metal"),
            (false, Some(other)) if !other.is_empty() && other != "0" => {
                tracing::warn!(value = other, "VICTORY_METAL: unknown value, Metal stays off");
            }
            (false, _) => {}
        }
        if on { Mode::Compute } else { Mode::Off }
    })
}

/// The runtime's answer to where a title range's physical pages are
/// mapped for good ([`victory_metal::chunks::Alias`]); set once at start.
static PHYSICAL_ALIAS: OnceLock<fn(u64, u64) -> Option<u64>> = OnceLock::new();

/// Registers [`PHYSICAL_ALIAS`] (xmem, before the first draw). It may take
/// the runtime's page-table lock: it must not call back into the GPU side.
pub fn set_physical_alias(f: fn(u64, u64) -> Option<u64>) {
    let _ = PHYSICAL_ALIAS.set(f);
}

fn physical_alias(va: u64, len: u64) -> Option<u64> {
    PHYSICAL_ALIAS.get().and_then(|f| f(va, len))
}

/// The runtime's contiguous mapping of the physical pages behind a title
/// range that runs across views of pages that do not follow on
/// ([`victory_metal::chunks::Mirror`]); set once at start.
static PHYSICAL_MIRROR: OnceLock<fn(u64, u64) -> Option<(u64, u64, u64)>> = OnceLock::new();

/// Registers [`PHYSICAL_MIRROR`] (xmem). Same rules as
/// [`set_physical_alias`]: no call back into the GPU side.
pub fn set_physical_mirror(f: fn(u64, u64) -> Option<(u64, u64, u64)>) {
    let _ = PHYSICAL_MIRROR.set(f);
}

fn physical_mirror(va: u64, len: u64) -> Option<(u64, u64, u64)> {
    PHYSICAL_MIRROR.get().and_then(|f| f(va, len))
}

/// Held from a command buffer's commit to its completion, and by every
/// residency-set wiring and commit: wiring never runs while the GPU executes
/// work of this backend. A residency-set commit (wiring a 16 MiB span of a
/// persistent alias view, no remap near) stuck in the kernel
/// (`IOGPUResourceGroupUpdateResources`) and the game could not exit,
/// stage-r-budget8k2-20261128-115816; the four such runs all had long
/// multi-operation command buffers in flight. Lock order: the mapping gate,
/// then this; never the reverse.
pub(super) static IN_FLIGHT: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Held while title memory is wrapped and wired ([`victory_metal::chunks::Gate`]):
/// the readers' side of the runtime's mapping gate, which xmem holds as a
/// writer while it changes mappings. Each wiring is logged first (rate
/// limited), so a stall in the kernel names its range.
fn wiring_gate(start: u64, len: u64, aliased: bool) -> Box<dyn std::any::Any> {
    static LINES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = LINES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if n <= 2000 || n.is_power_of_two() {
        tracing::info!(n, at = format_args!("{start:#x}"), mb = len >> 20, kb = len >> 10, aliased, "Metal: wiring title memory");
    }
    // Fields drop in order: the timeline's commits resume first.
    // The split scope drops last: the whole wiring counts as residency.
    struct Wiring(
        #[allow(dead_code)] Option<victory_metal::exec::GpuIdle<'static>>,
        #[allow(dead_code)] crate::watch::Reading,
        #[allow(dead_code)] std::sync::MutexGuard<'static, ()>,
        #[allow(dead_code)] super::metal_split::Scope,
    );
    impl std::ops::Drop for Wiring {
        fn drop(&mut self) {
            metal_phase::after_wait();
        }
    }
    let split = super::metal_split::scope(super::metal_split::B::Residency);
    let t = std::time::Instant::now();
    let reading = crate::watch::title_memory_reading_range(start as usize, len as usize);
    super::metal_mirrors::note_gate_wait("wiring", "mapping gate", t.elapsed());
    metal_phase::here(Phase::WaitForGpuIdle);
    let t = std::time::Instant::now();
    let flight = IN_FLIGHT.lock().unwrap_or_else(|e| e.into_inner());
    super::metal_mirrors::note_gate_wait("wiring", "IN_FLIGHT", t.elapsed());
    let t = std::time::Instant::now();
    let timeline = super::metal_exec::gpu_idle_for_wiring();
    super::metal_mirrors::note_gate_wait("wiring", "timeline idle", t.elapsed());
    metal_phase::here(Phase::WireTitleMemory);
    Box::new(Wiring(timeline, reading, flight, split))
}

/// Persistent views of physical-page sections the runtime made, to be wired
/// whole at the next safe point. On by default
/// (`VICTORY_METAL_PREWIRE_SECTIONS=0` turns it off): every stuck exit came
/// from wiring during play, and this leaves one wiring per section instead
/// of one per span. Sections past the backend's prewire cap get spans as before.
static PREWIRE: std::sync::Mutex<Vec<(u64, u64)>> = std::sync::Mutex::new(Vec::new());

fn prewire_sections() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_METAL_PREWIRE_SECTIONS").as_deref() != Ok("0"))
}

/// The runtime made a physical-page section with a never-remapped view at
/// `[at, at+len)` (xmem). Logged (count and total: how much wiring every
/// section whole would pin); queued for [`MetalBackend::prewire_pending`]
/// when `VICTORY_METAL_PREWIRE_SECTIONS=1`. Runs in the runtime's
/// allocation path: it only records.
pub fn title_memory_persistent(at: usize, len: usize) {
    static COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    static BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    let total = BYTES.fetch_add(len as u64, std::sync::atomic::Ordering::Relaxed) + len as u64;
    if n <= 64 || n.is_power_of_two() {
        tracing::info!(n, at = format_args!("{at:#x}"), mb = len >> 20, total_mb = total >> 20, "Metal: a persistent section view");
    }
    if prewire_sections() {
        PREWIRE.lock().unwrap_or_else(|e| e.into_inner()).push((at as u64, len as u64));
    }
}

/// A section's persistent view at `[at, at+len)` is about to be unmapped
/// (xmem frees the section). A prewired buffer over it would then show
/// unmapped memory: warned, counted (not handled yet). Only try-locks
/// `chunks` (the runtime's free path may hold its own locks).
pub fn title_memory_persistent_gone(at: usize, len: usize) {
    PREWIRE.lock().unwrap_or_else(|e| e.into_inner()).retain(|&(a, _)| a != at as u64);
    static GONE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let resident = BACKEND.get().and_then(|b| b.as_ref()).and_then(|m| m.chunks.try_lock().ok())
        .map(|c| c.is_span(at as u64, len as u64));
    if resident != Some(false) {
        let n = GONE.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        tracing::warn!(n, at = format_args!("{at:#x}"), mb = len >> 20, resident = ?resident,
            "Metal: a section freed while its prewired buffer may still be resident");
    }
}

impl MetalBackend {
    /// Wires the queued persistent views whole ([`title_memory_persistent`]),
    /// before a batch encodes: inside the mapping gate and [`IN_FLIGHT`]
    /// (the chunks gate), never while this backend's GPU work runs.
    pub(crate) fn prewire_pending(&self) {
        let pending = std::mem::take(&mut *PREWIRE.lock().unwrap_or_else(|e| e.into_inner()));
        if pending.is_empty() {
            return;
        }
        let _split = super::metal_split::scope(super::metal_split::B::Residency);
        let mut chunks = self.chunks();
        for (at, len) in pending {
            if chunks.stats.prewired_bytes.saturating_add(len) > self.prewire_cap {
                tracing::info!(at = format_args!("{at:#x}"), mb = len >> 20, prewired_mb = chunks.stats.prewired_bytes >> 20,
                    "Metal: a persistent section view left to spans (prewire cap)");
                continue;
            }
            let ok = chunks.prewire(at, len);
            tracing::info!(at = format_args!("{at:#x}"), mb = len >> 20, ok, prewired_mb = chunks.stats.prewired_bytes >> 20, "Metal: a persistent section view wired whole");
        }
    }
}

/// Counts mapping changes. Recorded Metal lists can still contain old GPU
/// addresses, so the post-map notification cannot safely re-wrap memory.
pub(crate) fn title_memory_remapped(at: u64, len: u64) {
    static CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if n == 1 && std::env::var("VICTORY_METAL_REWRAP").is_ok_and(|v| v == "1") {
        tracing::warn!("VICTORY_METAL_REWRAP is disabled; pre-remap GPU quiescence is not wired up");
    }
    if n.is_power_of_two() {
        tracing::info!(calls = n, at = format_args!("{at:#x}"), len, "Metal: title memory remapped");
    }
    super::metal_texture::note_remap_partial(at, len);
    super::metal_slot_cache::stale();
    prep::remapped(at, len);
    // Counted only, and never waited for: the runtime calls this holding
    // its page table, which span lookups take under `chunks`.
    if let Some(Some(m)) = BACKEND.get()
        && let Ok(mut chunks) = m.chunks.try_lock()
    {
        chunks.note_remap(at, len);
    }
}

impl MetalBackend {
    /// The no-copy wrappers of title memory.
    pub(crate) fn chunks(&self) -> std::sync::MutexGuard<'_, Chunks> {
        self.chunks.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// Why dispatches did not run on Metal, counted for the log.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Drop {
    Ran,
    NoBackend,
    NoPipeline,
    MemoryDirectory,
    UserDataLayout,
    SlotMissing,
    SlotTyped,
    SlotUnmapped,
}

/// Empty slots by the kind of view (texture SRV, texture UAV, placed
/// texture, console sampler, D3D12 sampler refused, other).
static EMPTY: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

fn empty_kind(view: &crate::descriptor::View) -> usize {
    use crate::descriptor::View;
    match view {
        View::Shader(..) => 0,
        View::Unordered(..) => 1,
        View::Placed(..) => 2,
        View::ConsoleSampler(_) => 3,
        View::Sampler(_) => 4,
        View::Constant(..) => 5,
    }
}

static COUNTS: [std::sync::atomic::AtomicU64; 8] = [const { std::sync::atomic::AtomicU64::new(0) }; 8];

/// Counts one outcome; every 2^k dispatches (from 64Ki on) logs the totals.
pub(crate) fn count(what: Drop) {
    use std::sync::atomic::Ordering::Relaxed;
    COUNTS[what as usize].fetch_add(1, Relaxed);
    static ALL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = ALL.fetch_add(1, Relaxed) + 1;
    if n >= 1 << 16 && n.is_power_of_two() {
        let c: Vec<u64> = COUNTS.iter().map(|c| c.load(Relaxed)).collect();
        tracing::info!(
            dispatches = n,
            ran = c[0],
            no_backend = c[1],
            no_pipeline = c[2],
            memory_directory = c[3],
            user_data_layout = c[4],
            slot_missing = c[5],
            slot_typed = c[6],
            slot_unmapped = c[7],
            empty_texture_srv = EMPTY[0].load(Relaxed),
            empty_texture_uav = EMPTY[1].load(Relaxed),
            empty_placed = EMPTY[2].load(Relaxed),
            empty_console_sampler = EMPTY[3].load(Relaxed),
            empty_sampler_refused = EMPTY[4].load(Relaxed),
            empty_other = EMPTY[5].load(Relaxed),
            "Metal compute: outcomes so far (slot_* count dispatches that ran with an empty heap slot)"
        );
    }
}

/// A title pipeline as a Metal compute pipeline.
pub(crate) struct MetalCompute {
    pub(crate) cost_ns: std::sync::atomic::AtomicU64,
    /// The title pipeline's name, as logged.
    pub(crate) name: String,
    pub(crate) pso: ComputePipeline,
    pub(crate) threadgroup: [u64; 3],
    /// An empty top-level argument buffer of its root signature.
    pub(crate) top_level: TopLevel,
}

/// One compute dispatch as recorded into a title list: everything resolved
/// at record time (root arguments are, as on the console), run when the
/// list is submitted ([`MetalBackend::run`]).
pub(crate) struct MetalCmd {
    pub(crate) pso: Arc<MetalCompute>,
    pub(crate) heap: Option<Buffer>,
    pub(crate) sampler_heap: Option<Buffer>,
    pub(crate) top: Vec<u8>,
    pub(crate) groups: [u64; 3],
    /// One-view tables: (offset in `top` of the table's address, its one
    /// entry), written into the submission's table ring when run.
    pub(crate) tables: Vec<(u32, DescriptorEntry)>,
    pub(crate) loop_counts: Option<[(u64, Buffer, u64); 2]>,
    /// A title barrier (or the start of its list, or a command that orders
    /// like one) comes between this dispatch and the one recorded before it.
    /// The execution timeline encodes dispatches without one concurrently;
    /// [`MetalBackend::run`] puts a barrier between all of them anyway.
    pub(crate) after_barrier: bool,
}

pub(crate) fn want_loop_counts(name: &str) -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    name.contains("a1f6cdf8874960a9")
        && *ON.get_or_init(|| std::env::var_os("VICTORY_METAL_TRACE_LOOP_COUNTS").is_some_and(|s| s == "1"))
}

impl MetalBackend {
    pub(crate) fn a1f6_loop_counts(&self, handle: u64, base: u32) -> Option<[(u64, Buffer, u64); 2]> {
        use super::metal_views::{placed_address, srv_window};
        use crate::descriptor::{View, view};
        let (address, window) = match view(handle)? {
            View::Placed(false, resource, desc) if resource[0] == 1 =>
                (placed_address(&desc), srv_window(&desc[..10])?),
            View::Shader(resource, Some(desc)) =>
                (crate::resource::buffer_bytes(resource as crate::object::This)?.0 as u64, srv_window(&desc)?),
            _ => return None,
        };
        let mut chunks = self.chunks();
        let [first, second] = work::a1f6_count_offsets(base, window.bytes)?;
        let mut at = |offset| {
            let va = address.checked_add(window.offset)?.checked_add(offset)?;
            let (buffer, offset) = chunks.window_buffer(va, 4)?;
            Some((va, buffer, offset))
        };
        Some([at(first)?, at(second)?])
    }
}

/// One indirect compute dispatch as recorded into a title list.
pub(crate) struct MetalDispatchIndirect {
    pub(crate) pso: Arc<MetalCompute>,
    pub(crate) heap: Option<Buffer>,
    pub(crate) sampler_heap: Option<Buffer>,
    pub(crate) top: Vec<u8>,
    pub(crate) tables: Vec<(u32, DescriptorEntry)>,
    pub(crate) records: Buffer,
    pub(crate) records_offset: u64,
    pub(crate) stride: u32,
    pub(crate) max: u32,
    pub(crate) count: Option<(Buffer, u64)>,
    /// Title addresses of the records and the count (diagnostics).
    pub(crate) records_va: u64,
    pub(crate) count_va: Option<u64>,
    /// Where in `top` the program reads its first group's number: the
    /// dispatch is cut in segments ([`victory_metal::indirect::DispatchSegments`]).
    pub(crate) group_base_at: Option<usize>,
}

/// What a title list records for Metal, in its order.
pub(crate) enum MetalOp {
    Dispatch(MetalCmd),
    DispatchIndirect(MetalDispatchIndirect),
    Draw(super::metal_draw::MetalDraw),
    Clear(super::metal_draw::MetalClear),
    Copy(super::metal_draw::MetalTexCopy),
    FloatRowReadback { src: victory_metal::texture::Texture, _owner: Option<Arc<super::metal_texture::MetalTexture>>, dst: Buffer, offset: u64, width: u32 },
    BufferCopy { dst: usize, src: usize, bytes: usize },
    Resolve(super::metal_draw::MetalResolve),
    /// The stand-in for the probes' indirect light, after their resolve
    /// (`VICTORY_AMBIENT=constant:<level>`, [`super::metal_ambient`]).
    Ambient(super::metal_ambient::MetalAmbient),
}

/// Stage 4: where [`MetalBackend::encode_external`] encodes (the timeline's
/// command buffer and ring region) and what
/// it leaves for after completion.
pub(crate) struct External {
    pub(crate) cb: victory_metal::CommandBuffer,
    pub(crate) ring_buffer: Buffer,
    /// Where the region starts in `ring_buffer`, its CPU address and bytes.
    pub(crate) ring_offset: u64,
    pub(crate) ring_cpu: *mut u8,
    pub(crate) ring_len: usize,
    pub(crate) done: Option<Deferred>,
}

/// The indirect clamp count and traces of an externally encoded chunk, to
/// report once its command buffer completed ([`Deferred::report`]).
pub(crate) struct Deferred {
    counter: Option<victory_metal::indirect::ClampCounter>,
    traces: Vec<(usize, String, victory_metal::indirect::IndirectTrace)>,
    batch: u64,
}

impl Deferred {
    pub(crate) fn report(mut self, cb: &victory_metal::CommandBuffer, ops: &[Arc<MetalOp>]) {
        work::report(cb, self.counter.take(), self.batch, &mut self.traces, ops);
    }
}

/// Ring space `run_batch` uses for `ops`: (entries, of which one-view table
/// entries).
fn ring_need(ops: &[Arc<MetalOp>]) -> (usize, usize) {
    use super::metal_draw::DrawKind;
    let entry = size_of::<DescriptorEntry>();
    let mut tables = 0usize;
    let mut blob = 0usize;
    for op in ops {
        match &**op {
            MetalOp::Dispatch(c) => tables += c.tables.len(),
            MetalOp::DispatchIndirect(c) => tables += c.tables.len(),
            MetalOp::Draw(d) => {
                for s in &d.stages {
                    tables += s.tables.len();
                    blob += s.top.len().next_multiple_of(256);
                }
                blob += if d.pso.geometry.is_some() { 1536 } else { 512 };
                if let DrawKind::Generated { indices, .. } = &d.kind {
                    blob += (indices.len() * 4).next_multiple_of(256);
                }
            }
            MetalOp::BufferCopy { .. } | MetalOp::Clear(_) | MetalOp::Copy(_) | MetalOp::FloatRowReadback { .. } | MetalOp::Resolve(_) | MetalOp::Ambient(_) => {}
        }
    }
    (tables + blob.div_ceil(entry) + 256 / entry + 1, tables)
}

/// Serialize every backend command buffer through completion and the fuse.
/// This cannot interrupt a command buffer which has already been submitted.
pub(crate) fn submit_checked(
    cb: &victory_metal::CommandBuffer,
    ops: &[Arc<MetalOp>],
    has_work: bool,
    label: &'static str,
) -> victory_metal::Result<()> {
    completion::submit(cb, ops, has_work, label)
}

fn complete_checked(
    cb: &victory_metal::CommandBuffer,
    ops: &[Arc<MetalOp>],
    has_work: bool,
    label: &'static str,
) -> victory_metal::Result<()> {
    let encoded = cb.encoded_work();
    let command = cb.handle();
    work::report_large(label, encoded);
    let estimated_ns = work::reservation(ops);
    metal_phase::here(Phase::WaitForResidency);
    let split = super::metal_split::scope(super::metal_split::B::GpuWait);
    let flight = IN_FLIGHT.lock().unwrap_or_else(|e| e.into_inner());
    metal_phase::here(Phase::Commit);
    if !fuse::commit_if_open(cb) {
        return Err(victory_metal::Error("Metal safety stop already tripped".into()));
    }
    let watch = inflight::watch(ops, label, estimated_ns, encoded);
    metal_phase::here(Phase::WaitForCommandBuffer);
    let result = cb.wait();
    drop(flight);
    drop(split);
    metal_phase::after_wait();
    #[cfg(test)]
    let result = result.and_then(|()| if completion::INJECT_TIMEOUT.swap(false, std::sync::atomic::Ordering::AcqRel) {
        Err(victory_metal::Error("injected system timeout after bounded GPU completion".into()))
    } else { Ok(()) });
    drop(watch);
    if let Err(e) = result {
        fuse::stop();
        diag::report(label, command as usize, || inflight::describe(ops));
        tracing::error!(%label, command, error = %e, ops = %inflight::describe(ops), ?encoded, "Metal safety stop: submission failed");
        return Err(e);
    }
    let gpu_ns = cb.gpu_time_ns();
    tracing::debug!(%label, command, ops = ops.len(), estimated_ns, gpu_ns, ?encoded, "Metal: command buffer completed");
    let limit_ns = fuse::limit_ns();
    if (has_work || !ops.is_empty() || encoded != Default::default()) && fuse::unsafe_timing(gpu_ns, limit_ns) {
        fuse::stop();
        diag::report(label, command as usize, || inflight::describe(ops));
        tracing::error!(%label, command, gpu_ns, limit_ns, ops = %inflight::describe(ops), ?encoded, "Metal safety stop: submission failed");
        return Err(victory_metal::Error("Metal safety stop: unsafe GPU duration".into()));
    }
    diag::report(label, command as usize, || inflight::describe(ops));
    #[cfg(test)]
    diag::LAST_GPU_NS.store(gpu_ns, std::sync::atomic::Ordering::Relaxed);
    diag::GPU_NS_TOTAL.fetch_add(gpu_ns, std::sync::atomic::Ordering::Relaxed);
    diag::GPU_BUFFERS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    work::observe(ops, victory_metal::exec::Observed { gpu_ns, estimate_ns: 0, shared: 1 });
    work::gpu_busy(gpu_ns, ops);
    if super::metal_split::on() {
        let (start, end) = cb.gpu_interval_ns();
        super::metal_split::gpu(start, end);
    }
    Ok(())
}

/// The execution timeline's command buffers in the periodic GPU busy line.
pub(crate) fn timeline_gpu_busy(gpu_ns: u64) {
    work::gpu_busy_as(gpu_ns, 0, Some("timeline"));
}

/// A residency commit that took longer than `VICTORY_METAL_RESIDENCY_LOG_MS`
/// (default 1000), each step on its own: the mapping gate, `IN_FLIGHT`, the
/// timeline going idle, and `commit()` (always on; a few clock reads per
/// commit).
fn residency_timing(total: std::time::Duration, steps: [std::time::Duration; 4], adds: u64, removes: u64, bytes: u64) {
    static MS: OnceLock<u64> = OnceLock::new();
    let limit = *MS.get_or_init(|| std::env::var("VICTORY_METAL_RESIDENCY_LOG_MS").ok().and_then(|v| v.parse().ok()).unwrap_or(1000));
    if total.as_millis() as u64 <= limit {
        return;
    }
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if n <= 200 || n.is_power_of_two() {
        let ms = |d: std::time::Duration| d.as_millis() as u64;
        let slowest = ["mapping gate", "IN_FLIGHT", "timeline idle", "commit"][(0..4).max_by_key(|&i| steps[i]).unwrap_or(0)];
        tracing::warn!(n, total_ms = ms(total), gate_ms = ms(steps[0]), in_flight_ms = ms(steps[1]), timeline_ms = ms(steps[2]),
            commit_ms = ms(steps[3]), slowest, adds, removes, mb = bytes >> 20, frame = crate::frame::current(),
            "Metal: slow residency commit (by step)");
    }
}

/// Whether the process-wide fuse has tripped (for the execution timeline).
pub(crate) fn fuse_tripped() -> bool {
    fuse::tripped()
}

/// The measured GPU time per command buffer that trips the fuse.
pub(crate) fn fuse_limit_ns() -> u64 {
    fuse::limit_ns()
}

pub(crate) fn stop_submissions(reason: &'static str) {
    fuse::stop();
    tracing::error!(%reason, "Metal safety stop: submission failed");
}

/// Memory for the one-view tables of a submission (resident, GPU reads it
/// in place); reused from the start by every submission, which is safe
/// because a submission is waited for before the next one runs.
struct Ring {
    buffer: Buffer,
    entries: *mut DescriptorEntry,
    capacity: usize,
}
// Only touched under the ring lock.
unsafe impl Send for Ring {}

pub(crate) struct MetalBackend {
    pub(crate) device: Device,
    pub(crate) queue: Queue,
    pub(crate) chunks: Mutex<Chunks>,
    prewire_cap: u64,
    /// By title pipeline object (its address); `None`: refused, not asked again.
    compute: super::metal_prebuild::Cache<usize, MetalCompute>,
    /// Metal view heaps (bind point 0), by title heap object.
    heaps: Mutex<HashMap<usize, MetalHeap>>,
    heap_allocations: super::metal_texture_budget::AllocationGate<usize>,
    /// Texture buffer views for typed buffer views, by (title address,
    /// bytes, DXGI format): the entry to write (it keeps the view alive).
    typed: Mutex<HashMap<(u64, u64, u32), (victory_metal::texture::Texture, DescriptorEntry)>>,
    /// Title textures by resource object (`None`: could not be made).
    pub(crate) textures: Mutex<HashMap<usize, Option<Arc<super::metal_texture::MetalTexture>>>>,
    pub(super) texture_allocations: super::metal_texture_budget::AllocationGate<usize>,
    /// T1.5 slice A: real-allocation texture entity budget (Deya012@1a1903ca).
    /// Stage 1 observe-only (`limit == 0`); a positive limit only soft-warns.
    pub(crate) texture_budget: Mutex<super::metal_texture_budget::TextureBudget>,
    /// T1.5 slice C: process-wide Metal allocated-size census (peak/steady).
    pub(crate) memory_census: Mutex<victory_metal::memory_census::MemoryCensus>,
    /// Throttle for emitting the `metal memory census` log line.
    pub(crate) memory_census_last_emit: Mutex<Option<std::time::Instant>>,
    /// Texture views by (texture, view description words, unordered): the
    /// view (kept alive) and its entry.
    pub(crate) views: Mutex<HashMap<super::metal_texture::TextureViewKey, (victory_metal::Object, DescriptorEntry)>>,
    pub(super) view_allocations: super::metal_texture_budget::AllocationGate<super::metal_texture::TextureViewKey>,
    /// The one-view tables' memory; the lock also serializes submissions.
    ring: Mutex<Option<Ring>>,
    /// Sampler states by their D3D12 description words.
    samplers: Mutex<HashMap<[u32; 13], (victory_metal::sampler::SamplerState, DescriptorEntry)>>,
    /// The sampler states by their Metal description: D3D12 descriptions
    /// that differ only in what Metal does not keep (the LOD bias, which
    /// goes in the entry; a compare function with comparison off) share
    /// one. Apple7 samples wrong past 1024 distinct samplers (F8/F9).
    sampler_states: Mutex<HashMap<[u32; 11], victory_metal::sampler::SamplerState>>,
    /// Resident tables of `DescriptorEntry`s for MSC's static samplers, keyed
    /// by serialized entries so identical static sampler sets share one buffer.
    static_sampler_tables: Mutex<HashMap<Vec<u8>, Buffer>>,
    /// The GPU detile kernels, compiled on first use (`None`: they failed).
    detiler: OnceLock<Option<super::metal_detile::Detiler>>,
    /// Graphics pipelines by (title pipeline object, rectangle emulation) (`None`: refused).
    pub(crate) graphics: super::metal_prebuild::Cache<(usize, bool), super::metal_draw::MetalGraphics>,
    /// Depth-stencil states by description.
    pub(crate) depth_stencils: Mutex<HashMap<victory_metal::render::DepthStencilDesc, victory_metal::render::DepthStencilState>>,
    /// Render target views in another pixel format, by (resource, format).
    pub(crate) target_views: Mutex<HashMap<(usize, u32), victory_metal::texture::Texture>>,
    /// Per-threadgroup scratch buffer for spilled wave64-on-wave32 helpers (`u249, space1`).
    wave_scratch: OnceLock<Option<Buffer>>,
    /// Shader diagnostic counters (`u248, space1`, [`diag`]).
    pub(crate) diag: OnceLock<Option<Buffer>>,
    /// Whether allocations have been added to `chunks.residency()` since the last `commit()`.
    residency_dirty: std::sync::atomic::AtomicBool,
    /// Batched CPU-detiled texture uploads waiting for a single command buffer.
    pub(crate) pending_uploads: Mutex<super::metal_texture::PendingUploads>,
    /// Fast-path count of pending batched uploads.
    pub(crate) uploads_pending: std::sync::atomic::AtomicUsize,
}

/// A title view heap as Metal Shader Converter descriptor entries, in
/// memory of our own the GPU reads in place. Slots are refreshed when
/// written via [`note_slot_dirty`] / [`MetalBackend::sync_heap`] and on bind
/// via [`MetalBackend::refresh_slot`].
pub(crate) struct MetalHeap {
    pub(crate) buffer: Buffer,
    entries: *mut DescriptorEntry,
    count: u32,
    /// Entries the buffer holds: a view heap's `count` and then the run of
    /// title-memory views (`memory`, `slots() + 1` slots).
    capacity: u32,
    strides: Option<(Buffer, *mut u32)>,
}

// The entries and stride table are only written under the heaps lock.
unsafe impl Send for MetalHeap {}

/// Title descriptor slots written since the last [`MetalBackend::sync_heap`]:
/// `heap -> (index -> handle)`. Always a leaf lock.
static DIRTY_SLOTS: Mutex<Option<HashMap<usize, HashMap<u32, u64>>>> = Mutex::new(None);

pub(crate) fn note_slot_dirty(heap: usize, index: u32, handle: u64) {
    if mode() == Mode::Off || handle == 0 {
        return;
    }
    DIRTY_SLOTS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(HashMap::new)
        .entry(heap)
        .or_default()
        .insert(index, handle);
    slot_sync::RECORD_DIRTY.store(true, std::sync::atomic::Ordering::Release);
    super::metal_slot_cache::dirty(heap, index);
    prep::written(heap, index, handle);
}

pub(crate) fn forget_heap(heap: usize) {
    super::metal_slot_cache::stale();
    prep::heap_gone(heap);
    if let Some(map) = DIRTY_SLOTS.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        map.remove(&heap);
    }
    if let Some(Some(b)) = BACKEND.get() {
        let removed = b.heaps.lock().unwrap_or_else(|e| e.into_inner()).remove(&heap);
        if let Some(removed) = removed {
            super::metal_mirrors::heap_gone(heap, removed.buffer);
        }
    }
}

/// Metal objects of freed placed textures, kept until running work is done
/// with them: (when retired, out of the residency set yet, views, textures).
#[allow(clippy::type_complexity)]
static RETIRED: Mutex<Vec<(std::time::Instant, bool, Vec<victory_metal::Object>, Vec<Arc<super::metal_texture::MetalTexture>>)>> =
    Mutex::new(Vec::new());
pub(crate) static RETIRED_FREED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
// Cumulative charges removed by ordinary resource destruction, whose textures
// are not removed from residency by that path. Aliases may share allocations.
static FORGOTTEN_TEXTURES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static FORGOTTEN_TEXTURE_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Charged bytes in the retirement queue: still resident, held by another
/// Arc, and requested for removal from residency but not yet dropped.
fn retired_texture_census() -> (u64, u64, u64) {
    let retired = RETIRED.lock().unwrap_or_else(|e| e.into_inner());
    let (mut resident, mut held, mut removed) = (0u64, 0u64, 0u64);
    for (_, out, _, textures) in retired.iter() {
        for texture in textures {
            if *out {
                removed = removed.saturating_add(texture.bytes);
            } else {
                resident = resident.saturating_add(texture.bytes);
                if Arc::strong_count(texture) > 1 {
                    held = held.saturating_add(texture.bytes);
                }
            }
        }
    }
    (resident, held, removed)
}

/// Takes `resource`'s Metal texture and views out of the tables (before
/// the resource is released) into [`RETIRED`]; [`sweep_retired`] takes
/// them out of the residency set after 20 s once no other Arc holds them,
/// and lets them go after 30 s.
pub(crate) fn retire_resource_textures(resource: usize) {
    let Some(Some(b)) = BACKEND.get() else { return };
    let texture = b.textures.lock().unwrap_or_else(|e| e.into_inner()).remove(&resource).flatten();
    let mut objects = Vec::new();
    b.views.lock().unwrap_or_else(|e| e.into_inner()).retain(|k, v| {
        if k.0 == resource {
            objects.push(v.0.clone());
            false
        } else {
            true
        }
    });
    RETIRED.lock().unwrap_or_else(|e| e.into_inner()).push((std::time::Instant::now(), false, objects, texture.into_iter().collect()));
}

/// Retired Metal objects at least 20 s old leave the residency set once no
/// other Arc holds their textures; at 30 s they are let go (`placed_evict`'s
/// sweep, every 10 s).
pub(crate) fn sweep_retired() {
    let Some(Some(b)) = BACKEND.get() else { return };
    let mut retired = RETIRED.lock().unwrap_or_else(|e| e.into_inner());
    let mut handles = Vec::new();
    for (at, out, _, textures) in retired.iter_mut() {
        // A recorded operation may still hold the texture past the age gate.
        if !*out && at.elapsed().as_secs() >= 20
            && textures.iter().all(|texture| Arc::strong_count(texture) == 1)
        {
            *out = true;
            for t in textures.iter() {
                handles.push(t.texture.handle());
                if let Some(twin) = &t.twin {
                    handles.extend(twin.handles());
                }
            }
        }
    }
    if !handles.is_empty() {
        b.chunks().residency().remove(&handles);
        b.residency_dirty.store(true, std::sync::atomic::Ordering::Release);
    }
    let before = retired.len();
    let mut freed_bytes = 0u64;
    retired.retain(|(at, out, _, textures)| {
        if *out && at.elapsed().as_secs() >= 30 {
            for texture in textures {
                freed_bytes = freed_bytes.saturating_add(texture.bytes);
            }
            false
        } else {
            true
        }
    });
    if freed_bytes != 0 {
        b.note_texture_freed(freed_bytes);
    }
    RETIRED_FREED.fetch_add((before - retired.len()) as u64, std::sync::atomic::Ordering::Relaxed);
}

pub(crate) fn forget_resource(resource: usize) {
    super::metal_slot_cache::stale();
    prep::resource_gone(resource);
    super::metal_texture::forget_resource_textures(resource);
    let Some(Some(b)) = BACKEND.get() else { return };
    let removed_texture = b.textures.lock().unwrap_or_else(|e| e.into_inner()).remove(&resource);
    // T1.5 slice A: release the destroyed texture's charge (saturating).
    if let Some(Some(texture)) = removed_texture {
        FORGOTTEN_TEXTURES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        FORGOTTEN_TEXTURE_BYTES.fetch_add(texture.bytes, std::sync::atomic::Ordering::Relaxed);
        b.note_texture_freed(texture.bytes);
    }
    b.views.lock().unwrap_or_else(|e| e.into_inner()).retain(|k, _| k.0 != resource);
    b.target_views.lock().unwrap_or_else(|e| e.into_inner()).retain(|k, _| k.0 != resource);
}

static BACKEND: OnceLock<Option<MetalBackend>> = OnceLock::new();

#[path = "metal_memory.rs"]
pub(crate) mod memory;

/// T3 frame package: record one frame's compute work, replay it offline.
#[path = "metal_package.rs"]
pub(crate) mod package;

#[cfg(feature = "diagnostics")]
pub(crate) fn stall_locks() -> impl Iterator<Item = (&'static str, usize)> {
    // A stall may occur while the backend is starting. Do not wait for it.
    BACKEND.get().and_then(Option::as_ref).into_iter().flat_map(|b| [
        ("metal.chunks", std::ptr::from_ref(&b.chunks) as usize),
        ("metal.typed", std::ptr::from_ref(&b.typed) as usize),
    ])
}

/// Hook (`pipeline::make`): the host pipeline of title pipeline `title`
/// (owned by `owner`) was made: the Metal pipeline its first use would make
/// is queued on the prebuild workers ([`super::metal_prebuild`]). Only once
/// the backend runs (it is never started from here), and only while the
/// title pipeline is alive (its address names it in the caches).
pub(crate) fn prebuild(title: usize, owner: &Arc<crate::pipeline::make::Pending>) {
    if title == 0 || mode() == Mode::Off || !super::metal_prebuild::enabled() {
        return;
    }
    let m = {
        // Host pipelines made before the backend runs wait for it (M1: the
        // early list starts 0.7 s before the backend). Asked under the lock
        // the backend's start drains it under ([`prebuild_deferred`]).
        let mut deferred = DEFERRED.lock().unwrap_or_else(|e| e.into_inner());
        match BACKEND.get() {
            Some(Some(m)) => m,
            Some(None) => return,
            None => {
                deferred.push(Arc::downgrade(owner));
                HAS_DEFERRED.store(true, std::sync::atomic::Ordering::Release);
                return;
            }
        }
    };
    let Some(p) = owner.host() else { return };
    let alive = || owner.title() == title;
    let o = owner.clone();
    if p.compute {
        m.compute.offer(title, alive, move || m.build_compute(o.host()?));
    } else if super::metal_draw::draws_on() {
        let rects = super::metal_draw::draws_rects(p);
        m.graphics.offer((title, rects), alive, move || m.build_graphics(o.host()?, rects));
    }
}

/// Host pipelines made before the backend ran, to prebuild once it runs.
static DEFERRED: Mutex<Vec<std::sync::Weak<crate::pipeline::make::Pending>>> = Mutex::new(Vec::new());
static HAS_DEFERRED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Prebuilds what waited for the backend (after it started).
fn prebuild_deferred() {
    let waiting = std::mem::take(&mut *DEFERRED.lock().unwrap_or_else(|e| e.into_inner()));
    HAS_DEFERRED.store(false, std::sync::atomic::Ordering::Release);
    let n = waiting.len();
    for owner in waiting.iter().filter_map(std::sync::Weak::upgrade) {
        prebuild(owner.title(), &owner);
    }
    tracing::info!(pipelines = n, "Metal pipeline prebuild: host pipelines made before the backend started, queued");
}

/// Hook (title pipeline released): its address may name another pipeline
/// next, so what the caches keep under it goes (only while prebuilding is
/// on, which may queue pipelines of title pipelines never drawn with).
pub(crate) fn prebuild_forget(title: usize) {
    if title == 0 || !super::metal_prebuild::enabled() {
        return;
    }
    let Some(Some(m)) = BACKEND.get() else { return };
    m.compute.forget(&[title]);
    m.graphics.forget(&[(title, false), (title, true)]);
}

/// The backend, made on first use when [`mode`] is not `Off`.
pub(crate) fn backend() -> Option<&'static MetalBackend> {
    let b = BACKEND
        .get_or_init(|| {
            if mode() == Mode::Off {
                return None;
            }
            match MetalBackend::new() {
                Ok(b) => {
                    tracing::info!(device = %b.device.name(), "Metal backend ready");
                    Some(b)
                }
                Err(e) => {
                    tracing::error!(error = %e, "Metal backend could not start (is victorymetal installed in this wine?)");
                    None
                }
            }
        })
        .as_ref();
    if HAS_DEFERRED.load(std::sync::atomic::Ordering::Relaxed) {
        prebuild_deferred();
    }
    b
}

impl MetalBackend {
    fn new() -> victory_metal::Result<Self> {
        if !victory_metal::sys::available() {
            return Err(victory_metal::Error("victorymetal.dll is not installed in this wine".into()));
        }
        let _pool = victory_metal::Pool::new();
        let device = Device::first()?;
        super::metal_archive::open(&device);
        let mut chunks = Chunks::sparse(&device)?;
        let automatic = std::env::var("VICTORY_METAL_AUTO_BUDGET").as_deref() == Ok("1");
        // Sample before any title wrappers are wired; their caps account for them separately.
        let working_set = automatic.then(|| WorkingSet {
            recommended: device.recommended_max_working_set_size(),
            startup_allocated: device.current_allocated_size(),
        });
        let read_cap = |name| std::env::var(name).ok().as_deref().and_then(parse_cap_mib);
        let prewire_override = if prewire_sections() {
            read_cap("VICTORY_METAL_PREWIRE_CAP_MB")
        } else {
            Some(0)
        };
        let budgets = Budgets::new(
            working_set,
            prewire_override,
            read_cap("VICTORY_METAL_SPAN_CAP_MB"),
        );
        tracing::info!(
            automatic,
            recommended_mib = ?working_set.and_then(|s| s.recommended).map(|n| n >> 20),
            startup_allocated_mib = ?working_set.and_then(|s| s.startup_allocated).map(|n| n >> 20),
            prewire_cap_mib = budgets.prewire >> 20,
            span_cap_mib = budgets.span >> 20,
            "Metal: title memory wrapper budgets"
        );
        // T1.5 slice A (Deya012@1a1903ca): Metal texture entity budget. Stage 1
        // defaults to observe-only (limit 0); VICTORY_METAL_TEXTURE_BUDGET_MB
        // opts into the soft WARN cap. The suggested value is logged for the
        // future default, but is not enforced until a run measures `live`.
        let texture_budget_limit = std::env::var("VICTORY_METAL_TEXTURE_BUDGET_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map(|mb| mb.saturating_mul(1 << 20))
            .unwrap_or(0);
        let texture_budget_suggested = super::metal_texture_budget::suggested_texture_budget(
            device.recommended_max_working_set_size().unwrap_or(0),
            0,
        );
        tracing::info!(
            texture_budget_limit_mb = texture_budget_limit >> 20,
            texture_budget_suggested_mb = texture_budget_suggested >> 20,
            "Metal texture entity budget"
        );
        chunks.span_cap = budgets.span;
        chunks.alias = Some(physical_alias);
        chunks.mirror = Some(physical_mirror);
        chunks.gate = Some(wiring_gate);
        super::metal_mirrors::configure(&mut chunks);
        let queue = device.new_queue(64)?;
        queue.add_residency_set(chunks.residency());
        Ok(Self {
            device,
            queue,
            chunks: Mutex::new(chunks),
            prewire_cap: budgets.prewire,
            compute: Default::default(),
            heaps: Mutex::new(HashMap::new()),
            heap_allocations: Default::default(),
            typed: Mutex::new(HashMap::new()),
            samplers: Mutex::new(HashMap::new()),
            sampler_states: Mutex::new(HashMap::new()),
            static_sampler_tables: Mutex::new(HashMap::new()),
            detiler: OnceLock::new(),
            graphics: Default::default(),
            depth_stencils: Mutex::new(HashMap::new()),
            target_views: Mutex::new(HashMap::new()),
            wave_scratch: OnceLock::new(),
            diag: OnceLock::new(),
            residency_dirty: std::sync::atomic::AtomicBool::new(false),
            pending_uploads: Mutex::new(Default::default()),
            uploads_pending: std::sync::atomic::AtomicUsize::new(0),
            ring: Mutex::new(None),
            textures: Mutex::new(HashMap::new()),
            texture_allocations: Default::default(),
            texture_budget: Mutex::new(super::metal_texture_budget::TextureBudget::new(texture_budget_limit)),
            memory_census: Mutex::new(victory_metal::memory_census::MemoryCensus::new()),
            memory_census_last_emit: Mutex::new(None),
            views: Mutex::new(HashMap::new()),
            view_allocations: Default::default(),
        })
    }

    pub(crate) fn add_resident(&self, handles: &[victory_metal::sys::obj_handle_t]) {
        if handles.is_empty() {
            return;
        }
        let chunks = self.chunks();
        chunks.residency().add(handles);
        self.residency_dirty.store(true, std::sync::atomic::Ordering::Release);
    }

    /// Defer residency removals to the next [`MetalBackend::commit_residency`].
    /// Consecutive releases of the same handle are coalesced into one
    /// `removeAllocations` batch inside [`Chunks::commit_all`] (T1.5 slice B,
    /// starsix55@8cdc79fa remove-side merge). The caller must only release an
    /// allocation after all submitted/recorded work that reads it is done;
    /// the quiesced invalidation path ([`Chunks::invalidate_quiesced`]) still
    /// removes immediately and is not routed through this queue.
    pub(crate) fn remove_resident(&self, handles: &[victory_metal::sys::obj_handle_t]) {
        if handles.is_empty() {
            return;
        }
        let mut chunks = self.chunks();
        chunks.remove_resident(handles);
        self.residency_dirty.store(true, std::sync::atomic::Ordering::Release);
    }

    /// T1.5 slice C: sample the device Metal allocated size into the census and
    /// emit a stable `metal memory census` line at most every ~2 s. Best-effort:
    /// when the shim does not expose `currentAllocatedSize`, no sample/line is
    /// produced (the Python parser still handles a missing census section).
    pub(crate) fn sample_memory_census(&self) {
        let now = std::time::Instant::now();
        let emit = {
            let mut last = self.memory_census_last_emit.lock().unwrap_or_else(|e| e.into_inner());
            match *last {
                None => {
                    *last = Some(now);
                    true
                }
                Some(prev) if now.duration_since(prev) >= std::time::Duration::from_secs(2) => {
                    *last = Some(now);
                    true
                }
                _ => false,
            }
        };
        let Some(allocated) = self.device.current_allocated_size() else {
            return;
        };
        let mut census = self.memory_census.lock().unwrap_or_else(|e| e.into_inner());
        census.record(allocated);
        if emit {
            let recommended = self.device.recommended_max_working_set_size();
            let (texture_live, texture_limit) = {
                let budget = self.texture_budget.lock().unwrap_or_else(|e| e.into_inner());
                (budget.live, budget.limit)
            };
            let forgotten_textures = FORGOTTEN_TEXTURES.load(std::sync::atomic::Ordering::Relaxed);
            let forgotten_bytes = FORGOTTEN_TEXTURE_BYTES.load(std::sync::atomic::Ordering::Relaxed);
            let (retiring_resident, retiring_held, retiring_removed) = retired_texture_census();
            tracing::info!(
                "{} texture_entity_live_bytes={texture_live} texture_entity_limit_bytes={texture_limit} texture_forgotten_count={forgotten_textures} texture_forgotten_charge_bytes={forgotten_bytes} texture_retiring_resident_bytes={retiring_resident} texture_retiring_held_bytes={retiring_held} texture_retiring_removal_requested_bytes={retiring_removed}",
                census.format_line(recommended)
            );
        }
    }

    /// Commits what was added to the residency set: this backend's own
    /// buffers ([`MetalBackend::add_resident`]) and the spans whose commit
    /// waited for the batch (batched wiring), in one commit. Each wait for
    /// the gates and the commit itself are timed (slow ones logged).
    pub(crate) fn commit_residency(&self) {
        use super::metal_mirrors::{note_gate_wait, set_waiter};
        let mut chunks = self.chunks();
        let dirty = self.residency_dirty.swap(false, std::sync::atomic::Ordering::AcqRel);
        let (adds, bytes) = chunks.pending();
        let removes = chunks.pending_removes_count();
        if !dirty && adds == 0 && removes == 0 {
            return;
        }
        let _split = super::metal_split::scope(super::metal_split::B::Residency);
        set_waiter("residency commit (batch)");
        // Each step timed (V0b X3 stuck here for ~20 s: which one?), and
        // published as a host phase while it waits, so the hang watch names
        // the step if it never returns.
        let start = std::time::Instant::now();
        // Wires what was added: never while xmem changes mappings.
        let gate_phase = metal_phase::within(Phase::ResidencyGate);
        let _gate = crate::watch::title_memory_reading();
        drop(gate_phase);
        let gate = start.elapsed();
        note_gate_wait("residency commit", "mapping gate", gate);
        let t = std::time::Instant::now();
        let flight_phase = metal_phase::within(Phase::ResidencyInFlight);
        let _flight = IN_FLIGHT.lock().unwrap_or_else(|e| e.into_inner());
        drop(flight_phase);
        let in_flight = t.elapsed();
        note_gate_wait("residency commit", "IN_FLIGHT", in_flight);
        let t = std::time::Instant::now();
        let timeline_phase = metal_phase::within(Phase::ResidencyTimeline);
        let _timeline = super::metal_exec::gpu_idle_for_wiring();
        drop(timeline_phase);
        let timeline = t.elapsed();
        note_gate_wait("residency commit", "timeline idle", timeline);
        // One commit for the batch's spans, our own buffers and the coalesced
        // removals (remove side flushed first inside commit_all).
        let t = std::time::Instant::now();
        let commit_phase = metal_phase::within(Phase::ResidencyCommit);
        let what = if adds != 0 {
            "batch"
        } else if removes != 0 {
            "remove batch"
        } else {
            "own buffers"
        };
        chunks.commit_all(what, u64::from(dirty));
        drop(commit_phase);
        let commit = t.elapsed();
        set_waiter("");
        let ns = |d: std::time::Duration| d.as_nanos() as u64;
        super::metal_split::residency([ns(gate), ns(in_flight), ns(timeline), ns(commit)]);
        residency_timing(start.elapsed(), [gate, in_flight, timeline, commit], adds, removes, bytes);
        // T1.5 slice C: best-effort device allocated-size census (peak/steady).
        self.sample_memory_census();
    }

    /// Retires mirror spans nobody holds (`VICTORY_METAL_MIRROR_EVICT=1`),
    /// between batches: before this batch encodes, with no GPU work in
    /// flight (the retire gate).
    pub(crate) fn retire_mirrors(&self) {
        if super::metal_mirrors::evict_on() {
            super::metal_mirrors::retire(&mut self.chunks());
        }
    }

    /// The Metal pipeline for title compute pipeline `key` (its object's
    /// address), made from its host pipeline's translated shader on first
    /// use. `None` if Metal Shader Converter or Metal refused it.
    pub(crate) fn compute_pipeline(&self, key: usize, p: &HostPipeline) -> Option<Arc<MetalCompute>> {
        self.compute.get_or_build(key, || self.build_compute(p)).0
    }

    /// Makes the Metal pipeline of a compute pipeline (at its first use or
    /// on a prebuild worker): timed, logged if refused, its source kept for
    /// frame packages.
    pub(crate) fn build_compute(&self, p: &HostPipeline) -> Option<Arc<MetalCompute>> {
        let started = std::time::Instant::now();
        let made = {
            let _split = super::metal_split::scope(super::metal_split::B::Compile);
            self.make_compute(p)
        };
        super::metal_draw::compile_timing::note(3, started.elapsed(), &p.name);
        super::metal_archive::tick();
        if let Err(e) = &made {
            tracing::warn!(pipeline = %p.name, error = %e, "no Metal pipeline for a compute pipeline");
        }
        let made = made.ok().map(Arc::new);
        package::note_compute(&made, p);
        super::metal_trace::note_pipeline(p);
        made
    }

    /// Runs what one submission recorded, in order, in one command buffer
    /// (dispatches in compute passes with a barrier between them, runs of
    /// draws to the same targets in one render pass each, clears as passes
    /// of their own) and waits for it: the title's fences may be signalled
    /// after this returns. False if it failed.
    pub(crate) fn run(&self, ops: &[Arc<MetalOp>]) -> bool {
        static SUBMISSION: std::sync::Mutex<()> = std::sync::Mutex::new(());
        // No phase while waiting for the lock: the holder's own phases show
        // whether it moves (a waiter behind a long batch is not a hang).
        let waiting = super::metal_split::scope(super::metal_split::B::Wait);
        let _submission = SUBMISSION.lock().unwrap_or_else(|e| e.into_inner());
        drop(waiting);
        let _split = super::metal_split::scope(super::metal_split::B::Encode);
        let _lane = metal_phase::lane(metal_phase::LANE_RUN);
        metal_phase::here(Phase::RunBatch);
        let ok = self.run_serial(ops);
        if !ok {
            fuse::stop();
            static REPORTED: OnceLock<()> = OnceLock::new();
            REPORTED.get_or_init(|| tracing::error!("Metal safety stop: submission failed"));
        }
        ok
    }

    pub(super) fn stopped_endpoint(&self, path: &'static str) -> bool {
        if !self.submissions_stopped() { return false; }
        let total = STOPPED_ENDPOINTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        tracing::warn!(path, total, "Metal: endpoint refused after fuse");
        true
    }

    pub(crate) fn submissions_stopped(&self) -> bool {
        fuse::tripped()
    }

    fn run_serial(&self, ops: &[Arc<MetalOp>]) -> bool {
        if super::metal_draw::trace_scene() {
            static ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let frame = crate::frame::current();
            let mut start = 0;
            for (i, op) in ops.iter().enumerate() {
                let MetalOp::Draw(d) = &**op else { continue };
                if !super::metal_draw::trace_pipeline(&d.pso.name) { continue; }
                let Some(t) = d.targets.colors.iter().flatten().find(|t| (t.width == 3840 || !d.trace_inputs.is_empty()) && t.level == 0 && t.slice == 0) else { continue };
                if !self.run_batch(&ops[start..i]) { return false; }
                let id = ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let name = format!("writer-{frame}-{id:04}-{:x}", t.resource);
                tracing::info!(%name, pipeline=%d.pso.name, "scene writer");
                self.capture(t.resource as crate::object::This, &format!("{name}-in"));
                for (k, &input) in d.trace_inputs.iter().enumerate() {
                    self.capture(input as crate::object::This, &format!("{name}-srv{k}-{input:x}"));
                }
                if !self.run_batch(&ops[i..=i]) { return false; }
                self.capture(t.resource as crate::object::This, &format!("{name}-out"));
                start = i + 1;
            }
            return self.run_batch(&ops[start..]);
        }
        self.run_batch(ops)
    }

    fn run_batch(&self, ops: &[Arc<MetalOp>]) -> bool {
        self.run_batch_with(ops, None)
    }

    /// Stage 4: encodes `ops` (a chunk the execution timeline already cut)
    /// into the timeline's command buffer and ring region, without cutting,
    /// committing or waiting; what must happen once it completed is left in
    /// `ext.done`. Ops whose results the CPU reads right after
    /// (`BufferCopy`, `FloatRowReadback`) must not come here.
    pub(crate) fn encode_external(&self, ops: &[Arc<MetalOp>], ext: &mut External) -> bool {
        self.run_batch_with(ops, Some(ext))
    }

    /// Ring bytes [`encode_external`] needs for `ops`.
    pub(crate) fn ring_bytes(ops: &[Arc<MetalOp>]) -> usize {
        ring_need(ops).0 * size_of::<DescriptorEntry>()
    }

    fn run_batch_with(&self, ops: &[Arc<MetalOp>], ext: Option<&mut External>) -> bool {
        let _split = super::metal_split::scope(super::metal_split::B::Encode);
        super::metal_trace::dump_submission(ops);
        let external = ext.is_some();
        // Encoding for the timeline: no lane guard of `run` sets this
        // thread's lane idle afterwards, so every way out does (a label
        // left behind ages through whatever the thread does next and reads
        // as a stuck phase).
        let _idle = external.then(metal_phase::idle_on_exit);
        let phase = |n| {
            if external {
                exec_compute::external_phase_set(n);
            }
        };
        if fuse::tripped() {
            return false;
        }
        phase(4);
        {
            static LOGGED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let st = self.chunks().stats;
            let last = LOGGED.load(std::sync::atomic::Ordering::Relaxed);
            // And every 30 s (counters of mirrors and commits move without new spans).
            static START: OnceLock<std::time::Instant> = OnceLock::new();
            static LAST_S: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let now_s = START.get_or_init(std::time::Instant::now).elapsed().as_secs();
            let timed = now_s >= LAST_S.load(std::sync::atomic::Ordering::Relaxed) + 30;
            if timed {
                LAST_S.store(now_s, std::sync::atomic::Ordering::Relaxed);
                crate::resource::placed_evict::start();
                use crate::resource::placed_evict::{MADE_AGAIN, RELEASED};
                tracing::info!(
                    released = RELEASED.load(std::sync::atomic::Ordering::Relaxed),
                    made_again = MADE_AGAIN.load(std::sync::atomic::Ordering::Relaxed),
                    metal_freed = RETIRED_FREED.load(std::sync::atomic::Ordering::Relaxed),
                    "Metal: placed textures freed"
                );
            }
            // Saturating: `last` is u64::MAX once a capped count was logged,
            // and `last + 2048` wrapped to 2047 there: the line went out at
            // every encode (37,000 lines in run m26, ~600 a second, each
            // walking the mirrors on the encoder thread).
            if timed || st.spans >= last.saturating_mul(2).max(64) || st.spans >= last.saturating_add(2048) || (st.capped > 0 && last != u64::MAX && st.spans == last) {
                LOGGED.store(if st.capped > 0 && st.spans == last { u64::MAX } else { st.spans }, std::sync::atomic::Ordering::Relaxed);
                let stale_uses = victory_metal::chunks::STALE_USES.load(std::sync::atomic::Ordering::Relaxed);
                let mirrors = super::metal_mirrors::summary(&self.chunks());
                tracing::info!(spans = st.spans, direct_spans = st.direct_spans, mirror_spans = st.mirror_spans, span_mb = st.span_bytes >> 20, capped = st.capped, refused = st.refused, remaps_under_spans = st.remaps_under_spans, stale_spans = st.stale_spans, stale_uses, %mirrors, "Metal: title memory span buffers");
            }
        }
        use super::metal_draw::{DrawKind, STAGE_VERTEX, draw_params, stage_buffer};
        use victory_metal::render::{PassColor, PassDepth, Render, RenderPass};
        use victory_metal::{Compute, msc, sys};
        fn describe_fault_ops(ops: &[Arc<MetalOp>]) -> Vec<String> {
            let peek_u32s = |va: u64, n: usize| -> Option<Vec<u32>> {
                if va == 0 || !va.is_multiple_of(4) || n == 0 {
                    return None;
                }
                let bytes = n * 4;
                let _reading = crate::watch::title_memory_reading_range(va as usize, bytes);
                if victory_metal::chunks::committed_extent(va, bytes as u64) < bytes as u64 {
                    return None;
                }
                let mut out = Vec::with_capacity(n);
                for k in 0..n {
                    // SAFETY: committed, guarded against remapping, and 4-byte aligned.
                    out.push(unsafe { (va as *const u32).add(k).read_volatile() });
                }
                Some(out)
            };
            let indirect_ops = ops
                .iter()
                .filter(|o| matches!(&***o, MetalOp::Draw(d) if matches!(d.kind, DrawKind::Indirect { .. })));
            let other_ops = ops
                .iter()
                .filter(|o| !matches!(&***o, MetalOp::Draw(d) if matches!(d.kind, DrawKind::Indirect { .. })));
            indirect_ops
                .chain(other_ops)
                .take(12)
                .map(|o| match &**o {
                    MetalOp::Dispatch(_) | MetalOp::DispatchIndirect(_) => "dispatch".to_string(),
                    MetalOp::BufferCopy { .. } => unreachable!("split before encoding"),
                    MetalOp::Draw(d) => match &d.kind {
                        DrawKind::Indirect { stride, max, index, records_va, count_va, .. } => format!(
                            "draw {} indirect(max={}, stride={}, indexed={}, rect={:?}, rec0={:?}, count={:?})",
                            d.pso.name,
                            max,
                            stride,
                            index.is_some(),
                            d.pso.geometry,
                            peek_u32s(*records_va, 4),
                            count_va.and_then(|c| peek_u32s(c, 1)),
                        ),
                        _ => format!("draw {}", d.pso.name),
                    },
                    MetalOp::Copy(c) => format!("copy {} → {}", c.src.pixel.0, c.dst.pixel.0),
                    MetalOp::FloatRowReadback { width, .. } => format!("readback {width} float pixels"),
                    MetalOp::Resolve(r) => format!("resolve {} mip {} slice {}", r.format.0, r.dst_level, r.dst_slice),
                    MetalOp::Ambient(a) => format!("ambient {}x{}", a.size[0], a.size[1]),
                    MetalOp::Clear(c) => {
                        let t = &c.target.texture;
                        format!(
                            "clear {} format {} level {} slice {} ({}x{}, texture {}x{} mips {} layers {} samples {}){}",
                            if c.color.is_some() { "color" } else { "depth" },
                            c.target.pixel,
                            c.target.level,
                            c.target.slice,
                            c.target.width,
                            c.target.height,
                            t.width(),
                            t.height(),
                            t.mipmap_level_count(),
                            t.array_length(),
                            c.target.samples,
                            if c.has_stencil { " +stencil" } else { "" }
                        )
                    }
                })
                .collect()
        }
        if ops.is_empty() {
            return true;
        }
        // Title buffers are shared memory. Complete preceding GPU work before
        // the CPU copy, and publish its write before encoding later consumers.
        if ops.iter().any(|op| matches!(&**op, MetalOp::BufferCopy { .. })) {
            let mut start = 0;
            for (i, op) in ops.iter().enumerate() {
                if let MetalOp::BufferCopy { dst, src, bytes } = **op {
                    if !self.run_batch(&ops[start..i]) { return false; }
                    crate::host::copy_mapped(dst as *mut u8, src as *const u8, bytes, true);
                    crate::watch::wrote(dst, bytes);
                    start = i + 1;
                }
            }
            return self.run_batch(&ops[start..]);
        }
        static BATCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let batch = BATCH.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        work::trace_ops(batch, ops);
        let started = std::time::Instant::now();
        phase(5);
        self.prewire_pending();
        phase(6);
        self.retire_mirrors();
        phase(7);
        super::metal_texture::drain_remap_partial();
        // Descriptors the title wrote, and slots
        // a remap made stale, since these ops were recorded reach the heaps
        // they read before the command buffer is committed.
        phase(8);
        if !self.sync_pending_slots(ops) {
            return false;
        }
        phase(9);
        if !self.flush_uploads() {
            return false;
        }
        let uploaded = started.elapsed();
        phase(10);
        self.commit_residency();
        let prologue = started.elapsed();
        let _pool = victory_metal::Pool::new();
        phase(11);
        let mut ring = self.ring.lock().unwrap_or_else(|e| e.into_inner());
        phase(12);
        // Ring space: the one-view tables' entries, then the bytes draws
        // bind (top levels, draw arguments, index type), 256-aligned.
        let entry = size_of::<DescriptorEntry>();
        let (need, tables) = ring_need(ops);
        // The ring's entries and their GPU address: this backend's ring, or
        // the timeline's region for this command buffer (stage 4).
        let (ring_entries, ring_gpu, ring_buffer, ring_off) = if let Some(x) = ext.as_deref() {
            if x.ring_len < need * entry {
                return work::reject("timeline ring region too small");
            }
            (x.ring_cpu.cast::<DescriptorEntry>(), x.ring_buffer.gpu_address + x.ring_offset, x.ring_buffer.clone(), x.ring_offset)
        } else {
            if ring.as_ref().is_none_or(|r| r.capacity < need) {
                *ring = self.new_ring(need.max(1 << 16));
                self.commit_residency();
            }
            let Some(r) = ring.as_ref() else {
                return work::reject("descriptor ring unavailable");
            };
            (r.entries, r.buffer.gpu_address, r.buffer.clone(), 0)
        };
        let base = ring_entries.cast::<u8>();
        let mut next_entry = 0usize;
        let mut next_byte = (tables * entry).next_multiple_of(256);
        // Writes `top` with its tables' addresses: (bytes, ring offset if
        // put in the ring).
        let mut patch = |top: &[u8], tabs: &[(u32, DescriptorEntry)]| -> Vec<u8> {
            let mut top = top.to_vec();
            for &(at, e) in tabs {
                // SAFETY: next_entry < capacity (sized above); the GPU is
                // idle (the previous submission was waited for).
                unsafe { ring_entries.add(next_entry).write(e) };
                let gpu = ring_gpu + (next_entry * entry) as u64;
                let at = at as usize;
                if at + 8 <= top.len() {
                    top[at..at + 8].copy_from_slice(&gpu.to_le_bytes());
                }
                next_entry += 1;
            }
            top
        };
        let mut put = |bytes: &[u8]| -> u64 {
            let at = next_byte;
            // SAFETY: inside the ring (sized above).
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), base.add(at), bytes.len()) };
            next_byte = (at + bytes.len()).next_multiple_of(256);
            ring_off + at as u64
        };
        // Per op: dispatch top bytes, or per draw its stages' top offsets,
        // draw-argument / uniforms-or-info offsets, and geometry vertex-table / zero-TLAB offsets.
        let mut dispatch_tops: Vec<Vec<u8>> = Vec::with_capacity(ops.len());
        let mut draw_offsets: Vec<(Vec<u64>, u64, u64, u64, u64)> = Vec::with_capacity(ops.len());
        for op in ops {
            match &**op {
                MetalOp::Dispatch(c) => {
                    dispatch_tops.push(patch(&c.top, &c.tables));
                    draw_offsets.push((Vec::new(), 0, 0, 0, 0));
                }
                MetalOp::DispatchIndirect(c) => {
                    dispatch_tops.push(patch(&c.top, &c.tables));
                    draw_offsets.push((Vec::new(), 0, 0, 0, 0));
                }
                MetalOp::Draw(d) => {
                    let tops = d.stages.iter().map(|s| { let t = patch(&s.top, &s.tables); put(&t) }).collect();
                    let (a, u, vt, zt) = match &d.kind {
                        DrawKind::Geometry { draw, .. } => {
                            let a = put(&draw.args);
                            let u = put(&draw.info);
                            let vt = if let Some(fetch) = &d.vertex {
                                put(&fetch.table)
                            } else {
                                put(&[0u8; msc::VERTEX_TABLE_SLOTS * 16])
                            };
                            let zt = put(&[0u8; 8]);
                            (a, u, vt, zt)
                        }
                        DrawKind::Indirect { .. } if d.pso.geometry.is_some() => {
                            let vt = if let Some(fetch) = &d.vertex {
                                put(&fetch.table)
                            } else {
                                put(&[0u8; msc::VERTEX_TABLE_SLOTS * 16])
                            };
                            let zero = put(&[0u8; 24]);
                            (zero, zero, vt, zero)
                        }
                        DrawKind::Generated { indices, .. } => {
                            // The indices in the ring; MSC's draw arguments
                            // take the index buffer's byte offset.
                            let bytes: Vec<u8> = indices.iter().flat_map(|v| v.to_le_bytes()).collect();
                            let io = put(&bytes);
                            let (mut args, index_type) = draw_params(&d.kind);
                            args[2] = io as u32;
                            let args: Vec<u8> = args.iter().flat_map(|v| v.to_le_bytes()).collect();
                            (put(&args), put(&index_type.to_le_bytes()), io, 0)
                        }
                        _ => {
                            let (args, index_type) = draw_params(&d.kind);
                            let args: Vec<u8> = args.iter().flat_map(|v| v.to_le_bytes()).collect();
                            (put(&args), put(&index_type.to_le_bytes()), 0, 0)
                        }
                    };
                    dispatch_tops.push(Vec::new());
                    draw_offsets.push((tops, a, u, vt, zt));
                }
                MetalOp::BufferCopy { .. } | MetalOp::Clear(_) | MetalOp::Copy(_) | MetalOp::FloatRowReadback { .. } | MetalOp::Resolve(_) | MetalOp::Ambient(_) => {
                    dispatch_tops.push(Vec::new());
                    draw_offsets.push((Vec::new(), 0, 0, 0, 0));
                }
            }
        }
        let made = match ext.as_deref() {
            Some(x) => Ok(x.cb.clone()),
            None => self.queue.command_buffer(),
        };
        let Ok(mut cb) = made else { return false };
        // The old path's command buffers order their encoders by a fence,
        // as the timeline's do: Metal does not order render passes over
        // untracked memory within a command buffer.
        let fence_encoders = |cb: &victory_metal::CommandBuffer| -> bool {
            if external {
                return true;
            }
            match victory_metal::events::Fence::new(&self.device) {
                Ok(f) => {
                    cb.serialize_encoders(f);
                    work::FENCED_BUFFERS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    true
                }
                Err(_) => false,
            }
        };
        if !fence_encoders(&cb) {
            return work::reject("encoder fence unavailable");
        }
        // Compute goes out a few dispatches per command buffer. Wait before
        // submitting the next buffer so a failure or fuse trip cannot leave
        // more of this batch queued. One command buffer of seconds of compute kept the window
        // server from the GPU until macOS's watchdog panicked the machine
        // (2026-11-27). `VICTORY_METAL_PASS_DISPATCHES` defaults to 4;
        // 1 isolates every operation, 0 leaves only the estimate-based cuts.
        static PASS_DISPATCHES: OnceLock<u32> = OnceLock::new();
        let pass_cap = *PASS_DISPATCHES.get_or_init(|| {
            std::env::var("VICTORY_METAL_PASS_DISPATCHES").ok().and_then(|v| v.parse().ok()).unwrap_or(4)
        });
        // The timeline already cut this chunk: no cuts (nor the snapshots
        // that need a cut) inside it.
        let pass_cap = if external { 0 } else { pass_cap };
        static SPLIT_EVENT: OnceLock<Option<victory_metal::events::SharedEvent>> = OnceLock::new();
        static SPLIT_VALUE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let split_event = SPLIT_EVENT.get_or_init(|| {
            #[cfg(test)]
            if work::FAULT.get() == Some("event") { return None; }
            victory_metal::events::SharedEvent::new(&self.device).ok()
        }).as_ref();
        if pass_cap > 0 && split_event.is_none() {
            return work::reject("split event unavailable");
        }
        let bounded = pass_cap > 0 && split_event.is_some();
        let pass_dispatches = if bounded { pass_cap } else { u32::MAX };
        let mut cb_start = 0usize;
        // Dispatches (direct and indirect) in the current command buffer: a
        // bounded buffer is cut once it holds `pass_dispatches`. Cutting after
        // every compute pass instead put each indirect dispatch (a pass of its
        // own) in a command buffer of its own, waited for: ~30,000 of them in
        // the loading stretch of stage-r-stall1-20261128-084750.
        let mut cb_dispatches = 0u32;
        // `VICTORY_METAL_SPLIT=1`: every pass in a command buffer of its own,
        // waited for, so a GPU fault names the pass that made it.
        // `VICTORY_METAL_SPLIT=rects`: split only batches that contain an
        // indirect rectangle draw (`geometry.is_some()`).
        static SPLIT: OnceLock<u8> = OnceLock::new();
        static CR: OnceLock<victory_metal::Result<victory_metal::clear_resolve::ClearResolve>> = OnceLock::new();
        static TRANSLATOR: OnceLock<Option<victory_metal::indirect::IndirectTranslator>> = OnceLock::new();
        let split_mode = *SPLIT.get_or_init(|| match std::env::var("VICTORY_METAL_SPLIT").as_deref() {
            Ok("1") => 1,
            Ok("rects") => 2,
            _ => 0,
        });
        let split = !external && match split_mode {
            1 => true,
            2 => ops.iter().any(|o| matches!(&**o, MetalOp::Draw(d) if matches!(d.kind, DrawKind::Indirect { .. }) && d.pso.geometry.is_some())),
            _ => false,
        };
        // Same-target draws merged into one pass, clears folded into its
        // load actions (not while isolating ops or passes for diagnosis).
        let merge = pass_merge::on() && pass_cap != 1 && !split;
        // Clears (op indices) folded into the next draw run's pass.
        let mut folds: Vec<usize> = Vec::new();
        let load = sys::WMTLoadAction::WMTLoadActionLoad;
        let store = sys::WMTStoreAction::WMTStoreActionStore;
        let mut depth_sync = super::metal_depth::DepthSync::default();
        let load_depth = |sync: &mut super::metal_depth::DepthSync, cb: &victory_metal::CommandBuffer, a: &super::metal_draw::Attachment| {
            a.companion.as_ref().is_none_or(|d| {
                let _phase = metal_phase::within(Phase::DepthCompanionLoad);
                encoded("depth companion load", sync.load(&self.device, cb, d, a.level, a.slice), || format!("format {} level {} slice {}", a.pixel, a.level, a.slice))
            })
        };
        let store_depth = |sync: &mut super::metal_depth::DepthSync, cb: &victory_metal::CommandBuffer, a: &super::metal_draw::Attachment| {
            a.companion.as_ref().is_none_or(|d| {
                let _phase = metal_phase::within(Phase::DepthCompanionStore);
                encoded("depth companion store", sync.store(&self.device, cb, d, a.level, a.slice), || format!("format {} level {} slice {}", a.pixel, a.level, a.slice))
            })
        };
        // Twinned depth-stencil textures (`StencilTwin`): given their
        // twins before a pass or copy reads them, giving them what a pass
        // or copy wrote after.
        let load_twin = |sync: &mut super::metal_depth::DepthSync, cb: &victory_metal::CommandBuffer, t: Option<&std::sync::Arc<super::metal_depth::StencilTwin>>, level: u16, slice: u16| {
            t.is_none_or(|t| encoded("stencil twin load", sync.load_twin(&self.device, cb, t, level, slice), || format!("level {level} slice {slice}")))
        };
        let store_twin = |sync: &mut super::metal_depth::DepthSync, cb: &victory_metal::CommandBuffer, t: Option<&std::sync::Arc<super::metal_depth::StencilTwin>>, level: u16, slice: u16| {
            t.is_none_or(|t| encoded("stencil twin store", sync.store_twin(&self.device, cb, t, level, slice), || format!("level {level} slice {slice}")))
        };
        // Every subresource a copy touches.
        let copied = |t: &super::metal_texture::MetalTexture, whole: bool, level: u32, slice: u32| -> Vec<(u16, u16)> {
            if whole {
                (0..t.mips).flat_map(|l| (0..t.slices.max(1)).map(move |s| (l as u16, s as u16))).collect()
            } else {
                vec![(level as u16, slice as u16)]
            }
        };
        let mut i = 0;
        let mut planned_end = 0;
        let mut clamp_counter = None;
        let mut indirect_traces = Vec::new();
        let mut ok = true;
        let mut copy_scratch = None;
        let mut readback_scratch: Option<Buffer> = None;
        while i < ops.len() && ok {
            if i == cb_start {
                let max_ops = if pass_cap == 1 { 1 } else { usize::MAX };
                planned_end = if external { ops.len() } else { i + work::prefix(&ops[i..], max_ops) };
                // A run of same-target draws (and the clears before it) in
                // this command buffer and one render pass (`pass_merge`).
                if !external && merge {
                    let g = pass_merge::group(&ops[i..]);
                    if i + g.len > planned_end {
                        pass_merge::note(&g);
                        planned_end = i + g.len;
                    }
                }
                if planned_end < ops.len() && split_event.is_none() {
                    return work::reject("budget split needs an ordering event");
                }
            }
            // Whole-view clears right before a run of draws on the same
            // targets in this command buffer: that pass's load actions.
            if merge && folds.is_empty() && matches!(&*ops[i], MetalOp::Clear(c) if c.rects.is_empty()) {
                let g = pass_merge::group(&ops[i..planned_end.max(i + 1).min(ops.len())]);
                if g.clears > 0 && g.draws() > 0 {
                    folds.extend(i..i + g.clears);
                    i += g.clears;
                    continue;
                }
            }
            let group_start = i;
            let mut indirect_writes = None;
            phase(match &*ops[i] {
                MetalOp::Dispatch(_) | MetalOp::DispatchIndirect(_) => 20,
                MetalOp::Draw(_) => 21,
                _ => 22,
            });
            match &*ops[i] {
                MetalOp::BufferCopy { .. } => unreachable!("split before encoding"),
                MetalOp::Dispatch(producer) => {
                    metal_phase::here(Phase::EncodeDispatches);
                    if pass_cap == 1 && let Some(counts) = &producer.loop_counts {
                        let sources = counts.each_ref().map(|(_, buffer, offset)| (buffer, *offset));
                        match work::snapshot_words::<1>(&self.device, &self.queue, &sources) {
                            Ok(values) => tracing::debug!(batch, op_index = i, pipeline = %producer.pso.name,
                                first_va = counts[0].0, second_va = counts[1].0, first = values[0][0],
                                second = values[1][0], "Metal: dispatch loop count inputs"),
                            Err(e) => {
                                tracing::error!(%e, batch, op_index = i, "Metal: loop count snapshot failed");
                                return work::reject("loop count snapshot");
                            }
                        }
                    }
                    if pass_cap == 1 && work::trace_indirect_writer(&producer.pso.name) {
                        let consumers: Vec<_> = ops.iter().enumerate().skip(i + 1).take(32).filter_map(|(index, op)| {
                            match &**op {
                                MetalOp::DispatchIndirect(c) if c.max != 0 && work::trace_indirect(&c.pso.name) => Some((index, c)),
                                _ => None,
                            }
                        }).take(8).collect();
                        if !consumers.is_empty() {
                            let sources: Vec<_> = consumers.iter().map(|(_, c)| (&c.records, c.records_offset)).collect();
                            let before = match work::snapshot_words::<3>(&self.device, &self.queue, &sources) {
                                Ok(args) => args,
                                Err(e) => {
                                    tracing::error!(%e, batch, producer = i, "Metal: indirect writer snapshot before failed");
                                    return work::reject("indirect writer snapshot");
                                }
                            };
                            indirect_writes = Some((consumers, sources, before));
                        }
                    }
                    let mut steps = Vec::new();
                    let mut in_pass = 0u32;
                    while let Some(MetalOp::Dispatch(c)) = ops.get(i).map(|o| &**o) {
                        // A pass of at most `pass_dispatches` (see `bounded`).
                        // A bounded command buffer is cut after every
                        // compute pass (see `SOLO_MAX_NS`).
                        let cap = in_pass;
                        if i == planned_end || cap >= pass_dispatches {
                            break;
                        }
                        in_pass += 1;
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
                        if !dispatch_tops[i].is_empty() {
                            steps.push(Compute::Bytes { bytes: &dispatch_tops[i], index: msc::ARGUMENT_BUFFER_BIND_POINT });
                        }
                        steps.push(Compute::Dispatch { groups: c.groups });
                        i += 1;
                    }
                    cb_dispatches = cb_dispatches.saturating_add(in_pass);
                    ok = encoded("compute pass", cb.compute(&steps), String::new);
                    depth_sync.colour_may_change();
                }
                MetalOp::DispatchIndirect(c) => {
                    metal_phase::here(Phase::EncodeIndirectDispatch);
                    cb_dispatches = cb_dispatches.saturating_add(1);
                    if c.max > 256 {
                        static LARGE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                        if LARGE.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 8 {
                            tracing::info!(max = c.max, stride = c.stride, kind = "dispatch", "Metal: large ExecuteIndirect max_count");
                        }
                    }
                    // the structure builder's own budget (`VICTORY_RT_INDIRECT_GROUPS`)
                    static BUILDER_TRANSLATOR: std::sync::OnceLock<Option<victory_metal::indirect::IndirectTranslator>> = std::sync::OnceLock::new();
                    let tr = match crate::pipeline::builder_indirect_budget().filter(|_| crate::pipeline::is_builder_name(&c.pso.name)) {
                        Some(b) => BUILDER_TRANSLATOR.get_or_init(|| victory_metal::indirect::IndirectTranslator::with_budget(&self.device, b).ok()),
                        None => TRANSLATOR.get_or_init(|| victory_metal::indirect::IndirectTranslator::new(&self.device).ok()),
                    };
                    if let Some(tr) = tr {
                        use victory_metal::indirect::{DispatchSegments, IndirectKind, IndirectSource};
                        // A program that adds a group base: the record is cut
                        // in segments, each with its own base in its top bytes.
                        let segments = c.group_base_at.filter(|_| work::dispatch_segments_on()).map(|_| DispatchSegments::DEFAULT);
                        let seg_tops: Vec<Vec<u8>> = match (segments, c.group_base_at) {
                            (Some(d), Some(at)) if at + 4 <= dispatch_tops[i].len() => (0..d.segments)
                                .map(|k| {
                                    let mut top = dispatch_tops[i].clone();
                                    top[at..at + 4].copy_from_slice(&(k * d.groups).to_le_bytes());
                                    top
                                })
                                .collect(),
                            _ => Vec::new(),
                        };
                        {
                            // Once per pipeline: whether its dispatches can be cut.
                            static SEEN: std::sync::Mutex<Option<std::collections::HashSet<String>>> = std::sync::Mutex::new(None);
                            let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
                            if seen.get_or_insert_with(Default::default).insert(c.pso.name.clone()) {
                                tracing::info!(pipeline = %c.pso.name, segmented = !seg_tops.is_empty(), group_base = c.group_base_at.is_some(),
                                    "Metal: an indirect dispatch pipeline (segments need a group base)");
                            }
                        }
                        let source = IndirectSource { dispatch_segments: segments.filter(|_| !seg_tops.is_empty()),
                            kind: IndirectKind::Dispatch,
                            records: (&c.records, c.records_offset),
                            stride: c.stride,
                            max_count: c.max,
                            count: c.count.as_ref().map(|(b, o)| (b, *o)),
                        };
                        if clamp_counter.is_none() {
                            clamp_counter = victory_metal::indirect::ClampCounter::new(&self.device).ok();
                        }
                        let Some(counter) = clamp_counter.as_ref() else { return work::reject("indirect counter unavailable") };
                        match tr.encode_bounded_with_trace(&self.device, &cb, &source, counter, work::trace_indirect(&c.pso.name)) {
                            Ok(Some(mut batch)) => {
                                if let Some(trace) = batch.take_trace() {
                                    indirect_traces.push((i, c.pso.name.clone(), trace));
                                }
                                let mut steps = Vec::new();
                                for rec_idx in 0..batch.record_count() {
                                    let Some(rec) = batch.record(rec_idx) else { continue };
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
                                    let top = if seg_tops.is_empty() { &dispatch_tops[i] } else { &seg_tops[(rec_idx as usize) % seg_tops.len()] };
                                    if !top.is_empty() {
                                        steps.push(Compute::Bytes { bytes: top, index: msc::ARGUMENT_BUFFER_BIND_POINT });
                                    }
                                    steps.push(Compute::DispatchIndirect { arguments: rec.buffer, offset: rec.offset });
                                }
                                if !steps.is_empty() {
                                    ok = encoded("indirect compute pass", cb.compute(&steps), String::new);
                                    depth_sync.colour_may_change();
                                }
                            }
                            Ok(None) => {}
                            Err(e) => {
                                tracing::error!(error = %e, "Metal: indirect dispatch translation failed");
                                return work::reject("indirect dispatch translation");
                            }
                        }
                    } else { return work::reject("indirect translator unavailable"); }
                    i += 1;
                }
                MetalOp::FloatRowReadback { src, dst, offset, width, .. } => {
                    metal_phase::here(Phase::EncodeReadback);
                    let bytes = width * 16;
                    let pitch = bytes.next_multiple_of(256);
                    if readback_scratch.as_ref().is_none_or(|b| b.len < u64::from(pitch)) {
                        readback_scratch = self.device.private_buffer(u64::from(pitch)).ok();
                    }
                    if let Some(staging) = &readback_scratch && let Ok(mut blit) = cb.blit_encoder() {
                        blit.copy_from_texture_to_buffer(src, 0, 0, [0; 3], [u64::from(*width), 1, 1], staging, 0, pitch, pitch);
                        blit.copy_buffer(staging, 0, dst, *offset, u64::from(bytes));
                        blit.finish();
                    } else {
                        ok = false;
                    }
                    i += 1;
                }
                MetalOp::Copy(c) => {
                    metal_phase::here(Phase::EncodeTextureCopy);
                    for (level, slice) in copied(&c.src, c.whole, c.src_level, c.src_slice) {
                        if !load_twin(&mut depth_sync, &cb, c.src.twin.as_ref(), level, slice) {
                            return false;
                        }
                    }
                    if let Err(e) = super::metal_copy::encode_texture_to_texture(
                        &cb,
                        &c.src.texture,
                        c.src_slice,
                        c.src_level,
                        c.src_origin,
                        c.size,
                        &c.dst.texture,
                        c.dst_slice,
                        c.dst_level,
                        c.dst_origin,
                        c.whole,
                        &self.device,
                        &mut copy_scratch,
                    ) {
                        static SEEN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                        if SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 8 {
                            tracing::info!(src = c.src.pixel.0, dst = c.dst.pixel.0, size = ?c.size, error = %e, "Metal: a texture copy left out");
                        }
                    }
                    depth_sync.colour_may_change();
                    for (level, slice) in copied(&c.dst, c.whole, c.dst_level, c.dst_slice) {
                        ok &= store_twin(&mut depth_sync, &cb, c.dst.twin.as_ref(), level, slice);
                    }
                    i += 1;
                }
                MetalOp::Resolve(r) => {
                    metal_phase::here(Phase::EncodeResolve);
                    let result = match CR.get_or_init(|| victory_metal::clear_resolve::ClearResolve::new(&self.device)) {
                        Ok(cr) => cr.resolve_region(
                            &cb, &r.src, r.src_slice, &r.dst, r.dst_level, r.dst_slice, r.format, r.region,
                        ),
                        Err(e) => Err(e.clone()),
                    };
                    if let Err(error) = result {
                        static SEEN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                        if SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 8 {
                            tracing::warn!(%error, format = r.format.0, "Metal: a resolve left out");
                        }
                    }
                    i += 1;
                }
                MetalOp::Ambient(a) => {
                    metal_phase::here(Phase::EncodeAmbient);
                    if let Err(error) = a.encode(&self.device, &cb) {
                        static SEEN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                        if SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 8 {
                            tracing::warn!(%error, "Metal: the ambient stand-in left out");
                        }
                    }
                    i += 1;
                }
                MetalOp::Clear(c) if !c.rects.is_empty() => {
                    metal_phase::here(Phase::EncodeRectangleClear);
                    // Rectangles: F49's quad-per-rectangle clear.
                    if let Ok(cr) = CR.get_or_init(|| victory_metal::clear_resolve::ClearResolve::new(&self.device)) {
                        if !load_depth(&mut depth_sync, &cb, &c.target)
                            || !load_twin(&mut depth_sync, &cb, c.target.twin.as_ref(), c.target.level, c.target.slice)
                        {
                            return false;
                        }
                        let target = victory_metal::clear_resolve::ClearTarget {
                            texture: &c.target.texture,
                            pixel_format: sys::WMTPixelFormat(c.target.pixel),
                            level: c.target.level,
                            slice: c.target.slice,
                            samples: c.target.samples,
                        };
                        let value = match c.color {
                            Some(v) => victory_metal::clear_resolve::ClearValue::Color(v.map(|x| x as f32)),
                            None => victory_metal::clear_resolve::ClearValue::DepthStencil { depth: c.depth, stencil: c.stencil },
                        };
                        diag::RENDER_PASSES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        match cr.clear_rects(&cb, &target, &c.rects, value) {
                            Ok(()) => {
                                depth_sync.colour_may_change();
                                if c.depth.is_some() {
                                    ok = store_depth(&mut depth_sync, &cb, &c.target);
                                }
                                if ok && (c.depth.is_some() || c.stencil.is_some()) {
                                    ok = store_twin(&mut depth_sync, &cb, c.target.twin.as_ref(), c.target.level, c.target.slice);
                                }
                            }
                            Err(e) => {
                                static SEEN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                                if SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 8 {
                                    tracing::info!(error = %e, "Metal: a rectangle clear left out");
                                }
                            }
                        }
                    }
                    i += 1;
                }
                MetalOp::Clear(c) => {
                    metal_phase::here(Phase::EncodeClear);
                    let clear = sys::WMTLoadAction::WMTLoadActionClear;
                    let mut pass = RenderPass { width: c.target.width, height: c.target.height, samples: c.target.samples, ..Default::default() };
                    if c.depth.is_none() && !load_depth(&mut depth_sync, &cb, &c.target) {
                        return false;
                    }
                    if !load_twin(&mut depth_sync, &cb, c.target.twin.as_ref(), c.target.level, c.target.slice) {
                        return false;
                    }
                    if let Some(color) = c.color {
                        // D3D's float-to-integer conversion for an integer target, not Metal's (+inf).
                        let color = victory_metal::clear_resolve::d3d_clear_color(sys::WMTPixelFormat(c.target.pixel), color);
                        pass.colors[0] = Some(PassColor { texture: &c.target.texture, level: c.target.level, slice: c.target.slice, load: clear, store, clear: color });
                    } else {
                        let d = PassDepth {
                            texture: &c.target.texture,
                            level: c.target.level,
                            slice: c.target.slice,
                            load,
                            store,
                            clear_depth: c.depth.unwrap_or(1.0),
                            clear_stencil: c.stencil.unwrap_or(0),
                        };
                        pass.depth = Some(PassDepth { load: if c.depth.is_some() { clear } else { load }, ..d });
                        if c.has_stencil {
                            pass.stencil = Some(PassDepth { load: if c.stencil.is_some() { clear } else { load }, ..d });
                        }
                    }
                    diag::RENDER_PASSES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    ok = encoded("clear pass", cb.render_pass_with(&pass, &[]), || format!("{}x{} format {} level {} slice {}", c.target.width, c.target.height, c.target.pixel, c.target.level, c.target.slice));
                    depth_sync.colour_may_change();
                    if ok && c.depth.is_some() {
                        ok = store_depth(&mut depth_sync, &cb, &c.target);
                    }
                    if ok && (c.depth.is_some() || c.stencil.is_some()) {
                        ok = store_twin(&mut depth_sync, &cb, c.target.twin.as_ref(), c.target.level, c.target.slice);
                    }
                    i += 1;
                }
                MetalOp::Draw(first) => {
                    metal_phase::here(Phase::EncodeDraws);
                    let t = first.targets.clone();
                    if let Some(d) = &t.depth
                        && (!load_depth(&mut depth_sync, &cb, d) || !load_twin(&mut depth_sync, &cb, d.twin.as_ref(), d.level, d.slice))
                    {
                        return false;
                    }
                    // Indirect records of this run of draws, translated on
                    // the GPU before its render pass opens (F42).
                    let mut batches: Vec<Vec<victory_metal::indirect::IndirectBatch>> = Vec::new();
                    {
                        let mut j = i;
                        // The pass ends where the encoding below ends it.
                        let mut run = pass_merge::PassState::default();
                        while let Some(MetalOp::Draw(d)) = ops.get(j).map(|o| &**o) {
                            if j == planned_end || !d.targets.same(&t) || run.stop(d).is_some() {
                                break;
                            }
                            run.add(d);
                            let mut batch = Vec::new();
                            if let DrawKind::Indirect { records, records_offset, stride, max, count, index, .. } = &d.kind {
                                let Some(tr) = TRANSLATOR.get_or_init(|| victory_metal::indirect::IndirectTranslator::new(&self.device).ok())
                                    else { return work::reject("indirect translator unavailable") };
                                if *max > 256 {
                                    static LARGE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                                    if LARGE.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 8 {
                                        tracing::info!(max = *max, stride = *stride, kind = if index.is_some() { "indexed" } else if d.pso.mesh { "mesh" } else { "draw" }, "Metal: large ExecuteIndirect max_count");
                                    }
                                }
                                use victory_metal::indirect::{IndirectKind, IndirectSource};
                                if index.is_some() && (d.pso.mesh || d.pso.geometry.is_some()) {
                                    return work::reject("indexed indirect mesh ABI unsupported");
                                }
                                let kind = match index {
                                    Some((_, _, ty, cap)) => IndirectKind::DrawIndexed { index_capacity: *cap, index_type: *ty },
                                    None if let Some(cfg) = d.pso.geometry => IndirectKind::Rectangles(cfg),
                                    None if d.pso.mesh => IndirectKind::TitleMesh1D,
                                    None => IndirectKind::Draw,
                                };
                                let source = IndirectSource { dispatch_segments: None,
                                    kind,
                                    records: (records, *records_offset),
                                    stride: *stride,
                                    max_count: *max,
                                    count: count.as_ref().map(|(b, o)| (b, *o)),
                                };
                                if clamp_counter.is_none() {
                                    clamp_counter = victory_metal::indirect::ClampCounter::new(&self.device).ok();
                                }
                                let Some(counter) = clamp_counter.as_ref() else { return work::reject("indirect counter unavailable") };
                                let limit = victory_metal::indirect::RECORD_LIMIT;
                                if external && *max > limit {
                                    // Stage 4 (timeline only): more records
                                    // than one bounded translation takes, in
                                    // parts of `limit` drawn one after the
                                    // other (not rejected); the count, if
                                    // any, is the whole list's.
                                    let mut first = 0;
                                    while first < *max {
                                        let part = (*max - first).min(limit);
                                        let source = IndirectSource {
                                            records: (records, *records_offset + u64::from(first) * u64::from(*stride)),
                                            max_count: part,
                                            ..source
                                        };
                                        match tr.encode_bounded_part(&self.device, &cb, &source, counter, first) {
                                            Ok(b) => batch.extend(b),
                                            Err(e) => {
                                                tracing::error!(error = %e, "Metal: indirect draw translation failed");
                                                return work::reject("indirect draw translation");
                                            }
                                        }
                                        first += part;
                                    }
                                    exec_compute::note_draw_parts(max.div_ceil(limit));
                                } else {
                                    match tr.encode_bounded_with_trace(&self.device, &cb, &source, counter, work::trace_indirect(&d.pso.name)) {
                                        Ok(mut b) => {
                                            if let Some(trace) = b.as_mut().and_then(|batch| batch.take_trace()) {
                                                indirect_traces.push((j, d.pso.name.clone(), trace));
                                            }
                                            batch.extend(b);
                                        }
                                        Err(e) => {
                                            tracing::error!(error = %e, "Metal: indirect draw translation failed");
                                            return work::reject("indirect draw translation");
                                        }
                                    }
                                }
                            }
                            batches.push(batch);
                            j += 1;
                        }
                    }
                    let group_first = i;
                    let mut pass = RenderPass { width: t.width, height: t.height, samples: t.samples, ..Default::default() };
                    for (out, a) in pass.colors.iter_mut().zip(&t.colors) {
                        *out = a.as_ref().map(|a| PassColor { texture: &a.texture, level: a.level, slice: a.slice, load, store, clear: [0.0; 4] });
                    }
                    if let Some(d) = &t.depth {
                        let pd = PassDepth { texture: &d.texture, level: d.level, slice: d.slice, load, store, clear_depth: 1.0, clear_stencil: 0 };
                        pass.depth = Some(pd);
                        if t.stencil {
                            pass.stencil = Some(pd);
                        }
                    }
                    let mut steps: Vec<Render> = Vec::new();
                    let mut depth_written = false;
                    // Folded clears: load actions of this pass. A depth or
                    // stencil clear changes the depth texture as a draw
                    // writing it would (companion and twin stores after).
                    let clear = sys::WMTLoadAction::WMTLoadActionClear;
                    for f in std::mem::take(&mut folds) {
                        let MetalOp::Clear(c) = &*ops[f] else { unreachable!("folded ops are clears") };
                        match pass_merge::fold_slot(c, &t) {
                            Some(pass_merge::Slot::Color(k)) => {
                                if let (Some(pc), Some(color)) = (pass.colors[k].as_mut(), c.color) {
                                    pc.load = clear;
                                    pc.clear = victory_metal::clear_resolve::d3d_clear_color(sys::WMTPixelFormat(c.target.pixel), color);
                                }
                            }
                            Some(pass_merge::Slot::Depth) => {
                                if let (Some(pd), Some(v)) = (pass.depth.as_mut(), c.depth) {
                                    pd.load = clear;
                                    pd.clear_depth = v;
                                }
                                if let (Some(ps), Some(v)) = (pass.stencil.as_mut(), c.stencil) {
                                    ps.load = clear;
                                    ps.clear_stencil = v;
                                }
                                depth_written = true;
                            }
                            None => unreachable!("pass_merge::group folds only clears with a slot"),
                        }
                        pass_merge::FOLDED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    // A pipeline that writes depth in a pass without a depth
                    // target (D3D12: no DSV, the depth test is off): a
                    // GPU-side undefined write that Metal validation stops
                    // at (`depthWriteEnabled but ... nil depthAttachment`,
                    // op #2366 of framepkg-f000941-32). Depth off instead.
                    let no_depth = t.depth.is_none().then(|| self.depth_stencil(&no_depth_desc())).flatten();
                    // Every pass, merged run or not, ends before a draw after
                    // a barrier and before one that may sample the depth or
                    // stencil the pass wrote (`pass_merge::PassState`).
                    let mut run = pass_merge::PassState::default();
                    while let Some(MetalOp::Draw(d)) = ops.get(i).map(|o| &**o) {
                        if i == planned_end || !d.targets.same(&t) {
                            break;
                        }
                        if let Some(stop) = run.stop(d) {
                            pass_merge::note_split(stop);
                            break;
                        }
                        run.add(d);
                        let g = &d.pso;
                        depth_written |= g.depth_write;
                        steps.push(Render::Pipeline { pipeline: &g.pso });
                        let dss = match &no_depth {
                            Some(off) if g.depth_write => off,
                            _ => &g.dss,
                        };
                        steps.push(Render::DepthStencil { state: dss, stencil_ref: d.stencil_ref });
                        steps.push(Render::Rasterizer {
                            fill: g.raster[0],
                            cull: g.raster[1],
                            depth_clip: g.raster[2],
                            winding: g.raster[3],
                            depth_bias: g.bias[0],
                            slope_scale: g.bias[1],
                            clamp: g.bias[2],
                        });
                        steps.push(Render::BlendColorStencil { color: d.blend, stencil_ref: d.stencil_ref });
                        steps.push(Render::Viewports { viewports: std::slice::from_ref(&d.viewport) });
                        steps.push(Render::Scissors { rects: std::slice::from_ref(&d.scissor) });
                        let (tops, args, uniforms, vtable, zero_tlab) = &draw_offsets[i];
                        for (s, &top) in d.stages.iter().zip(tops) {
                            if let Some(b) = &s.heap {
                                steps.push(stage_buffer(s.bind, b, 0, msc::DESCRIPTOR_HEAP_BIND_POINT));
                            }
                            if let Some(b) = &s.sampler_heap {
                                steps.push(stage_buffer(s.bind, b, 0, msc::SAMPLER_HEAP_BIND_POINT));
                            }
                            if !s.top.is_empty() {
                                steps.push(stage_buffer(s.bind, &ring_buffer, top, msc::ARGUMENT_BUFFER_BIND_POINT));
                            } else if s.bind == super::metal_draw::STAGE_OBJECT {
                                steps.push(Render::ObjectBuffer { buffer: &ring_buffer, offset: *zero_tlab, index: msc::ARGUMENT_BUFFER_BIND_POINT });
                            }
                            if s.bind == STAGE_VERTEX {
                                // MSC's draw arguments and index type (IRRuntimeDrawPrimitives).
                                steps.push(stage_buffer(s.bind, &ring_buffer, *args, msc::DRAW_ARGUMENTS_BIND_POINT));
                                steps.push(stage_buffer(s.bind, &ring_buffer, *uniforms, msc::DRAW_UNIFORMS_BIND_POINT));
                                if let Some(fetch) = &d.vertex {
                                    steps.push(Render::VertexBytes { bytes: &fetch.table, index: msc::VERTEX_TABLE_BIND_POINT });
                                }
                            } else if s.bind == super::metal_draw::STAGE_OBJECT {
                                // MSC's geometry-emulation object/mesh ABI.
                                steps.push(Render::ObjectBuffer { buffer: &ring_buffer, offset: *args, index: msc::DRAW_ARGUMENTS_BIND_POINT });
                                steps.push(Render::ObjectBuffer { buffer: &ring_buffer, offset: *uniforms, index: msc::DRAW_UNIFORMS_BIND_POINT });
                                steps.push(Render::ObjectBuffer { buffer: &ring_buffer, offset: *vtable, index: msc::VERTEX_TABLE_BIND_POINT });
                                steps.push(Render::MeshBuffer { buffer: &ring_buffer, offset: *zero_tlab, index: msc::ARGUMENT_BUFFER_BIND_POINT });
                                steps.push(Render::MeshBuffer { buffer: &ring_buffer, offset: *args, index: msc::DRAW_ARGUMENTS_BIND_POINT });
                                steps.push(Render::MeshBuffer { buffer: &ring_buffer, offset: *uniforms, index: msc::DRAW_UNIFORMS_BIND_POINT });
                            }
                        }
                        let primitive = sys::WMTPrimitiveType(d.primitive);
                        steps.push(match &d.kind {
                            DrawKind::Vertices { count, instances, first, first_instance } => Render::Draw {
                                primitive_type: primitive,
                                vertex_start: u64::from(*first),
                                vertex_count: u64::from(*count),
                                instance_count: *instances,
                                base_instance: *first_instance,
                            },
                            DrawKind::Indexed { count, instances, base, first_instance, buffer, offset, index_type } => Render::DrawIndexed {
                                primitive_type: primitive,
                                index_type: *index_type,
                                index_count: u64::from(*count),
                                index_buffer: buffer,
                                index_offset: u64::from(*offset),
                                instance_count: *instances,
                                base_vertex: *base,
                                base_instance: *first_instance,
                            },
                            DrawKind::Mesh { groups } => Render::DrawMesh { groups: *groups, object_threads: [1, 1, 1], mesh_threads: g.mesh_threads },
                            DrawKind::Indirect { index, .. } => {
                                // One Metal indirect draw per record, with
                                // its MSC draw arguments.
                                for batch in batches.get(i - group_first).into_iter().flatten() {
                                    for r in 0..batch.record_count() {
                                        let Some(rec) = batch.record(r) else { continue };
                                        if g.mesh && g.geometry.is_none() {
                                            steps.push(Render::DrawMeshIndirect { arguments: rec.buffer, offset: rec.offset,
                                                object_threads: [1, 1, 1], mesh_threads: g.mesh_threads });
                                            continue;
                                        }
                                        if let Some(cfg) = g.geometry
                                            && let Some(template) = cfg.draw(3, 1, 0, 0, None)
                                            && let Some(bindings) = rec.rectangle_bindings()
                                        {
                                            steps.extend(bindings);
                                            steps.push(Render::DrawMeshIndirect {
                                                arguments: rec.buffer, offset: rec.offset,
                                                object_threads: template.object_threads, mesh_threads: template.mesh_threads,
                                            });
                                            continue;
                                        }
                                        if let Some(bind) = rec.msc_vertex_bindings() {
                                            steps.extend(bind);
                                        }
                                        steps.push(match index {
                                            Some((ib, io, ty, _)) => Render::DrawIndexedIndirect {
                                                primitive_type: primitive,
                                                index_type: *ty,
                                                index_buffer: ib,
                                                index_offset: *io,
                                                arguments: rec.buffer,
                                                offset: rec.offset,
                                            },
                                            None => Render::DrawIndirect { primitive_type: primitive, arguments: rec.buffer, offset: rec.offset },
                                        });
                                    }
                                }
                                i += 1;
                                continue;
                            }
                            DrawKind::Generated { indices, instances, base, first_instance } => Render::DrawIndexed {
                                primitive_type: primitive,
                                index_type: 1,
                                index_count: indices.len() as u64,
                                index_buffer: &ring_buffer,
                                index_offset: *vtable,
                                instance_count: *instances,
                                base_vertex: *base,
                                base_instance: *first_instance,
                            },
                            DrawKind::Geometry { draw, .. } => Render::DrawMesh {
                                groups: draw.groups,
                                object_threads: draw.object_threads,
                                mesh_threads: draw.mesh_threads,
                            },
                        });
                        i += 1;
                    }
                    diag::RENDER_PASSES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let rendered = {
                        let _phase = metal_phase::within(Phase::EncodeRenderPass);
                        cb.render_pass_with(&pass, &steps)
                    };
                    ok = encoded("render pass", rendered, || {
                        let colors: Vec<u32> = t.colors.iter().map(|c| c.as_ref().map_or(0, |c| c.pixel)).collect();
                        format!("{}x{} samples {} colors {:?} depth {:?} stencil {}", t.width, t.height, t.samples, colors, t.depth.as_ref().map(|d| d.pixel), t.stencil)
                    });
                    depth_sync.colour_may_change();
                    if ok && let Some(a) = &t.depth {
                        if depth_written {
                            ok = store_depth(&mut depth_sync, &cb, a);
                        } else if let Some(d) = &a.companion {
                            depth_sync.preserve(d, a.level, a.slice);
                        }
                        // Stencil writes are not told apart: a pass with
                        // a stencil attachment may have written it.
                        if let Some(twin) = &a.twin {
                            if ok && (depth_written || t.stencil) {
                                ok = store_twin(&mut depth_sync, &cb, Some(twin), a.level, a.slice);
                            } else {
                                depth_sync.preserve_twin(twin, a.level, a.slice);
                            }
                        }
                    }
                }
            }
            let cut = if external {
                None
            } else if pass_cap == 1 {
                Some("single operation")
            } else if i == planned_end {
                Some("estimated time")
            } else if split {
                Some("diagnostic pass")
            } else if split_event.is_some()
                && (matches!(*ops[group_start], MetalOp::Ambient(_)) || matches!(ops.get(i).map(|o| &**o), Some(MetalOp::Ambient(_))))
            {
                // The stand-in reads nothing but writes the image the resolve
                // just wrote (reached by address, untracked): a command
                // buffer of its own, after the resolve's and before the next.
                Some("ambient order")
            } else if bounded && (cb_dispatches >= pass_dispatches
                || matches!(*ops[group_start], MetalOp::Dispatch(_) | MetalOp::DispatchIndirect(_)))
            {
                Some("compute pass")
            } else {
                None
            };
            if ok && i < ops.len() && let Some(reason) = cut {
                let Some(split_event) = split_event else {
                    return work::reject("split event unavailable");
                };
                // The next command buffer waits for this one to finish: the
                // queue starts them in order but does not order their memory
                // (views reach title memory by GPU address, untracked), so
                // without the event they overlapped and raced
                // (`split_compute_runs_in_order`).
                let value = SPLIT_VALUE.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                cb.encode_signal_event(split_event, value);
                tracing::debug!(batch, command = cb.handle(), first = cb_start, end = i, reason, "Metal: command buffer operations");
                metal_phase::here(Phase::BoundedPassSubmit);
                let result = submit_checked(&cb, &ops[cb_start..i], true, "bounded pass");
                work::report(&cb, clamp_counter.take(), batch, &mut indirect_traces, &ops[cb_start..i]);
                if let Err(e) = result {
                    tracing::warn!(error = %e, "Metal: a bounded command buffer failed");
                    fuse::stop();
                    return false;
                }
                if let Some((consumers, sources, before)) = indirect_writes {
                    let after = match work::snapshot_words::<3>(&self.device, &self.queue, &sources) {
                        Ok(args) => args,
                        Err(e) => {
                            tracing::error!(%e, batch, producer = group_start, "Metal: indirect writer snapshot after failed");
                            return work::reject("indirect writer snapshot");
                        }
                    };
                    for (((consumer, c), before), after) in consumers.into_iter().zip(before).zip(after) {
                        tracing::debug!(batch, producer = group_start, consumer, records_va = c.records_va,
                            ?before, ?after, "Metal: indirect writer snapshot");
                    }
                }
                metal_phase::here(Phase::NewCommandBuffer);
                let Ok(next) = self.queue.command_buffer() else { return false };
                next.encode_wait_for_event(split_event, value);
                if !fence_encoders(&next) {
                    return work::reject("encoder fence unavailable");
                }
                metal_phase::here(Phase::RunBatchEncode);
                let total = work::SPLITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                tracing::info!(total, reason, ops = i - cb_start, first = work::kind(&ops[cb_start]),
                    estimated_us = work::reservation(&ops[cb_start..i]) / 1000, next = work::kind(&ops[i]),
                    next_us = work::reservation(&ops[i..=i]) / 1000, "Metal: command buffer split");
                cb = next;
                cb_start = i;
                cb_dispatches = 0;
            }
        }
        if !ok {
            return false;
        }
        // GPU-written ocean textures back into title memory (F44).
        if ops.iter().any(|o| matches!(**o, MetalOp::Dispatch(_) | MetalOp::DispatchIndirect(_))) {
            metal_phase::here(Phase::Writeback);
            if let Err(e) = self.writeback_all(&cb) {
                tracing::error!(error = %e, "Metal: writeback failed before commit");
                return work::reject("writeback unavailable");
            }
        }
        let encoded_at = started.elapsed();
        metal_phase::here(Phase::ResidencyCommit);
        self.commit_residency();
        if let Some(x) = ext {
            // The timeline commits it; this is reported once it completed.
            x.done = Some(Deferred { counter: clamp_counter.take(), traces: std::mem::take(&mut indirect_traces), batch });
            // (`_idle` ends the phase: left at "residency commit", the label
            // aged through whatever the thread did next, recording and
            // compiles, and the hang watch reported a stuck residency commit
            // at 3D entry in the 11-29 runs F, G, H, AR1 and AR2.)
            return true;
        }
        metal_phase::here(Phase::MainBatchSubmit);
        let committed_at = started.elapsed();
        tracing::debug!(batch, command = cb.handle(), first = cb_start, end = ops.len(), reason = "batch end", "Metal: command buffer operations");
        let waited = submit_checked(&cb, &ops[cb_start..], cb_start < ops.len(), "main batch");
        work::report(&cb, clamp_counter.take(), batch, &mut indirect_traces, &ops[cb_start..]);
        let waited_at = started.elapsed();
        let res = match waited {
            Ok(()) => {
                // The final-draw dossier: the presented texture right after
                // the draw into it ran (before a later clear).
                let wanted = std::mem::take(&mut *super::metal_draw::CAPTURE_AFTER.lock().unwrap_or_else(|e| e.into_inner()));
                for (resource, name) in wanted {
                    self.capture(resource as crate::object::This, &name);
                }
                true
            }
            Err(e) => {
                let (mut dispatches, mut draws, mut clears) = (0, 0, 0);
                for op in ops {
                    match &**op {
                        MetalOp::Dispatch(_) | MetalOp::DispatchIndirect(_) => dispatches += 1,
                        MetalOp::BufferCopy { .. } => unreachable!("split before encoding"),
                        MetalOp::Draw(_) => draws += 1,
                        MetalOp::Clear(_) | MetalOp::Copy(_) | MetalOp::FloatRowReadback { .. } | MetalOp::Resolve(_) | MetalOp::Ambient(_) => clears += 1,
                    }
                }
                static SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                if SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 8 {
                    let what = describe_fault_ops(ops);
                    let allocated = self.device.current_allocated_size().unwrap_or(0) >> 20;
                    let recommended =
                        self.device.recommended_max_working_set_size().unwrap_or(0) >> 20;
                    tracing::warn!(dispatches, draws, clears, first = ?what, allocated_mb = allocated, recommended_mb = recommended, error = %e, "Metal: a submission failed on the GPU");
                }
                if draws + clears > 0 && !super::metal_draw::DRAWS_BROKEN.swap(true, std::sync::atomic::Ordering::Relaxed) {
                    tracing::warn!("Metal: draws stop for this run (a submission with draws faulted); compute goes on");
                }
                false
            }
        };
        work::RUN_NS.fetch_add(started.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        let elapsed_ms = started.elapsed().as_millis() as u64;
        if elapsed_ms > 500 {
            let ms = |d: std::time::Duration| d.as_millis() as u64;
            tracing::warn!(
                ops = ops.len(),
                elapsed_ms,
                uploads_ms = ms(uploaded),
                residency_ms = ms(prologue - uploaded),
                encode_ms = ms(encoded_at - prologue),
                commit_ms = ms(committed_at - encoded_at),
                gpu_ms = ms(waited_at - committed_at),
                "Metal: slow run_batch"
            );
        }
        res
    }

    /// The heap entry for the view at `handle`, its stride table words (stride word, buffer
    /// view title address) and why the entry was left empty if it was.
    fn resolve_slot(&self, handle: u64) -> (DescriptorEntry, (u32, u64), Option<super::metal_heap::Missing>) {
        let (entry, stride_word, missing, view) = self.resolve_view(handle);
        if missing.is_some()
            && let Some(v) = &view
        {
            EMPTY[empty_kind(v)].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        (entry, stride_word, missing)
    }

    /// As [`Self::resolve_slot`], uncounted, with the view it read
    /// (shared with the P1 binding layer, [`prep`]).
    fn resolve_view(
        &self,
        handle: u64,
    ) -> (DescriptorEntry, (u32, u64), Option<super::metal_heap::Missing>, Option<crate::descriptor::View>) {
        if handle == 0 {
            return (DescriptorEntry::NULL, (0, 0), None, None);
        }
        exec_compute::external_phase_detail(47);
        let view = crate::descriptor::view(handle);
        let stride_word = view.as_ref().map_or((0, 0), |v| {
            (crate::descriptor::host::view_stride_word(v), crate::descriptor::host::view_address_word(v))
        });
        exec_compute::external_phase_detail(match &view {
            Some(crate::descriptor::View::Sampler(_) | crate::descriptor::View::ConsoleSampler(_)) => 48,
            Some(crate::descriptor::View::Shader(r, _) | crate::descriptor::View::Unordered(r, _, _))
                if crate::resource::buffer_bytes(*r as crate::object::This).is_none() => 49,
            Some(crate::descriptor::View::Placed(_, resource, _)) if resource[0] != 1 => 50,
            _ => 51,
        });
        let entry = match view.clone() {
            Some(crate::descriptor::View::Sampler(words)) => self.sampler_entry(&words).ok_or(super::metal_heap::Missing::NotYet),
            Some(crate::descriptor::View::ConsoleSampler(console)) => {
                // decoded to D3D12's description the way the D3D12 path does
                let d = crate::sampler::console(&console);
                let words = [
                    d.Filter.0 as u32,
                    d.AddressU.0 as u32,
                    d.AddressV.0 as u32,
                    d.AddressW.0 as u32,
                    d.MipLODBias.to_bits(),
                    d.MaxAnisotropy,
                    d.ComparisonFunc.0 as u32,
                    d.BorderColor[0].to_bits(),
                    d.BorderColor[1].to_bits(),
                    d.BorderColor[2].to_bits(),
                    d.BorderColor[3].to_bits(),
                    d.MinLOD.to_bits(),
                    d.MaxLOD.to_bits(),
                ];
                self.sampler_entry(&words).ok_or(super::metal_heap::Missing::NotYet)
            }
            Some(crate::descriptor::View::Shader(r, desc)) if crate::resource::buffer_bytes(r as crate::object::This).is_none() => self
                .texture_entry(r as crate::object::This, desc.as_ref().map(|d| &d[..]), false)
                .ok_or(super::metal_heap::Missing::NotYet),
            Some(crate::descriptor::View::Unordered(r, _, desc)) if crate::resource::buffer_bytes(r as crate::object::This).is_none() => self
                .texture_entry(r as crate::object::This, desc.as_ref().map(|d| &d[..]), true)
                .ok_or(super::metal_heap::Missing::NotYet),
            Some(crate::descriptor::View::Placed(unordered, resource, desc)) if resource[0] != 1 => {
                // a placed texture view: one resource per (address, description)
                let address = super::metal_views::placed_address(&desc);
                crate::resource::texture_at(address, &resource)
                    .and_then(|t| {
                        exec_compute::external_phase_detail(58);
                        self.texture_entry(t, Some(&desc[..10]), unordered)
                    })
                    .ok_or(super::metal_heap::Missing::NotYet)
            }
            Some(view) => {
                let e = {
                    let mut chunks = self.chunks();
                    super::metal_heap::entry(&view, &mut chunks)
                };
                match e {
                    Err(super::metal_heap::Missing::Typed { va, bytes, format }) => {
                        exec_compute::external_phase_detail(52);
                        self.typed_entry(va, bytes, format).ok_or(super::metal_heap::Missing::Typed { va, bytes, format })
                    }
                    e => e,
                }
            }
            None => Ok(DescriptorEntry::NULL),
        };
        let missing = entry.err();
        (entry.unwrap_or(DescriptorEntry::NULL), stride_word, missing, view)
    }

    fn ensure_heap(&self, heap: usize, count: u32, samplers: bool) -> bool {
        let cached = || self.heaps.lock().unwrap_or_else(|e| e.into_inner()).contains_key(&heap);
        if cached() {
            return true;
        }
        self.heap_allocations.with(heap, || {
            if cached() {
                return true;
            }
            let Some(made) = self.new_heap(count, samplers) else {
                return false;
            };
            self.heaps.lock().unwrap_or_else(|e| e.into_inner()).insert(heap, made);
            true
        })
    }

    /// The run of title-memory view slots after the `count` slots of view
    /// heap `heap`: its null view (`first`) and `entries` from view
    /// `made + 1` on. The run's first slot.
    pub(crate) fn memory_run(&self, heap: usize, count: u32, first: bool, made: u32, entries: &[DescriptorEntry]) -> Option<u32> {
        if !self.ensure_heap(heap, count, false) {
            return None;
        }
        let heaps = self.heaps.lock().unwrap_or_else(|e| e.into_inner());
        let h = heaps.get(&heap)?;
        let base = h.count.max(victory_shader::emit::SLOT_STRIDES_COUNT);
        if base + 1 + made + entries.len() as u32 > h.capacity {
            return None;
        }
        // SAFETY: every slot written is below the capacity checked above.
        unsafe {
            if first {
                h.entries.add(base as usize).write(DescriptorEntry::NULL);
            }
            for (k, e) in entries.iter().enumerate() {
                h.entries.add((base + 1 + made) as usize + k).write(*e);
            }
        }
        Some(base)
    }

    /// Writes slot `index` of title heap `heap` (`count` slots) from the
    /// view at `handle`; returns the Metal heap buffer, stride table GPU address,
    /// and why the slot was left empty if it was.
    pub(crate) fn refresh_slot(
        &self,
        heap: usize,
        count: u32,
        samplers: bool,
        index: u32,
        handle: u64,
    ) -> Option<(Buffer, u64, Option<super::metal_heap::Missing>)> {
        let ((entry, stride_word, missing), pins) = super::metal_mirrors::slot_scope(|| self.resolve_slot(handle));
        if !self.ensure_heap(heap, count, samplers) {
            return None;
        }
        let heaps = self.heaps.lock().unwrap_or_else(|e| e.into_inner());
        let h = heaps.get(&heap)?;
        if index >= h.count {
            return None;
        }
        // SAFETY: index < count, the entries' memory holds >= count entries.
        unsafe { super::metal_heap::store_entry(h.entries.add(index as usize), entry) };
        super::metal_mirrors::slot_written(heap, index, pins);
        if let Some((_, strides_ptr)) = h.strides {
            // SAFETY: the strides table holds SLOT_STRIDES_DWORDS dwords (`new_heap`).
            unsafe { crate::descriptor::host::write_stride_slot(strides_ptr, index, stride_word.0, stride_word.1) };
        }
        let strides_gpu = h.strides.as_ref().map_or(0, |(b, _)| b.gpu_address);
        Some((h.buffer.clone(), strides_gpu, missing))
    }

    /// Mirrors all descriptor slots dirtied since the last sync for `heap`,
    /// returning `(heap_buffer, strides_gpu)`.
    /// The heap's buffer and strides address when it exists and no slot of
    /// it waits to be synced ([`sync_heap`] would do nothing but return
    /// these).
    pub(crate) fn clean_heap(&self, heap: usize) -> Option<(Buffer, u64)> {
        let dirty = DIRTY_SLOTS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .is_some_and(|m| m.get(&heap).is_some_and(|s| !s.is_empty()));
        if dirty {
            return None;
        }
        let heaps = self.heaps.lock().unwrap_or_else(|e| e.into_inner());
        let h = heaps.get(&heap)?;
        Some((h.buffer.clone(), h.strides.as_ref().map_or(0, |(b, _)| b.gpu_address)))
    }

    pub(crate) fn sync_heap(&self, heap: usize, count: u32, samplers: bool) -> Option<(Buffer, u64)> {
        super::metal_texture::drain_remap_partial();
        let dirty: Vec<(u32, u64)> = DIRTY_SLOTS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_mut()
            .and_then(|m| m.remove(&heap))
            .map(|m| m.into_iter().collect())
            .unwrap_or_default();
        let started = (!dirty.is_empty()).then(std::time::Instant::now);
        let slots = dirty.len();
        exec_compute::external_phase_detail(34);
        let resolved: Vec<(u32, DescriptorEntry, (u32, u64), Option<victory_metal::chunks::Pins>)> = dirty
            .into_iter()
            .filter(|&(idx, _)| idx < count)
            .map(|(idx, handle)| {
                let ((entry, stride_word, _), pins) = super::metal_mirrors::slot_scope(|| self.resolve_slot(handle));
                (idx, entry, stride_word, pins)
            })
            .collect();
        exec_compute::external_phase_detail(35);
        if !self.flush_uploads() {
            return None;
        }
        exec_compute::external_phase_detail(36);
        if !self.ensure_heap(heap, count, samplers) {
            return None;
        }
        exec_compute::external_phase_detail(37);
        let heaps = self.heaps.lock().unwrap_or_else(|e| e.into_inner());
        let h = heaps.get(&heap)?;
        for (idx, entry, stride_word, pins) in resolved {
            if idx < h.count {
                // SAFETY: idx < h.count.
                unsafe { super::metal_heap::store_entry(h.entries.add(idx as usize), entry) };
                super::metal_mirrors::slot_written(heap, idx, pins);
                if let Some((_, strides_ptr)) = h.strides {
                    // SAFETY: the strides table holds SLOT_STRIDES_DWORDS dwords (`new_heap`).
                    unsafe { crate::descriptor::host::write_stride_slot(strides_ptr, idx, stride_word.0, stride_word.1) };
                }
            }
        }
        let strides_gpu = h.strides.as_ref().map_or(0, |(b, _)| b.gpu_address);
        let out = Some((h.buffer.clone(), strides_gpu));
        if let Some(started) = started {
            let elapsed_ms = started.elapsed().as_millis() as u64;
            if elapsed_ms > 500 {
                tracing::warn!(slots, elapsed_ms, "Metal: slow sync_heap");
            }
        }
        out
    }

    /// Resident 32 MiB zero-initialized scratch buffer for spilled wave64-on-wave32 helpers.
    pub(crate) fn wave_scratch_gpu(&self) -> u64 {
        self.wave_scratch
            .get_or_init(|| {
                let (buffer, _) = self.wrap_zeroed(32 << 20)?;
                self.add_resident(&[buffer.handle()]);
                Some(buffer)
            })
            .as_ref()
            .map_or(0, |b| b.gpu_address)
    }

    /// The entry of a typed buffer view: a texture buffer view of the
    /// title range in the view's format, made once per (range, format).
    /// The view starts at an aligned offset; the rest goes in the entry's
    /// metadata as an offset in elements (at most 255, MSC's field).
    fn typed_entry(&self, va: u64, bytes: u64, format: u32) -> Option<DescriptorEntry> {
        use victory_metal::sys::{WMTPixelFormat, WMTTextureType, WMTTextureUsage};
        use victory_metal::texture::TextureDescriptor;
        let key = (va, bytes, format);
        if let Some((_, e)) = self.typed.lock().unwrap_or_else(|e| e.into_inner()).get(&key) {
            return Some(*e);
        }
        let pixel = super::metal_map::map_pixel_format(format as i32)?;
        let elem = u64::from(super::metal_map::format_props(format as i32)?.block_size_bytes);
        if elem == 0 {
            return None;
        }
        // Cached for good (the texture view keeps the span's address).
        let (buffer, offset) = super::metal_mirrors::forever(|| self.chunks().window_buffer(va, bytes))?;
        let pixel = WMTPixelFormat(pixel as u32);
        // SAFETY: a plain query.
        let align = unsafe { victory_metal::sys::MTLDevice_minimumLinearTextureAlignmentForPixelFormat(self.device.handle(), pixel) }.max(1);
        let start = offset / align * align;
        let skip = offset - start;
        if skip % elem != 0 || skip / elem > 255 {
            return None;
        }
        let width = (skip + bytes) / elem;
        let desc = TextureDescriptor {
            pixel_format: pixel,
            width: u32::try_from(width).ok()?,
            height: 1,
            depth: 1,
            array_length: 1,
            type_: WMTTextureType::WMTTextureTypeTextureBuffer,
            mipmap_level_count: 1,
            sample_count: 1,
            usage: WMTTextureUsage(1 | 2), // shader read | write
            ..Default::default()
        };
        let row = (width * elem).next_multiple_of(align);
        // SAFETY: the view lies inside the buffer (window_buffer covers
        // offset..offset+bytes); the buffer lives in the chunk manager and
        // the view keeps it alive.
        let view = unsafe { buffer.new_texture(&desc, start, row) }.ok()?;
        let id = view.gpu_resource_id();
        if id == 0 {
            return None;
        }
        let entry = DescriptorEntry::typed_buffer(buffer.gpu_address + offset, bytes, id, (skip / elem) as u32);
        self.typed.lock().unwrap_or_else(|e| e.into_inner()).insert(key, (view, entry));
        Some(entry)
    }

    /// The entry of a sampler from its D3D12_SAMPLER_DESC words (filter,
    /// address U/V/W, mip LOD bias, max anisotropy, comparison, border
    /// color ×4, min/max LOD): a sampler state usable from argument
    /// buffers, made once per description.
    /// The GPU detile kernels (compiled once).
    pub(crate) fn detiler(&self) -> Option<&super::metal_detile::Detiler> {
        self.detiler
            .get_or_init(|| match super::metal_detile::Detiler::new(&self.device) {
                Ok(d) => Some(d),
                Err(e) => {
                    tracing::warn!(error = %e, "Metal: the detile kernels did not compile; textures are detiled on the CPU");
                    None
                }
            })
            .as_ref()
    }

    fn sampler_entry(&self, w: &[u32; 13]) -> Option<DescriptorEntry> {
        use super::metal_map::{map_address_mode, map_border_color, map_compare_function, map_sampler_filter};
        use victory_metal::sampler::SamplerDescriptor;
        use victory_metal::sys::{WMTCompareFunction, WMTSamplerAddressMode, WMTSamplerBorderColor, WMTSamplerMinMagFilter, WMTSamplerMipFilter};
        if let Some((_, e)) = self.samplers.lock().unwrap_or_else(|e| e.into_inner()).get(w) {
            return Some(*e);
        }
        let f = map_sampler_filter(w[0] as i32)?;
        let addr = |v: u32| map_address_mode(v as i32).map(|m| WMTSamplerAddressMode(m as _));
        let lod_bias = f32::from_bits(w[4]);
        let border = map_border_color([f32::from_bits(w[7]), f32::from_bits(w[8]), f32::from_bits(w[9]), f32::from_bits(w[10])]);
        let compare = if f.compare { map_compare_function(w[6] as i32)? as u32 } else { 7 }; // MTLCompareFunctionAlways
        let desc = SamplerDescriptor {
            min_filter: WMTSamplerMinMagFilter(f.min_filter as _),
            mag_filter: WMTSamplerMinMagFilter(f.mag_filter as _),
            mip_filter: WMTSamplerMipFilter(f.mip_filter as _),
            s_address_mode: addr(w[1])?,
            t_address_mode: addr(w[2])?,
            r_address_mode: addr(w[3])?,
            border_color: WMTSamplerBorderColor(border.border_color as _),
            compare_function: WMTCompareFunction(compare as _),
            lod_min_clamp: f32::from_bits(w[11]).max(0.0),
            lod_max_clamp: f32::from_bits(w[12]).min(1000.0),
            max_anisotropy: if f.anisotropic { w[5].clamp(1, 16) } else { 1 },
            normalized_coords: true,
            lod_average: false,
            support_argument_buffers: true,
        };
        let key = [
            desc.min_filter.0 as u32,
            desc.mag_filter.0 as u32,
            desc.mip_filter.0 as u32,
            desc.s_address_mode.0 as u32,
            desc.t_address_mode.0 as u32,
            desc.r_address_mode.0 as u32,
            desc.border_color.0 as u32,
            desc.compare_function.0 as u32,
            desc.lod_min_clamp.to_bits(),
            desc.lod_max_clamp.to_bits(),
            desc.max_anisotropy,
        ];
        let state = {
            let mut states = self.sampler_states.lock().unwrap_or_else(|e| e.into_inner());
            match states.get(&key) {
                Some(s) => s.clone(),
                None => {
                    let s = self.device.new_sampler_state(&desc).ok()?;
                    states.insert(key, s.clone());
                    let n = states.len();
                    if n == 768 || n == 1024 || (n > 1024 && n.is_power_of_two()) {
                        tracing::warn!(distinct = n, "Metal: distinct sampler states (Apple7 samples wrong past 1024)");
                    }
                    s
                }
            }
        };
        let id = state.gpu_resource_id();
        if id == 0 {
            return None;
        }
        let entry = DescriptorEntry::sampler(id, lod_bias);
        self.samplers.lock().unwrap_or_else(|e| e.into_inner()).insert(*w, (state, entry));
        Some(entry)
    }

    fn static_sampler_entry(&self, s: &StaticSampler) -> Option<DescriptorEntry> {
        let border: [f32; 4] = match s.border_color {
            0 => [0.0, 0.0, 0.0, 0.0],
            1 | 3 => [0.0, 0.0, 0.0, 1.0],
            _ => [1.0, 1.0, 1.0, 1.0],
        };
        let words = [
            s.filter,
            s.address_u,
            s.address_v,
            s.address_w,
            s.mip_lod_bias.to_bits(),
            s.max_anisotropy,
            s.comparison_func,
            border[0].to_bits(),
            border[1].to_bits(),
            border[2].to_bits(),
            border[3].to_bits(),
            s.min_lod.to_bits(),
            s.max_lod.to_bits(),
        ];
        self.sampler_entry(&words)
    }

    /// Binds MSC's static sampler table (the `Table` location at `num_params`
    /// in `top`) to a resident Metal buffer of `DescriptorEntry`s. Without it
    /// that pointer stays 0 in the top-level argument buffer and every sample
    /// through a static sampler reads zeros.
    pub(crate) fn bind_static_samplers(
        &self,
        top: &mut TopLevel,
        num_params: usize,
        samplers: &[StaticSampler],
    ) -> Result<(), String> {
        if samplers.is_empty() {
            return Ok(());
        }
        let mut bytes = Vec::with_capacity(samplers.len() * size_of::<DescriptorEntry>());
        for s in samplers {
            let e = self.static_sampler_entry(s).ok_or_else(|| format!("unsupported static sampler {s:?}"))?;
            bytes.extend_from_slice(&e.gpu_va.to_le_bytes());
            bytes.extend_from_slice(&e.texture_view_id.to_le_bytes());
            bytes.extend_from_slice(&e.metadata.to_le_bytes());
        }
        let gpu_address = {
            let mut tables = self.static_sampler_tables.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(buf) = tables.get(&bytes) {
                buf.gpu_address
            } else {
                let buf = self.device.shared_buffer(&bytes).map_err(|e| e.to_string())?;
                self.add_resident(&[buf.handle()]);
                let addr = buf.gpu_address;
                tables.insert(bytes, buf);
                addr
            }
        };
        if !top.set_static_samplers(num_params, gpu_address) {
            return Err(format!(
                "static sampler table missing from top-level layout (num_params={num_params}, layout={:?})",
                top.layout
            ));
        }
        Ok(())
    }

    fn new_ring(&self, capacity: usize) -> Option<Ring> {
        #[cfg(test)]
        if work::FAULT.get() == Some("ring") { return None; }
        let bytes = (capacity * size_of::<DescriptorEntry>()).next_multiple_of(64 << 10);
        let (buffer, mem) = self.wrap_zeroed(bytes)?;
        self.add_resident(&[buffer.handle()]);
        Some(Ring { buffer, entries: mem.cast(), capacity: bytes / size_of::<DescriptorEntry>() })
    }

    fn new_heap(&self, count: u32, samplers: bool) -> Option<MetalHeap> {
        let capacity = if samplers {
            count
        } else {
            count.max(victory_shader::emit::SLOT_STRIDES_COUNT) + memory::slots() + 1
        };
        let bytes = (capacity as usize * size_of::<DescriptorEntry>()).next_multiple_of(64 << 10);
        let (buffer, mem) = self.wrap_zeroed(bytes)?;
        let buffer = if super::metal_mirrors::evict_on() { buffer.tracked() } else { buffer };
        let strides = if samplers {
            None
        } else {
            let sbytes = (victory_shader::emit::SLOT_STRIDES_DWORDS as usize * 4).next_multiple_of(64 << 10);
            let (sbuf, smem) = self.wrap_zeroed(sbytes)?;
            Some((sbuf, smem.cast::<u32>()))
        };
        if let Some((sbuf, _)) = &strides {
            self.add_resident(&[buffer.handle(), sbuf.handle()]);
        } else {
            self.add_resident(&[buffer.handle()]);
        }
        Some(MetalHeap { buffer, entries: mem.cast(), count, capacity, strides })
    }

    fn wrap_zeroed(&self, bytes: usize) -> Option<(Buffer, *mut u8)> {
        use victory_platform::mem::{self, Protect};

        // SAFETY: alloc chooses a fresh range and commits zero-filled pages.
        let at = unsafe { mem::alloc(None, bytes, Protect::READ_WRITE) }.ok()?;
        // SAFETY: the resulting allocation is kept for the life of the process.
        if let Ok(buffer) = unsafe { self.device.wrap(at.cast(), bytes as u64) } {
            return Some((buffer, at));
        }
        // SAFETY: the failed wrap did not take ownership of this allocation.
        let _ = unsafe { mem::release(at, bytes) };
        None
    }

    fn make_compute(&self, p: &HostPipeline) -> Result<MetalCompute, String> {
        if !p.compute {
            return Err("not a compute pipeline".into());
        }
        let stage = p.stages.first().ok_or("no stage")?;
        if let Some(why) = msc_known_crash(&stage.shader.hash) {
            return Err(why);
        }
        let host = &stage.translated().host;
        let _pool = victory_metal::Pool::new();
        let params = root_params(host);
        let samplers = static_samplers(host);
        let path = msc_cache_path(&host.dxil, &params, &samplers);
        if let Some(path) = &path
            && let Ok(bytes) = crate::read_file(path)
            && let Some(mut converted) = victory_metal::msc::Converted::from_bytes(&bytes)
        {
            match self.device.compute_pipeline_converted(&converted) {
                Ok(pso) => {
                    note_used_vmsc(path);
                    self.bind_static_samplers(&mut converted.top_level, params.len(), &samplers)?;
                    return Ok(MetalCompute { cost_ns: Default::default(), name: p.name.clone(), pso, threadgroup: converted.threadgroup.map(u64::from), top_level: converted.top_level });
                }
                Err(e) => tracing::debug!(error = %e, "a cached Metal pipeline did not load; converting again"),
            }
        }
        let (pso, mut converted) = self.device.compute_pipeline_dxil(&host.dxil, &params, &samplers).map_err(|e| e.to_string())?;
        if let Some(path) = &path {
            let tmp = tmp_path(path);
            if std::fs::write(&tmp, converted.to_bytes()).is_ok() {
                let _ = std::fs::rename(&tmp, path);
            }
            note_used_vmsc(path);
        }
        self.bind_static_samplers(&mut converted.top_level, params.len(), &samplers)?;
        Ok(MetalCompute { cost_ns: Default::default(), name: p.name.clone(), pso, threadgroup: converted.threadgroup.map(u64::from), top_level: converted.top_level })
    }
}


/// `VICTORY_METAL_USED_VMSC=<file>`: the cache file name of every compute
/// pipeline the run made, one line each (appended). The offline archive
/// build (`victory-warm-metal --archive <dir> --only <file>`) makes just
/// those: about 0.5 MB of archive a pipeline, too much for all 10,755.
fn note_used_vmsc(path: &std::path::Path) {
    static FILE: OnceLock<Option<std::sync::Mutex<std::fs::File>>> = OnceLock::new();
    let Some(file) = FILE.get_or_init(|| {
        let to = std::env::var_os("VICTORY_METAL_USED_VMSC").filter(|v| !v.is_empty())?;
        std::fs::OpenOptions::new().create(true).append(true).open(to).ok().map(std::sync::Mutex::new)
    }) else {
        return;
    };
    if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
        use std::io::Write;
        let _ = writeln!(file.lock().unwrap_or_else(|e| e.into_inner()), "{name}");
    }
}

/// Compute shaders whose Metal translation Metal Shader Converter 4.0.3
/// crashes on (a bus error in its own optimizer, `InstCombinerImpl::
/// visitPHINode`, with or without bounds checks; `metal-shaderconverter`
/// natively and under Wine alike). A crash inside MSC can end the process,
/// so they are not converted and their dispatches are dropped ("no Metal
/// pipeline"). By the console shader's hash, which no translator change
/// moves. `VICTORY_MSC_TRY_KNOWN_CRASHES=1` converts them anyway (after an
/// MSC update, say); `metal_msc_check_tests` checks them one a process.
const MSC_KNOWN_CRASHES: [&str; 2] = ["926c46bab3b86bd6", "a10179ab7eda0dc3"];

pub(crate) fn msc_known_crash(shader: &str) -> Option<String> {
    static TRY: OnceLock<bool> = OnceLock::new();
    let known = MSC_KNOWN_CRASHES.iter().find(|h| shader.len() >= 8 && (h.starts_with(shader) || shader.starts_with(**h)))?;
    if *TRY.get_or_init(|| std::env::var("VICTORY_MSC_TRY_KNOWN_CRASHES").is_ok_and(|v| v == "1")) {
        return None;
    }
    Some(format!("Metal Shader Converter crashes on compute {known} (InstCombine): not converted"))
}

/// A temporary name beside `path` that no other writer uses: pipelines are
/// made on several threads (prebuild workers, recording threads), and two
/// may convert the same shader at once; each writes its own file, then
/// renames it into place.
pub(crate) fn tmp_path(path: &std::path::Path) -> std::path::PathBuf {
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    path.with_extension(format!("tmp{}.{n}", std::process::id()))
}

/// Where Metal Shader Converter's output for a shader and root signature is
/// kept between runs: `VICTORY_METAL_CACHE`, else `<VICTORY_CACHE_DIR>/metal`.
/// The name is a hash of the DXIL, the signature and the converter version.
pub(crate) fn msc_cache_path(
    dxil: &[u8],
    params: &[victory_metal::msc::RootParam],
    samplers: &[victory_metal::msc::StaticSampler],
) -> Option<std::path::PathBuf> {
    static DIR: OnceLock<Option<std::path::PathBuf>> = OnceLock::new();
    let dir = DIR.get_or_init(|| {
        let dir = std::env::var_os("VICTORY_METAL_CACHE")
            .filter(|v| !v.is_empty())
            .map(std::path::PathBuf::from)
            .or_else(|| std::env::var_os("VICTORY_CACHE_DIR").filter(|v| !v.is_empty()).map(|d| std::path::PathBuf::from(d).join("metal")))?;
        crate::make_dir(&dir).ok()?;
        tracing::info!(dir = %dir.display(), "Metal pipeline cache");
        Some(dir)
    });
    let dir = dir.as_ref()?;
    let mut h = blake3::Hasher::new();
    h.update(b"msc-4.0.3/bounds-check/v1\0");
    // Unchecked conversions (P7 allow-list) live under their own names;
    // checked ones keep the names they always had (warm caches stay valid).
    if !victory_metal::msc::bounds_check(dxil) {
        h.update(b"no-bounds-check\0");
    }
    h.update(dxil);
    h.update(format!("{params:?}{samplers:?}").as_bytes());
    Some(dir.join(format!("{}.vmsc", &h.finalize().to_hex()[..32])))
}

/// One root parameter of a translated shader's Metal root signature, in
/// order: user data constants, root CBVs, then the title's root SRVs/UAVs
/// as one-view tables (bounded, as the D3D12 path's tables), victory's own
/// (strides, memory directory, faults) as root descriptors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RootSlot {
    Constants(u32),
    Cbv(u8),
    Srv(u8),
    Uav(u8),
    TableSrv(u8),
    TableUav(u8),
}

pub(crate) fn root_layout(t: &HostShader) -> Vec<RootSlot> {
    use victory_shader::emit::{SLOT_DIAG, SLOT_FAULTS, SLOT_MEMORY, SLOT_STRIDES, SLOT_WAVE_SCRATCH};
    let mut out = Vec::new();
    let dwords = t.user_data_dwords();
    if dwords > 0 {
        out.push(RootSlot::Constants(dwords));
    }
    out.extend(t.root_cbvs.iter().map(|&s| RootSlot::Cbv(s)));
    out.extend(t.root_srvs.iter().map(|&s| if s == SLOT_STRIDES || s == SLOT_MEMORY { RootSlot::Srv(s) } else { RootSlot::TableSrv(s) }));
    out.extend(t.root_uavs.iter().map(|&s| if s == SLOT_FAULTS || s == SLOT_WAVE_SCRATCH || s == SLOT_DIAG { RootSlot::Uav(s) } else { RootSlot::TableUav(s) }));
    out
}

/// The root signature of [`root_layout`] for Metal Shader Converter.
pub(crate) fn root_params(t: &HostShader) -> Vec<RootParam> {
    let space = ROOT_CBV_SPACE;
    root_layout(t)
        .into_iter()
        .map(|r| match r {
            RootSlot::Constants(num) => RootParam::Constants { register: 0, space: USER_DATA_SPACE, num },
            RootSlot::Cbv(s) => RootParam::Cbv { register: s.into(), space },
            RootSlot::Srv(s) => RootParam::Srv { register: s.into(), space },
            RootSlot::Uav(s) => RootParam::Uav { register: s.into(), space },
            RootSlot::TableSrv(s) => RootParam::TableSrv { register: s.into(), space },
            RootSlot::TableUav(s) => RootParam::TableUav { register: s.into(), space },
        })
        .collect()
}

/// The static samplers of a translated shader: `s<n>` in space 0.
pub(crate) fn static_samplers(t: &HostShader) -> Vec<StaticSampler> {
    t.static_samplers
        .iter()
        .enumerate()
        .map(|(i, s)| StaticSampler {
            filter: s.filter,
            address_u: s.address[0],
            address_v: s.address[1],
            address_w: s.address[2],
            mip_lod_bias: s.mip_lod_bias,
            max_anisotropy: s.max_anisotropy,
            comparison_func: s.comparison,
            border_color: s.border,
            min_lod: s.min_lod,
            max_lod: s.max_lod,
            shader_register: i as u32,
            register_space: 0,
        })
        .collect()
}

/// P2 census of vertex/pixel pipelines already accepted by the legacy host.
/// Each stage gets standard MSC conversion on a background thread; only
/// pipelines without a vertex input layout are tested for PSO creation.
/// This does not exercise the draw path's synthesized stage-in or mesh PSOs.
/// Off unless `VICTORY_METAL_CENSUS=1`.
pub(crate) fn census_graphics(
    shaders: Vec<std::sync::Arc<crate::pipeline::Shader>>,
    input: super::metal_render_map::PipelineStateInput,
) {
    static ON: OnceLock<bool> = OnceLock::new();
    if mode() != Mode::Compute || !*ON.get_or_init(|| std::env::var("VICTORY_METAL_CENSUS").is_ok_and(|v| v == "1")) {
        return;
    }
    type Job = (Vec<std::sync::Arc<crate::pipeline::Shader>>, super::metal_render_map::PipelineStateInput);
    static TX: OnceLock<Option<std::sync::Mutex<std::sync::mpsc::Sender<Job>>>> = OnceLock::new();
    let tx = TX.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::channel::<Job>();
        std::thread::Builder::new()
            .name("metal census".into())
            .spawn(move || {
                let mut c = Census::default();
                for (shaders, input) in rx {
                    c.one(&shaders, &input);
                }
            })
            .ok()?;
        Some(std::sync::Mutex::new(tx))
    });
    if let Some(tx) = tx {
        let _ = tx.lock().unwrap_or_else(|e| e.into_inner()).send((shaders, input));
    }
}

#[derive(Default)]
struct Census {
    pipelines: u64,
    made: u64,
    stage_ok: u64,
    stage_failed: u64,
    pipeline_failed: u64,
    with_inputs: u64,
    reasons: HashMap<String, u64>,
}

impl Census {
    fn one(&mut self, shaders: &[std::sync::Arc<crate::pipeline::Shader>], input: &super::metal_render_map::PipelineStateInput) {
        let Some(m) = backend() else { return };
        let _pool = victory_metal::Pool::new();
        self.pipelines += 1;
        let needs_stage_in = !input.elements.is_empty();
        if needs_stage_in {
            self.with_inputs += 1;
        }
        let mut vertex = None;
        let mut fragment = None;
        let mut failed = false;
        for s in shaders {
            let stage = match s.stage {
                "vertex" => victory_metal::msc::Stage::Vertex,
                "pixel" => victory_metal::msc::Stage::Fragment,
                other => {
                    self.stage_failed += 1;
                    failed = true;
                    self.reason(format!("{other} stage outside vertex/pixel census"));
                    continue;
                }
            };
            let Some(t) = s.translated() else {
                self.stage_failed += 1;
                failed = true;
                self.reason(format!("{} stage: no host translation", s.stage));
                continue;
            };
            match convert_cached(&t.host, stage).and_then(|c| m.device.library(&c.metallib).map(|l| (l, c.entry)).map_err(|e| e.to_string())) {
                Ok(lib) => {
                    self.stage_ok += 1;
                    if stage == victory_metal::msc::Stage::Vertex {
                        vertex = Some(lib);
                    } else {
                        fragment = Some(lib);
                    }
                }
                Err(e) => {
                    self.stage_failed += 1;
                    failed = true;
                    self.reason(format!("{} stage: {e}", s.stage));
                }
            }
        }
        if !needs_stage_in && !failed && let Some((vlib, vname)) = &vertex {
            use super::metal_render_map as map;
            let mapped = map::map_pipeline_state(input);
            let result = map::check_integer_blending(&mapped.color).and_then(|()| {
                let desc = render_desc(&mapped);
                m.device
                    .render_pipeline_desc((vlib, vname), fragment.as_ref().map(|(l, n)| (l, n.as_str())), &desc)
                    .map_err(|e| e.to_string())
            });
            match result {
                Ok(_) => self.made += 1,
                Err(e) => {
                    self.pipeline_failed += 1;
                    self.reason(format!("pipeline: {e}"));
                }
            }
        }
        if self.pipelines.is_power_of_two() || self.pipelines.is_multiple_of(256) {
            let pipeline_attempts = self.made + self.pipeline_failed;
            tracing::info!(
                pipelines = self.pipelines,
                made = self.made,
                stages_converted = self.stage_ok,
                stages_failed = self.stage_failed,
                pipelines_refused = self.pipeline_failed,
                with_vertex_inputs = self.with_inputs,
                pipeline_attempts,
                pipelines_not_attempted = self.pipelines - pipeline_attempts,
                scope = "legacy-accepted vertex/pixel; no stage-in or mesh PSOs",
                "Metal census of graphics pipelines"
            );
        }
    }

    fn reason(&mut self, text: String) {
        let key: String = text.chars().take(160).collect();
        let n = self.reasons.entry(key.clone()).or_insert(0);
        *n += 1;
        if *n == 1 && self.reasons.len() <= 48 {
            tracing::warn!(reason = %key, "Metal census: a graphics pipeline did not make it (first of its kind)");
        }
    }
}

/// Whether a cached conversion can be used for `stage`: a mesh stage
/// needs its threadgroup size, which conversions by older converter
/// libraries left at zero (150 such `.Mesh.vmsc` in `warm-metal-m4`; the
/// game converted ~90 of them again in every V0 run, the 15–24 s stall
/// entering 3D). [`super::metal_warm`] applies the same rule.
pub(crate) fn cached_usable(stage: victory_metal::msc::Stage, c: &victory_metal::msc::Converted) -> bool {
    !(stage == victory_metal::msc::Stage::Mesh && c.threadgroup == [0, 0, 0])
}

/// One stage through Metal Shader Converter, from the disk cache when there.
pub(crate) fn convert_cached(host: &HostShader, stage: victory_metal::msc::Stage) -> Result<victory_metal::msc::Converted, String> {
    let params = root_params(host);
    let samplers = static_samplers(host);
    let path = msc_cache_path(&host.dxil, &params, &samplers).map(|p| p.with_extension(format!("{stage:?}.vmsc")));
    if let Some(path) = &path
        && let Ok(bytes) = crate::read_file(path)
        && let Some(c) = victory_metal::msc::Converted::from_bytes(&bytes)
        && cached_usable(stage, &c)
    {
        return Ok(c);
    }
    let c = victory_metal::msc::convert(&host.dxil, stage, &params, &samplers).map_err(|e| e.to_string())?;
    if let Some(path) = &path {
        let tmp = tmp_path(path);
        if std::fs::write(&tmp, c.to_bytes()).is_ok() {
            let _ = std::fs::rename(&tmp, path);
        }
    }
    Ok(c)
}

/// F7's map as victory-metal's render pipeline description.
pub(crate) fn render_desc(map: &super::metal_render_map::RenderPipelineMap) -> victory_metal::render::RenderPipelineDesc {
    let mut d = victory_metal::render::RenderPipelineDesc::default();
    for (out, c) in d.colors.iter_mut().zip(&map.color) {
        let Some(c) = c else { continue };
        out.pixel_format = c.pixel_format.map_or(0, |f| f as u64 as u32);
        // D3D12 ignores blending on integer targets; Metal aborts the
        // process on it (a descriptor validation assertion).
        out.blending = c.blending_enabled && !integer_format(out.pixel_format);
        out.src_rgb = c.source_rgb_factor.map_or(1, |f| f as u64 as u8);
        out.dst_rgb = c.destination_rgb_factor.map_or(0, |f| f as u64 as u8);
        out.op_rgb = c.rgb_operation.map_or(0, |f| f as u64 as u8);
        out.src_alpha = c.source_alpha_factor.map_or(1, |f| f as u64 as u8);
        out.dst_alpha = c.destination_alpha_factor.map_or(0, |f| f as u64 as u8);
        out.op_alpha = c.alpha_operation.map_or(0, |f| f as u64 as u8);
        out.write_mask = c.write_mask.0 as u8;
    }
    d.depth_format = map.depth_format.map_or(0, |f| f as u64 as u32);
    d.stencil_format = map.stencil_format.map_or(0, |f| f as u64 as u32);
    d.sample_count = map.raster_sample_count.clamp(1, 8) as u8;
    d.alpha_to_coverage = map.alpha_to_coverage;
    d.topology_class = map.input_primitive_topology.map_or(0, |t| t as u64 as u32);
    d
}

/// Integer (uint/sint) Metal pixel formats: never blendable.
pub(crate) fn integer_format(f: u32) -> bool {
    matches!(f, 13 | 14 | 23 | 24 | 33 | 34 | 53 | 54 | 63 | 64 | 73 | 74 | 91 | 103 | 104 | 113 | 114 | 123 | 124)
}

/// Whether a pass encoded; a failure (the whole submission is then dropped)
/// logged the first times with what the pass was.
fn encoded(what: &str, r: victory_metal::Result<()>, detail: impl FnOnce() -> String) -> bool {
    match r {
        Ok(()) => true,
        Err(e) => {
            static SEEN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 16 {
                tracing::warn!(error = %e, detail = %detail(), "Metal: a {what} did not encode; the submission is dropped");
            }
            false
        }
    }
}

#[cfg(test)]
#[path = "metal_depth_replay_tests.rs"]
mod depth_replay_tests;

#[cfg(test)]
#[path = "metal_static_sampler_repro_tests.rs"]
mod static_sampler_repro_tests;

#[cfg(test)]
#[path = "metal_retirement_tests.rs"]
mod retirement_tests;

#[cfg(test)]
#[path = "metal_stencil_twin_tests.rs"]
mod stencil_twin_tests;

#[cfg(test)]
#[path = "metal_ambient_tests.rs"]
mod ambient_tests;

#[cfg(test)]
#[path = "metal_alias_view_tests.rs"]
mod alias_view_tests;

#[cfg(test)]
#[path = "metal_no_depth_tests.rs"]
mod no_depth_tests;

#[path = "metal_work.rs"]
pub(super) mod work;

/// P4 start: same-target draws in one render pass (`VICTORY_METAL_PASS_MERGE`).
#[path = "metal_pass_merge.rs"]
pub(crate) mod pass_merge;

#[path = "metal_completion.rs"]
mod completion;

/// Stage P1: the independent binding layer (`prep::mode`).
#[path = "metal_prep.rs"]
pub(crate) mod prep;

/// Stage 4 start: compute ops as execution-timeline segments.
#[path = "metal_exec_compute.rs"]
pub(crate) mod exec_compute;

#[path = "metal_diag.rs"]
pub(crate) mod diag;

#[cfg(test)]
#[path = "metal_half_sync_repro_tests.rs"]
mod half_sync_repro_tests;

#[cfg(test)]
#[path = "metal_cas_repro_tests.rs"]
mod cas_repro_tests;

#[path = "metal_count_watch.rs"]
pub(crate) mod count_watch;

#[path = "metal_slot_sync.rs"]
pub(crate) mod slot_sync;

#[cfg(test)]
#[path = "metal_group_base_tests.rs"]
mod group_base_tests;

#[cfg(test)]
#[path = "metal_uav_size_tests.rs"]
mod uav_size_tests;

#[cfg(test)]
#[path = "metal_mask_pair_tests.rs"]
mod mask_pair_tests;

#[cfg(test)]
#[path = "metal_packed16_tests.rs"]
mod packed16_tests;

#[cfg(test)]
#[path = "metal_append_idiom_repro_tests.rs"]
mod append_idiom_repro_tests;

#[cfg(test)]
#[path = "metal_submit_tests.rs"]
mod submit_tests;
#[cfg(test)]
#[path = "metal_mirrors_tests.rs"]
mod mirrors_tests;

#[cfg(test)]
#[path = "metal_msc_check_tests.rs"]
mod msc_check_tests;

#[cfg(test)]
#[path = "metal_rt_builder_tests.rs"]
mod rt_builder_tests;

#[cfg(test)]
#[path = "metal_archive_tests.rs"]
mod archive_tests;

#[cfg(test)]
#[path = "metal_mesh32k_tests.rs"]
mod mesh32k_tests;

#[cfg(test)]
#[path = "metal_entry_compile_tests.rs"]
mod entry_compile_tests;

#[cfg(test)]
#[path = "metal_prebuild_tests.rs"]
mod prebuild_tests;

/// Names what a command buffer that does not complete was running: a
/// GPU-side hang (a shader that never ends) blocks `cb.wait()` with no
/// error and no log, and the title stops presenting.
mod inflight {
    use super::MetalOp;
    use super::metal_phase;
    use std::sync::{Arc, Mutex, Once};
    use std::time::{Duration, Instant};

    /// An indirect dispatch's arguments: name, records, stride, max, count.
    type Args = (String, u64, u32, u32, Option<u64>);

    /// What the monitor needs to name a hung command buffer. Auxiliary
    /// command buffers (present conversion/blit, texture uploads, writeback,
    /// capture readback) carry real GPU work but no recorded [`MetalOp`]s;
    /// their identity is their static site label plus the encoded-work summary,
    /// so the record keeps both instead of deriving everything from `ops`.
    struct Held {
        serial: u64,
        started: Instant,
        label: &'static str,
        estimate_ns: u64,
        what: String,
        ops: Vec<Arc<MetalOp>>,
        encoded: victory_metal::EncodedWork,
        args: Vec<Args>,
    }

    /// (serial, started, record) of the command buffer waited for.
    static NOW: Mutex<Option<Held>> = Mutex::new(None);

    /// Up to `n` dwords of title memory at `va`, when committed.
    fn peek(va: u64, n: usize) -> Option<Vec<u32>> {
        if va == 0 || !va.is_multiple_of(4) {
            return None;
        }
        let bytes = n * 4;
        let _reading = crate::watch::title_memory_reading_range(va as usize, bytes);
        if victory_metal::chunks::committed_extent(va, bytes as u64) < bytes as u64 {
            return None;
        }
        // SAFETY: committed, guarded against remapping, 4-byte aligned.
        Some((0..n).map(|k| unsafe { (va as *const u32).add(k).read_volatile() }).collect())
    }

    fn args_now(args: &[Args]) -> String {
        args.iter()
            .map(|(name, va, stride, max, count)| {
                let live = count.and_then(|c| peek(c, 1)).map(|v| v[0]);
                let shown = (*max).min(live.unwrap_or(*max)).min(4) as usize;
                let records: Vec<Option<Vec<u32>>> = (0..shown).map(|k| peek(va + k as u64 * u64::from(*stride), 3)).collect();
                format!("{name} max={max} count={live:?} records={records:?}")
            })
            .collect::<Vec<_>>()
            .join("; ")
    }

    /// Encoded-work summary for an auxiliary command buffer that has no recorded
    /// operations: volumes the title list cannot name per op.
    fn encoded_summary(e: &victory_metal::EncodedWork) -> String {
        format!("groups={} inputs={} samples={} resolve_px={} blit_bytes={} blit_texels={}",
            e.groups, e.draw_inputs, e.attachment_samples, e.resolve_pixels, e.blit_bytes, e.blit_texels)
    }

    /// Per-operation identity for the hang warning: program name (which embeds
    /// the 16-hex shader hash) and group/record counts, the first eight, then
    /// `…+N`. Built only on the warning path, never per submission.
    fn describe_ops_detail(ops: &[Arc<MetalOp>]) -> String {
        if ops.is_empty() {
            return "(no recorded operations: auxiliary command buffer)".into();
        }
        use crate::backend::metal_draw::DrawKind;
        let parts: Vec<String> = ops.iter().take(8).enumerate().map(|(i, op)| match &**op {
            MetalOp::Dispatch(c) => format!("{i}: dispatch {} groups={:?}", c.pso.name, c.groups),
            MetalOp::DispatchIndirect(c) => format!("{i}: indirect {} max={}", c.pso.name, c.max),
            MetalOp::Draw(d) => match &d.kind {
                DrawKind::Mesh { groups } => format!("{i}: draw {} mesh {groups:?}", d.pso.name),
                DrawKind::Geometry { draw, .. } => format!("{i}: draw {} geometry {:?}", d.pso.name, draw.groups),
                DrawKind::Indirect { max, .. } => format!("{i}: draw {} indirect max={max}", d.pso.name),
                DrawKind::Vertices { count, instances, .. } => format!("{i}: draw {} vertices {count}x{instances}", d.pso.name),
                DrawKind::Indexed { count, instances, .. } => format!("{i}: draw {} indexed {count}x{instances}", d.pso.name),
                DrawKind::Generated { indices, instances, .. } => format!("{i}: draw {} generated {}x{instances}", d.pso.name, indices.len()),
            },
            MetalOp::Clear(_) => format!("{i}: clear"),
            MetalOp::Copy(_) => format!("{i}: texture copy"),
            MetalOp::FloatRowReadback { .. } => format!("{i}: readback"),
            MetalOp::BufferCopy { bytes, .. } => format!("{i}: buffer copy {bytes} B"),
            MetalOp::Resolve(_) => format!("{i}: resolve"),
            MetalOp::Ambient(_) => format!("{i}: ambient"),
        }).collect();
        let mut parts = parts;
        if ops.len() > 8 {
            parts.push(format!("…+{}", ops.len() - 8));
        }
        parts.join("; ")
    }

    static SERIAL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

    pub(super) struct Watch;

    impl Drop for Watch {
        fn drop(&mut self) {
            *NOW.lock().unwrap_or_else(|e| e.into_inner()) = None;
        }
    }

    pub(super) fn describe(ops: &[Arc<MetalOp>]) -> String {
        let mut names: Vec<(String, u32)> = Vec::new();
        for op in ops {
            let name = match &**op {
                MetalOp::Dispatch(c) => format!("compute {}", c.pso.name),
                MetalOp::DispatchIndirect(c) => format!("indirect {}", c.pso.name),
                MetalOp::Draw(d) => d.pso.name.clone(),
                MetalOp::Clear(_) => "clear".into(),
                MetalOp::Copy(_) => "copy".into(),
                MetalOp::FloatRowReadback { .. } => "readback".into(),
                MetalOp::BufferCopy { .. } => "buffer copy".into(),
                MetalOp::Resolve(_) => "resolve".into(),
                MetalOp::Ambient(_) => "ambient".into(),
            };
            match names.last_mut() {
                Some((last, n)) if *last == name => *n += 1,
                _ => names.push((name, 1)),
            }
        }
        let mut out = names.iter().map(|(n, k)| format!("{n} x{k}")).collect::<Vec<_>>().join("; ");
        // The first draws' sizes: a cheap shader can still run long.
        use crate::backend::metal_draw::DrawKind;
        let draws: Vec<String> = ops
            .iter()
            .filter_map(|op| match &**op {
                MetalOp::Draw(d) => Some(d),
                _ => None,
            })
            .take(6)
            .map(|d| {
                let kind = match &d.kind {
                    DrawKind::Vertices { count, instances, .. } => format!("vertices {count}x{instances}"),
                    DrawKind::Indexed { count, instances, .. } => format!("indexed {count}x{instances}"),
                    DrawKind::Mesh { groups } => format!("mesh {groups:?}"),
                    DrawKind::Geometry { draw, .. } => format!("geometry {:?}", draw.groups),
                    DrawKind::Generated { indices, instances, .. } => format!("generated {}x{instances}", indices.len()),
                    DrawKind::Indirect { max, .. } => format!("indirect max {max}"),
                };
                format!("{kind} into {}x{}x{} prim {}", d.targets.width, d.targets.height, d.targets.samples, d.primitive)
            })
            .collect();
        if !draws.is_empty() {
            out.push_str(&format!(" draws={draws:?}"));
        }
        out
    }

    /// Marks `ops` in flight until the returned guard drops; a monitor
    /// thread logs them once if that takes over 8 s. `label` is the static
    /// submit site, `estimate_ns` the plan-side reservation, `encoded` the
    /// encoded-work volumes (the only identity an auxiliary no-op-slice buffer
    /// carries).
    pub(super) fn watch(ops: &[Arc<MetalOp>], label: &'static str, estimate_ns: u64,
        encoded: victory_metal::EncodedWork) -> Watch {
        static MONITOR: Once = Once::new();
        MONITOR.call_once(|| {
            let _ = std::thread::Builder::new().name("metal-hang-watch".into()).spawn(|| {
                let mut told = 0;
                let mut stuck_told = [0u64; metal_phase::LANES];
                loop {
                    std::thread::sleep(Duration::from_secs(1));
                    // Host phases first: lock-free, so a thread stuck holding a
                    // lock (or in a Metal call) cannot keep this quiet.
                    for (lane, told_publication) in stuck_told.iter_mut().enumerate() {
                        if let Some((phase, since_ms, publication)) =
                            metal_phase::stuck_phase(lane, 8_000)
                            && *told_publication != publication
                        {
                            *told_publication = publication;
                            tracing::warn!(lane, phase, since_ms, "Metal: stuck in a host phase (hang?)");
                        }
                    }
                    // Copy out and unlock before logging or reading title memory
                    // (`Watch::drop` takes this lock on the submitting thread).
                    let held = {
                        let now = NOW.lock().unwrap_or_else(|e| e.into_inner());
                        match &*now {
                            Some(h) if h.serial != told && h.started.elapsed() > Duration::from_secs(8) =>
                                Some((h.serial, h.started.elapsed().as_secs(), h.label, h.estimate_ns,
                                    h.what.clone(), h.ops.clone(), h.encoded, h.args.clone())),
                            _ => None,
                        }
                    };
                    if let Some((serial, elapsed_s, label, estimate_ns, what, ops, encoded, args)) = held {
                        told = serial;
                        tracing::warn!(elapsed_s, seq = serial, site = label, ops = ops.len(),
                            est_ns = estimate_ns, encoded = %encoded_summary(&encoded), what = %what,
                            "Metal: a command buffer has not completed (GPU hang?)");
                        tracing::warn!(elapsed_s, seq = serial, ops = %describe_ops_detail(&ops),
                            "Metal: the hung command buffer's operations");
                        let args = args_now(&args);
                        tracing::warn!(elapsed_s, seq = serial, indirect = %args,
                            "Metal: the hung command buffer's indirect arguments");
                    }
                }
            });
        });
        let serial = SERIAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        let mut args: Vec<Args> = Vec::new();
        for op in ops {
            if let MetalOp::DispatchIndirect(c) = &**op
                && !args.iter().any(|a| a.0 == c.pso.name)
                && args.len() < 6
            {
                args.push((c.pso.name.clone(), c.records_va, c.stride, c.max, c.count_va));
            }
        }
        *NOW.lock().unwrap_or_else(|e| e.into_inner()) = Some(Held {
            serial,
            started: Instant::now(),
            label,
            estimate_ns,
            what: describe(ops),
            ops: ops.to_vec(),
            encoded,
            args,
        });
        Watch
    }
}

/// Stop further `run` submissions after a command buffer exceeds
/// `VICTORY_METAL_FUSE_MS` (default 1500; 0: off). This is measured only
/// after completion and cannot interrupt an already running command buffer.
static STOPPED_ENDPOINTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
mod fuse {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Mutex, OnceLock};

    static TRIPPED: AtomicBool = AtomicBool::new(false);
    static COMMIT: Mutex<()> = Mutex::new(());

    pub(super) fn commit_if_open(cb: &victory_metal::CommandBuffer) -> bool {
        let _gate = COMMIT.lock().unwrap_or_else(|e| e.into_inner());
        if tripped() { return false; }
        cb.commit();
        true
    }

    pub(super) fn tripped() -> bool {
        TRIPPED.load(Ordering::Acquire)
    }

    pub(super) fn stop() {
        // First the GPU stop word: indirect work in command buffers already
        // committed then drains instead of running on after the process
        // (`victory_metal::stop`). Not in this crate's tests, which trip the
        // fuse on purpose while other tests in the process still translate.
        if !cfg!(test) {
            victory_metal::stop::raise();
        }
        let _gate = COMMIT.lock().unwrap_or_else(|e| e.into_inner());
        TRIPPED.store(true, Ordering::Release);
    }

    pub(super) fn limit_ns() -> u64 {
        #[cfg(test)]
        if TEST_ONE_NS.load(Ordering::Relaxed) { return 1; }
        static MS: OnceLock<u64> = OnceLock::new();
        MS.get_or_init(|| std::env::var("VICTORY_METAL_FUSE_MS").ok().and_then(|v| v.parse().ok()).unwrap_or(1500)).saturating_mul(1_000_000)
    }
    #[cfg(test)]
    pub(super) static TEST_ONE_NS: AtomicBool = AtomicBool::new(false);

    pub(super) fn unsafe_timing(ns: u64, limit: u64) -> bool {
        limit != 0 && (ns == 0 || ns > limit)
    }

    #[cfg(test)]
    mod tests {
        #[test]
        fn timing_rejects_missing_or_excessive_duration() {
            assert!(super::unsafe_timing(0, 100));
            assert!(super::unsafe_timing(101, 100));
            assert!(!super::unsafe_timing(100, 100));
            assert!(!super::unsafe_timing(0, 0));
        }
    }
}

/// The depth-stencil state of a draw in a pass without a depth target whose
/// pipeline writes depth: no depth test, no depth write, no stencil.
pub(crate) fn no_depth_desc() -> victory_metal::render::DepthStencilDesc {
    victory_metal::render::DepthStencilDesc { depth_compare: 7, depth_write: false, ..Default::default() }
}
