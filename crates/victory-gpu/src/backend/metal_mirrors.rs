//! Mirror spans' lifetime, batched wiring and residency-commit timing on
//! the GPU side (mem-mirrors; `victory_metal::chunks::mirrors`).
//!
//! - **Eviction** (`VICTORY_METAL_MIRROR_EVICT=1`, off by default): between
//!   batches, spans over xmem mirrors that nobody holds any more are taken
//!   out of the residency set, committed, released, and their mirrors
//!   unmapped (xmem `release_mirror`), all with no GPU work in flight (the
//!   mapping gate, `IN_FLIGHT`, the timeline idle). Who holds a span: the
//!   recorded op that looked it up (pinned until the op is dropped), the
//!   heap slot it was resolved into (until the slot is written again), and
//!   anything else for good. `VICTORY_METAL_MIRROR_BUDGET_MB` (default
//!   1024), `VICTORY_METAL_MIRROR_IDLE_FRAMES` (default 32).
//! - **Batched wiring** (`VICTORY_METAL_BATCH_WIRING=1`, off by default:
//!   nothing new in residency/wiring is on before a game run confirms it): spans
//!   at a home nobody remaps (alias or mirror) made while recording are
//!   committed once at the next batch's residency commit, not one commit
//!   per span. Spans made while a batch encodes commit at once, as before.
//! - **Slow commits**: any residency commit (or wiring) over
//!   `VICTORY_METAL_SLOW_COMMIT_MS` (default 100) is logged with its kind,
//!   bytes, allocations and what waited for it; counters go in the
//!   periodic span line.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use victory_metal::chunks::{Chunks, DeferScope, Hold, HoldScope, Lifecycle, Pins, Policy, Slow};

use super::metal::{IN_FLIGHT, MetalOp};

fn env_u64(name: &str, default: u64) -> u64 {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

pub(crate) fn evict_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_METAL_MIRROR_EVICT").as_deref() == Ok("1"))
}

pub(crate) fn batch_wiring_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_METAL_BATCH_WIRING").as_deref() == Ok("1"))
}

pub(crate) fn policy() -> Policy {
    static P: OnceLock<Policy> = OnceLock::new();
    *P.get_or_init(|| {
        let budget = env_u64("VICTORY_METAL_MIRROR_BUDGET_MB", 1024) << 20;
        Policy { budget, low: budget / 4 * 3, idle: env_u64("VICTORY_METAL_MIRROR_IDLE_FRAMES", 32), most: 512 }
    })
}

/// xmem's side of a mirror's life ([`Lifecycle`]) and its counters.
static LIFECYCLE: OnceLock<(Lifecycle, fn() -> ([usize; 6], usize))> = OnceLock::new();

/// Registers xmem's `release_mirror`, `outdated_mirrors` and `mirror_counts`
/// (before the first draw, beside [`super::metal::set_physical_mirror`]).
pub fn set_mirror_lifecycle(release: fn(u64) -> bool, outdated: fn(&mut Vec<u64>), counts: fn() -> ([usize; 6], usize)) {
    let _ = LIFECYCLE.set((Lifecycle { release, outdated }, counts));
}

fn release_mirror(at: u64) -> bool {
    LIFECYCLE.get().is_some_and(|l| (l.0.release)(at))
}

fn outdated_mirrors(out: &mut Vec<u64>) {
    if let Some(l) = LIFECYCLE.get() {
        (l.0.outdated)(out);
    }
}

/// xmem's mirror counters (made, cap refused, failed, reused, released,
/// outdated) and how many are mapped; zeros before xmem registered.
pub(crate) fn xmem_counts() -> ([usize; 6], usize) {
    LIFECYCLE.get().map_or(([0; 6], 0), |l| (l.1)())
}

/// What a residency commit or wiring waits behind right now, for the slow
/// log: set by whoever takes the gates (`what` it was doing).
static WAITER: Mutex<&'static str> = Mutex::new("");

pub(crate) fn set_waiter(what: &'static str) {
    *WAITER.lock().unwrap_or_else(|e| e.into_inner()) = what;
}

/// Slow commits and waits (count, longest ns) for the periodic line.
pub(crate) static SLOW: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

fn slow_ms() -> u64 {
    static MS: OnceLock<u64> = OnceLock::new();
    *MS.get_or_init(|| env_u64("VICTORY_METAL_SLOW_COMMIT_MS", 100))
}

fn on_slow(s: &Slow) {
    let n = SLOW[0].fetch_add(1, Ordering::Relaxed) + 1;
    SLOW[1].fetch_max(s.ns, Ordering::Relaxed);
    let waiter = *WAITER.lock().unwrap_or_else(|e| e.into_inner());
    if n <= 200 || n.is_power_of_two() {
        tracing::warn!(n, what = s.what, ms = s.ns / 1_000_000, mb = s.bytes >> 20, kb = s.bytes >> 10,
            allocations = s.allocations, waiting = waiter, "Metal: slow residency commit");
    }
}

/// A wait for the gates before wiring or committing that took long (the
/// mapping gate, `IN_FLIGHT`, the timeline idle), logged like a slow commit.
pub(crate) fn note_gate_wait(what: &'static str, gate: &'static str, took: std::time::Duration) {
    let ns = took.as_nanos() as u64;
    if ns > slow_ms() * 1_000_000 {
        let n = SLOW[0].fetch_add(1, Ordering::Relaxed) + 1;
        SLOW[1].fetch_max(ns, Ordering::Relaxed);
        if n <= 200 || n.is_power_of_two() {
            tracing::warn!(n, what, gate, ms = ns / 1_000_000, "Metal: slow wait before a residency commit");
        }
    }
}

/// Sets up `chunks` for this module (in `MetalBackend::new`).
pub(crate) fn configure(chunks: &mut Chunks) {
    chunks.defer_commits = batch_wiring_on();
    chunks.on_slow = Some(on_slow);
    chunks.slow_ns = slow_ms() * 1_000_000;
    if evict_on() {
        chunks.lifecycle = Some(Lifecycle { release: release_mirror, outdated: outdated_mirrors });
        chunks.retire_gate = Some(retire_gate);
    }
}

/// The gates of a wiring, for retiring: the mapping gate (readers' side),
/// `IN_FLIGHT` (no command buffer of the old path in flight), and the
/// timeline idle; `None` if the timeline did not go idle (nothing is
/// retired then).
fn retire_gate() -> Option<Box<dyn core::any::Any>> {
    struct Held(
        #[allow(dead_code)] Option<victory_metal::exec::GpuIdle<'static>>,
        #[allow(dead_code)] std::sync::MutexGuard<'static, ()>,
        #[allow(dead_code)] crate::watch::Reading,
    );
    let t = std::time::Instant::now();
    let reading = crate::watch::title_memory_reading();
    let flight = IN_FLIGHT.lock().unwrap_or_else(|e| e.into_inner());
    let timeline = super::metal_exec::gpu_idle_for_wiring();
    note_gate_wait("retire", "mapping gate + IN_FLIGHT + timeline", t.elapsed());
    if timeline.as_ref().is_some_and(|i| !i.idle()) {
        return None;
    }
    Some(Box::new(Held(timeline, flight, reading)))
}

/// Pins held by recorded ops, dropped with the op's last reference.
static OP_PINS: Mutex<Vec<(Weak<MetalOp>, Pins)>> = Mutex::new(Vec::new());
/// Pins held by heap slots (heap, slot), replaced when the slot is written.
static SLOT_PINS: Mutex<Option<HashMap<(usize, u32), Pins>>> = Mutex::new(None);
/// Heap buffers may outlive their title heap in recorded operations. Keep
/// their slot pins until those buffer clones are gone; GPU retirement still
/// waits for the existing idle gate.
static RETIRED_HEAPS: Mutex<super::metal_heap_pins::Retired<victory_metal::Buffer, Vec<Pins>>> =
    Mutex::new(super::metal_heap_pins::Retired::new());

/// The scope of recording one op into a title list.
pub(crate) struct RecordScope {
    hold: Option<HoldScope>,
    _defer: Option<DeferScope>,
}

/// Opens the scope of one recorded op: what its lookups hand out is pinned
/// to it ([`attach`]; dropped without an op, the pins go: the draw was
/// dropped, nothing kept its addresses), and the spans it makes wait for
/// the next batch's commit (batched wiring: the op runs only after it).
pub(crate) fn record_scope() -> RecordScope {
    super::metal::memory::begin_record();
    RecordScope {
        _defer: batch_wiring_on().then(DeferScope::new),
        hold: evict_on().then(|| HoldScope::new(Hold::Collect)),
    }
}

/// The op `op` holds what its scope collected.
pub(crate) fn attach(scope: RecordScope, op: Arc<MetalOp>) -> Arc<MetalOp> {
    super::metal::memory::lease(&op);
    let RecordScope { hold, _defer } = scope;
    if let Some(scope) = hold {
        let pins = scope.take();
        if !pins.is_empty() {
            OP_PINS.lock().unwrap_or_else(|e| e.into_inner()).push((Arc::downgrade(&op), pins));
        }
    }
    op
}

/// Runs `f` (a heap slot's resolution) and gives what it handed out as
/// pins, for [`slot_written`] once the slot holds the new entry.
pub(crate) fn slot_scope<R>(f: impl FnOnce() -> R) -> (R, Option<Pins>) {
    if !evict_on() {
        return (f(), None);
    }
    let scope = HoldScope::new(Hold::Collect);
    let r = f();
    (r, Some(scope.take()))
}

/// Slot `index` of `heap` now holds the entry resolved with `pins`: they
/// replace the old entry's (which nothing reads any more).
pub(crate) fn slot_written(heap: usize, index: u32, pins: Option<Pins>) {
    let Some(pins) = pins else { return };
    let mut guard = SLOT_PINS.lock().unwrap_or_else(|e| e.into_inner());
    let slots = guard.get_or_insert_with(HashMap::new);
    let old = if pins.is_empty() { slots.remove(&(heap, index)) } else { slots.insert((heap, index), pins) };
    drop(guard);
    drop(old);
}

/// Retain a destroyed heap's slot pins for as long as a recorded operation
/// can still use its Metal heap buffer.
pub(crate) fn heap_gone(heap: usize, buffer: victory_metal::Buffer) {
    if !evict_on() {
        return;
    }
    let pins = {
        let mut guard = SLOT_PINS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(slots) = guard.as_mut() else { return };
        let keys: Vec<_> = slots.keys().filter(|(owner, _)| *owner == heap).copied().collect();
        keys.into_iter().filter_map(|key| slots.remove(&key)).collect::<Vec<_>>()
    };
    if !pins.is_empty() {
        RETIRED_HEAPS.lock().unwrap_or_else(|e| e.into_inner()).push(buffer, pins);
    }
}

/// Runs `f` with what it hands out held for good (caches of addresses).
pub(crate) fn forever<R>(f: impl FnOnce() -> R) -> R {
    let _scope = HoldScope::new(Hold::Forever);
    f()
}

/// Drops the pins of ops that are gone (their last reference dropped).
fn sweep_ops() -> usize {
    let mut ops = OP_PINS.lock().unwrap_or_else(|e| e.into_inner());
    let before = ops.len();
    ops.retain(|(op, _)| op.strong_count() > 0);
    before - ops.len()
}

/// One retire pass (between batches, before the batch's residency commit;
/// `chunks` locked by the caller).
pub(crate) fn retire(chunks: &mut Chunks) {
    if !evict_on() {
        return;
    }
    sweep_ops();
    RETIRED_HEAPS.lock().unwrap_or_else(|e| e.into_inner()).sweep(|buffer| buffer.cloned_elsewhere());
    set_waiter("retire pass");
    let done = chunks.retire_mirrors(&policy());
    set_waiter("");
    if done.spans != 0 {
        static PASSES: AtomicU64 = AtomicU64::new(0);
        let n = PASSES.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 32 || n.is_power_of_two() {
            let (live, pinned, forever, bytes) = chunks.mirror_census();
            tracing::info!(n, spans = done.spans, mb = done.bytes >> 20, orphans = done.orphans, held = done.held,
                live, pinned, forever, live_mb = bytes >> 20, "Metal: mirror spans retired");
        }
    }
}

/// Fields for the periodic span line.
pub(crate) fn summary(chunks: &Chunks) -> String {
    let st = &chunks.stats;
    let (live, pinned, forever, bytes) = chunks.mirror_census();
    let (x, mapped) = xmem_counts();
    format!(
        "mirrors made={} reused={} released={} outdated={} mapped={} cap_refused={}; mirror spans live={live} pinned={pinned} forever={forever} live_mb={} reuses={} retired={} retired_mb={} orphans={} skipped={}; commits={} commit_ms={} commit_max_ms={} deferred={} batch_commits={} slow={} slow_max_ms={}",
        x[0], x[3], x[4], x[5], mapped, x[1],
        bytes >> 20, st.mirror_reuses, st.mirror_retired, st.mirror_retired_bytes >> 20, st.mirror_orphans, st.retire_skipped,
        st.commits, st.commit_ns / 1_000_000, st.commit_max_ns / 1_000_000, st.deferred, st.batch_commits,
        SLOW[0].load(Ordering::Relaxed), SLOW[1].load(Ordering::Relaxed) / 1_000_000,
    )
}
