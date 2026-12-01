//! Texture Version Model (TVM): one version record per title-filled Metal
//! texture, write-side dirty marking, read-side lazy refresh, and a
//! memory-reuse guard.
//!
//! This module is deliberately portable: it holds no Metal/Windows types, so
//! the record lifecycle, the reuse guard and the stability precondition are
//! unit-tested on the host. The Windows backend hooks (`metal_texture.rs`,
//! `metal_writeback.rs`) only record fills, mark dirty on the three write
//! paths and hand bind-time decisions back here.
//!
//! ## Gates (independent, roll-backable)
//!
//! - `VICTORY_METAL_TVM=1` — record-only accounting on (default **off**).
//!   With it off (unset or any other value) the module never touches the run
//!   path; the legacy `recheck` round-robin is the only consistency mechanism.
//! - `VICTORY_METAL_TVM_LAZY_REFILL=1` — read-side lazy refresh on
//!   (default **off**). Until it is on, dirty records are recorded and
//!   counted but never refilled here; `recheck` keeps doing its round-robin
//!   scan unchanged. This is the "record first, compare in parallel" step.
//!
//! ## Counters (design §7.1)
//!
//! Every counter is exported for the reconciliation CSV and the periodic
//! info line; the recheck comparison slots are filled from the legacy
//! `recheck::COUNTS` at the present hook.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};
use std::sync::atomic::{AtomicU64, Ordering};

/// Writer category (design §3 `writer_class`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum WriterClass {
    /// CPU upload / title stream re-staging (`refill_memory`, detile).
    CpuStream,
    /// Shader UAV write through a storage texture view.
    GpuUav,
    /// Render target / packed16 resolve write-back to title memory.
    GpuRtv,
    /// Producer not classified; falls back to the legacy fingerprint scan.
    Unknown,
}

impl WriterClass {
    pub(crate) fn label(self) -> &'static str {
        match self {
            WriterClass::CpuStream => "cpu_stream",
            WriterClass::GpuUav => "gpu_uav",
            WriterClass::GpuRtv => "gpu_rtv",
            WriterClass::Unknown => "unknown",
        }
    }

    fn index(self) -> usize {
        match self {
            WriterClass::CpuStream => 0,
            WriterClass::GpuUav => 1,
            WriterClass::GpuRtv => 2,
            WriterClass::Unknown => 3,
        }
    }
}

/// Multi-field match key for the memory-reuse guard (design §5.2): address
/// + size + format + mips + dimensions. Any field mismatch means a *different*
/// texture, even if the title reused the same streaming-pool address.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct ShapeKey {
    pub(crate) memory: u64,
    pub(crate) bytes: u64,
    pub(crate) format: u32,
    pub(crate) mips: u32,
    pub(crate) size: [u32; 3],
}

impl ShapeKey {
    pub(crate) fn new(memory: u64, bytes: u64, format: u32, mips: u32, size: [u32; 3]) -> Self {
        Self { memory, bytes, format, mips, size }
    }
}

/// What a look at a texture's memory (fingerprint `now`) decides. Mirrors the
/// legacy `recheck::look` semantics so the two models agree on "settled".
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Look {
    /// As filled.
    Same,
    /// Changed, and not (yet) the same as at the last look: still being written.
    Waiting,
    /// Changed and settled: may refill.
    Refill,
    /// Changed and settled, but already refilled `MOST_REFILLS` times.
    Volatile,
}

/// Past this many refills the memory counts as written all the time and is
/// left alone (legacy `MOST_REFILLS`).
pub(crate) const MOST_REFILLS: u32 = 3;

/// One version record, keyed by the Metal texture handle (design §3).
#[derive(Clone)]
pub(crate) struct Record {
    /// Title resource this Metal texture was made for (lifecycle forget).
    pub(crate) resource: usize,
    /// Title-memory match key for the reuse guard.
    pub(crate) shape: ShapeKey,
    /// Fingerprint of what the last fill read.
    pub(crate) fill_fingerprint: [u8; 16],
    /// Content version of this copy; +1 on every successful refill.
    pub(crate) version: u64,
    pub(crate) writer_class: WriterClass,
    /// Writer identity: CPU path = title memory address; GPU paths = resource
    /// handle / PSO hash slot.
    pub(crate) writer_id: u64,
    /// Known write since the last fill.
    pub(crate) dirty: bool,
    /// Last seen changed fingerprint (settled detection).
    pub(crate) pending: Option<[u8; 16]>,
    pub(crate) refills: u32,
    /// Written continuously: skip active refresh, leave to the fallback.
    pub(crate) volatile: bool,
    /// Last frame this texture was bound for sampling.
    pub(crate) last_bound_frame: u64,
}

/// Reconciliation counters. `dirty_marks` is split by writer class; the rest
/// are cumulative since start.
#[derive(Default)]
pub(crate) struct Counters {
    pub(crate) dirty_marks: [AtomicU64; 4],
    pub(crate) versions: AtomicU64,
    pub(crate) pending: AtomicU64,
    pub(crate) refills: AtomicU64,
    pub(crate) volatile: AtomicU64,
    pub(crate) lazy_refills: AtomicU64,
    pub(crate) volatile_skips: AtomicU64,
    pub(crate) waiting_skips: AtomicU64,
    pub(crate) reuse_dropped: AtomicU64,
    pub(crate) binds: AtomicU64,
    /// Dirty-and-settled bind candidates (refill would run; executed only when
    /// the lazy gate is on).
    pub(crate) candidates: AtomicU64,
    /// Filled from legacy `recheck::COUNTS[0]` (fingerprints compared).
    pub(crate) recheck_compared: AtomicU64,
    /// Filled from legacy `recheck::COUNTS[2]` (copies refilled by recheck).
    pub(crate) recheck_refills: AtomicU64,
}

static STATE: Mutex<Option<HashMap<usize, Record>>> = Mutex::new(None);
static COUNTERS: Counters = Counters {
    dirty_marks: [const { AtomicU64::new(0) }; 4],
    versions: AtomicU64::new(0),
    pending: AtomicU64::new(0),
    refills: AtomicU64::new(0),
    volatile: AtomicU64::new(0),
    lazy_refills: AtomicU64::new(0),
    volatile_skips: AtomicU64::new(0),
    waiting_skips: AtomicU64::new(0),
    reuse_dropped: AtomicU64::new(0),
    binds: AtomicU64::new(0),
    candidates: AtomicU64::new(0),
    recheck_compared: AtomicU64::new(0),
    recheck_refills: AtomicU64::new(0),
};

#[cfg(test)]
static TEST_FORCE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn record_enabled() -> bool {
    #[cfg(test)]
    if TEST_FORCE.load(Ordering::Relaxed) {
        return true;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_METAL_TVM").is_some_and(|v| v == "1"))
}

/// Whether the read side may actually refill here. Off by default: until it
/// is on, dirty records are counted but refreshed only by legacy `recheck`.
pub(crate) fn lazy_refill_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_METAL_TVM_LAZY_REFILL").is_some_and(|v| v == "1"))
}

/// Fingerprint of `b` (a texture's tiled title memory). Same sampling as the
/// legacy recheck: 256 bytes from every 64 KiB and the last 256, plus the
/// length, BLAKE3 16 bytes.
pub(crate) fn fingerprint(b: &[u8]) -> [u8; 16] {
    const STEP: usize = 64 << 10;
    const SAMPLE: usize = 256;
    let mut h = blake3::Hasher::new();
    let mut at = 0;
    while at < b.len() {
        h.update(&b[at..(at + SAMPLE).min(b.len())]);
        at += STEP;
    }
    h.update(&b[b.len().saturating_sub(SAMPLE)..]);
    h.update(&(b.len() as u64).to_le_bytes());
    h.finalize().as_bytes()[..16].try_into().unwrap_or([0; 16])
}

fn with_state<R>(f: impl FnOnce(&mut HashMap<usize, Record>) -> R) -> R {
    let mut g = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let map = g.get_or_insert_with(HashMap::new);
    f(map)
}

/// Record that a fill read `fingerprint` into Metal handle `handle` (title
/// resource `resource`, title-memory `shape`). Keeps the prior refill count so
/// a re-fill does not reset the volatile threshold.
pub(crate) fn note_fill(handle: usize, resource: usize, shape: ShapeKey, fill_fingerprint: [u8; 16]) {
    if !record_enabled() {
        return;
    }
    with_state(|map| {
        let refills = map.get(&handle).map_or(0, |r| r.refills);
        let version = map.get(&handle).map_or(0, |r| r.version);
        map.insert(
            handle,
            Record {
                resource,
                shape,
                fill_fingerprint,
                version,
                writer_class: WriterClass::Unknown,
                writer_id: 0,
                dirty: false,
                pending: None,
                refills,
                volatile: false,
                last_bound_frame: 0,
            },
        );
    });
}

/// Mark the record for `handle` dirty after a write of class `class`
/// (`writer_id`: memory address for CPU, resource/PSO slot for GPU). No-op
/// when there is no record (GPU-owned textures the title never fills).
pub(crate) fn mark_dirty(handle: usize, class: WriterClass, writer_id: u64) {
    if !record_enabled() {
        return;
    }
    let mut marked = false;
    with_state(|map| {
        if let Some(r) = map.get_mut(&handle) {
            r.dirty = true;
            // A new write clears the half-written fingerprint: settle again.
            r.pending = None;
            r.writer_class = class;
            r.writer_id = writer_id;
            marked = true;
        }
    });
    if marked {
        COUNTERS.dirty_marks[class.index()].fetch_add(1, Ordering::Relaxed);
    }
}

/// Forget every record belonging to a released title resource.
pub(crate) fn forget_resource(resource: usize) {
    with_state(|map| map.retain(|_, r| r.resource != resource));
}

/// Forget a single Metal handle (texture dropped from the backend).
pub(crate) fn forget_handle(handle: usize) {
    with_state(|map| {
        map.remove(&handle);
    });
}

/// Outcome of a bind-time check.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum BindDecision {
    /// No record for this texture (GPU-owned, or record disabled).
    NoRecord,
    /// Clean: the copy still matches what was filled.
    Clean,
    /// Dirty but still being written (first look at the change): skip this frame.
    WaitingSkip,
    /// Dirty and settled: a refill candidate. Executed here only when
    /// [`lazy_refill_enabled`]; otherwise it stays pending for legacy recheck.
    RefillCandidate,
    /// Volatile: left to the fallback path.
    VolatileSkip,
    /// Memory reused for another texture (shape or fingerprint mismatch): the
    /// record is dropped; the old content must not be refilled back.
    DroppedReused,
}

/// Stability decision for `record` against the memory fingerprint `now`.
fn look(record: &mut Record, now: [u8; 16]) -> Look {
    if now == record.fill_fingerprint {
        record.pending = None;
        return Look::Same;
    }
    let settled = record.pending == Some(now);
    record.pending = Some(now);
    if !settled {
        Look::Waiting
    } else if record.refills >= MOST_REFILLS {
        Look::Volatile
    } else {
        Look::Refill
    }
}

/// Reuse guard (design §5.2). A title-memory segment the streaming pool hands
/// to another texture shows up as a **shape** change (address, size, format,
/// mips or dimensions differ) or as a changed title resource behind the same
/// Metal handle; those are unambiguous and drop the record. A plain
/// fingerprint difference alone cannot tell "the same texture was updated"
/// apart from "the pool reused the address" (design §1.3 defect 3, §9
/// boundary), so it is not a drop signal here: stability detection decides
/// whether the change may be refreshed.
enum Guard {
    Keep,
    Drop,
}

fn guard(record: &Record, shape: &ShapeKey) -> Guard {
    if &record.shape == shape {
        Guard::Keep
    } else {
        Guard::Drop
    }
}

/// Bind-time check for `handle` at `frame`. `now` is the current title-memory
/// fingerprint (`None` if the memory is not all committed). When the decision
/// is [`BindDecision::RefillCandidate`] and lazy refresh is enabled, the
/// caller performs the refill and reports it via [`report_refill`].
pub(crate) fn bind_check(
    handle: usize,
    resource: usize,
    shape: &ShapeKey,
    frame: u64,
    now: Option<[u8; 16]>,
) -> BindDecision {
    if !record_enabled() {
        return BindDecision::NoRecord;
    }
    let mut decision: Option<BindDecision> = None;
    let mut drop = false;
    with_state(|map| {
        let Some(r) = map.get_mut(&handle) else {
            decision = Some(BindDecision::NoRecord);
            return;
        };
        if r.resource != resource {
            drop = true;
            return;
        }
        // Reuse guard before any stability comparison.
        let Some(now) = now else {
            // Memory not committed yet: cannot compare; leave the record.
            r.last_bound_frame = frame;
            decision = Some(BindDecision::Clean);
            return;
        };
        match guard(r, shape) {
            Guard::Drop => {
                drop = true;
                return;
            }
            Guard::Keep => {}
        }
        if r.volatile {
            COUNTERS.volatile_skips.fetch_add(1, Ordering::Relaxed);
            decision = Some(BindDecision::VolatileSkip);
            return;
        }
        if !r.dirty {
            r.last_bound_frame = frame;
            COUNTERS.binds.fetch_add(1, Ordering::Relaxed);
            decision = Some(BindDecision::Clean);
            return;
        }
        match look(r, now) {
            Look::Same => {
                r.dirty = false;
                r.last_bound_frame = frame;
                COUNTERS.binds.fetch_add(1, Ordering::Relaxed);
                decision = Some(BindDecision::Clean);
            }
            Look::Waiting => {
                COUNTERS.waiting_skips.fetch_add(1, Ordering::Relaxed);
                decision = Some(BindDecision::WaitingSkip);
            }
            Look::Volatile => {
                r.volatile = true;
                COUNTERS.volatile.fetch_add(1, Ordering::Relaxed);
                COUNTERS.volatile_skips.fetch_add(1, Ordering::Relaxed);
                decision = Some(BindDecision::VolatileSkip);
            }
            Look::Refill => {
                COUNTERS.candidates.fetch_add(1, Ordering::Relaxed);
                decision = Some(BindDecision::RefillCandidate);
            }
        }
    });
    if drop {
        with_state(|map| {
            map.remove(&handle);
        });
        COUNTERS.reuse_dropped.fetch_add(1, Ordering::Relaxed);
        return BindDecision::DroppedReused;
    }
    decision.unwrap_or(BindDecision::NoRecord)
}

/// Report that a lazy refill actually ran: bump version, clear dirty, update
/// the filled fingerprint and refill count.
pub(crate) fn report_refill(handle: usize, fill_fingerprint: [u8; 16]) {
    with_state(|map| {
        if let Some(r) = map.get_mut(&handle) {
            r.version += 1;
            r.dirty = false;
            r.pending = None;
            r.fill_fingerprint = fill_fingerprint;
            r.refills = r.refills.saturating_add(1);
        }
    });
    COUNTERS.versions.fetch_add(1, Ordering::Relaxed);
    COUNTERS.refills.fetch_add(1, Ordering::Relaxed);
    COUNTERS.lazy_refills.fetch_add(1, Ordering::Relaxed);
}

/// Current title-memory shape recorded for `handle` (for the bind-side
/// fingerprint read and refill).
pub(crate) fn record_shape(handle: usize) -> Option<ShapeKey> {
    with_state(|map| map.get(&handle).map(|r| r.shape))
}

/// Snapshot the counters for the reconciliation CSV / info line.
pub(crate) fn snapshot() -> Vec<(String, u64)> {
    let pending = with_state(|map| map.values().filter(|r| r.dirty).count() as u64);
    COUNTERS.pending.store(pending, Ordering::Relaxed);
    vec![
        ("records".into(), with_state(|map| map.len() as u64)),
        ("dirty".into(), pending),
        ("versions".into(), COUNTERS.versions.load(Ordering::Relaxed)),
        ("refills".into(), COUNTERS.refills.load(Ordering::Relaxed)),
        ("volatile".into(), COUNTERS.volatile.load(Ordering::Relaxed)),
        ("lazy_refills".into(), COUNTERS.lazy_refills.load(Ordering::Relaxed)),
        ("volatile_skips".into(), COUNTERS.volatile_skips.load(Ordering::Relaxed)),
        ("waiting_skips".into(), COUNTERS.waiting_skips.load(Ordering::Relaxed)),
        ("reuse_dropped".into(), COUNTERS.reuse_dropped.load(Ordering::Relaxed)),
        ("binds".into(), COUNTERS.binds.load(Ordering::Relaxed)),
        ("candidates".into(), COUNTERS.candidates.load(Ordering::Relaxed)),
        ("dirty_cpu_stream".into(), COUNTERS.dirty_marks[0].load(Ordering::Relaxed)),
        ("dirty_gpu_uav".into(), COUNTERS.dirty_marks[1].load(Ordering::Relaxed)),
        ("dirty_gpu_rtv".into(), COUNTERS.dirty_marks[2].load(Ordering::Relaxed)),
        ("dirty_unknown".into(), COUNTERS.dirty_marks[3].load(Ordering::Relaxed)),
        ("recheck_compared".into(), COUNTERS.recheck_compared.load(Ordering::Relaxed)),
        ("recheck_refills".into(), COUNTERS.recheck_refills.load(Ordering::Relaxed)),
    ]
}

/// Feed the legacy recheck counters in for the parallel comparison (design
/// §7.2: lazy refresh count vs dirty count; recheck scan vs lazy result diff).
pub(crate) fn note_recheck_totals(compared: u64, refills: u64) {
    COUNTERS.recheck_compared.store(compared, Ordering::Relaxed);
    COUNTERS.recheck_refills.store(refills, Ordering::Relaxed);
}

/// Frame hook: record the legacy recheck totals and append the reconciliation
/// CSV row (no read-side work here).
pub(crate) fn tick(frame: u64, recheck_compared: u64, recheck_refills: u64) {
    note_recheck_totals(recheck_compared, recheck_refills);
    dump_csv(frame);
}

/// Append one reconciliation row to `VICTORY_METAL_TVM_CSV` if set. Columns
/// match [`snapshot`]; the trailing diff slots are `lazy_minus_recheck`
/// (lazy refills minus recheck refills) and `dirty_unrefilled` (dirty marks
/// not yet closed by a refill).
pub(crate) fn dump_csv(frame: u64) {
    let Some(path) = csv_path() else { return };
    let snap = snapshot();
    let get = |k: &str| snap.iter().find(|(n, _)| n == k).map(|(_, v)| *v).unwrap_or(0);
    let lazy = get("lazy_refills");
    let recheck = get("recheck_refills");
    let dirty_marks = get("dirty_cpu_stream") + get("dirty_gpu_uav") + get("dirty_gpu_rtv") + get("dirty_unknown");
    let row: Vec<String> = snap
        .iter()
        .map(|(_, v)| format!("{v}"))
        .chain([
            (lazy as i64 - recheck as i64).to_string(),
            dirty_marks.saturating_sub(lazy + recheck).to_string(),
        ])
        .collect();
    let header: Vec<String> = snap
        .iter()
        .map(|(k, _)| k.clone())
        .chain(["lazy_minus_recheck".into(), "dirty_unrefilled".into()])
        .collect();
    let _ = std::fs::create_dir_all(path.parent().unwrap_or(std::path::Path::new(".")));
    let fresh = !path.exists();
    let mut file = std::fs::OpenOptions::new().append(true).create(true).open(path);
    if let Ok(f) = file.as_mut() {        use std::io::Write;
        if fresh {
            let _ = writeln!(f, "frame,{}", header.join(","));
        }
        let _ = writeln!(f, "{frame},{}", row.join(","));
    }
}

fn csv_path() -> Option<std::path::PathBuf> {
    static P: OnceLock<Option<std::path::PathBuf>> = OnceLock::new();
    P.get_or_init(|| {
        std::env::var_os("VICTORY_METAL_TVM_CSV")
            .filter(|v| !v.is_empty())
            .map(std::path::PathBuf::from)
    })
    .clone()
}

#[cfg(test)]
mod tests {
    use super::*;

    // The module shares one global STATE map and COUNTERS set; the host tests
    // run in parallel, so serialize them on this lock to keep fresh_state()
    // resets from interleaving with another test's assertions.
    static TEST_SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn shape(memory: u64, bytes: u64, format: u32, mips: u32) -> ShapeKey {
        ShapeKey { memory, bytes, format, mips, size: [4, 4, 1] }
    }

    fn fresh_state() -> std::sync::MutexGuard<'static, ()> {
        let serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        TEST_FORCE.store(true, Ordering::Relaxed);
        with_state(|map| map.clear());
        for c in &COUNTERS.dirty_marks {
            c.store(0, Ordering::Relaxed);
        }
        for c in [
            &COUNTERS.versions,
            &COUNTERS.pending,
            &COUNTERS.refills,
            &COUNTERS.volatile,
            &COUNTERS.lazy_refills,
            &COUNTERS.volatile_skips,
            &COUNTERS.waiting_skips,
            &COUNTERS.reuse_dropped,
            &COUNTERS.binds,
            &COUNTERS.recheck_compared,
            &COUNTERS.recheck_refills,
        ] {
            c.store(0, Ordering::Relaxed);
        }
        serial
    }

    #[test]
    fn record_lifecycle_fill_dirty_then_refill() {
        let _serial = fresh_state();
        let handle = 100;
        let sh = shape(0x1000, 256, 7, 1);
        let fp = fingerprint(&[1u8; 256]);
        note_fill(handle, 7, sh, fp);
        mark_dirty(handle, WriterClass::CpuStream, 0x1000);

        // First bind: dirty, but the change fingerprint has only been seen once.
        let now1 = fingerprint(&[2u8; 256]);
        assert_eq!(
            bind_check(handle, 7, &sh, 1, Some(now1)),
            BindDecision::WaitingSkip
        );
        // Second identical look: settled → refill candidate.
        assert_eq!(
            bind_check(handle, 7, &sh, 2, Some(now1)),
            BindDecision::RefillCandidate
        );
        report_refill(handle, now1);

        let rec = with_state(|map| map.get(&handle).cloned().unwrap());
        assert_eq!(rec.version, 1);
        assert!(!rec.dirty);
        assert_eq!(rec.refills, 1);
        // Clean after the refill.
        assert_eq!(bind_check(handle, 7, &sh, 3, Some(now1)), BindDecision::Clean);
    }

    #[test]
    fn reuse_same_address_different_resource_drops_record() {
        let _serial = fresh_state();
        let handle = 200;
        let sh = shape(0x2000, 256, 7, 1);
        let old = fingerprint(&[1u8; 256]);
        note_fill(handle, 9, sh, old);
        mark_dirty(handle, WriterClass::CpuStream, 0x2000);

        // The streaming pool handed the same address to another title
        // resource: the Metal handle now fronts resource 12, not 9. The
        // identity mismatch drops the old record; its content is never
        // refilled back onto the new texture.
        let swapped = fingerprint(&[9u8; 256]);
        assert_ne!(swapped, old);
        assert_eq!(
            bind_check(handle, 12, &sh, 5, Some(swapped)),
            BindDecision::DroppedReused
        );
        assert!(with_state(|map| !map.contains_key(&handle)));
        assert_eq!(COUNTERS.reuse_dropped.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn half_written_copy_is_not_refilled() {
        let _serial = fresh_state();
        let handle = 300;
        let sh = shape(0x3000, 256, 7, 1);
        let fp = fingerprint(&[1u8; 256]);
        note_fill(handle, 3, sh, fp);
        mark_dirty(handle, WriterClass::GpuUav, 3);

        // Still being written: two different fingerprints in a row → Waiting,
        // never Refill.
        let a = fingerprint(&[2u8; 256]);
        let b = fingerprint(&[3u8; 256]);
        assert_eq!(bind_check(handle, 3, &sh, 1, Some(a)), BindDecision::WaitingSkip);
        assert_eq!(bind_check(handle, 3, &sh, 2, Some(b)), BindDecision::WaitingSkip);
        // Only the same twice in a row settles.
        assert_eq!(bind_check(handle, 3, &sh, 3, Some(b)), BindDecision::RefillCandidate);
    }

    #[test]
    fn shape_mismatch_is_a_drop_even_at_same_address() {
        let _serial = fresh_state();
        let handle = 400;
        let sh = shape(0x4000, 256, 7, 1);
        let fp = fingerprint(&[1u8; 256]);
        note_fill(handle, 4, sh, fp);
        // Another texture at the same address but bigger / different format.
        let other = shape(0x4000, 512, 10, 2);
        assert_eq!(
            bind_check(handle, 4, &other, 1, Some(fp)),
            BindDecision::DroppedReused
        );
        assert!(with_state(|map| !map.contains_key(&handle)));
    }

    #[test]
    fn volatile_memory_is_left_alone() {
        let _serial = fresh_state();
        let handle = 500;
        let sh = shape(0x5000, 256, 7, 1);
        let fp = fingerprint(&[1u8; 256]);
        note_fill(handle, 5, sh, fp);
        // Simulate the threshold already reached.
        with_state(|map| map.get_mut(&handle).unwrap().refills = MOST_REFILLS);
        mark_dirty(handle, WriterClass::CpuStream, 0x5000);
        let a = fingerprint(&[2u8; 256]);
        assert_eq!(bind_check(handle, 5, &sh, 1, Some(a)), BindDecision::WaitingSkip);
        assert_eq!(bind_check(handle, 5, &sh, 2, Some(a)), BindDecision::VolatileSkip);
        assert!(with_state(|map| map.get(&handle).unwrap().volatile));
    }

    #[test]
    fn forget_resource_removes_only_that_resource() {
        let _serial = fresh_state();
        let sh = shape(0x6000, 256, 7, 1);
        note_fill(1, 11, sh, fingerprint(&[1u8; 256]));
        note_fill(2, 12, sh, fingerprint(&[2u8; 256]));
        forget_resource(11);
        assert!(with_state(|map| !map.contains_key(&1)));
        assert!(with_state(|map| map.contains_key(&2)));
    }
}
