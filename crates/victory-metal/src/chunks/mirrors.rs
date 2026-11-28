//! Lifetime of spans over mirrors ([`super::Mirror`]): who may still hold a
//! span's GPU addresses, and retiring spans nobody can (mem-mirrors).
//!
//! A span's GPU address is handed out by every lookup that returns it, and
//! the caller may keep it: in a recorded title list (until the list is
//! reset), in a heap slot (until the slot is written again), in a cache of
//! its own (for good), or only for the command buffer being encoded. A
//! span can be retired only when no holder is left, so every hand-out of a
//! mirror span is accounted to the [`Hold`] the calling thread declared
//! with a [`HoldScope`]:
//!
//! - no scope, or [`Hold::Forever`]: the span is never retired (unknown
//!   callers are safe by default);
//! - [`Hold::Collect`]: the span is pinned and the pin is given to the
//!   scope's owner as [`Pins`]; dropping them unpins it (lazily: the next
//!   [`Chunks::retire_mirrors`] applies it);
//! - [`Hold::Transient`]: only work encoded now uses it; retiring happens
//!   while no GPU work is in flight ([`RetireGate`]), so nothing more holds.
//!
//! And a clone of the span's [`Buffer`] alive anywhere (a recorded op, a
//! view table) holds it whatever the scope said ([`Buffer::cloned_elsewhere`]).
//!
//! Retiring follows the order the 2026-11-26 kernel panic taught: out of
//! the residency set, commit, release the buffer (all with the GPU idle),
//! and only then let the runtime unmap the mirror ([`Lifecycle::release`]).

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use super::{Buffer, Chunks, evict};

/// The hand-out clock: [`tick`] once a frame. A span's last hand-out is
/// stamped with it; spans not handed out for [`Policy::idle`] ticks may go.
pub static CLOCK: AtomicU64 = AtomicU64::new(1);

/// One more frame.
pub fn tick() {
    CLOCK.fetch_add(1, Ordering::Relaxed);
}

/// How long the calling thread keeps the GPU addresses lookups hand out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hold {
    Forever,
    Transient,
    Collect,
}

thread_local! {
    static HOLDS: RefCell<Vec<(Hold, Vec<u64>)>> = const { RefCell::new(Vec::new()) };
}

/// Declares the [`Hold`] of what lookups on this thread hand out until it
/// is dropped (or [`HoldScope::take`]n). Scopes nest; the innermost counts.
/// A [`Hold::Collect`] scope dropped without `take` unpins what it collected.
#[must_use]
pub struct HoldScope {
    depth: usize,
    _thread: core::marker::PhantomData<*const ()>,
}

impl HoldScope {
    pub fn new(hold: Hold) -> Self {
        let depth = HOLDS.with_borrow_mut(|h| {
            h.push((hold, Vec::new()));
            h.len()
        });
        Self { depth, _thread: core::marker::PhantomData }
    }

    /// Ends the scope; the pins it collected now belong to the caller.
    pub fn take(self) -> Pins {
        let ids = self.pop();
        core::mem::forget(self);
        Pins(ids)
    }

    fn pop(&self) -> Vec<u64> {
        HOLDS.with_borrow_mut(|h| {
            debug_assert_eq!(h.len(), self.depth, "hold scopes end in reverse order");
            h.truncate(self.depth);
            h.pop().map(|(_, ids)| ids).unwrap_or_default()
        })
    }
}

impl Drop for HoldScope {
    fn drop(&mut self) {
        // Collected but never taken: nothing kept what was handed out (a
        // dropped draw), so the pins go.
        drop(Pins(self.pop()));
    }
}

/// The innermost hold of this thread; `None` outside every scope.
fn hold() -> Option<Hold> {
    HOLDS.with_borrow(|h| h.last().map(|f| f.0))
}

fn collect(id: u64) {
    HOLDS.with_borrow_mut(|h| {
        if let Some(f) = h.last_mut() {
            f.1.push(id);
        }
    });
}

/// Pins released, applied by the next [`Chunks::retire_mirrors`] (so
/// dropping [`Pins`] never takes the chunks' lock).
static UNPINNED: Mutex<Vec<u64>> = Mutex::new(Vec::new());

/// Pins on mirror spans ([`Hold::Collect`]); dropping them unpins.
#[derive(Default, Debug)]
pub struct Pins(Vec<u64>);

impl Pins {
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    pub fn len(&self) -> usize {
        self.0.len()
    }
    /// Takes over `other`'s pins.
    pub fn extend(&mut self, mut other: Pins) {
        self.0.append(&mut other.0);
    }
}

impl Drop for Pins {
    fn drop(&mut self) {
        if !self.0.is_empty() {
            UNPINNED.lock().unwrap_or_else(|e| e.into_inner()).append(&mut self.0);
        }
    }
}

/// The runtime's side of a mirror's life: `release` unmaps the mirror at
/// that start once no span is over it (true if it was one); `outdated`
/// gives the starts of mirrors no title range shows any more (the title
/// remapped or freed what they mirror): retired first.
#[derive(Clone, Copy)]
pub struct Lifecycle {
    pub release: fn(u64) -> bool,
    pub outdated: fn(&mut Vec<u64>),
}

/// Held while spans are retired; `None` if the GPU could not be shown idle
/// (no command buffer of this backend in flight, the timeline drained): then
/// nothing is retired this time. The GPU side takes the mapping gate,
/// `IN_FLIGHT` and the timeline's idle, as for wiring.
pub type RetireGate = fn() -> Option<Box<dyn core::any::Any>>;

/// What [`Chunks::retire_mirrors`] may retire.
#[derive(Clone, Copy, Debug)]
pub struct Policy {
    /// Live mirror span bytes above which the least recently handed out
    /// unheld spans go, down to `low`.
    pub budget: u64,
    pub low: u64,
    /// Unheld spans not handed out for this many [`CLOCK`] ticks go.
    pub idle: u64,
    /// At most this many spans per call.
    pub most: usize,
}

impl Default for Policy {
    fn default() -> Self {
        Self { budget: 1 << 30, low: 3 << 28, idle: 32, most: 512 }
    }
}

/// What one [`Chunks::retire_mirrors`] did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Retired {
    pub spans: usize,
    pub bytes: u64,
    /// Mirrors released that never had a span (lookups only).
    pub orphans: usize,
    /// Spans that were due but held (pinned or forever).
    pub held: usize,
    /// The gate refused (GPU not idle): nothing retired.
    pub skipped: bool,
}

/// One mirror span's holders.
struct Meta {
    id: u64,
    bytes: u64,
    last_out: Cell<u64>,
    pins: Cell<u32>,
    forever: Cell<bool>,
    outdated: Cell<bool>,
}

/// The chunks' record of mirror spans (by span key = the mirror's range)
/// and of every mirror a lookup was given.
#[derive(Default)]
pub(super) struct Book {
    meta: HashMap<(u64, u64), Meta>,
    by_id: HashMap<u64, (u64, u64)>,
    next_id: u64,
    /// Mirrors the hook returned (start → length), spans over them or not.
    known: RefCell<HashMap<u64, u64>>,
    pub(super) live_bytes: u64,
    /// Clock of the last idle scan.
    scanned: u64,
}

impl Book {
    pub(super) fn knows(&self, start: u64, len: u64) {
        self.known.borrow_mut().entry(start).or_insert(len);
    }

    pub(super) fn is_mirror_span(&self, key: &(u64, u64)) -> bool {
        self.meta.contains_key(key)
    }

    pub(super) fn insert(&mut self, key: (u64, u64)) {
        self.next_id += 1;
        let id = self.next_id;
        let bytes = key.1 - key.0;
        self.meta.insert(key, Meta { id, bytes, last_out: Cell::new(0), pins: Cell::new(0), forever: Cell::new(false), outdated: Cell::new(false) });
        self.by_id.insert(id, key);
        self.live_bytes += bytes;
    }

    pub(super) fn remove(&mut self, key: &(u64, u64)) {
        if let Some(m) = self.meta.remove(key) {
            self.by_id.remove(&m.id);
            self.live_bytes -= m.bytes;
        }
    }

    /// A lookup handed out the span `key` (if it is a mirror span).
    pub(super) fn handout(&self, key: &(u64, u64)) {
        let Some(m) = self.meta.get(key) else { return };
        m.last_out.set(CLOCK.load(Ordering::Relaxed));
        match hold() {
            Some(Hold::Transient) => {}
            Some(Hold::Collect) => {
                m.pins.set(m.pins.get().saturating_add(1));
                collect(m.id);
            }
            Some(Hold::Forever) | None => m.forever.set(true),
        }
    }

    /// (live mirror spans, pinned, forever).
    pub(super) fn census(&self) -> (u64, u64, u64) {
        let pinned = self.meta.values().filter(|m| m.pins.get() > 0).count() as u64;
        let forever = self.meta.values().filter(|m| m.forever.get()).count() as u64;
        (self.meta.len() as u64, pinned, forever)
    }
}

impl Chunks {
    /// Retires mirror spans no holder is left on ([`Hold`]): outdated ones
    /// ([`Lifecycle::outdated`]), ones idle for [`Policy::idle`] ticks, and
    /// over [`Policy::budget`] the least recently handed out; then lets the
    /// runtime unmap their mirrors. Mirrors a lookup got that never had a
    /// span are released too. Call between batches (the gate makes sure no
    /// GPU work is in flight).
    pub fn retire_mirrors(&mut self, policy: &Policy) -> Retired {
        let mut done = Retired::default();
        let Some(life) = self.lifecycle else { return done };
        let unpinned = std::mem::take(&mut *UNPINNED.lock().unwrap_or_else(|e| e.into_inner()));
        for id in &unpinned {
            if let Some(m) = self.mirrors.by_id.get(id).and_then(|k| self.mirrors.meta.get(k)) {
                m.pins.set(m.pins.get().saturating_sub(1));
            }
        }
        let mut outdated = Vec::new();
        (life.outdated)(&mut outdated);
        let by_start: HashMap<u64, (u64, u64)> = self.mirrors.meta.keys().map(|&k| (k.0, k)).collect();
        for start in &outdated {
            if let Some(m) = by_start.get(start).and_then(|k| self.mirrors.meta.get(k)) {
                m.outdated.set(true);
            }
        }
        // Mirrors without a span: no wrapper of ours, nothing to wait for.
        let orphans: Vec<u64> = self.mirrors.known.borrow().keys().copied().filter(|s| !by_start.contains_key(s)).collect();
        for start in orphans {
            self.mirrors.known.borrow_mut().remove(&start);
            if (life.release)(start) {
                done.orphans += 1;
            }
        }
        self.stats.mirror_orphans += done.orphans as u64;
        let clock = CLOCK.load(Ordering::Relaxed);
        let over = self.mirrors.live_bytes > policy.budget;
        let any_outdated = self.mirrors.meta.values().any(|m| m.outdated.get());
        if unpinned.is_empty() && !any_outdated && !over && clock == self.mirrors.scanned {
            return done;
        }
        self.mirrors.scanned = clock;
        // Outdated first, then the least recently handed out.
        let mut due: Vec<(bool, u64, (u64, u64), u64)> = Vec::new();
        let mut held = 0;
        let mut rest: Vec<(u64, (u64, u64), u64)> = Vec::new();
        for (&k, m) in &self.mirrors.meta {
            let idle = clock.saturating_sub(m.last_out.get()) >= policy.idle;
            let cloned = self.spans.get(&k).is_some_and(Buffer::cloned_elsewhere);
            let free = m.pins.get() == 0 && !m.forever.get() && !cloned;
            if m.outdated.get() || idle {
                if free {
                    due.push((!m.outdated.get(), m.last_out.get(), k, m.bytes));
                } else {
                    held += 1;
                }
            } else if free {
                rest.push((m.last_out.get(), k, m.bytes));
            }
        }
        due.sort_unstable();
        due.truncate(policy.most);
        let mut left = self.mirrors.live_bytes - due.iter().map(|d| d.3).sum::<u64>();
        if left > policy.budget {
            rest.sort_unstable();
            for (last, k, bytes) in rest {
                if left <= policy.low || due.len() >= policy.most {
                    break;
                }
                due.push((true, last, k, bytes));
                left -= bytes;
            }
        }
        done.held = held;
        self.stats.mirror_held = held as u64;
        if due.is_empty() {
            return done;
        }
        let Some(_gate) = self.retire_gate.and_then(|g| g()) else {
            self.stats.retire_skipped += 1;
            done.skipped = true;
            return done;
        };
        let mut buffers: Vec<Buffer> = Vec::with_capacity(due.len());
        for &(_, _, k, bytes) in &due {
            if let Some(b) = self.spans.remove(&k) {
                self.stats.span_bytes -= bytes;
                self.stale.remove(&k);
                buffers.push(b);
            }
            self.mirrors.remove(&k);
        }
        let started = std::time::Instant::now();
        let n = evict::remove_then_release(
            buffers,
            |b| self.residency.remove(&b.iter().map(Buffer::handle).collect::<Vec<_>>()),
            || self.residency.commit(),
        );
        // That commit also made every deferred addition take effect.
        let pending = std::mem::take(&mut self.pending);
        self.note_commit("retire", started.elapsed(), n as u64 + pending.adds, pending.bytes);
        for &(_, _, k, bytes) in &due {
            self.mirrors.known.borrow_mut().remove(&k.0);
            (life.release)(k.0);
            done.spans += 1;
            done.bytes += bytes;
        }
        self.stats.retire_passes += 1;
        self.stats.mirror_retired += done.spans as u64;
        self.stats.mirror_retired_bytes += done.bytes;
        done
    }

    /// (live mirror spans, of them pinned, of them held for good, their bytes).
    pub fn mirror_census(&self) -> (u64, u64, u64, u64) {
        let (live, pinned, forever) = self.mirrors.census();
        (live, pinned, forever, self.mirrors.live_bytes)
    }
}
