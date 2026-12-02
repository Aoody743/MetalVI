//! The execution model of plan v2 stage 3: queue timelines and asynchronous
//! submission (A), one encoding thread (B, single-thread version), and
//! dependency-driven barriers (D), under the in-flight and completion checks
//! of safety model v2 (H).
//!
//! ```text
//!  game threads ─ submit() ─► encoder thread ─ commit ─► MTLCommandQueue ×N
//!   (return at once)            │  waits → GPU event waits     │
//!                               │  ring regions, budget        ▼
//!                               └◄── progress ── completion thread per queue
//!                                                (status, GPU time, fuse,
//!                                                 bottom-of-pipe writes,
//!                                                 fence notices, ring back)
//! ```
//!
//! * Each queue is an `MTLCommandQueue`. Its command buffers are chained by a
//!   [`SharedEvent`] (memory reached by address is not tracked by Metal; a
//!   shared event, not a GPU-only one, so the CPU can release it), and each
//!   ends by signalling the queue's `done` [`SharedEvent`] to its sequence
//!   number, which the completion thread waits on with a timeout.
//! * **No GPU wait is left without a signal.** Every event a committed
//!   command buffer waits on (fence, tag, chain) is one the timeline owns. On
//!   any stop (GPU error, fuse, hang timeout, lost completion thread, outer
//!   stop) the timeline sets all of them to their maximum, so command
//!   buffers already committed behind a failed producer drain instead of
//!   waiting forever. `done` events are not released: a completion thread
//!   whose wait timed out never calls `waitUntilCompleted`, so it cannot
//!   block on a command buffer that never finishes. Every CPU-side wait
//!   ([`Timeline::drain`], completion) has a timeout.
//! * A title fence is a [`SharedEvent`] whose value is the fence value. A
//!   signal is encoded at the end of the command buffer; a wait at the start
//!   of the next one, **but only for a value whose signal is already
//!   committed** (otherwise the queue holds the segment on the CPU, as
//!   `queue.rs` did, and counts it). No GPU queue ever waits for a signal
//!   that is not on a GPU queue yet.
//! * A wait for a memory value ("tag") is a GPU wait on the tag's event when
//!   it compares with `>=` against a value some committed segment writes at
//!   its bottom of pipe, and writes to that tag only ever increased. The
//!   completion thread does the write, then signals the tag event from the
//!   CPU. Anything else (`==`, masks, falling values, no producer) is held on
//!   the CPU until the memory holds the value. So is a `>=` wait whose tag
//!   event already stands at the value while memory does not hold it: a
//!   write the timeline does not track (the title's CPU, a shader) lowered
//!   it, and a GPU wait on that event would pass at once
//!   ([`Stats::stale_label_holds`]).
//! * Bottom-of-pipe writes run on the completion thread after the command
//!   buffer completed, in submission order per queue (the same order the
//!   synchronous path produces).
//! * Consecutive ready segments share a command buffer
//!   ([`Encoder::gather`]): every encoder in it is ordered by the queue's
//!   `MTLFence`, and a command buffer after one whose last encoder updated
//!   it waits for the fence. A command buffer is cut only where the CPU
//!   must see a result (a fence signal or value write someone waits for
//!   now: a held FIFO front or a title thread on the CPU; host work),
//!   before a GPU wait or a wait held on the CPU, or at the work
//!   budgets (estimated GPU time well under the fuse, groups, ring);
//!   [`Cut`] counts why. Several are in flight per queue, bounded by their
//!   estimated GPU time ([`Config::in_flight_ns`]).
//! * Each timeline queue holds one FIFO per logical (title) queue
//!   ([`Segment::source_queue`]): segments of one title queue run in the
//!   order given, FIFOs pass each other, and order between title queues
//!   comes only from their explicit waits and signals.
//! * In-flight budget per queue: command buffers and estimated GPU time. When
//!   full, the encoder thread moves on to other queues; game threads are
//!   blocked only by a backlog of [`Config::max_pending`] segments on
//!   the queue they are submitting to, and never while some FIFO's front
//!   is held at a wait on the CPU (that submitter may bring its producer).
//!   A hard budget over all queues ([`Config::max_pending_total`]) ends in
//!   a classified safety stop, not a block.
//! * Nothing is ever run with a wait not met. A wait no producer can meet
//!   any more (a front held, nothing in flight or runnable, nothing from
//!   the title for [`Config::watchdog_ms`]) is classified ([`Watchdog`]),
//!   reported once and stops the timeline.
//! * The completion thread stops all new commits on: a GPU error, measured
//!   GPU time over [`Config::fuse_ns`], no completion within
//!   [`Config::hang_ms`], or its own exit. A command buffer already running
//!   cannot be interrupted.
//! * [`Config::sync`] (`VICTORY_METAL_SYNC=1`): every command buffer is
//!   waited for on the encoder thread before the next is encoded, waits are
//!   never put on the GPU, and `submit` returns only when the timelines can
//!   go no further: the old lockstep behaviour, kept as the reference.
//! * [`Timeline::drain`] times out on the GPU only: committed command
//!   buffers that stop completing. Time the encoder thread spends encoding
//!   (or running host work) is not a hang; only a much longer stretch with
//!   no progress at all ([`Config::encoder_stall_ms`]) ends a drain.

pub mod barrier;
pub mod ring;
#[cfg(test)]
mod tests;

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, mpsc};
use std::time::{Duration, Instant};

use crate::events::{Fence, SharedEvent};
use crate::{CommandBuffer, Device, Error, Pool, Queue, Result};

pub use barrier::{BarrierPolicy, ComputeItem, Dispatch, Range};
pub use ring::RingSlice;

/// [`Timeline::gpu_idle`]: while held, nothing is committed.
pub struct GpuIdle<'a> {
    inner: &'a Inner,
    idle: bool,
}

impl GpuIdle<'_> {
    /// Whether every command buffer committed before it had finished.
    pub fn idle(&self) -> bool {
        self.idle
    }
}

impl Drop for GpuIdle<'_> {
    fn drop(&mut self) {
        lock(&self.inner.commits).0 -= 1;
        self.inner.commits_changed.notify_all();
    }
}

pub type QueueId = usize;
/// A title fence (its object's address, or any unique key).
pub type FenceId = u64;
/// A memory location waited on and written at the bottom of the pipe.
pub type TagId = u64;

/// How often the encoder thread looks again at a segment held at a wait on
/// the CPU when nothing else wakes it.
const HELD_POLL: Duration = Duration::from_millis(2);

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

fn env_u64(name: &str, default: u64) -> u64 {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

/// Faults injected by tests (all off by default).
#[derive(Clone, Debug, Default)]
pub struct Faults {
    /// Creating a fence or tag event fails.
    pub fail_event: bool,
    /// The completion thread of this queue exits after this many command
    /// buffers.
    pub completion_exits_after: Option<(QueueId, u64)>,
}

#[derive(Clone, Debug)]
pub struct Config {
    /// Number of queues (0 = graphics, 1 = asynchronous compute, ...).
    pub queues: usize,
    /// The synchronous reference path (`VICTORY_METAL_SYNC=1`).
    pub sync: bool,
    /// Command buffers in flight per queue (8; the estimated GPU time in
    /// flight, [`Config::in_flight_ns`], is the real bound).
    pub max_in_flight: u32,
    /// Estimated GPU time in flight per queue; a command buffer estimated
    /// over it runs alone.
    pub in_flight_ns: u64,
    /// Measured GPU time per command buffer past which it is reported
    /// ([`Hooks::over_fuse`]); four times it (or none: a GPU fault) stops
    /// all submission.
    pub fuse_ns: u64,
    /// How long a command buffer may take to complete (wall clock, from
    /// commit) before it counts as hung.
    pub hang_ms: u64,
    /// [`Timeline::drain`]'s backstop: how long the timeline may make no
    /// progress at all (no work started or committed, no completion, no host
    /// work finished) while a drain waits: one piece of work running this
    /// long counts as stuck. Far longer than any batch takes to encode.
    pub encoder_stall_ms: u64,
    /// Ring bytes per queue.
    pub ring_bytes: usize,
    /// Segments game threads may queue ahead of the encoder, per queue,
    /// while no queue's front is held at a wait on the CPU (back-pressure
    /// that cannot deadlock: the encoder is moving). While one is held,
    /// submissions are only bounded by [`Config::max_pending_total`].
    pub max_pending: usize,
    /// Segments per command buffer (each segment's encoding is done before
    /// the command buffer is committed: this bounds how long the GPU may
    /// wait for the first of a batch).
    pub max_segments_per_cb: usize,
    /// Thread groups per command buffer (a segment over it runs alone).
    pub max_groups_per_cb: u64,
    /// Estimated GPU time one command buffer may gather (segments join
    /// while their estimates fit; a segment estimated over it runs alone).
    /// Well under the fuse ([`Config::fuse_ns`], 250 ms in runs), so a
    /// command buffer that ran ten times its estimate still completes
    /// under it (`VICTORY_METAL_CB_MAX_MS`, 25).
    pub max_cb_ns: u64,
    pub barriers: BarrierPolicy,
    pub faults: Faults,
    /// The unproducible-wait watchdog: a front held at a wait on the CPU,
    /// nothing in flight, nothing runnable, and no submission, CPU signal,
    /// present or wait met for this long: the timeline names why
    /// ([`Watchdog`]) and stops safely. The wait is never released.
    pub watchdog_ms: u64,
    /// Segments pending over all queues past which a submission stops the
    /// timeline (a classified safety stop) instead of blocking: a submitter
    /// is never made to wait while a front is held (RT-3, frames 951-1026:
    /// the one submitting thread blocked at the compute queue's limit while
    /// that queue waited for work the same thread had not submitted yet).
    pub max_pending_total: usize,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            queues: 2,
            sync: false,
            max_in_flight: 8,
            // 50 ms held the 3D frames at ~2.9 s (the queue blocked on it
            // 53% of the wall clock, GPU 37% busy); 200 ms: ~2.4 s (11-29
            // runs E1, G2). The fuse still bounds each command buffer.
            in_flight_ns: 200_000_000,
            fuse_ns: 250_000_000,
            hang_ms: 2000,
            encoder_stall_ms: 60_000,
            ring_bytes: 4 << 20,
            max_pending: 4096,
            max_segments_per_cb: 64,
            max_groups_per_cb: 1 << 16,
            max_cb_ns: 25_000_000,
            barriers: BarrierPolicy::Title,
            faults: Faults::default(),
            watchdog_ms: 10_000,
            max_pending_total: 1 << 17,
        }
    }
}

impl Config {
    /// `VICTORY_METAL_SYNC`, `VICTORY_METAL_SERIAL`, `VICTORY_METAL_FUSE_MS`
    /// (default 250), `VICTORY_METAL_INFLIGHT_MS` (200),
    /// `VICTORY_METAL_CB_MAX_MS` (25), `VICTORY_METAL_HANG_MS` (2000),
    /// `VICTORY_METAL_ENCODER_STALL_MS` (60000).
    pub fn from_env() -> Self {
        let d = Self::default();
        Self {
            sync: std::env::var("VICTORY_METAL_SYNC").as_deref() == Ok("1"),
            barriers: BarrierPolicy::from_env(),
            fuse_ns: env_u64("VICTORY_METAL_FUSE_MS", 250).max(1) * 1_000_000,
            in_flight_ns: env_u64("VICTORY_METAL_INFLIGHT_MS", 200).max(1) * 1_000_000,
            max_cb_ns: env_u64("VICTORY_METAL_CB_MAX_MS", 25).max(1) * 1_000_000,
            hang_ms: env_u64("VICTORY_METAL_HANG_MS", 2000).max(1),
            encoder_stall_ms: env_u64("VICTORY_METAL_ENCODER_STALL_MS", 60_000).max(1),
            ..d
        }
    }
}

/// What the timeline tells its owner (the D3D12 layer).
pub struct Hooks {
    /// An outer stop (the process-wide fuse): no commit while it holds.
    pub stopped: Box<dyn Fn() -> bool + Send + Sync>,
    /// The timeline stopped all submission, with why.
    pub stop: Box<dyn Fn(&str) + Send + Sync>,
    /// A fence signal completed on its queue (after the bottom-of-pipe writes
    /// before it): wake what waits for the fence on the CPU.
    pub fence_reached: Box<dyn Fn(FenceId, u64) + Send + Sync>,
    /// Run on the encoder thread before each command buffer is encoded
    /// (pending uploads, residency commits). False stops submission.
    pub prepare: Box<dyn Fn() -> bool + Send + Sync>,
    /// A command buffer completed on its queue: its GPU start and end
    /// timestamps (ns, GPU clock; 0 if unknown). On the completion thread;
    /// must be cheap (the frame split's GPU-busy accounting).
    pub completed: Box<dyn Fn(QueueId, u64, u64) + Send + Sync>,
    /// The title's fence waits on the CPU (`SetEventOnCompletion`) not
    /// reached yet: (fence, value wanted). Asked only by the watchdog, to
    /// tell a title thread that waits for a signal queued behind a held
    /// segment ([`Watchdog::CpuWaitBehindHeld`]).
    pub cpu_fence_waits: Box<dyn Fn() -> Vec<(FenceId, u64)> + Send + Sync>,
    /// A command buffer completed past the fuse but under the stop (see
    /// [`Config::fuse_ns`]): what it held and its GPU time (ns).
    pub over_fuse: OverFuse,
}

/// [`Hooks::over_fuse`].
pub type OverFuse = Box<dyn Fn(&str, u64) + Send + Sync>;

impl Default for Hooks {
    fn default() -> Self {
        Self {
            stopped: Box::new(|| false),
            stop: Box::new(|_| {}),
            fence_reached: Box::new(|_, _| {}),
            prepare: Box::new(|| true),
            completed: Box::new(|_, _, _| {}),
            cpu_fence_waits: Box::new(Vec::new),
            over_fuse: Box::new(|_, _| {}),
        }
    }
}

/// A wait at the start of a segment.
#[derive(Clone)]
pub enum Wait {
    Fence { fence: FenceId, value: u64 },
    /// Memory at `tag` compared with `value`. `ge`: the comparison is
    /// "at least `value`" on a value producers only increase; only then can
    /// it become a GPU wait. `met` reads memory now. `info`: how the owner
    /// compares and what memory holds now, for reports only.
    Tag { tag: TagId, value: u64, ge: bool, met: Arc<dyn Fn() -> bool + Send + Sync>, info: Option<Arc<TagInfo>> },
}

/// What a memory wait's reports say about it ([`Wait::Tag`]): the
/// comparison's name, whether it reads 64 bits, and a read of the current
/// value (`None`: not readable now).
pub struct TagInfo {
    pub cmp: &'static str,
    pub wide: bool,
    pub read: Box<dyn Fn() -> Option<u64> + Send + Sync>,
}

impl Wait {
    /// The waited object (fence or memory address), its kind and the
    /// comparison's name: a held-wait ledger key.
    fn key(&self) -> (u64, &'static str, &'static str) {
        match self {
            Wait::Fence { fence, .. } => (*fence, "fence", ">="),
            Wait::Tag { tag, ge, info, .. } => (*tag, "memory", info.as_ref().map_or(if *ge { ">=" } else { "?" }, |i| i.cmp)),
        }
    }
    fn value(&self) -> u64 {
        match self {
            Wait::Fence { value, .. } | Wait::Tag { value, .. } => *value,
        }
    }
}

/// A bottom-of-pipe write: done on the completion thread once the segment's
/// command buffer completed. `tag`: the location and value, when other
/// segments may wait for it.
pub struct Write {
    pub tag: Option<(TagId, u64)>,
    pub action: Box<dyn FnOnce() + Send>,
}

/// What a command buffer is given to encode.
pub struct Encoding<'a> {
    pub device: &'a Device,
    pub cb: &'a CommandBuffer,
    pub ring: &'a mut RingSlice,
}

#[allow(clippy::type_complexity)]
pub enum Work {
    /// Only waits, signals or writes.
    None,
    /// A compute pass (concurrent encoder, barriers per [`BarrierPolicy`]).
    Compute(Vec<ComputeItem>),
    /// Anything else, encoded into the command buffer by the closure, in a
    /// command buffer of its own. `groups` counts toward the work limit.
    Encode {
        ring_bytes: usize,
        groups: u64,
        encode: Box<dyn FnOnce(&mut Encoding<'_>) -> Result<()> + Send>,
    },
    /// Work that submits and waits for itself (the existing synchronous
    /// backend path, run on the encoder thread so game threads do not wait):
    /// runs once the queue has nothing in flight and its waits are met on
    /// the CPU. False: it failed, and submission stops.
    Host(Box<dyn FnOnce() -> bool + Send>),
}

/// Something a segment keeps alive until it retires ([`Segment::keep`]).
pub type Kept = Arc<dyn std::any::Any + Send + Sync>;

/// Says what a segment's work is (its ops and programs) for a safety stop's
/// report ([`Segment::describe`]); called only when one happens.
pub type Describe = Arc<dyn Fn() -> String + Send + Sync>;

/// A command buffer in flight for a safety stop's report: queue, sequence,
/// label, what its segments hold.
type Flying = (QueueId, u64, &'static str, Vec<Describe>);

/// A piece of a queue's timeline: waits, then work, then signals and
/// bottom-of-pipe writes.
pub struct Segment {
    pub label: &'static str,
    /// Logical title queue, when supplied by the backend for diagnostics.
    pub source_queue: Option<usize>,
    pub waits: Vec<Wait>,
    pub work: Work,
    pub signals: Vec<(FenceId, u64)>,
    pub writes: Vec<Write>,
    /// Estimated GPU time (budgeting only; never a reason to refuse).
    pub estimate_ns: u64,
    /// At most this much estimated GPU time in the command buffer that
    /// holds this segment (0: [`Config::max_cb_ns`] only): learned indirect
    /// operations, whose cost depends on GPU-written arguments, keep the
    /// packing guard's smaller budget when batched with others.
    pub cap_ns: u64,
    /// Told the measured GPU time of the segment's command buffer once it
    /// completed (the whole buffer's, with its estimate and how many
    /// segments shared it: exact for this segment when it held one);
    /// also after a stop when the time was measured (a fused buffer).
    pub observe: Option<Observe>,
    /// What the work is, for the report of a safety stop while its command
    /// buffer is in flight (which ops and programs a hung buffer holds).
    pub describe: Option<Describe>,
    /// Run on the encoder thread once the segment's waits are met (or on the
    /// GPU), before its command buffer's `prepare` hook (host work: before
    /// it runs): the title's deferred texture checks, whose uploads the
    /// hook then flushes.
    pub before: Option<Box<dyn FnOnce() + Send>>,
    /// Owned until the segment retires: dropped once it is done with
    /// (completed and its signals given, host work run) or never will be
    /// (refused, discarded, failed). A committed segment's are shared by its
    /// command buffer's completion and the encoder's bookkeeping after the
    /// commit, and dropped by whichever finishes last, with no timeline lock
    /// held: what they keep (the title's fence its signals and waits name)
    /// outlives every use of its id here.
    keep: Vec<Kept>,
    held_counted: bool,
}

impl Segment {
    pub fn new(label: &'static str, work: Work) -> Self {
        Self {
            label,
            source_queue: None,
            waits: Vec::new(),
            work,
            signals: Vec::new(),
            writes: Vec::new(),
            estimate_ns: 0,
            cap_ns: 0,
            observe: None,
            describe: None,
            before: None,
            keep: Vec::new(),
            held_counted: false,
        }
    }
    pub fn wait_fence(mut self, fence: FenceId, value: u64) -> Self {
        self.waits.push(Wait::Fence { fence, value });
        self
    }
    pub fn wait_tag(mut self, tag: TagId, value: u64, ge: bool, met: Arc<dyn Fn() -> bool + Send + Sync>) -> Self {
        self.waits.push(Wait::Tag { tag, value, ge, met, info: None });
        self
    }
    pub fn signal(mut self, fence: FenceId, value: u64) -> Self {
        self.signals.push((fence, value));
        self
    }
    pub fn write(mut self, tag: Option<(TagId, u64)>, action: impl FnOnce() + Send + 'static) -> Self {
        self.writes.push(Write { tag, action: Box::new(action) });
        self
    }
    pub fn estimate(mut self, ns: u64) -> Self {
        self.estimate_ns = ns;
        self
    }
    /// Keeps `owned` until the segment retires (see the field). Its drop
    /// may run on the caller's thread, the encoder thread or a completion
    /// thread, and may call [`Timeline::forget_fence`].
    pub fn keep(mut self, owned: impl std::any::Any + Send + Sync) -> Self {
        self.keep.push(Arc::new(owned));
        self
    }

    fn groups(&self) -> u64 {
        match &self.work {
            Work::Compute(items) => barrier::groups(items),
            Work::Encode { groups, .. } => *groups,
            Work::None | Work::Host(_) => 0,
        }
    }
    fn ring_bytes(&self) -> usize {
        match &self.work {
            Work::Compute(items) => barrier::ring_need(items),
            Work::Encode { ring_bytes, .. } => ring_bytes.next_multiple_of(ring::ALIGN),
            Work::None | Work::Host(_) => 0,
        }
    }
    /// Whether the command buffer may have to end after this segment because
    /// the CPU must see what it did: a fence signal (title threads may wait
    /// for it on the CPU, and while the queue has writes out it is given by
    /// the completion thread) or a bottom-of-pipe write of a value others
    /// may wait for; it ends only if someone waits now
    /// ([`Encoder::must_cut`]). Writes of no such value (recycling,
    /// reports) are done when the command buffer completes.
    /// Every encoder of a command buffer is ordered by the queue's fence, so
    /// closures and compute passes share command buffers in order (P1:
    /// about 1,200 command buffers a 3D frame did 50-100 µs of GPU work each
    /// and waited about 0.5 ms each, 2026-11-29 M4 trace).
    fn ends_cb(&self) -> bool {
        !self.signals.is_empty() || self.writes.iter().any(|w| w.tag.is_some())
    }
}

/// [`Segment::observe`]: told what its command buffer measured.
pub type Observe = Box<dyn FnOnce(Observed) + Send>;

/// What a segment's command buffer measured ([`Segment::observe`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Observed {
    /// GPU time of the whole command buffer (0: failed or not measured).
    pub gpu_ns: u64,
    /// The estimates of all its segments, summed.
    pub estimate_ns: u64,
    /// Segments in it with an observer (1: this segment's time alone).
    pub shared: usize,
}

/// Why a command buffer was cut after its last segment ([`Stats::cuts`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cut {
    /// The CPU must see what the last segment did ([`Segment::ends_cb`]).
    Observe = 0,
    /// The next segment is host work (run on the CPU, queue idle).
    Host = 1,
    /// The next segment needs a GPU wait (put at a command buffer's start).
    GpuWait = 2,
    /// The next segment is held at a wait on the CPU.
    Held = 3,
    /// The estimated GPU time budget ([`Config::max_cb_ns`], a segment's
    /// [`Segment::cap_ns`]).
    Time = 4,
    /// The thread-group budget ([`Config::max_groups_per_cb`]).
    Groups = 5,
    /// [`Config::max_segments_per_cb`].
    Segments = 6,
    /// Nothing more was ready on the queue.
    Drained = 7,
    /// A quarter of the queue's ring ([`Config::ring_bytes`]).
    Ring = 8,
}

impl Cut {
    pub const ALL: [Cut; 9] = [Cut::Observe, Cut::Host, Cut::GpuWait, Cut::Held, Cut::Time, Cut::Groups, Cut::Segments, Cut::Drained, Cut::Ring];
    pub fn name(self) -> &'static str {
        ["observe", "host", "gpu_wait", "held", "time", "groups", "segments", "drained", "ring"][self as usize]
    }
}

/// Why a queue's next command buffer could not be committed (the frame
/// split's budget-stall causes; [`Stats::blocked`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Blocked {
    /// [`Config::max_in_flight`] command buffers in flight.
    InFlightBuffers = 0,
    /// The estimated GPU time in flight ([`Config::in_flight_ns`]).
    InFlightTime = 1,
    /// No ring space.
    Ring = 2,
    /// Host work waiting for its queue to have nothing in flight.
    HostIdle = 3,
    /// Held at a wait on the CPU (a fence or memory value not reached).
    Held = 4,
    /// Encoded, waiting for a [`Timeline::gpu_idle`] guard (residency
    /// wiring) to let commits go on.
    CommitGate = 5,
}

impl Blocked {
    pub const ALL: [Blocked; 6] =
        [Blocked::InFlightBuffers, Blocked::InFlightTime, Blocked::Ring, Blocked::HostIdle, Blocked::Held, Blocked::CommitGate];
    pub fn name(self) -> &'static str {
        ["inflight_cbs", "inflight_ns", "ring", "host_idle", "held", "commit_gate"][self as usize]
    }
}

/// Per [`Blocked`] cause: stretches (a queue's front blocked from the first
/// time it is found blocked for this cause until it moves or the cause
/// changes), their summed wall time, and raw checks that found it blocked.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BlockedCounts {
    pub stretches: [u64; 6],
    pub ns: [u64; 6],
    pub checks: [u64; 6],
}

/// A queue's open blocked stretch (the encoder thread's bookkeeping).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct BlockedClock {
    open: Option<(Blocked, Instant)>,
}

impl BlockedClock {
    /// The queue's front is blocked for `cause` now.
    pub(crate) fn block(&mut self, cause: Blocked, now: Instant, c: &mut BlockedCounts) {
        c.checks[cause as usize] += 1;
        match self.open {
            Some((open, _)) if open == cause => {}
            _ => {
                self.end(now, c);
                c.stretches[cause as usize] += 1;
                self.open = Some((cause, now));
            }
        }
    }
    /// The queue moved (or emptied): the open stretch, if any, ends.
    pub(crate) fn end(&mut self, now: Instant, c: &mut BlockedCounts) {
        if let Some((cause, since)) = self.open.take() {
            c.ns[cause as usize] += now.saturating_duration_since(since).as_nanos() as u64;
        }
    }
    pub(crate) fn is_open(&self) -> bool {
        self.open.is_some()
    }
}

/// One completed command buffer's GPU interval.
#[derive(Clone, Debug)]
pub struct Interval {
    pub queue: QueueId,
    pub seq: u64,
    pub label: &'static str,
    pub gpu_start: u64,
    pub gpu_end: u64,
}

#[derive(Clone, Debug, Default)]
pub struct Stats {
    /// Command buffers committed, per queue.
    pub committed: Vec<u64>,
    /// Segments in them (over all queues): segments per command buffer.
    pub segments: u64,
    /// Command buffers cut, by why ([`Cut`]).
    pub cuts: [u64; 9],
    /// Command buffers with GPU work by measured GPU time: under 1, 4, 16,
    /// 64, 250 ms, and over 250 ms.
    pub cb_gpu_hist: [u64; 6],
    /// The longest measured.
    pub cb_gpu_max_ns: u64,
    /// Their estimates and measured GPU times, summed: how far the cost
    /// model is off.
    pub cb_est_ns: u64,
    pub cb_gpu_ns: u64,
    /// Highest number in flight seen, per queue.
    pub max_in_flight: Vec<u32>,
    /// Fence waits put on the GPU.
    pub gpu_fence_waits: u64,
    /// Tag waits put on the GPU.
    pub gpu_tag_waits: u64,
    /// Holds of a memory wait whose tag event already stood at the value
    /// while memory did not hold it: something the timeline does not track
    /// (the title's CPU, a shader) had lowered it since. Such a wait used
    /// to go to the GPU and pass at once ([`Encoder::wait_state`]).
    pub stale_label_holds: u64,
    /// Segments held on the CPU at a wait (the `Held` fallback), counted once
    /// each.
    pub cpu_held: u64,
    /// Segments left pending at a present's drain (carried over to the next
    /// frame: held at waits, or behind a held front of their queue).
    pub carried_over: u64,
    /// Presents whose drain left some queue's front held.
    pub presents_with_held: u64,
    /// FIFO fronts held at waits at presents (summed over presents).
    pub fronts_held_at_present: u64,
    /// Presents with a graphics (queue 0) FIFO's front held: the frame was
    /// presented anyway (it may show work missing).
    pub present_with_graphics_held: u64,
    pub barriers: u64,
    pub barriers_elided: u64,
    pub barriers_from_ranges: u64,
    /// Fence signals given by the completion thread after bottom-of-pipe
    /// writes (instead of on the GPU).
    pub cpu_signals: u64,
    /// `MTLFence` waits between encoders of one command buffer.
    pub encoder_fences: u64,
    /// Command buffers ordered after the one before them by the queue's
    /// `MTLFence` instead of a chain event wait.
    pub chain_waits_skipped: u64,
    /// Of those ([`Config::fence_chain_all`]): command buffers that got no
    /// encoder after all, so the chain event wait went in after their (empty)
    /// work, before their signals.
    pub chain_waits_late: u64,
    /// Command buffers that completed past the fuse but under the stop.
    pub over_fuse: u64,
    /// Times a queue's in-flight budget held its next command buffer back.
    pub budget_stalls: u64,
    /// Blocked stretches by cause (budget, ring, host idle, held, commit
    /// gate), over all queues: how long, not only how often.
    pub blocked: BlockedCounts,
    /// Of `encode_ns`: time in the owner's code (the `prepare` hook,
    /// segments' `before` and `Work::Encode` closures) and waiting at the
    /// commit gate. The rest is this module's own encoding and commit.
    pub callback_ns: u64,
    pub commit_gate_ns: u64,
    /// Encoder thread time running host work.
    pub host_ns: u64,
    /// Times ring space held a command buffer back.
    pub ring_stalls: u64,
    pub ring_high_water: Vec<usize>,
    pub host_runs: u64,
    /// Segments dropped after a stop.
    pub discarded: u64,
    /// Times every event was released after a stop.
    pub released: u64,
    /// Encoder thread time spent encoding and committing.
    pub encode_ns: u64,
    /// GPU time of completed command buffers, per queue.
    pub gpu_ns: Vec<u64>,
    /// The last completed command buffers' GPU intervals (at most 4096).
    pub intervals: VecDeque<Interval>,
}

/// What a drain left ([`Timeline::drain_frame`]).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Drained {
    /// Everything given so far ran.
    pub done: bool,
    /// Segments left pending (held at waits on the CPU or behind a held
    /// front of their FIFO): carried over, not run.
    pub carried: usize,
    /// The FIFOs whose front is held at a wait: (queue, logical queue).
    pub held: Vec<(QueueId, Option<usize>)>,
}

/// Why the watchdog stopped the timeline: a front held at a wait nothing
/// could produce any more ([`Config::watchdog_ms`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Watchdog {
    /// A submitter waits at the admission limit (it should not: see
    /// [`Pending::held`]).
    AdmissionDeadlock,
    /// The write or signal a held front waits for is queued behind a held
    /// front (its own FIFO's, or another FIFO's that waits in turn).
    FifoCycle,
    /// A title thread waits on the CPU for a fence that a segment behind a
    /// held front signals: the title cannot submit the producer.
    CpuWaitBehindHeld,
    /// No producer of the value is queued anywhere.
    NoProducer,
}

impl Watchdog {
    pub fn name(self) -> &'static str {
        match self {
            Watchdog::AdmissionDeadlock => "admission deadlock",
            Watchdog::FifoCycle => "merged-FIFO cycle",
            Watchdog::CpuWaitBehindHeld => "title waits on the CPU for a fence signalled behind the held segment",
            Watchdog::NoProducer => "no producer seen",
        }
    }
}

/// The held-wait ledger: per (logical queue, waited object, comparison),
/// how holds ended. Log-only.
#[derive(Clone, Copy, Debug, Default)]
struct LedgerRow {
    holds: u64,
    /// Ended by a value a tracked producer (a committed write or signal, a
    /// CPU signal given to the timeline) had brought.
    tracked: u64,
    /// Ended by memory changing with no tracked producer (title CPU or a
    /// shader write).
    untracked: u64,
    /// Of `holds`: opened while the tag event already stood at the value
    /// but memory did not ([`Stats::stale_label_holds`]).
    stale: u64,
    presents_max: u64,
    held_ns: u64,
    held_ns_max: u64,
}

/// A hold still open: since when, the present count then, what it waits for.
#[derive(Clone, Debug)]
struct OpenHold {
    since: Instant,
    present: u64,
    source: Option<usize>,
    key: (u64, &'static str, &'static str),
    value: u64,
    stale: bool,
}

type LedgerKey = (Option<usize>, u64, &'static str, &'static str);

/// The wait graph (log-only): per (waiting logical queue, waited object,
/// its kind, its last tracked writer), how its waits passed.
type GraphKey = (Option<usize>, u64, &'static str, Writer);

/// [`GraphKey`]'s counts, in [`GRAPH_NAMES`] order, then the summed time
/// its waits were held on the CPU (ns).
type GraphRow = [u64; 7];

/// Met on the CPU at the first look; put on the GPU (a tracked write or
/// signal committed, not yet completed); held, then met by a tracked
/// producer; held, then met by memory changing with no tracked producer;
/// held because the tag event stood at the value but memory did not;
/// held until its tracked producer was committed, then put on the GPU.
const GRAPH_NAMES: [&str; 6] = ["met", "gpu", "held_tracked", "held_untracked", "stale", "held_gpu"];

#[derive(Default)]
struct Ledger {
    rows: HashMap<LedgerKey, LedgerRow>,
    /// By (queue, FIFO index).
    open: HashMap<(QueueId, usize), OpenHold>,
    graph: HashMap<GraphKey, GraphRow>,
}

impl Ledger {
    /// One wait into the wait graph (bounded: past 256 keys the rest sum
    /// into one overflow row).
    fn note_graph(&mut self, mut key: GraphKey, col: usize, held_ns: u64) {
        if self.graph.len() >= 256 && !self.graph.contains_key(&key) {
            key = (None, 0, "overflow", Writer::None);
        }
        let row = self.graph.entry(key).or_default();
        row[col] += 1;
        row[6] += held_ns;
    }
}

struct FenceState {
    event: SharedEvent,
    /// The highest value a committed command buffer (or the CPU) signals.
    enqueued: u64,
    /// Who signalled it last (the held-wait ledger's wait graph).
    writer: Writer,
}

struct TagState {
    event: SharedEvent,
    /// The highest value a committed segment writes.
    enqueued: u64,
    /// Every write so far was at least the one before.
    rising: bool,
    /// Who wrote it last (the held-wait ledger's wait graph).
    writer: Writer,
}

/// The last tracked writer of a tag or signaller of a fence: none seen yet,
/// the title's CPU ([`Timeline::cpu_signal`]), or a timeline queue and the
/// logical (title) queue of the segment.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
enum Writer {
    #[default]
    None,
    Cpu,
    Queue(QueueId, Option<usize>),
}

impl Writer {
    fn name(self) -> String {
        match self {
            Writer::None => "-".into(),
            Writer::Cpu => "cpu".into(),
            Writer::Queue(q, Some(s)) => format!("q{q}:{s:#x}"),
            Writer::Queue(q, None) => format!("q{q}"),
        }
    }
}

struct QueueShared {
    queue: Queue,
    done: SharedEvent,
    chain: SharedEvent,
    fence: Fence,
    in_flight: Mutex<(u32, u64)>,
    /// When each command buffer in flight was committed (oldest first; the
    /// completion thread finishes them in order), and when the last one
    /// completed: a drain's measure of GPU progress.
    committed_at: Mutex<VecDeque<Instant>>,
    done_at: Mutex<Instant>,
    /// Committed command buffers whose bottom-of-pipe writes have not run
    /// yet. While any are, the queue's fence signals are given by the
    /// completion thread after the writes, not encoded on the GPU: a GPU
    /// signal could let another queue read memory before the write.
    writes_out: std::sync::atomic::AtomicU64,
    ring: Mutex<ring::Ring>,
}

struct Inner {
    device: Device,
    cfg: Config,
    hooks: Hooks,
    stopped: AtomicBool,
    reason: Mutex<Option<String>>,
    queues: Vec<QueueShared>,
    fences: Mutex<HashMap<FenceId, FenceState>>,
    tags: Mutex<HashMap<TagId, TagState>>,
    stats: Mutex<Stats>,
    pending: Mutex<Vec<Pending>>,
    pending_changed: Condvar,
    shutting_down: AtomicBool,
    /// Wakes the encoder thread (after a stop, so waiters are answered).
    wake: Mutex<Option<mpsc::Sender<Msg>>>,
    /// [`Timeline::gpu_idle`]: how many idle guards are held (no command
    /// buffer is committed while any is) and the last sequence committed per
    /// queue. Held by the encoder thread across each commit.
    commits: Mutex<(u32, Vec<u64>)>,
    commits_changed: Condvar,
    /// The last time anything moved: work started or committed, a
    /// completion, host work finished ([`Config::encoder_stall_ms`]).
    progress_at: Mutex<Instant>,
    /// Last encoder step phase, available even when the encoder cannot answer.
    encoder_phase: AtomicU8,
    encoder_label: Mutex<Option<&'static str>>,
    /// Tests: run on the encoder thread between an asynchronous commit and
    /// its bookkeeping ([`Encoder::enqueued`]).
    #[cfg(test)]
    after_commit: Mutex<Option<AfterCommit>>,
    /// Command buffers committed and not completed yet: (queue, sequence,
    /// label, what their segments hold), for a safety stop's report.
    flying: Mutex<Vec<Flying>>,
    /// Presents seen ([`Timeline::presented`]).
    presents: std::sync::atomic::AtomicU64,
    /// The last submission, CPU signal, present or wait met (the watchdog's
    /// measure, with [`Inner::progress_at`]).
    activity_at: Mutex<Instant>,
    ledger: Mutex<Ledger>,
}

#[derive(Clone, Default)]
struct Pending {
    segments: usize,
    submitters: usize,
    /// One of the queue's FIFOs has its front held at a wait on the CPU (a
    /// fence or memory value not reached). While any queue's is, no
    /// submitter waits at [`Config::max_pending`]: the held front may wait
    /// for what that very submitter is about to give (RT-3, frames 951,
    /// 978, 1026 with the builder on: the compute queue's front waited for
    /// a value the title had not submitted the writer of yet, its one
    /// submitting thread blocked at the limit with 6,372 segments, nothing
    /// in flight: a deadlock).
    held: bool,
}

#[cfg(test)]
type AfterCommit = Box<dyn Fn(&Inner, QueueId) + Send + Sync>;

enum Msg {
    Submit(QueueId, Vec<Segment>),
    Progress,
    /// Answer once nothing more can be encoded now (sync submit).
    Quiesce(mpsc::Sender<Result<()>>),
    /// Answer once everything submitted has completed, or what is left is
    /// held at waits ([`Drained`]).
    Drain(mpsc::Sender<Result<Drained>>),
    /// [`Timeline::settle`]: answered once nothing is pending (all committed).
    Settle(mpsc::Sender<Result<bool>>),
    /// Answer with what each queue's front waits for ([`Timeline::report`]).
    Report(mpsc::Sender<String>),
    Shutdown,
}

/// An encoded command buffer: it, whether it has GPU work, per segment its
/// signals / CPU-signal flag / writes, the signals and tag writes it
/// commits, the segments' GPU-time observers and their descriptions.
type Encoded = (
    CommandBuffer,
    bool,
    Vec<(Vec<(FenceId, u64)>, bool, Vec<Write>)>,
    Vec<(FenceId, u64, Writer)>,
    Vec<(TagId, u64, Writer)>,
    Vec<Observe>,
    Vec<Describe>,
);

/// What the completion thread finishes for one command buffer.
#[allow(clippy::type_complexity)]
struct Flight {
    seq: u64,
    cb: CommandBuffer,
    label: &'static str,
    estimate_ns: u64,
    has_work: bool,
    /// Per segment: its signals, whether the CPU signals them (after the
    /// writes), and its bottom-of-pipe writes.
    done: Vec<(Vec<(FenceId, u64)>, bool, Vec<Write>)>,
    observers: Vec<Observe>,
    /// The estimates of its segments, summed (not capped).
    cb_estimate_ns: u64,
    has_writes: bool,
    ring: ring::Token,
    /// When it was committed (`VICTORY_METAL_CB_TRACE`).
    committed: Instant,
    /// Its segments' kept objects (the encoder holds them too until its
    /// bookkeeping after the commit is done).
    keeps: Vec<Kept>,
    /// How it was ordered after the command buffer before it
    /// (`VICTORY_METAL_CB_TRACE`): `event` (chain event wait), `fence` (the
    /// queue's fence), `late` (fence expected, no encoder: chain event wait
    /// before its signals), `first`.
    chain: &'static str,
}

/// `VICTORY_METAL_CB_TRACE=1`: one stderr line per completed command
/// buffer (queue, sequence, label, GPU start/end, host commit and
/// completion times), to see where the GPU sits idle between them.
fn cb_trace() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_METAL_CB_TRACE").as_deref() == Ok("1"))
}

fn trace_epoch() -> Instant {
    static T0: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    *T0.get_or_init(Instant::now)
}

impl Inner {
    fn fault(&self, reason: String) {
        if self.is_stopped() {
            return;
        }
        // The reason is in place before anyone can see the stop: a drain
        // answered in between said "submission stopped: " with no reason, and
        // check-intro ends the process at the first safety stop line it reads
        // (run3-m3rB2, 2026-11-29: the real reason was never logged).
        let flying = self.describe_flying();
        let reason = if flying.is_empty() { reason } else { format!("{reason}; in flight: {flying}") };
        {
            let mut r = lock(&self.reason);
            if self.stopped.load(Ordering::Acquire) {
                return;
            }
            *r = Some(reason.clone());
            self.stopped.store(true, Ordering::Release);
        }
        self.release();
        (self.hooks.stop)(&reason);
        {
            let _pending = lock(&self.pending);
            self.pending_changed.notify_all();
        }
        if let Some(w) = lock(&self.wake).as_ref() {
            let _ = w.send(Msg::Progress);
        }
    }

    /// What each command buffer in flight holds (at most about 8 KiB of text).
    fn describe_flying(&self) -> String {
        let flying: Vec<Flying> =
            lock(&self.flying).iter().map(|(q, seq, label, d)| (*q, *seq, *label, d.clone())).collect();
        let mut out = String::new();
        for (q, seq, label, describes) in flying {
            if out.len() > 8192 {
                out.push_str(" ...");
                break;
            }
            let what: Vec<String> = describes.iter().map(|d| d()).collect();
            out.push_str(&format!("[queue {q} command buffer {seq} ({label}): {}] ", if what.is_empty() { "no description".into() } else { what.join(" | ") }));
        }
        out.trim_end().to_string()
    }

    /// Sets every fence, tag and chain event to its maximum: command buffers
    /// already committed that wait on one of them can then finish.
    fn release(&self) {
        for f in lock(&self.fences).values() {
            f.event.signal(u64::MAX);
        }
        for t in lock(&self.tags).values() {
            t.event.signal(u64::MAX);
        }
        for q in &self.queues {
            q.chain.signal(u64::MAX);
        }
        lock(&self.stats).released += 1;
    }

    fn is_stopped(&self) -> bool {
        self.stopped.load(Ordering::Acquire)
    }

    fn progressed(&self) {
        *lock(&self.progress_at) = Instant::now();
    }

    /// A submission, CPU signal, present or wait met: the title is alive.
    fn active(&self) {
        *lock(&self.activity_at) = Instant::now();
    }

    /// The held-wait ledger as one line: the rows with the most held time
    /// first (at most 16), then the holds still open.
    fn ledger(&self) -> String {
        let l = lock(&self.ledger);
        let presents = self.presents.load(Ordering::Relaxed);
        let mut rows: Vec<_> = l.rows.iter().collect();
        rows.sort_by_key(|(_, r)| std::cmp::Reverse(r.held_ns));
        let mut out = format!("rows={}", rows.len());
        for ((source, id, kind, cmp), r) in rows.iter().take(16) {
            out.push_str(&format!(
                " [src={} {kind}:{id:#x}{cmp} holds={} tracked={} untracked={} stale={} presents_max={} held_ms={} held_ms_max={}]",
                source.map_or("-".into(), |s| format!("{s:#x}")),
                r.holds, r.tracked, r.untracked, r.stale, r.presents_max, r.held_ns / 1_000_000, r.held_ns_max / 1_000_000
            ));
        }
        let mut open: Vec<_> = l.open.iter().collect();
        open.sort_by_key(|(k, _)| **k);
        out.push_str(&format!(" open={}", open.len()));
        for ((q, _), h) in open {
            out.push_str(&format!(
                " [q{q} src={} {}:{:#x}{}{} held_ms={} first_present={} presents_crossed={}]",
                h.source.map_or("-".into(), |s| format!("{s:#x}")),
                h.key.1, h.key.0, h.key.2, h.value,
                h.since.elapsed().as_millis(), h.present, presents.saturating_sub(h.present)
            ));
        }
        out
    }

    /// The last tracked writer of a fence (`kind` "fence") or tag.
    fn writer(&self, kind: &str, id: u64) -> Writer {
        if kind == "fence" {
            lock(&self.fences).get(&id).map_or(Writer::None, |f| f.writer)
        } else {
            lock(&self.tags).get(&id).map_or(Writer::None, |t| t.writer)
        }
    }

    /// The wait graph as one line: per waiting logical queue, waited object
    /// and last tracked writer, how its waits passed ([`GRAPH_NAMES`]), the
    /// busiest first (at most 64).
    fn wait_graph(&self) -> String {
        let l = lock(&self.ledger);
        let mut rows: Vec<_> = l.graph.iter().collect();
        // The most held time first, then the most waits.
        rows.sort_by_key(|((src, id, kind, w), r)| (std::cmp::Reverse(r[6]), std::cmp::Reverse(r[..6].iter().sum::<u64>()), *src, *id, *kind, w.name()));
        let mut out = format!("edges={}", rows.len());
        for ((src, id, kind, writer), r) in rows.iter().take(64) {
            out.push_str(&format!(" [{} <- {} {kind}:{id:#x}", src.map_or("-".into(), |s| format!("{s:#x}")), writer.name()));
            for (name, n) in GRAPH_NAMES.iter().zip(r.iter()) {
                if *n > 0 {
                    out.push_str(&format!(" {name}={n}"));
                }
            }
            if r[6] > 0 {
                out.push_str(&format!(" held_ms={}", r[6] / 1_000_000));
            }
            out.push(']');
        }
        out
    }

    /// A queue whose committed work has made no progress for longer than
    /// `limit`: the oldest command buffer in flight neither completed nor
    /// was preceded by a completion within it. With how long.
    fn gpu_stalled(&self, limit: Duration) -> Option<(QueueId, Duration)> {
        let now = Instant::now();
        self.queues.iter().enumerate().find_map(|(q, qs)| {
            let oldest = *lock(&qs.committed_at).front()?;
            let since = oldest.max(*lock(&qs.done_at));
            let stalled = now.saturating_duration_since(since);
            (stalled > limit).then_some((q, stalled))
        })
    }

    fn new_event(&self) -> Result<SharedEvent> {
        if self.cfg.faults.fail_event {
            return Err(Error("injected event creation failure".into()));
        }
        SharedEvent::new(&self.device)
    }

    /// The fence's event (made on first use) and its enqueued value.
    fn fence(&self, fence: FenceId) -> Result<(SharedEvent, u64)> {
        let mut fences = lock(&self.fences);
        if let Some(f) = fences.get(&fence) {
            return Ok((f.event.clone(), f.enqueued));
        }
        let event = self.new_event()?;
        fences.insert(fence, FenceState { event: event.clone(), enqueued: 0, writer: Writer::None });
        Ok((event, 0))
    }

    fn forget_fence(&self, fence: FenceId) {
        let gone = lock(&self.fences).remove(&fence);
        // Its event (and what holds it) goes outside the lock.
        drop(gone);
    }

    fn tag(&self, tag: TagId) -> Result<(SharedEvent, u64, bool)> {
        let mut tags = lock(&self.tags);
        if let Some(t) = tags.get(&tag) {
            return Ok((t.event.clone(), t.enqueued, t.rising));
        }
        let event = self.new_event()?;
        tags.insert(tag, TagState { event: event.clone(), enqueued: 0, rising: true, writer: Writer::None });
        Ok((event, 0, true))
    }

    fn pending_done(&self, queue: QueueId, n: usize) {
        let mut p = lock(&self.pending);
        p[queue].segments = p[queue].segments.saturating_sub(n);
        self.pending_changed.notify_all();
    }

    /// Finishes one command buffer: waits for it (with the hang timeout),
    /// checks status and GPU time, then runs its bottom-of-pipe writes and
    /// fence notices, and gives back its ring region and budget.
    fn complete(&self, q: QueueId, flight: Flight) {
        let _pool = Pool::new();
        let qs = &self.queues[q];
        let mut measured = 0;
        let ok = (|| -> std::result::Result<(), String> {
            if !qs.done.wait_until_signaled(flight.seq, self.cfg.hang_ms) {
                let reason = format!(
                    "queue {q} command buffer {} ({}) did not complete within {} ms",
                    flight.seq, flight.label, self.cfg.hang_ms
                );
                // Stop and release every event first: if this command buffer
                // waits behind another that failed, it can finish now. Then
                // one more bounded wait.
                self.fault(reason.clone());
                if !qs.done.wait_until_signaled(flight.seq, self.cfg.hang_ms) {
                    return Err(reason);
                }
            }
            flight.cb.wait().map_err(|e| format!("queue {q} command buffer {} ({}) failed: {e}", flight.seq, flight.label))?;
            let gpu = flight.cb.gpu_time_ns();
            measured = gpu;
            let (start, end) = flight.cb.gpu_interval_ns();
            (self.hooks.completed)(q, start, end);
            if cb_trace() {
                let t0 = trace_epoch();
                // What the command buffer held (M4: GPU time by program).
                let describes: Vec<Describe> = lock(&self.flying)
                    .iter()
                    .find(|f| f.0 == q && f.1 == flight.seq)
                    .map(|f| f.3.clone())
                    .unwrap_or_default();
                let what: Vec<String> = describes.iter().map(|d| d()).collect();
                eprintln!(
                    "CBTRACE q={q} seq={} label={} gpu_start_us={} gpu_end_us={} commit_ms={:.3} done_ms={:.3} est_us={} writes={} segs={} chain={} what={}",
                    flight.seq, flight.label, start / 1000, end / 1000,
                    flight.committed.saturating_duration_since(t0).as_secs_f64() * 1e3,
                    Instant::now().saturating_duration_since(t0).as_secs_f64() * 1e3,
                    flight.estimate_ns / 1000, flight.has_writes, flight.done.len(), flight.chain,
                    what.join(" | ").replace('\n', " ")
                );
            }
            {
                let mut st = lock(&self.stats);
                st.gpu_ns[q] += gpu;
                if flight.has_work {
                    let ms = gpu / 1_000_000;
                    let b = [1, 4, 16, 64, 250].iter().position(|&lim| ms < lim).unwrap_or(5);
                    st.cb_gpu_hist[b] += 1;
                    st.cb_gpu_max_ns = st.cb_gpu_max_ns.max(gpu);
                    st.cb_est_ns += flight.cb_estimate_ns;
                    st.cb_gpu_ns += gpu;
                }
                if st.intervals.len() >= 4096 {
                    st.intervals.pop_front();
                }
                st.intervals.push_back(Interval { queue: q, seq: flight.seq, label: flight.label, gpu_start: start, gpu_end: end });
            }
            // A command buffer that completed is no hang: past the fuse it
            // is reported and the run goes on, up to `FUSE_STOP` times the
            // fuse (a runaway loop the budget ended: 474 ms for one
            // CS_CollectTriangles_Meshlets command buffer, J2 2026-11-30).
            // Further, or no GPU time at all (a GPU fault), it stops.
            const FUSE_STOP: u64 = 4;
            if flight.has_work && (gpu == 0 || gpu > self.cfg.fuse_ns.saturating_mul(FUSE_STOP)) {
                return Err(format!(
                    "queue {q} command buffer {} ({}) GPU time {gpu} ns over the fuse ({} ns, stop at {}x, estimate {} ns)",
                    flight.seq, flight.label, self.cfg.fuse_ns, FUSE_STOP, flight.estimate_ns
                ));
            }
            if flight.has_work && gpu > self.cfg.fuse_ns {
                let what = lock(&self.flying)
                    .iter()
                    .find(|f| f.0 == q && f.1 == flight.seq)
                    .map(|f| f.3.iter().map(|d| d()).collect::<Vec<_>>().join(" | "))
                    .unwrap_or_default();
                lock(&self.stats).over_fuse += 1;
                (self.hooks.over_fuse)(&format!("queue {q} command buffer {} ({}): {what}", flight.seq, flight.label), gpu);
            }
            Ok(())
        })();
        let failed = ok.is_err();
        if let Err(reason) = ok {
            self.fault(reason);
        }
        lock(&self.flying).retain(|f| !(f.0 == q && f.1 == flight.seq));
        // Observers learn from (and log) measured times: also after a stop,
        // so a fused command buffer and those beside it are named; and the
        // command buffer that failed itself (a GPU fault: no time, 0).
        if measured != 0 || !self.is_stopped() || failed {
            let seen = Observed { gpu_ns: measured, estimate_ns: flight.cb_estimate_ns, shared: flight.observers.len() };
            for observe in flight.observers {
                observe(seen);
            }
        }
        if !self.is_stopped() {
            for (signals, cpu, writes) in flight.done {
                for w in writes {
                    (w.action)();
                    if let Some((tag, value)) = w.tag
                        && let Some(t) = lock(&self.tags).get(&tag)
                        && t.event.signaled_value() < value
                    {
                        t.event.signal(value);
                    }
                }
                for (fence, value) in signals {
                    if cpu
                        && let Some(f) = lock(&self.fences).get(&fence)
                        && f.event.signaled_value() < value
                    {
                        f.event.signal(value);
                    }
                    (self.hooks.fence_reached)(fence, value);
                }
            }
        }
        if flight.has_writes {
            qs.writes_out.fetch_sub(1, Ordering::AcqRel);
        }
        // After its signals were given (or skipped by a stop), with no lock
        // held: dropping the last reference may destroy a title fence, which
        // forgets its state here ([`Timeline::forget_fence`]). Before the
        // budget is given back, so a queue with nothing in flight holds
        // nothing of this command buffer's.
        drop(flight.keeps);
        lock(&qs.committed_at).pop_front();
        *lock(&qs.done_at) = Instant::now();
        self.progressed();
        lock(&qs.ring).fifo.give_back(flight.ring);
        {
            let mut f = lock(&qs.in_flight);
            f.0 -= 1;
            f.1 = f.1.saturating_sub(flight.estimate_ns);
        }
    }
}

/// The queues, their completion threads and the encoder thread.
pub struct Timeline {
    inner: Arc<Inner>,
    tx: Mutex<mpsc::Sender<Msg>>,
    encoder: Option<std::thread::JoinHandle<()>>,
}

impl Timeline {
    pub fn new(device: Device, cfg: Config, hooks: Hooks) -> Result<Self> {
        let _pool = Pool::new();
        let n = cfg.queues.max(1);
        let mut queues = Vec::with_capacity(n);
        for _ in 0..n {
            let queue = device.new_queue(64)?;
            let done = SharedEvent::new(&device)?;
            queues.push(QueueShared {
                queue,
                done,
                chain: SharedEvent::new(&device)?,
                fence: Fence::new(&device)?,
                in_flight: Mutex::new((0, 0)),
                committed_at: Mutex::new(VecDeque::new()),
                done_at: Mutex::new(Instant::now()),
                writes_out: std::sync::atomic::AtomicU64::new(0),
                ring: Mutex::new(ring::Ring::new(&device, cfg.ring_bytes)?),
            });
        }
        let stats = Stats {
            committed: vec![0; n],
            max_in_flight: vec![0; n],
            ring_high_water: vec![0; n],
            gpu_ns: vec![0; n],
            ..Default::default()
        };
        let inner = Arc::new(Inner {
            device,
            cfg: Config { queues: n, ..cfg },
            hooks,
            stopped: AtomicBool::new(false),
            reason: Mutex::new(None),
            queues,
            fences: Mutex::new(HashMap::new()),
            tags: Mutex::new(HashMap::new()),
            stats: Mutex::new(stats),
            pending: Mutex::new(vec![Pending::default(); n]),
            pending_changed: Condvar::new(),
            shutting_down: AtomicBool::new(false),
            wake: Mutex::new(None),
            commits: Mutex::new((0, vec![0; n])),
            commits_changed: Condvar::new(),
            progress_at: Mutex::new(Instant::now()),
            encoder_phase: AtomicU8::new(0),
            encoder_label: Mutex::new(None),
            #[cfg(test)]
            after_commit: Mutex::new(None),
            flying: Mutex::new(Vec::new()),
            presents: std::sync::atomic::AtomicU64::new(0),
            activity_at: Mutex::new(Instant::now()),
            ledger: Mutex::new(Ledger::default()),
        });
        let (tx, rx) = mpsc::channel();
        *lock(&inner.wake) = Some(tx.clone());
        let mut completion = Vec::with_capacity(n);
        let mut joins = Vec::with_capacity(n);
        if !inner.cfg.sync {
            for q in 0..n {
                let (ctx, crx) = mpsc::channel::<Flight>();
                let inner = inner.clone();
                let progress = tx.clone();
                let exits_after = inner.cfg.faults.completion_exits_after.filter(|&(fq, _)| fq == q).map(|(_, k)| k);
                let join = std::thread::Builder::new()
                    .name(format!("metal-completion-{q}"))
                    .spawn(move || {
                        // A completion thread that ends while work may still
                        // come stops submission: nobody would finish it.
                        struct Exit(Arc<Inner>, QueueId);
                        impl Drop for Exit {
                            fn drop(&mut self) {
                                if !self.0.shutting_down.load(Ordering::Acquire) {
                                    self.0.fault(format!("completion thread of queue {} exited", self.1));
                                }
                            }
                        }
                        let _exit = Exit(inner.clone(), q);
                        for (done, flight) in (0u64..).zip(crx) {
                            if exits_after == Some(done) {
                                return;
                            }
                            inner.complete(q, flight);
                            let _ = progress.send(Msg::Progress);
                        }
                    })
                    .map_err(|e| Error(format!("completion thread: {e}")))?;
                completion.push(Some(ctx));
                joins.push(join);
            }
        }
        let encoder = {
            let inner = inner.clone();
            std::thread::Builder::new()
                .name("metal-encoder".into())
                .spawn(move || {
                    let mut e = Encoder {
                        inner,
                        lanes: (0..n).map(|_| Vec::new()).collect(),
                        next: vec![0; n],
                        seq: vec![0; n],
                        fenced: vec![false; n],
                        completion,
                        quiesce: Vec::new(),
                        drains: Vec::new(),
                        settles: Vec::new(),
                        blocked: vec![BlockedClock::default(); n],
                        watched: false,
                    };
                    e.run(rx);
                    drop(e);
                    for j in joins {
                        let _ = j.join();
                    }
                })
                .map_err(|e| Error(format!("encoder thread: {e}")))?
        };
        Ok(Self { inner, tx: Mutex::new(tx), encoder: Some(encoder) })
    }

    fn send(&self, msg: Msg) -> Result<()> {
        let sent = lock(&self.tx).send(msg);
        // A message not delivered (segments, and what they keep) is dropped
        // here, after the lock.
        sent.map_err(|_| Error("encoder thread gone".into()))
    }

    /// Hands a queue's segments to the encoder thread. Each segment goes to
    /// the FIFO of its logical queue ([`Segment::source_queue`]) on that
    /// queue. Returns at once, unless the destination queue has at least
    /// [`Config::max_pending`] segments waiting while no FIFO's front is
    /// held at a wait (then the encoder is moving, and the submitter waits
    /// for it), or in sync mode, where it returns once nothing more can be
    /// encoded. Past [`Config::max_pending_total`] segments over all queues
    /// the timeline stops (a classified safety stop), never blocks.
    pub fn submit(&self, queue: QueueId, segments: Vec<Segment>) -> Result<()> {
        if let Some(r) = self.stopped() {
            return Err(Error(format!("submission stopped: {r}")));
        }
        if queue >= self.inner.queues.len() {
            return Err(Error(format!("no queue {queue}")));
        }
        let n = segments.len();
        self.inner.active();
        {
            let mut p = lock(&self.inner.pending);
            let max = self.inner.cfg.max_pending;
            let full = |p: &[Pending]| p[queue].segments >= max && !p.iter().any(|x| x.held);
            if full(&p) && !self.inner.is_stopped() {
                p[queue].submitters += 1;
                while full(&p) && !self.inner.is_stopped() {
                    p = self.inner.pending_changed.wait(p).unwrap_or_else(|e| e.into_inner());
                }
                p[queue].submitters -= 1;
            }
            if self.inner.is_stopped() {
                return Err(Error("submission stopped".into()));
            }
            let total: usize = p.iter().map(|x| x.segments).sum();
            if total + n > self.inner.cfg.max_pending_total {
                let state: Vec<String> =
                    p.iter().enumerate().map(|(q, x)| format!("queue {q}: segments={} held={}", x.segments, x.held)).collect();
                drop(p);
                let reason = format!(
                    "admission budget: {total} segments pending (+{n} on queue {queue}) past the hard budget of {} ({}); held-wait ledger: {}",
                    self.inner.cfg.max_pending_total,
                    state.join(", "),
                    self.inner.ledger()
                );
                self.inner.fault(reason.clone());
                // What the segments keep goes with them, after the lock.
                drop(segments);
                return Err(Error(format!("submission stopped: {reason}")));
            }
            p[queue].segments += n;
        }
        if let Err(e) = self.send(Msg::Submit(queue, segments)) {
            self.inner.pending_done(queue, n);
            return Err(e);
        }
        if self.inner.cfg.sync {
            let (tx, rx) = mpsc::channel();
            self.send(Msg::Quiesce(tx))?;
            return rx.recv().map_err(|_| Error("encoder thread gone".into()))?;
        }
        Ok(())
    }

    /// The title signalled a fence from the CPU.
    pub fn cpu_signal(&self, fence: FenceId, value: u64) -> Result<()> {
        let (event, _) = self.inner.fence(fence).inspect_err(|e| self.inner.fault(format!("fence event: {e}")))?;
        if event.signaled_value() < value {
            event.signal(value);
        }
        if let Some(f) = lock(&self.inner.fences).get_mut(&fence) {
            f.enqueued = f.enqueued.max(value);
            f.writer = Writer::Cpu;
        }
        self.inner.active();
        self.send(Msg::Progress)
    }

    /// The title presented: counts presents (the held-wait ledger's measure
    /// of how many frames a hold crossed) and counts as activity for the
    /// watchdog.
    /// `left`: what the present's drain carried over to the next frame.
    pub fn presented(&self, left: Option<&Drained>) -> u64 {
        self.inner.active();
        if let Some(d) = left {
            let mut st = lock(&self.inner.stats);
            st.carried_over += d.carried as u64;
            st.presents_with_held += u64::from(!d.held.is_empty());
            st.fronts_held_at_present += d.held.len() as u64;
            st.present_with_graphics_held += u64::from(d.held.iter().any(|&(q, _)| q == 0));
        }
        let n = self.inner.presents.fetch_add(1, Ordering::Relaxed) + 1;
        let _ = self.send(Msg::Progress);
        n
    }

    /// The held-wait ledger as one log line (see [`Ledger`]).
    pub fn ledger(&self) -> String {
        self.inner.ledger()
    }

    /// The wait graph as one log line: per waiting logical queue, wait kind
    /// and last tracked writer (a timeline queue and logical queue, `cpu`,
    /// or `-`: none seen), how its waits passed (met at the first look, on
    /// the GPU, held then met by a tracked or an untracked write, held as
    /// stale). Log-only.
    pub fn wait_graph(&self) -> String {
        self.inner.wait_graph()
    }

    /// The fence's completed value (0 if never signalled).
    pub fn fence_value(&self, fence: FenceId) -> u64 {
        lock(&self.inner.fences).get(&fence).map_or(0, |f| f.event.signaled_value())
    }

    /// Forgets a fence's state (its event and the values signalled and
    /// enqueued), so a fence given the same id later starts fresh. Command
    /// buffers already encoded keep the event they use.
    ///
    /// Caller contract: call it only once the fence is destroyed and no
    /// segment that names `fence` is pending, in flight or in the encoder's
    /// bookkeeping. The owner meets it by keeping the fence alive with
    /// [`Segment::keep`] on every segment that names it, and calling this
    /// from the fence's destruction. Forgetting earlier loses state those
    /// segments rely on: a wait for a signal already committed would wait for
    /// a new event nothing signals. Not checked here.
    ///
    /// Takes the fence map's lock and nothing else. Kept objects are dropped
    /// only where no timeline lock is held, so a kept object's drop may call
    /// this.
    pub fn forget_fence(&self, fence: FenceId) {
        self.inner.forget_fence(fence);
    }

    /// Waits until nothing submitted so far is in flight: `Ok(true)` all of
    /// it ran; `Ok(false)` what is left is held at waits on the CPU (nothing
    /// of it is on the GPU). An error: stopped; or a committed command buffer
    /// made no progress on the GPU for `gpu_timeout` (it neither completed
    /// nor followed a completion within it: hung); or the timeline made no
    /// progress at all for [`Config::encoder_stall_ms`]. Time the encoder
    /// thread spends encoding a large batch or running host work, with
    /// nothing in flight, is not a hang (run V0 R3 was stopped for a 2.8 s
    /// batch with `in_flight=[0, 0]`).
    pub fn drain(&self, gpu_timeout: Duration) -> Result<bool> {
        self.drain_frame(gpu_timeout).map(|d| d.done)
    }

    /// [`Self::drain`], answered with what was left: segments carried over
    /// (held at waits, nothing of them in flight) and the FIFOs whose front
    /// is held. A present: what is held is not run, it waits for its
    /// producer into the next frame.
    pub fn drain_frame(&self, gpu_timeout: Duration) -> Result<Drained> {
        let (tx, rx) = mpsc::channel();
        self.send(Msg::Drain(tx))?;
        let poll = (gpu_timeout / 4).clamp(Duration::from_millis(1), Duration::from_millis(50));
        let backstop = Duration::from_millis(self.inner.cfg.encoder_stall_ms);
        loop {
            match rx.recv_timeout(poll) {
                Ok(answer) => return answer,
                Err(mpsc::RecvTimeoutError::Disconnected) => return Err(Error("encoder thread gone".into())),
                Err(mpsc::RecvTimeoutError::Timeout) => {}
            }
            if let Some(r) = self.stopped() {
                return Err(Error(format!("submission stopped: {r}")));
            }
            if let Some((q, stalled)) = self.inner.gpu_stalled(gpu_timeout) {
                return Err(Error(format!(
                    "drain timed out: queue {q} has committed work that made no GPU progress for {} ms",
                    stalled.as_millis()
                )));
            }
            let idle = lock(&self.inner.progress_at).elapsed();
            if idle > backstop {
                return Err(Error(format!("drain timed out: the timeline made no progress for {} ms", idle.as_millis())));
            }
        }
    }

    /// Like [`Self::drain`], but returns once everything given is committed
    /// (or every queue's next segment stands at a wait: `Ok(false)`), not
    /// once it has run: what is in flight may still be on the GPU. With
    /// [`Self::marks`], a consumer orders itself after it on the GPU instead
    /// of on the CPU (an asynchronous present).
    pub fn settle(&self, gpu_timeout: Duration) -> Result<bool> {
        let (tx, rx) = mpsc::channel();
        self.send(Msg::Settle(tx))?;
        let poll = (gpu_timeout / 4).clamp(Duration::from_millis(1), Duration::from_millis(50));
        let backstop = Duration::from_millis(self.inner.cfg.encoder_stall_ms);
        loop {
            match rx.recv_timeout(poll) {
                Ok(answer) => return answer,
                Err(mpsc::RecvTimeoutError::Disconnected) => return Err(Error("encoder thread gone".into())),
                Err(mpsc::RecvTimeoutError::Timeout) => {}
            }
            if let Some(r) = self.stopped() {
                return Err(Error(format!("submission stopped: {r}")));
            }
            if let Some((q, stalled)) = self.inner.gpu_stalled(gpu_timeout) {
                return Err(Error(format!(
                    "settle timed out: queue {q} has committed work that made no GPU progress for {} ms",
                    stalled.as_millis()
                )));
            }
            let idle = lock(&self.inner.progress_at).elapsed();
            if idle > backstop {
                return Err(Error(format!("settle timed out: the timeline made no progress for {} ms", idle.as_millis())));
            }
        }
    }

    /// Per queue, its completion event and the last sequence committed on it
    /// (0: none): a command buffer that waits for each event to reach its
    /// value runs after everything committed so far.
    pub fn marks(&self) -> Vec<(SharedEvent, u64)> {
        let commits = lock(&self.inner.commits);
        self.inner.queues.iter().zip(&commits.1).map(|(q, &seq)| (q.done.clone(), seq)).collect()
    }

    /// Stops all submission now (an outer safety stop) and releases every
    /// event committed work may wait on.
    pub fn stop(&self, reason: &str) {
        self.inner.fault(format!("stopped: {reason}"));
    }

    /// How long the timeline has made no progress (nothing started,
    /// committed or completed), and whether it holds work (segments pending
    /// or command buffers in flight).
    pub fn stall(&self) -> (Duration, bool) {
        let pending = lock(&self.inner.pending).iter().any(|p| p.segments > 0);
        let busy = pending || self.inner.queues.iter().any(|q| lock(&q.in_flight).0 > 0);
        (lock(&self.inner.progress_at).elapsed(), busy)
    }

    /// What each queue's next segment waits for, asked of the encoder
    /// thread; if it does not answer within `timeout` (busy encoding, in a
    /// prepare hook or in host work), says so with what is in flight.
    pub fn report(&self, timeout: Duration) -> String {
        let (tx, rx) = mpsc::channel();
        if self.send(Msg::Report(tx)).is_ok()
            && let Ok(r) = rx.recv_timeout(timeout)
        {
            return r;
        }
        let flights: Vec<String> = self
            .inner
            .queues
            .iter()
            .enumerate()
            .map(|(q, qs)| {
                let oldest = lock(&qs.committed_at).front().map(|t| t.elapsed().as_millis());
                format!("queue {q}: in_flight={} oldest_ms={oldest:?}", lock(&qs.in_flight).0)
            })
            .collect();
        let phase = match self.inner.encoder_phase.load(Ordering::Relaxed) {
            1 => "selecting work",
            2 => "host work",
            3 => "segment before callbacks",
            4 => "prepare hook",
            5 => "encoding",
            6 => "commit gate and commit",
            7 => "compute pass",
            8 => "custom encode",
            _ => "outside a queue step",
        };
        let label = self.inner.encoder_label.try_lock().ok().and_then(|v| *v).unwrap_or("-");
        format!("the encoder thread did not answer within {} ms (phase: {phase}, segment: {label}); {}", timeout.as_millis(), flights.join("; "))
    }

    /// Command buffers in flight per queue.
    pub fn in_flight(&self) -> Vec<u32> {
        self.inner.queues.iter().map(|q| lock(&q.in_flight).0).collect()
    }

    /// Pauses commits and waits until the GPU has finished every command
    /// buffer committed so far (each signals its queue's `done` event at its
    /// end, so this does not depend on the completion threads). Commits
    /// resume when the guard drops. For work that must never overlap this
    /// timeline's GPU work (residency-set wiring). Callable from any thread,
    /// the encoder thread included (a `prepare` hook): nothing it waits for
    /// needs the encoder. Bounded: past `timeout` the timeline is stopped
    /// (every event released, so waiters drain) and waited for once more;
    /// the guard says whether the GPU was idle.
    pub fn gpu_idle(&self, timeout: Duration) -> GpuIdle<'_> {
        let targets = {
            let mut c = lock(&self.inner.commits);
            c.0 += 1;
            c.1.clone()
        };
        let ms = u64::try_from(timeout.as_millis()).unwrap_or(u64::MAX).max(1);
        let reached = |ms| self.inner.queues.iter().zip(&targets).all(|(qs, &seq)| seq == 0 || qs.done.wait_until_signaled(seq, ms));
        let mut idle = reached(ms);
        if !idle {
            self.inner.fault(format!("the GPU did not go idle within {ms} ms (for work that must not overlap it)"));
            idle = reached(ms);
        }
        GpuIdle { inner: &self.inner, idle }
    }

    pub fn stopped(&self) -> Option<String> {
        if self.inner.is_stopped() { Some(lock(&self.inner.reason).clone().unwrap_or_default()) } else { None }
    }

    /// [`Timeline::stats`] without the GPU intervals (cheap: per frame).
    pub fn counters(&self) -> Stats {
        let mut st = lock(&self.inner.stats);
        let intervals = std::mem::take(&mut st.intervals);
        let s = st.clone();
        st.intervals = intervals;
        s
    }

    pub fn stats(&self) -> Stats {
        let mut s = lock(&self.inner.stats).clone();
        for (q, qs) in self.inner.queues.iter().enumerate() {
            s.ring_high_water[q] = lock(&qs.ring).fifo.high_water;
        }
        s
    }

    /// The Metal queue of a timeline queue (to attach residency sets).
    pub fn queue(&self, queue: QueueId) -> &Queue {
        &self.inner.queues[queue].queue
    }

    /// The ring buffers (to make them resident).
    pub fn ring_buffers(&self) -> Vec<crate::Buffer> {
        self.inner.queues.iter().map(|q| lock(&q.ring).buffer.clone()).collect()
    }

    pub fn sync(&self) -> bool {
        self.inner.cfg.sync
    }
}

impl Drop for Timeline {
    fn drop(&mut self) {
        self.inner.shutting_down.store(true, Ordering::Release);
        let _ = self.send(Msg::Shutdown);
        if let Some(j) = self.encoder.take() {
            let _ = j.join();
        }
    }
}

/// One logical (title) queue's FIFO on a timeline queue. Its segments run
/// in the order given; FIFOs of one timeline queue pass each other: order
/// between title queues comes only from their explicit waits and signals,
/// so one title queue's held wait does not hold another's work (W1: 156
/// segments, RT-3: 6,372 segments of other compute queues stood behind one
/// queue's wait when the title's four compute queues shared one FIFO).
struct Lane {
    /// The logical queue ([`Segment::source_queue`]).
    key: Option<usize>,
    fifo: VecDeque<Segment>,
    /// The front was held at a wait on the CPU when last looked at.
    held: bool,
    /// When a held front was last looked at: while other FIFOs of its queue
    /// can run, it is looked at again only every [`HELD_POLL`] (each look
    /// may read title memory through the kernel).
    looked: Instant,
}

/// The encoder thread's state.
struct Encoder {
    inner: Arc<Inner>,
    /// Per queue, its FIFOs (one per logical queue, made on first use).
    lanes: Vec<Vec<Lane>>,
    /// Per queue, the FIFO looked at first next time (round robin).
    next: Vec<usize>,
    seq: Vec<u64>,
    /// Whether the queue's last command buffer was compute only: its last
    /// encoder updated the queue's fence, which the next one can wait on.
    fenced: Vec<bool>,
    completion: Vec<Option<mpsc::Sender<Flight>>>,
    quiesce: Vec<mpsc::Sender<Result<()>>>,
    drains: Vec<mpsc::Sender<Result<Drained>>>,
    settles: Vec<mpsc::Sender<Result<bool>>>,
    /// Per queue: the open blocked stretch ([`Stats::blocked`]).
    blocked: Vec<BlockedClock>,
    /// The watchdog fired (it fires once: it stops the timeline).
    watched: bool,
}

/// How a segment's waits stand.
enum Ready {
    /// Every wait met, or put on the GPU as these event waits.
    Now(Vec<GpuWait>),
    Held,
}

/// A wait put on the GPU: event, value, whether a tag's, and its index
/// among the segment's waits.
type GpuWait = (SharedEvent, u64, bool, usize);

/// How one wait stands.
enum WaitState {
    Met,
    /// A GPU wait on this event for this value (`true`: a tag's).
    Gpu(SharedEvent, u64, bool),
    Held,
    /// Held: a memory wait whose tag event already stands at the value
    /// while memory does not hold it ([`Stats::stale_label_holds`]).
    Stale,
}

impl WaitState {
    fn held(&self) -> bool {
        matches!(self, WaitState::Held | WaitState::Stale)
    }
}

/// A queued producer of a waited value: queue, FIFO, position in it, the
/// value it writes or signals, its logical queue.
type Producer = (QueueId, usize, usize, u64, Option<usize>);

impl Encoder {
    fn run(&mut self, rx: mpsc::Receiver<Msg>) {
        loop {
            // A segment held at a wait on the CPU is looked at again every
            // few ms, not only when a message comes: a memory value the title
            // writes from the CPU (or a shader writes) sends none, and a
            // title thread waiting behind the held segment sends none either
            // (the hang in runs rtK1/rtK2, 11-29, had no message to wake it).
            // The same poll runs the watchdog.
            let first = if self.any_held() {
                match rx.recv_timeout(HELD_POLL) {
                    Ok(m) => m,
                    Err(mpsc::RecvTimeoutError::Timeout) => Msg::Progress,
                    Err(mpsc::RecvTimeoutError::Disconnected) => return,
                }
            } else {
                match rx.recv() {
                    Ok(m) => m,
                    Err(_) => return,
                }
            };
            let mut msg = Some(first);
            while let Some(m) = msg.take() {
                match m {
                    Msg::Submit(q, segs) => self.enqueue(q, segs),
                    Msg::Progress => {}
                    Msg::Quiesce(tx) => self.quiesce.push(tx),
                    Msg::Drain(tx) => self.drains.push(tx),
                    Msg::Settle(tx) => self.settles.push(tx),
                    Msg::Report(tx) => {
                        let _ = tx.send(self.describe());
                    }
                    Msg::Shutdown => {
                        self.discard();
                        self.completion.clear();
                        return;
                    }
                }
                msg = rx.try_recv().ok();
            }
            self.pump();
            self.sync_held();
            self.answer();
            self.watchdog();
        }
    }

    /// Each segment to the FIFO of its logical queue.
    fn enqueue(&mut self, q: QueueId, segs: Vec<Segment>) {
        for s in segs {
            let lanes = &mut self.lanes[q];
            let i = match lanes.iter().position(|l| l.key == s.source_queue) {
                Some(i) => i,
                None => {
                    lanes.push(Lane { key: s.source_queue, fifo: VecDeque::new(), held: false, looked: Instant::now() });
                    lanes.len() - 1
                }
            };
            lanes[i].fifo.push_back(s);
        }
    }

    /// Use the pump's last observation. Re-reading the wait here could see
    /// a newly satisfied value and sleep before the pump gets to run it.
    fn any_held(&self) -> bool {
        !self.inner.is_stopped() && self.lanes.iter().flatten().any(|l| l.held && !l.fifo.is_empty())
    }

    fn pending_len(&self, q: QueueId) -> usize {
        self.lanes[q].iter().map(|l| l.fifo.len()).sum()
    }

    /// Per queue: segments pending, command buffers in flight (and the
    /// oldest one's age), and per FIFO what its front waits for, each wait
    /// with where it stands now.
    fn describe(&self) -> String {
        let admission = lock(&self.inner.pending).clone();
        let mut out = Vec::new();
        for (q, lanes) in self.lanes.iter().enumerate() {
            let qs = &self.inner.queues[q];
            let (n, ns) = *lock(&qs.in_flight);
            let oldest = lock(&qs.committed_at).front().map(|t| t.elapsed().as_millis());
            let mut line = format!(
                "queue {q}: pending={} admission_segments={} blocked_submitters={} admission_held={} in_flight={n} ({} ms est) oldest_ms={oldest:?}",
                self.pending_len(q), admission[q].segments, admission[q].submitters, admission[q].held, ns / 1_000_000
            );
            for lane in lanes {
                if let Some(s) = lane.fifo.front() {
                    line.push_str(&format!(
                        " | fifo {}: pending={}",
                        lane.key.map_or("-".into(), |k| format!("{k:#x}")),
                        lane.fifo.len()
                    ));
                    line.push_str(&self.describe_front(s));
                }
            }
            out.push(line);
        }
        out.join("; ")
    }

    /// A FIFO's front: its work, whether it is held, and each wait.
    fn describe_front(&self, s: &Segment) -> String {
        let kind = match &s.work {
            Work::None => "none",
            Work::Compute(_) => "compute",
            Work::Encode { .. } => "encode",
            Work::Host(_) => "host",
        };
        let held = matches!(self.ready(s), Ready::Held);
        let mut line = format!(" front={} work={kind} held={held}", s.label);
        if let Some(source) = s.source_queue {
            line.push_str(&format!(" source_queue={source:#x}"));
        }
        for w in &s.waits {
            line.push_str(&self.describe_wait(w));
        }
        line
    }

    /// One wait: what it compares, what is there now, what the timeline
    /// knows of its producers, and (when not met) the producers queued.
    fn describe_wait(&self, w: &Wait) -> String {
        let mut line = String::new();
        let met = match w {
            Wait::Fence { fence, value } => {
                let (signaled, enqueued) =
                    lock(&self.inner.fences).get(fence).map_or((0, 0), |f| (f.event.signaled_value(), f.enqueued));
                line.push_str(&format!(" wait=fence:{fence:#x}>={value}(signaled={signaled},enqueued={enqueued})"));
                signaled >= *value
            }
            Wait::Tag { tag, value, met, info, .. } => {
                let (enqueued, rising) = lock(&self.inner.tags).get(tag).map_or((0, true), |t| (t.enqueued, t.rising));
                let met = met();
                let (_, _, cmp) = w.key();
                let cur = info.as_ref().and_then(|i| (i.read)()).map_or("?".into(), |v| format!("{v:#x}"));
                let wide = info.as_ref().map_or("?".into(), |i| i.wide.to_string());
                line.push_str(&format!(
                    " wait=memory:{tag:#x}{cmp}{value}(met={met},cur={cur},cmp={cmp},wide={wide},enqueued={enqueued},rising={rising})"
                ));
                met
            }
        };
        if !met {
            let name = if matches!(w, Wait::Fence { .. }) { "pending_signals" } else { "pending_tag_writes" };
            line.push_str(&format!(" {name}=["));
            for (q, _, pos, v, source) in self.producers(w) {
                line.push_str(&format!(" q{q}:{pos}={v}"));
                if let Some(source) = source {
                    line.push_str(&format!("@{source:#x}"));
                }
            }
            line.push(']');
        }
        line
    }

    /// The first segment of each FIFO that writes (or signals) what `w`
    /// waits for.
    fn producers(&self, w: &Wait) -> Vec<Producer> {
        let mut out = Vec::new();
        for (q, lanes) in self.lanes.iter().enumerate() {
            for (i, lane) in lanes.iter().enumerate() {
                let found = lane.fifo.iter().enumerate().find_map(|(pos, s)| {
                    let v = match w {
                        Wait::Fence { fence, value } => {
                            s.signals.iter().find(|&&(f, v)| f == *fence && v >= *value).map(|&(_, v)| v)
                        }
                        Wait::Tag { tag, value, ge, .. } => s.writes.iter().find_map(|wr| {
                            let (at, v) = wr.tag?;
                            (at == *tag && (!*ge || v >= *value)).then_some(v)
                        }),
                    }?;
                    Some((q, i, pos, v, s.source_queue))
                });
                out.extend(found);
            }
        }
        out
    }

    fn discard(&mut self) {
        self.unblock_all();
        for q in 0..self.lanes.len() {
            let mut n = 0;
            for lane in &mut self.lanes[q] {
                n += lane.fifo.len();
                // No lock held: what the segments keep goes with them.
                lane.fifo.clear();
                lane.held = false;
            }
            if n > 0 {
                lock(&self.inner.stats).discarded += n as u64;
                self.inner.pending_done(q, n);
            }
        }
    }

    /// The queue's front is blocked for `cause`.
    fn block(&mut self, q: QueueId, cause: Blocked) {
        let mut st = lock(&self.inner.stats);
        self.blocked[q].block(cause, Instant::now(), &mut st.blocked);
    }

    /// The queue moved or emptied: its blocked stretch ends.
    fn unblock(&mut self, q: QueueId) {
        if self.blocked[q].is_open() {
            let mut st = lock(&self.inner.stats);
            self.blocked[q].end(Instant::now(), &mut st.blocked);
        }
    }

    fn unblock_all(&mut self) {
        for q in 0..self.blocked.len() {
            self.unblock(q);
        }
    }

    /// Tells submitters which queues have a FIFO held at a wait on the CPU
    /// ([`Pending::held`]); a submitter waiting at the limit looks again.
    fn sync_held(&mut self) {
        let stopped = self.inner.is_stopped();
        let mut p = lock(&self.inner.pending);
        let mut changed = false;
        for (q, lanes) in self.lanes.iter().enumerate() {
            let held = !stopped && lanes.iter().any(|l| l.held && !l.fifo.is_empty());
            if p[q].held != held {
                p[q].held = held;
                changed = true;
            }
        }
        if changed {
            self.inner.pending_changed.notify_all();
        }
    }

    /// The front of FIFO `i` of queue `q` is held at a wait: counted once
    /// per segment, and a hold opened in the ledger.
    fn note_held(&mut self, q: QueueId, i: usize) {
        let hold = if self.lanes[q][i].held {
            None
        } else {
            self.lanes[q][i].fifo.front().map(|s| {
                s.waits
                    .iter()
                    .find_map(|w| {
                        let st = self.wait_state(w);
                        st.held().then(|| (w.key(), w.value(), matches!(st, WaitState::Stale)))
                    })
                    .unwrap_or(((0, "host", "gpu-wait"), 0, false))
            })
        };
        let lane = &mut self.lanes[q][i];
        let Some(front) = lane.fifo.front_mut() else { return };
        let first = !front.held_counted;
        front.held_counted = true;
        if lane.held {
            if first {
                lock(&self.inner.stats).cpu_held += 1;
            }
            return;
        }
        lane.held = true;
        let (key, value, stale) = hold.expect("front exists");
        {
            let mut st = lock(&self.inner.stats);
            st.cpu_held += u64::from(first);
            st.stale_label_holds += u64::from(stale);
        }
        let present = self.inner.presents.load(Ordering::Relaxed);
        lock(&self.inner.ledger).open.insert((q, i), OpenHold { since: Instant::now(), present, source: lane.key, key, value, stale });
    }

    /// A segment of FIFO `i` of queue `q` is about to run: its waits that
    /// were never held go into the wait graph as met at the first look, or
    /// put on the GPU (`gpu`: their indices). A segment that was held was
    /// counted when its hold ended ([`Self::note_unheld`]).
    fn note_passed(&self, q: QueueId, i: usize, s: &Segment, gpu: &[usize]) {
        if s.waits.is_empty() || s.held_counted {
            return;
        }
        let source = self.lanes[q][i].key;
        let keys: Vec<(GraphKey, usize)> = s
            .waits
            .iter()
            .enumerate()
            .map(|(k, w)| {
                let (id, kind, _) = w.key();
                ((source, id, kind, self.inner.writer(kind, id)), usize::from(gpu.contains(&k)))
            })
            .collect();
        let mut ledger = lock(&self.inner.ledger);
        for (key, col) in keys {
            ledger.note_graph(key, col, 0);
        }
    }

    /// The front of FIFO `i` of queue `q` is not held (any more): a hold
    /// that was open ends in the ledger, and counts as a wait met (`gpu`:
    /// it goes on as a GPU wait, its tracked producer now committed).
    fn note_unheld(&mut self, q: QueueId, i: usize, gpu: bool) {
        let lane = &mut self.lanes[q][i];
        if !lane.held {
            return;
        }
        lane.held = false;
        self.inner.active();
        let mut ledger = lock(&self.inner.ledger);
        let Some(h) = ledger.open.remove(&(q, i)) else { return };
        // A fence moves only by signals the timeline is told of; memory
        // by a write the timeline tracks, or by the title's CPU or a shader.
        let tracked = h.key.1 == "fence" || lock(&self.inner.tags).get(&h.key.0).is_some_and(|t| t.enqueued >= h.value);
        let writer = self.inner.writer(h.key.1, h.key.0);
        let col = if gpu { 5 } else if h.stale { 4 } else if tracked { 2 } else { 3 };
        let ns = h.since.elapsed().as_nanos() as u64;
        ledger.note_graph((h.source, h.key.0, h.key.1, writer), col, ns);
        let presents = self.inner.presents.load(Ordering::Relaxed).saturating_sub(h.present);
        // Bounded: past 4096 keys (fences come and go at new addresses)
        // the rest sum into one overflow row.
        let mut key = (h.source, h.key.0, h.key.1, h.key.2);
        if ledger.rows.len() >= 4096 && !ledger.rows.contains_key(&key) {
            key = (None, 0, "overflow", "");
        }
        let row = ledger.rows.entry(key).or_default();
        row.holds += 1;
        if tracked { row.tracked += 1 } else { row.untracked += 1 }
        row.stale += u64::from(h.stale);
        row.presents_max = row.presents_max.max(presents);
        row.held_ns += ns;
        row.held_ns_max = row.held_ns_max.max(ns);
    }

    /// Whether the segment can run now (host work cannot carry GPU waits:
    /// it waits until they are met on the CPU).
    fn runnable(&self, s: &Segment) -> Option<Vec<GpuWait>> {
        match self.ready(s) {
            Ready::Now(w) if matches!(s.work, Work::Host(_)) && !w.is_empty() => None,
            Ready::Now(w) => Some(w),
            Ready::Held => None,
        }
    }

    /// The FIFOs whose front cannot run now (fresh look), or `None` if one
    /// can.
    fn held_fronts(&self) -> Option<Vec<(QueueId, usize)>> {
        let mut held = Vec::new();
        for (q, lanes) in self.lanes.iter().enumerate() {
            for (i, lane) in lanes.iter().enumerate() {
                let Some(s) = lane.fifo.front() else { continue };
                if self.runnable(s).is_some() {
                    return None;
                }
                held.push((q, i));
            }
        }
        Some(held)
    }

    fn answer(&mut self) {
        let stopped = self.inner.is_stopped();
        let err = || Error(format!("submission stopped: {}", lock(&self.inner.reason).clone().unwrap_or_default()));
        for tx in self.quiesce.drain(..) {
            let _ = tx.send(if stopped { Err(err()) } else { Ok(()) });
        }
        if self.drains.is_empty() && self.settles.is_empty() {
            return;
        }
        let empty = self.lanes.iter().flatten().all(|l| l.fifo.is_empty());
        let flying = self.inner.queues.iter().any(|q| lock(&q.in_flight).0 > 0);
        // Every FIFO's front stands at a wait (not merely behind a budget
        // that a completion freed after the pump looked: its progress
        // message pumps again).
        let fronts_held = if empty { None } else { self.held_fronts() };
        // Held: work is left, nothing is in flight, and every FIFO's front
        // stands at a wait.
        let held = fronts_held.is_some() && !flying;
        if stopped || (empty && !flying) || held {
            let drained = Drained {
                done: !held,
                carried: if held { (0..self.lanes.len()).map(|q| self.pending_len(q)).sum() } else { 0 },
                held: fronts_held.iter().flatten().map(|&(q, i)| (q, self.lanes[q][i].key)).collect(),
            };
            for tx in self.drains.drain(..) {
                let _ = tx.send(if stopped { Err(err()) } else { Ok(drained.clone()) });
            }
        }
        // Settled: nothing pending (all committed; what is in flight may
        // still run), or every FIFO's front stands at a wait.
        if stopped || empty || fronts_held.is_some() {
            for tx in self.settles.drain(..) {
                let _ = tx.send(if stopped { Err(err()) } else { Ok(empty) });
            }
        }
    }

    /// The unproducible-wait watchdog ([`Config::watchdog_ms`]): a front
    /// held, nothing in flight, nothing runnable, and nothing from the title
    /// for that long. Classifies why ([`Watchdog`]), reports once and stops
    /// the timeline (the wait is not released: the held segments are
    /// discarded, never run).
    fn watchdog(&mut self) {
        if self.watched || !self.any_held() {
            return;
        }
        let limit = Duration::from_millis(self.inner.cfg.watchdog_ms);
        let last = (*lock(&self.inner.activity_at)).max(*lock(&self.inner.progress_at));
        let quiet = last.elapsed();
        if quiet < limit || self.inner.queues.iter().any(|q| lock(&q.in_flight).0 > 0) {
            return;
        }
        let Some(held) = self.held_fronts() else { return };
        if held.is_empty() {
            return;
        }
        self.watched = true;
        let (class, why) = self.classify(&held);
        let mut fronts = Vec::new();
        for &(q, i) in &held {
            let lane = &self.lanes[q][i];
            let s = lane.fifo.front().expect("held front");
            fronts.push(format!(
                "[queue {q} fifo {} pending={}{}]",
                lane.key.map_or("-".into(), |k| format!("{k:#x}")),
                lane.fifo.len(),
                self.describe_front(s)
            ));
        }
        let reason = format!(
            "watchdog: unproducible wait ({}): {} ms with a front held at a wait, nothing in flight, nothing runnable and no submission, CPU signal, present or wait met; {why}; held: {}; timeline: {}; held-wait ledger: {}",
            class.name(),
            quiet.as_millis(),
            fronts.join(" "),
            self.describe(),
            self.inner.ledger()
        );
        self.inner.fault(reason);
    }

    /// Why nothing can produce the held fronts' values, with the evidence.
    fn classify(&self, held: &[(QueueId, usize)]) -> (Watchdog, String) {
        let submitters: usize = lock(&self.inner.pending).iter().map(|p| p.submitters).sum();
        if submitters > 0 {
            return (Watchdog::AdmissionDeadlock, format!("{submitters} submitters wait at the admission limit"));
        }
        for &(q, i) in held {
            let s = self.lanes[q][i].fifo.front().expect("held front");
            for w in s.waits.iter().filter(|w| self.wait_state(w).held()) {
                // Nothing is runnable: every producer still queued stands
                // behind a held front.
                if let Some(&(pq, pi, pos, v, _)) = self.producers(w).first() {
                    let (id, kind, cmp) = w.key();
                    return (
                        Watchdog::FifoCycle,
                        format!(
                            "queue {q}'s wait for {kind}:{id:#x}{cmp}{} has its producer ({v}) at position {pos} of queue {pq} fifo {}, behind a held front",
                            w.value(),
                            self.lanes[pq][pi].key.map_or("-".into(), |k| format!("{k:#x}"))
                        ),
                    );
                }
            }
        }
        for (fence, wanted) in (self.inner.hooks.cpu_fence_waits)() {
            let p = self.producers(&Wait::Fence { fence, value: wanted });
            if let Some(&(pq, pi, pos, v, _)) = p.first() {
                return (
                    Watchdog::CpuWaitBehindHeld,
                    format!(
                        "the title waits on the CPU for fence {fence:#x}>={wanted}, signalled ({v}) at position {pos} of queue {pq} fifo {}",
                        self.lanes[pq][pi].key.map_or("-".into(), |k| format!("{k:#x}"))
                    ),
                );
            }
        }
        (Watchdog::NoProducer, "no queued segment writes or signals what the held fronts wait for".into())
    }

    fn pump(&mut self) {
        loop {
            if self.inner.is_stopped() || (self.inner.hooks.stopped)() {
                if !self.inner.is_stopped() {
                    self.inner.fault("outer safety stop".into());
                }
                self.discard();
                return;
            }
            let mut moved = false;
            for q in 0..self.lanes.len() {
                while self.step(q) {
                    moved = true;
                }
            }
            if !moved {
                return;
            }
        }
    }

    /// One wait's state; in sync mode only waits met on the CPU pass.
    fn wait_state(&self, w: &Wait) -> WaitState {
        let sync = self.inner.cfg.sync;
        match w {
            Wait::Fence { fence, value } => {
                let (event, enqueued) = match self.inner.fence(*fence) {
                    Ok(f) => f,
                    Err(e) => {
                        self.inner.fault(format!("fence event: {e}"));
                        return WaitState::Held;
                    }
                };
                if event.signaled_value() >= *value {
                    WaitState::Met
                } else if !sync && enqueued >= *value {
                    WaitState::Gpu(event, *value, false)
                } else {
                    WaitState::Held
                }
            }
            Wait::Tag { tag, value, ge, met, .. } => {
                if met() {
                    return WaitState::Met;
                }
                let (event, enqueued, rising) = match self.inner.tag(*tag) {
                    Ok(t) => t,
                    Err(e) => {
                        self.inner.fault(format!("tag event: {e}"));
                        return WaitState::Held;
                    }
                };
                // Memory does not hold the value. A GPU wait on the tag's
                // event is right only while the tracked write that brings
                // it is still to complete: an event already at the value
                // means memory was lowered since by a write the timeline
                // does not see (the title's CPU, a shader), and a GPU wait
                // would pass at once, before this frame's producer (the
                // missing heads of run exec1-1130, suspected). Such a wait
                // is held on the CPU until memory holds the value.
                if *ge && *value > 0 && event.signaled_value() >= *value {
                    WaitState::Stale
                } else if !sync && *ge && rising && enqueued >= *value {
                    WaitState::Gpu(event, *value, true)
                } else {
                    WaitState::Held
                }
            }
        }
    }

    /// The waits' state; in sync mode only waits met on the CPU pass.
    fn ready(&self, s: &Segment) -> Ready {
        let mut gpu = Vec::new();
        for (k, w) in s.waits.iter().enumerate() {
            match self.wait_state(w) {
                WaitState::Met => {}
                WaitState::Gpu(event, value, tag) => gpu.push((event, value, tag, k)),
                WaitState::Held | WaitState::Stale => return Ready::Held,
            }
        }
        Ready::Now(gpu)
    }

    /// Encodes and commits the queue's next command buffer from the first
    /// of its FIFOs (round robin) whose front can run, if budget and ring
    /// space allow. Whether anything moved.
    fn step(&mut self, q: QueueId) -> bool {
        let inner = self.inner.clone();
        struct PhaseGuard<'a>(&'a Inner);
        impl Drop for PhaseGuard<'_> {
            fn drop(&mut self) {
                self.0.encoder_phase.store(0, Ordering::Relaxed);
                *lock(&self.0.encoder_label) = None;
            }
        }
        let phase = &inner.encoder_phase;
        phase.store(1, Ordering::Relaxed);
        let _phase = PhaseGuard(&inner);
        let cfg = &inner.cfg;
        let qs = &inner.queues[q];
        let lanes = self.lanes[q].len();
        if self.lanes[q].iter().all(|l| l.fifo.is_empty()) {
            self.unblock(q);
            return false;
        }
        let (in_flight, in_flight_ns) = *lock(&qs.in_flight);
        // Why nothing ran: a budget, ring or host cause over a held one.
        let mut cause: Option<Blocked> = None;
        let mut chosen = None;
        // Round robin from `next`; FIFOs held when looked at less than
        // `HELD_POLL` ago last (only looked at if no other can run).
        let now = Instant::now();
        let (fresh, recent): (Vec<usize>, Vec<usize>) = (0..lanes)
            .map(|k| (self.next[q] + k) % lanes)
            .filter(|&i| !self.lanes[q][i].fifo.is_empty())
            .partition(|&i| !self.lanes[q][i].held || now.saturating_duration_since(self.lanes[q][i].looked) >= HELD_POLL);
        for i in fresh.into_iter().chain(recent) {
            let Some(front) = self.lanes[q][i].fifo.front() else { continue };
            let (front_estimate, front_host) = (front.estimate_ns, matches!(front.work, Work::Host(_)));
            let Some(gpu_waits) = self.runnable(front) else {
                self.lanes[q][i].looked = Instant::now();
                self.note_held(q, i);
                cause.get_or_insert(Blocked::Held);
                continue;
            };
            self.note_unheld(q, i, !gpu_waits.is_empty());
            if !cfg.sync
                && (in_flight >= cfg.max_in_flight
                    || (in_flight > 0 && in_flight_ns + front_estimate.min(cfg.in_flight_ns) > cfg.in_flight_ns))
            {
                cause = Some(if in_flight >= cfg.max_in_flight { Blocked::InFlightBuffers } else { Blocked::InFlightTime });
                continue;
            }
            if front_host && in_flight > 0 {
                cause = Some(Blocked::HostIdle);
                continue;
            }
            chosen = Some((i, gpu_waits, front_host));
            break;
        }
        let Some((i, gpu_waits, front_host)) = chosen else {
            let cause = cause.unwrap_or(Blocked::Held);
            if matches!(cause, Blocked::InFlightBuffers | Blocked::InFlightTime) {
                lock(&inner.stats).budget_stalls += 1;
            }
            self.block(q, cause);
            return false;
        };
        self.next[q] = (i + 1) % lanes;
        let started = Instant::now();
        // Starting work counts as progress (the backstop measures how long
        // one piece of work takes, not how long the timeline sat idle).
        inner.progressed();
        if front_host {
            self.unblock(q);
            phase.store(2, Ordering::Relaxed);
            return self.host(q, i);
        }
        let gpu_at: Vec<usize> = gpu_waits.iter().map(|w| w.3).collect();
        let (mut segs, lanes_of, cut) = self.gather(q, i);
        let n = segs.len();
        let estimate: u64 = segs.iter().map(|s| s.estimate_ns).fold(0, u64::saturating_add);
        let ring_bytes: usize = segs.iter().map(Segment::ring_bytes).sum();
        let label = segs[0].label;
        let put_back = |this: &mut Self, segs: Vec<Segment>| {
            for (s, &l) in segs.into_iter().zip(&lanes_of).rev() {
                this.lanes[q][l].fifo.push_front(s);
            }
        };
        // Ring space.
        let token = {
            let mut ring = lock(&qs.ring);
            if !ring.fifo.fits_ever(ring_bytes) {
                drop(ring);
                inner.fault(format!("queue {q}: a command buffer needs {ring_bytes} ring bytes, more than the ring holds"));
                put_back(self, segs);
                return false;
            }
            match ring.fifo.take(ring_bytes) {
                Some(t) => t,
                None => {
                    drop(ring);
                    lock(&inner.stats).ring_stalls += 1;
                    put_back(self, segs);
                    self.block(q, Blocked::Ring);
                    return false;
                }
            }
        };
        self.unblock(q);
        for (k, (s, &l)) in segs.iter().zip(&lanes_of).enumerate() {
            self.note_passed(q, l, s, if k == 0 { &gpu_at } else { &[] });
        }
        {
            let mut st = lock(&inner.stats);
            st.cuts[cut as usize] += 1;
            st.segments += n as u64;
        }
        let writers: Vec<Writer> = lanes_of.iter().map(|&l| Writer::Queue(q, self.lanes[q][l].key)).collect();
        let callbacks = Instant::now();
        phase.store(3, Ordering::Relaxed);
        for s in &mut segs {
            if let Some(f) = s.before.take() {
                f();
            }
        }
        phase.store(4, Ordering::Relaxed);
        let prepared = (inner.hooks.prepare)();
        let mut callback_ns = callbacks.elapsed().as_nanos() as u64;
        if !prepared {
            lock(&qs.ring).fifo.give_back(token);
            inner.fault(format!("queue {q}: preparing a command buffer failed"));
            inner.pending_done(q, n);
            return false;
        }
        // What the segments keep, held by this thread until the end of this
        // step (after the bookkeeping that follows the commit) and shared with
        // the completion thread; encoding consumes the segments themselves.
        let keeps: Vec<Kept> = segs
            .iter_mut()
            .flat_map(|s| std::mem::take(&mut s.keep))
            .collect();
        let mut slice = if ring_bytes == 0 { RingSlice::empty(lock(&qs.ring).buffer.clone()) } else { lock(&qs.ring).slice(&token) };
        let _pool = Pool::new();
        // Every encoder of every command buffer is ordered by the queue's
        // fence (Metal orders none of them over memory reached by address);
        // a command buffer after one whose last encoder updated it
        // (`fenced`) waits for the fence, not the chain event (LAT-1: an
        // event wait left the GPU idle 200-300 us between two command
        // buffers of a queue that were both committed; the fence, 25 us).
        let mut this_fenced = false;
        let fence_first = self.fenced[q];
        let mut chain_kind = "first";
        phase.store(5, Ordering::Relaxed);
        let encoded = (|| -> Result<Encoded> {
            let cb = qs.queue.command_buffer()?;
            cb.serialize_encoders(qs.fence.clone());
            let seq = self.seq[q] + 1;
            if seq > 1 && !fence_first {
                cb.encode_wait(&qs.chain, seq - 1);
                chain_kind = "event";
            } else if seq > 1 {
                lock(&inner.stats).chain_waits_skipped += 1;
                chain_kind = "fence";
            }
            // A fence-chained command buffer that got no encoder is not
            // ordered after the one before it: it waits for the chain event
            // before its first signal (and before its own chain and done
            // signals, which say everything before them finished).
            let mut chain_waited = !(fence_first && seq > 1);
            let mut wait_if_unfenced = |cb: &CommandBuffer| {
                if !chain_waited && cb.serialized_encoders() == 0 {
                    cb.encode_wait(&qs.chain, seq - 1);
                    lock(&inner.stats).chain_waits_late += 1;
                    chain_kind = "late";
                }
                chain_waited = true;
            };
            {
                let mut st = lock(&inner.stats);
                for (event, value, tag, _) in &gpu_waits {
                    cb.encode_wait(event, *value);
                    if *tag { st.gpu_tag_waits += 1 } else { st.gpu_fence_waits += 1 }
                }
            }
            let mut has_work = false;
            let mut done = Vec::with_capacity(n);
            let mut signalled = Vec::new();
            let mut tagged = Vec::new();
            let mut encoders = 0usize;
            let mut observers = Vec::new();
            let mut describes = Vec::new();
            // A bottom-of-pipe write of an earlier segment of this command
            // buffer runs when it completes: a later signal is then given
            // by the completion thread too, after it.
            let mut writes_before = false;
            for (mut s, writer) in segs.into_iter().zip(writers) {
                *lock(&inner.encoder_label) = Some(s.label);
                phase.store(5, Ordering::Relaxed);
                observers.extend(s.observe.take());
                describes.extend(s.describe.take());
                match s.work {
                    Work::None | Work::Host(_) => {}
                    Work::Compute(items) => {
                        phase.store(7, Ordering::Relaxed);
                        has_work |= !items.is_empty();
                        // The serial fence (the queue's) does the wait and
                        // update.
                        let plan = barrier::encode(&cb, &items, cfg.barriers, &mut slice, None, None)?;
                        let mut st = lock(&inner.stats);
                        st.barriers += plan.barriers;
                        st.barriers_elided += plan.elided;
                        st.barriers_from_ranges += plan.from_ranges;
                        st.encoder_fences += u64::from(encoders > 0 || fence_first);
                        encoders += 1;
                    }
                    Work::Encode { encode, .. } => {
                        phase.store(8, Ordering::Relaxed);
                        has_work = true;
                        let t = Instant::now();
                        let r = encode(&mut Encoding { device: &inner.device, cb: &cb, ring: &mut slice });
                        callback_ns += t.elapsed().as_nanos() as u64;
                        r?;
                        encoders += 1;
                    }
                }
                writes_before |= !s.writes.is_empty();
                let cpu = writes_before || qs.writes_out.load(Ordering::Acquire) > 0;
                for &(fence, value) in &s.signals {
                    let (event, _) = inner.fence(fence)?;
                    if cpu {
                        lock(&inner.stats).cpu_signals += 1;
                    } else {
                        wait_if_unfenced(&cb);
                        cb.encode_signal(&event, value);
                    }
                    signalled.push((fence, value, writer));
                }
                tagged.extend(s.writes.iter().filter_map(|w| w.tag).map(|(t, v)| (t, v, writer)));
                done.push((s.signals, cpu, s.writes));
            }
            wait_if_unfenced(&cb);
            // Its last encoder updated the queue's fence: the next command
            // buffer can wait for that instead of the event.
            this_fenced = cb.serialized_encoders() > 0;
            cb.encode_signal(&qs.chain, seq);
            cb.encode_signal(&qs.done, seq);
            Ok((cb, has_work, done, signalled, tagged, observers, describes))
        })();
        let (cb, has_work, done, signalled, tagged, observers, describes) = match encoded {
            Ok(e) => e,
            Err(e) => {
                lock(&qs.ring).fifo.give_back(token);
                inner.fault(format!("queue {q}: encoding failed: {e}"));
                inner.pending_done(q, n);
                return false;
            }
        };
        if inner.is_stopped() || (inner.hooks.stopped)() {
            lock(&qs.ring).fifo.give_back(token);
            inner.fault("outer safety stop".into());
            inner.pending_done(q, n);
            return false;
        }
        // No commit while a `gpu_idle` guard is held (bounded: a stop ends
        // the wait, and the command buffer is committed to be completed as
        // a stopped one).
        phase.store(6, Ordering::Relaxed);
        let mut commits = lock(&inner.commits);
        let gate = (commits.0 > 0).then(Instant::now);
        while commits.0 > 0 && !inner.is_stopped() {
            commits = inner.commits_changed.wait_timeout(commits, Duration::from_millis(50)).unwrap_or_else(|e| e.into_inner()).0;
        }
        if let Some(t) = gate {
            let gate_ns = t.elapsed().as_nanos() as u64;
            let mut st = lock(&inner.stats);
            let c = Blocked::CommitGate as usize;
            st.blocked.stretches[c] += 1;
            st.blocked.checks[c] += 1;
            st.blocked.ns[c] += gate_ns;
            st.commit_gate_ns += gate_ns;
        }
        self.seq[q] += 1;
        self.fenced[q] = this_fenced;
        let seq = self.seq[q];
        commits.1[q] = seq;
        lock(&qs.committed_at).push_back(Instant::now());
        {
            let mut f = lock(&qs.in_flight);
            f.0 += 1;
            f.1 += estimate.min(cfg.in_flight_ns);
            let mut st = lock(&inner.stats);
            st.max_in_flight[q] = st.max_in_flight[q].max(f.0);
            st.committed[q] += 1;
        }
        let has_writes = done.iter().any(|d| !d.2.is_empty());
        if has_writes {
            qs.writes_out.fetch_add(1, Ordering::AcqRel);
        }
        lock(&inner.flying).push((q, seq, label, describes));
        let flight = Flight { seq, cb: cb.clone(), label, estimate_ns: estimate.min(cfg.in_flight_ns), cb_estimate_ns: estimate, has_work, done, observers, has_writes, ring: token, committed: { if cb_trace() { trace_epoch(); } Instant::now() }, keeps: keeps.clone(), chain: chain_kind };
        if cfg.sync {
            cb.commit();
            drop(commits);
            self.enqueued(&signalled, &tagged);
            inner.complete(q, flight);
        } else {
            // Hand over before commit: a command buffer nobody finishes is
            // never committed.
            let lost = match self.completion[q].as_ref() {
                Some(c) => c.send(flight).err().map(|e| e.0),
                None => Some(flight),
            };
            if let Some(lost) = lost {
                commits.1[q] = seq - 1;
                drop(commits);
                // Not under the commit lock (its writes and kept objects).
                drop(lost);
                lock(&qs.in_flight).0 -= 1;
                lock(&qs.committed_at).pop_back();
                inner.fault(format!("completion thread of queue {q} is gone"));
                inner.pending_done(q, n);
                return false;
            }
            cb.commit();
            drop(commits);
            // The completion thread may already have finished this command
            // buffer (and dropped its share of `keeps`): ours keeps the fences
            // named here alive, so no fence made since at the same address can
            // be given this bookkeeping.
            #[cfg(test)]
            if let Some(f) = lock(&inner.after_commit).as_ref() {
                f(&inner, q);
            }
            self.enqueued(&signalled, &tagged);
        }
        {
            let mut st = lock(&inner.stats);
            st.encode_ns += started.elapsed().as_nanos() as u64;
            st.callback_ns += callback_ns;
        }
        // After the bookkeeping, with no lock held (see `Segment::keep`).
        drop(keeps);
        inner.progressed();
        inner.pending_done(q, n);
        true
    }

    /// The segments of the queue's next command buffer, from the front of
    /// FIFO `i` (its waits met or put on the GPU), with the FIFO each came
    /// from and why the command buffer ends after them ([`Cut`]). In order
    /// within each FIFO; once FIFO `i` has nothing more, the fronts of the
    /// queue's other FIFOs join while they can (order between title queues
    /// comes only from their waits and signals, so one after the other in a
    /// command buffer is one of the orders allowed). A later segment joins
    /// only with every wait met on the CPU: a GPU wait goes at a command
    /// buffer's start. Never host work. Within the estimated GPU time
    /// ([`Config::max_cb_ns`], [`Segment::cap_ns`]), group and ring (a
    /// quarter of it) budgets: a segment over them runs alone.
    fn gather(&mut self, q: QueueId, i: usize) -> (Vec<Segment>, Vec<usize>, Cut) {
        let inner = self.inner.clone();
        let cfg = &inner.cfg;
        let cap = |s: &Segment| if s.cap_ns == 0 { cfg.max_cb_ns } else { s.cap_ns.min(cfg.max_cb_ns) };
        let first = self.lanes[q][i].fifo.pop_front().expect("front exists");
        let mut groups = first.groups();
        let mut estimate = first.estimate_ns;
        let mut ring = first.ring_bytes();
        let mut budget = cap(&first).min(cfg.in_flight_ns);
        let mut segs = vec![first];
        let mut lanes_of = vec![i];
        let mut lane = i;
        let cut = loop {
            if self.must_cut(segs.last().expect("one")) {
                break Cut::Observe;
            }
            if segs.len() >= cfg.max_segments_per_cb {
                break Cut::Segments;
            }
            // The next segment: FIFO `lane`'s front, or once it has none,
            // another FIFO's (round robin after `i`) whose front could join.
            if self.lanes[q][lane].fifo.is_empty() {
                let n = self.lanes[q].len();
                let other = (1..n).map(|k| (i + k) % n).find(|&l| {
                    self.lanes[q][l].fifo.front().is_some_and(|s| {
                        !matches!(s.work, Work::Host(_)) && (s.waits.is_empty() || matches!(self.ready(s), Ready::Now(ref w) if w.is_empty()))
                    })
                });
                match other {
                    Some(l) => lane = l,
                    None => break Cut::Drained,
                }
            }
            let next = self.lanes[q][lane].fifo.front().expect("checked");
            if matches!(next.work, Work::Host(_)) {
                break Cut::Host;
            }
            if !next.waits.is_empty() {
                match self.ready(next) {
                    Ready::Now(w) if w.is_empty() => {}
                    Ready::Now(_) => break Cut::GpuWait,
                    Ready::Held => break Cut::Held,
                }
            }
            let g = next.groups();
            if groups.saturating_add(g) > cfg.max_groups_per_cb {
                break Cut::Groups;
            }
            let r = next.ring_bytes();
            if ring + r > cfg.ring_bytes / 4 {
                break Cut::Ring;
            }
            let joined = budget.min(cap(next));
            if estimate.saturating_add(next.estimate_ns) > joined {
                break Cut::Time;
            }
            budget = joined;
            ring += r;
            groups += g;
            estimate += next.estimate_ns;
            // A held front of another FIFO that can run now: its hold ends.
            self.note_unheld(q, lane, false);
            segs.push(self.lanes[q][lane].fifo.pop_front().expect("front exists"));
            lanes_of.push(lane);
        };
        (segs, lanes_of, cut)
    }

    /// Whether the command buffer must end after `s` because someone waits
    /// for what it does now ([`Segment::ends_cb`]): a FIFO front held at a
    /// wait on the CPU that its signal or value write meets, or a title
    /// thread waiting on the CPU for its fence ([`Hooks::cpu_fence_waits`]).
    /// Otherwise its signals and writes are given when the command buffer
    /// completes, a budget's worth of GPU time later at most; a wait that
    /// comes after its commit becomes a GPU wait.
    fn must_cut(&self, s: &Segment) -> bool {
        if !s.ends_cb() {
            return false;
        }
        let meets = |w: &Wait| match w {
            Wait::Fence { fence, value } => s.signals.iter().any(|&(f, v)| f == *fence && v >= *value),
            Wait::Tag { tag, value, ge, .. } => {
                s.writes.iter().any(|wr| wr.tag.is_some_and(|(t, v)| t == *tag && (!*ge || v >= *value)))
            }
        };
        let held = self.lanes.iter().flatten().filter(|l| l.held).filter_map(|l| l.fifo.front());
        if held.flat_map(|f| f.waits.iter()).any(meets) {
            return true;
        }
        if s.signals.is_empty() {
            return false;
        }
        let cpu = (self.inner.hooks.cpu_fence_waits)();
        s.signals.iter().any(|&(f, v)| cpu.iter().any(|&(cf, cv)| cf == f && v >= cv))
    }

    /// Signals and tag writes of a command buffer just committed may now be
    /// waited for on the GPU.
    /// With each, who committed it (the wait graph's last writer).
    fn enqueued(&self, signalled: &[(FenceId, u64, Writer)], tagged: &[(TagId, u64, Writer)]) {
        let mut fences = lock(&self.inner.fences);
        for &(fence, value, writer) in signalled {
            if let Some(f) = fences.get_mut(&fence) {
                f.enqueued = f.enqueued.max(value);
                f.writer = writer;
            }
        }
        drop(fences);
        let mut tags = lock(&self.inner.tags);
        for &(tag, value, writer) in tagged {
            if let Some(t) = tags.get_mut(&tag) {
                if value < t.enqueued {
                    t.rising = false;
                }
                t.enqueued = t.enqueued.max(value);
                t.writer = writer;
            } else if let Ok(event) = self.inner.new_event() {
                tags.insert(tag, TagState { event, enqueued: value, rising: true, writer });
            }
        }
    }

    /// Runs a host segment on this thread (its queue has nothing in flight),
    /// then its signals and writes.
    fn host(&mut self, q: QueueId, i: usize) -> bool {
        let inner = self.inner.clone();
        let s = self.lanes[q][i].fifo.pop_front().expect("front exists");
        let writer = Writer::Queue(q, self.lanes[q][i].key);
        self.note_passed(q, i, &s, &[]);
        // Until its signals were given (or it failed), dropped with no lock
        // held.
        let keep = s.keep;
        let Work::Host(run) = s.work else { unreachable!("host segment") };
        let t = Instant::now();
        if let Some(f) = s.before {
            f();
        }
        let ok = run();
        {
            let mut st = lock(&inner.stats);
            st.host_runs += 1;
            st.host_ns += t.elapsed().as_nanos() as u64;
        }
        inner.progressed();
        if !ok {
            inner.fault(format!("queue {q}: host work ({}) failed", s.label));
            inner.pending_done(q, 1);
            return false;
        }
        for w in s.writes {
            (w.action)();
            if let Some((tag, value)) = w.tag {
                self.enqueued(&[], &[(tag, value, writer)]);
                if let Some(t) = lock(&inner.tags).get(&tag)
                    && t.event.signaled_value() < value
                {
                    t.event.signal(value);
                }
            }
        }
        for (fence, value) in s.signals {
            match inner.fence(fence) {
                Ok((event, _)) => {
                    if event.signaled_value() < value {
                        event.signal(value);
                    }
                    self.enqueued(&[(fence, value, writer)], &[]);
                    (inner.hooks.fence_reached)(fence, value);
                }
                Err(e) => inner.fault(format!("fence event: {e}")),
            }
        }
        drop(keep);
        inner.pending_done(q, 1);
        true
    }
}
