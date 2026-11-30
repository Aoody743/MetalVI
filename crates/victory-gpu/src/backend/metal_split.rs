//! Frame split (plan v3 stage S3, item D): where a frame's wall time goes.
//! `VICTORY_METAL_FRAME_SPLIT=1` logs every frame longer than
//! `VICTORY_METAL_FRAME_SPLIT_MS` (default 1000) and a summary every 64
//! frames; `=all` logs every frame as well. Off (the default) every hook
//! here is one cached flag test.
//!
//! What is measured, between the ends of two presents (wall):
//! * **Buckets** (exclusive per thread: a scope's time minus the scopes
//!   nested in it): `record` (the title's list calls), `submit`
//!   (`ExecuteCommandLists`, queue `Signal`/`Wait`), `encode` (Metal
//!   encoding: `MetalBackend::run`, `run_batch`, timeline encode closures),
//!   `wait` (the timeline's drains, its submit backpressure), `gpu_wait`
//!   (the old path waiting for its command buffer), `residency`
//!   (`commit_residency`, wiring title memory), `compile` (making Metal
//!   pipelines), `texture` (texture checks, uploads), `remap` (page-mapping
//!   calls), `present` (the present itself). Summed over threads, by lane:
//!   title threads (`t_`) and the timeline's encoder and completion threads
//!   (`e_`).
//! * **backend**: the union over title threads of the time any of them is
//!   inside a scope. `game_cpu = wall - backend`: time no title thread was
//!   in this backend (the title's own work, or its waits on itself).
//! * **GPU**: every completed command buffer's `GPUStartTime..GPUEndTime`,
//!   old path and timeline (both queues): summed (`gpu_ms`) and as a union
//!   (`gpu_union_ms`; approximate when completions arrive out of order).
//! * **Timeline** (EXEC=1): its own encoding (`e_core_ms`: encoder time not
//!   in the owner's closures nor at the commit gate), blocked stretches by
//!   cause (`b_<cause>_ms`, `b_<cause>_n`), command buffers committed
//!   (`committed`, `cbs_per_frame`), segments per command buffer
//!   (`segs_per_cb`), waits put on the GPU (`gpu_waits`) and held on the CPU
//!   (`cpu_held`), command buffer cuts by why (`cut_<why>`).
//! * **Residency commits**: the three waits and the commit (`res_*`).
//!
//! The line formats are in `docs/switches.md` and parsed by
//! `metal-backend/tools/frame_split.py`.

use std::cell::{Cell, RefCell};
use std::fmt::Write as _;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

/// A bucket of wall time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum B {
    Record,
    Submit,
    Encode,
    Wait,
    GpuWait,
    Residency,
    Compile,
    Texture,
    Remap,
    Present,
}

pub(crate) const BUCKETS: usize = 10;
pub(crate) const NAMES: [&str; BUCKETS] =
    ["record", "submit", "encode", "wait", "gpu_wait", "residency", "compile", "texture", "remap", "present"];

/// Lanes: title threads, the timeline's threads, other threads of ours.
const LANES: usize = 3;
const TITLE: usize = 0;
const TIMELINE: usize = 1;

/// Timeline blocked causes (`victory_metal::exec::Blocked`, same order).
pub(crate) const CAUSES: [&str; 6] = ["inflight_cbs", "inflight_ns", "ring", "host_idle", "held", "commit_gate"];

/// Why timeline command buffers were cut (`victory_metal::exec::Cut`, same
/// order).
pub(crate) const CUTS: [&str; 9] = ["observe", "host", "gpu_wait", "held", "time", "groups", "segments", "drained", "ring"];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mode {
    Off,
    Stalls,
    All,
}

fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_METAL_FRAME_SPLIT").as_deref() {
        Ok("1") => Mode::Stalls,
        Ok("all") => Mode::All,
        _ => Mode::Off,
    })
}

/// Whether the frame split is on (`VICTORY_METAL_FRAME_SPLIT=1` or `all`).
pub(crate) fn on() -> bool {
    mode() != Mode::Off
}

fn stall_ns() -> u64 {
    static MS: OnceLock<u64> = OnceLock::new();
    *MS.get_or_init(|| std::env::var("VICTORY_METAL_FRAME_SPLIT_MS").ok().and_then(|v| v.parse().ok()).unwrap_or(1000))
        * 1_000_000
}

fn now_ns() -> u64 {
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    EPOCH.get_or_init(Instant::now).elapsed().as_nanos() as u64
}

/// Counters of one frame (taken and reset at each present).
pub(crate) struct Acc {
    ns: [[AtomicU64; BUCKETS]; LANES],
    /// Union over title threads of time inside a scope.
    union_ns: AtomicU64,
    active: AtomicU32,
    since: AtomicU64,
    gpu_ns: AtomicU64,
    gpu_union_ns: AtomicU64,
    gpu_until: AtomicU64,
    gpu_buffers: AtomicU64,
    /// Residency commits: mapping gate, IN_FLIGHT, timeline idle, commit,
    /// and how many.
    res: [AtomicU64; 5],
}

/// What [`Acc::take`] hands out.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Taken {
    pub(crate) ns: [[u64; BUCKETS]; LANES],
    pub(crate) union_ns: u64,
    pub(crate) gpu_ns: u64,
    pub(crate) gpu_union_ns: u64,
    pub(crate) gpu_buffers: u64,
    pub(crate) res: [u64; 5],
}

impl Acc {
    pub(crate) const fn new() -> Self {
        Self {
            ns: [const { [const { AtomicU64::new(0) }; BUCKETS] }; LANES],
            union_ns: AtomicU64::new(0),
            active: AtomicU32::new(0),
            since: AtomicU64::new(0),
            gpu_ns: AtomicU64::new(0),
            gpu_union_ns: AtomicU64::new(0),
            gpu_until: AtomicU64::new(0),
            gpu_buffers: AtomicU64::new(0),
            res: [const { AtomicU64::new(0) }; 5],
        }
    }

    fn add(&self, lane: usize, b: B, ns: u64) {
        self.ns[lane][b as usize].fetch_add(ns, Relaxed);
    }

    /// A title thread entered its outermost scope. (A race between the
    /// last leaver and a new first enterer can lose a sliver; diagnostics.)
    fn union_enter(&self, now: u64) {
        if self.active.fetch_add(1, Relaxed) == 0 {
            self.since.store(now, Relaxed);
        }
    }

    fn union_leave(&self, now: u64) {
        if self.active.fetch_sub(1, Relaxed) == 1 {
            self.union_ns.fetch_add(now.saturating_sub(self.since.load(Relaxed)), Relaxed);
        }
    }

    /// A command buffer's GPU interval (ns, GPU clock).
    pub(crate) fn gpu(&self, start: u64, end: u64) {
        self.gpu_buffers.fetch_add(1, Relaxed);
        if start == 0 || end <= start {
            return;
        }
        self.gpu_ns.fetch_add(end - start, Relaxed);
        let before = self.gpu_until.fetch_max(end, Relaxed);
        if end > before {
            self.gpu_union_ns.fetch_add(end - start.max(before), Relaxed);
        }
    }

    pub(crate) fn residency(&self, waits: [u64; 4]) {
        for (a, ns) in self.res.iter().zip(waits) {
            a.fetch_add(ns, Relaxed);
        }
        self.res[4].fetch_add(1, Relaxed);
    }

    /// The frame's counters; zeroed for the next. Title time inside a scope
    /// still open is split at `now`.
    pub(crate) fn take(&self, now: u64) -> Taken {
        let mut t = Taken::default();
        for (lane, out) in self.ns.iter().zip(&mut t.ns) {
            for (a, o) in lane.iter().zip(out.iter_mut()) {
                *o = a.swap(0, Relaxed);
            }
        }
        if self.active.load(Relaxed) > 0 {
            let since = self.since.swap(now, Relaxed);
            self.union_ns.fetch_add(now.saturating_sub(since), Relaxed);
        }
        t.union_ns = self.union_ns.swap(0, Relaxed);
        t.gpu_ns = self.gpu_ns.swap(0, Relaxed);
        t.gpu_union_ns = self.gpu_union_ns.swap(0, Relaxed);
        t.gpu_buffers = self.gpu_buffers.swap(0, Relaxed);
        for (a, o) in self.res.iter().zip(&mut t.res) {
            *o = a.swap(0, Relaxed);
        }
        t
    }
}

static ACC: Acc = Acc::new();

/// One open scope on a thread.
struct Open {
    bucket: B,
    start: u64,
    child: u64,
}

/// A thread's open scopes. Pure: the caller adds what it hands back.
#[derive(Default)]
struct Stack(Vec<Open>);

impl Stack {
    /// Opens a scope: its index, and whether it is the outermost.
    fn enter(&mut self, bucket: B, now: u64) -> (usize, bool) {
        self.0.push(Open { bucket, start: now, child: 0 });
        (self.0.len() - 1, self.0.len() == 1)
    }

    /// Closes scope `at` (and any opened after it and not closed: guards
    /// dropped out of order), giving each its exclusive time. Whether the
    /// stack is empty now; false if `at` was closed already.
    fn leave(&mut self, at: usize, now: u64, mut add: impl FnMut(B, u64)) -> bool {
        if at >= self.0.len() {
            return false;
        }
        while self.0.len() > at {
            let o = self.0.pop().expect("non-empty");
            let total = now.saturating_sub(o.start);
            add(o.bucket, total.saturating_sub(o.child));
            if let Some(parent) = self.0.last_mut() {
                parent.child += total;
            }
        }
        self.0.is_empty()
    }
}

thread_local! {
    static STACK: RefCell<Stack> = RefCell::new(Stack::default());
    static LANE: Cell<u8> = const { Cell::new(u8::MAX) };
}

fn lane_of(name: Option<&str>) -> usize {
    match name {
        None | Some("main") => TITLE,
        Some(n) if n == "metal-encoder" || n.starts_with("metal-completion") => TIMELINE,
        Some(_) => 2,
    }
}

fn lane() -> usize {
    LANE.with(|l| {
        if l.get() == u8::MAX {
            l.set(lane_of(std::thread::current().name()) as u8);
        }
        usize::from(l.get())
    })
}

/// Time in `bucket` until the guard drops (nothing when the split is off).
pub(crate) struct Scope(Option<usize>);

pub(crate) fn scope(bucket: B) -> Scope {
    if !on() {
        return Scope(None);
    }
    let now = now_ns();
    let (at, first) = STACK.with_borrow_mut(|s| s.enter(bucket, now));
    if first && lane() == TITLE {
        ACC.union_enter(now);
    }
    Scope(Some(at))
}

impl Drop for Scope {
    fn drop(&mut self) {
        let Some(at) = self.0 else { return };
        let now = now_ns();
        let lane = lane();
        let emptied = STACK.with_borrow_mut(|s| s.leave(at, now, |b, ns| ACC.add(lane, b, ns)));
        if emptied && lane == TITLE {
            ACC.union_leave(now);
        }
    }
}

/// A completed command buffer's GPU interval (old path or timeline).
pub(crate) fn gpu(start: u64, end: u64) {
    if on() {
        ACC.gpu(start, end);
    }
}

/// A residency commit's waits and commit (mapping gate, IN_FLIGHT,
/// timeline idle, `commit()`), ns.
pub(crate) fn residency(waits: [u64; 4]) {
    if on() {
        ACC.residency(waits);
    }
}

/// The timeline's counters at a present (cumulative; EXEC=1 only).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Timeline {
    pub(crate) encode_ns: u64,
    pub(crate) callback_ns: u64,
    pub(crate) commit_gate_ns: u64,
    pub(crate) host_ns: u64,
    pub(crate) blocked_ns: [u64; 6],
    pub(crate) blocked_n: [u64; 6],
    pub(crate) budget_stalls: u64,
    pub(crate) committed: [u64; 2],
    /// Segments in those command buffers.
    pub(crate) segments: u64,
    /// Command buffers cut, by why ([`CUTS`]).
    pub(crate) cuts: [u64; 9],
    /// Waits put on the GPU (fence and memory).
    pub(crate) gpu_waits: u64,
    /// Command buffers by measured GPU time (under 1, 4, 16, 64, 250 ms,
    /// over), and their estimates and measured times summed.
    pub(crate) cb_gpu_hist: [u64; 6],
    pub(crate) cb_est_ns: u64,
    pub(crate) cb_gpu_ns: u64,
    /// Segments held at a wait on the CPU (S3a: per frame in the line).
    pub(crate) cpu_held: u64,
    /// FIFO fronts held at waits at presents.
    pub(crate) fronts_held: u64,
    /// Segments a present's drain carried over to the next frame.
    pub(crate) carried_over: u64,
    /// Memory waits that counted as met without a comparison
    /// (`list::silent_passes`).
    pub(crate) silent_passes: u64,
}

impl Timeline {
    fn since(&self, before: &Self) -> Self {
        let d = |a: u64, b: u64| a.saturating_sub(b);
        Self {
            encode_ns: d(self.encode_ns, before.encode_ns),
            callback_ns: d(self.callback_ns, before.callback_ns),
            commit_gate_ns: d(self.commit_gate_ns, before.commit_gate_ns),
            host_ns: d(self.host_ns, before.host_ns),
            blocked_ns: std::array::from_fn(|i| d(self.blocked_ns[i], before.blocked_ns[i])),
            blocked_n: std::array::from_fn(|i| d(self.blocked_n[i], before.blocked_n[i])),
            budget_stalls: d(self.budget_stalls, before.budget_stalls),
            committed: std::array::from_fn(|i| d(self.committed[i], before.committed[i])),
            segments: d(self.segments, before.segments),
            cuts: std::array::from_fn(|i| d(self.cuts[i], before.cuts[i])),
            gpu_waits: d(self.gpu_waits, before.gpu_waits),
            cb_gpu_hist: std::array::from_fn(|i| d(self.cb_gpu_hist[i], before.cb_gpu_hist[i])),
            cb_est_ns: d(self.cb_est_ns, before.cb_est_ns),
            cb_gpu_ns: d(self.cb_gpu_ns, before.cb_gpu_ns),
            cpu_held: d(self.cpu_held, before.cpu_held),
            fronts_held: d(self.fronts_held, before.fronts_held),
            carried_over: d(self.carried_over, before.carried_over),
            silent_passes: d(self.silent_passes, before.silent_passes),
        }
    }
    fn add(&mut self, o: &Self) {
        self.encode_ns += o.encode_ns;
        self.callback_ns += o.callback_ns;
        self.commit_gate_ns += o.commit_gate_ns;
        self.host_ns += o.host_ns;
        for i in 0..6 {
            self.blocked_ns[i] += o.blocked_ns[i];
            self.blocked_n[i] += o.blocked_n[i];
        }
        self.budget_stalls += o.budget_stalls;
        self.committed[0] += o.committed[0];
        self.committed[1] += o.committed[1];
        self.segments += o.segments;
        for i in 0..9 {
            self.cuts[i] += o.cuts[i];
        }
        self.gpu_waits += o.gpu_waits;
        for (a, b) in self.cb_gpu_hist.iter_mut().zip(o.cb_gpu_hist) {
            *a += b;
        }
        self.cb_est_ns += o.cb_est_ns;
        self.cb_gpu_ns += o.cb_gpu_ns;
        self.cpu_held += o.cpu_held;
        self.fronts_held += o.fronts_held;
        self.carried_over += o.carried_over;
        self.silent_passes += o.silent_passes;
    }
    /// The timeline's own encoding: encoder time not in the owner's
    /// closures (counted in the `e_` buckets) nor at the commit gate.
    fn core_ns(&self) -> u64 {
        self.encode_ns.saturating_sub(self.callback_ns + self.commit_gate_ns)
    }
}

/// One frame (or a sum of frames).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Frame {
    pub(crate) frame: u64,
    pub(crate) frames: u64,
    pub(crate) wall_ns: u64,
    pub(crate) stalls: u64,
    pub(crate) t: Taken,
    pub(crate) tl: Timeline,
}

const MS: f64 = 1e6;

impl Frame {
    fn add(&mut self, o: &Frame) {
        self.frame = o.frame;
        self.frames += o.frames;
        self.wall_ns += o.wall_ns;
        self.stalls += o.stalls;
        for l in 0..LANES {
            for b in 0..BUCKETS {
                self.t.ns[l][b] += o.t.ns[l][b];
            }
        }
        self.t.union_ns += o.t.union_ns;
        self.t.gpu_ns += o.t.gpu_ns;
        self.t.gpu_union_ns += o.t.gpu_union_ns;
        self.t.gpu_buffers += o.t.gpu_buffers;
        for i in 0..5 {
            self.t.res[i] += o.t.res[i];
        }
        self.tl.add(&o.tl);
    }

    pub(crate) fn backend_ns(&self) -> u64 {
        self.t.union_ns.min(self.wall_ns)
    }

    pub(crate) fn game_cpu_ns(&self) -> u64 {
        self.wall_ns - self.backend_ns()
    }

    /// The largest share of the title's wall time: `game_cpu` or a title
    /// bucket.
    pub(crate) fn dominant(&self) -> &'static str {
        let mut best = ("game_cpu", self.game_cpu_ns());
        for (b, &ns) in self.t.ns[TITLE].iter().enumerate() {
            if ns > best.1 {
                best = (NAMES[b], ns);
            }
        }
        best.0
    }

    /// What the title most likely waited behind: the largest of the
    /// timeline lane's buckets, its own encoding, its blocked causes and
    /// the GPU's busy time ("-" if nothing).
    pub(crate) fn behind(&self) -> String {
        let mut best = (String::from("-"), 0u64);
        let mut consider = |name: String, ns: u64| {
            if ns > best.1 {
                best = (name, ns);
            }
        };
        for (b, &ns) in self.t.ns[TIMELINE].iter().enumerate() {
            consider(format!("e_{}", NAMES[b]), ns);
        }
        consider("e_core".into(), self.tl.core_ns());
        for (c, &ns) in self.tl.blocked_ns.iter().enumerate() {
            consider(format!("b_{}", CAUSES[c]), ns);
        }
        consider("gpu".into(), self.t.gpu_union_ns);
        best.0
    }

    /// The log line's fields (after "Metal: frame split <kind> ").
    pub(crate) fn fields(&self) -> String {
        let ms = |ns: u64| ns as f64 / MS;
        let mut s = String::new();
        let _ = write!(
            s,
            "frame={} frames={} wall_ms={:.1} game_cpu_ms={:.1} backend_ms={:.1} dominant={} behind={} stalls={}",
            self.frame,
            self.frames,
            ms(self.wall_ns),
            ms(self.game_cpu_ns()),
            ms(self.backend_ns()),
            self.dominant(),
            self.behind(),
            self.stalls
        );
        for (prefix, lane) in [("t", TITLE), ("e", TIMELINE)] {
            for (b, &ns) in self.t.ns[lane].iter().enumerate() {
                let _ = write!(s, " {prefix}_{}_ms={:.1}", NAMES[b], ms(ns));
            }
        }
        let _ = write!(s, " o_ms={:.1}", ms(self.t.ns[2].iter().sum()));
        let pct = if self.wall_ns == 0 { 0.0 } else { self.t.gpu_union_ns as f64 * 100.0 / self.wall_ns as f64 };
        let _ = write!(
            s,
            " gpu_ms={:.1} gpu_union_ms={:.1} gpu_pct={pct:.1} gpu_buffers={}",
            ms(self.t.gpu_ns),
            ms(self.t.gpu_union_ns),
            self.t.gpu_buffers
        );
        let tl = &self.tl;
        let _ = write!(
            s,
            " e_core_ms={:.1} e_host_ms={:.1} committed=[{},{}] cbs_per_frame={:.1} segs_per_cb={:.2} gpu_waits={} budget_stalls={} cpu_held={} fronts_held_at_present={} carried_over={} silent_passes={}",
            ms(tl.core_ns()),
            ms(tl.host_ns),
            tl.committed[0],
            tl.committed[1],
            (tl.committed[0] + tl.committed[1]) as f64 / self.frames.max(1) as f64,
            tl.segments as f64 / (tl.committed[0] + tl.committed[1]).max(1) as f64,
            tl.gpu_waits,
            tl.budget_stalls,
            tl.cpu_held,
            tl.fronts_held,
            tl.carried_over,
            tl.silent_passes
        );
        for (c, name) in CAUSES.iter().enumerate() {
            let _ = write!(s, " b_{name}_ms={:.1} b_{name}_n={}", ms(tl.blocked_ns[c]), tl.blocked_n[c]);
        }
        for (c, name) in CUTS.iter().enumerate() {
            let _ = write!(s, " cut_{name}={}", tl.cuts[c]);
        }
        let h = &tl.cb_gpu_hist;
        let _ = write!(
            s,
            " cb_gpu_lt1ms={} cb_gpu_lt4ms={} cb_gpu_lt16ms={} cb_gpu_lt64ms={} cb_gpu_lt250ms={} cb_gpu_ge250ms={} cb_est_over_gpu={:.2}",
            h[0], h[1], h[2], h[3], h[4], h[5],
            tl.cb_est_ns as f64 / tl.cb_gpu_ns.max(1) as f64
        );
        let r = &self.t.res;
        let _ = write!(
            s,
            " res_gate_ms={:.1} res_inflight_ms={:.1} res_timeline_ms={:.1} res_commit_ms={:.1} res_n={}",
            ms(r[0]),
            ms(r[1]),
            ms(r[2]),
            ms(r[3]),
            r[4]
        );
        s
    }
}

/// Between presents: when the last ended, the timeline's counters then,
/// and the sum since the last summary.
struct State {
    last_ns: u64,
    tl: Timeline,
    sum: Frame,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

/// A present ended (frame `frame`); `tl` the timeline's counters now, if it
/// runs. Logs per the mode.
pub(crate) fn frame(frame: u64, tl: Option<Timeline>) {
    if !on() {
        return;
    }
    let now = now_ns();
    let taken = ACC.take(now);
    let mut guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(st) = guard.as_mut() else {
        // The first present: the counters so far are start-up, not a frame.
        *guard = Some(State { last_ns: now, tl: tl.unwrap_or_default(), sum: Frame::default() });
        return;
    };
    let tl = tl.unwrap_or_default();
    let wall_ns = now.saturating_sub(st.last_ns);
    let stall = wall_ns > stall_ns();
    let f = Frame { frame, frames: 1, wall_ns, stalls: u64::from(stall), t: taken, tl: tl.since(&st.tl) };
    st.last_ns = now;
    st.tl = tl;
    st.sum.add(&f);
    let summary = (st.sum.frames >= 64).then(|| std::mem::take(&mut st.sum));
    drop(guard);
    if stall {
        tracing::info!("Metal: frame split stall {}", f.fields());
    } else if mode() == Mode::All {
        tracing::info!("Metal: frame split frame {}", f.fields());
    }
    if let Some(sum) = summary {
        tracing::info!("Metal: frame split summary {}", sum.fields());
        tracing::info!("Metal: frame split queues {}", queues_line());
    }
}

/// ExecuteCommandLists and fence calls by title queue (cumulative).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct QueueCount {
    pub(crate) queue: usize,
    pub(crate) kind: u32,
    /// The console description's engine or pipe, and queue on it.
    pub(crate) engine: Option<(u32, u32)>,
    pub(crate) executes: u64,
    pub(crate) lists: u64,
    pub(crate) ops: u64,
    pub(crate) signals: u64,
    pub(crate) waits: u64,
}

static QUEUES: Mutex<Vec<QueueCount>> = Mutex::new(Vec::new());

fn with_queue(queue: usize, kind: u32, f: impl FnOnce(&mut QueueCount)) {
    let mut all = QUEUES.lock().unwrap_or_else(|e| e.into_inner());
    let at = match all.iter().position(|q| q.queue == queue) {
        Some(at) => at,
        None => {
            all.push(QueueCount { queue, kind, ..Default::default() });
            all.len() - 1
        }
    };
    f(&mut all[at]);
}

/// A title queue was made with a console description.
pub(crate) fn queue_made(queue: usize, kind: u32, engine_or_pipe: u32, index: u32) {
    if on() {
        with_queue(queue, kind, |q| q.engine = Some((engine_or_pipe, index)));
    }
}

/// `ExecuteCommandLists` on `queue` (of D3D12 type `kind`): `lists` lists
/// holding `ops` Metal ops.
pub(crate) fn executed(queue: usize, kind: u32, lists: usize, ops: usize) {
    if on() {
        with_queue(queue, kind, |q| {
            q.executes += 1;
            q.lists += lists as u64;
            q.ops += ops as u64;
        });
    }
}

/// A queue `Signal` (`wait` false) or `Wait`.
pub(crate) fn fence_call(queue: usize, kind: u32, wait: bool) {
    if on() {
        with_queue(queue, kind, |q| if wait { q.waits += 1 } else { q.signals += 1 });
    }
}

fn format_queues(all: &[QueueCount], timeline_of: impl Fn(u32) -> usize) -> String {
    let mut s = String::new();
    for q in all {
        let engine = q.engine.map_or("-".into(), |(e, i)| format!("{e}/{i}"));
        let _ = write!(
            s,
            "{}q={:#x}:kind={}:eop={engine}:tl={}:exec={}:lists={}:ops={}:sig={}:wait={}",
            if s.is_empty() { "" } else { " " },
            q.queue,
            q.kind,
            timeline_of(q.kind),
            q.executes,
            q.lists,
            q.ops,
            q.signals,
            q.waits
        );
    }
    s
}

fn queues_line() -> String {
    let all = QUEUES.lock().unwrap_or_else(|e| e.into_inner()).clone();
    // The timeline queue each kind maps to (`metal_exec::queue_of`).
    format_queues(&all, |kind| usize::from(kind == 2))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nested_scopes_are_exclusive() {
        let mut s = Stack::default();
        let mut got = Vec::new();
        let (outer, first) = s.enter(B::Submit, 0);
        assert!(first);
        let (inner, first) = s.enter(B::Encode, 10);
        assert!(!first);
        let (deep, _) = s.enter(B::Residency, 12);
        assert!(!s.leave(deep, 15, |b, ns| got.push((b, ns))));
        assert!(!s.leave(inner, 30, |b, ns| got.push((b, ns))));
        assert!(s.leave(outer, 40, |b, ns| got.push((b, ns))));
        assert_eq!(got, vec![(B::Residency, 3), (B::Encode, 17), (B::Submit, 20)]);
        // Closing again does nothing.
        assert!(!s.leave(outer, 50, |_, _| panic!("closed twice")));
    }

    #[test]
    fn out_of_order_guards_close_what_they_enclose() {
        let mut s = Stack::default();
        let mut got = Vec::new();
        let (outer, _) = s.enter(B::Encode, 0);
        let (inner, _) = s.enter(B::Residency, 5);
        // The outer guard drops first: the inner scope ends with it.
        assert!(s.leave(outer, 9, |b, ns| got.push((b, ns))));
        assert!(!s.leave(inner, 20, |_, _| panic!("already closed")));
        assert_eq!(got, vec![(B::Residency, 4), (B::Encode, 5)]);
    }

    #[test]
    fn union_counts_overlap_once_and_splits_at_take() {
        let a = Acc::new();
        a.union_enter(100);
        a.union_enter(150); // a second thread
        a.union_leave(200);
        a.union_leave(300);
        a.union_enter(1000);
        let t = a.take(1100);
        assert_eq!(t.union_ns, 300);
        a.union_leave(1150);
        assert_eq!(a.take(2000).union_ns, 50);
    }

    #[test]
    fn gpu_union_merges_overlapping_intervals() {
        let a = Acc::new();
        a.gpu(100, 200);
        a.gpu(150, 250); // other queue, overlapping
        a.gpu(400, 500);
        a.gpu(420, 480); // inside the last
        a.gpu(0, 0); // unknown: counted as a buffer only
        let t = a.take(0);
        assert_eq!((t.gpu_ns, t.gpu_union_ns, t.gpu_buffers), (360, 250, 5));
        assert_eq!(a.take(0), Taken::default());
    }

    #[test]
    fn residency_waits_add_up() {
        let a = Acc::new();
        a.residency([1, 2, 3, 4]);
        a.residency([10, 0, 0, 40]);
        assert_eq!(a.take(0).res, [11, 2, 3, 44, 2]);
    }

    #[test]
    fn lanes_by_thread_name() {
        assert_eq!(lane_of(None), TITLE);
        assert_eq!(lane_of(Some("main")), TITLE);
        assert_eq!(lane_of(Some("metal-encoder")), TIMELINE);
        assert_eq!(lane_of(Some("metal-completion-1")), TIMELINE);
        assert_eq!(lane_of(Some("metal-hang-watch")), 2);
    }

    fn frame_with(wall_ms: u64, union_ms: u64, title: &[(B, u64)]) -> Frame {
        let mut f = Frame { frame: 7, frames: 1, wall_ns: wall_ms * 1_000_000, ..Default::default() };
        f.t.union_ns = union_ms * 1_000_000;
        for &(b, ms) in title {
            f.t.ns[TITLE][b as usize] = ms * 1_000_000;
        }
        f
    }

    #[test]
    fn game_cpu_and_dominant() {
        let f = frame_with(3000, 2500, &[(B::Wait, 2000), (B::Submit, 300), (B::Record, 200)]);
        assert_eq!(f.game_cpu_ns(), 500_000_000);
        assert_eq!(f.dominant(), "wait");
        let f = frame_with(3000, 100, &[(B::Record, 100)]);
        assert_eq!(f.dominant(), "game_cpu");
        // Union over wall (rounding at the edges) does not underflow.
        let f = frame_with(10, 12, &[]);
        assert_eq!((f.game_cpu_ns(), f.backend_ns()), (0, 10_000_000));
    }

    #[test]
    fn behind_picks_the_timeline_cause() {
        let mut f = frame_with(3000, 2900, &[(B::Wait, 2800)]);
        f.t.ns[TIMELINE][B::Encode as usize] = 900_000_000;
        f.t.gpu_union_ns = 400_000_000;
        f.tl.blocked_ns[0] = 1_200_000_000;
        assert_eq!(f.behind(), "b_inflight_cbs");
        f.tl.encode_ns = 2_000_000_000;
        assert_eq!(f.behind(), "e_core");
        assert_eq!(Frame::default().behind(), "-");
    }

    #[test]
    fn timeline_deltas_and_core() {
        let a = Timeline { encode_ns: 100, callback_ns: 30, commit_gate_ns: 10, blocked_ns: [5; 6], committed: [3, 1], ..Default::default() };
        let b = Timeline { encode_ns: 250, callback_ns: 80, commit_gate_ns: 10, blocked_ns: [9; 6], committed: [10, 1], ..Default::default() };
        let d = b.since(&a);
        assert_eq!((d.encode_ns, d.core_ns(), d.blocked_ns[3], d.committed), (150, 100, 4, [7, 0]));
        // A counter that went back (a new timeline) gives 0, not a wrap.
        assert_eq!(a.since(&b).encode_ns, 0);
    }

    #[test]
    fn fields_carry_every_bucket_and_sum() {
        let mut sum = Frame::default();
        let one = frame_with(1500, 1000, &[(B::Encode, 700), (B::Compile, 200)]);
        sum.add(&Frame { stalls: 1, ..one });
        sum.add(&one);
        let line = sum.fields();
        // `metal-backend/tools/test_frame_split.py` keeps this line as GOLDEN.
        println!("GOLDEN {line}");
        for want in [
            "frames=2 ",
            "wall_ms=3000.0 ",
            "game_cpu_ms=1000.0 ",
            "dominant=encode ",
            "t_encode_ms=1400.0 ",
            "t_compile_ms=400.0 ",
            "e_present_ms=0.0 ",
            "stalls=1 ",
            "b_commit_gate_ms=0.0 b_commit_gate_n=0 ",
            "cbs_per_frame=0.0 segs_per_cb=0.00 gpu_waits=0 ",
            "cut_observe=0 ",
            "cut_drained=0 ",
            "cb_gpu_ge250ms=0 cb_est_over_gpu=0.00",
            "res_n=0",
        ] {
            assert!(line.contains(want), "{want} not in {line}");
        }
        // Every key=value parses (the parser's contract).
        for kv in line.split(' ') {
            let (k, v) = kv.split_once('=').unwrap_or_else(|| panic!("{kv}"));
            assert!(!k.is_empty() && !v.is_empty(), "{kv}");
        }
    }

    #[test]
    fn queue_line_names_each_queue() {
        let all = vec![
            QueueCount { queue: 0x10, kind: 0, executes: 5, lists: 9, ops: 100, signals: 5, ..Default::default() },
            QueueCount { queue: 0x20, kind: 2, engine: Some((1, 0)), executes: 2, waits: 1, ..Default::default() },
        ];
        assert_eq!(
            format_queues(&all, |k| usize::from(k == 2)),
            "q=0x10:kind=0:eop=-:tl=0:exec=5:lists=9:ops=100:sig=5:wait=0 q=0x20:kind=2:eop=1/0:tl=1:exec=2:lists=0:ops=0:sig=0:wait=1"
        );
    }
}
