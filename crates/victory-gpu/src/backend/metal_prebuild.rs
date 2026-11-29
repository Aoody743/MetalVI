//! Metal pipelines made ahead of their first use (`VICTORY_METAL_PREBUILD_THREADS`).
//!
//! A title pipeline's Metal pipeline used to be made on the recording thread
//! when its first draw or dispatch was recorded: about 1,600 of them on
//! entering 3D (M1: 5.5 s of the title thread). Its host pipeline is made
//! earlier, by the pipeline workers (`pipeline::make`), often during
//! loading; from then on everything the Metal pipeline is made from is
//! known. So when a host pipeline is made, the Metal pipeline its first use
//! would make (compute; graphics, with rectangle emulation when the
//! pipeline's topology type is the console's rectangles) is queued here and
//! made by a few workers of its own.
//!
//! The caches ([`Cache`]) keep one [`Slot`] per key: queued, being made, or
//! made (`None`: refused, not asked again). A first use that finds:
//! - nothing, or a queued slot: makes it on its own thread, as before (a
//!   worker that reaches the queued slot later skips it);
//! - a slot being made: waits for that (no lock held while anything is
//!   made, so no deadlock; past a long bound it makes its own);
//! - a made slot: takes it.
//!
//! The same function makes a pipeline wherever it is made, so a prebuilt
//! pipeline is the pipeline its first use would have made; failures are
//! logged and cached as before; frame packages see every pipeline (their
//! sources are kept when it is made, by the pipeline object).
//!
//! `VICTORY_METAL_PREBUILD_THREADS`: workers (default min(4, half the logical
//! processors), at least 1); `0` turns prebuilding off (every pipeline made
//! at its first use, as before).

use std::collections::{HashMap, VecDeque};
use std::hash::Hash;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

/// Workers asked for (0: off).
pub(crate) fn threads() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        let default = std::thread::available_parallelism().map_or(1, |n| (n.get() / 2).clamp(1, 4));
        let n = std::env::var("VICTORY_METAL_PREBUILD_THREADS").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(default).min(16);
        tracing::info!(threads = n, "Metal pipeline prebuild workers (VICTORY_METAL_PREBUILD_THREADS)");
        n
    })
}

/// Whether pipelines are prebuilt.
pub(crate) fn enabled() -> bool {
    #[cfg(test)]
    if TEST_OFF.get() {
        return false;
    }
    threads() > 0
}

#[cfg(test)]
thread_local! {
    /// A test's `VICTORY_METAL_PREBUILD_THREADS=0`, for its thread only.
    pub(crate) static TEST_OFF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// What a first use waits for a pipeline being made before making its own.
fn wait_bound() -> Duration {
    static MS: OnceLock<u64> = OnceLock::new();
    Duration::from_millis(*MS.get_or_init(|| {
        std::env::var("VICTORY_METAL_PREBUILD_WAIT_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(20_000)
    }))
}

enum State<T> {
    /// Offered to the workers, not begun.
    Queued,
    /// Being made (by a worker or a first use).
    Building,
    Done(Option<Arc<T>>),
}

/// One pipeline of a [`Cache`].
pub(crate) struct Slot<T> {
    state: Mutex<State<T>>,
    ready: Condvar,
    /// Made by a prebuild worker.
    prebuilt: AtomicBool,
    /// Offered to the workers (else made at a first use).
    offered: bool,
    /// Asked for by a draw or dispatch.
    used: AtomicBool,
}

impl<T> Slot<T> {
    fn new(state: State<T>, offered: bool) -> Self {
        Slot { state: Mutex::new(state), ready: Condvar::new(), prebuilt: AtomicBool::new(false), offered, used: AtomicBool::new(false) }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, State<T>> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Records what was made; the first result stands (a first use that
    /// stopped waiting may make one too). Returns the result kept.
    fn finish(&self, made: Option<Arc<T>>, prebuilt: bool) -> Option<Arc<T>> {
        let mut s = self.lock();
        if let State::Done(kept) = &*s {
            return kept.clone();
        }
        if prebuilt {
            self.prebuilt.store(true, Relaxed);
        }
        *s = State::Done(made.clone());
        drop(s);
        self.ready.notify_all();
        made
    }
}

/// How a first use (or a later one) found its pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Found {
    /// Made before (by a worker or an earlier use).
    Ready,
    /// Waited for a worker that was making it.
    Waited,
    /// Queued and not begun: made here, the worker skips it.
    BeforeReady,
    /// Never offered: made here, as before.
    Fresh,
}

/// Metal pipelines by key, each made once ([`Slot`]).
pub(crate) struct Cache<K, T> {
    map: Mutex<HashMap<K, Arc<Slot<T>>>>,
}

impl<K: Hash + Eq + Copy, T> Default for Cache<K, T> {
    fn default() -> Self {
        Cache { map: Mutex::new(HashMap::new()) }
    }
}

impl<K: Hash + Eq + Copy, T: Send + Sync + 'static> Cache<K, T> {
    fn map(&self) -> std::sync::MutexGuard<'_, HashMap<K, Arc<Slot<T>>>> {
        self.map.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The pipeline of `key`, made by `build` here if no one has made or is
    /// making it (`None`: refused, kept). No lock is held while `build` runs.
    pub(crate) fn get_or_build(&self, key: K, build: impl FnOnce() -> Option<Arc<T>>) -> (Option<Arc<T>>, Found) {
        let slot = {
            let mut map = self.map();
            match map.get(&key) {
                Some(s) => s.clone(),
                None => {
                    let s = Arc::new(Slot::new(State::Building, false));
                    map.insert(key, s.clone());
                    drop(map);
                    s.used.store(true, Relaxed);
                    return (self.build_here(&s, build), Found::Fresh);
                }
            }
        };
        let first = !slot.used.swap(true, Relaxed);
        let mut s = slot.lock();
        match &*s {
            State::Done(made) => {
                let made = made.clone();
                drop(s);
                if first && slot.prebuilt.load(Relaxed) {
                    STATS.used.fetch_add(1, Relaxed);
                }
                (made, Found::Ready)
            }
            State::Queued => {
                *s = State::Building;
                drop(s);
                STATS.before_ready.fetch_add(1, Relaxed);
                (self.build_here(&slot, build), Found::BeforeReady)
            }
            State::Building => {
                let started = Instant::now();
                let bound = wait_bound();
                loop {
                    let waited = started.elapsed();
                    if waited >= bound {
                        drop(s);
                        static SEEN: AtomicU64 = AtomicU64::new(0);
                        if SEEN.fetch_add(1, Relaxed) < 8 {
                            tracing::warn!(waited_ms = waited.as_millis() as u64, "Metal pipeline prebuild: waited past the bound for a pipeline being made; making it here");
                        }
                        STATS.wait_timeouts.fetch_add(1, Relaxed);
                        let made = self.build_here(&slot, build);
                        note_wait(started.elapsed(), first && slot.prebuilt.load(Relaxed));
                        return (made, Found::Waited);
                    }
                    s = slot.ready.wait_timeout(s, bound - waited).unwrap_or_else(|e| e.into_inner()).0;
                    match &*s {
                        State::Done(made) => {
                            let made = made.clone();
                            drop(s);
                            note_wait(started.elapsed(), first && slot.prebuilt.load(Relaxed));
                            return (made, Found::Waited);
                        }
                        // The worker gave it up (its job panicked): made here.
                        State::Queued => {
                            *s = State::Building;
                            drop(s);
                            let made = self.build_here(&slot, build);
                            note_wait(started.elapsed(), false);
                            return (made, Found::Waited);
                        }
                        State::Building => {}
                    }
                }
            }
        }
    }

    fn build_here(&self, slot: &Slot<T>, build: impl FnOnce() -> Option<Arc<T>>) -> Option<Arc<T>> {
        let started = Instant::now();
        let made = run_build(slot, build);
        if enabled() {
            STATS.title_builds.fetch_add(1, Relaxed);
            STATS.title_ns.fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
        }
        slot.finish(made, false)
    }

    /// Whether `key` was offered to the workers.
    pub(crate) fn offered(&self, key: &K) -> bool {
        self.map().get(key).is_some_and(|s| s.offered)
    }

    /// Queues `build` for `key` on the workers, unless `key` is known
    /// already or `alive` (asked under the cache's lock) says its owner is
    /// gone. Whether it was queued.
    pub(crate) fn offer(&self, key: K, alive: impl FnOnce() -> bool, build: impl FnOnce() -> Option<Arc<T>> + Send + 'static) -> bool {
        if !enabled() {
            return false;
        }
        let slot = {
            let mut map = self.map();
            if map.contains_key(&key) || !alive() {
                return false;
            }
            let s = Arc::new(Slot::new(State::Queued, true));
            map.insert(key, s.clone());
            s
        };
        STATS.offered.fetch_add(1, Relaxed);
        push(Box::new(move || {
            {
                let mut s = slot.lock();
                if !matches!(*s, State::Queued) {
                    drop(s);
                    STATS.skipped.fetch_add(1, Relaxed);
                    return;
                }
                *s = State::Building;
            }
            let started = Instant::now();
            let made = run_build(&slot, build);
            STATS.prebuild_ns.fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
            if made.is_none() {
                STATS.failed.fetch_add(1, Relaxed);
            }
            slot.finish(made, true);
            let n = STATS.prebuilt.fetch_add(1, Relaxed) + 1;
            if n.is_multiple_of(256) {
                tracing::info!(stats = %summary(), "Metal pipeline prebuild");
            }
        }));
        true
    }

    /// Forgets `keys` (their owner was released: a key may name another
    /// pipeline next). Pipelines in use stay alive with their users.
    pub(crate) fn forget(&self, keys: &[K]) {
        let mut map = self.map();
        for k in keys {
            map.remove(k);
        }
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.map().len()
    }
}

/// Runs `build` for `slot`, which this thread set to being made. If `build`
/// panics the slot goes back to queued and its waiters wake: one makes it.
fn run_build<T>(slot: &Slot<T>, build: impl FnOnce() -> Option<Arc<T>>) -> Option<Arc<T>> {
    struct GiveBack<'a, T>(&'a Slot<T>, bool);
    impl<T> Drop for GiveBack<'_, T> {
        fn drop(&mut self) {
            if !self.1 {
                let mut s = self.0.lock();
                if matches!(*s, State::Building) {
                    *s = State::Queued;
                }
                drop(s);
                self.0.ready.notify_all();
            }
        }
    }
    let mut give_back = GiveBack(slot, false);
    let made = build();
    give_back.1 = true;
    made
}

fn note_wait(waited: Duration, first_prebuilt_use: bool) {
    STATS.waited.fetch_add(1, Relaxed);
    STATS.waited_ns.fetch_add(waited.as_nanos() as u64, Relaxed);
    if first_prebuilt_use {
        STATS.used.fetch_add(1, Relaxed);
    }
}

#[derive(Default)]
struct Stats {
    offered: AtomicU64,
    prebuilt: AtomicU64,
    failed: AtomicU64,
    /// Prebuilt ones asked for at least once.
    used: AtomicU64,
    /// Queued ones a first use made itself.
    before_ready: AtomicU64,
    /// Offered ones a worker reached after a first use had made them.
    skipped: AtomicU64,
    waited: AtomicU64,
    waited_ns: AtomicU64,
    wait_timeouts: AtomicU64,
    /// The other variant was offered, this one was not (graphics).
    mispredicted: AtomicU64,
    prebuild_ns: AtomicU64,
    /// Made at a first use (while prebuilding is on).
    title_builds: AtomicU64,
    title_ns: AtomicU64,
}

static STATS: Stats = Stats {
    offered: AtomicU64::new(0),
    prebuilt: AtomicU64::new(0),
    failed: AtomicU64::new(0),
    used: AtomicU64::new(0),
    before_ready: AtomicU64::new(0),
    skipped: AtomicU64::new(0),
    waited: AtomicU64::new(0),
    waited_ns: AtomicU64::new(0),
    wait_timeouts: AtomicU64::new(0),
    mispredicted: AtomicU64::new(0),
    prebuild_ns: AtomicU64::new(0),
    title_builds: AtomicU64::new(0),
    title_ns: AtomicU64::new(0),
};

/// A first use made the variant that was not offered.
pub(crate) fn note_mispredicted() {
    STATS.mispredicted.fetch_add(1, Relaxed);
}

/// The counters in one line (also in the compile-time line).
pub(crate) fn summary() -> String {
    let l = |a: &AtomicU64| a.load(Relaxed);
    let prebuilt = l(&STATS.prebuilt);
    let used = l(&STATS.used);
    format!(
        "offered={} prebuilt={prebuilt} failed={} used={used} unused_so_far={} used_before_ready={} skipped={} waited={}/{}ms wait_timeouts={} mispredicted={} prebuild_ms={} title_builds={}/{}ms queue={} active={}",
        l(&STATS.offered),
        l(&STATS.failed),
        prebuilt.saturating_sub(used),
        l(&STATS.before_ready),
        l(&STATS.skipped),
        l(&STATS.waited),
        l(&STATS.waited_ns) / 1_000_000,
        l(&STATS.wait_timeouts),
        l(&STATS.mispredicted),
        l(&STATS.prebuild_ns) / 1_000_000,
        l(&STATS.title_builds),
        l(&STATS.title_ns) / 1_000_000,
        QUEUE.0.lock().unwrap_or_else(|e| e.into_inner()).len(),
        ACTIVE.load(Relaxed),
    )
}

type Job = Box<dyn FnOnce() + Send>;

/// The jobs, first offered first made, and their signal.
static QUEUE: (Mutex<VecDeque<Job>>, Condvar) = (Mutex::new(VecDeque::new()), Condvar::new());

/// Jobs a worker has taken and not finished.
static ACTIVE: AtomicU64 = AtomicU64::new(0);

fn push(job: Job) {
    start_workers();
    QUEUE.0.lock().unwrap_or_else(|e| e.into_inner()).push_back(job);
    QUEUE.1.notify_one();
}

fn start_workers() {
    static STARTED: OnceLock<()> = OnceLock::new();
    STARTED.get_or_init(|| {
        for i in 0..threads() {
            let spawned = std::thread::Builder::new().name(format!("metal-prebuild-{i}")).spawn(|| {
                // Below the title's own threads, as the host pipeline workers.
                // SAFETY: a plain call on our own thread.
                unsafe {
                    use windows::Win32::System::Threading::*;
                    let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
                }
                loop {
                    let job = {
                        let mut q = QUEUE.0.lock().unwrap_or_else(|e| e.into_inner());
                        loop {
                            if let Some(job) = q.pop_front() {
                                ACTIVE.fetch_add(1, Relaxed);
                                break job;
                            }
                            q = QUEUE.1.wait(q).unwrap_or_else(|e| e.into_inner());
                        }
                    };
                    {
                        let _pool = victory_metal::Pool::new();
                        // A panic in one job must not end the worker (its
                        // slot is given back to the first use).
                        if std::panic::catch_unwind(std::panic::AssertUnwindSafe(job)).is_err() {
                            tracing::error!("Metal pipeline prebuild: a job panicked");
                        }
                    }
                    ACTIVE.fetch_sub(1, Relaxed);
                }
            });
            if let Err(e) = spawned {
                tracing::warn!(error = %e, "no Metal pipeline prebuild worker");
            }
        }
    });
}

/// Waits until the queue is empty and every worker is idle, or `limit`
/// passed (tests). Whether it drained.
#[cfg(test)]
pub(crate) fn drain(limit: Duration) -> bool {
    let started = Instant::now();
    while started.elapsed() < limit {
        // Popped jobs are counted under the queue's lock.
        let q = QUEUE.0.lock().unwrap_or_else(|e| e.into_inner());
        if q.is_empty() && ACTIVE.load(Relaxed) == 0 {
            return true;
        }
        drop(q);
        std::thread::sleep(Duration::from_millis(5));
    }
    false
}
