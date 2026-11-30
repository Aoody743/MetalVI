//! Synthetic tests of the execution model. Every GPU workload is a
//! fixed-trip-count kernel; the spin kernel is calibrated upward in steps
//! from a tiny size, each step checked before the next, and never targets
//! more than about 1 ms per dispatch.

use super::*;
use crate::{Buffer, ComputePipeline};
use std::sync::atomic::AtomicU64;

const WORDS: usize = 4096;

const KERNELS: &str = "#include <metal_stdlib>
using namespace metal;
struct Args { uint dst; uint src; uint add; uint pad; };
kernel void add(device uint *b [[buffer(0)]], constant Args &a [[buffer(1)]]) { b[a.dst] = b[a.src] + a.add; }
kernel void ring_add(device uint *b [[buffer(0)]], device const Args &a [[buffer(2)]]) { b[a.dst] = b[a.src] + a.add; }
";

fn spin_source(iterations: u32) -> String {
    format!(
        "#include <metal_stdlib>
using namespace metal;
struct Args {{ uint dst; uint src; uint add; uint pad; }};
kernel void spin(device uint *o [[buffer(0)]], constant Args &a [[buffer(1)]], uint g [[thread_position_in_grid]]) {{
  uint v = a.src + g;
  for (uint i = 0; i < {iterations}u; ++i) {{ v = v * a.add + 1013904223u; }}
  o[a.dst + g] = v;
}}"
    )
}

fn lcg(seed: u32, mul: u32, iterations: u32) -> u32 {
    let mut v = seed;
    for _ in 0..iterations {
        v = v.wrapping_mul(mul).wrapping_add(1013904223);
    }
    v
}

const MUL: u32 = 1664525;
const SPIN_THREADS: u64 = 32;
/// Where calibration dispatches write (out of every test's way).
const CALIBRATION: u32 = 2048;

struct Gpu {
    device: Device,
    add: ComputePipeline,
    ring_add: ComputePipeline,
    buf: Buffer,
    cpu: *mut u32,
}

unsafe impl Send for Gpu {}
unsafe impl Sync for Gpu {}

fn args(dst: u32, src: u32, add: u32) -> Vec<u8> {
    [dst, src, add, 0].iter().flat_map(|v| v.to_le_bytes()).collect()
}

impl Gpu {
    fn new() -> Self {
        let device = Device::first().unwrap();
        let lib = device.library_msl(KERNELS).unwrap();
        let add = device.compute_pipeline_from_library(&lib, "add").unwrap();
        let ring_add = device.compute_pipeline_from_library(&lib, "ring_add").unwrap();
        let (buf, cpu) = device.shared_buffer_untracked_mapped(&vec![0u8; WORDS * 4]).unwrap();
        Self { device, add, ring_add, buf, cpu: cpu.cast() }
    }
    fn get(&self, i: usize) -> u32 {
        assert!(i < WORDS);
        // SAFETY: inside the buffer; read after the GPU work completed.
        unsafe { self.cpu.add(i).read_volatile() }
    }
    fn set(&self, i: usize, v: u32) {
        assert!(i < WORDS);
        // SAFETY: inside the buffer; no GPU work in flight.
        unsafe { self.cpu.add(i).write_volatile(v) }
    }
    fn words(&self, n: usize) -> Vec<u32> {
        (0..n).map(|i| self.get(i)).collect()
    }
    fn range(&self, i: u32) -> Range {
        Range::of(&self.buf, u64::from(i) * 4, 4)
    }
    /// `b[dst] = b[src] + add`, one thread.
    fn add(&self, dst: u32, src: u32, add: u32) -> ComputeItem {
        ComputeItem::Dispatch(Dispatch {
            pipeline: self.add.clone(),
            threads_per_group: [1; 3],
            groups: [1; 3],
            buffers: vec![(self.buf.clone(), 0, 0)],
            bytes: Some((args(dst, src, add), 1)),
            ring: None,
            patches: vec![],
            reads: vec![self.range(src)],
            writes: vec![self.range(dst)],
        })
    }
    /// The same with its arguments in the ring.
    fn ring_add(&self, dst: u32, src: u32, add: u32) -> ComputeItem {
        ComputeItem::Dispatch(Dispatch {
            pipeline: self.ring_add.clone(),
            threads_per_group: [1; 3],
            groups: [1; 3],
            buffers: vec![(self.buf.clone(), 0, 0)],
            bytes: None,
            ring: Some((args(dst, src, add), 2)),
            patches: vec![],
            reads: vec![self.range(src)],
            writes: vec![self.range(dst)],
        })
    }
    fn timeline(&self, cfg: Config) -> Timeline {
        Timeline::new(self.device.clone(), cfg, Hooks::default()).unwrap()
    }
}

/// A spin kernel whose one-group dispatch takes about the target (at most
/// ~1 ms), calibrated upward from 4096 iterations with a check at each step.
struct Spin {
    pso: ComputePipeline,
    iterations: u32,
    ns: u64,
}

impl Gpu {
    fn spin_once(&self, pso: &ComputePipeline) -> u64 {
        let queue = self.device.new_queue(1).unwrap();
        let cb = queue.command_buffer().unwrap();
        let a = args(CALIBRATION, 7, MUL);
        cb.compute(&[
            crate::Compute::Pipeline { pipeline: pso, threads_per_group: [SPIN_THREADS, 1, 1] },
            crate::Compute::Buffer { buffer: &self.buf, offset: 0, index: 0 },
            crate::Compute::Bytes { bytes: &a, index: 1 },
            crate::Compute::Dispatch { groups: [1, 1, 1] },
        ])
        .unwrap();
        cb.commit();
        cb.wait().unwrap();
        cb.gpu_time_ns()
    }

    fn spin(&self, target_ns: u64) -> Spin {
        assert!(target_ns <= 1_000_000, "spin dispatches stay at or under 1 ms");
        let mut iterations = 4096u32;
        loop {
            let pso = self.device.compute_pipeline_msl(&spin_source(iterations), "spin").unwrap();
            self.spin_once(&pso); // compile/warm
            let ns = self.spin_once(&pso);
            assert!(ns < 20_000_000, "calibration step of {iterations} iterations took {ns} ns");
            assert_eq!(self.get(CALIBRATION as usize + 1), lcg(8, MUL, iterations), "spin output");
            // Next step at most 4x, and only while predicted under the target.
            if ns * 4 > target_ns || iterations >= 1 << 22 {
                // Scale to the target from the measured point (at most 4x).
                let scale = (target_ns as f64 / ns.max(1) as f64).clamp(0.25, 4.0);
                let final_iterations = ((f64::from(iterations) * scale) as u32).max(1024);
                let pso = self.device.compute_pipeline_msl(&spin_source(final_iterations), "spin").unwrap();
                self.spin_once(&pso);
                let ns = self.spin_once(&pso);
                assert!(ns < 5_000_000, "final spin of {final_iterations} iterations took {ns} ns");
                println!("spin: {final_iterations} iterations ≈ {ns} ns per one-group dispatch");
                return Spin { pso, iterations: final_iterations, ns };
            }
            iterations *= 4;
        }
    }

    fn spin_item(&self, s: &Spin, dst: u32, seed: u32) -> ComputeItem {
        ComputeItem::Dispatch(Dispatch {
            pipeline: s.pso.clone(),
            threads_per_group: [SPIN_THREADS, 1, 1],
            groups: [1; 3],
            buffers: vec![(self.buf.clone(), 0, 0)],
            bytes: Some((args(dst, seed, MUL), 1)),
            ring: None,
            patches: vec![],
            reads: vec![],
            writes: vec![Range::of(&self.buf, u64::from(dst) * 4, SPIN_THREADS * 4)],
        })
    }
}

type Log = Arc<Mutex<Vec<(usize, u32)>>>;

fn logger(log: &Log, queue: usize, id: u32) -> impl FnOnce() + Send + 'static {
    let log = log.clone();
    move || lock(&log).push((queue, id))
}

fn cfg(sync: bool) -> Config {
    Config { sync, ..Config::default() }
}

const F0: FenceId = 0xf0;
const F1: FenceId = 0xf1;
const SECOND: Duration = Duration::from_secs(5);

fn fence_order(sync: bool) {
    let _pool = Pool::new();
    let g = Gpu::new();
    g.set(0, 1);
    let log: Log = Default::default();
    let t = g.timeline(cfg(sync));
    // The graphics queue is given its wait before the compute queue has
    // been given the signal: it must hold, then run after.
    t.submit(0, vec![Segment::new("consumer", Work::Compute(vec![g.add(2, 1, 10)])).wait_fence(F1, 1).write(None, logger(&log, 0, 2))]).unwrap();
    t.submit(1, vec![Segment::new("producer", Work::Compute(vec![g.add(1, 0, 1)])).signal(F1, 1).write(None, logger(&log, 1, 1))]).unwrap();
    assert!(t.drain(SECOND).unwrap(), "everything ran");
    assert_eq!(g.get(2), 12);
    assert_eq!(*lock(&log), [(1, 1), (0, 2)]);
    assert_eq!(t.fence_value(F1), 1);
    let s = t.stats();
    assert_eq!(s.cpu_held, 1, "{s:?}");
    assert_eq!(s.committed, [1, 1]);
    assert!(t.stopped().is_none());
}

#[test]
#[ignore = "requires Metal"]
fn two_queues_fence_order_async() {
    fence_order(false);
}

#[test]
#[ignore = "requires Metal"]
fn two_queues_fence_order_sync() {
    fence_order(true);
}

#[test]
#[ignore = "requires Metal"]
fn held_queue_at_pending_limit_does_not_block_producer_queue() {
    let _pool = Pool::new();
    let g = Gpu::new();
    let t = g.timeline(Config { max_pending: 1, ..cfg(false) });
    let memory = Arc::new(AtomicU64::new(0));
    let read = memory.clone();
    let mut consumer = Segment::new("consumer", Work::Compute(vec![g.add(1, 0, 1)]))
        .wait_tag(0x7a9, 1, true, Arc::new(move || read.load(Ordering::Acquire) >= 1));
    consumer.source_queue = Some(0x101);
    // Behind the consumer in its own title queue's FIFO: it cannot run.
    let mut tail = Segment::new("tail", Work::None).write(Some((0x7a9, 1)), || {});
    tail.source_queue = Some(0x101);
    t.submit(1, vec![consumer, tail]).unwrap();
    assert!(!t.drain(SECOND).unwrap(), "consumer occupies the pending limit");
    let report = t.report(SECOND);
    assert!(report.contains("source_queue=0x101 ") && report.contains("pending_tag_writes=[ q1:1=1@0x101]"), "{report}");
    assert!(report.contains("met=false"), "{report}");

    let submitted = std::thread::scope(|scope| {
        let t = &t;
        let (tx, rx) = mpsc::channel();
        scope.spawn(move || {
            let producer = Segment::new("producer", Work::None)
                .write(Some((0x7a9, 1)), move || memory.store(1, Ordering::Release));
            let _ = tx.send(t.submit(0, vec![producer]));
        });
        let submitted = rx.recv_timeout(SECOND);
        if submitted.is_err() {
            t.stop("producer blocked behind consumer");
        }
        submitted
    });
    submitted.expect("producer has its own pending budget").unwrap();
    assert!(t.drain(SECOND).unwrap());
    assert_eq!(g.get(1), 1);
    assert!(t.stopped().is_none());
}

/// RT-3 at frame 1026: one title thread submits a compute part held at a
/// memory value, more compute work past the pending limit, and only then
/// the graphics work that writes the value. The compute queue is held at
/// a wait on the CPU, so the submitter is not made to wait at its limit
/// (it would wait for itself). Past the hard budget over all queues the
/// timeline stops with a classified reason; the submitter never blocks.
#[test]
#[ignore = "requires Metal"]
fn submitter_is_not_blocked_by_a_queue_held_at_a_wait() {
    let _pool = Pool::new();
    let g = Gpu::new();
    let t = g.timeline(Config { max_pending: 4, ..cfg(false) });
    let memory = Arc::new(AtomicU64::new(0));
    let read = memory.clone();
    let done = std::thread::scope(|scope| {
        let t = &t;
        let (tx, rx) = mpsc::channel();
        scope.spawn(move || {
            let held = Segment::new("held", Work::None)
                .wait_tag(0x7a9, 1, true, Arc::new(move || read.load(Ordering::Acquire) >= 1));
            t.submit(1, vec![held]).unwrap();
            // Past the limit (4), within the hard cap (64), in submissions
            // of 3 as the title's are: each waits until the queue is seen
            // held, then goes in.
            for _ in 0..10 {
                t.submit(1, (0..3).map(|_| Segment::new("more", Work::None)).collect()).unwrap();
            }
            let writer = Segment::new("writer", Work::None).write(Some((0x7a9, 1)), move || memory.store(1, Ordering::Release));
            let _ = tx.send(t.submit(0, vec![writer]));
        });
        let done = rx.recv_timeout(SECOND);
        if done.is_err() {
            t.stop("the submitter waited for a queue held at a wait");
        }
        done
    });
    done.expect("the writer's submission was reached").unwrap();
    assert!(t.drain(SECOND).unwrap(), "the writer released the held queue");
    assert!(t.stopped().is_none());

    // The hard budget over all queues: a classified stop, not a block.
    let t = g.timeline(Config { max_pending: 1, max_pending_total: 8, ..cfg(false) });
    t.submit(1, vec![Segment::new("held", Work::None).wait_tag(0x7aa, 1, true, Arc::new(|| false))]).unwrap();
    let start = Instant::now();
    while !t.report(SECOND).contains("admission_held=true") && start.elapsed() < SECOND {
        std::thread::sleep(Duration::from_millis(1));
    }
    t.submit(1, (0..6).map(|_| Segment::new("more", Work::None)).collect()).unwrap();
    let refused = std::thread::scope(|scope| {
        let t = &t;
        let (tx, rx) = mpsc::channel();
        scope.spawn(move || {
            let _ = tx.send(t.submit(1, (0..2).map(|_| Segment::new("past the budget", Work::None)).collect()));
        });
        let answer = rx.recv_timeout(SECOND);
        if answer.is_err() {
            t.stop("the submitter blocked at the budget");
        }
        answer
    });
    assert!(refused.expect("past the budget the submitter is answered, not blocked").is_err());
    let reason = stop_reason(&t, SECOND);
    assert!(reason.contains("admission budget") && reason.contains("held-wait ledger"), "{reason}");
}

/// A held queue at its pending limit does not block other submitters: not
/// to another queue, and not to another title queue sharing its timeline
/// queue, whose work runs past the held FIFO.
#[test]
#[ignore = "requires Metal"]
fn held_queue_at_its_limit_does_not_block_other_submitters() {
    let _pool = Pool::new();
    let g = Gpu::new();
    g.set(0, 4);
    let t = g.timeline(Config { max_pending: 2, ..cfg(false) });
    let mut held = Segment::new("held", Work::None).wait_tag(0x7ab, 1, true, Arc::new(|| false));
    held.source_queue = Some(0xa);
    let behind: Vec<Segment> = (0..4)
        .map(|_| {
            let mut s = Segment::new("behind", Work::None);
            s.source_queue = Some(0xa);
            s
        })
        .collect();
    t.submit(1, vec![held]).unwrap();
    let start = Instant::now();
    while !t.report(SECOND).contains("admission_held=true") && start.elapsed() < SECOND {
        std::thread::sleep(Duration::from_millis(1));
    }
    t.submit(1, behind).unwrap();
    let answered = std::thread::scope(|scope| {
        let t = &t;
        let g = &g;
        let (tx, rx) = mpsc::channel();
        scope.spawn(move || {
            let mut other = Segment::new("other title queue", Work::Compute(vec![g.add(1, 0, 1)]));
            other.source_queue = Some(0xb);
            let a = t.submit(1, vec![other]);
            let b = t.submit(0, vec![Segment::new("graphics", Work::Compute(vec![g.add(2, 0, 2)]))]);
            let _ = tx.send(a.and(b));
        });
        let answered = rx.recv_timeout(SECOND);
        if answered.is_err() {
            t.stop("a submitter blocked behind a held queue");
        }
        answered
    });
    answered.expect("other submitters are not blocked").unwrap();
    let d = t.drain_frame(SECOND).unwrap();
    assert!(!d.done && d.carried == 5 && d.held == [(1, Some(0xa))], "{d:?}");
    assert_eq!((g.get(1), g.get(2)), (5, 6), "the other title queue and the graphics queue ran");
    t.stop("test done");
}

/// A fence signal with no bottom-of-pipe writes on its queue is encoded on
/// the GPU; the other queue's wait for it, given after the signal was
/// committed, is a GPU wait.
#[test]
#[ignore = "requires Metal"]
fn gpu_fence_wait_after_committed_signal() {
    let _pool = Pool::new();
    let g = Gpu::new();
    let spin = g.spin(1_000_000);
    // The producer spins (~2 ms) first so the consumer is encoded while it
    // runs. On a loaded machine the encoder can lose that race (the
    // producer done before the consumer is looked at: no wait needed at
    // all), so a few rounds, each checked for order, one needing a GPU wait.
    let mut waits = Vec::new();
    for _ in 0..5 {
        g.set(0, 5);
        g.set(1, 0);
        g.set(2, 0);
        let t = g.timeline(cfg(false));
        t.submit(1, vec![Segment::new("producer", Work::Compute(vec![g.spin_item(&spin, 64, 3), ComputeItem::Barrier, g.spin_item(&spin, 64, 4), ComputeItem::Barrier, g.add(1, 0, 1)])).signal(F1, 1)]).unwrap();
        t.submit(0, vec![Segment::new("consumer", Work::Compute(vec![g.add(2, 1, 10)])).wait_fence(F1, 1)]).unwrap();
        assert!(t.drain(SECOND).unwrap(), "everything ran");
        assert_eq!(g.get(2), 16);
        let s = t.stats();
        println!("stats: gpu_fence_waits={} cpu_held={} cpu_signals={}", s.gpu_fence_waits, s.cpu_held, s.cpu_signals);
        assert_eq!(s.cpu_signals, 0);
        assert!(t.stopped().is_none());
        waits.push(s.gpu_fence_waits);
        if s.gpu_fence_waits == 1 {
            return;
        }
    }
    panic!("no round needed a GPU wait: {waits:?}");
}

fn tag_order(sync: bool, ge: bool) -> Stats {
    let _pool = Pool::new();
    let g = Gpu::new();
    g.set(0, 1);
    let memory = Arc::new(AtomicU64::new(0));
    let log: Log = Default::default();
    let spin = g.spin(1_000_000);
    let t = g.timeline(cfg(sync));
    // Producer first (~2 ms) so the consumer sees its committed write.
    let mw = memory.clone();
    let l = logger(&log, 1, 1);
    t.submit(1, vec![Segment::new("producer", Work::Compute(vec![g.spin_item(&spin, 64, 3), ComputeItem::Barrier, g.spin_item(&spin, 64, 4), ComputeItem::Barrier, g.add(1, 0, 1)]))
        .write(Some((0x7a9, 5)), move || {
            mw.store(5, Ordering::Release);
            l();
        })]).unwrap();
    let m = memory.clone();
    t.submit(0, vec![Segment::new("consumer", Work::Compute(vec![g.add(2, 1, 10)]))
        .wait_tag(0x7a9, 5, ge, Arc::new(move || m.load(Ordering::Acquire) >= 5))
        .write(None, logger(&log, 0, 2))]).unwrap();
    assert!(t.drain(SECOND).unwrap(), "everything ran");
    assert_eq!(g.get(2), 12);
    assert_eq!(*lock(&log), [(1, 1), (0, 2)]);
    assert!(t.stopped().is_none());
    t.stats()
}

#[test]
#[ignore = "requires Metal"]
fn tag_wait_becomes_gpu_wait() {
    let s = tag_order(false, true);
    println!("stats: gpu_tag_waits={} cpu_held={}", s.gpu_tag_waits, s.cpu_held);
    assert_eq!(s.gpu_tag_waits, 1, "{s:?}");
}

#[test]
#[ignore = "requires Metal"]
fn tag_wait_falls_back_to_cpu() {
    // Not a ">=" wait: never on the GPU.
    let s = tag_order(false, false);
    assert_eq!(s.gpu_tag_waits, 0);
    assert_eq!(s.cpu_held, 1, "{s:?}");
    // And the sync path never puts waits on the GPU.
    let s = tag_order(true, true);
    assert_eq!(s.gpu_tag_waits + s.gpu_fence_waits, 0);
}

#[test]
#[ignore = "requires Metal"]
fn cpu_signal_releases_held_segment() {
    let _pool = Pool::new();
    let g = Gpu::new();
    g.set(0, 4);
    let t = g.timeline(cfg(false));
    t.submit(0, vec![Segment::new("waits", Work::Compute(vec![g.add(1, 0, 1)])).wait_fence(F0, 3)]).unwrap();
    assert!(!t.drain(SECOND).unwrap(), "held at a wait nothing in flight meets");
    assert_eq!(t.stats().committed[0], 0);
    t.cpu_signal(F0, 3).unwrap();
    assert!(t.drain(SECOND).unwrap(), "everything ran");
    assert_eq!(g.get(1), 5);
    assert_eq!(t.stats().cpu_held, 1);
}

/// A queue never passes its own held wait: what is behind it in its FIFO
/// waits too, across a present, until the wait is met.
#[test]
#[ignore = "requires Metal"]
fn a_queue_never_passes_its_own_held_wait() {
    let _pool = Pool::new();
    let g = Gpu::new();
    g.set(0, 4);
    let t = g.timeline(cfg(false));
    t.submit(0, vec![
        Segment::new("waits", Work::Compute(vec![g.add(1, 0, 1)])).wait_fence(F0, 9),
        Segment::new("behind", Work::Compute(vec![g.add(2, 1, 1)])),
    ]).unwrap();
    let d = t.drain_frame(SECOND).unwrap();
    assert!(!d.done && d.carried == 2 && d.held == [(0, None)], "{d:?}");
    t.presented(Some(&d));
    std::thread::sleep(Duration::from_millis(50));
    assert_eq!(t.stats().committed[0], 0, "neither ran");
    assert_eq!((g.get(1), g.get(2)), (0, 0));
    t.cpu_signal(F0, 9).unwrap();
    assert!(t.drain(SECOND).unwrap(), "everything ran");
    assert_eq!((g.get(1), g.get(2)), (5, 6), "in order, after the wait");
    let s = t.stats();
    assert_eq!((s.cpu_held, s.carried_over, s.presents_with_held, s.present_with_graphics_held), (1, 2, 1, 1), "{s:?}");
}

/// A writer submitted to another queue only after the present: the held
/// consumer is carried over to the next frame and runs then, never forced.
#[test]
#[ignore = "requires Metal"]
fn writer_submitted_to_another_queue_after_the_present() {
    let _pool = Pool::new();
    let g = Gpu::new();
    g.set(0, 4);
    let t = g.timeline(cfg(false));
    let memory = Arc::new(AtomicU64::new(0));
    let read = memory.clone();
    let mut consumer = Segment::new("consumer", Work::Compute(vec![g.add(1, 0, 1)]))
        .wait_tag(0x7ac, 1, true, Arc::new(move || read.load(Ordering::Acquire) >= 1));
    consumer.source_queue = Some(0xc);
    t.submit(1, vec![consumer]).unwrap();
    let d = t.drain_frame(SECOND).unwrap();
    assert!(!d.done && d.carried == 1 && d.held == [(1, Some(0xc))], "{d:?}");
    t.presented(Some(&d));
    assert_eq!(g.get(1), 0, "not run at the present");
    let producer = Segment::new("producer", Work::Compute(vec![g.add(3, 0, 0)]))
        .write(Some((0x7ac, 1)), move || memory.store(1, Ordering::Release));
    t.submit(0, vec![producer]).unwrap();
    assert!(t.drain(SECOND).unwrap(), "the producer released it");
    assert_eq!(g.get(1), 5);
    let s = t.stats();
    assert_eq!((s.carried_over, s.fronts_held_at_present, s.present_with_graphics_held), (1, 1, 0), "{s:?}");
    assert!(t.stopped().is_none());
}

/// The title writes the value from the CPU after the present, with no
/// message to the timeline: the held segment runs once the poll sees it.
#[test]
#[ignore = "requires Metal"]
fn cpu_writes_the_value_after_the_present() {
    let _pool = Pool::new();
    let g = Gpu::new();
    g.set(0, 4);
    let t = g.timeline(cfg(false));
    let memory = Arc::new(AtomicU64::new(0));
    let m = memory.clone();
    t.submit(0, vec![Segment::new("waits", Work::Compute(vec![g.add(1, 0, 1)]))
        .wait_tag(0x7ad, 7, false, Arc::new(move || m.load(Ordering::Acquire) == 7))]).unwrap();
    let d = t.drain_frame(SECOND).unwrap();
    assert!(!d.done, "{d:?}");
    t.presented(Some(&d));
    std::thread::sleep(Duration::from_millis(20));
    memory.store(7, Ordering::Release);
    let start = Instant::now();
    while t.stats().committed[0] == 0 && start.elapsed() < SECOND {
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(t.stats().committed[0], 1, "the poll commits without a message");
    assert!(t.drain(SECOND).unwrap());
    assert_eq!(g.get(1), 5);
    let ledger = t.ledger();
    assert!(ledger.contains("untracked=1") && ledger.contains("open=0"), "{ledger}");
}

/// Two title queues on one timeline queue: A waits for a value B writes,
/// and B was given after A. With one FIFO per timeline queue this was a
/// cycle (B behind A's wait); with a FIFO per title queue B runs, then A.
#[test]
#[ignore = "requires Metal"]
fn merged_fifo_cycle_does_not_deadlock() {
    let _pool = Pool::new();
    let g = Gpu::new();
    g.set(0, 4);
    let log: Log = Default::default();
    let t = g.timeline(cfg(false));
    let memory = Arc::new(AtomicU64::new(0));
    let read = memory.clone();
    let mut a = Segment::new("A", Work::Compute(vec![g.add(1, 2, 1)]))
        .wait_tag(0x7ae, 1, false, Arc::new(move || read.load(Ordering::Acquire) == 1))
        .write(None, logger(&log, 0xa, 2));
    a.source_queue = Some(0xa);
    let l = logger(&log, 0xb, 1);
    let mut b = Segment::new("B", Work::Compute(vec![g.add(2, 0, 1)])).write(Some((0x7ae, 1)), move || {
        memory.store(1, Ordering::Release);
        l();
    });
    b.source_queue = Some(0xb);
    t.submit(1, vec![a]).unwrap();
    t.submit(1, vec![b]).unwrap();
    assert!(t.drain(SECOND).unwrap(), "no deadlock");
    assert_eq!(*lock(&log), [(0xb, 1), (0xa, 2)]);
    assert_eq!(g.get(1), 6, "A read what B wrote");
    assert!(t.stopped().is_none());
}

/// A wait nothing can meet ends in a classified report and a safe stop,
/// never in a release: no producer; its producer behind it in its own FIFO
/// (a cycle); a title thread waiting on the CPU for a fence signalled
/// behind it.
#[test]
#[ignore = "requires Metal"]
fn a_never_met_wait_ends_in_a_classified_stop() {
    let _pool = Pool::new();
    let g = Gpu::new();
    g.set(0, 4);
    let watched = |cpu_waits: Vec<(FenceId, u64)>| {
        let hooks = Hooks { cpu_fence_waits: Box::new(move || cpu_waits.clone()), ..Hooks::default() };
        Timeline::new(g.device.clone(), Config { watchdog_ms: 200, ..cfg(false) }, hooks).unwrap()
    };
    // No producer.
    let t = watched(Vec::new());
    let (p, dropped) = probe(&t, None);
    t.submit(0, vec![Segment::new("waits", Work::Compute(vec![g.add(1, 0, 1)])).wait_fence(F0, 9).keep(p)]).unwrap();
    let reason = stop_reason(&t, SECOND);
    assert!(reason.contains("watchdog") && reason.contains("no producer seen") && reason.contains("fence:0xf0>=9"), "{reason}");
    assert_eq!(dropped.wait_for(1, SECOND), 1, "discarded, never run");
    assert_eq!((g.get(1), t.stats().committed[0]), (0, 0), "the wait was never passed");

    // Its producer behind it in its own FIFO.
    let t = watched(Vec::new());
    t.submit(0, vec![
        Segment::new("waits", Work::Compute(vec![g.add(1, 0, 1)])).wait_tag(0x7af, 1, false, Arc::new(|| false)),
        Segment::new("writer", Work::None).write(Some((0x7af, 1)), || {}),
    ]).unwrap();
    let reason = stop_reason(&t, SECOND);
    assert!(reason.contains("merged-FIFO cycle") && reason.contains("pending_tag_writes=[ q0:1=1]"), "{reason}");
    assert_eq!(t.stats().committed[0], 0);

    // The title waits on the CPU for a fence signalled behind the hold.
    let t = watched(vec![(F1, 1)]);
    t.submit(0, vec![
        Segment::new("waits", Work::None).wait_fence(F0, 5),
        Segment::new("signal", Work::None).signal(F1, 1),
    ]).unwrap();
    let reason = stop_reason(&t, SECOND);
    assert!(reason.contains("title waits on the CPU for a fence signalled behind the held segment"), "{reason}");
    assert_eq!(t.stats().committed[0], 0, "the held segment never ran");
}

/// A memory value the title writes from the CPU (no message to the
/// encoder): the held segment runs once the value is there, found by the
/// encoder's own look every `HELD_POLL`, not forced.
#[test]
#[ignore = "requires Metal"]
fn memory_written_without_a_message_releases_held_segment() {
    let _pool = Pool::new();
    let g = Gpu::new();
    g.set(0, 4);
    let t = g.timeline(cfg(false));
    let memory = Arc::new(AtomicU64::new(0));
    let m = memory.clone();
    t.submit(0, vec![Segment::new("waits", Work::Compute(vec![g.add(1, 0, 1)]))
        .wait_tag(0x7a9, 5, false, Arc::new(move || m.load(Ordering::Acquire) == 5))]).unwrap();
    assert!(!t.drain(SECOND).unwrap(), "held at a memory value nothing has written");
    memory.store(5, Ordering::Release);
    let start = Instant::now();
    while t.stats().committed[0] == 0 && start.elapsed() < SECOND {
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(t.stats().committed[0], 1, "the poll must commit without a drain message");
    assert!(t.drain(SECOND).unwrap(), "everything ran");
    assert_eq!(g.get(1), 5);
    let s = t.stats();
    assert_eq!(s.cpu_held, 1, "{s:?}");
}

#[test]
#[ignore = "requires Metal"]
fn wait_satisfied_between_pump_and_sleep_is_not_lost() {
    let _pool = Pool::new();
    let g = Gpu::new();
    let t = g.timeline(cfg(false));
    let seen = AtomicBool::new(false);
    // The wait becomes satisfied immediately after the pump's first check.
    t.submit(0, vec![Segment::new("waits", Work::Compute(vec![g.add(1, 0, 1)]))
        .wait_tag(0x7a9, 1, false, Arc::new(move || seen.swap(true, Ordering::AcqRel)))]).unwrap();
    let start = Instant::now();
    while t.stats().committed[0] == 0 && start.elapsed() < SECOND {
        std::thread::sleep(Duration::from_millis(1));
    }
    // Do not send a drain message until after commit: it would wake a
    // sleeping encoder and hide the bug.
    assert_eq!(t.stats().committed[0], 1);
    assert!(t.drain(SECOND).unwrap());
    assert_eq!(g.get(1), 1);
    assert!(t.stopped().is_none());
}

/// E1 (RT-3 stall): a title list `A writes X; wait for X; B` given to a queue
/// as one segment whose wait stands before both (A moved behind the wait, as
/// `metal_exec::execute` did before parts carried their own Metal ops) waits
/// for itself: held with nothing in flight, no explicit tag write queued.
/// Given as the list was recorded (A in the part before the wait), it runs.
#[test]
#[ignore = "requires Metal"]
fn a_writer_moved_behind_its_own_wait_stalls_the_queue() {
    let _pool = Pool::new();
    let g = Gpu::new();
    let writer = |memory: &Arc<AtomicU64>| {
        let m = memory.clone();
        // A: the title's dispatch that writes X (a shader write: no tag).
        Work::Host(Box::new(move || {
            m.store(5, Ordering::Release);
            true
        }))
    };
    let met = |memory: &Arc<AtomicU64>| {
        let m = memory.clone();
        Arc::new(move || m.load(Ordering::Acquire) == 5) as Arc<dyn Fn() -> bool + Send + Sync>
    };

    // Moved: [wait X; A, B] (A ends up after the wait).
    let t = g.timeline(cfg(false));
    let memory = Arc::new(AtomicU64::new(0));
    t.submit(0, vec![
        Segment::new("title part", Work::None),
        Segment::new("title part", writer(&memory)).wait_tag(0x7a9, 5, true, met(&memory)),
        Segment::new("title part", Work::Compute(vec![g.add(1, 0, 1)])),
    ]).unwrap();
    assert!(!t.drain(Duration::from_millis(300)).unwrap(), "A behind its own wait: the queue waits for itself");
    assert_eq!(memory.load(Ordering::Acquire), 0, "A never ran");
    let report = t.report(Duration::from_millis(100));
    assert!(report.contains("met=false"), "{report}");
    t.stop("test done");

    // As recorded: [A] then [wait X; B].
    g.set(0, 4);
    g.set(1, 0);
    let t = g.timeline(cfg(false));
    let memory = Arc::new(AtomicU64::new(0));
    t.submit(0, vec![
        Segment::new("title part", writer(&memory)),
        Segment::new("title part", Work::Compute(vec![g.add(1, 0, 1)])).wait_tag(0x7a9, 5, true, met(&memory)),
    ]).unwrap();
    assert!(t.drain(SECOND).unwrap(), "A before the wait releases it");
    assert_eq!(g.get(1), 5, "B ran after A released its wait");
    assert!(t.stopped().is_none());
}

/// Eight rounds chained across the two queues by fences and a tag, with
/// independent work in each round: (final memory, bottom-of-pipe writes in
/// the order they ran, fence values, stats).
#[allow(clippy::type_complexity)]
fn chained_workload(sync: bool) -> (Vec<u32>, Vec<(usize, u32)>, [u64; 2], Stats) {
    let _pool = Pool::new();
    let g = Gpu::new();
    g.set(0, 3);
    let memory = Arc::new(AtomicU64::new(0));
    let log: Log = Default::default();
    let t = g.timeline(cfg(sync));
    for r in 0..8u32 {
        // Graphics: waits for compute's round, uses its result, signals.
        let m = memory.clone();
        let want = u64::from(r) + 1;
        let gfx = Segment::new("gfx", Work::Compute(vec![
            g.add(100 + r, 10 + r, 1000),
            g.add(200 + r, 0, r),
            ComputeItem::Barrier,
            g.add(300 + r, 100 + r, 1),
        ]))
        .wait_fence(F1, want)
        .wait_tag(0x7a9, want, true, Arc::new(move || m.load(Ordering::Acquire) >= want))
        .signal(F0, want)
        .write(None, logger(&log, 0, r));
        t.submit(0, vec![gfx]).unwrap();
        // Compute: waits for graphics' previous round.
        let src = if r == 0 { 0 } else { 300 + r - 1 };
        let mw = memory.clone();
        let l = logger(&log, 1, r);
        let mut comp = Segment::new("compute", Work::Compute(vec![g.add(10 + r, src, r + 1), g.add(400 + r, 0, 7)]))
            .signal(F1, want)
            .write(Some((0x7a9, want)), move || {
                mw.store(want, Ordering::Release);
                l();
            });
        if r > 0 {
            comp = comp.wait_fence(F0, u64::from(r));
        }
        t.submit(1, vec![comp]).unwrap();
    }
    assert!(t.drain(SECOND).unwrap(), "everything ran");
    assert!(t.stopped().is_none());
    let words = g.words(512);
    let fences = [t.fence_value(F0), t.fence_value(F1)];
    let log = lock(&log).clone();
    (words, log, fences, t.stats())
}

#[test]
#[ignore = "requires Metal"]
fn sync_and_async_agree() {
    let (sync_words, sync_log, sync_fences, sync_stats) = chained_workload(true);
    let (async_words, async_log, async_fences, async_stats) = chained_workload(false);
    assert_eq!(sync_words, async_words, "final memory");
    assert_eq!(sync_log, async_log, "bottom-of-pipe writes, in order");
    assert_eq!(sync_fences, async_fences);
    assert_eq!(sync_fences, [8, 8]);
    // Reference values.
    let mut prev = 3u32;
    for r in 0..8u32 {
        let c = prev + r + 1;
        assert_eq!(sync_words[10 + r as usize], c);
        assert_eq!(sync_words[300 + r as usize], c + 1001);
        assert_eq!(sync_words[400 + r as usize], 10);
        prev = c + 1001;
    }
    assert_eq!(sync_stats.gpu_fence_waits + sync_stats.gpu_tag_waits, 0);
    assert_eq!(sync_stats.max_in_flight, [1, 1]);
    println!(
        "async: committed={:?} gpu_fence_waits={} gpu_tag_waits={} cpu_held={} cpu_signals={} max_in_flight={:?}; sync: cpu_held={}",
        async_stats.committed, async_stats.gpu_fence_waits, async_stats.gpu_tag_waits, async_stats.cpu_held,
        async_stats.cpu_signals, async_stats.max_in_flight, sync_stats.cpu_held
    );
}

fn busy(d: Duration) {
    let start = Instant::now();
    while start.elapsed() < d {
        std::hint::spin_loop();
    }
}

/// The game thread does 1 ms of CPU work, then submits ~1 ms of GPU work,
/// sixteen times. Synchronous: the times add up. Asynchronous: they overlap.
#[test]
#[ignore = "requires Metal"]
fn cpu_and_gpu_overlap() {
    let _pool = Pool::new();
    let g = Gpu::new();
    let spin = g.spin(1_000_000);
    let run = |sync: bool| -> (Duration, Duration, u64) {
        let t = g.timeline(Config { sync, max_in_flight: 2, ..Config::default() });
        t.submit(0, vec![Segment::new("warm", Work::Compute(vec![g.spin_item(&spin, 0, 1)]))]).unwrap();
        assert!(t.drain(SECOND).unwrap(), "everything ran");
        let gpu_before = t.stats().gpu_ns[0];
        let start = Instant::now();
        let mut in_submit = Duration::ZERO;
        for i in 0..16u32 {
            busy(Duration::from_millis(1));
            let s = Instant::now();
            t.submit(0, vec![Segment::new("spin", Work::Compute(vec![g.spin_item(&spin, (i % 4) * 64, i)])).write(None, || {})]).unwrap();
            in_submit += s.elapsed();
        }
        assert!(t.drain(SECOND).unwrap(), "everything ran");
        let wall = start.elapsed();
        assert!(t.stopped().is_none());
        (wall, in_submit, t.stats().gpu_ns[0] - gpu_before)
    };
    let (sync_wall, sync_submit, sync_gpu) = run(true);
    let (async_wall, async_submit, async_gpu) = run(false);
    println!(
        "OVERLAP cpu+gpu: 16 x (1 ms CPU + {} ns GPU); sync wall {:?} (game thread in submit {:?}, gpu {} ns); async wall {:?} (in submit {:?}, gpu {} ns)",
        spin.ns, sync_wall, sync_submit, sync_gpu, async_wall, async_submit, async_gpu
    );
    assert!(async_wall.as_secs_f64() < 0.85 * sync_wall.as_secs_f64(), "no CPU/GPU overlap");
    assert!(async_submit * 4 < sync_submit, "the game thread still waits");
}

/// Both queues run ~2 ms of GPU work at the same time: their command
/// buffers' GPU intervals overlap.
#[test]
#[ignore = "requires Metal"]
fn two_queues_overlap() {
    let _pool = Pool::new();
    let g = Gpu::new();
    let spin = g.spin(1_000_000);
    let run = |sync: bool| -> (u32, Vec<i64>) {
        let t = g.timeline(cfg(sync));
        let mut overlapped = 0;
        let mut overlaps = Vec::new();
        for round in 0..5u32 {
            let work = |dst: u32| Work::Compute(vec![g.spin_item(&spin, dst, round), ComputeItem::Barrier, g.spin_item(&spin, dst, round + 1)]);
            t.submit(0, vec![Segment::new("gfx", work(0))]).unwrap();
            t.submit(1, vec![Segment::new("compute", work(64))]).unwrap();
            assert!(t.drain(SECOND).unwrap(), "everything ran");
            let s = t.stats();
            let last = |q: usize| s.intervals.iter().rev().find(|i| i.queue == q).cloned().unwrap();
            let (a, b) = (last(0), last(1));
            let overlap = a.gpu_end.min(b.gpu_end) as i64 - a.gpu_start.max(b.gpu_start) as i64;
            overlaps.push(overlap);
            if overlap > 0 {
                overlapped += 1;
            }
        }
        assert!(t.stopped().is_none());
        (overlapped, overlaps)
    };
    let (sync_n, sync_ns) = run(true);
    let (async_n, async_ns) = run(false);
    println!("OVERLAP two queues: 2 x {} ns per queue; async overlapped {async_n}/5 by {async_ns:?} ns; sync {sync_n}/5 ({sync_ns:?} ns)", spin.ns);
    assert_eq!(sync_n, 0, "the sync path runs one command buffer at a time");
    assert!(async_n >= 3, "queues did not overlap");
}

/// Sixteen independent one-group dispatches: in a concurrent encoder with
/// no barriers they overlap; with a barrier before each (serial) they do not.
#[test]
#[ignore = "requires Metal"]
fn concurrent_dispatches_overlap() {
    let _pool = Pool::new();
    let g = Gpu::new();
    let spin = g.spin(250_000);
    let run = |policy: BarrierPolicy| -> u64 {
        let t = g.timeline(Config { barriers: policy, ..cfg(false) });
        let items: Vec<_> = (0..16u32).map(|i| g.spin_item(&spin, 1024 + i * 32, i)).collect();
        t.submit(0, vec![Segment::new("warm", Work::Compute(items.clone()))]).unwrap();
        assert!(t.drain(SECOND).unwrap(), "everything ran");
        let before = t.stats().gpu_ns[0];
        t.submit(0, vec![Segment::new("dispatches", Work::Compute(items))]).unwrap();
        assert!(t.drain(SECOND).unwrap(), "everything ran");
        for i in 0..16u32 {
            assert_eq!(g.get((1024 + i * 32 + 1) as usize), lcg(i + 1, MUL, spin.iterations));
        }
        let s = t.stats();
        if policy == BarrierPolicy::Title {
            assert_eq!(s.barriers, 0);
            assert_eq!(s.barriers_elided, 30);
        } else {
            assert_eq!(s.barriers, 30);
        }
        s.gpu_ns[0] - before
    };
    let serial = run(BarrierPolicy::Serial);
    let concurrent = run(BarrierPolicy::Title);
    println!("OVERLAP dispatches: 16 x {} ns; serial {serial} ns, concurrent {concurrent} ns", spin.ns);
    assert!(concurrent * 2 < serial, "independent dispatches did not overlap");
}

/// Read after write, write after read and write after write, each across a
/// title barrier (title mode) or found from declared ranges (tracked mode).
#[test]
#[ignore = "requires Metal"]
fn hazards_across_barriers() {
    let _pool = Pool::new();
    let g = Gpu::new();
    for policy in [BarrierPolicy::Title, BarrierPolicy::Tracked] {
        g.set(0, 10);
        g.set(4, 20);
        g.set(5, 7);
        let t = g.timeline(Config { barriers: policy, ..cfg(false) });
        let title = policy == BarrierPolicy::Title;
        let bar = |v: &mut Vec<ComputeItem>| {
            if title {
                v.push(ComputeItem::Barrier);
            }
        };
        // RAW: b1 = b0 + 1; b2 = b1 + 1.
        let mut raw = vec![g.add(1, 0, 1)];
        bar(&mut raw);
        raw.push(g.add(2, 1, 1));
        // WAR: b6 = b5; b5 = b4 + 100.
        let mut war = vec![g.add(6, 5, 0)];
        bar(&mut war);
        war.push(g.add(5, 4, 100));
        // WAW: b8 = b4 + 1; b8 = b4 + 2.
        let mut waw = vec![g.add(8, 4, 1)];
        bar(&mut waw);
        waw.push(g.add(8, 4, 2));
        for items in [raw, war, waw] {
            t.submit(0, vec![Segment::new("hazard", Work::Compute(items)).write(None, || {})]).unwrap();
        }
        assert!(t.drain(SECOND).unwrap(), "everything ran");
        assert_eq!((g.get(1), g.get(2)), (11, 12), "{policy:?} RAW");
        assert_eq!((g.get(6), g.get(5)), (7, 120), "{policy:?} WAR");
        assert_eq!(g.get(8), 22, "{policy:?} WAW");
        let s = t.stats();
        assert_eq!(s.barriers, 3);
        assert_eq!(s.barriers_from_ranges, if title { 0 } else { 3 });
    }
}

/// Two compute segments packed into one command buffer: two encoders over
/// untracked memory, ordered by the queue's `MTLFence`.
#[test]
#[ignore = "requires Metal"]
fn encoders_ordered_by_fence() {
    let _pool = Pool::new();
    let g = Gpu::new();
    g.set(0, 1);
    let t = g.timeline(cfg(false));
    t.submit(0, vec![
        Segment::new("first", Work::Compute(vec![g.add(20, 0, 5)])),
        Segment::new("second", Work::Compute(vec![g.add(21, 20, 5)])).write(None, || {}),
    ])
    .unwrap();
    assert!(t.drain(SECOND).unwrap(), "everything ran");
    assert_eq!(g.get(21), 11);
    let s = t.stats();
    assert_eq!(s.committed[0], 1);
    assert_eq!(s.encoder_fences, 1);
}

/// Sixty-four command buffers, each with its arguments in a 512-byte ring
/// (two regions) with four allowed in flight: the ring is what holds them
/// back, it wraps 32 times, and no argument is overwritten while read.
#[test]
#[ignore = "requires Metal"]
fn ring_regions_come_back_on_completion() {
    let _pool = Pool::new();
    let g = Gpu::new();
    g.set(0, 1000);
    let t = g.timeline(Config { ring_bytes: 512, max_in_flight: 4, ..cfg(false) });
    let segs = (0..64u32).map(|i| Segment::new("ring", Work::Compute(vec![g.ring_add(600 + i, 0, i)])).write(None, || {})).collect();
    t.submit(0, segs).unwrap();
    assert!(t.drain(SECOND).unwrap(), "everything ran");
    for i in 0..64u32 {
        assert_eq!(g.get((600 + i) as usize), 1000 + i);
    }
    let s = t.stats();
    println!("ring: stalls={} high_water={:?} max_in_flight={:?}", s.ring_stalls, s.ring_high_water, s.max_in_flight);
    assert_eq!(s.ring_high_water[0], 512);
    assert!(t.stopped().is_none());
}

/// The in-flight budget holds the encoder, not the game thread.
#[test]
#[ignore = "requires Metal"]
fn in_flight_budget_blocks_the_encoder_only() {
    let _pool = Pool::new();
    let g = Gpu::new();
    let spin = g.spin(500_000);
    let t = g.timeline(Config { max_in_flight: 2, ..cfg(false) });
    let start = Instant::now();
    for i in 0..10u32 {
        // Over the command buffer budget each: a command buffer each.
        t.submit(0, vec![Segment::new("spin", Work::Compute(vec![g.spin_item(&spin, 0, i)])).write(None, || {}).estimate(30_000_000)]).unwrap();
    }
    let submitted = start.elapsed();
    assert!(t.drain(SECOND).unwrap(), "everything ran");
    let all = start.elapsed();
    let s = t.stats();
    println!("budget: 10 submits in {submitted:?}, all done in {all:?}; max_in_flight={:?} budget_stalls={}", s.max_in_flight, s.budget_stalls);
    assert_eq!(s.max_in_flight[0], 2);
    assert!(s.budget_stalls > 0);
    assert!(submitted * 2 < all);
    // The frame split's causes: the count budget held the queue, for a
    // measurable time, and every stretch ended (none is left open).
    let c = Blocked::InFlightBuffers as usize;
    println!("blocked: {:?}", s.blocked);
    assert!(s.blocked.stretches[c] > 0 && s.blocked.ns[c] > 0);
    assert!(s.blocked.checks[c] >= s.blocked.stretches[c]);
    assert!(s.blocked.ns[c] < all.as_nanos() as u64);
    assert!(s.encode_ns >= s.callback_ns);
}

/// The `completed` hook sees every command buffer's GPU interval, on both
/// queues (the frame split's GPU busy on the execution timeline).
#[test]
#[ignore = "requires Metal"]
fn completed_hook_sees_gpu_intervals() {
    let _pool = Pool::new();
    let g = Gpu::new();
    let spin = g.spin(200_000);
    let seen = Arc::new(Mutex::new(Vec::new()));
    let s2 = seen.clone();
    let hooks = Hooks { completed: Box::new(move |q, start, end| lock(&s2).push((q, start, end))), ..Hooks::default() };
    let t = Timeline::new(g.device.clone(), cfg(false), hooks).unwrap();
    for q in [0, 1, 0] {
        t.submit(q, vec![Segment::new("spin", Work::Compute(vec![g.spin_item(&spin, 0, 1)])).write(None, || {})]).unwrap();
    }
    assert!(t.drain(SECOND).unwrap(), "everything ran");
    let seen = lock(&seen).clone();
    let s = t.stats();
    assert_eq!(seen.len() as u64, s.committed.iter().sum::<u64>());
    assert_eq!(seen.iter().filter(|i| i.0 == 1).count() as u64, s.committed[1]);
    assert!(seen.iter().all(|&(_, a, b)| b >= a && b > 0), "{seen:?}");
    let busy: u64 = seen.iter().map(|&(_, a, b)| b - a).sum();
    assert_eq!(busy, s.gpu_ns.iter().sum::<u64>());
}

/// Blocked stretches: one per change of cause, time summed when the cause
/// changes or the queue moves; repeated checks of one cause are one stretch.
#[test]
fn blocked_clock_counts_stretches() {
    let mut c = BlockedCounts::default();
    let mut k = BlockedClock::default();
    let t0 = Instant::now();
    let ms = |n| t0 + Duration::from_millis(n);
    k.block(Blocked::InFlightBuffers, ms(0), &mut c);
    k.block(Blocked::InFlightBuffers, ms(5), &mut c);
    k.block(Blocked::Ring, ms(10), &mut c);
    k.end(ms(14), &mut c);
    k.end(ms(20), &mut c);
    k.block(Blocked::InFlightBuffers, ms(30), &mut c);
    k.end(ms(31), &mut c);
    let (b, r) = (Blocked::InFlightBuffers as usize, Blocked::Ring as usize);
    assert_eq!(c.stretches[b], 2);
    assert_eq!(c.checks[b], 3);
    assert_eq!(c.ns[b], 11_000_000);
    assert_eq!((c.stretches[r], c.checks[r], c.ns[r]), (1, 1, 4_000_000));
    assert!(!k.is_open());
    assert_eq!(Blocked::ALL.map(Blocked::name)[5], "commit_gate");
}

// Fault injection.

#[test]
#[ignore = "requires Metal"]
fn fault_event_creation() {
    let _pool = Pool::new();
    let g = Gpu::new();
    let mut c = cfg(false);
    c.faults.fail_event = true;
    let t = g.timeline(c);
    t.submit(0, vec![Segment::new("signals", Work::Compute(vec![g.add(1, 0, 1)])).signal(F0, 1)]).unwrap();
    assert!(t.drain(SECOND).is_err());
    let why = t.stopped().unwrap();
    assert!(why.contains("injected event creation failure"), "{why}");
    assert_eq!(t.stats().committed[0], 0);
    assert!(t.submit(0, vec![Segment::new("after", Work::None)]).is_err());
}

#[test]
#[ignore = "requires Metal"]
fn fault_completion_thread_exits() {
    let _pool = Pool::new();
    let g = Gpu::new();
    let mut c = cfg(false);
    c.faults.completion_exits_after = Some((0, 1));
    let t = g.timeline(c);
    let log: Log = Default::default();
    t.submit(0, vec![Segment::new("one", Work::Compute(vec![g.add(1, 0, 1)])).write(None, logger(&log, 0, 1))]).unwrap();
    assert!(t.drain(SECOND).unwrap(), "everything ran");
    t.submit(0, vec![Segment::new("two", Work::Compute(vec![g.add(2, 0, 1)])).write(None, logger(&log, 0, 2))]).unwrap();
    assert!(t.drain(SECOND).is_err());
    let why = t.stopped().unwrap();
    assert!(why.contains("completion thread of queue 0"), "{why}");
    assert_eq!(*lock(&log), [(0, 1)], "the second command buffer's writes never ran");
    assert!(t.submit(0, vec![Segment::new("three", Work::None)]).is_err());
}

#[test]
#[ignore = "requires Metal"]
fn fault_ring_exhausted() {
    let _pool = Pool::new();
    let g = Gpu::new();
    let t = g.timeline(Config { ring_bytes: 256, ..cfg(false) });
    t.submit(0, vec![Segment::new("big", Work::Encode { ring_bytes: 1024, groups: 0, encode: Box::new(|_| Ok(())) })]).unwrap();
    assert!(t.drain(SECOND).is_err());
    let why = t.stopped().unwrap();
    assert!(why.contains("ring"), "{why}");
    assert_eq!(t.stats().committed[0], 0);
}

/// Measured GPU time over the fuse stops everything after that command
/// buffer: the next one, already submitted, is never committed.
#[test]
#[ignore = "requires Metal"]
fn fault_fuse_stops_after_one() {
    let _pool = Pool::new();
    let g = Gpu::new();
    let stops = Arc::new(AtomicU64::new(0));
    let s2 = stops.clone();
    let hooks = Hooks {
        stop: Box::new(move |_| {
            s2.fetch_add(1, Ordering::Relaxed);
        }),
        ..Hooks::default()
    };
    let t = Timeline::new(g.device.clone(), Config { fuse_ns: 1, max_in_flight: 1, ..cfg(false) }, hooks).unwrap();
    let log: Log = Default::default();
    t.submit(0, vec![
        // Over the command buffer budget: alone.
        Segment::new("one", Work::Compute(vec![g.add(1, 0, 1)])).write(None, logger(&log, 0, 1)).estimate(30_000_000),
        Segment::new("two", Work::Compute(vec![g.add(2, 0, 1)])).write(None, logger(&log, 0, 2)),
    ])
    .unwrap();
    assert!(t.drain(SECOND).is_err());
    let why = t.stopped().unwrap();
    assert!(why.contains("over the fuse"), "{why}");
    let s = t.stats();
    assert_eq!(s.committed[0], 1);
    assert_eq!(s.discarded, 1);
    assert!(lock(&log).is_empty(), "no write after a fused command buffer");
    assert_eq!(stops.load(Ordering::Relaxed), 1, "the outer fuse was told once");
}

/// The outer (process-wide) fuse holds: nothing more is committed.
#[test]
#[ignore = "requires Metal"]
fn fault_outer_stop() {
    let _pool = Pool::new();
    let g = Gpu::new();
    let tripped = Arc::new(AtomicBool::new(false));
    let t2 = tripped.clone();
    let hooks = Hooks { stopped: Box::new(move || t2.load(Ordering::Acquire)), ..Hooks::default() };
    let t = Timeline::new(g.device.clone(), cfg(false), hooks).unwrap();
    t.submit(0, vec![Segment::new("one", Work::Compute(vec![g.add(1, 0, 1)]))]).unwrap();
    assert!(t.drain(SECOND).unwrap(), "everything ran");
    tripped.store(true, Ordering::Release);
    t.submit(0, vec![Segment::new("two", Work::Compute(vec![g.add(2, 0, 1)]))]).unwrap();
    assert!(t.drain(SECOND).is_err());
    assert_eq!(t.stats().committed[0], 1);
    assert!(t.stopped().unwrap().contains("outer"));
}

/// A command buffer that never completes (it waits for an event nothing
/// signals; the GPU does no work meanwhile) is found by the completion
/// thread's timeout.
#[test]
#[ignore = "requires Metal"]
fn fault_hang_detected() {
    let _pool = Pool::new();
    let g = Gpu::new();
    let never = SharedEvent::new(&g.device).unwrap();
    let n2 = never.clone();
    let t = g.timeline(Config { hang_ms: 300, ..cfg(false) });
    let start = Instant::now();
    let mut seg = Segment::new("hangs", Work::Encode {
        ring_bytes: 0,
        groups: 0,
        encode: Box::new(move |e| {
            e.cb.encode_wait(&n2, 1);
            Ok(())
        }),
    });
    seg.describe = Some(std::sync::Arc::new(|| "3 ops: 3x dispatch spin".into()));
    t.submit(0, vec![seg]).unwrap();
    assert!(t.drain(SECOND).is_err());
    let why = t.stopped().unwrap();
    assert!(why.contains("did not complete within 300 ms"), "{why}");
    // The report names what the hung command buffer holds.
    assert!(why.contains("in flight: [queue 0 command buffer") && why.contains("(hangs): 3 ops: 3x dispatch spin]"), "{why}");
    assert!(start.elapsed() < Duration::from_secs(2));
    // Let the stuck command buffer finish.
    never.signal(1);
}

/// Host segments (the existing synchronous backend path) run on the encoder
/// thread, in queue order, after the queue's command buffers.
#[test]
#[ignore = "requires Metal"]
fn host_segments_run_in_order() {
    let _pool = Pool::new();
    let g: &'static Gpu = Box::leak(Box::new(Gpu::new()));
    g.set(0, 1);
    let t = g.timeline(cfg(false));
    let log: Log = Default::default();
    t.submit(0, vec![
        Segment::new("gpu", Work::Compute(vec![g.add(1, 0, 1)])).write(None, logger(&log, 0, 1)),
        Segment::new("host", Work::Host(Box::new(move || {
            // The command buffer before it has completed.
            let seen = g.get(1);
            g.set(3, seen + 100);
            true
        })))
        .write(None, logger(&log, 0, 2))
        .signal(F0, 1),
    ])
    .unwrap();
    assert!(t.drain(SECOND).unwrap(), "everything ran");
    assert_eq!(g.get(3), 102);
    assert_eq!(*lock(&log), [(0, 1), (0, 2)]);
    assert_eq!(t.fence_value(F0), 1);
    assert_eq!(t.stats().host_runs, 1);
}

/// A host segment whose wait could be a GPU wait (its producer is in
/// flight) waits on the CPU instead, and sees the producer's result.
#[test]
#[ignore = "requires Metal"]
fn host_segment_waits_on_the_cpu() {
    let _pool = Pool::new();
    let g: &'static Gpu = Box::leak(Box::new(Gpu::new()));
    g.set(0, 1);
    let spin = g.spin(1_000_000);
    let t = g.timeline(cfg(false));
    let memory = Arc::new(AtomicU64::new(0));
    let mw = memory.clone();
    t.submit(1, vec![Segment::new("producer", Work::Compute(vec![g.spin_item(&spin, 64, 3), ComputeItem::Barrier, g.spin_item(&spin, 64, 4), ComputeItem::Barrier, g.add(1, 0, 1)]))
        .write(Some((0x7a9, 5)), move || mw.store(5, Ordering::Release))]).unwrap();
    let m = memory.clone();
    t.submit(0, vec![Segment::new("host", Work::Host(Box::new(move || {
        g.set(3, g.get(1) + 100);
        true
    })))
    .wait_tag(0x7a9, 5, true, Arc::new(move || m.load(Ordering::Acquire) >= 5))]).unwrap();
    assert!(t.drain(SECOND).unwrap(), "everything ran");
    assert_eq!(g.get(3), 102);
    let s = t.stats();
    // Never a GPU wait for host work; held on the CPU if the producer was
    // still running when it was looked at (timing), and correct either way.
    assert_eq!(s.gpu_tag_waits, 0, "{s:?}");
    assert!(s.cpu_held <= 1, "{s:?}");
}

/// A producer that never completes (it waits on an event outside the
/// timeline) and whose fence another queue's committed command buffer waits
/// for on the GPU: when the hang is found, the timeline releases its events,
/// the waiting command buffer finishes, and every completion thread gets
/// past its command buffers within the timeout. Nothing waits forever.
fn stuck_producer(stop_from_outside: bool) {
    let _pool = Pool::new();
    let g = Gpu::new();
    g.set(0, 1);
    let never = SharedEvent::new(&g.device).unwrap();
    let n2 = never.clone();
    let hang_ms = if stop_from_outside { 3000 } else { 300 };
    let t = g.timeline(Config { hang_ms, ..cfg(false) });
    t.submit(1, vec![
        Segment::new("stuck producer", Work::Encode {
            ring_bytes: 0,
            groups: 0,
            encode: Box::new(move |e| {
                e.cb.encode_wait(&n2, 1);
                Ok(())
            }),
        })
        .signal(F1, 1),
        Segment::new("behind it", Work::Compute(vec![g.add(5, 0, 1)])),
    ])
    .unwrap();
    t.submit(0, vec![Segment::new("consumer", Work::Compute(vec![g.add(2, 0, 10)])).wait_fence(F1, 1)]).unwrap();
    // The consumer is committed with a GPU wait on the stuck producer's signal.
    // (Committed, not only encoded: `gpu_fence_waits` counts at encoding, and
    // a stop between encoding and commit drops the consumer, which then never
    // finishes: the old flake "consumer still waiting" with committed [0, 2].)
    let start = Instant::now();
    while t.stats().gpu_fence_waits == 0 || t.stats().committed[0] == 0 {
        assert!(start.elapsed() < Duration::from_secs(2), "consumer never committed: {:?}", t.stats());
        std::thread::sleep(Duration::from_millis(5));
    }
    let start = Instant::now();
    if stop_from_outside {
        t.stop("test");
    }
    // The consumer's command buffer finishes (released, not timed out).
    while !t.stats().intervals.iter().any(|i| i.queue == 0) {
        assert!(start.elapsed() < Duration::from_secs(2), "consumer still waiting: {:?}", t.stats());
        std::thread::sleep(Duration::from_millis(5));
    }
    let released_after = start.elapsed();
    // Every completion thread got past its command buffers.
    while t.in_flight() != [0, 0] {
        assert!(start.elapsed() < Duration::from_millis(hang_ms * 3 + 1000), "completion threads stuck: {:?}", t.in_flight());
        std::thread::sleep(Duration::from_millis(5));
    }
    let s = t.stats();
    println!("stuck producer (outer stop {stop_from_outside}): consumer done {released_after:?} after; released={} stopped={:?}", s.released, t.stopped());
    assert_eq!(s.released, 1);
    assert!(t.stopped().is_some());
    if stop_from_outside {
        assert!(released_after < Duration::from_millis(1000), "released by the stop, not by a timeout");
    }
    assert!(t.drain(SECOND).is_err());
    // Dropping the timeline is bounded even with the producer still stuck.
    let start = Instant::now();
    drop(t);
    assert!(start.elapsed() < Duration::from_secs(2), "drop took {:?}", start.elapsed());
    never.signal(1);
}

#[test]
#[ignore = "requires Metal"]
fn fault_hang_releases_waiters() {
    stuck_producer(false);
}

#[test]
#[ignore = "requires Metal"]
fn fault_outer_stop_releases_waiters() {
    stuck_producer(true);
}

/// Thirty-two command buffers on one queue, each reading what the one
/// before it wrote (untracked memory): ordered by the queue's fence (no
/// chain event waits) and, for comparison, by the chain event.
#[test]
#[ignore = "requires Metal"]
fn fence_orders_command_buffers() {
    let _pool = Pool::new();
    let g = Gpu::new();
    g.set(100, 5);
    let t = g.timeline(Config { max_in_flight: 8, max_segments_per_cb: 1, ..cfg(false) });
    let segs = (0..32u32).map(|i| Segment::new("link", Work::Compute(vec![g.add(101 + i, 100 + i, 1)]))).collect();
    t.submit(0, segs).unwrap();
    assert!(t.drain(SECOND).unwrap(), "everything ran");
    for i in 0..=32u32 {
        assert_eq!(g.get((100 + i) as usize), 5 + i, "link {i}");
    }
    let s = t.stats();
    println!("committed {:?} chain_waits_skipped {} max_in_flight {:?}", s.committed, s.chain_waits_skipped, s.max_in_flight);
    assert_eq!(s.committed[0], 32);
    assert_eq!(s.chain_waits_skipped, 31);
}

/// `gpu_idle` returns once every command buffer committed before it has
/// finished on the GPU, and nothing is committed while its guard is held.
#[test]
#[ignore = "requires Metal"]
fn gpu_idle_waits_and_holds_commits() {
    let _pool = Pool::new();
    let g = Gpu::new();
    g.set(0, 5);
    let spin = g.spin(1_000_000);
    let t = g.timeline(cfg(false));
    t.submit(1, vec![Segment::new("producer", Work::Compute(vec![g.spin_item(&spin, 64, 3), ComputeItem::Barrier, g.add(1, 0, 1)]))]).unwrap();
    // Until the producer is committed (it may already be done).
    let start = Instant::now();
    while t.stats().committed[1] == 0 {
        assert!(start.elapsed() < SECOND, "producer never committed");
        std::thread::sleep(Duration::from_millis(1));
    }
    let idle = t.gpu_idle(SECOND);
    assert!(idle.idle());
    assert_eq!(g.get(1), 6, "the producer finished before gpu_idle returned");
    // Held: submitted work is not committed.
    t.submit(0, vec![Segment::new("held back", Work::Compute(vec![g.add(2, 1, 10)]))]).unwrap();
    std::thread::sleep(Duration::from_millis(30));
    assert_eq!(t.stats().committed[0], 0, "committed while the GPU was to stay idle");
    assert_eq!(g.get(2), 0);
    drop(idle);
    assert!(t.drain(SECOND).unwrap(), "everything ran");
    assert_eq!(g.get(2), 16);
    // The held commit counts as a commit-gate stretch of about 30 ms.
    let s = t.counters();
    let c = Blocked::CommitGate as usize;
    assert_eq!(s.blocked.stretches[c], 1, "{:?}", s.blocked);
    assert!(s.blocked.ns[c] >= 20_000_000 && s.commit_gate_ns == s.blocked.ns[c], "{:?}", s.blocked);
    assert!(s.intervals.is_empty() && !t.stats().intervals.is_empty());
    // Nothing in flight: idle at once.
    assert!(t.gpu_idle(SECOND).idle());
    assert!(t.stopped().is_none());
}

/// `gpu_idle` with a command buffer that never finishes: bounded, says the
/// GPU was not idle, and stops the timeline (its waiters are released).
#[test]
#[ignore = "requires Metal"]
fn fault_gpu_idle_bounded() {
    let _pool = Pool::new();
    let g = Gpu::new();
    let never = SharedEvent::new(&g.device).unwrap();
    let n2 = never.clone();
    let t = g.timeline(Config { hang_ms: 3000, ..cfg(false) });
    t.submit(1, vec![Segment::new("stuck", Work::Encode {
        ring_bytes: 0,
        groups: 0,
        encode: Box::new(move |e| {
            e.cb.encode_wait(&n2, 1);
            Ok(())
        }),
    })])
    .unwrap();
    let start = Instant::now();
    while t.stats().committed[1] == 0 {
        assert!(start.elapsed() < SECOND, "never committed");
        std::thread::sleep(Duration::from_millis(1));
    }
    let start = Instant::now();
    let idle = t.gpu_idle(Duration::from_millis(100));
    let took = start.elapsed();
    println!("gpu_idle on a stuck GPU: idle={} after {took:?} stopped={:?}", idle.idle(), t.stopped());
    assert!(!idle.idle());
    assert!(took < Duration::from_millis(1000), "gpu_idle took {took:?}");
    assert!(t.stopped().is_some());
    drop(idle);
    drop(t);
    never.signal(1);
}

/// Run V0 R3: a drain before a present was stopped after 5 s while the
/// encoder thread encoded one 4,772-op batch (2.8 s) with nothing in
/// flight. Encoding and host work longer than the drain's GPU timeout are
/// not a hang: the drain waits for them and everything runs.
#[test]
#[ignore = "requires Metal"]
fn drain_waits_for_a_slow_encoder() {
    let _pool = Pool::new();
    let g: &'static Gpu = Box::leak(Box::new(Gpu::new()));
    g.set(0, 1);
    let t = g.timeline(cfg(false));
    t.submit(0, vec![
        Segment::new("slow host work", Work::Host(Box::new(|| {
            std::thread::sleep(Duration::from_millis(600));
            true
        }))),
        Segment::new("slow encoding", Work::Encode {
            ring_bytes: 0,
            groups: 1,
            encode: Box::new(move |e| {
                std::thread::sleep(Duration::from_millis(600));
                let a = args(2, 0, 5);
                e.cb.compute(&[
                    crate::Compute::Pipeline { pipeline: &g.add, threads_per_group: [1; 3] },
                    crate::Compute::Buffer { buffer: &g.buf, offset: 0, index: 0 },
                    crate::Compute::Bytes { bytes: &a, index: 1 },
                    crate::Compute::Dispatch { groups: [1; 3] },
                ])
            }),
        }),
        Segment::new("after", Work::Compute(vec![g.add(1, 0, 1)])),
    ])
    .unwrap();
    let start = Instant::now();
    let drained = t.drain(Duration::from_millis(200));
    let took = start.elapsed();
    println!("drain behind 1.2 s of encoder work: {drained:?} after {took:?}");
    assert!(drained.unwrap(), "everything ran");
    assert!(took >= Duration::from_millis(1000), "the drain waited for the encoder ({took:?})");
    assert!(t.stopped().is_none());
    assert_eq!((g.get(1), g.get(2)), (2, 6));
}

/// A committed command buffer that never completes is still found by the
/// drain (here before the completion thread's own, longer, hang timeout).
#[test]
#[ignore = "requires Metal"]
fn fault_drain_finds_a_gpu_stall() {
    let _pool = Pool::new();
    let g = Gpu::new();
    let never = SharedEvent::new(&g.device).unwrap();
    let n2 = never.clone();
    let t = g.timeline(Config { hang_ms: 10_000, ..cfg(false) });
    t.submit(0, vec![Segment::new("stuck", Work::Encode {
        ring_bytes: 0,
        groups: 0,
        encode: Box::new(move |e| {
            e.cb.encode_wait(&n2, 1);
            Ok(())
        }),
    })])
    .unwrap();
    let start = Instant::now();
    let drained = t.drain(Duration::from_millis(300));
    let took = start.elapsed();
    println!("drain on a stuck GPU: {drained:?} after {took:?}");
    let e = drained.unwrap_err().to_string();
    assert!(e.contains("no GPU progress"), "{e}");
    assert!(took >= Duration::from_millis(300) && took < Duration::from_secs(2), "{took:?}");
    t.stop("test");
    never.signal(1);
    drop(t);
}

/// The backstop: a timeline that makes no progress at all (here host work
/// that does not return) ends a drain after `encoder_stall_ms`.
#[test]
#[ignore = "requires Metal"]
fn fault_drain_backstop() {
    let _pool = Pool::new();
    let g = Gpu::new();
    let t = g.timeline(Config { encoder_stall_ms: 300, ..cfg(false) });
    t.submit(0, vec![Segment::new("stuck host work", Work::Host(Box::new(|| {
        std::thread::sleep(Duration::from_millis(1200));
        true
    })))])
    .unwrap();
    let start = Instant::now();
    let drained = t.drain(Duration::from_millis(100));
    let took = start.elapsed();
    println!("drain behind host work that does not return: {drained:?} after {took:?}");
    let e = drained.unwrap_err().to_string();
    assert!(e.contains("made no progress"), "{e}");
    assert!(took >= Duration::from_millis(300) && took < Duration::from_millis(1100), "{took:?}");
    drop(t);
}

/// Measurement (PACK-C): whether a command buffer's measured GPU time
/// (`GPUEndTime - GPUStartTime`, what the fuse checks) includes the time it
/// sat at an event wait at its start. Once with a CPU signal 100 ms after
/// commit, once with the other queue signalling after ~30 one-group spin
/// dispatches. Prints both; asserts only that the work ran.
#[test]
#[ignore = "requires Metal"]
fn event_wait_time_in_gpu_time() {
    let _pool = Pool::new();
    let g = Gpu::new();
    let spin = g.spin(1_000_000);
    let q0 = g.device.new_queue(4).unwrap();
    let q1 = g.device.new_queue(4).unwrap();
    let encode_add = |cb: &crate::CommandBuffer, dst: u32| {
        let a = args(dst, 0, 1);
        cb.compute(&[
            crate::Compute::Pipeline { pipeline: &g.add, threads_per_group: [1, 1, 1] },
            crate::Compute::Buffer { buffer: &g.buf, offset: 0, index: 0 },
            crate::Compute::Bytes { bytes: &a, index: 1 },
            crate::Compute::Dispatch { groups: [1, 1, 1] },
        ])
        .unwrap();
    };
    g.set(0, 40);
    // CPU signal.
    let ev = SharedEvent::new(&g.device).unwrap();
    let cb = q1.command_buffer().unwrap();
    cb.encode_wait(&ev, 1);
    encode_add(&cb, 1);
    cb.commit();
    std::thread::sleep(Duration::from_millis(100));
    ev.signal(1);
    cb.wait().unwrap();
    let cpu_wait_gpu = cb.gpu_time_ns();
    assert_eq!(g.get(1), 41);
    // GPU signal from the other queue after ~30 ms of spin.
    let ev2 = SharedEvent::new(&g.device).unwrap();
    let producer = q0.command_buffer().unwrap();
    let a = args(512, 9, MUL);
    let mut steps = vec![
        crate::Compute::Pipeline { pipeline: &spin.pso, threads_per_group: [SPIN_THREADS, 1, 1] },
        crate::Compute::Buffer { buffer: &g.buf, offset: 0, index: 0 },
        crate::Compute::Bytes { bytes: &a, index: 1 },
    ];
    for k in 0..30 {
        if k > 0 {
            steps.push(crate::Compute::Barrier);
        }
        steps.push(crate::Compute::Dispatch { groups: [1, 1, 1] });
    }
    producer.compute(&steps).unwrap();
    producer.encode_signal(&ev2, 1);
    let consumer = q1.command_buffer().unwrap();
    consumer.encode_wait(&ev2, 1);
    encode_add(&consumer, 2);
    producer.commit();
    consumer.commit();
    producer.wait().unwrap();
    consumer.wait().unwrap();
    assert_eq!(g.get(2), 41);
    let (ps, pe) = producer.gpu_interval_ns();
    let (cs, ce) = consumer.gpu_interval_ns();
    println!(
        "EVENTWAIT cpu-signalled after 100 ms: consumer GPU time {cpu_wait_gpu} ns; gpu-signalled: producer {} ns [{ps}..{pe}], consumer {} ns [{cs}..{ce}] (consumer start - producer start {} ns)",
        producer.gpu_time_ns(), consumer.gpu_time_ns(), cs as i64 - ps as i64
    );
}

/// Measurement (PACK-C): whether two compute encoders of one command buffer
/// that share an untracked buffer, with no fence between them, run in
/// order. The first spins (~1 ms) and then writes the round number; the
/// second copies it. Prints the stale count without and with a fence;
/// asserts only that the fenced order holds.
#[test]
#[ignore = "requires Metal"]
fn untracked_encoders_in_one_command_buffer() {
    let _pool = Pool::new();
    let g = Gpu::new();
    let spin = g.spin(1_000_000);
    let src = format!(
        "#include <metal_stdlib>
using namespace metal;
kernel void late_write(device uint *o [[buffer(0)]], constant uint &round [[buffer(1)]], uint t [[thread_position_in_grid]]) {{
  uint v = round + t;
  for (uint i = 0; i < {}u; ++i) {{ v = v * 1664525u + 1013904223u; }}
  o[64 + t] = v;
  if (t == 0) {{ o[0] = round; }}
}}
kernel void copy0(device uint *o [[buffer(0)]]) {{ o[1] = o[0]; }}",
        spin.iterations
    );
    let lib = g.device.library_msl(&src).unwrap();
    let late = g.device.compute_pipeline_from_library(&lib, "late_write").unwrap();
    let copy = g.device.compute_pipeline_from_library(&lib, "copy0").unwrap();
    let queue = g.device.new_queue(4).unwrap();
    let fence = crate::events::Fence::new(&g.device).unwrap();
    let mut stale = [0u32; 2];
    for fenced in [false, true] {
        for round in 1..=40u32 {
            g.set(0, 0);
            g.set(1, 0);
            let r = round.to_le_bytes();
            let cb = queue.command_buffer().unwrap();
            let mut a = vec![
                crate::Compute::Pipeline { pipeline: &late, threads_per_group: [SPIN_THREADS, 1, 1] },
                crate::Compute::Buffer { buffer: &g.buf, offset: 0, index: 0 },
                crate::Compute::Bytes { bytes: &r, index: 1 },
                crate::Compute::Dispatch { groups: [1, 1, 1] },
            ];
            let mut b = vec![
                crate::Compute::Pipeline { pipeline: &copy, threads_per_group: [1, 1, 1] },
                crate::Compute::Buffer { buffer: &g.buf, offset: 0, index: 0 },
                crate::Compute::Dispatch { groups: [1, 1, 1] },
            ];
            if fenced {
                a.push(crate::Compute::UpdateFence(&fence));
                b.insert(0, crate::Compute::WaitFence(&fence));
            }
            cb.compute(&a).unwrap();
            cb.compute(&b).unwrap();
            cb.commit();
            cb.wait().unwrap();
            assert_eq!(g.get(0), round);
            if g.get(1) != round {
                stale[usize::from(fenced)] += 1;
            }
        }
    }
    println!("UNTRACKED encoders: stale copies without fence {}/40, with fence {}/40 (spin {} ns)", stale[0], stale[1], spin.ns);
    assert_eq!(stale[1], 0);
}

/// Measurement (PACK-C): a tiny command buffer on one queue committed while
/// another queue's command buffer fills the GPU (many groups of the ~1 ms
/// spin, scaled to ~40 ms): how long the tiny one's measured GPU time is
/// (the fuse checks that time). Prints; asserts only that both ran.
#[test]
#[ignore = "requires Metal"]
fn small_command_buffer_beside_a_full_gpu() {
    let _pool = Pool::new();
    let g = Gpu::new();
    let spin = g.spin(1_000_000);
    let q0 = g.device.new_queue(4).unwrap();
    let q1 = g.device.new_queue(4).unwrap();
    // The spin kernel writes one word per thread from `dst` on: a buffer of
    // its own big enough for 65,535 groups (`Gpu::buf` holds 4,096 words:
    // the writes past it faulted the GPU).
    let (spin_buf, _) = g.device.shared_buffer_untracked_mapped(&vec![0u8; (65_536 * SPIN_THREADS as usize + 512) * 4]).unwrap();
    let big = |groups: u64| {
        let cb = q0.command_buffer().unwrap();
        let a = args(256, 3, MUL);
        cb.compute(&[
            crate::Compute::Pipeline { pipeline: &spin.pso, threads_per_group: [SPIN_THREADS, 1, 1] },
            crate::Compute::Buffer { buffer: &spin_buf, offset: 0, index: 0 },
            crate::Compute::Bytes { bytes: &a, index: 1 },
            // All groups write the same 32 words (the value does not matter).
            crate::Compute::Dispatch { groups: [groups, 1, 1] },
        ])
        .unwrap();
        cb
    };
    // Calibrate upward from 64 groups (4x a step while under 10 ms), then
    // scale to ~40 ms (at most 4x, at most 65,535 groups).
    let mut groups = 64u64;
    let mut ns64;
    loop {
        let cb = big(groups);
        cb.commit();
        cb.wait().unwrap();
        ns64 = cb.gpu_time_ns().max(1);
        assert!(ns64 < 60_000_000, "{groups} groups: {ns64} ns");
        if ns64 >= 10_000_000 || groups * 4 > 65_535 {
            break;
        }
        groups *= 4;
    }
    let groups = ((groups as f64 * 40_000_000.0 / ns64 as f64) as u64).clamp(groups / 4, (groups * 4).min(65_535));
    let mut lines = Vec::new();
    for round in 0..3 {
        let cb = big(groups);
        let small = q1.command_buffer().unwrap();
        let a = args(10 + round, 0, 1);
        small
            .compute(&[
                crate::Compute::Pipeline { pipeline: &g.add, threads_per_group: [1, 1, 1] },
                crate::Compute::Buffer { buffer: &g.buf, offset: 0, index: 0 },
                crate::Compute::Bytes { bytes: &a, index: 1 },
                crate::Compute::Dispatch { groups: [1, 1, 1] },
            ])
            .unwrap();
        cb.commit();
        std::thread::sleep(Duration::from_millis(2));
        small.commit();
        cb.wait().unwrap();
        small.wait().unwrap();
        let (bs, be) = cb.gpu_interval_ns();
        let (ss, se) = small.gpu_interval_ns();
        lines.push(format!("big {} ns, small {} ns (small starts {} ns after big, ends {} ns after big ends)",
            be - bs, se - ss, ss as i64 - bs as i64, se as i64 - be as i64));
    }
    println!("BESIDE full GPU: 64 groups {ns64} ns, {groups} groups: {lines:?}");
}

/// Measurement (PACK-C): a render pass whose fragments add to an untracked
/// buffer (after a short spin), then a compute encoder of the same command
/// buffer that copies the sum, with no fence between them (as `run_batch`
/// encodes a draw followed by a dispatch). Prints how often the copy saw
/// an unfinished sum, and in a later command buffer for reference.
#[test]
#[ignore = "requires Metal"]
fn render_then_compute_in_one_command_buffer() {
    use crate::render::{PassColor, Render, RenderPass};
    let _pool = Pool::new();
    let g = Gpu::new();
    let src = "#include <metal_stdlib>
using namespace metal;
struct V { float4 p [[position]]; };
vertex V vs(uint id [[vertex_id]]) { V v; float2 uv = float2((id << 1) & 2, id & 2); v.p = float4(uv * 2.0 - 1.0, 0, 1); return v; }
fragment float4 fs(V in [[stage_in]], device atomic_uint *p [[buffer(0)]], constant uint &iters [[buffer(1)]]) {
  uint v = uint(in.p.x) * 7u + uint(in.p.y);
  for (uint i = 0; i < iters; ++i) { v = v * 1664525u + 1013904223u; }
  atomic_fetch_add_explicit(&p[0], 1u, memory_order_relaxed);
  return float4(float(v & 255u) / 255.0, 0, 0, 1);
}
kernel void copy0(device uint *o [[buffer(0)]]) { o[1] = o[0]; }";
    let lib = g.device.library_msl(src).unwrap();
    let pso = g.device.render_pipeline(&lib, "vs", &lib, "fs", crate::sys::WMTPixelFormat::WMTPixelFormatRGBA8Unorm, 1).unwrap();
    let copy = g.device.compute_pipeline_from_library(&lib, "copy0").unwrap();
    const SIDE: u32 = 128;
    let target = g.device.new_texture(&crate::texture::TextureDescriptor {
        pixel_format: crate::sys::WMTPixelFormat::WMTPixelFormatRGBA8Unorm,
        width: SIDE,
        height: SIDE,
        usage: crate::sys::WMTTextureUsage(4 | 1),
        options: crate::sys::WMTResourceOptions(0x20),
        ..Default::default()
    })
    .unwrap();
    let queue = g.device.new_queue(4).unwrap();
    let iters = 20_000u32.to_le_bytes();
    let mut stale = [0u32; 2];
    let mut seen = Vec::new();
    let mut gpu = 0u64;
    for fenced in [false, true] {
        for _ in 0..30 {
            g.set(0, 0);
            g.set(1, 0);
            let cb = queue.command_buffer().unwrap();
            let pass = RenderPass {
                colors: [Some(PassColor { texture: &target, level: 0, slice: 0, load: crate::sys::WMTLoadAction::WMTLoadActionClear, store: crate::sys::WMTStoreAction::WMTStoreActionStore, clear: [0.0; 4] }), None, None, None, None, None, None, None],
                width: SIDE,
                height: SIDE,
                samples: 1,
                array_length: 1,
                ..Default::default()
            };
            cb.render_pass_with(&pass, &[
                Render::Pipeline { pipeline: &pso },
                Render::FragmentBuffer { buffer: &g.buf, offset: 0, index: 0 },
                Render::FragmentBytes { bytes: &iters, index: 1 },
                Render::Draw { primitive_type: crate::sys::WMTPrimitiveType::WMTPrimitiveTypeTriangle, vertex_start: 0, vertex_count: 3, instance_count: 1, base_instance: 0 },
            ])
            .unwrap();
            let steps = [
                crate::Compute::Pipeline { pipeline: &copy, threads_per_group: [1, 1, 1] },
                crate::Compute::Buffer { buffer: &g.buf, offset: 0, index: 0 },
                crate::Compute::Dispatch { groups: [1, 1, 1] },
            ];
            if fenced {
                // Reference: the copy in a command buffer after the first completed.
                cb.commit();
                cb.wait().unwrap();
                let cb2 = queue.command_buffer().unwrap();
                cb2.compute(&steps).unwrap();
                cb2.commit();
                cb2.wait().unwrap();
            } else {
                cb.compute(&steps).unwrap();
                cb.commit();
                cb.wait().unwrap();
                gpu = gpu.max(cb.gpu_time_ns());
            }
            assert_eq!(g.get(0), SIDE * SIDE);
            if g.get(1) != SIDE * SIDE {
                stale[usize::from(fenced)] += 1;
                if !fenced {
                    seen.push(g.get(1));
                }
            }
        }
    }
    println!("RENDER->COMPUTE one command buffer: stale {}/30 (values {seen:?}), next command buffer {}/30; longest buffer {gpu} ns", stale[0], stale[1]);
}

/// Measurement (PACK-C): the other orders of one command buffer's encoders
/// over an untracked buffer, without a fence: compute then render (the
/// render pass's one fragment copies what a spinning dispatch wrote last),
/// and render then render (the second pass copies the first pass's sum).
/// Prints the stale counts; asserts only that the work ran.
#[test]
#[ignore = "requires Metal"]
fn compute_then_render_and_render_then_render() {
    use crate::render::{PassColor, Render, RenderPass};
    let _pool = Pool::new();
    let g = Gpu::new();
    let spin = g.spin(1_000_000);
    let src = format!("#include <metal_stdlib>
using namespace metal;
struct V {{ float4 p [[position]]; }};
vertex V vs(uint id [[vertex_id]]) {{ V v; float2 uv = float2((id << 1) & 2, id & 2); v.p = float4(uv * 2.0 - 1.0, 0, 1); return v; }}
fragment float4 sum(V in [[stage_in]], device atomic_uint *p [[buffer(0)]]) {{
  uint v = uint(in.p.x) * 7u + uint(in.p.y);
  for (uint i = 0; i < 20000u; ++i) {{ v = v * 1664525u + 1013904223u; }}
  atomic_fetch_add_explicit(&p[0], 1u, memory_order_relaxed);
  return float4(float(v & 255u) / 255.0, 0, 0, 1);
}}
fragment float4 copy(V in [[stage_in]], device uint *p [[buffer(0)]]) {{ p[1] = p[0]; return float4(1); }}
kernel void late(device uint *o [[buffer(0)]], constant uint &r [[buffer(1)]], uint t [[thread_position_in_grid]]) {{
  uint v = r + t;
  for (uint i = 0; i < {}u; ++i) {{ v = v * 1664525u + 1013904223u; }}
  o[64 + t] = v;
  if (t == 0) {{ o[0] = r; }}
}}", spin.iterations);
    let lib = g.device.library_msl(&src).unwrap();
    let fmt = crate::sys::WMTPixelFormat::WMTPixelFormatRGBA8Unorm;
    let sum = g.device.render_pipeline(&lib, "vs", &lib, "sum", fmt, 1).unwrap();
    let copy = g.device.render_pipeline(&lib, "vs", &lib, "copy", fmt, 1).unwrap();
    let late = g.device.compute_pipeline_from_library(&lib, "late").unwrap();
    let texture = |side: u32| g.device.new_texture(&crate::texture::TextureDescriptor {
        pixel_format: fmt, width: side, height: side, usage: crate::sys::WMTTextureUsage(4 | 1), options: crate::sys::WMTResourceOptions(0x20), ..Default::default()
    }).unwrap();
    let (big, one) = (texture(128), texture(1));
    fn pass(t: &crate::texture::Texture, side: u32) -> RenderPass<'_> {
        let mut p = RenderPass { width: side, height: side, samples: 1, array_length: 1, ..Default::default() };
        p.colors[0] = Some(PassColor { texture: t, level: 0, slice: 0, load: crate::sys::WMTLoadAction::WMTLoadActionClear, store: crate::sys::WMTStoreAction::WMTStoreActionStore, clear: [0.0; 4] });
        p
    }
    let draw = || Render::Draw { primitive_type: crate::sys::WMTPrimitiveType::WMTPrimitiveTypeTriangle, vertex_start: 0, vertex_count: 3, instance_count: 1, base_instance: 0 };
    let queue = g.device.new_queue(4).unwrap();
    let mut stale = [0u32; 2];
    for round in 1..=30u32 {
        // Compute, then render.
        g.set(0, 0);
        g.set(1, 0);
        let r = round.to_le_bytes();
        let cb = queue.command_buffer().unwrap();
        cb.compute(&[
            crate::Compute::Pipeline { pipeline: &late, threads_per_group: [SPIN_THREADS, 1, 1] },
            crate::Compute::Buffer { buffer: &g.buf, offset: 0, index: 0 },
            crate::Compute::Bytes { bytes: &r, index: 1 },
            crate::Compute::Dispatch { groups: [1, 1, 1] },
        ]).unwrap();
        cb.render_pass_with(&pass(&one, 1), &[Render::Pipeline { pipeline: &copy }, Render::FragmentBuffer { buffer: &g.buf, offset: 0, index: 0 }, draw()]).unwrap();
        cb.commit();
        cb.wait().unwrap();
        assert_eq!(g.get(0), round);
        stale[0] += u32::from(g.get(1) != round);
        // Render, then render.
        g.set(0, 0);
        g.set(1, 0);
        let cb = queue.command_buffer().unwrap();
        cb.render_pass_with(&pass(&big, 128), &[Render::Pipeline { pipeline: &sum }, Render::FragmentBuffer { buffer: &g.buf, offset: 0, index: 0 }, draw()]).unwrap();
        cb.render_pass_with(&pass(&one, 1), &[Render::Pipeline { pipeline: &copy }, Render::FragmentBuffer { buffer: &g.buf, offset: 0, index: 0 }, draw()]).unwrap();
        cb.commit();
        cb.wait().unwrap();
        assert_eq!(g.get(0), 128 * 128);
        stale[1] += u32::from(g.get(1) != 128 * 128);
    }
    println!("ENCODER ORDER one command buffer: compute->render stale {}/30, render->render stale {}/30", stale[0], stale[1]);
}

/// `CommandBuffer::serialize_encoders`: with the serial fence the same
/// encoder orders run in order (render then compute, compute then render,
/// render then render), and a blit fill then a compute copy.
#[test]
#[ignore = "requires Metal"]
fn serialized_encoders_run_in_order() {
    use crate::render::{PassColor, Render, RenderPass};
    let _pool = Pool::new();
    let g = Gpu::new();
    let spin = g.spin(1_000_000);
    let src = format!("#include <metal_stdlib>
using namespace metal;
struct V {{ float4 p [[position]]; }};
vertex V vs(uint id [[vertex_id]]) {{ V v; float2 uv = float2((id << 1) & 2, id & 2); v.p = float4(uv * 2.0 - 1.0, 0, 1); return v; }}
fragment float4 sum(V in [[stage_in]], device atomic_uint *p [[buffer(0)]]) {{
  uint v = uint(in.p.x) * 7u + uint(in.p.y);
  for (uint i = 0; i < 20000u; ++i) {{ v = v * 1664525u + 1013904223u; }}
  atomic_fetch_add_explicit(&p[0], 1u, memory_order_relaxed);
  return float4(float(v & 255u) / 255.0, 0, 0, 1);
}}
fragment float4 copy(V in [[stage_in]], device uint *p [[buffer(0)]]) {{ p[1] = p[0]; return float4(1); }}
kernel void copy0(device uint *o [[buffer(0)]]) {{ o[1] = o[0]; }}
kernel void late(device uint *o [[buffer(0)]], constant uint &r [[buffer(1)]], uint t [[thread_position_in_grid]]) {{
  uint v = r + t;
  for (uint i = 0; i < {}u; ++i) {{ v = v * 1664525u + 1013904223u; }}
  o[64 + t] = v;
  if (t == 0) {{ o[0] = r; }}
}}", spin.iterations);
    let lib = g.device.library_msl(&src).unwrap();
    let fmt = crate::sys::WMTPixelFormat::WMTPixelFormatRGBA8Unorm;
    let sum = g.device.render_pipeline(&lib, "vs", &lib, "sum", fmt, 1).unwrap();
    let rcopy = g.device.render_pipeline(&lib, "vs", &lib, "copy", fmt, 1).unwrap();
    let ccopy = g.device.compute_pipeline_from_library(&lib, "copy0").unwrap();
    let late = g.device.compute_pipeline_from_library(&lib, "late").unwrap();
    let texture = |side: u32| g.device.new_texture(&crate::texture::TextureDescriptor {
        pixel_format: fmt, width: side, height: side, usage: crate::sys::WMTTextureUsage(4 | 1), options: crate::sys::WMTResourceOptions(0x20), ..Default::default()
    }).unwrap();
    let (big, one) = (texture(128), texture(1));
    fn pass(t: &crate::texture::Texture, side: u32) -> RenderPass<'_> {
        let mut p = RenderPass { width: side, height: side, samples: 1, array_length: 1, ..Default::default() };
        p.colors[0] = Some(PassColor { texture: t, level: 0, slice: 0, load: crate::sys::WMTLoadAction::WMTLoadActionClear, store: crate::sys::WMTStoreAction::WMTStoreActionStore, clear: [0.0; 4] });
        p
    }
    let draw = || Render::Draw { primitive_type: crate::sys::WMTPrimitiveType::WMTPrimitiveTypeTriangle, vertex_start: 0, vertex_count: 3, instance_count: 1, base_instance: 0 };
    let render_sum = |cb: &CommandBuffer| cb.render_pass_with(&pass(&big, 128), &[Render::Pipeline { pipeline: &sum }, Render::FragmentBuffer { buffer: &g.buf, offset: 0, index: 0 }, draw()]).unwrap();
    let render_copy = |cb: &CommandBuffer| cb.render_pass_with(&pass(&one, 1), &[Render::Pipeline { pipeline: &rcopy }, Render::FragmentBuffer { buffer: &g.buf, offset: 0, index: 0 }, draw()]).unwrap();
    let compute_copy = |cb: &CommandBuffer| cb.compute(&[
        crate::Compute::Pipeline { pipeline: &ccopy, threads_per_group: [1, 1, 1] },
        crate::Compute::Buffer { buffer: &g.buf, offset: 0, index: 0 },
        crate::Compute::Dispatch { groups: [1, 1, 1] },
    ]).unwrap();
    let queue = g.device.new_queue(4).unwrap();
    let mut stale = [0u32; 4];
    for round in 1..=20u32 {
        let fresh = || {
            let cb = queue.command_buffer().unwrap();
            cb.serialize_encoders(crate::events::Fence::new(&g.device).unwrap());
            g.set(0, 0);
            g.set(1, 0);
            cb
        };
        let finish = |cb: CommandBuffer, want: u32, k: usize, stale: &mut [u32; 4]| {
            cb.commit();
            cb.wait().unwrap();
            assert_eq!(g.get(0), want, "order {k}");
            stale[k] += u32::from(g.get(1) != want);
        };
        // Render, then compute.
        let cb = fresh();
        render_sum(&cb);
        compute_copy(&cb);
        finish(cb, 128 * 128, 0, &mut stale);
        // Compute, then render.
        let cb = fresh();
        let r = round.to_le_bytes();
        cb.compute(&[
            crate::Compute::Pipeline { pipeline: &late, threads_per_group: [SPIN_THREADS, 1, 1] },
            crate::Compute::Buffer { buffer: &g.buf, offset: 0, index: 0 },
            crate::Compute::Bytes { bytes: &r, index: 1 },
            crate::Compute::Dispatch { groups: [1, 1, 1] },
        ]).unwrap();
        render_copy(&cb);
        finish(cb, round, 1, &mut stale);
        // Render, then render.
        let cb = fresh();
        render_sum(&cb);
        render_copy(&cb);
        finish(cb, 128 * 128, 2, &mut stale);
        // Render (spinning, on word 2), blit fill of word 0, compute copy.
        let cb = fresh();
        render_sum(&cb);
        {
            let mut blit = cb.blit_encoder().unwrap();
            blit.fill_buffer(&g.buf, 0, 4, (round & 0x7f) as u8);
            blit.finish();
        }
        compute_copy(&cb);
        let want = u32::from_le_bytes([(round & 0x7f) as u8; 4]);
        finish(cb, want, 3, &mut stale);
    }
    println!("SERIALIZED encoders: stale render->compute {}, compute->render {}, render->render {}, render->blit->compute {} (of 20 each)", stale[0], stale[1], stale[2], stale[3]);
    assert_eq!(stale, [0; 4]);
}

// --- MVI-009: what segments keep (a title fence's reference) -------------

/// A kept object as the backend's fence reference behaves: its last drop
/// "destroys the fence", which forgets the fence's timeline state from
/// whichever thread drops it, and then counts the drop.
struct Probe {
    dropped: Arc<Dropped>,
    forget: Option<(std::sync::Weak<Inner>, FenceId)>,
}

/// A probe's drops, and a condition to wait for them on. A `drain` that
/// returns does not by itself mean every thread is done with what it held
/// (a stopped timeline answers as soon as it sees the stop, while the
/// encoder may still be discarding and a completion thread finishing), so
/// tests wait for the drop itself.
#[derive(Default)]
struct Dropped {
    n: Mutex<u64>,
    changed: Condvar,
}

impl Dropped {
    fn count(&self) -> u64 {
        *lock(&self.n)
    }

    /// Waits up to `timeout` for `n` drops; the count then.
    fn wait_for(&self, n: u64, timeout: Duration) -> u64 {
        let guard = lock(&self.n);
        let (guard, _) = self
            .changed
            .wait_timeout_while(guard, timeout, |d| *d < n)
            .unwrap_or_else(|e| e.into_inner());
        *guard
    }
}

impl Drop for Probe {
    fn drop(&mut self) {
        // Forget first: a test that saw the drop sees the state gone.
        if let Some((inner, fence)) = &self.forget
            && let Some(inner) = inner.upgrade()
        {
            inner.forget_fence(*fence);
        }
        *lock(&self.dropped.n) += 1;
        self.dropped.changed.notify_all();
    }
}

/// Why `t` stopped, once that is published. `fault` marks the timeline
/// stopped before it stores the reason, so a drain may report the stop
/// while `stopped()` still reads an empty reason; waits up to `timeout`
/// for it (every fault gives one).
fn stop_reason(t: &Timeline, timeout: Duration) -> String {
    let until = Instant::now() + timeout;
    loop {
        match t.stopped() {
            Some(r) if !r.is_empty() => return r,
            _ if Instant::now() >= until => return t.stopped().unwrap_or_default(),
            _ => std::thread::sleep(Duration::from_millis(1)),
        }
    }
}

/// A probe for `t` that forgets `fence` when it goes, and its drops.
fn probe(t: &Timeline, fence: Option<FenceId>) -> (Probe, Arc<Dropped>) {
    let dropped = Arc::new(Dropped::default());
    (
        Probe {
            dropped: dropped.clone(),
            forget: fence.map(|f| (Arc::downgrade(&t.inner), f)),
        },
        dropped,
    )
}

/// The interleaving MVI-009's review named: on the asynchronous path the
/// command buffer is handed to its completion thread and committed before
/// the encoder records what it signals (`Encoder::enqueued`). The test
/// holds the encoder in that window until the completion thread has
/// finished the command buffer (its queue has nothing in flight; the
/// completion drops its share of the kept objects before that). The kept
/// object must still be alive there: the encoder's share keeps it until
/// its bookkeeping is done. Had it gone, the fence's state would be
/// forgotten and then raised by that bookkeeping, for whatever fence was
/// made at the address meanwhile.
#[test]
#[ignore = "requires Metal"]
fn kept_objects_outlive_the_bookkeeping_after_commit() {
    let _pool = Pool::new();
    let g = Gpu::new();
    let t = g.timeline(cfg(false));
    let (p, dropped) = probe(&t, Some(F0));
    let in_window = Arc::new(Mutex::new(None::<(u32, u64)>));
    {
        let (in_window, dropped) = (in_window.clone(), dropped.clone());
        *lock(&t.inner.after_commit) = Some(Box::new(move |inner, q| {
            let until = Instant::now() + SECOND;
            let mut left = lock(&inner.queues[q].in_flight).0;
            while left > 0 && Instant::now() < until {
                std::thread::sleep(Duration::from_millis(1));
                left = lock(&inner.queues[q].in_flight).0;
            }
            lock(&in_window).get_or_insert((left, dropped.count()));
        }));
    }
    t.submit(
        0,
        vec![
            Segment::new("signals", Work::Compute(vec![g.add(1, 0, 1)]))
                .signal(F0, 1)
                .keep(p),
        ],
    )
    .unwrap();
    assert!(t.drain(SECOND).unwrap(), "everything ran");
    let seen = lock(&in_window).expect("the commit window was reached");
    assert_eq!(
        seen,
        (0, 0),
        "completed with the kept object alive (in flight, drops)"
    );
    assert_eq!(
        dropped.wait_for(1, SECOND),
        1,
        "dropped once, after the bookkeeping"
    );
    // The last drop forgot the fence after the bookkeeping, so nothing
    // re-created or raised its state.
    assert!(!lock(&t.inner.fences).contains_key(&F0));
    assert!(t.stopped().is_none());
}

/// Kept objects are dropped exactly once, after their segment is done:
/// a completed command buffer (async and sync), a wait released from the
/// CPU, host work (alive while it runs and its signals are given), and a
/// wait nothing meets (discarded by the watchdog's stop, never run). Each
/// drop forgets a fence from the
/// thread that drops it (completion, encoder) without deadlock.
#[test]
#[ignore = "requires Metal"]
fn kept_objects_retire_once_when_done() {
    let _pool = Pool::new();
    let g: &'static Gpu = Box::leak(Box::new(Gpu::new()));
    for sync in [false, true] {
        let t = g.timeline(cfg(sync));
        let (p, done) = probe(&t, Some(F0));
        t.submit(
            0,
            vec![
                Segment::new("gpu", Work::Compute(vec![g.add(1, 0, 1)]))
                    .signal(F0, 1)
                    .keep(p),
            ],
        )
        .unwrap();
        assert!(t.drain(SECOND).unwrap());
        assert_eq!(done.wait_for(1, SECOND), 1, "sync {sync}: completed");
        assert_eq!(
            t.fence_value(F0),
            0,
            "sync {sync}: forgotten once the segment was done"
        );
    }
    let t = g.timeline(cfg(false));
    let (p, held) = probe(&t, Some(F1));
    t.submit(
        0,
        vec![Segment::new("waits", Work::None).wait_fence(F1, 2).keep(p)],
    )
    .unwrap();
    assert!(!t.drain(SECOND).unwrap(), "held on the CPU");
    assert_eq!(held.count(), 0, "a held segment keeps its objects");
    t.cpu_signal(F1, 2).unwrap();
    assert!(t.drain(SECOND).unwrap());
    assert_eq!(
        held.wait_for(1, SECOND),
        1,
        "released by the CPU signal, then done"
    );
    let (p, host) = probe(&t, Some(F0));
    let during = Arc::new(AtomicU64::new(u64::MAX));
    let (h, d) = (host.clone(), during.clone());
    t.submit(
        0,
        vec![
            Segment::new(
                "host",
                Work::Host(Box::new(move || {
                    d.store(h.count(), Ordering::Release);
                    true
                })),
            )
            .signal(F0, 3)
            .keep(p),
        ],
    )
    .unwrap();
    assert!(t.drain(SECOND).unwrap());
    assert_eq!(
        during.load(Ordering::Acquire),
        0,
        "alive while the host work ran"
    );
    assert_eq!(host.wait_for(1, SECOND), 1, "host work: after its signals");
    assert!(t.stopped().is_none());
    let t = g.timeline(Config { watchdog_ms: 100, ..cfg(false) });
    let (p, never) = probe(&t, None);
    t.submit(
        0,
        vec![Segment::new("never", Work::None).wait_fence(F1, 99).keep(p)],
    )
    .unwrap();
    assert!(stop_reason(&t, SECOND).contains("watchdog"));
    assert_eq!(
        never.wait_for(1, SECOND),
        1,
        "discarded by the watchdog's stop, never run"
    );
}

/// Segments that never run drop what they keep once: discarded by a stop,
/// refused by `submit` after it, a command buffer whose encoding failed,
/// one whose `prepare` hook failed, and one whose completion thread exits
/// with it unfinished (the injected exit drops the received flight; the
/// encoder's share goes after its commit). No deadlock when that drop
/// forgets a fence. Each drop is waited for ([`Dropped::wait_for`]): a
/// drain reports the stop as soon as it sees it, not once the encoder has
/// discarded or a completion thread has finished. (A failed hand-over,
/// `send` to a completion thread already gone, drops the same shares
/// outside the commit lock; it is not reachable deterministically: the
/// thread's exit stops submission first.)
#[test]
#[ignore = "requires Metal"]
fn kept_objects_retire_once_when_dropped() {
    let _pool = Pool::new();
    let g = Gpu::new();
    // Stop with a segment held at a wait, then a refused submission.
    let t = g.timeline(cfg(false));
    let (p, discarded) = probe(&t, Some(F0));
    t.submit(
        0,
        vec![Segment::new("held", Work::None).wait_fence(F0, 5).keep(p)],
    )
    .unwrap();
    assert!(!t.drain(SECOND).unwrap());
    t.stop("test");
    assert!(t.drain(SECOND).is_err());
    assert_eq!(discarded.wait_for(1, SECOND), 1, "discarded by the stop");
    let (p, refused) = probe(&t, Some(F0));
    assert!(
        t.submit(
            0,
            vec![Segment::new("late", Work::None).signal(F0, 6).keep(p)]
        )
        .is_err()
    );
    assert_eq!(
        refused.wait_for(1, SECOND),
        1,
        "refused: dropped by the caller"
    );
    // Encoding fails.
    let t = g.timeline(cfg(false));
    let (p, failed) = probe(&t, Some(F0));
    let encode = Work::Encode {
        ring_bytes: 0,
        groups: 1,
        encode: Box::new(|_: &mut Encoding<'_>| Err(Error("injected encode failure".into()))),
    };
    t.submit(0, vec![Segment::new("bad", encode).signal(F0, 1).keep(p)])
        .unwrap();
    assert!(t.drain(SECOND).is_err());
    assert!(stop_reason(&t, SECOND).contains("encoding failed"));
    assert_eq!(failed.wait_for(1, SECOND), 1, "encoding failed");
    // `prepare` fails.
    let hooks = Hooks {
        prepare: Box::new(|| false),
        ..Hooks::default()
    };
    let t = Timeline::new(g.device.clone(), cfg(false), hooks).unwrap();
    let (p, unprepared) = probe(&t, Some(F0));
    t.submit(
        0,
        vec![
            Segment::new("unprepared", Work::Compute(vec![g.add(1, 0, 1)]))
                .signal(F0, 1)
                .keep(p),
        ],
    )
    .unwrap();
    assert!(t.drain(SECOND).is_err());
    assert_eq!(unprepared.wait_for(1, SECOND), 1, "prepare failed");
    // The completion thread exits holding the second command buffer.
    let mut c = cfg(false);
    c.faults.completion_exits_after = Some((0, 1));
    let t = g.timeline(c);
    let (p, first) = probe(&t, Some(F0));
    t.submit(
        0,
        vec![
            Segment::new("one", Work::Compute(vec![g.add(1, 0, 1)]))
                .signal(F0, 1)
                .keep(p),
        ],
    )
    .unwrap();
    assert!(t.drain(SECOND).unwrap());
    assert_eq!(first.wait_for(1, SECOND), 1);
    let (p, lost) = probe(&t, Some(F0));
    t.submit(
        0,
        vec![
            Segment::new("two", Work::Compute(vec![g.add(2, 0, 1)]))
                .signal(F0, 2)
                .keep(p),
        ],
    )
    .unwrap();
    assert!(t.drain(SECOND).is_err());
    assert!(stop_reason(&t, SECOND).contains("completion thread of queue 0"));
    assert_eq!(lost.wait_for(1, SECOND), 1, "never completed: dropped once");
}

/// MVI-009 I1 on the timeline: a fence id forgotten (its fence destroyed)
/// starts fresh, so a fence given the same address later does not inherit
/// the old one's signalled value: its wait is held until its own signal.
#[test]
#[ignore = "requires Metal"]
fn forgotten_fence_starts_fresh() {
    let _pool = Pool::new();
    let g = Gpu::new();
    g.set(0, 4);
    let t = g.timeline(cfg(false));
    t.submit(
        1,
        vec![Segment::new("old", Work::Compute(vec![g.add(2, 0, 0)])).signal(F0, 5)],
    )
    .unwrap();
    assert!(t.drain(SECOND).unwrap());
    assert_eq!(t.fence_value(F0), 5);
    t.forget_fence(F0);
    assert_eq!(t.fence_value(F0), 0);
    t.submit(
        0,
        vec![Segment::new("new waits", Work::Compute(vec![g.add(1, 0, 1)])).wait_fence(F0, 1)],
    )
    .unwrap();
    assert!(
        !t.drain(SECOND).unwrap(),
        "held: nothing signalled the new fence"
    );
    assert_eq!(t.stats().committed[0], 0);
    t.cpu_signal(F0, 1).unwrap();
    assert!(t.drain(SECOND).unwrap());
    assert_eq!(g.get(1), 5);
}


/// Metal objects moved into `Work::Encode` closures (each used by one
/// thread at a time).
struct Owned<T>(T);
// SAFETY: see above.
unsafe impl<T> Send for Owned<T> {}

/// Render and compute pipelines over `Gpu::buf` for the LAT-1 tests.
struct Passes {
    sum: crate::render::RenderPipeline,
    rcopy: crate::render::RenderPipeline,
    rinc: crate::render::RenderPipeline,
    copy12: ComputePipeline,
    cinc: ComputePipeline,
    big: crate::texture::Texture,
    one: crate::texture::Texture,
}

impl Passes {
    fn new(g: &Gpu) -> Arc<Owned<Passes>> {
        let src = "#include <metal_stdlib>
using namespace metal;
struct V { float4 p [[position]]; };
vertex V vs(uint id [[vertex_id]]) { V v; float2 uv = float2((id << 1) & 2, id & 2); v.p = float4(uv * 2.0 - 1.0, 0, 1); return v; }
fragment float4 sum(V in [[stage_in]], device atomic_uint *p [[buffer(0)]]) {
  uint v = uint(in.p.x) * 7u + uint(in.p.y);
  for (uint i = 0; i < 20000u; ++i) { v = v * 1664525u + 1013904223u; }
  atomic_fetch_add_explicit(&p[0], 1u, memory_order_relaxed);
  return float4(float(v & 255u) / 255.0, 0, 0, 1);
}
fragment float4 copy(V in [[stage_in]], device uint *p [[buffer(0)]]) { p[1] = p[0]; return float4(1); }
fragment float4 inc(V in [[stage_in]], device uint *p [[buffer(0)]]) { p[10] = p[10] + 1u; return float4(1); }
kernel void copy12(device uint *o [[buffer(0)]]) { o[2] = o[1]; }
kernel void cinc(device uint *o [[buffer(0)]]) { o[10] = o[10] + 1u; }";
        let lib = g.device.library_msl(src).unwrap();
        let fmt = crate::sys::WMTPixelFormat::WMTPixelFormatRGBA8Unorm;
        let texture = |side: u32| g.device.new_texture(&crate::texture::TextureDescriptor {
            pixel_format: fmt, width: side, height: side, usage: crate::sys::WMTTextureUsage(4 | 1), options: crate::sys::WMTResourceOptions(0x20), ..Default::default()
        }).unwrap();
        Arc::new(Owned(Passes {
            sum: g.device.render_pipeline(&lib, "vs", &lib, "sum", fmt, 1).unwrap(),
            rcopy: g.device.render_pipeline(&lib, "vs", &lib, "copy", fmt, 1).unwrap(),
            rinc: g.device.render_pipeline(&lib, "vs", &lib, "inc", fmt, 1).unwrap(),
            copy12: g.device.compute_pipeline_from_library(&lib, "copy12").unwrap(),
            cinc: g.device.compute_pipeline_from_library(&lib, "cinc").unwrap(),
            big: texture(128),
            one: texture(1),
        }))
    }
}

/// What a LAT-1 test command buffer encodes (each a `Work::Encode` segment:
/// a command buffer of its own).
#[derive(Clone, Copy)]
enum Step {
    /// 128x128 spinning fragments: `p[0] += 16384`.
    Sum,
    /// One fragment: `p[1] = p[0]`.
    RenderCopy,
    /// One fragment: `p[10] += 1`.
    RenderInc,
    /// A compute pass: `p[2] = p[1]`.
    ComputeCopy,
    /// A compute pass: `p[10] += 1`.
    ComputeInc,
    /// A blit: `p[5] = p[0]`.
    BlitCopy,
}

fn encode_step(p: &Arc<Owned<Passes>>, buf: &Buffer, step: Step) -> Segment {
    use crate::render::{PassColor, Render, RenderPass};
    let p = p.clone();
    let buf = Owned(buf.clone());
    Segment::new("lat step", Work::Encode { ring_bytes: 0, groups: 1, encode: Box::new(move |e: &mut Encoding<'_>| {
        let (p, buf) = (&p.0, &buf.0);
        fn pass(t: &crate::texture::Texture, side: u32) -> RenderPass<'_> {
            let mut r = RenderPass { width: side, height: side, samples: 1, array_length: 1, ..Default::default() };
            r.colors[0] = Some(PassColor { texture: t, level: 0, slice: 0, load: crate::sys::WMTLoadAction::WMTLoadActionClear, store: crate::sys::WMTStoreAction::WMTStoreActionStore, clear: [0.0; 4] });
            r
        }
        let draw = Render::Draw { primitive_type: crate::sys::WMTPrimitiveType::WMTPrimitiveTypeTriangle, vertex_start: 0, vertex_count: 3, instance_count: 1, base_instance: 0 };
        let render = |pso: &crate::render::RenderPipeline, t: &crate::texture::Texture, side: u32| {
            e.cb.render_pass_with(&pass(t, side), &[Render::Pipeline { pipeline: pso }, Render::FragmentBuffer { buffer: buf, offset: 0, index: 0 }, draw])
        };
        let compute = |pso: &ComputePipeline| e.cb.compute(&[
            crate::Compute::Pipeline { pipeline: pso, threads_per_group: [1, 1, 1] },
            crate::Compute::Buffer { buffer: buf, offset: 0, index: 0 },
            crate::Compute::Dispatch { groups: [1, 1, 1] },
        ]);
        match step {
            Step::Sum => render(&p.sum, &p.big, 128),
            Step::RenderCopy => render(&p.rcopy, &p.one, 1),
            Step::RenderInc => render(&p.rinc, &p.one, 1),
            Step::ComputeCopy => compute(&p.copy12),
            Step::ComputeInc => compute(&p.cinc),
            Step::BlitCopy => {
                let mut blit = e.cb.blit_encoder()?;
                blit.copy_buffer(buf, 0, buf, 5 * 4, 4);
                blit.finish();
                Ok(())
            }
        }
    }) })
}

/// LAT-1: render, compute and blit command buffers of one queue, each
/// reading what the one before wrote (untracked memory), run in order when
/// chained by the queue's fence instead of the chain event; a signal-only
/// command buffer after them still waits for all of them (its late chain
/// event wait) before another queue's GPU wait lets a reader go.
#[test]
#[ignore = "requires Metal"]
fn fence_chain_orders_mixed_command_buffers() {
    let _pool = Pool::new();
    let g = Gpu::new();
    let p = Passes::new(&g);
    const ROUNDS: u64 = 10;
    {
        let t = g.timeline(Config { max_in_flight: 8, max_segments_per_cb: 1, ..cfg(false) });
        for round in 1..=ROUNDS {
            for i in [0, 1, 2, 5, 6] {
                g.set(i, 0);
            }
            let segs = [Step::Sum, Step::RenderCopy, Step::ComputeCopy, Step::Sum, Step::BlitCopy].map(|s| encode_step(&p, &g.buf, s));
            let mut segs: Vec<Segment> = segs.into_iter().collect();
            segs.push(Segment::new("signal", Work::None).signal(F0, round));
            t.submit(0, segs).unwrap();
            t.submit(1, vec![Segment::new("reader", Work::Compute(vec![g.add(6, 5, 0)])).wait_fence(F0, round)]).unwrap();
            assert!(t.drain(SECOND).unwrap(), "everything ran");
            let got = [0, 1, 2, 5, 6].map(|i| g.get(i));
            assert_eq!(got, [32768, 16384, 16384, 32768, 32768], "round {round}: p[0], p[1], p[2], p[5], p[6]");
        }
        let s = t.stats();
        println!(
            "fence chain: committed {:?} chain_waits_skipped {} chain_waits_late {} gpu_fence_waits {} cpu_held {} encoder_fences {}",
            s.committed, s.chain_waits_skipped, s.chain_waits_late, s.gpu_fence_waits, s.cpu_held, s.encoder_fences
        );
        assert!(t.stopped().is_none());
        assert_eq!(s.committed[0], 6 * ROUNDS);
        // Steps 2-5 by the fence, the signal-only one late, every round.
        assert!(s.chain_waits_skipped >= 5 * ROUNDS, "{}", s.chain_waits_skipped);
        assert_eq!(s.chain_waits_late, ROUNDS);
    }
}

/// P1: with serialized encoders, closures (render, compute, blit) and a
/// signal share one command buffer with what follows; the order holds
/// (each step reads what the one before wrote) and another queue's GPU
/// wait for the signal lets its reader see everything before it.
#[test]
#[ignore = "requires Metal"]
fn serialized_closures_and_signals_share_a_command_buffer() {
    let _pool = Pool::new();
    let g = Gpu::new();
    let p = Passes::new(&g);
    const ROUNDS: u64 = 10;
    let t = g.timeline(Config { max_in_flight: 8, max_segments_per_cb: 16, ..cfg(false) });
    for round in 1..=ROUNDS {
        for i in [0, 1, 2, 5, 6] {
            g.set(i, 0);
        }
        let segs = [Step::Sum, Step::RenderCopy, Step::ComputeCopy, Step::Sum, Step::BlitCopy].map(|s| encode_step(&p, &g.buf, s));
        let mut segs: Vec<Segment> = segs.into_iter().collect();
        segs.push(Segment::new("signal", Work::None).signal(F0, round));
        t.submit(0, segs).unwrap();
        t.submit(1, vec![Segment::new("reader", Work::Compute(vec![g.add(6, 5, 0)])).wait_fence(F0, round)]).unwrap();
        assert!(t.drain(SECOND).unwrap(), "everything ran");
        let got = [0, 1, 2, 5, 6].map(|i| g.get(i));
        assert_eq!(got, [32768, 16384, 16384, 32768, 32768], "round {round}: p[0], p[1], p[2], p[5], p[6]");
    }
    let s = t.stats();
    println!("serialized sharing: committed {:?} encoder_fences {}", s.committed, s.encoder_fences);
    assert!(t.stopped().is_none());
    assert_eq!(s.committed[0], ROUNDS, "one command buffer a round on queue 0");
}

/// LAT-1 measurement: GPU idle between consecutive command buffers of one
/// queue that are all committed before the first runs (many in flight):
/// tiny render, compute and blit command buffers, chained by the chain
/// event and by the queue's fence. Prints the gaps; asserts the order (an
/// increment per command buffer: none lost).
#[test]
#[ignore = "requires Metal"]
fn fence_chain_gaps_between_command_buffers() {
    let _pool = Pool::new();
    let g = Gpu::new();
    let p = Passes::new(&g);
    const N: usize = 96;
    let mut p50s = Vec::new();
    for all in [true, true] {
        g.set(10, 0);
        let t = g.timeline(Config { max_in_flight: 16, max_segments_per_cb: 1, ..cfg(false) });
        // The first command buffer spins so the others are committed behind it.
        let mut segs = vec![encode_step(&p, &g.buf, Step::Sum)];
        for i in 0..N {
            segs.push(match i % 3 {
                0 => encode_step(&p, &g.buf, Step::RenderInc),
                1 => encode_step(&p, &g.buf, Step::ComputeInc),
                _ => encode_step(&p, &g.buf, Step::RenderInc),
            });
        }
        t.submit(0, segs).unwrap();
        assert!(t.drain(SECOND).unwrap(), "everything ran");
        assert_eq!(g.get(10), N as u32, "all {all}: one increment per command buffer");
        let s = t.stats();
        let mut iv: Vec<_> = s.intervals.iter().filter(|i| i.queue == 0 && i.gpu_end > i.gpu_start).collect();
        iv.sort_by_key(|i| i.seq);
        let mut gaps: Vec<i64> = iv.windows(2).filter(|w| w[1].seq == w[0].seq + 1).map(|w| w[1].gpu_start as i64 - w[0].gpu_end as i64).collect();
        gaps.sort_unstable();
        let at = |q: f64| gaps.get(((gaps.len().saturating_sub(1)) as f64 * q) as usize).copied().unwrap_or(0) / 1000;
        let busy: u64 = iv.iter().map(|i| i.gpu_end - i.gpu_start).sum();
        let span = iv.last().map_or(0, |l| l.gpu_end) - iv.first().map_or(0, |f| f.gpu_start);
        println!(
            "LAT gaps fence_chain_all {all}: {} gaps, p10 {} p50 {} p90 {} us; busy {} us of {} us; max_in_flight {:?} chain_waits_skipped {}",
            gaps.len(), at(0.1), at(0.5), at(0.9), busy / 1000, span / 1000, s.max_in_flight, s.chain_waits_skipped
        );
        p50s.push((all, at(0.5)));
        assert!(t.stopped().is_none());
    }
    println!("LAT gaps p50 (us) by fence_chain_all: {p50s:?}");
}

/// M3 asynchronous present: `settle` returns once everything given is
/// committed, while the GPU is still busy with it (here: blocked on an event
/// nothing has signalled yet); `drain` would not. A command buffer on another
/// queue that waits for every mark runs only after that work.
#[test]
#[ignore = "requires Metal"]
fn settle_returns_once_committed_and_marks_order_a_later_command_buffer() {
    let _pool = Pool::new();
    let g = Gpu::new();
    let gate = SharedEvent::new(&g.device).unwrap();
    let g2 = gate.clone();
    let t = g.timeline(Config { hang_ms: 5000, ..cfg(false) });
    t.submit(0, vec![Segment::new("blocked", Work::Encode {
        ring_bytes: 0,
        groups: 0,
        encode: Box::new(move |e| {
            e.cb.encode_wait(&g2, 1);
            Ok(())
        }),
    })])
    .unwrap();
    let start = Instant::now();
    assert!(t.settle(SECOND).unwrap(), "everything was committed");
    assert!(start.elapsed() < Duration::from_millis(900), "settle waited for the GPU");
    assert_eq!(t.in_flight()[0], 1, "the blocked command buffer is still in flight");
    let marks = t.marks();
    assert_eq!(marks[0].1, 1);
    // The "present": another queue, after every mark.
    let after = SharedEvent::new(&g.device).unwrap();
    let queue = g.device.new_queue(1).unwrap();
    let cb = queue.command_buffer().unwrap();
    for (event, value) in &marks {
        cb.encode_wait(event, *value);
    }
    cb.encode_signal(&after, 1);
    cb.commit();
    std::thread::sleep(Duration::from_millis(100));
    assert_eq!(after.signaled_value(), 0, "the present ran before the work it follows");
    gate.signal(1);
    assert!(after.wait_until_signaled(1, 2000), "the present never ran");
    assert!(t.drain(SECOND).unwrap());
}

/// A memory value a tracked write brought to 5 (the tag event stands at 5),
/// then lowered by a write the timeline does not see (the title's CPU, a
/// shader). A `>=5` wait must stay held on the CPU, not go to the GPU on the
/// event already at 5 (it passed at once, before this frame's producer);
/// the next tracked write of 5 releases it.
#[test]
#[ignore = "requires Metal"]
fn a_value_lowered_by_an_untracked_write_is_held_on_the_cpu() {
    let _pool = Pool::new();
    let g = Gpu::new();
    g.set(0, 4);
    let t = g.timeline(cfg(false));
    let memory = Arc::new(AtomicU64::new(0));
    let mw = memory.clone();
    let mut first = Segment::new("producer, last frame", Work::Compute(vec![g.add(3, 0, 0)]))
        .write(Some((0x7b0, 5)), move || mw.store(5, Ordering::Release));
    first.source_queue = Some(0xb);
    t.submit(1, vec![first]).unwrap();
    assert!(t.drain(SECOND).unwrap());
    // Untracked: the title resets the value.
    memory.store(0, Ordering::Release);
    let m = memory.clone();
    let mut reader = Segment::new("reader", Work::Compute(vec![g.add(1, 0, 1)]))
        .wait_tag(0x7b0, 5, true, Arc::new(move || m.load(Ordering::Acquire) >= 5));
    reader.source_queue = Some(0xa);
    t.submit(0, vec![reader]).unwrap();
    let d = t.drain_frame(SECOND).unwrap();
    assert!(!d.done && d.held == [(0, Some(0xa))], "held, not passed on the GPU: {d:?}");
    std::thread::sleep(Duration::from_millis(20));
    let s = t.stats();
    assert_eq!((s.committed[0], s.gpu_tag_waits, s.stale_label_holds), (0, 0, 1), "{s:?}");
    assert_eq!(g.get(1), 0);
    // This frame's producer.
    let mw = memory.clone();
    let mut second = Segment::new("producer", Work::Compute(vec![g.add(3, 0, 0)]))
        .write(Some((0x7b0, 5)), move || mw.store(5, Ordering::Release));
    second.source_queue = Some(0xb);
    t.submit(1, vec![second]).unwrap();
    assert!(t.drain(SECOND).unwrap(), "the new write released it");
    assert_eq!(g.get(1), 5);
    let ledger = t.ledger();
    assert!(ledger.contains("stale=1") && ledger.contains("open=0"), "{ledger}");
    let graph = t.wait_graph();
    assert!(graph.contains("[0xa <- q1:0xb memory:0x7b0 stale=1 held_ms="), "{graph}");
    assert!(t.stopped().is_none());
}

/// The wait graph names who wrote what each title queue waited for and how
/// the waits passed: on the GPU behind a committed write, met at once, held
/// for a CPU signal.
#[test]
#[ignore = "requires Metal"]
fn wait_graph_names_writers() {
    let _pool = Pool::new();
    let g = Gpu::new();
    g.set(0, 1);
    let spin = g.spin(1_000_000);
    let t = g.timeline(cfg(false));
    let memory = Arc::new(AtomicU64::new(0));
    let mw = memory.clone();
    let mut producer = Segment::new("producer", Work::Compute(vec![g.spin_item(&spin, 64, 3), ComputeItem::Barrier, g.spin_item(&spin, 64, 4), ComputeItem::Barrier, g.add(1, 0, 1)]))
        .write(Some((0x7b1, 5)), move || mw.store(5, Ordering::Release));
    producer.source_queue = Some(0xb);
    t.submit(1, vec![producer]).unwrap();
    let m = memory.clone();
    let mut reader = Segment::new("reader", Work::Compute(vec![g.add(2, 1, 10)]))
        .wait_tag(0x7b1, 5, true, Arc::new(move || m.load(Ordering::Acquire) >= 5));
    reader.source_queue = Some(0xa);
    t.submit(0, vec![reader]).unwrap();
    assert!(t.drain(SECOND).unwrap());
    assert_eq!(g.get(2), 12);
    let mut held = Segment::new("fence reader", Work::Compute(vec![g.add(4, 0, 1)])).wait_fence(F0, 2);
    held.source_queue = Some(0xa);
    t.submit(0, vec![held]).unwrap();
    assert!(!t.drain(SECOND).unwrap());
    t.cpu_signal(F0, 2).unwrap();
    assert!(t.drain(SECOND).unwrap());
    let graph = t.wait_graph();
    println!("graph: {graph}");
    // The reader went to the GPU, found it met, or (looked at before the
    // producer was committed) was held until the tracked write came: the
    // writer is named either way.
    assert!(["gpu=1]", "met=1]", "held_tracked=1 ", "held_gpu=1 "].iter().any(|how| graph.contains(&format!("[0xa <- q1:0xb memory:0x7b1 {how}"))), "{graph}");
    assert!(graph.contains("[0xa <- cpu fence:0xf0 held_tracked=1 held_ms="), "{graph}");
}

/// Batching: a wait whose value comes from a tracked bottom-of-pipe write
/// another queue has committed (not completed) is a GPU wait: the reader's
/// command buffer is committed before the writer finished and still reads
/// what the writer wrote. A few rounds; one must have needed the GPU wait.
#[test]
#[ignore = "requires Metal"]
fn gpu_side_wait_orders_writer_and_reader_across_queues() {
    let _pool = Pool::new();
    let g = Gpu::new();
    let spin = g.spin(1_000_000);
    let mut hows = Vec::new();
    for round in 0..5u32 {
        g.set(0, 3);
        g.set(1, 0);
        g.set(2, 0);
        let t = g.timeline(cfg(false));
        let memory = Arc::new(AtomicU64::new(0));
        let mw = memory.clone();
        let mut items = Vec::new();
        for k in 0..6 {
            items.push(g.spin_item(&spin, 64, 3 + k));
            items.push(ComputeItem::Barrier);
        }
        items.push(g.add(1, 0, 1));
        let mut writer = Segment::new("writer", Work::Compute(items)).write(Some((0x7c0, 5)), move || mw.store(5, Ordering::Release));
        writer.source_queue = Some(0xb);
        t.submit(1, vec![writer]).unwrap();
        let start = Instant::now();
        while t.stats().committed[1] == 0 && start.elapsed() < SECOND {
            std::thread::yield_now();
        }
        let m = memory.clone();
        let mut reader = Segment::new("reader", Work::Compute(vec![g.add(2, 1, 10)]))
            .wait_tag(0x7c0, 5, true, Arc::new(move || m.load(Ordering::Acquire) >= 5));
        reader.source_queue = Some(0xa);
        t.submit(0, vec![reader]).unwrap();
        assert!(t.drain(SECOND).unwrap(), "everything ran");
        assert_eq!((g.get(1), g.get(2)), (4, 14), "round {round}: the reader saw the writer's result");
        let s = t.stats();
        let graph = t.wait_graph();
        println!("round {round}: gpu_tag_waits={} cpu_held={} graph {graph}", s.gpu_tag_waits, s.cpu_held);
        assert!(graph.contains("[0xa <- q1:0xb memory:0x7c0"), "{graph}");
        assert!(t.stopped().is_none());
        hows.push(s.gpu_tag_waits);
        if s.gpu_tag_waits == 1 {
            assert!(graph.contains("memory:0x7c0 gpu=1]"), "{graph}");
            return;
        }
    }
    panic!("no round needed a GPU wait: {hows:?}");
}

/// A value the title writes from the CPU (no tracked writer) still holds
/// its reader on the CPU, never on the GPU; what is behind the reader in
/// its FIFO waits too, and the wait graph names no writer.
#[test]
#[ignore = "requires Metal"]
fn a_cpu_written_value_still_holds_on_the_cpu() {
    let _pool = Pool::new();
    let g = Gpu::new();
    g.set(0, 4);
    let t = g.timeline(cfg(false));
    let memory = Arc::new(AtomicU64::new(0));
    let m = memory.clone();
    let mut reader = Segment::new("reader", Work::Compute(vec![g.add(1, 0, 1)]))
        .wait_tag(0x7c1, 9, true, Arc::new(move || m.load(Ordering::Acquire) >= 9));
    reader.source_queue = Some(0xa);
    let mut behind = Segment::new("behind", Work::Compute(vec![g.add(2, 1, 1)]));
    behind.source_queue = Some(0xa);
    t.submit(0, vec![reader, behind]).unwrap();
    assert!(!t.drain(SECOND).unwrap(), "held");
    assert_eq!(t.stats().committed[0], 0);
    memory.store(9, Ordering::Release);
    let start = Instant::now();
    while t.stats().committed[0] == 0 && start.elapsed() < SECOND {
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(t.drain(SECOND).unwrap());
    assert_eq!((g.get(1), g.get(2)), (5, 6));
    let s = t.stats();
    assert_eq!((s.gpu_tag_waits, s.cpu_held, s.stale_label_holds), (0, 1, 0), "{s:?}");
    let graph = t.wait_graph();
    assert!(graph.contains("[0xa <- - memory:0x7c1 held_untracked=1 held_ms="), "{graph}");
}

/// Batching keeps the order of bottom-of-pipe writes and never moves work
/// past a wait: five segments (each writes, none a value anyone waits for)
/// share one command buffer, cut before the held wait; nothing behind the
/// wait runs until it is met; then the rest runs, writes in order.
#[test]
#[ignore = "requires Metal"]
fn batching_keeps_write_order_and_never_passes_a_wait() {
    let _pool = Pool::new();
    let g = Gpu::new();
    g.set(100, 1);
    let log: Log = Default::default();
    let t = g.timeline(cfg(false));
    let mut segs = Vec::new();
    for k in 0..5u32 {
        segs.push(Segment::new("before", Work::Compute(vec![g.add(101 + k, 100 + k, 1)])).write(None, logger(&log, 0, k)).estimate(100_000));
    }
    segs.push(Segment::new("waits", Work::Compute(vec![g.add(106, 105, 1)])).wait_fence(F0, 1).write(None, logger(&log, 0, 5)));
    for k in 6..9u32 {
        segs.push(Segment::new("after", Work::Compute(vec![g.add(101 + k, 100 + k, 1)])).write(None, logger(&log, 0, k)).estimate(100_000));
    }
    t.submit(0, segs).unwrap();
    let d = t.drain_frame(SECOND).unwrap();
    assert!(!d.done && d.carried == 4, "{d:?}");
    let s = t.stats();
    assert_eq!(s.committed[0], 1, "the five before the wait in one command buffer: {s:?}");
    assert_eq!((s.segments, s.cuts[Cut::Held as usize]), (5, 1), "{s:?}");
    assert_eq!(*lock(&log), (0..5).map(|k| (0, k)).collect::<Vec<_>>());
    assert_eq!(g.get(106), 0, "nothing past the wait ran");
    t.cpu_signal(F0, 1).unwrap();
    assert!(t.drain(SECOND).unwrap());
    assert_eq!(*lock(&log), (0..9).map(|k| (0, k)).collect::<Vec<_>>(), "writes in submission order");
    for k in 0..=9u32 {
        assert_eq!(g.get(100 + k as usize), 1 + k, "chain link {k}");
    }
    let s = t.stats();
    assert_eq!((s.committed[0], s.segments), (2, 9), "the wait and the three behind it in one more: {s:?}");
}

/// N small segments (estimates well under the budget, nothing the CPU
/// must see) become at most ceil(N / k) command buffers with k segments a
/// command buffer at most, in order; two title queues' FIFOs on one
/// timeline queue share command buffers too.
#[test]
#[ignore = "requires Metal"]
fn small_segments_share_command_buffers() {
    let _pool = Pool::new();
    let g = Gpu::new();
    const N: u32 = 40;
    const K: usize = 16;
    g.set(200, 7);
    let t = g.timeline(Config { max_segments_per_cb: K, ..cfg(false) });
    let segs = (0..N).map(|i| Segment::new("small", Work::Compute(vec![g.add(201 + i, 200 + i, 1)])).estimate(100_000)).collect();
    t.submit(0, segs).unwrap();
    assert!(t.drain(SECOND).unwrap());
    for i in 0..=N {
        assert_eq!(g.get((200 + i) as usize), 7 + i, "link {i}");
    }
    let s = t.stats();
    println!("small: committed {:?} segments {} cuts {:?}", s.committed, s.segments, s.cuts);
    assert!(s.committed[0] <= u64::from(N).div_ceil(K as u64), "{s:?}");
    assert_eq!(s.segments, u64::from(N));
    // Two FIFOs (title queues 0xa, 0xb) on queue 1, submitted together.
    let t = g.timeline(cfg(false));
    g.set(300, 1);
    g.set(400, 1);
    let mut segs = Vec::new();
    for (key, base) in [(0xa, 300u32), (0xb, 400u32)] {
        for i in 0..3 {
            let mut s = Segment::new("fifo", Work::Compute(vec![g.add(base + 1 + i, base + i, 1)])).estimate(100_000);
            s.source_queue = Some(key);
            segs.push(s);
        }
    }
    t.submit(1, segs).unwrap();
    assert!(t.drain(SECOND).unwrap());
    assert_eq!((g.get(303), g.get(403)), (4, 4));
    let s = t.stats();
    assert_eq!((s.committed[1], s.segments), (1, 6), "both FIFOs in one command buffer: {s:?}");
}

/// A segment estimated over the command buffer budget (an unknown-cost or
/// heavy indirect operation: the whole window) runs alone; a segment with
/// a packing cap keeps the command buffer it joins under that cap.
#[test]
#[ignore = "requires Metal"]
fn a_heavy_segment_runs_alone() {
    let _pool = Pool::new();
    let g = Gpu::new();
    g.set(500, 0);
    let t = g.timeline(cfg(false));
    let est = [100_000u64, 100_000, 50_000_000, 100_000, 100_000];
    let segs = est.iter().enumerate().map(|(i, &e)| Segment::new("op", Work::Compute(vec![g.add(501 + i as u32, 500 + i as u32, 1)])).estimate(e)).collect();
    t.submit(0, segs).unwrap();
    assert!(t.drain(SECOND).unwrap());
    assert_eq!(g.get(505), 5);
    let s = t.stats();
    assert_eq!((s.committed[0], s.cuts[Cut::Time as usize]), (3, 2), "small, small | heavy | small, small: {s:?}");
    // A packed segment (cap 1 ms) among 0.4 ms ones: two of them fit.
    let t = g.timeline(cfg(false));
    let mut segs: Vec<Segment> = (0..4u32).map(|i| Segment::new("op", Work::Compute(vec![g.add(601 + i, 600 + i, 1)])).estimate(400_000)).collect();
    segs[1].cap_ns = 1_000_000;
    t.submit(0, segs).unwrap();
    assert!(t.drain(SECOND).unwrap());
    let s = t.stats();
    assert_eq!(s.committed[0], 2, "a+packed | b+c (b would take the first over the packed cap): {s:?}");
}

/// The fuse still bounds a batched command buffer: eight ~1 ms spin
/// segments estimated at 10 us each share one command buffer, which runs
/// far past a 1 ms fuse (over four times it: a stop naming it).
#[test]
#[ignore = "requires Metal"]
fn fuse_trips_on_a_slow_batched_command_buffer() {
    let _pool = Pool::new();
    let g = Gpu::new();
    let spin = g.spin(1_000_000);
    let t = g.timeline(Config { fuse_ns: 1_000_000, ..cfg(false) });
    let segs = (0..8u32).map(|k| Segment::new("slow", Work::Compute(vec![g.spin_item(&spin, 64, k)])).estimate(10_000)).collect();
    t.submit(0, segs).unwrap();
    let r = t.drain(SECOND);
    let reason = t.stopped().unwrap_or_default();
    println!("fuse: {r:?} reason {reason}");
    assert!(r.is_err() && reason.contains("over the fuse"), "{r:?} {reason}");
    let s = t.stats();
    assert_eq!((s.committed[0], s.segments), (1, 8), "{s:?}");
}

/// A signal or value write ends its command buffer only when someone waits
/// for it now: alone, a signal and a value write share one command buffer
/// with what follows; with a front held at a wait for the value on the
/// other queue, the command buffer ends right after the write (and the
/// reader runs after it, in order).
#[test]
#[ignore = "requires Metal"]
fn signals_and_writes_cut_only_for_a_waiter() {
    let _pool = Pool::new();
    let g = Gpu::new();
    g.set(700, 1);
    let t = g.timeline(cfg(false));
    let memory = Arc::new(AtomicU64::new(0));
    let chain = |base: u32, memory: &Arc<AtomicU64>| {
        let mw = memory.clone();
        vec![
            Segment::new("signals", Work::Compute(vec![g.add(base + 1, base, 1)])).signal(F0, 1),
            Segment::new("writes", Work::Compute(vec![g.add(base + 2, base + 1, 1)])).write(Some((0x7e0, 5)), move || mw.store(5, Ordering::Release)),
            Segment::new("after", Work::Compute(vec![g.add(base + 3, base + 2, 1)])),
        ]
    };
    t.submit(0, chain(700, &memory)).unwrap();
    assert!(t.drain(SECOND).unwrap());
    assert_eq!(g.get(703), 4);
    let s = t.stats();
    assert_eq!((s.committed[0], s.segments), (1, 3), "nobody waited: one command buffer: {s:?}");
    // A reader on the other queue held at the value first.
    let t = g.timeline(cfg(false));
    let memory = Arc::new(AtomicU64::new(0));
    g.set(710, 1);
    let m = memory.clone();
    t.submit(1, vec![Segment::new("reader", Work::Compute(vec![g.add(720, 712, 0)])).wait_tag(0x7e0, 5, true, Arc::new(move || m.load(Ordering::Acquire) >= 5))]).unwrap();
    let d = t.drain_frame(SECOND).unwrap();
    assert!(!d.done, "{d:?}");
    t.submit(0, chain(710, &memory)).unwrap();
    assert!(t.drain(SECOND).unwrap());
    assert_eq!((g.get(713), g.get(720)), (4, 3), "the reader saw the writer's result");
    let s = t.stats();
    assert_eq!(s.committed[0], 2, "cut after the write the reader waits for: {s:?}");
    assert!(s.cuts[Cut::Observe as usize] >= 1, "{s:?}");
}
