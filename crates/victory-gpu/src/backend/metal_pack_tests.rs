//! The packing guard (`work::Guard`, PACK-C) on the execution timeline:
//! learned indirect dispatches share command buffers within the packed
//! budget, run in order with nothing dropped, and one that overran its
//! estimate (or is marked heavy) runs alone from then on. One-group
//! kernels; a few milliseconds of GPU work at most.

use super::*;
use crate::backend::metal::{MetalBackend, MetalCompute, MetalDispatchIndirect};
use std::sync::atomic::Ordering;
use std::time::Duration;
use victory_metal::exec::{Config, Hooks, Timeline};

/// MSC's compute ABI (top-level bytes at bind point 2, a one-view table
/// naming the memory by address). Each of the group's 32 threads spins
/// `iters` steps, then adds 1 to word `dst`; word `dst + 1` is a scratch.
const MSL: &str = "#include <metal_stdlib>
using namespace metal;
struct Entry { device atomic_uint *va; ulong tex; ulong meta; };
struct Top { device const Entry *table; uint dst; uint iters; uint seed; uint pad; };
kernel void k(constant Top &t [[buffer(2)]], uint i [[thread_index_in_threadgroup]]) {
  uint v = t.seed + i;
  for (uint n = 0; n < t.iters; ++n) { v = v * 1664525u + 1013904223u; }
  atomic_fetch_add_explicit(&t.table->va[t.dst], 1u, memory_order_relaxed);
  if (v == 0xffffffffu) { atomic_fetch_add_explicit(&t.table->va[t.dst + 1], 1u, memory_order_relaxed); }
}";

const WORDS: usize = 256;
const THREADS: u64 = 32;

struct Setup {
    backend: &'static MetalBackend,
    pso: Arc<MetalCompute>,
    mem: victory_metal::Buffer,
    cpu: *mut u32,
    records: victory_metal::Buffer,
    timeline: Timeline,
}

impl Setup {
    fn new() -> Self {
        let backend: &'static MetalBackend = Box::leak(Box::new(MetalBackend::new().unwrap()));
        let pso = Arc::new(MetalCompute {
            cost_ns: std::sync::atomic::AtomicU64::new(10_000),
            name: "pack guard test".into(),
            pso: backend.device.compute_pipeline_msl(MSL, "k").unwrap(),
            threadgroup: [THREADS, 1, 1],
            top_level: victory_metal::ir::TopLevel::new(Vec::new(), 24),
        });
        let (mem, cpu) = backend.device.shared_buffer_untracked_mapped(&[0u8; WORDS * 4]).unwrap();
        // One record: one group.
        let records = backend.device.shared_buffer(&[1u32, 1, 1].map(u32::to_le_bytes).concat()).unwrap();
        backend.chunks().residency().add(&[mem.handle(), records.handle()]);
        let timeline = Timeline::new(backend.device.clone(), Config { max_segments_per_cb: 1, ..Config::default() }.chain_from_env(), Hooks::default()).unwrap();
        for q in 0..2 {
            timeline.queue(q).add_residency_set(backend.chunks().residency());
        }
        let rings: Vec<_> = timeline.ring_buffers().iter().map(|b| b.handle()).collect();
        backend.chunks().residency().add(&rings);
        backend.chunks().residency().commit();
        Self { backend, pso, mem, cpu: cpu.cast(), records, timeline }
    }

    fn reset(&self) {
        for i in 0..WORDS {
            // SAFETY: inside the buffer; no GPU work in flight.
            unsafe { self.cpu.add(i).write_volatile(0) };
        }
    }

    fn word(&self, i: usize) -> u32 {
        // SAFETY: inside the buffer; read after the GPU work completed.
        unsafe { self.cpu.add(i).read_volatile() }
    }

    fn top(&self, dst: u32, iters: u32) -> (Vec<u8>, Vec<(u32, DescriptorEntry)>) {
        let mut top = vec![0u8; 8];
        for v in [dst, iters, dst * 7 + 1, 0] {
            top.extend_from_slice(&v.to_le_bytes());
        }
        (top, vec![(0, DescriptorEntry::buffer(self.mem.gpu_address, (WORDS * 4) as u64))])
    }

    /// One indirect dispatch (one record, one group) adding 32 to `dst`.
    fn indirect(&self, dst: u32, iters: u32) -> Arc<MetalOp> {
        let (top, tables) = self.top(dst, iters);
        Arc::new(MetalOp::DispatchIndirect(MetalDispatchIndirect {
            pso: self.pso.clone(),
            heap: None,
            sampler_heap: None,
            top,
            tables,
            records: self.records.clone(),
            records_offset: 0,
            stride: 12,
            max: 1,
            count: None,
            records_va: 0,
            count_va: None,
            group_base_at: None,
        }))
    }

    /// The same as a direct dispatch.
    fn direct(&self, dst: u32, iters: u32) -> Arc<MetalOp> {
        let (top, tables) = self.top(dst, iters);
        Arc::new(MetalOp::Dispatch(MetalCmd {
            pso: self.pso.clone(),
            heap: None,
            sampler_heap: None,
            top,
            groups: [1, 1, 1],
            tables,
            loop_counts: None,
            after_barrier: true,
        }))
    }

    /// Chunk lengths `general_segments` takes now.
    fn chunks(&self, ops: &[Arc<MetalOp>]) -> Vec<usize> {
        let mut out = Vec::new();
        let mut i = 0;
        while i < ops.len() {
            let k = chunk_len(&ops[i..], 256);
            out.push(k);
            i += k;
        }
        out
    }

    /// Runs `ops` through `general_segments` on the timeline; the chunk
    /// lengths planned and the committed command buffers.
    fn run(&self, ops: &[Arc<MetalOp>]) -> (Vec<usize>, u64) {
        self.reset();
        let planned = self.chunks(ops);
        let before = self.timeline.stats().committed[0];
        self.timeline.submit(0, general_segments(self.backend, ops, None)).unwrap();
        assert!(self.timeline.drain(Duration::from_secs(5)).unwrap(), "everything ran");
        assert!(self.timeline.stopped().is_none(), "{:?}", self.timeline.stopped());
        (planned, self.timeline.stats().committed[0] - before)
    }

    /// Every op adds 32 to its own word: nothing dropped or run twice.
    fn check(&self, ops: usize, what: &str) {
        for i in 0..ops {
            assert_eq!(self.word(2 * i), THREADS as u32, "{what}: op {i}");
        }
    }

    /// GPU time of one dispatch of `iters` alone (Metal directly).
    fn time(&self, iters: u32) -> u64 {
        let queue = self.backend.device.new_queue(1).unwrap();
        let cb = queue.command_buffer().unwrap();
        let (mut top, tables) = self.top(WORDS as u32 - 2, iters);
        let entry: Vec<u8> = [tables[0].1.gpu_va, tables[0].1.texture_view_id, tables[0].1.metadata].iter().flat_map(|v| v.to_le_bytes()).collect();
        let table = self.backend.device.shared_buffer(&entry).unwrap();
        self.backend.chunks().residency().add(&[table.handle()]);
        self.backend.chunks().residency().commit();
        top[..8].copy_from_slice(&table.gpu_address.to_le_bytes());
        cb.compute(&[
            victory_metal::Compute::Pipeline { pipeline: &self.pso.pso, threads_per_group: [THREADS, 1, 1] },
            victory_metal::Compute::Buffer { buffer: &self.mem, offset: 0, index: 0 },
            victory_metal::Compute::Bytes { bytes: &top, index: 2 },
            victory_metal::Compute::Dispatch { groups: [1, 1, 1] },
        ])
        .unwrap();
        cb.commit();
        cb.wait().unwrap();
        cb.gpu_time_ns()
    }
}

/// Learned indirect dispatches between direct ones: alone while unseen,
/// then packed within the guard's budget, in order, nothing dropped; one
/// marked heavy runs alone again.
#[test]
#[ignore = "requires Metal"]
fn learned_indirect_dispatches_pack_within_the_guard() {
    let _pool = victory_metal::Pool::new();
    work::LEARN_FOR_TEST.store(1, Ordering::Relaxed);
    let g = work::guard();
    assert!(g.on, "the guard is on by default");
    let s = Setup::new();
    // 3 indirect, 1 direct, ... (48 ops), each on its own word.
    let ops: Vec<Arc<MetalOp>> = (0..48u32).map(|i| if i % 4 == 3 { s.direct(2 * i, 64) } else { s.indirect(2 * i, 64) }).collect();
    let first = s.chunks(&ops);
    // Unseen indirect ops are alone (the whole window).
    assert_eq!(work::cost(&ops[0]), (work::WINDOW_NS, false));
    let (planned, committed) = s.run(&ops);
    assert_eq!(planned, first);
    s.check(ops.len(), "learning round");
    let times: Vec<u64> = s.timeline.stats().intervals.iter().rev().take(48).map(|i| (i.gpu_end - i.gpu_start) / 1000).collect();
    println!("learning round: {} chunks {planned:?}, {committed} command buffers, GPU us {times:?}", planned.len());
    // Learned alone: estimates of at least 200 us, packed.
    let (est, packed) = work::cost(&ops[0]);
    assert!(packed && (g.min_ns..work::WINDOW_NS).contains(&est), "{est} {packed}");
    let fenced = work::FENCED_BUFFERS.load(Ordering::Relaxed);
    let (planned, committed) = s.run(&ops);
    s.check(ops.len(), "packed round");
    assert!(work::encoder_fence(), "on when every solo kind learns");
    assert_eq!(work::FENCED_BUFFERS.load(Ordering::Relaxed) - fenced, planned.len() as u64, "every chunk's encoders fenced");
    println!("packed round: {} chunks {planned:?}, {committed} command buffers, estimate {est} ns", planned.len());
    assert!(planned.len() < first.len(), "learned ops share command buffers");
    assert_eq!(planned.iter().sum::<usize>(), ops.len());
    let mut at = 0;
    for &k in &planned {
        let chunk = &ops[at..at + k];
        if k > 1 && chunk.iter().any(|o| work::cost(o).1) {
            assert!(work::reservation(chunk) <= g.pack_ns, "chunk at {at}: {} ns", work::reservation(chunk));
        }
        at += k;
    }
    // Heavy (as after an overrun): its key is the pipeline's and record
    // bucket's, so every indirect op here runs alone again.
    assert!(work::make_heavy_op(&ops[0]));
    assert_eq!(work::cost(&ops[0]), (work::WINDOW_NS, false));
    let (planned, _) = s.run(&ops);
    s.check(ops.len(), "heavy round");
    println!("heavy round: {} chunks {planned:?}", planned.len());
    let mut at = 0;
    for &k in &planned {
        if k > 1 {
            assert!(ops[at..at + k].iter().all(|o| matches!(&**o, MetalOp::Dispatch(_))), "a heavy op shares a chunk at {at}");
        }
        at += k;
    }
    work::LEARN_FOR_TEST.store(0, Ordering::Relaxed);
}

/// A learned indirect dispatch whose GPU-side work grows (a GPU-written
/// argument would do the same) makes its packed command buffer overrun:
/// the overrun is seen, and the op runs alone from then on. The heavy
/// dispatch is calibrated to ~6 ms; nothing over ~20 ms.
#[test]
#[ignore = "requires Metal"]
fn an_overrun_packed_command_buffer_makes_its_indirect_ops_heavy() {
    let _pool = victory_metal::Pool::new();
    work::LEARN_FOR_TEST.store(1, Ordering::Relaxed);
    let s = Setup::new();
    // Calibrate the heavy spin upward from 4,096 steps (4x at most per step).
    let mut iters = 4096u32;
    let mut ns = s.time(iters);
    while ns < 1_500_000 && iters < 1 << 26 {
        iters *= 4;
        ns = s.time(iters);
        assert!(ns < 20_000_000, "calibration step of {iters} steps took {ns} ns");
    }
    let heavy_iters = ((f64::from(iters) * 6_000_000.0 / ns.max(1) as f64) as u32).max(iters);
    let heavy_ns = s.time(heavy_iters);
    assert!(heavy_ns < 20_000_000, "{heavy_iters} steps: {heavy_ns} ns");
    println!("heavy dispatch: {heavy_iters} steps, {heavy_ns} ns");
    let cheap: Vec<Arc<MetalOp>> = (0..8u32).map(|i| s.indirect(2 * i, 64)).collect();
    s.run(&cheap);
    s.check(cheap.len(), "learning");
    let (est, packed) = work::cost(&cheap[0]);
    assert!(packed, "learned: {est}");
    // The same pipeline and record bucket, one op of it now slow.
    let mut mixed = cheap.clone();
    mixed[3] = s.indirect(6, heavy_iters);
    let planned = s.chunks(&mixed);
    println!("mixed: chunks {planned:?}, estimate {est} ns per op");
    assert!(planned[0] >= 4, "the slow op shares the first command buffer: {planned:?}");
    let overruns = work::OVERRUNS.load(Ordering::Relaxed);
    s.run(&mixed);
    s.check(mixed.len(), "overrun round");
    assert_eq!(work::OVERRUNS.load(Ordering::Relaxed), overruns + 1, "the packed command buffer overran once");
    assert_eq!(work::cost(&cheap[0]), (work::WINDOW_NS, false), "heavy from now on");
    let planned = s.chunks(&mixed);
    assert!(planned.iter().all(|&k| k == 1), "every op alone: {planned:?}");
    s.run(&mixed);
    s.check(mixed.len(), "alone round");
    work::LEARN_FOR_TEST.store(0, Ordering::Relaxed);
}

/// An indirect dispatch on the timeline's compute route (a command buffer
/// of its own) is observed: its solo time is learned (twice seen, then an
/// estimate under the window), so a long one is also logged by name.
#[test]
#[ignore = "requires Metal"]
fn timeline_indirect_dispatches_are_observed() {
    let _pool = victory_metal::Pool::new();
    work::LEARN_FOR_TEST.store(1, Ordering::Relaxed);
    let s = Setup::new();
    let op = s.indirect(0, 64);
    assert_eq!(work::cost(&op), (work::WINDOW_NS, false));
    for round in 0..3 {
        s.reset();
        s.timeline.submit(0, segments(std::slice::from_ref(&op))).unwrap();
        assert!(s.timeline.drain(Duration::from_secs(5)).unwrap());
        assert!(s.timeline.stopped().is_none());
        s.check(1, "indirect");
        println!("round {round}: estimate {:?}", work::cost(&op));
    }
    let (est, packed) = work::cost(&op);
    assert!(packed && est < work::WINDOW_NS, "{est}");
    work::LEARN_FOR_TEST.store(0, Ordering::Relaxed);
}
