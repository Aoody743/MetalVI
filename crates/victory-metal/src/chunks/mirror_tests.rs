//! Standalone Metal tests of mirror span eviction, reuse and batched wiring
//! (mem-mirrors). Run one per process under Wine with Metal API validation
//! (`metal-backend/wt-test.sh`); GPU work stays in milliseconds.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::SeqCst};
use std::time::{Duration, Instant};

use super::span_tests::{gpu_read, map_pages};
use super::*;
use crate::Compute;

/// The tests share the hooks' statics: one at a time.
static SERIAL: Mutex<()> = Mutex::new(());

/// The section, the title range and the pages it shows (one 64 KiB page
/// each, out of order: never an alias).
static SECTION: AtomicUsize = AtomicUsize::new(0);
static TITLE: AtomicU64 = AtomicU64::new(0);
static SHOWN: Mutex<Vec<u64>> = Mutex::new(Vec::new());
/// Live mirrors (page list, address), as xmem's `by_runs`.
static MAPPED: Mutex<Vec<(Vec<u64>, u64)>> = Mutex::new(Vec::new());
/// Mirrors released (address, when, live spans over it at that moment
/// as the release hook could see: none may be in the residency set).
static RELEASED: Mutex<Vec<(u64, Instant)>> = Mutex::new(Vec::new());
static OUTDATED: Mutex<Vec<u64>> = Mutex::new(Vec::new());
/// Held from a command buffer's commit to its completion (the GPU side's
/// `IN_FLIGHT`); the retire gate takes it.
static FLIGHT: Mutex<()> = Mutex::new(());
static GATES: AtomicU64 = AtomicU64::new(0);

fn reset() {
    MAPPED.lock().unwrap().clear();
    RELEASED.lock().unwrap().clear();
    OUTDATED.lock().unwrap().clear();
    GATES.store(0, SeqCst);
}

fn mirror(va: u64, len: u64) -> Option<(u64, u64, u64)> {
    let title = TITLE.load(SeqCst);
    let shown = SHOWN.lock().unwrap().clone();
    let shown_len = shown.len() as u64 * PAGE;
    if va < title || va + len > title + shown_len {
        return None;
    }
    let mut mirrors = MAPPED.lock().unwrap();
    let at = match mirrors.iter().find(|(p, _)| *p == shown) {
        Some(&(_, at)) => at,
        None => {
            let at = map_pages(SECTION.load(SeqCst), &shown);
            mirrors.push((shown, at));
            at
        }
    };
    Some((at + (va - title), at, shown_len))
}

fn release(at: u64) -> bool {
    use windows_sys::Win32::System::Memory::{MEMORY_MAPPED_VIEW_ADDRESS, UnmapViewOfFile};
    let mut mirrors = MAPPED.lock().unwrap();
    let Some(k) = mirrors.iter().position(|m| m.1 == at) else { return false };
    let (pages, _) = mirrors.remove(k);
    for p in 0..pages.len() as u64 {
        // SAFETY: a page view of our mirror, which nothing wraps any more.
        unsafe { UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: (at + p * PAGE) as *mut c_void }) };
    }
    RELEASED.lock().unwrap().push((at, Instant::now()));
    true
}

fn outdated(out: &mut Vec<u64>) {
    out.append(&mut OUTDATED.lock().unwrap());
}

fn gate() -> Option<Box<dyn core::any::Any>> {
    GATES.fetch_add(1, SeqCst);
    Some(Box::new(FLIGHT.lock().unwrap_or_else(|e| e.into_inner())))
}

fn section(pages: u64) -> usize {
    use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
    use windows_sys::Win32::System::Memory::{CreateFileMappingW, PAGE_READWRITE, SEC_COMMIT};
    // SAFETY: a fresh pagefile-backed section (test).
    let s = unsafe { CreateFileMappingW(INVALID_HANDLE_VALUE, core::ptr::null(), PAGE_READWRITE | SEC_COMMIT, 0, (pages * PAGE) as u32, core::ptr::null()) };
    assert!(!s.is_null());
    s as usize
}

/// The title shows `pages` of the section at a new mapping, each page
/// filled with `0xA0 + page`: (title address).
fn show(pages: &[u64]) -> u64 {
    let title = map_pages(SECTION.load(SeqCst), pages);
    for (k, &p) in pages.iter().enumerate() {
        // SAFETY: a mapped page of ours.
        unsafe { core::ptr::write_bytes((title + k as u64 * PAGE) as *mut u8, 0xA0 + p as u8, PAGE as usize) };
    }
    TITLE.store(title, SeqCst);
    *SHOWN.lock().unwrap() = pages.to_vec();
    title
}

fn chunks_with_hooks(device: &Device) -> Chunks {
    let mut chunks = Chunks::sparse(device).unwrap();
    chunks.mirror = Some(mirror);
    chunks.lifecycle = Some(Lifecycle { release, outdated });
    chunks.retire_gate = Some(gate);
    chunks
}

fn is_free(at: u64) -> bool {
    use windows_sys::Win32::System::Memory::{MEM_FREE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, VirtualQuery};
    // SAFETY: plain data filled in by the query.
    let mut m: MEMORY_BASIC_INFORMATION = unsafe { core::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    unsafe { VirtualQuery(at as *const c_void, &mut m, size_of_val(&m)) };
    m.State == MEM_FREE || m.State == MEM_RESERVE
}

const NOW: Policy = Policy { budget: u64::MAX, low: u64::MAX, idle: 1, most: 512 };

/// A mirror span whose GPU address work in flight still reads is due for
/// eviction (idle, nobody holds it): retiring waits behind the work (the
/// gate), the work reads the old pages whole, and only then is the span
/// out of the residency set, committed, released and the mirror unmapped.
/// The same pages wrapped again afterwards (a new mirror and span) read
/// right. Nothing panics; Metal API validation stays quiet.
#[test]
fn a_mirror_span_retired_while_gpu_work_reads_it_waits_for_the_work() {
    crate::require_metal!();
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    reset();
    let Ok(device) = Device::first() else { return };
    let queue = device.new_queue(4).unwrap();
    let mut chunks = chunks_with_hooks(&device);
    queue.add_residency_set(chunks.residency());
    SECTION.store(section(16), SeqCst);
    let title = show(&[7, 2, 11]);
    let (address, mirror_at) = {
        let _transient = HoldScope::new(Hold::Transient);
        let (span, off) = chunks.window_buffer(title, 3 * PAGE).expect("mirrored");
        assert_eq!((chunks.stats.mirror_spans, chunks.stats.direct_spans), (1, 0));
        (span.gpu_address + off, MAPPED.lock().unwrap()[0].1)
        // `span` dropped: the work below reaches it by address only.
    };
    // Reads the first word of each page through the address, after a
    // bounded spin (tens of ms) so that it is still running when the
    // eviction comes.
    let pso = device.compute_pipeline_msl(
        "#include <metal_stdlib>\nusing namespace metal;\n\
         kernel void k(device const ulong *args [[buffer(0)]], device uint *out [[buffer(1)]], uint i [[thread_position_in_grid]]) {\n\
           uint a = i; for (uint j = 0; j < uint(args[1]); ++j) { a = a * 1664525u + 1013904223u; }\n\
           device const uint *p = (device const uint *)args[0];\n\
           if (i < 3) { out[i] = p[i * 16384u]; } out[64 + i] = a;\n\
         }\n",
        "k",
    ).unwrap();
    let args = device.shared_buffer(bytemuck_u64(&[address, 3_000_000])).unwrap();
    let (out, out_ptr) = device.shared_buffer_mapped(&[0u8; 512]).unwrap();
    let started = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let runner = {
        let (queue, pso, started) = (queue.clone(), pso.clone(), started.clone());
        let (args, out) = (args.clone(), out.clone());
        std::thread::spawn(move || {
            let _pool = crate::Pool::new();
            let flight = FLIGHT.lock().unwrap();
            let cb = queue.command_buffer().unwrap();
            cb.compute(&[
                Compute::Pipeline { pipeline: &pso, threads_per_group: [64, 1, 1] },
                Compute::Buffer { buffer: &args, offset: 0, index: 0 },
                Compute::Buffer { buffer: &out, offset: 0, index: 1 },
                Compute::Dispatch { groups: [1, 1, 1] },
            ]).unwrap();
            cb.commit();
            started.store(true, SeqCst);
            cb.wait().unwrap();
            let done = Instant::now();
            drop(flight);
            (done, cb.gpu_time_ns())
        })
    };
    while !started.load(SeqCst) {
        std::thread::yield_now();
    }
    std::thread::sleep(Duration::from_millis(2));
    tick();
    tick();
    let asked = Instant::now();
    let done = chunks.retire_mirrors(&NOW);
    let retired_at = Instant::now();
    let (completed, gpu_ns) = runner.join().unwrap();
    println!("retire waited {} ms behind a {} ms buffer", (retired_at - asked).as_millis(), gpu_ns / 1_000_000);
    assert_eq!((done.spans, done.bytes, done.skipped), (1, 3 * PAGE, false), "{done:?}");
    assert!(gpu_ns > 5_000_000, "the buffer must overlap the eviction: {gpu_ns} ns");
    let released = RELEASED.lock().unwrap().clone();
    assert_eq!(released.len(), 1);
    assert_eq!(released[0].0, mirror_at);
    assert!(released[0].1 >= completed, "unmapped {:?} before the work completed", completed - released[0].1);
    assert!(is_free(mirror_at), "the mirror is unmapped");
    // SAFETY: the shared buffer the GPU is done with.
    let words = unsafe { core::slice::from_raw_parts(out_ptr.cast::<u32>(), 3) };
    assert_eq!(words, [0xA7A7_A7A7, 0xA2A2_A2A2, 0xABAB_ABAB], "the work read the old pages whole");
    assert_eq!(chunks.mirror_census(), (0, 0, 0, 0));
    assert_eq!((chunks.stats.span_bytes, chunks.stats.mirror_retired), (0, 1));
    // The same pages again: a new mirror and span (the old wrapper is out
    // of the set, committed and released), read right by the GPU.
    let (again, off) = chunks.window_buffer(title + 0x800, 2 * PAGE).expect("mirrored again");
    let read = gpu_read(&device, &queue, &again, off, 2 * PAGE);
    // SAFETY: the title range is mapped.
    let want = unsafe { core::slice::from_raw_parts((title + 0x800) as *const u8, 2 * PAGE as usize) };
    assert_eq!(read, want);
    assert_eq!(chunks.stats.mirror_spans, 2);
    assert_eq!(GATES.load(SeqCst), 1);
}

fn bytemuck_u64(words: &[u64]) -> &[u8] {
    // SAFETY: plain integers viewed as bytes.
    unsafe { core::slice::from_raw_parts(words.as_ptr().cast(), words.len() * 8) }
}

/// Holders keep mirror spans: a recorded op's pins until dropped, a clone
/// of the span's buffer until dropped, and a hand-out outside any scope for
/// good. An identical page list reuses its mirror and span (counted).
#[test]
fn held_mirror_spans_are_kept_and_identical_pages_reuse_their_span() {
    crate::require_metal!();
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    reset();
    let Ok(device) = Device::first() else { return };
    let mut chunks = chunks_with_hooks(&device);
    SECTION.store(section(32), SeqCst);
    // Pinned (a recorded op's scope).
    let pinned_title = show(&[3, 1]);
    let pins = {
        let scope = HoldScope::new(Hold::Collect);
        chunks.window_buffer(pinned_title, PAGE + 16).expect("mirrored");
        // The same pages again: the same span, no new mirror.
        chunks.window_buffer(pinned_title + 0x1000, PAGE).expect("mirrored");
        scope.take()
    };
    assert_eq!(pins.len(), 2);
    assert_eq!((chunks.stats.mirror_spans, chunks.stats.mirror_reuses), (1, 1));
    assert_eq!(MAPPED.lock().unwrap().len(), 1, "one mirror for one page list");
    // A clone of the buffer kept (a view table).
    let cloned_title = show(&[9, 5]);
    let clone = {
        let _t = HoldScope::new(Hold::Transient);
        chunks.window_buffer(cloned_title, 2 * PAGE).expect("mirrored").0
    };
    // Outside every scope: kept for good.
    let forever_title = show(&[20, 12]);
    chunks.window_buffer(forever_title, 2 * PAGE).expect("mirrored");
    assert_eq!(chunks.mirror_census().0, 3);
    tick();
    tick();
    let done = chunks.retire_mirrors(&NOW);
    assert_eq!((done.spans, done.held), (0, 3), "{done:?}");
    assert_eq!(GATES.load(SeqCst), 0, "nothing due: the gate is not taken");
    drop(pins);
    tick();
    let done = chunks.retire_mirrors(&NOW);
    assert_eq!((done.spans, done.held), (1, 2), "{done:?}");
    drop(clone);
    tick();
    let done = chunks.retire_mirrors(&NOW);
    assert_eq!((done.spans, done.held), (1, 1), "{done:?}");
    assert_eq!(chunks.mirror_census().0, 1);
    assert_eq!(chunks.mirror_census().2, 1, "the one held for good");
    assert_eq!(RELEASED.lock().unwrap().len(), 2);
}

/// Mirrors whose title ranges changed go first, whatever their age; past
/// the byte budget the least recently handed out go down to the low mark;
/// a mirror a lookup got without a span is released as an orphan.
#[test]
fn outdated_mirrors_go_first_and_the_budget_bounds_live_bytes() {
    crate::require_metal!();
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    reset();
    let Ok(device) = Device::first() else { return };
    let mut chunks = chunks_with_hooks(&device);
    SECTION.store(section(64), SeqCst);
    let mut starts = Vec::new();
    for k in 0..5u64 {
        let title = show(&[10 + 3 * k, 2 + 3 * k, 30 + k]);
        let _t = HoldScope::new(Hold::Transient);
        chunks.window_buffer(title, 3 * PAGE).expect("mirrored");
        starts.push(MAPPED.lock().unwrap().last().unwrap().1);
        tick();
    }
    assert_eq!(chunks.mirror_census().3, 5 * 3 * PAGE);
    // The newest is outdated (the title remapped what it mirrors).
    OUTDATED.lock().unwrap().push(starts[4]);
    // An orphan: a resident-window lookup gets a mirror, no span is made.
    show(&[50, 40]);
    assert!(chunks.resident_window(TITLE.load(SeqCst), 2 * PAGE).is_none());
    let orphan = MAPPED.lock().unwrap().last().unwrap().1;
    let policy = Policy { budget: 2 * 3 * PAGE, low: 3 * PAGE, idle: 1000, most: 512 };
    let done = chunks.retire_mirrors(&policy);
    // Outdated #4, then the oldest #0, #1, #2 down to one span (the low mark).
    assert_eq!((done.spans, done.orphans), (4, 1), "{done:?}");
    let released: Vec<u64> = RELEASED.lock().unwrap().iter().map(|r| r.0).collect();
    assert_eq!(released[0], orphan, "orphans first (no wrapper to wait for)");
    assert_eq!(released[1], starts[4], "outdated next");
    assert_eq!(&released[2..], &starts[..3], "then least recently handed out");
    assert_eq!(chunks.mirror_census().3, 3 * PAGE, "live bytes down to the low mark");
    assert!(chunks.stats.span_bytes <= policy.budget);
}

static HOST: AtomicU64 = AtomicU64::new(0);
static ALIASED_TITLE: AtomicU64 = AtomicU64::new(0);
const REGION: u64 = 8 * SPAN_MIN;

fn alias(va: u64, len: u64) -> Option<u64> {
    let title = ALIASED_TITLE.load(SeqCst);
    (va >= title && va + len <= title + REGION).then(|| HOST.load(SeqCst) + (va - title))
}

static SLOWS: Mutex<Vec<Slow>> = Mutex::new(Vec::new());
fn slow(s: &Slow) {
    SLOWS.lock().unwrap().push(*s);
}

fn alloc(bytes: u64) -> u64 {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
    // SAFETY: a fresh allocation of our own, never freed (test).
    let at = unsafe { VirtualAlloc(core::ptr::null(), bytes as usize, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
    assert_ne!(at, 0);
    at
}

/// Eight spans at an alias made while recording (a [`DeferScope`]) wait
/// and are committed by one batch commit, not eight; outside the scope a
/// lookup that finds a waiting span commits first, and a resident-window
/// lookup does not return it. Every commit reports itself to the slow hook
/// (threshold 0) with its allocations and bytes. Times printed.
#[test]
fn spans_made_while_recording_commit_once_per_batch() {
    crate::require_metal!();
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(device) = Device::first() else { return };
    let queue = device.new_queue(4).unwrap();
    let host = alloc(REGION + SPAN_MIN);
    HOST.store(host, SeqCst);
    ALIASED_TITLE.store(alloc(REGION), SeqCst);
    let title = ALIASED_TITLE.load(SeqCst);
    for k in 0..9u64 {
        // SAFETY: our allocation.
        unsafe { ((host + k * SPAN_MIN + 4096) as *mut u32).write(0x5150_0000 + k as u32) };
    }
    let make = |chunks: &mut Chunks| -> Vec<(Buffer, u64)> {
        (0..8u64).map(|k| chunks.window_buffer(title + k * SPAN_MIN + 4096, 4096).expect("aliased")).collect()
    };
    // One commit per span, as before.
    let mut each = Chunks::sparse(&device).unwrap();
    each.alias = Some(alias);
    let t = Instant::now();
    let spans = make(&mut each);
    let each_ms = t.elapsed().as_secs_f64() * 1e3;
    assert_eq!((each.stats.spans, each.stats.commits, each.stats.deferred), (8, 8, 0));
    drop(spans);
    // Deferred: one commit for the batch.
    let mut batched = Chunks::sparse(&device).unwrap();
    queue.add_residency_set(batched.residency());
    batched.alias = Some(alias);
    batched.defer_commits = true;
    batched.on_slow = Some(slow);
    batched.slow_ns = 0;
    let t = Instant::now();
    let spans = {
        let _recording = DeferScope::new();
        let spans = make(&mut batched);
        // While recording, a resident-window lookup may see a waiting span.
        assert!(batched.resident_window(title + 4096, 16).is_some());
        spans
    };
    let made_ms = t.elapsed().as_secs_f64() * 1e3;
    assert_eq!((batched.stats.spans, batched.stats.commits, batched.stats.deferred), (8, 0, 8));
    assert_eq!(batched.pending().0, 8);
    assert!(batched.resident_window(title + 4096, 16).is_none(), "not resident yet outside recording");
    let t = Instant::now();
    assert!(batched.commit_pending());
    let commit_ms = t.elapsed().as_secs_f64() * 1e3;
    assert!(!batched.commit_pending(), "nothing left");
    assert_eq!((batched.stats.commits, batched.stats.batch_commits, batched.pending().0), (1, 1, 0));
    let slows = SLOWS.lock().unwrap().clone();
    // Threshold 0: each deferred wrap reports its wrap time, the batch its commit.
    assert_eq!(slows.iter().filter(|s| s.what == "span wrap").count(), 8, "{slows:?}");
    let commits: Vec<_> = slows.iter().filter(|s| s.what != "span wrap").collect();
    assert_eq!(commits.len(), 1, "{slows:?}");
    assert_eq!((commits[0].what, commits[0].allocations), ("batch", 8));
    assert!(commits[0].bytes >= 8 * 4096, "{slows:?}");
    println!("8 spans: {each_ms:.2} ms with a commit each; {made_ms:.2} ms made + {commit_ms:.2} ms one batch commit");
    for (k, (b, off)) in spans.iter().enumerate() {
        let word = gpu_read(&device, &queue, b, *off, 4);
        assert_eq!(u32::from_le_bytes(word.try_into().unwrap()), 0x5150_0000 + k as u32, "span {k} resident and right");
    }
    // A span made while recording, then looked up outside: committed first.
    let mut late_chunks = Chunks::sparse(&device).unwrap();
    queue.add_residency_set(late_chunks.residency());
    late_chunks.alias = Some(alias);
    late_chunks.defer_commits = true;
    {
        let _recording = DeferScope::new();
        late_chunks.window_buffer(title + 4096, 4096).expect("aliased");
    }
    assert_eq!(late_chunks.pending().0, 1);
    let (b, off) = late_chunks.window_buffer(title + 4096, 4096).expect("found");
    assert_eq!((late_chunks.pending().0, late_chunks.stats.batch_commits), (0, 1), "committed before it could be encoded");
    let word = gpu_read(&device, &queue, &b, off, 4);
    assert_eq!(u32::from_le_bytes(word.try_into().unwrap()), 0x5150_0000);
}
