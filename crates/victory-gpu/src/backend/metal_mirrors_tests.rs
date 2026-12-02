//! The backend's mirror spans, batched wiring and slow-commit log, with the
//! real gates (`IN_FLIGHT`, the mapping gate) and a real Metal queue, under
//! Wine with Metal API validation. Each sets process-wide switches and
//! hooks: run alone (`metal-backend/wt-test.sh`, one process per test).

use super::{MetalBackend, MetalOp, submit_checked};
use crate::backend::metal_mirrors::{
    SLOW, attach, batch_wiring_on, heap_gone, record_scope, set_mirror_lifecycle, slot_scope,
    slot_written, summary,
};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::SeqCst};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use victory_metal::chunks::PAGE;

static SECTION: AtomicUsize = AtomicUsize::new(0);
static TITLE: AtomicU64 = AtomicU64::new(0);
static SHOWN: Mutex<Vec<u64>> = Mutex::new(Vec::new());
static MAPPED: Mutex<Vec<(Vec<u64>, u64)>> = Mutex::new(Vec::new());
static RELEASED: Mutex<Vec<(u64, Instant)>> = Mutex::new(Vec::new());

fn map_pages(pages: &[u64]) -> u64 {
    use windows_sys::Win32::System::Memory::{MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE, MEM_REPLACE_PLACEHOLDER, MEM_RESERVE, MEM_RESERVE_PLACEHOLDER, MapViewOfFile3, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc2, VirtualFree};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let total = pages.len() as u64 * PAGE;
    // SAFETY: a new placeholder of ours, split and replaced by views of our
    // section (test).
    unsafe {
        let base = VirtualAlloc2(GetCurrentProcess(), core::ptr::null(), total as usize, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS, core::ptr::null_mut(), 0) as u64;
        assert_ne!(base, 0);
        for (k, &p) in pages.iter().enumerate() {
            let at = base + k as u64 * PAGE;
            if k + 1 < pages.len() {
                VirtualFree(at as *mut core::ffi::c_void, PAGE as usize, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER);
            }
            let v = MapViewOfFile3(SECTION.load(SeqCst) as _, GetCurrentProcess(), at as *const core::ffi::c_void, p * PAGE, PAGE as usize, MEM_REPLACE_PLACEHOLDER, PAGE_READWRITE, core::ptr::null_mut(), 0);
            assert_eq!(v.Value as u64, at);
        }
        base
    }
}

fn mirror(va: u64, len: u64) -> Option<(u64, u64, u64)> {
    let title = TITLE.load(SeqCst);
    let shown = SHOWN.lock().unwrap().clone();
    let shown_len = shown.len() as u64 * PAGE;
    if title == 0 || va < title || va + len > title + shown_len {
        return None;
    }
    let mut mirrors = MAPPED.lock().unwrap();
    let at = match mirrors.iter().find(|(p, _)| *p == shown) {
        Some(&(_, at)) => at,
        None => {
            let at = map_pages(&shown);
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
        unsafe { UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: (at + p * PAGE) as *mut core::ffi::c_void }) };
    }
    RELEASED.lock().unwrap().push((at, Instant::now()));
    true
}

fn outdated(_: &mut Vec<u64>) {}

fn counts() -> ([usize; 6], usize) {
    ([0; 6], MAPPED.lock().unwrap().len())
}

static ALIAS_TITLE: AtomicU64 = AtomicU64::new(0);
static ALIAS_HOST: AtomicU64 = AtomicU64::new(0);
const REGION: u64 = 4 * victory_metal::chunks::SPAN_MIN;

fn alias(va: u64, len: u64) -> Option<u64> {
    let title = ALIAS_TITLE.load(SeqCst);
    (title != 0 && va >= title && va + len <= title + REGION).then(|| ALIAS_HOST.load(SeqCst) + (va - title))
}

fn alloc(bytes: u64) -> u64 {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
    // SAFETY: a fresh allocation of our own, never freed (test).
    let at = unsafe { VirtualAlloc(core::ptr::null(), bytes as usize, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
    assert_ne!(at, 0);
    at
}

fn backend_with_hooks() -> &'static MetalBackend {
    // SAFETY: set before any thread of this test reads the environment.
    unsafe {
        std::env::set_var("VICTORY_METAL_MIRROR_EVICT", "1");
        std::env::set_var("VICTORY_METAL_BATCH_WIRING", "1");
        std::env::set_var("VICTORY_METAL_SLOW_COMMIT_MS", "0");
        std::env::set_var("VICTORY_METAL_MIRROR_IDLE_FRAMES", "1");
    }
    crate::backend::metal::set_physical_alias(alias);
    crate::backend::metal::set_physical_mirror(mirror);
    set_mirror_lifecycle(release, outdated, counts);
    Box::leak(Box::new(MetalBackend::new().unwrap()))
}

/// A freed title heap's pins must keep its mirror alive while a recorded
/// operation still holds its Metal heap buffer, then become retireable.
#[test]
#[ignore = "sets process-wide switches and hooks; run alone"]
fn heap_slot_pins_outlive_the_heap_until_recorded_buffers_are_dropped() {
    use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
    use windows_sys::Win32::System::Memory::{CreateFileMappingW, PAGE_READWRITE, SEC_COMMIT};
    let _pool = victory_metal::Pool::new();
    let backend = backend_with_hooks();
    // SAFETY: a fresh pagefile-backed section (test).
    let section = unsafe {
        CreateFileMappingW(
            INVALID_HANDLE_VALUE, core::ptr::null(), PAGE_READWRITE | SEC_COMMIT, 0,
            (16 * PAGE) as u32, core::ptr::null(),
        )
    };
    assert!(!section.is_null());
    SECTION.store(section as usize, SeqCst);
    let title = map_pages(&[6, 1, 9]);
    TITLE.store(title, SeqCst);
    *SHOWN.lock().unwrap() = vec![6, 1, 9];

    let (_, pins) = slot_scope(|| {
        backend.chunks().window_buffer(title, 3 * PAGE).expect("mirrored");
    });
    let heap_id = usize::MAX - 1;
    slot_written(heap_id, 0, pins);
    let heap = backend.new_heap(1, false).expect("heap");
    let recorded = heap.buffer.clone();
    assert!(heap.buffer.cloned_elsewhere());
    heap_gone(heap_id, heap.buffer);
    victory_metal::chunks::tick();
    victory_metal::chunks::tick();
    backend.retire_mirrors();
    assert_eq!(backend.chunks().stats.mirror_retired, 0);
    assert_eq!(backend.chunks().mirror_census().1, 1);

    drop(recorded);
    backend.retire_mirrors();
    assert_eq!(backend.chunks().stats.mirror_retired, 1);
    assert_eq!(backend.chunks().mirror_census().0, 0);
    assert_eq!(RELEASED.lock().unwrap().len(), 1);
}

/// Spans recorded into ops wait for the batch's residency commit: four
/// aliased spans made in a record scope cost one commit
/// (`commit_residency`), and every commit is in the slow log at threshold
/// 0 with the counters in the periodic summary.
#[test]
#[ignore = "sets process-wide switches and hooks; run alone"]
fn spans_recorded_into_ops_are_committed_once_by_the_batch() {
    let _pool = victory_metal::Pool::new();
    let backend = backend_with_hooks();
    assert!(batch_wiring_on());
    let host = alloc(REGION + victory_metal::chunks::SPAN_MIN);
    ALIAS_HOST.store(host, SeqCst);
    ALIAS_TITLE.store(alloc(REGION), SeqCst);
    let title = ALIAS_TITLE.load(SeqCst);
    let before = backend.chunks().stats;
    let slow_before = SLOW[0].load(SeqCst);
    let mut ops = Vec::new();
    let t = Instant::now();
    for k in 0..4u64 {
        let scope = record_scope();
        // SAFETY: our allocation.
        unsafe { ((host + k * victory_metal::chunks::SPAN_MIN + 4096) as *mut u32).write(0x7770 + k as u32) };
        backend.chunks().window_buffer(title + k * victory_metal::chunks::SPAN_MIN + 4096, 4096).expect("aliased");
        ops.push(attach(scope, Arc::new(MetalOp::BufferCopy { dst: 0, src: 0, bytes: 0 })));
    }
    let recorded_ms = t.elapsed().as_secs_f64() * 1e3;
    let mid = backend.chunks().stats;
    assert_eq!((mid.spans - before.spans, mid.commits - before.commits, mid.deferred - before.deferred), (4, 0, 4));
    assert_eq!(backend.chunks().pending().0, 4);
    let t = Instant::now();
    backend.commit_residency();
    let commit_ms = t.elapsed().as_secs_f64() * 1e3;
    let after = backend.chunks().stats;
    assert_eq!((after.commits - mid.commits, after.batch_commits - mid.batch_commits), (1, 1));
    assert_eq!(backend.chunks().pending().0, 0);
    assert!(SLOW[0].load(SeqCst) > slow_before, "the commit is in the slow log at threshold 0");
    println!("4 spans recorded in {recorded_ms:.2} ms, one batch commit {commit_ms:.2} ms; {}", summary(&backend.chunks()));
    // Resident: the GPU reads each through its span.
    for k in 0..4u64 {
        let (b, off) = backend.chunks().window_buffer(title + k * victory_metal::chunks::SPAN_MIN + 4096, 4).unwrap();
        let (dst, ptr) = backend.device.shared_buffer_mapped(&[0u8; 16]).unwrap();
        let cb = backend.queue.command_buffer().unwrap();
        let mut blit = cb.blit_encoder().unwrap();
        blit.copy_buffer(&b, off, &dst, 0, 4);
        blit.finish();
        submit_checked(&cb, &[], true, "read a batched span").unwrap();
        // SAFETY: the shared buffer the GPU is done with.
        assert_eq!(unsafe { ptr.cast::<u32>().read() }, 0x7770 + k as u32);
    }
}

/// A mirror span recorded into an op stays while the op lives; once the op
/// is gone, `retire_mirrors` (between batches) retires it, but only after
/// the command buffer in flight completes (it takes `IN_FLIGHT`), then the
/// mirror is released. The GPU work, which read the span by address, read
/// the right bytes.
#[test]
#[ignore = "sets process-wide switches and hooks; run alone"]
fn mirror_spans_retire_between_batches_after_work_in_flight() {
    use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
    use windows_sys::Win32::System::Memory::{CreateFileMappingW, PAGE_READWRITE, SEC_COMMIT};
    let _pool = victory_metal::Pool::new();
    let backend = backend_with_hooks();
    // SAFETY: a fresh pagefile-backed section (test).
    let section = unsafe { CreateFileMappingW(INVALID_HANDLE_VALUE, core::ptr::null(), PAGE_READWRITE | SEC_COMMIT, 0, (16 * PAGE) as u32, core::ptr::null()) };
    assert!(!section.is_null());
    SECTION.store(section as usize, SeqCst);
    let title = map_pages(&[6, 1, 9]);
    for (k, fill) in [0xC6u8, 0xC1, 0xC9].into_iter().enumerate() {
        // SAFETY: mapped pages of ours.
        unsafe { core::ptr::write_bytes((title + k as u64 * PAGE) as *mut u8, fill, PAGE as usize) };
    }
    TITLE.store(title, SeqCst);
    *SHOWN.lock().unwrap() = vec![6, 1, 9];
    let scope = record_scope();
    let (span, off) = backend.chunks().window_buffer(title, 3 * PAGE).expect("mirrored");
    let address = span.gpu_address + off;
    drop(span);
    let op = attach(scope, Arc::new(MetalOp::BufferCopy { dst: 0, src: 0, bytes: 0 }));
    backend.commit_residency();
    let mirror_at = MAPPED.lock().unwrap()[0].1;
    victory_metal::chunks::tick();
    victory_metal::chunks::tick();
    backend.retire_mirrors();
    assert_eq!(backend.chunks().stats.mirror_retired, 0, "pinned by the op");
    assert_eq!(backend.chunks().mirror_census().1, 1);
    // The work: reads each page's first word by address after a bounded spin.
    let pso = backend.device.compute_pipeline_msl(
        "#include <metal_stdlib>\nusing namespace metal;\n\
         kernel void k(device const ulong *args [[buffer(0)]], device uint *out [[buffer(1)]], uint i [[thread_position_in_grid]]) {\n\
           uint a = i; for (uint j = 0; j < uint(args[1]); ++j) { a = a * 1664525u + 1013904223u; }\n\
           device const uint *p = (device const uint *)args[0];\n\
           if (i < 3) { out[i] = p[i * 16384u]; } out[64 + i] = a;\n\
         }\n",
        "k",
    ).unwrap();
    let words = [address, 3_000_000u64];
    // SAFETY: plain integers as bytes.
    let args = backend.device.shared_buffer(unsafe { core::slice::from_raw_parts(words.as_ptr().cast::<u8>(), 16) }).unwrap();
    let (out, out_ptr) = backend.device.shared_buffer_mapped(&[0u8; 512]).unwrap();
    let committed: &'static AtomicBool = Box::leak(Box::new(AtomicBool::new(false)));
    let runner = std::thread::spawn(move || {
        let _pool = victory_metal::Pool::new();
        let cb = backend.queue.command_buffer().unwrap();
        cb.compute(&[
            victory_metal::Compute::Pipeline { pipeline: &pso, threads_per_group: [64, 1, 1] },
            victory_metal::Compute::Buffer { buffer: &args, offset: 0, index: 0 },
            victory_metal::Compute::Buffer { buffer: &out, offset: 0, index: 1 },
            victory_metal::Compute::Dispatch { groups: [1, 1, 1] },
        ]).unwrap();
        committed.store(true, SeqCst);
        submit_checked(&cb, &[], true, "work reading a mirror span").unwrap();
        (Instant::now(), cb.gpu_time_ns())
    });
    while !committed.load(SeqCst) {
        std::thread::yield_now();
    }
    std::thread::sleep(Duration::from_millis(5));
    // The op is gone (its list was reset): nothing holds the span now but
    // the work in flight, which the gate waits for.
    drop(op);
    victory_metal::chunks::tick();
    let asked = Instant::now();
    backend.retire_mirrors();
    let retired = Instant::now();
    let (done, gpu_ns) = runner.join().unwrap();
    println!("retire waited {} ms behind a {} ms buffer; {}", (retired - asked).as_millis(), gpu_ns / 1_000_000, summary(&backend.chunks()));
    assert!(gpu_ns > 5_000_000, "the buffer must overlap: {gpu_ns} ns");
    assert_eq!(backend.chunks().stats.mirror_retired, 1);
    let released = RELEASED.lock().unwrap().clone();
    assert_eq!(released.len(), 1);
    assert_eq!(released[0].0, mirror_at);
    // The runner returns just after releasing IN_FLIGHT: a little slack.
    assert!(released[0].1 + Duration::from_millis(5) >= done, "released {:?} before the work completed", done - released[0].1);
    // SAFETY: the shared buffer the GPU is done with.
    let read = unsafe { core::slice::from_raw_parts(out_ptr.cast::<u32>(), 3) };
    assert_eq!(read, [0xC6C6_C6C6, 0xC1C1_C1C1, 0xC9C9_C9C9]);
}
