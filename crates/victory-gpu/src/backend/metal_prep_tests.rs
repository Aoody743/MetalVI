//! P1 binding layer tests: the reverse index (CPU only), the shadow
//! comparison on synthetic compute dispatches (0 mismatches for the binding
//! kinds the layer supports, mutations caught), and `on` mode giving the
//! old path's GPU output without the D3D12-era record calls. Kernels of
//! one 16-thread group; no game.

use super::*;
use crate::backend::metal::{MetalCmd, MetalCompute, MetalOp};
use std::sync::{Arc, OnceLock};
use victory_metal::ir::{Location, ResourceType as IrType};
use victory_shader::emit::{HostShader, SLOT_STRIDES, USER_GROUP_COUNT_X, UserData};
use victory_shader::{HwStage, ResourceType, UsedResource};

static TEST_BACKEND: OnceLock<&'static MetalBackend> = OnceLock::new();

/// The layer's state is process-wide (`PREP`, the remap queue, `SYNC_DIRTY`)
/// and the test harness runs tests in parallel: a test's `sync_with(None, ..)`
/// drained the stale slots of another test's heap (its resolver resolves none
/// of them, so they were dropped), and the other found nothing to resolve.
/// The tests of this module take turns.
fn serial() -> std::sync::MutexGuard<'static, ()> {
    static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

pub(super) fn backend() -> Option<&'static MetalBackend> {
    TEST_BACKEND.get().copied()
}

// ---------------------------------------------------------------------------
// Reverse index (no Metal).

fn bare_heap(count: u32) -> HeapState {
    HeapState {
        count,
        samplers: false,
        gpu: None,
        slots: vec![Slot::default(); count as usize],
        deps: HashMap::new(),
        pending: HashSet::new(),
        stale: HashSet::new(),
        test_target: None,
    }
}

// ---------------------------------------------------------------------------
// Slots brought up to date before a commit (no Metal).

/// A heap of `count` slots whose entries are memory of the test's, as if
/// its Metal buffer were at `gpu`: (the heap, its entries).
fn target_heap(count: u32, gpu: u64) -> (HeapState, &'static mut [DescriptorEntry]) {
    let entries: &'static mut [DescriptorEntry] = Box::leak(vec![DescriptorEntry::NULL; count as usize].into_boxed_slice());
    let mut h = bare_heap(count);
    h.test_target = Some(Target { entries: entries.as_mut_ptr(), count, strides: None, gpu_address: gpu });
    (h, entries)
}

fn resolved(entry: DescriptorEntry, start: u64) -> Resolved {
    Resolved { entry, stride: (0, 0), missing: None, dep: Some(Dep::Range { start, end: start + 0x1000, resource: 0 }), words: [0; 4] }
}

/// Puts slot `key` in the global layer as resolved to `entry` (as a bind would).
fn bound_slot(key: Key, entry: DescriptorEntry, dep: Dep) {
    with(|p| {
        let h = p.heaps.get_mut(&key.0).unwrap();
        let t = h.target().unwrap();
        // SAFETY: the test's entries, index < count.
        unsafe { t.entries.add(key.1 as usize).write(entry) };
        clean(p, key, dep);
    });
}

/// The title writes a descriptor after the list that reads it was recorded
/// (the dispatch bound the heap then), and no dispatch binds the heap
/// before the list is submitted: the slot still holds the old entry, and
/// the sync before the commit resolves it. A heap the batch does not bind
/// is left for a later sync, which finds it.
#[test]
fn a_slot_written_after_recording_is_resolved_before_commit() {
    let _serial = serial();
    set_mode(Mode::Shadow);
    let (heap, other) = (0x5107_0000usize, 0x5108_0000usize);
    let (gpu, other_gpu) = (0xabc0_0000u64, 0xabd0_0000u64);
    let (h, entries) = target_heap(8, gpu);
    let (o, other_entries) = target_heap(8, other_gpu);
    with(|p| {
        p.heaps.insert(heap, h);
        p.heaps.insert(other, o);
    });
    let old = DescriptorEntry::buffer(0x1_0000, 52 * 4);
    let new = DescriptorEntry::buffer(0x2_0000, 52 * 6);
    bound_slot((heap, 3), old, Dep::Range { start: 0x6a_0000_0000, end: 0x6a_0000_1000, resource: 0 });
    // Recorded: the op holds the heap (`gpu`). Then the title writes slot 3,
    // and slot 5 of the other heap.
    written(heap, 3, 0x1234);
    written(other, 5, 0x5678);
    assert_eq!(entries[3], old, "the write alone does not reach the heap");
    let resolver = |key: Key| match key {
        (k, 3) if k == heap => Some(resolved(new, 0x6b_0000_0000)),
        (k, 5) if k == other => Some(resolved(new, 0x6c_0000_0000)),
        _ => None,
    };
    let n = sync_with(Some(&HashSet::from([gpu])), &resolver);
    assert!(n >= 1);
    assert_eq!(entries[3], new, "resolved before the commit");
    assert_eq!(state(lock(&PREP).as_ref().unwrap(), (heap, 3)), State::Clean);
    assert_eq!(other_entries[5], DescriptorEntry::NULL, "a heap the batch does not bind is left");
    // Left for the next sync (the flag stays set): the all-heaps form finds it.
    sync_with(None, &resolver);
    assert_eq!(other_entries[5], new);
    with(|p| {
        p.heap_gone(heap);
        p.heap_gone(other);
    });
}

/// A remap under a buffer view after the list was recorded makes its slot
/// stale; the sync before the commit resolves it again. Texture slots
/// (stale at any remap, their entries come back unchanged) and views of a
/// released buffer (the title writes them again before use) are not.
#[test]
fn a_slot_a_remap_made_stale_is_resolved_before_commit() {
    let _serial = serial();
    set_mode(Mode::Shadow);
    let heap = 0x5109_0000usize;
    let gpu = 0xabe0_0000u64;
    let (h, entries) = target_heap(8, gpu);
    with(|p| {
        p.heaps.insert(heap, h);
    });
    let at = 0x6d_0000_0000u64;
    let old = DescriptorEntry::buffer(0x1_0000, 0x1000);
    let new = DescriptorEntry::buffer(0x3_0000, 0x1000);
    bound_slot((heap, 1), old, Dep::Range { start: at, end: at + 0x1000, resource: 0 });
    bound_slot((heap, 2), DescriptorEntry::texture(9, 0.0, 0), Dep::Texture { resource: 0 });
    bound_slot((heap, 4), old, Dep::Range { start: at + (64 << 20), end: at + (64 << 20) + 0x1000, resource: 0x5109 });
    remapped(at, 0x1000);
    with(|p| p.resource_gone(0x5109));
    let asked = std::sync::Mutex::new(Vec::new());
    let resolver = |key: Key| {
        if key.0 != heap {
            return None;
        }
        asked.lock().unwrap().push(key.1);
        Some(resolved(new, at))
    };
    sync_with(Some(&HashSet::from([gpu])), &resolver);
    assert_eq!(*asked.lock().unwrap(), vec![1], "only the remapped buffer view");
    assert_eq!(entries[1], new);
    assert_eq!(entries[4], old);
    with(|p| p.heap_gone(heap));
}

fn clean(p: &mut Prep, key: Key, dep: Dep) {
    let epoch = p.tex_epoch;
    let h = p.heaps.get_mut(&key.0).unwrap();
    let s = &mut h.slots[key.1 as usize];
    s.state = State::Clean;
    s.texture = matches!(dep, Dep::Texture { .. });
    s.epoch = epoch;
    p.set_dep(key, Some(dep));
}

fn state(p: &Prep, key: Key) -> State {
    p.state_of(key).unwrap()
}

#[test]
fn remaps_and_releases_make_only_their_slots_stale() {
    let _serial = serial();
    let mut p = Prep::default();
    let (h, other) = (0x1000usize, 0x2000usize);
    p.heaps.insert(h, bare_heap(8));
    p.heaps.insert(other, bare_heap(8));
    let mb = 1u64 << 20;
    clean(&mut p, (h, 0), Dep::Range { start: 0x40_0000_0000, end: 0x40_0000_0000 + mb, resource: 0x77 });
    clean(&mut p, (h, 1), Dep::Range { start: 0x40_0000_0000 + 8 * mb, end: 0x40_0000_0000 + 9 * mb, resource: 0 });
    clean(&mut p, (h, 2), Dep::Texture { resource: 0x88 });
    // Over 64 granules: on the list checked at every remap.
    clean(&mut p, (other, 3), Dep::Range { start: 0x50_0000_0000, end: 0x50_0000_0000 + 512 * mb, resource: 0 });
    clean(&mut p, (other, 4), Dep::Range { start: 0x60_0000_0000, end: 0x60_0000_1000, resource: 0x77 });
    assert!(p.huge.contains(&(other, 3)));

    // A remap over the first view's second half: it and the texture (any
    // remap, conservatively) go stale; the view 8 MiB on does not, nor
    // the views elsewhere.
    p.remapped(0x40_0000_0000 + mb / 2, mb);
    assert_eq!(state(&p, (h, 0)), State::Stale);
    assert_eq!(state(&p, (h, 1)), State::Clean);
    assert_eq!(state(&p, (h, 2)), State::Stale);
    assert_eq!(state(&p, (other, 3)), State::Clean);
    assert_eq!(state(&p, (other, 4)), State::Clean);
    // Inside the huge view.
    p.remapped(0x50_0000_0000 + 300 * mb, 4096);
    assert_eq!(state(&p, (other, 3)), State::Stale);
    // Releasing buffer 0x77: the views of it, in both heaps.
    clean(&mut p, (h, 0), Dep::Range { start: 0x40_0000_0000, end: 0x40_0000_0000 + mb, resource: 0x77 });
    p.resource_gone(0x77);
    assert_eq!(state(&p, (h, 0)), State::Stale);
    assert_eq!(state(&p, (other, 4)), State::Stale);
    assert_eq!(state(&p, (h, 1)), State::Clean);
    // A slot rewritten to another view leaves the old view's index.
    clean(&mut p, (h, 1), Dep::Range { start: 0x70_0000_0000, end: 0x70_0000_1000, resource: 0 });
    p.remapped(0x40_0000_0000 + 8 * mb, mb);
    assert_eq!(state(&p, (h, 1)), State::Clean);
    // A heap released: its slots leave every index.
    p.heap_gone(h);
    assert!(p.granules.values().all(|s| s.iter().all(|k| k.0 != h)));
    assert!(p.resources.values().all(|s| s.iter().all(|k| k.0 != h)));
    assert!(!p.textures.iter().any(|k| k.0 == h));
}

#[test]
fn title_buffers_by_address() {
    let _serial = serial();
    set_mode(Mode::Shadow);
    let start = 0x7b51_0000_0000u64;
    assert_eq!(buffer_extent(start + 8), None);
    buffer_made(0x91, start, 0x1000);
    buffer_made(0x92, start + 0x800, 0x100);
    // The one starting last at or below, if it holds the address.
    assert_eq!(buffer_extent(start + 0x810), Some((start + 0x800, start + 0x900)));
    assert_eq!(buffer_extent(start + 0x950), Some((start, start + 0x1000)));
    buffer_gone(0x92, start + 0x800);
    assert_eq!(buffer_extent(start + 0x810), Some((start, start + 0x1000)));
    buffer_gone(0x91, start);
    assert_eq!(buffer_extent(start + 8), None);
}

// ---------------------------------------------------------------------------
// Synthetic dispatches.

/// MSC's compute ABI: view heap at buffer 0, top level at 2 (user data;
/// root CBV; title root SRV as a one-view table; victory's stride table;
/// title root UAV as a one-view table). Reads every kind of binding the
/// layer makes and writes 16 words.
const MSL: &str = "#include <metal_stdlib>
using namespace metal;
struct Entry { device uint *va; ulong tex; ulong meta; };
struct Top { uint k; uint tbl; uint gx; uint n; device const uint *cbv; const device Entry *srv; device const uint *strides; const device Entry *uav; };
kernel void k(constant Top &t [[buffer(2)]], const device Entry *heap [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
    if (tid >= 16) { return; }
    uint base = t.tbl / 32;
    device const uint *cb = heap[base].va;
    device const uint *raw = heap[base + 1].va;
    device const uint *structured = heap[base + 2].va;
    device const uint *picked = heap[base + t.n].va;
    device uint *out = t.uav->va;
    out[tid] = t.cbv[tid] + t.srv->va[tid] * t.k + cb[tid] + raw[tid] * 3u + structured[tid * 2u] * 5u + picked[tid] * 7u
        + t.gx * 11u + t.strides[2] * 13u;
}
";

const R32_UINT: u32 = 42;
/// Regions of the title memory, 64 KiB apart.
const CBV: u64 = 0;
const RAW: u64 = 1;
const STRUCTURED: u64 = 2;
const OUT_HEAP: u64 = 3;
const TYPED: u64 = 4;
const ROOT_CBV: u64 = 5;
const ROOT_SRV: u64 = 6;
const ROOT_UAV: u64 = 7;
const OTHER: u64 = 8;
const REGION: u64 = 64 << 10;
const REGIONS: u64 = 10;

struct Fixture {
    m: &'static MetalBackend,
    title: u64,
    views: This,
    samplers: This,
    t: Translated,
    top: TopLevel,
    pso: Arc<MetalCompute>,
}

fn region(f: &Fixture, r: u64) -> u64 {
    f.title + r * REGION
}

fn srv_words(address: u64, first: u64, n: u32, stride: u32, format: u32, raw: bool) -> [u32; 16] {
    let mut d = [0u32; 16];
    d[..10].copy_from_slice(&[format, 1, 0x1688, 0, first as u32, (first >> 32) as u32, n, stride, u32::from(raw), 0]);
    (d[10], d[11]) = (address as u32, (address >> 32) as u32);
    d
}

fn uav_words(address: u64, n: u32) -> [u32; 16] {
    let mut d = [0u32; 16];
    d[..10].copy_from_slice(&[R32_TYPELESS, 1, 0, 0, n, 0, 0, 0, 1, 0]);
    (d[10], d[11]) = (address as u32, (address >> 32) as u32);
    d
}
const R32_TYPELESS: u32 = 39;
const BUFFER_RESOURCE: [u32; 14] = [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];

fn slot_handle(heap: This, index: u32) -> u64 {
    crate::descriptor::heap(heap).handle(index).unwrap()
}

impl Fixture {
    fn new() -> Self {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        // note_slot_dirty (the hook) runs with the Metal backend on.
        // SAFETY: set before anything reads it, one test per process.
        unsafe { std::env::set_var("VICTORY_METAL", "compute") };
        assert_eq!(super::super::mode(), super::super::Mode::Compute);
        let m: &'static MetalBackend = Box::leak(Box::new(MetalBackend::new().unwrap()));
        let _ = TEST_BACKEND.set(m);

        // Title memory committed in the middle of a reservation, so spans
        // over it end at the guard space.
        // SAFETY: fresh reservation, kept for the process.
        // Below 128 GiB where it can be (the memory directory, P2, covers
        // title addresses there only).
        let reserved = [0x10_0000_0000u64, 0x0c_0000_0000, 0x08_0000_0000, 0x14_0000_0000, 0]
            .into_iter()
            .map(|hint| unsafe { VirtualAlloc(hint as *const core::ffi::c_void, 32 << 20, MEM_RESERVE, PAGE_READWRITE) } as u64)
            .find(|&r| r != 0)
            .unwrap();
        // SAFETY: inside the reservation.
        let title = unsafe { VirtualAlloc((reserved + (16 << 20)) as *const core::ffi::c_void, (REGIONS * REGION) as usize, MEM_COMMIT, PAGE_READWRITE) } as u64;
        assert_eq!(title, reserved + (16 << 20));

        let host = HostShader {
            stage: HwStage::Cs,
            dxil: Vec::new(),
            user_data: vec![
                UserData { index: 0, slot: 0, root: RootType::Constants, dword: 0 },
                UserData { index: 1, slot: 1, root: RootType::Table, dword: 0 },
                UserData { index: 2, slot: 0, root: RootType::Other(USER_GROUP_COUNT_X), dword: 0 },
                UserData { index: 3, slot: 0, root: RootType::Constants, dword: 1 },
            ],
            samplers: Vec::new(),
            static_samplers: Vec::new(),
            root_cbvs: vec![2],
            root_srvs: vec![3, SLOT_STRIDES],
            root_uavs: vec![4],
            root_indexed_views: vec![victory_shader::resource::RootIndexedView { table_slot: 1, constant_slot: 0, constant_dword: 1, byte_offset: 0, shift: 5 }],
        };
        let used = |slot: u8, i: u32, kind: ResourceType| UsedResource {
            kind,
            root: RootType::Table,
            table_offset_dwords: 8 * i,
            lower_bound: i,
            stride: 0,
            dwords: 8,
            user_data: 0,
            slot,
        };
        let t = Translated {
            host,
            threads: Some([16, 1, 1]),
            used: vec![
                used(1, 0, ResourceType::Cbv),
                used(1, 1, ResourceType::Srv),
                used(1, 2, ResourceType::Srv),
                used(1, 3, ResourceType::Uav),
                used(1, 4, ResourceType::Srv),
                used(1, 5, ResourceType::Srv),
                used(5, 0, ResourceType::Sampler),
            ],
            stores: true,
        };
        let loc = |kind, space, slot, offset, size| Location { kind, space, slot, offset, size };
        let top = TopLevel::new(
            vec![
                loc(IrType::Constant, 0, 0, 0, 16),
                loc(IrType::Cbv, 1, 2, 16, 8),
                loc(IrType::Table, u32::MAX, u32::MAX, 24, 8),
                loc(IrType::Srv, 1, u32::from(SLOT_STRIDES), 32, 8),
                loc(IrType::Table, u32::MAX, u32::MAX, 40, 8),
            ],
            48,
        );
        assert_eq!(root_layout(&t.host).len(), 5);
        let pso = m.device.compute_pipeline_msl(MSL, "k").unwrap();
        let pso = Arc::new(MetalCompute { cost_ns: Default::default(), name: "prep test".into(), pso, threadgroup: [16, 1, 1], top_level: top.clone() });
        let f = Self { m, title, views: crate::descriptor::test_heap(16, false), samplers: crate::descriptor::test_heap(4, true), t, top, pso };
        // Root views name title buffers (what resource.rs tells both tables).
        for (k, r) in [ROOT_CBV, ROOT_SRV, ROOT_UAV, OTHER].into_iter().enumerate() {
            crate::shadow::register(0x5150_0000 + k, region(&f, r), REGION);
            buffer_made(0x5150_0000 + k, region(&f, r), REGION);
        }
        f.fill();
        f
    }

    fn words(&self, r: u64) -> *mut u32 {
        region(self, r) as *mut u32
    }

    fn fill(&self) {
        for r in 0..REGIONS {
            for i in 0..64u32 {
                // SAFETY: inside the committed title memory; no GPU work in flight.
                unsafe { self.words(r).add(i as usize).write_volatile((r as u32 + 1) * 1000 + i) };
            }
        }
    }

    /// The title's descriptor writes: view heap slots 0..=4, slot 5 left
    /// empty, one sampler.
    fn write_descriptors(&self) {
        let null = std::ptr::null();
        let cbv = region(self, CBV);
        crate::descriptor::create_cbv(null, &[cbv as u32, (cbv >> 32) as u32, 256, 0], slot_handle(self.views, 0));
        crate::descriptor::create_placed_srv(null, &BUFFER_RESOURCE, &srv_words(region(self, RAW), 0, 64, 0, R32_TYPELESS, true), slot_handle(self.views, 1));
        crate::descriptor::create_placed_srv(null, &BUFFER_RESOURCE, &srv_words(region(self, STRUCTURED), 0, 32, 8, 0, false), slot_handle(self.views, 2));
        crate::descriptor::create_placed_uav(null, &BUFFER_RESOURCE, &uav_words(region(self, OUT_HEAP), 64), slot_handle(self.views, 3));
        crate::descriptor::create_placed_srv(null, &BUFFER_RESOURCE, &srv_words(region(self, TYPED), 0, 64, 0, R32_UINT, false), slot_handle(self.views, 4));
        let sampler: [u32; 13] = [0x15, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0x7f7f_ffff];
        crate::descriptor::create_sampler(null, &sampler, slot_handle(self.samplers, 0));
    }

    fn roots(&self, n: u32) -> Vec<Root> {
        vec![
            Root::Constants(vec![3, n]),
            Root::Table(slot_handle(self.views, 0)),
            Root::View(region(self, ROOT_CBV)),
            Root::View(region(self, ROOT_SRV) + 16),
            Root::View(region(self, ROOT_UAV)),
            Root::Table(slot_handle(self.samplers, 0)),
        ]
    }

    fn bind(&self, prep: bool, n: u32) -> Result<MetalStage, Drop> {
        let heaps = [self.views as usize, self.samplers as usize];
        crate::draw::metal_bind_for_test(self.m, prep, &self.t, heaps, self.roots(n), self.top.clone(), 16, [1, 1])
    }

    fn op(&self, s: MetalStage) -> Arc<MetalOp> {
        Arc::new(MetalOp::Dispatch(MetalCmd {
            pso: self.pso.clone(),
            heap: s.heap,
            sampler_heap: s.sampler_heap,
            top: s.top,
            groups: [1, 1, 1],
            tables: s.tables,
            loop_counts: None,
            after_barrier: true,
        }))
    }

    fn out(&self) -> Vec<u32> {
        // SAFETY: read after the GPU work completed.
        (0..16).map(|i| unsafe { self.words(ROOT_UAV).add(i).read_volatile() }).collect()
    }
}

fn mismatch_list() -> Vec<(&'static str, u64)> {
    named(&CAT_NAMES, mismatches())
}

/// Shadow mode over a run of dispatches: the first binds the heaps (their
/// slots resolved at that bind), then the title rewrites descriptors over
/// wrapped memory (resolved at the write), memory is remapped (slots over
/// it resolved again at their next use), a slot is picked by another root
/// constant. The layer's bindings equal the record step's every time.
#[test]
#[ignore = "requires Metal"]
fn shadow_matches_the_record_step() {
    let _serial = serial();
    let _pool = victory_metal::Pool::new();
    set_mode(Mode::Shadow);
    set_eager(true);
    let f = Fixture::new();
    f.write_descriptors();
    let prep_before = crate::draw::metal_prep();
    for n in [2u32, 1] {
        let s = f.bind(true, n).expect("binds");
        assert_eq!(s.outcome, Drop::Ran);
    }
    assert_ne!(crate::draw::metal_prep(), prep_before, "shadow runs the record step too");
    // Rewritten over memory that is wrapped now: resolved at the write.
    let resolved = stats()[Stat::WriteResolved as usize];
    f.write_descriptors();
    let null = std::ptr::null();
    crate::descriptor::create_placed_srv(null, &BUFFER_RESOURCE, &srv_words(region(&f, RAW), 4, 32, 0, R32_TYPELESS, true), slot_handle(f.views, 1));
    assert!(stats()[Stat::WriteResolved as usize] >= resolved + 4, "{:?}", named(&STAT_NAMES, stats()));
    f.bind(true, 2).unwrap();
    // A remap over the raw view's memory and the typed one's.
    crate::backend::metal::title_memory_remapped(region(&f, RAW), REGION);
    crate::backend::metal::title_memory_remapped(region(&f, TYPED), 4096);
    f.bind(true, 4).unwrap();
    f.bind(true, 3).unwrap();
    let st = stats();
    println!("stats {:?}", named(&STAT_NAMES, st));
    println!("mismatches {:?}", mismatch_list());
    assert_eq!(st[Stat::Compared as usize], 5);
    assert!(st[Stat::FlushResolved as usize] >= 6, "the heaps' slots resolved at the first bind");
    assert!(st[Stat::Hits as usize] > 0);
    assert!(st[Stat::Invalidated as usize] >= 2, "remapped slots went stale");
    assert_eq!(real_mismatches(), 0, "{:?}", mismatch_list());
}

/// The comparison catches what the layer gets wrong (user data it
/// computes wrongly); a descriptor the title rewrites without the hook (it
/// copies descriptors itself, as run A showed in game) the layer notices
/// at use by the changed words and resolves again, as the record step.
#[test]
#[ignore = "requires Metal"]
fn shadow_catches_mutations() {
    let _serial = serial();
    let _pool = victory_metal::Pool::new();
    set_mode(Mode::Shadow);
    let f = Fixture::new();
    f.write_descriptors();
    f.bind(true, 2).unwrap();
    assert_eq!(real_mismatches(), 0, "{:?}", mismatch_list());

    fault_user_data(true);
    f.bind(true, 2).unwrap();
    fault_user_data(false);
    assert_eq!(mismatches()[Cat::UserData as usize], 1, "{:?}", mismatch_list());

    // Slot 1 takes slot 3's descriptor words behind the hook's back.
    // SAFETY: both are 32-byte slots of the heap.
    unsafe {
        let words = (slot_handle(f.views, 3) as *const [u32; 8]).read_unaligned();
        (slot_handle(f.views, 1) as *mut [u32; 8]).write_unaligned(words);
    }
    let unhooked = stats()[Stat::Unhooked as usize];
    f.bind(true, 2).unwrap();
    println!("mismatches {:?}", mismatch_list());
    for s in lock(&SAMPLES_SEEN).iter() {
        println!("sample {s}");
    }
    assert!(stats()[Stat::Unhooked as usize] > unhooked, "the rewrite noticed at use");
    assert_eq!(mismatches()[Cat::HeapEntry as usize], 0, "{:?}", mismatch_list());
    assert_eq!(mismatches()[Cat::Stride as usize], 0, "{:?}", mismatch_list());
    assert_eq!(mismatches()[Cat::UserData as usize], 1);
}

/// `on`: the same dispatch bound by the layer gives the record step's GPU
/// output, and binding it calls none of the record step's D3D12-era prep
/// (`draw::metal_prep` unchanged); the record step's binding calls them.
#[test]
#[ignore = "requires Metal"]
fn on_mode_output_matches_the_record_step() {
    let _serial = serial();
    let _pool = victory_metal::Pool::new();
    // On from the start: the title's writes reach the layer (resolved at
    // its first bind); the first binding below is the record step's alone.
    set_mode(Mode::On);
    let f = Fixture::new();
    f.write_descriptors();

    let before = crate::draw::metal_prep();
    let old = f.bind(false, 2).expect("record step binds");
    let after = crate::draw::metal_prep();
    assert_eq!(old.outcome, Drop::Ran);
    let old_calls: u64 = (0..3).map(|k| after[k] - before[k]).sum();
    assert!(old_calls >= 7, "heap syncs + slot refreshes + root extents: {before:?} -> {after:?}");
    assert!(f.m.run(&[f.op(old)]), "old bindings ran");
    let want = f.out();

    f.fill();
    assert_ne!(f.out(), want);
    set_mode(Mode::On);
    let before = crate::draw::metal_prep();
    let new = f.bind(true, 2).expect("layer binds");
    assert_eq!(crate::draw::metal_prep(), before, "on mode calls no record-step prep");
    assert_eq!(new.outcome, Drop::Ran);
    assert!(f.m.run(&[f.op(new)]), "new bindings ran");
    let got = f.out();
    println!("old {want:?}\nnew {got:?}\nstats {:?}", named(&STAT_NAMES, stats()));
    assert_eq!(got, want);
    assert!(stats()[Stat::FlushResolved as usize] >= 6, "the title's writes resolved at the first bind");
    // The expected words, worked out on the CPU (region r word i = (r+1)*1000 + i).
    let w = |r: u64, i: u32| (r as u32 + 1) * 1000 + i;
    for i in 0..16u32 {
        let stride_word = 8; // structured, 8 bytes, not integer-typed
        let e = w(ROOT_CBV, i) + w(ROOT_SRV, i + 4) * 3 + w(CBV, i) + w(RAW, i) * 3 + w(STRUCTURED, i * 2) * 5 + w(STRUCTURED, i) * 7 + 11 + stride_word * 13;
        assert_eq!(got[i as usize], e, "word {i}");
    }
    // Again: everything clean, still no record-step prep.
    let before = crate::draw::metal_prep();
    let hits = stats()[Stat::Hits as usize];
    f.bind(true, 2).unwrap();
    assert_eq!(crate::draw::metal_prep(), before);
    assert!(stats()[Stat::Hits as usize] >= hits + 7);
}

// ---------------------------------------------------------------------------
// P2: title memory by address; indirect dispatches.

/// MSC's compute ABI with victory's memory directory: user data (a title
/// address in two root constants, the memory views' first heap slot), the
/// directory (`SLOT_MEMORY`) and the faults buffer (`SLOT_FAULTS`). Each
/// thread finds its word through the directory and writes it, plus one,
/// 64 KiB further on.
const MEMORY_MSL: &str = "#include <metal_stdlib>
using namespace metal;
struct Entry { device uint *va; ulong tex; ulong meta; };
struct Top { uint lo; uint hi; uint base; uint pad; device const uint *dir; device uint *faults; };
device uint *at(constant Top &t, const device Entry *heap, ulong va) {
    uint page = uint(va >> 16);
    uint n = t.dir[2 * page];
    uint off = t.dir[2 * page + 1];
    return (device uint *)((device uchar *)heap[t.base + n].va + off + (va & 0xffff));
}
kernel void k(constant Top &t [[buffer(2)]], const device Entry *heap [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
    if (tid >= 16) { return; }
    ulong va = ((ulong(t.hi) << 32) | t.lo) + tid * 4;
    *at(t, heap, va + 0x10000) = *at(t, heap, va) + 1u;
}
";

fn memory_shader() -> (Translated, TopLevel) {
    use victory_shader::emit::{SLOT_FAULTS, SLOT_MEMORY, USER_MEMORY_BASE};
    let host = HostShader {
        stage: HwStage::Cs,
        dxil: Vec::new(),
        user_data: vec![
            UserData { index: 0, slot: 0, root: RootType::Constants, dword: 0 },
            UserData { index: 1, slot: 0, root: RootType::Constants, dword: 1 },
            UserData { index: 2, slot: 0, root: RootType::Other(USER_MEMORY_BASE), dword: 0 },
            UserData { index: 3, slot: 0, root: RootType::Constants, dword: 2 },
        ],
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_cbvs: Vec::new(),
        root_srvs: vec![SLOT_MEMORY],
        root_uavs: vec![SLOT_FAULTS],
        root_indexed_views: Vec::new(),
    };
    let loc = |kind, slot: u8, offset, size| Location { kind, space: if offset == 0 { 0 } else { 1 }, slot: u32::from(slot), offset, size };
    let top = TopLevel::new(vec![loc(IrType::Constant, 0, 0, 16), loc(IrType::Srv, SLOT_MEMORY, 16, 8), loc(IrType::Uav, SLOT_FAULTS, 24, 8)], 32);
    (Translated { host, threads: Some([16, 1, 1]), used: Vec::new(), stores: true }, top)
}

/// A memory-directory shader (which P1 left to the record step): shadow
/// finds the layer's directory, views and user data equal to the record
/// step's (the run of views compared too), and on mode gives the same
/// memory afterwards, without falling back and without record-step prep.
#[test]
#[ignore = "requires Metal"]
fn memory_directory_matches_the_record_step() {
    let _serial = serial();
    let _pool = victory_metal::Pool::new();
    set_mode(Mode::Shadow);
    let f = Fixture::new();
    assert!(f.title + REGIONS * REGION < 128 << 30, "title memory at {:#x}: past the directory", f.title);
    f.write_descriptors();
    let (t, top) = memory_shader();
    let pso = f.m.device.compute_pipeline_msl(MEMORY_MSL, "k").unwrap();
    let pso = Arc::new(MetalCompute { cost_ns: Default::default(), name: "memory test".into(), pso, threadgroup: [16, 1, 1], top_level: top.clone() });
    let va = region(&f, RAW) + 0x40;
    let roots = vec![Root::Constants(vec![va as u32, (va >> 32) as u32, 0])];
    let heaps = [f.views as usize, f.samplers as usize];
    let bind = |prep| crate::draw::metal_bind_for_test(f.m, prep, &t, heaps, roots.clone(), top.clone(), 16, [1, 1]);
    let op = |s: MetalStage| {
        Arc::new(MetalOp::Dispatch(MetalCmd { pso: pso.clone(), heap: s.heap, sampler_heap: s.sampler_heap, top: s.top, groups: [1, 1, 1], tables: s.tables, loop_counts: None, after_barrier: true }))
    };
    let out = |_: &Fixture| -> Vec<u32> { (0..16).map(|i| unsafe { ((va + 0x10000) as *const u32).add(i).read_volatile() }).collect() };

    // Shadow: two comparisons (the run of views compared at the first).
    for _ in 0..2 {
        let s = bind(true).expect("binds");
        assert_eq!(s.outcome, Drop::Ran);
    }
    let st = stats();
    println!("stats {:?}\nmismatches {:?}", named(&STAT_NAMES, st), mismatch_list());
    assert_eq!(st[Stat::Compared as usize], 2);
    assert_eq!(st[Stat::Memory as usize], 2);
    assert_eq!(real_mismatches(), 0, "{:?}", mismatch_list());
    assert_eq!(mismatches()[Cat::Unsupported as usize], 0, "no fallback any more");

    // The record step's GPU result, then the layer's.
    let old = bind(false).unwrap();
    assert!(f.m.run(&[op(old)]));
    let want = out(&f);
    let expect: Vec<u32> = (0..16u32).map(|i| (RAW as u32 + 1) * 1000 + 16 + i + 1).collect();
    assert_eq!(want, expect, "the record step's result");
    f.fill();
    set_mode(Mode::On);
    let before = crate::draw::metal_prep();
    let new = bind(true).unwrap();
    assert_eq!(crate::draw::metal_prep(), before, "on mode: no record-step prep");
    assert_eq!(stats()[Stat::Fallback as usize], 0);
    assert!(f.m.run(&[op(new)]));
    assert_eq!(out(&f), want);
}

/// MSL for indirect dispatches: as [`MSL`], each group writing its own 16 words.
const INDIRECT_MSL: &str = "#include <metal_stdlib>
using namespace metal;
struct Entry { device uint *va; ulong tex; ulong meta; };
struct Top { uint k; uint tbl; uint gx; uint n; device const uint *cbv; const device Entry *srv; device const uint *strides; const device Entry *uav; };
kernel void k(constant Top &t [[buffer(2)]], const device Entry *heap [[buffer(0)]], uint lt [[thread_position_in_threadgroup]], uint g [[threadgroup_position_in_grid]]) {
    uint base = t.tbl / 32;
    device uint *out = t.uav->va;
    out[g * 16u + lt] = t.cbv[lt] + heap[base + 1].va[lt] * 3u + heap[base + t.n].va[lt] * 7u + g * 100u + t.gx;
}
";

/// An indirect dispatch (two groups from title-memory records) bound by the
/// layer: shadow 0 mismatches, and on mode writes what the record step's
/// binding writes, without record-step prep.
#[test]
#[ignore = "requires Metal"]
fn indirect_dispatch_matches_the_record_step() {
    let _serial = serial();
    use crate::backend::metal::MetalDispatchIndirect;
    let _pool = victory_metal::Pool::new();
    set_mode(Mode::Shadow);
    let f = Fixture::new();
    f.write_descriptors();
    let pso = f.m.device.compute_pipeline_msl(INDIRECT_MSL, "k").unwrap();
    let pso = Arc::new(MetalCompute { cost_ns: Default::default(), name: "indirect test".into(), pso, threadgroup: [16, 1, 1], top_level: f.top.clone() });
    // Records in title memory (the last region): two groups.
    let records = region(&f, REGIONS - 1);
    // SAFETY: inside the title memory.
    unsafe { (records as *mut [u32; 3]).write([2, 1, 1]) };
    let heaps = [f.views as usize, f.samplers as usize];
    // As `metal_dispatch_indirect` binds: no thread limit, one group.
    let bind = |prep| crate::draw::metal_bind_for_test(f.m, prep, &f.t, heaps, f.roots(2), f.top.clone(), 0, [1, 1]);
    let op = |s: MetalStage| {
        let (rb, ro) = f.m.chunks().window_buffer(records, 12).unwrap();
        Arc::new(MetalOp::DispatchIndirect(MetalDispatchIndirect {
            pso: pso.clone(),
            heap: s.heap,
            sampler_heap: s.sampler_heap,
            top: s.top,
            tables: s.tables,
            records: rb,
            records_offset: ro,
            stride: 12,
            max: 1,
            count: None,
            records_va: records,
            count_va: None,
            group_base_at: s.group_base_at,
        }))
    };
    let out = |f: &Fixture| -> Vec<u32> { (0..32).map(|i| unsafe { f.words(ROOT_UAV).add(i).read_volatile() }).collect() };

    bind(true).unwrap();
    assert_eq!(real_mismatches(), 0, "{:?}", mismatch_list());
    let old = bind(false).unwrap();
    assert!(f.m.run(&[op(old)]));
    let want = out(&f);
    let w = |r: u64, i: u32| (r as u32 + 1) * 1000 + i;
    for g in 0..2u32 {
        for i in 0..16u32 {
            assert_eq!(want[(g * 16 + i) as usize], w(ROOT_CBV, i) + w(RAW, i) * 3 + w(STRUCTURED, i) * 7 + g * 100 + 1, "group {g} word {i}");
        }
    }
    f.fill();
    // SAFETY: as above (fill rewrote it).
    unsafe { (records as *mut [u32; 3]).write([2, 1, 1]) };
    set_mode(Mode::On);
    let before = crate::draw::metal_prep();
    let new = bind(true).unwrap();
    assert_eq!(crate::draw::metal_prep(), before);
    assert!(f.m.run(&[op(new)]));
    assert_eq!(out(&f), want);
}

// ---------------------------------------------------------------------------
// P3: draws.

/// A vertex stage reading its positions through MSC's vertex table, and a
/// fragment stage reading what the compute fixture's shader reads (root
/// constants, a table offset, root CBV, a root SRV one-view table, three
/// heap slots, the stride table) into one float.
const DRAW_MSL: &str = "#include <metal_stdlib>
using namespace metal;
struct Entry { device uint *va; ulong tex; ulong meta; };
struct VB { device const float4 *p; uint len; uint stride; };
struct Top { uint k; uint tbl; uint gx; uint n; device const uint *cbv; const device Entry *srv; device const uint *strides; };
vertex float4 vs(uint id [[vertex_id]], constant VB *vt [[buffer(6)]]) { return vt[0].p[id]; }
fragment float4 fs(constant Top &t [[buffer(2)]], const device Entry *heap [[buffer(0)]]) {
    uint base = t.tbl / 32;
    uint v = t.k + t.cbv[0] + heap[base].va[0] + heap[base + 1].va[0] * 3u + heap[base + 2].va[0] * 5u + t.srv->va[0] * 7u
        + t.strides[2] * 11u + heap[base + t.n].va[1] * 13u + t.gx;
    return float4(float(v), 0, 0, 1);
}
";

/// Title regions of the draw: positions, indices (in `OTHER`, a title buffer).
const POSITIONS: u64 = 0;
const INDICES: u64 = 0x1000;
/// Indirect draw records (vertex count, instances, first vertex, first instance).
const RECORDS: u64 = 0x2000;

struct DrawFixture {
    f: Fixture,
    stages: [Translated; 2],
    g: Arc<crate::backend::metal_draw::MetalGraphics>,
    colour: Arc<crate::backend::metal_texture::MetalTexture>,
    rtv: Vec<u8>,
}

fn texture(m: &MetalBackend, key: usize, format: u32, pixel: victory_metal::sys::WMTPixelFormat) -> Arc<crate::backend::metal_texture::MetalTexture> {
    use victory_metal::sys;
    let texture = m
        .device
        .new_texture(&victory_metal::texture::TextureDescriptor {
            pixel_format: pixel,
            width: 4,
            height: 4,
            usage: sys::WMTTextureUsage(1 | 2 | 4 | 0x10),
            options: sys::WMTResourceOptions(0x20),
            ..Default::default()
        })
        .unwrap();
    // SAFETY: ResourceDesc is an integer-only C record.
    let mut desc: crate::resource::ResourceDesc = unsafe { std::mem::zeroed() };
    (desc.width, desc.height, desc.dimension, desc.format, desc.sample_count) = (4, 4, 3, format, 1);
    let t = Arc::new(crate::backend::metal_texture::MetalTexture { bytes: 0, companion: Default::default(), twin: None, texture, pixel, desc, mips: 1, slices: 1 });
    m.textures.lock().unwrap().insert(key, Some(t.clone()));
    t
}

const COLOUR_RESOURCE: usize = 0x6c01;
const DEPTH_RESOURCE: usize = 0x6c02;

impl DrawFixture {
    /// `depth`: with a depth view (a D32 texture through its companion).
    fn new(depth: bool) -> Self {
        use crate::backend::metal_draw::{MetalGraphics, STAGE_FRAGMENT, STAGE_VERTEX};
        use victory_metal::render::{ColorDesc, DepthStencilDesc, RenderPipelineDesc};
        use victory_metal::sys::WMTPixelFormat as P;
        let f = Fixture::new();
        f.write_descriptors();
        let m = f.m;
        let colour = texture(m, COLOUR_RESOURCE, 41, P::WMTPixelFormatR32Float);
        let mut rtv = vec![0u8; 256];
        let null = std::ptr::null();
        crate::descriptor::create_rtv(null, COLOUR_RESOURCE as This, &[41, 4, 0, 0, 0, 0], rtv.as_mut_ptr() as u64);
        let colour_pixel = m.attachment(COLOUR_RESOURCE as This, 41, 0, 0, false).expect("colour attachment").pixel;
        let depth_pixel = if depth {
            texture(m, DEPTH_RESOURCE, 39, P::WMTPixelFormatR32Float);
            crate::descriptor::create_dsv(null, DEPTH_RESOURCE as This, &[40, 3, 0, 0, 0, 0], rtv.as_mut_ptr() as u64 + 128);
            m.attachment(DEPTH_RESOURCE as This, 40, 0, 0, true).expect("depth attachment").pixel
        } else {
            0
        };
        let lib = m.device.library_msl(DRAW_MSL).unwrap();
        let mut colors = [ColorDesc::default(); 8];
        colors[0].pixel_format = colour_pixel;
        colors[0].write_mask = 0xf;
        let desc = RenderPipelineDesc { colors, depth_format: depth_pixel, sample_count: 1, ..Default::default() };
        let pso = m.device.render_pipeline_desc((&lib, "vs"), Some((&lib, "fs")), &desc).unwrap();
        let dss = m.device.depth_stencil_state(&DepthStencilDesc { depth_write: false, depth_compare: 7, ..Default::default() }).unwrap();
        // The fragment stage reads what the compute fixture's shader reads.
        let mut fs = Translated { host: f.t.host.clone(), threads: None, used: f.t.used.clone(), stores: false };
        fs.host.stage = HwStage::Ps;
        fs.host.root_uavs.clear();
        fs.used.retain(|u| u.kind != ResourceType::Uav);
        let vs_host = HostShader { stage: HwStage::Vs, user_data: Vec::new(), root_cbvs: Vec::new(), root_srvs: Vec::new(), root_uavs: Vec::new(), root_indexed_views: Vec::new(), ..fs.host.clone() };
        let vs = Translated { host: vs_host, threads: None, used: Vec::new(), stores: false };
        let loc = |kind, space, slot, offset, size| Location { kind, space, slot, offset, size };
        let fs_top = TopLevel::new(
            vec![
                loc(IrType::Constant, 0, 0, 0, 16),
                loc(IrType::Cbv, 1, 2, 16, 8),
                loc(IrType::Table, u32::MAX, u32::MAX, 24, 8),
                loc(IrType::Srv, 1, u32::from(SLOT_STRIDES), 32, 8),
            ],
            40,
        );
        assert_eq!(root_layout(&fs.host).len(), 4);
        let g = Arc::new(MetalGraphics {
            cost_ns: 1.into(),
            name: "prep draw test".into(),
            pso,
            dss,
            depth_write: false,
            stencil_write: false,
            raster: [0; 4],
            bias: [0.0; 3],
            stages: vec![(TopLevel::new(Vec::new(), 0), STAGE_VERTEX), (fs_top, STAGE_FRAGMENT)],
            vertex_slots: 1,
            mesh: false,
            mesh_threads: [0; 3],
            geometry: None,
            colors: {
                let mut c = [0; 8];
                c[0] = colour_pixel;
                c
            },
            depth: depth_pixel,
            stencil: 0,
            samples: 1,
        });
        // A triangle over the whole target, and its indices.
        let positions: [[f32; 4]; 3] = [[-1.0, -1.0, 0.5, 1.0], [3.0, -1.0, 0.5, 1.0], [-1.0, 3.0, 0.5, 1.0]];
        // SAFETY: inside the title memory (the `OTHER` region).
        unsafe {
            ((region(&f, OTHER) + POSITIONS) as *mut [[f32; 4]; 3]).write(positions);
            ((region(&f, OTHER) + INDICES) as *mut [u32; 4]).write([0, 1, 2, 2]);
            ((region(&f, OTHER) + RECORDS) as *mut [u32; 4]).write([3, 1, 0, 0]);
        }
        Self { f, stages: [vs, fs], g, colour, rtv }
    }

    fn state(&self, depth: bool) -> crate::draw::DrawTestState {
        let f = &self.f;
        let mut vertex = [crate::draw::VertexView::default(); 32];
        vertex[0] = crate::draw::VertexView { address: region(f, OTHER) + POSITIONS, size: 48, stride: 16 };
        crate::draw::DrawTestState {
            heaps: [f.views as usize, f.samplers as usize],
            roots: f.roots(2),
            topology: 4, // triangle list
            vertex,
            index: crate::draw::IndexView { address: region(f, OTHER) + INDICES, size: 16, format: 42 },
            targets: vec![self.rtv.as_ptr() as u64],
            depth: if depth { self.rtv.as_ptr() as u64 + 128 } else { 0 },
            viewports: vec![windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT { TopLeftX: 0.0, TopLeftY: 0.0, Width: 4.0, Height: 4.0, MinDepth: 0.0, MaxDepth: 1.0 }],
            scissors: vec![windows::Win32::Foundation::RECT { left: 0, top: 0, right: 4, bottom: 3 }],
            blend: Some([0.25, 0.5, 0.75, 1.0]),
            stencil: Some(7),
        }
    }

    fn draw(&self, prep: bool, st: &crate::draw::DrawTestState, kind: crate::backend::metal_draw::DrawKindIn) -> Result<MetalDraw, crate::backend::metal_draw::DrawDrop> {
        let stages = [&self.stages[0], &self.stages[1]];
        crate::draw::metal_draw_for_test(self.f.m, prep, st, &stages, self.g.clone(), kind)
    }

    /// Runs `draw` after clearing the colour target; its 16 texels.
    fn run(&self, draw: MetalDraw) -> Vec<f32> {
        use crate::backend::metal_draw::MetalClear;
        let m = self.f.m;
        let target = m.attachment(COLOUR_RESOURCE as This, 41, 0, 0, false).unwrap();
        let clear = Arc::new(MetalOp::Clear(MetalClear { target, color: Some([0.0; 4]), depth: None, stencil: None, has_stencil: false, rects: Vec::new() }));
        assert!(m.run(&[clear, Arc::new(MetalOp::Draw(draw))]), "draw ran");
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        // SAFETY: a fresh page, kept (test process).
        let mem = unsafe { VirtualAlloc(std::ptr::null(), 4096, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        // SAFETY: as above.
        let out = unsafe { m.device.wrap(mem, 4096) }.unwrap();
        let cb = m.queue.command_buffer().unwrap();
        let mut blit = cb.blit_encoder().unwrap();
        blit.copy_from_texture_to_buffer(&self.colour.texture, 0, 0, [0; 3], [4, 4, 1], &out, 0, 16, 64);
        blit.finish();
        cb.commit();
        cb.wait().unwrap();
        // SAFETY: 16 floats written by the blit.
        unsafe { std::slice::from_raw_parts(mem.cast::<f32>(), 16).to_vec() }
    }
}

use crate::backend::metal_draw::{DrawKindIn, MetalDraw};

const VERTICES: DrawKindIn = DrawKindIn::Vertices { count: 3, instances: 1, first: 0, first_instance: 0 };
const INDEXED: DrawKindIn = DrawKindIn::Indexed { count: 3, instances: 1, first: 0, base: 0, first_instance: 0 };

fn indirect(f: &Fixture) -> DrawKindIn {
    DrawKindIn::Indirect { indexed: false, records: region(f, OTHER) + RECORDS, stride: 16, max: 1, count: None }
}

/// Shadow over draws (vertices and indexed, with and without a depth view,
/// a refused one): every field of the layer's draw equals the record
/// step's (stages, targets, vertex table, index buffer, viewport, scissor,
/// blend, stencil reference, primitive).
#[test]
#[ignore = "requires Metal"]
fn draw_shadow_matches_the_record_step() {
    let _serial = serial();
    let _pool = victory_metal::Pool::new();
    set_mode(Mode::Shadow);
    let d = DrawFixture::new(true);
    let with_depth = d.state(true);
    for kind in [VERTICES, INDEXED, VERTICES, indirect(&d.f)] {
        d.draw(true, &with_depth, kind).expect("draws");
    }
    // A console topology (quads): list indices made at record time, from
    // the vertex ids and from the title's index buffer.
    let mut quads = d.state(true);
    quads.topology = crate::draw::QUADS;
    d.draw(true, &quads, DrawKindIn::Vertices { count: 4, instances: 1, first: 0, first_instance: 0 }).expect("quads");
    d.draw(true, &quads, DrawKindIn::Indexed { count: 4, instances: 1, first: 0, base: 0, first_instance: 0 }).expect("indexed quads");
    // Without the depth view, the pipeline (made for one) does not fit: both refuse.
    let refused = d.draw(true, &d.state(false), VERTICES);
    assert!(matches!(refused, Err(crate::backend::metal_draw::DrawDrop::Targets)));
    // An index buffer in a format the title cannot use: both refuse.
    let mut bad = d.state(true);
    bad.index.format = 10;
    assert!(d.draw(true, &bad, INDEXED).is_err());
    let st = stats();
    println!("stats {:?}\nmismatches {:?}", named(&STAT_NAMES, st), mismatch_list());
    assert_eq!(st[Stat::DrawsCompared as usize], 8);
    assert_eq!(real_mismatches(), 0, "{:?}", mismatch_list());
    assert_eq!(st[Stat::Compared as usize], 0, "draw stages are compared as draws");
}

/// The draw comparison catches a wrong field (the blend factor flipped in
/// the layer's draw); a descriptor rewritten without the hook is noticed
/// at use and resolved again.
#[test]
#[ignore = "requires Metal"]
fn draw_shadow_catches_mutations() {
    let _serial = serial();
    let _pool = victory_metal::Pool::new();
    set_mode(Mode::Shadow);
    let d = DrawFixture::new(false);
    let st = d.state(false);
    d.draw(true, &st, VERTICES).unwrap();
    assert_eq!(real_mismatches(), 0, "{:?}", mismatch_list());
    draws::FAULT_BLEND.store(true, Relaxed);
    d.draw(true, &st, VERTICES).unwrap();
    draws::FAULT_BLEND.store(false, Relaxed);
    assert_eq!(mismatches()[Cat::Blend as usize], 1, "{:?}", mismatch_list());
    // SAFETY: both are 32-byte slots of the heap.
    unsafe {
        let words = (slot_handle(d.f.views, 3) as *const [u32; 8]).read_unaligned();
        (slot_handle(d.f.views, 1) as *mut [u32; 8]).write_unaligned(words);
    }
    let unhooked = stats()[Stat::Unhooked as usize];
    d.draw(true, &st, VERTICES).unwrap();
    for s in lock(&SAMPLES_SEEN).iter() {
        println!("sample {s}");
    }
    assert!(stats()[Stat::Unhooked as usize] > unhooked, "the rewrite noticed at use");
    assert_eq!(mismatches()[Cat::HeapEntry as usize], 0, "{:?}", mismatch_list());
}

/// On mode: the layer's draws give the record step's pixels, and building
/// them calls none of the record step's prep (`draw::metal_prep`
/// unchanged), where the record step's calls it for every stage.
#[test]
#[ignore = "requires Metal"]
fn draw_on_mode_pixels_match_the_record_step() {
    let _serial = serial();
    let _pool = victory_metal::Pool::new();
    set_mode(Mode::On);
    let d = DrawFixture::new(false);
    let st = d.state(false);
    let w = |r: u64, i: u32| (r as u32 + 1) * 1000 + i;
    // Rows 0..3 drawn (the scissor), row 3 left clear.
    let value = (3 + w(ROOT_CBV, 0) + w(CBV, 0) + w(RAW, 0) * 3 + w(STRUCTURED, 0) * 5 + w(ROOT_SRV, 4) * 7 + 8 * 11 + w(STRUCTURED, 1) * 13 + 1) as f32;
    let expect: Vec<f32> = (0..16).map(|k| if k < 12 { value } else { 0.0 }).collect();
    for kind in [VERTICES, INDEXED, indirect(&d.f)] {
        let before = crate::draw::metal_prep();
        let old = d.draw(false, &st, kind).expect("record step");
        let after = crate::draw::metal_prep();
        let calls: u64 = (0..3).map(|k| after[k] - before[k]).sum();
        assert!(calls >= 6, "record step prep {before:?} -> {after:?}");
        let want = d.run(old);
        assert_eq!(want, expect, "record step pixels ({kind:?})");
        let before = crate::draw::metal_prep();
        let new = d.draw(true, &st, kind).expect("layer");
        assert_eq!(crate::draw::metal_prep(), before, "on mode: no record-step prep ({kind:?})");
        let got = d.run(new);
        assert_eq!(got, want, "{kind:?}");
    }
    println!("stats {:?}", named(&STAT_NAMES, stats()));
    assert_eq!(stats()[Stat::DrawFallback as usize], 0);
}
