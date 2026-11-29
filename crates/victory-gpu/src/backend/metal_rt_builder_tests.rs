//! A stage of the title's ray-tracing structure builder (`XboxBvhBuilder`)
//! run on Metal as the game runs it: translated with the Metal settings,
//! converted by MSC, its root views (from the spilled user-data table) bound
//! as one-view tables, dispatched through `MetalBackend::run`, and compared
//! with a CPU reference.
//!
//! The container is the title's, so it is read from outside the repository:
//! `VICTORY_RT_PREFIX_SUM=<path of PrefixSum256's .cdxil>` (a wave64 program:
//! each thread takes four counts, a 64-lane scan by `ds_swizzle` and
//! `v_readlane` turns them into an exclusive prefix sum written back in
//! place, and with bit 0 of its constant set lane 63 stores the group's
//! total at `u1 + 4 * group`). The test is ignored without it.

use super::*;
use victory_metal::ir::DescriptorEntry;
use victory_shader::native::RootType;

/// Runs a PrefixSum-shaped builder program over `groups` groups of 256
/// counts, of whose threads (64 a group) the first `limit` run (0: all, the
/// dispatch's `USER_DISPATCH_THREADS_X`); returns (counts after, totals).
fn run_prefix_sum(backend: &MetalBackend, shader: &victory_shader::emit::HostShader, counts: &[u32], groups: u64, flag: u32, limit: u32) -> (Vec<u32>, Vec<u32>, f64) {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
    const BYTES: usize = 64 << 10;
    let alloc = || {
        // SAFETY: a fresh zeroed allocation, never freed (test).
        let mem = unsafe { VirtualAlloc(std::ptr::null(), BYTES, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        assert!(!mem.is_null());
        // SAFETY: as above.
        let buffer = unsafe { backend.device.wrap(mem, BYTES as u64) }.unwrap();
        (mem.cast::<u32>(), buffer)
    };
    let (data, data_buf) = alloc();
    let (totals, totals_buf) = alloc();
    // SAFETY: BYTES is more than the counts.
    unsafe { std::ptr::copy_nonoverlapping(counts.as_ptr(), data, counts.len()) };
    // SAFETY: as above; totals start as a marker.
    unsafe { std::slice::from_raw_parts_mut(totals, 64).fill(0xdead_beef) };
    let (heap_mem, heap) = alloc();
    let _ = heap_mem;
    backend.chunks().residency().add(&[data_buf.handle(), totals_buf.handle(), heap.handle()]);
    backend.chunks().residency().commit();
    let (pso, conv) = backend.device.compute_pipeline_dxil(&shader.dxil, &root_params(shader), &static_samplers(shader)).unwrap();
    let mp = Arc::new(MetalCompute {
        cost_ns: Default::default(),
        name: "rt builder PrefixSum256".to_owned(),
        pso,
        threadgroup: conv.threadgroup.map(u64::from),
        top_level: conv.top_level.clone(),
    });
    let mut top = conv.top_level.clone();
    let mut tables = Vec::new();
    for (i, r) in root_layout(shader).into_iter().enumerate() {
        match r {
            RootSlot::Constants(n) => {
                let mut words = vec![0u32; n as usize];
                for u in &shader.user_data {
                    let value = match (u.root, u.slot, u.dword) {
                        (RootType::Constants, 2, 0) => flag,
                        (RootType::Descriptor, 0, d) => (data_buf.gpu_address >> (32 * d)) as u32,
                        (RootType::Descriptor, 1, d) => (totals_buf.gpu_address >> (32 * d)) as u32,
                        // The views begin on the buffers' first byte.
                        (RootType::Other(victory_shader::emit::USER_VIEW_BIAS), _, _) => 0,
                        (RootType::Other(victory_shader::emit::USER_DISPATCH_THREADS_X), _, _) => limit,
                        other => panic!("unexpected user data {other:?}"),
                    };
                    words[u.index as usize] = value;
                }
                assert!(top.set_constants(victory_shader::emit::USER_DATA_SPACE, 0, &words));
            }
            RootSlot::TableUav(0) => tables.push((top.offset_of(i).unwrap(), DescriptorEntry::buffer(data_buf.gpu_address, BYTES as u64))),
            RootSlot::TableUav(1) => tables.push((top.offset_of(i).unwrap(), DescriptorEntry::buffer(totals_buf.gpu_address, BYTES as u64))),
            RootSlot::Uav(s) if s == victory_shader::emit::SLOT_DIAG => assert!(top.set_u64(i, diag::gpu(backend))),
            other => panic!("unexpected root slot {other:?}"),
        }
    }
    let op = Arc::new(MetalOp::Dispatch(MetalCmd {
        pso: mp,
        heap: Some(heap.clone()),
        sampler_heap: Some(heap.clone()),
        top: top.bytes,
        groups: [groups, 1, 1],
        tables,
        loop_counts: None,
        after_barrier: true,
    }));
    assert!(backend.run(&[op]), "submission failed");
    let ms = diag::LAST_GPU_NS.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e6;
    // SAFETY: the GPU work is done (run waits).
    let after = unsafe { std::slice::from_raw_parts(data, counts.len()) }.to_vec();
    // SAFETY: as above.
    let sums = unsafe { std::slice::from_raw_parts(totals, groups as usize + 1) }.to_vec();
    (after, sums, ms)
}

/// The exclusive prefix sum of each run of 256 counts, and each run's total.
fn prefix_sum_reference(counts: &[u32]) -> (Vec<u32>, Vec<u32>) {
    let mut out = Vec::with_capacity(counts.len());
    let mut totals = Vec::new();
    for group in counts.chunks(256) {
        let mut sum = 0u32;
        for &c in group {
            out.push(sum);
            sum = sum.wrapping_add(c);
        }
        totals.push(sum);
    }
    (out, totals)
}

#[test]
fn prefix_sum_reference_is_exclusive() {
    let counts: Vec<u32> = (0..512).map(|i| i % 3).collect();
    let (out, totals) = prefix_sum_reference(&counts);
    assert_eq!(&out[..4], &[0, 0, 1, 3]);
    assert_eq!(out[256], 0);
    assert_eq!(totals[0], (0..256).map(|i| i % 3).sum::<u32>());
}

#[test]
#[ignore]
fn builder_prefix_sum_runs_on_metal_as_on_the_console() {
    let Some(path) = std::env::var_os("VICTORY_RT_PREFIX_SUM") else {
        println!("VICTORY_RT_PREFIX_SUM not set: nothing to run");
        return;
    };
    let _pool = victory_metal::Pool::new();
    let backend = MetalBackend::new().unwrap();
    victory_shader::emit::set_metal_host();
    let bytes = crate::read_file(std::path::Path::new(&path)).unwrap();
    let shader = victory_shader::emit::translate(&bytes).unwrap();
    println!("user data {:?}", shader.user_data.iter().map(|u| (u.index, u.root, u.slot, u.dword)).collect::<Vec<_>>());
    println!("root layout {:?}", root_layout(&shader));
    const GROUPS: u64 = 7;
    // Counts that use the whole word now and then (wrapping sums).
    let mut x = 0x1234_5678u32;
    let counts: Vec<u32> = (0..GROUPS as usize * 256)
        .map(|i| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            if i % 97 == 5 { x } else { x % 1000 }
        })
        .collect();
    let (want, want_totals) = prefix_sum_reference(&counts);
    for flag in [1u32, 0] {
        let (got, totals, ms) = run_prefix_sum(&backend, &shader, &counts, GROUPS, flag, 0);
        let wrong = got.iter().zip(&want).filter(|(a, b)| a != b).count();
        println!("flag {flag}: {wrong} of {} sums differ, GPU {ms:.3} ms; totals {:?}", got.len(), &totals[..GROUPS as usize]);
        assert_eq!(wrong, 0, "first sums {:?} want {:?}", &got[..8], &want[..8]);
        if flag == 1 {
            assert_eq!(&totals[..GROUPS as usize], &want_totals[..]);
        } else {
            assert!(totals[..GROUPS as usize].iter().all(|&t| t == 0xdead_beef), "totals written without the flag");
        }
        // Past the last group: untouched.
        assert_eq!(totals[GROUPS as usize], 0xdead_beef);
    }
    // A dispatch counted in threads whose last group is partial (`DispatchX`, the
    // translator's `tail_lanes`): its threads past the count are outside EXEC on the
    // console, so their four counts stay as they were, the threads below get their sums
    // (a scan reads only lower lanes), and the last group's total, which lane 63 stores,
    // is not stored.
    assert!(
        shader.user_data.iter().any(|u| u.root == RootType::Other(victory_shader::emit::USER_DISPATCH_THREADS_X)),
        "PrefixSum256 asks for the dispatch's count of threads"
    );
    for limit in [6 * 64 + 37, 6 * 64 + 1, 6 * 64 + 63, 5 * 64 + 32] {
        let (got, totals, ms) = run_prefix_sum(&backend, &shader, &counts, GROUPS, 1, limit);
        let groups = limit.div_ceil(64) as usize;
        let ran = 4 * limit as usize;
        let wrong = got[..ran].iter().zip(&want[..ran]).filter(|(a, b)| a != b).count();
        let touched = got[ran..].iter().zip(&counts[ran..]).filter(|(a, b)| a != b).count();
        println!("limit {limit}: {wrong} of {ran} sums differ, {touched} counts past the limit changed, GPU {ms:.3} ms");
        assert_eq!(wrong, 0, "sums of the threads that run");
        assert_eq!(touched, 0, "a thread past the count stored");
        assert_eq!(&totals[..groups - 1], &want_totals[..groups - 1], "the full groups' totals");
        assert!(totals[groups - 1..].iter().all(|&t| t == 0xdead_beef), "a total stored by a lane past the count");
    }
}

/// The program of `victory_shader`'s `tail_lanes_tests` (`counted_program_words`; kept in
/// step by hand): a wave64 program of the structure builder's kind (spilled user-data
/// table, dispatched by a count of threads). Per thread of the dispatch, at 16 bytes each:
/// the lanes in EXEC (`s_bcnt1 exec`), those of them below it (`v_mbcnt`), the wave's
/// `WaveActiveSum(thread + 1)` over the saved EXEC, `thread + 1`; and every lane that runs
/// adds 1 to the dword at byte 4092.
fn counted_program() -> Vec<u32> {
    vec![
        0x8701_FF01, 0x0000_00FF, // s_and_b32 s1, s1, 0xff
        0xF400_0200, 0xFA00_0010, // s_load_dword s8, s[0:1], 0x10
        0xBE89_0380, // s_mov_b32 s9, 0
        0xF408_0304, 0xFA00_0000, // s_load_dwordx4 s[12:15], s[8:9], 0x0
        0xBE94_107E, // s_bcnt1_i32_b64 s20, exec
        0xD765_000A, 0x0001_007E, // v_mbcnt_lo_u32_b32 v10, exec_lo, 0
        0xD766_000A, 0x0002_147F, // v_mbcnt_hi_u32_b32 v10, exec_hi, v10
        0x8F15_8602, // s_lshl_b32 s21, s2, 6
        0x4A04_0015, // v_add_nc_u32 v2, s21, v0
        0x3406_0484, // v_lshlrev_b32 v3, 4, v2
        0x4A0E_0081, // v_add_nc_u32 v7, 1, v0
        // WaveActiveSum(v7) into s7, as the console compiler expands it
        0xBE84_25C1, // s_or_saveexec_b64 s[4:5], -1
        0xD501_0001, 0x0012_0E80, // v_cndmask_b32 v1, 0, v7, s[4:5]
        0x4A02_02E9, 0xDE54_C101, // v_add_nc_u32 v1, v1, v1 dpp8:[1,0,3,2,5,4,7,6]
        0x4A02_02E9, 0x9360_1201, // v_add_nc_u32 v1, v1, v1 dpp8:[2,2,0,0,6,6,4,4]
        0x4A02_02E9, 0x0009_2401, // v_add_nc_u32 v1, v1, v1 dpp8:[4,4,4,4,0,0,0,0]
        0x4A02_02FA, 0xFF09_4001, // v_add_nc_u32 v1, v1, v1 row_mirror bound_ctrl:1
        0xD778_0002, 0x0201_0101, // v_permlanex16_b32 v2, v1, 0, 0
        0x4A02_0302, // v_add_nc_u32 v1, v2, v1
        0xD760_0007, 0x0001_4101, // v_readlane_b32 s7, v1, 32
        0x4A02_0207, // v_add_nc_u32 v1, s7, v1
        0xD760_0007, 0x0001_0101, // v_readlane_b32 s7, v1, 0
        0xBEFE_0404, // s_mov_b64 exec, s[4:5]
        0x7E18_0214, // v_mov_b32 v12, s20
        0x7E1A_030A, // v_mov_b32 v13, v10
        0x7E1C_0207, // v_mov_b32 v14, s7
        0x7E1E_0307, // v_mov_b32 v15, v7
        0xE078_1000, 0x8003_0C03, // buffer_store_dwordx4 v[12:15], v3, s[12:15], 0 offen
        0x7E0C_0281, // v_mov_b32 v6, 1
        0xE0C8_0FFC, 0x8003_0600, // buffer_atomic_add v6, off, s[12:15], 0 offset:4092
        0xBF81_0000, // s_endpgm
    ]
}

/// [`counted_program`] as the console has it (`tail_lanes_tests::counted_native`).
fn counted_native() -> victory_shader::native::NativeProgram {
    use victory_shader::native::{ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, StageIo, UsedResource};
    NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 16,
        layout: vec![
            RootParam { root: RootType::Constants, table_offset_dwords: 0, sgprs: 4, base_register: 0, user_data: 16, slot: 0 },
            RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 20, slot: 1 },
        ],
        used: vec![UsedResource { kind: ResourceType::Uav, root: RootType::Table, table_offset_dwords: 0, lower_bound: 0, stride: 4, dwords: 4, user_data: 20, slot: 1 }],
        io: StageIo::Cs(ComputeIo { rsrc2: 2 << 1 | 1 << 7, threads: [64, 1, 1] }),
        code: counted_program().iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// A wave64 program dispatched by a count of threads whose last group is partial, on
/// Metal's 32-lane waves (two host waves per console wave, exchanging through LDS): the
/// lanes past the count store nothing and add nothing, and the wave counts, prefix counts
/// and wave sums of the lanes that run are the console's, which counts only them
/// (`victory_shader` `emit/tail_lanes.rs`). Before, the translation had no tail and the
/// host refused such a dispatch (`dispatch_dims::plan`), which turned the structure
/// builder off (Box32Rehydration, run3-rtB-1129-1020).
#[test]
fn a_partial_last_group_on_metal_counts_only_its_lanes() {
    victory_metal::require_metal!();
    let _pool = victory_metal::Pool::new();
    let backend = MetalBackend::new().unwrap();
    victory_shader::emit::set_metal_host();
    let shader = victory_shader::emit::translate_native(&counted_native()).expect("translate");
    assert!(
        shader.user_data.iter().any(|u| u.root == RootType::Other(victory_shader::emit::USER_DISPATCH_THREADS_X)),
        "the translation asks for the dispatch's count of threads"
    );
    println!("user data {:?}", shader.user_data.iter().map(|u| (u.index, u.root, u.slot, u.dword)).collect::<Vec<_>>());
    println!("root layout {:?}", root_layout(&shader));
    let (pso, conv) = backend.device.compute_pipeline_dxil(&shader.dxil, &root_params(&shader), &static_samplers(&shader)).unwrap();
    let mp = Arc::new(MetalCompute {
        cost_ns: Default::default(),
        name: "counted wave64 program".to_owned(),
        pso,
        threadgroup: conv.threadgroup.map(u64::from),
        top_level: conv.top_level.clone(),
    });
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
    const BYTES: usize = 64 << 10;
    const MARK: u32 = 0xabab_abab;
    const COUNTER: usize = 4092 / 4;
    let alloc = || {
        // SAFETY: fresh zeroed memory, never freed (test).
        let mem = unsafe { VirtualAlloc(std::ptr::null(), BYTES, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        assert!(!mem.is_null());
        // SAFETY: as above.
        (mem.cast::<u32>(), unsafe { backend.device.wrap(mem, BYTES as u64) }.unwrap())
    };
    let ((out, out_buf), (heap_mem, heap)) = (alloc(), alloc());
    const SLOT: u32 = 4;
    // SAFETY: inside the heap allocation.
    unsafe { heap_mem.cast::<DescriptorEntry>().add(SLOT as usize).write(DescriptorEntry::buffer(out_buf.gpu_address, BYTES as u64)) };
    backend.chunks().residency().add(&[out_buf.handle(), heap.handle()]);
    backend.chunks().residency().commit();
    // (count of threads, groups launched); 0: all of every group
    for (count, groups) in [(1u32, 1u64), (5, 1), (31, 1), (32, 1), (33, 1), (63, 1), (64, 1), (65, 2), (100, 2), (127, 2), (128, 2), (0, 2)] {
        // SAFETY: inside the allocation; no GPU work is running.
        unsafe {
            std::slice::from_raw_parts_mut(out, COUNTER).fill(MARK);
            out.add(COUNTER).write(0);
        }
        let mut top = conv.top_level.clone();
        let mut tables = Vec::new();
        for (i, r) in root_layout(&shader).into_iter().enumerate() {
            match r {
                RootSlot::Constants(n) => {
                    let mut words = vec![0u32; n as usize];
                    for u in &shader.user_data {
                        words[u.index as usize] = match (u.root, u.slot, u.dword) {
                            (RootType::Table, 1, 0) => SLOT * 32,
                            (RootType::Other(victory_shader::emit::USER_DISPATCH_THREADS_X), _, _) => count,
                            other => panic!("unexpected user data {other:?}"),
                        };
                    }
                    assert!(top.set_constants(victory_shader::emit::USER_DATA_SPACE, 0, &words));
                }
                RootSlot::TableUav(1) => tables.push((top.offset_of(i).unwrap(), DescriptorEntry::buffer(out_buf.gpu_address, BYTES as u64))),
                RootSlot::Uav(s) if s == victory_shader::emit::SLOT_DIAG => assert!(top.set_u64(i, diag::gpu(&backend))),
                other => panic!("unexpected root slot {other:?}"),
            }
        }
        let op = Arc::new(MetalOp::Dispatch(MetalCmd {
            pso: mp.clone(),
            heap: Some(heap.clone()),
            sampler_heap: Some(heap.clone()),
            top: top.bytes,
            groups: [groups, 1, 1],
            tables,
            loop_counts: None,
            after_barrier: true,
        }));
        assert!(backend.run(&[op]), "submission failed");
        // SAFETY: the work is done.
        let got = unsafe { std::slice::from_raw_parts(out, COUNTER + 1) }.to_vec();
        let runs = if count == 0 { 64 * groups as u32 } else { count };
        for t in 0..64 * groups as u32 {
            let record = &got[4 * t as usize..4 * t as usize + 4];
            if t >= runs {
                assert_eq!(record, &[MARK; 4], "count {count}: thread {t} past the count stored");
                continue;
            }
            // the lanes of t's console wave that run, and t's lane in it
            let n = (runs - t / 64 * 64).min(64);
            let lane = t % 64;
            assert_eq!(record, &[n, lane, n * (n + 1) / 2, lane + 1], "count {count}: thread {t}");
        }
        assert_eq!(got[COUNTER], runs, "count {count}: lanes that added to the counter");
    }
    println!("partial last groups on Metal: wave counts, prefix counts and wave sums of the lanes that run only");
}

// The ray queries' node test on Metal.
//
// The title's traversal (`CS_ScreenProbes_TraceRays_*_BVH`,
// `CS_TraceShadowRays_*`, ...) walks the structures the builder makes with
// `image_bvh64_intersect_ray` / `image_bvh_intersect_ray`, which the
// translator emulates (`victory_shader` `emit/intersect.rs`). Its tests
// (`emit/intersect_tests.rs`) run the emitted DXIL on a D3D12 card; this
// runs the same synthetic program (one instruction a thread, the nodes in a
// raw buffer from the program's table) through MSC and Metal and compares
// every result dword with the CPU reference `victory_shader::bvh`.

/// Threads of the node-test group, each with its own record.
const NODE_THREADS: u32 = 32;
/// Bytes of a record: node pointer (2 dwords), extent, origin, direction,
/// inverse direction, whether the thread runs the instruction.
const NODE_RECORD: u32 = 64;
/// Where the nodes start in the buffer.
const NODES: u32 = NODE_THREADS * NODE_RECORD;
/// The result registers before the instruction.
const BEFORE: [u32; 4] = [1, 2, 3, 4];

/// The program of `intersect_tests` (`Descriptor::Table`): the record's
/// twelve operand dwords in v1-v12, the result in v13-v16 under the threads
/// whose record says so, stored at 16 bytes a thread.
fn node_program(wide: bool) -> Vec<u32> {
    let mut w = vec![
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0202,
        0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0x0
        0xF408_0302,
        0xFA00_0020, // s_load_dwordx4 s[12:15], s[4:5], 0x20
        0x3428_0086, // v_lshlrev_b32 v20, 6, v0
        0xE038_1000,
        0x8002_0114, // buffer_load_dwordx4 v[1:4], v20, s[8:11], 0 offen
        0xE038_1010,
        0x8002_0514, // buffer_load_dwordx4 v[5:8], v20, s[8:11], 0 offen offset:16
        0xE038_1020,
        0x8002_0914, // buffer_load_dwordx4 v[9:12], v20, s[8:11], 0 offen offset:32
        0xE030_1030,
        0x8002_1114, // buffer_load_dword v17, v20, s[8:11], 0 offen offset:48
    ];
    for k in 0..4u32 {
        w.push(0x7E00_0200 | (13 + k) << 17 | (0x81 + k)); // v_mov_b32 v13+k, 1+k
    }
    w.extend([
        0xBE94_037E, // s_mov_b32 s20, exec_lo
        0x7DAA_2280, // v_cmpx_ne_u32 exec_lo, 0, v17
    ]);
    let first = 0x0000_0D01 | (8 >> 2) << 16;
    if wide {
        // image_bvh64_intersect_ray v[13:16], [v1 .. v12], s[8:11]
        w.extend([0xF19C_9F07, first, 0x0504_0302, 0x0908_0706, 0x000C_0B0A]);
    } else {
        // image_bvh_intersect_ray v[13:16], [v1, v3 .. v12], s[8:11]
        w.extend([0xF198_9F07, first, 0x0605_0403, 0x0A09_0807, 0x0000_0C0B]);
    }
    w.extend([
        0xBEFE_0314, // s_mov_b32 exec_lo, s20
        0x342A_0084, // v_lshlrev_b32 v21, 4, v0
        0xE078_1000,
        0x8003_0D15, // buffer_store_dwordx4 v[13:16], v21, s[12:15], 0 offen
        0xBF81_0000, // s_endpgm
    ]);
    w
}

fn node_native(words: &[u32]) -> victory_shader::native::NativeProgram {
    use victory_shader::native::{ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, StageIo, UsedResource};
    let table = |kind, at| UsedResource { kind, root: RootType::Table, table_offset_dwords: at, lower_bound: 0, stride: 4, dwords: 4, user_data: 4, slot: 1 };
    NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 22,
        layout: vec![
            RootParam { root: RootType::Constants, table_offset_dwords: 0, sgprs: 4, base_register: 0, user_data: 0, slot: 0 },
            RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 4, slot: 1 },
        ],
        used: vec![table(ResourceType::Srv, 0), table(ResourceType::Uav, 8)],
        io: StageIo::Cs(ComputeIo { rsrc2: 5 << 1, threads: [NODE_THREADS, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// An exactly representable `x` (a normal 16-bit float or zero) as a half.
fn half_of(x: f32) -> u16 {
    if x == 0.0 {
        return if x.is_sign_negative() { 0x8000 } else { 0 };
    }
    let b = x.to_bits();
    let sign = (b >> 16) & 0x8000;
    let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
    assert!((1..31).contains(&exp) && b & 0x1fff == 0, "{x} is not a normal half");
    (sign | (exp as u32) << 10 | (b >> 13) & 0x3ff) as u16
}

/// Node dwords and where each node starts (in dwords from the first).
struct Scene {
    words: Vec<u32>,
    starts: Vec<usize>,
}

impl Scene {
    fn add(&mut self, node: [u32; 28], dwords: usize) -> usize {
        self.starts.push(self.words.len());
        let mut padded = [0u32; 32];
        padded[..28].copy_from_slice(&node);
        // What the instruction must not read as part of the node.
        for w in padded.iter_mut().skip(if dwords == 16 { 16 } else { 28 }) {
            *w = 0x7fc0_dead;
        }
        self.words.extend(&padded[..dwords]);
        self.starts.len() - 1
    }

    fn pointer(&self, n: usize, kind: u32) -> u32 {
        (4 * self.starts[n] as u32) >> 3 | kind
    }

    fn node(&self, n: usize) -> [u32; 28] {
        std::array::from_fn(|k| self.words.get(self.starts[n] + k).copied().unwrap_or(0))
    }
}

/// A small generator of repeatable numbers.
struct Numbers(u64);

impl Numbers {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }

    /// A float in -1..1 in steps of 1/64 (exact as a half when scaled by a
    /// power of two up to 16).
    fn unit(&mut self) -> f32 {
        (self.next() % 129) as f32 / 64.0 - 1.0
    }

    fn vector(&mut self, scale: f32) -> [f32; 3] {
        [self.unit() * scale, self.unit() * scale, self.unit() * scale]
    }
}

type Case = Option<(usize, u32, victory_shader::bvh::Ray)>;

/// Box nodes of both widths and triangle nodes, and rays at them.
fn node_scene() -> (Scene, Vec<Case>) {
    use victory_shader::bvh::{self, Ray};
    let mut s = Scene { words: Vec::new(), starts: Vec::new() };
    let mut g = Numbers(0x5eed_0b17);
    let mut boxes_of = Vec::new();
    for n in 0..12u32 {
        let boxes: [[f32; 6]; 4] = std::array::from_fn(|_| {
            let (c, h) = (g.vector(8.0), g.vector(2.0).map(f32::abs));
            std::array::from_fn(|k| c[k % 3] + if k < 3 { -h[k] } else { h[k - 3] })
        });
        let mut ids: [u32; 4] = std::array::from_fn(|k| 0x1000 * (n + 1) + 8 * k as u32 + 5);
        if n == 3 {
            ids[1] = bvh::NONE;
        }
        let mut w = [0u32; 28];
        w[..4].copy_from_slice(&ids);
        let wide = n % 2 == 0;
        for (b, bx) in boxes.iter().enumerate() {
            for (k, &x) in bx.iter().enumerate() {
                if wide {
                    w[4 + 6 * b + k] = x.to_bits();
                } else {
                    let half = 6 * b + k;
                    w[4 + half / 2] |= u32::from(half_of(x)) << (16 * (half % 2));
                }
            }
        }
        boxes_of.push((s.add(w, if wide { 32 } else { 16 }), if wide { 5 } else { 4 }, boxes));
    }
    let mut triangles = Vec::new();
    for t in 0..10 {
        let c = g.vector(6.0);
        let v: [[f32; 3]; 5] = std::array::from_fn(|_| {
            let d = g.vector(3.0);
            [c[0] + d[0], c[1] + d[1], c[2] + d[2]]
        });
        let mut w = [0u32; 28];
        for (n, p) in v.iter().enumerate() {
            for (k, x) in p.iter().enumerate() {
                w[3 * n + k] = x.to_bits();
            }
        }
        // I and J (1, 2) for triangle 0; a full node every other time.
        w[15] = if t % 2 == 0 { 9 } else { 9 | 2 << 8 | 4 << 16 | 9 << 24 };
        let n = s.add(w, 16);
        triangles.push((n, 0));
        if t % 2 == 1 {
            triangles.extend((1..4).map(|k| (n, k)));
        }
    }
    let mut cases: Vec<Case> = Vec::new();
    for &(n, kind, boxes) in &boxes_of {
        for k in 0..12 {
            let origin = g.vector(12.0);
            let direction = if k % 2 == 0 {
                let b = boxes[(k / 2) % 4];
                std::array::from_fn(|a| (b[a] + b[3 + a]) / 2.0 - origin[a] + g.unit() / 2.0)
            } else {
                g.vector(1.0)
            };
            let extent = if k % 3 == 0 { 6.0 } else { 100.0 };
            cases.push(Some((n, kind, Ray::new(origin, direction, extent))));
        }
    }
    for &(n, kind) in &triangles {
        let p = bvh::triangle_vertices(&s.node(n), kind);
        for (k, w) in [[0.5f32, 0.25, 0.25], [0.125, 0.75, 0.125], [0.5, 0.5, 0.0], [1.0, 0.0, 0.0], [0.75, 0.75, -0.5], [0.25, 0.25, 0.5]].into_iter().enumerate() {
            let target: [f32; 3] = std::array::from_fn(|a| w[0] * p[0][a] + w[1] * p[1][a] + w[2] * p[2][a]);
            let origin = if k % 2 == 0 { [0.0; 3] } else { g.vector(16.0) };
            let mut direction: [f32; 3] = std::array::from_fn(|a| target[a] - origin[a]);
            if k == 5 {
                direction = direction.map(|d| -d);
            }
            cases.push(Some((n, kind, Ray::new(origin, direction, 100.0))));
        }
    }
    let ray = Ray::new([0.0; 3], [0.0, 0.0, 1.0], 100.0);
    cases.extend([Some((triangles[0].0, 6, ray)), None, Some((boxes_of[0].0, 5, Ray::new([0.0; 3], [1.0, 0.0, 0.0], 1000.0))), None]);
    (s, cases)
}

/// One batch's buffer: the records, then the nodes (pointers count from
/// the buffer's start).
fn node_buffer(scene: &Scene, batch: &[Case]) -> Vec<u32> {
    let mut data = vec![0u32; (NODES / 4) as usize];
    for (t, case) in batch.iter().enumerate() {
        let Some((n, kind, ray)) = case else { continue };
        let r = &mut data[t * (NODE_RECORD / 4) as usize..][..13];
        let pointer = u64::from(NODES >> 3) + u64::from(scene.pointer(*n, *kind));
        (r[0], r[1]) = (pointer as u32, (pointer >> 32) as u32);
        r[2] = ray.extent.to_bits();
        for a in 0..3 {
            r[3 + a] = ray.origin[a].to_bits();
            r[6 + a] = ray.direction[a].to_bits();
            r[9 + a] = ray.inverse[a].to_bits();
        }
        r[12] = 1;
    }
    data.extend(&scene.words);
    data
}

fn node_test_on_metal(wide: bool) {
    use victory_shader::bvh;
    let _pool = victory_metal::Pool::new();
    let backend = MetalBackend::new().unwrap();
    victory_shader::emit::set_metal_host();
    let shader = victory_shader::emit::translate_native(&node_native(&node_program(wide))).expect("translate");
    let (pso, conv) = backend.device.compute_pipeline_dxil(&shader.dxil, &root_params(&shader), &static_samplers(&shader)).unwrap();
    let mp = Arc::new(MetalCompute {
        cost_ns: Default::default(),
        name: "bvh node test".to_owned(),
        pso,
        threadgroup: conv.threadgroup.map(u64::from),
        top_level: conv.top_level.clone(),
    });
    let (scene, cases) = node_scene();
    let (mut hits, mut misses, mut boxes_entered) = (0, 0, 0);
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
    const BYTES: usize = 64 << 10;
    let alloc = || {
        // SAFETY: fresh zeroed memory, never freed (test).
        let mem = unsafe { VirtualAlloc(std::ptr::null(), BYTES, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        assert!(!mem.is_null());
        // SAFETY: as above.
        (mem.cast::<u32>(), unsafe { backend.device.wrap(mem, BYTES as u64) }.unwrap())
    };
    let ((input, input_buf), (out, out_buf), (heap_mem, heap)) = (alloc(), alloc(), alloc());
    // The table: slot 0 the nodes (raw SRV), slot 8 dwords on (slot 1) the results.
    const SLOT: u32 = 4;
    // SAFETY: inside the heap allocation.
    unsafe {
        let entries = heap_mem.cast::<DescriptorEntry>();
        entries.add(SLOT as usize).write(DescriptorEntry::buffer(input_buf.gpu_address, BYTES as u64));
        entries.add(SLOT as usize + 1).write(DescriptorEntry::buffer(out_buf.gpu_address, BYTES as u64));
    }
    backend.chunks().residency().add(&[input_buf.handle(), out_buf.handle(), heap.handle()]);
    backend.chunks().residency().commit();
    for (b, batch) in cases.chunks(NODE_THREADS as usize).enumerate() {
        let data = node_buffer(&scene, batch);
        assert!(data.len() * 4 <= BYTES);
        // SAFETY: inside the allocations; no GPU work is running.
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), input, data.len());
            std::slice::from_raw_parts_mut(out, 4 * NODE_THREADS as usize).fill(0xabab_abab);
        }
        let mut top = conv.top_level.clone();
        let mut tables = Vec::new();
        for (i, r) in root_layout(&shader).into_iter().enumerate() {
            match r {
                RootSlot::Constants(n) => {
                    let mut words = vec![0u32; n as usize];
                    for u in &shader.user_data {
                        if (u.root, u.slot, u.dword) == (RootType::Table, 1, 0) {
                            words[u.index as usize] = SLOT * 32;
                        }
                    }
                    assert!(top.set_constants(victory_shader::emit::USER_DATA_SPACE, 0, &words));
                }
                RootSlot::TableSrv(1) => tables.push((top.offset_of(i).unwrap(), DescriptorEntry::buffer(input_buf.gpu_address, BYTES as u64))),
                RootSlot::TableUav(1) => tables.push((top.offset_of(i).unwrap(), DescriptorEntry::buffer(out_buf.gpu_address, BYTES as u64))),
                RootSlot::Uav(s) if s == victory_shader::emit::SLOT_DIAG => assert!(top.set_u64(i, diag::gpu(&backend))),
                other => panic!("unexpected root slot {other:?}"),
            }
        }
        let op = Arc::new(MetalOp::Dispatch(MetalCmd {
            pso: mp.clone(),
            heap: Some(heap.clone()),
            sampler_heap: Some(heap.clone()),
            top: top.bytes,
            groups: [1, 1, 1],
            tables,
            loop_counts: None,
            after_barrier: true,
        }));
        assert!(backend.run(&[op]), "submission failed");
        // SAFETY: the work is done.
        let got = unsafe { std::slice::from_raw_parts(out, 4 * NODE_THREADS as usize) }.to_vec();
        for t in 0..NODE_THREADS as usize {
            let case = batch.get(t).copied().flatten();
            let want = match case {
                Some((n, kind, ray)) => bvh::intersect(&scene.node(n), kind, &ray, true),
                None => BEFORE,
            };
            match case {
                Some((_, 0..=3, _)) if want[0] != f32::INFINITY.to_bits() => hits += 1,
                Some((_, 0..=3, _)) => misses += 1,
                Some((_, 4 | 5, _)) => boxes_entered += want.iter().filter(|&&x| x != bvh::NONE).count(),
                _ => {}
            }
            assert_eq!(&got[4 * t..4 * t + 4], &want, "batch {b} thread {t}: {case:?}");
        }
    }
    println!("node test on Metal (wide {wide}): {} cases, triangle hits {hits}, misses {misses}, boxes entered {boxes_entered}", cases.len());
    assert!(hits > 10 && misses > 10 && boxes_entered > 20, "too few interesting cases");
}

#[test]
fn the_64_bit_node_test_on_metal_matches_the_reference() {
    victory_metal::require_metal!();
    node_test_on_metal(true);
}

#[test]
fn the_32_bit_node_test_on_metal_matches_the_reference() {
    victory_metal::require_metal!();
    node_test_on_metal(false);
}
