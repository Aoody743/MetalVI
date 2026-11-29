//! The compare-and-swap allocation of `CS_CollectTriangles_Meshlets`
//! (6b82bc7d22016cb5, 0x3778..0x37e8) on Metal: each console wave's first
//! lane takes one unit of a counter with `buffer_load_dword` (no `glc`),
//! `buffer_atomic_cmpswap ... glc`, and, when its swap lost, the plain load
//! again. Translated by the real translator, converted by MSC and run
//! through `MetalBackend::run`, with the plain reload as before
//! (`set_coherent_loop_loads(false)`) and read coherently (the default).
//!
//! Every lane that takes its unit adds to the counter once: the counter
//! ends at the number of console waves. A lane whose reload keeps returning
//! a value its swap already lost against tries until the loop budget cuts
//! it (counted by `SLOT_DIAG`), and the counter falls short. Each lane's
//! tries: the most at byte 4, the total at byte 8.

use super::*;
use victory_metal::ir::DescriptorEntry;
use victory_shader::native::{ComputeIo, HwStage, NativeProgram, ResourceType, RootParam as NativeRoot, RootType, StageIo, UsedResource};

/// The loop as the victory-shader test `lower_coherent_tests::CAS_LOOP` has it.
const CAS_LOOP: &[u32] = &[
    0x360A_00BF, // v_and_b32 v5, 63, v0
    0x7E00_0280, // v_mov_b32 v0, 0
    0x7E0C_0280, // v_mov_b32 v6, 0
    0x7E10_0284, // v_mov_b32 v8, 4
    0x7E12_0288, // v_mov_b32 v9, 8
    0x7DA4_0A80, // v_cmpx_eq_u32 exec, 0, v5 (each wave's first lane)
    0xBE90_047E, // s_mov_b64 s[16:17], exec
    0xBE92_047E, // s_mov_b64 s[18:19], exec
    0xBF82_0001, // s_branch L1
    0x87FE_1218, // HEAD: s_and_b64 exec, s[24:25], s[18:19]
    0xE030_1000, 0x8002_0100, // L1: buffer_load_dword v1, v0, s[8:11], 0 offen
    0x4A0C_0C81, // v_add_nc_u32 v6, 1, v6
    0xBF8C_3F70, // s_waitcnt vmcnt(0)
    0x7E3E_0501, // v_readfirstlane_b32 s31, v1
    0x8018_811F, // s_add_u32 s24, s31, 1
    0x7E08_021F, // v_mov_b32 v4, s31
    0x7E06_0218, // v_mov_b32 v3, s24
    0xBE98_047E, // s_mov_b64 s[24:25], exec
    0xE0C4_5000, 0x8002_0300, // buffer_atomic_cmpswap v[3:4], v0, s[8:11], 0 offen glc
    0xBF8C_3F70, // s_waitcnt vmcnt(0)
    0x7DA4_061F, // v_cmpx_eq_u32 exec, s31, v3
    0x8A92_7E12, // s_andn2_b64 s[18:19], s[18:19], exec
    0xBF85_FFF0, // s_cbranch_scc1 HEAD
    0xBEFE_0410, // s_mov_b64 exec, s[16:17]
    0xE0E0_1000, 0x8002_0608, // buffer_atomic_umax v6, v8, s[8:11], 0 offen
    0xE0C8_1000, 0x8002_0609, // buffer_atomic_add v6, v9, s[8:11], 0 offen
];

const THREADS: u32 = 1024;

fn program() -> NativeProgram {
    let mut words = vec![
        0xBE85_0380, // s_mov_b32 s5, 0
        0x3D << 26 | 0x02 << 18 | 8 << 6 | 2,
        125 << 25, // s_load_dwordx4 s[8:11], s[4:5], 0
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    ];
    words.extend_from_slice(CAS_LOOP);
    words.push(0xBF81_0000); // s_endpgm
    NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 72,
        layout: vec![
            NativeRoot { root: RootType::Constants, table_offset_dwords: 0, sgprs: 4, base_register: 0, user_data: 0, slot: 0 },
            NativeRoot { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 4, slot: 1 },
        ],
        used: vec![UsedResource { kind: ResourceType::Uav, root: RootType::Table, table_offset_dwords: 0, lower_bound: 0, stride: 0, dwords: 4, user_data: 4, slot: 1 }],
        io: StageIo::Cs(ComputeIo { rsrc2: 5 << 1, threads: [THREADS, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

#[derive(Debug)]
struct Run {
    /// The counter, the most tries of a lane, all tries.
    counter: u32,
    most: u32,
    tries: u32,
    cuts: u32,
    timeouts: u64,
    ms: f64,
}

fn run(backend: &MetalBackend, shader: &victory_shader::emit::HostShader, groups: u64) -> Run {
    use victory_shader::emit::DIAG_LOOP_BUDGET;
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
    const BYTES: usize = 65536;
    // SAFETY: fresh allocations of our own, never freed (test).
    let mem = unsafe { VirtualAlloc(std::ptr::null(), BYTES, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
    assert!(!mem.is_null());
    // SAFETY: committed memory of ours that outlives the run.
    let out = unsafe { backend.device.wrap(mem, BYTES as u64) }.unwrap();
    // SAFETY: as above.
    let heap_mem = unsafe { VirtualAlloc(std::ptr::null(), 65536, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
    // SAFETY: as above.
    let heap = unsafe { backend.device.wrap(heap_mem, 65536) }.unwrap();
    const SLOT: u32 = 7;
    // SAFETY: inside the heap's memory.
    unsafe { heap_mem.cast::<DescriptorEntry>().add(SLOT as usize).write(DescriptorEntry::buffer(out.gpu_address, BYTES as u64)) };
    backend.chunks().residency().add(&[out.handle(), heap.handle()]);
    backend.chunks().residency().commit();
    let (pso, conv) = backend.device.compute_pipeline_dxil(&shader.dxil, &root_params(shader), &static_samplers(shader)).unwrap();
    let mp = Arc::new(MetalCompute {
        cost_ns: Default::default(),
        name: "cas repro".into(),
        pso,
        threadgroup: [u64::from(THREADS), 1, 1],
        top_level: conv.top_level.clone(),
    });
    let mut top = conv.top_level.clone();
    let mut tables = Vec::new();
    for (i, r) in root_layout(shader).into_iter().enumerate() {
        match r {
            RootSlot::Constants(n) => {
                let mut words = vec![0u32; n as usize];
                for u in &shader.user_data {
                    if let (RootType::Table, 1, 0) = (u.root, u.slot, u.dword) {
                        words[u.index as usize] = SLOT * 32;
                    }
                }
                assert!(top.set_constants(victory_shader::emit::USER_DATA_SPACE, 0, &words));
            }
            RootSlot::TableUav(1) => tables.push((top.offset_of(i).unwrap(), DescriptorEntry::buffer(out.gpu_address, BYTES as u64))),
            RootSlot::Uav(s) if s == victory_shader::emit::SLOT_DIAG => assert!(top.set_u64(i, diag::gpu(backend))),
            RootSlot::Uav(s) if s == victory_shader::emit::SLOT_WAVE_SCRATCH => assert!(top.set_u64(i, backend.wave_scratch_gpu())),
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
    let before = diag::HALF_SYNC_TIMEOUTS.load(std::sync::atomic::Ordering::Relaxed);
    diag::LAST.lock().unwrap().clear();
    assert!(backend.run(&[op]), "submission failed");
    let ms = diag::LAST_GPU_NS.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e6;
    let timeouts = diag::HALF_SYNC_TIMEOUTS.load(std::sync::atomic::Ordering::Relaxed) - before;
    let cuts = diag::LAST.lock().unwrap().iter().find(|c| c.0 == DIAG_LOOP_BUDGET).map_or(0, |c| c.1);
    // SAFETY: the run completed; its first three dwords.
    let w = unsafe { std::slice::from_raw_parts(mem.cast::<u32>(), 3) };
    Run { counter: w[0], most: w[1], tries: w[2], cuts, timeouts, ms }
}

/// The plain reload against the coherent one: rounds of each, at 1, 8 and
/// 32 groups of 1,024 threads (16 console waves a group, each taking one
/// unit). With the coherent reload every unit is taken and nothing is cut.
#[test]
fn a_cas_retry_loop_with_a_plain_reload_on_metal() {
    victory_metal::require_metal!();
    let _pool = victory_metal::Pool::new();
    victory_shader::emit::set_host_max_wave(32);
    let backend = MetalBackend::new().unwrap();
    let mut shaders = Vec::new();
    for coherent in [false, true] {
        victory_shader::emit::set_coherent_loop_loads(coherent);
        shaders.push((coherent, victory_shader::emit::translate_native(&program()).expect("translate")));
    }
    for groups in [1u64, 8, 32] {
        let waves = groups as u32 * THREADS / 64;
        for (coherent, shader) in &shaders {
            let _warm = run(&backend, shader, groups);
            for round in 0..3 {
                let r = run(&backend, shader, groups);
                eprintln!(
                    "CAS-REPRO {} groups={groups} round={round}: counter {}/{waves}, tries most {} total {}, budget cuts {}, half-sync timeouts {}, GPU {:.3} ms",
                    if *coherent { "coherent" } else { "plain   " },
                    r.counter, r.most, r.tries, r.cuts, r.timeouts, r.ms
                );
                if *coherent {
                    assert_eq!((r.counter, r.cuts), (waves, 0), "{r:?}");
                }
            }
        }
    }
}
