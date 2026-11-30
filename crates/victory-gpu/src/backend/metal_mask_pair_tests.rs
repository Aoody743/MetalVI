//! A console wave64 lane mask held as a number whose two dwords two
//! `s_mov_b32` write, taken into EXEC (`s[6:7]` = 0, all ones: the upper
//! half), on our path: translated by the real translator, converted by MSC
//! and run through `MetalBackend::run` (a console wave of 64 as two host
//! waves of 32). Threads 32 to 63 store their number, the others nothing.
//! Before `Structured::other_highs`, every lane tested the low dword (0) by
//! its lane number modulo 32, and no thread stored. After
//! halfwave50/VIctory-macOS-halfwave50 a3948c3 (GPL-3.0).

use super::*;
use victory_metal::ir::DescriptorEntry;
use victory_shader::native::{ComputeIo, HwStage, NativeProgram, ResourceType, RootParam as NativeRoot, RootType, StageIo, UsedResource};

fn program() -> NativeProgram {
    let words = [
        0xBE85_0380u32, // s_mov_b32 s5, 0
        0x3D << 26 | 0x02 << 18 | 8 << 6 | 2,
        125 << 25,   // s_load_dwordx4 s[8:11], s[4:5], 0
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x3420_0082, // v_lshlrev_b32 v16, 2, v0
        0xD765_0001,
        0x0001_00C1, // v_mbcnt_lo_u32_b32 v1, -1, 0
        0xBE86_0380, // s_mov_b32 s6, 0
        0xBE87_03C1, // s_mov_b32 s7, -1
        0xBE8C_2406, // s_and_saveexec_b64 s[12:13], s[6:7]
        0xE070_1000,
        0x8002_0010, // buffer_store_dword v0, v16, s[8:11], 0 offen
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
        0xBF81_0000, // s_endpgm
    ];
    NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 24,
        layout: vec![
            NativeRoot { root: RootType::Constants, table_offset_dwords: 0, sgprs: 4, base_register: 0, user_data: 0, slot: 0 },
            NativeRoot { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 4, slot: 1 },
        ],
        used: vec![UsedResource { kind: ResourceType::Uav, root: RootType::Table, table_offset_dwords: 0, lower_bound: 0, stride: 0, dwords: 4, user_data: 4, slot: 1 }],
        io: StageIo::Cs(ComputeIo { rsrc2: 5 << 1, threads: [64, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

#[test]
fn a_mask_written_a_dword_at_a_time_selects_the_upper_half_on_metal() {
    victory_metal::require_metal!();
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
    let _pool = victory_metal::Pool::new();
    victory_shader::emit::set_metal_host();
    let shader = victory_shader::emit::translate_native(&program()).expect("translate");
    let backend = MetalBackend::new().unwrap();
    const BYTES: usize = 4096;
    const SLOT: u32 = 3;
    const UNWRITTEN: u32 = 0xDEAD_BEEF;
    // SAFETY: fresh allocations of our own, freed below.
    let mem = unsafe { VirtualAlloc(std::ptr::null(), BYTES, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
    assert!(!mem.is_null());
    // SAFETY: as above.
    unsafe { std::slice::from_raw_parts_mut(mem.cast::<u32>(), BYTES / 4) }.fill(UNWRITTEN);
    // SAFETY: as above.
    let out = unsafe { backend.device.wrap(mem, BYTES as u64) }.unwrap();
    let mut heap_bytes = vec![0u8; 8 * size_of::<DescriptorEntry>()];
    let e = DescriptorEntry::buffer(out.gpu_address, BYTES as u64);
    let at = SLOT as usize * size_of::<DescriptorEntry>();
    // SAFETY: three plain u64s.
    heap_bytes[at..at + size_of::<DescriptorEntry>()].copy_from_slice(unsafe { std::slice::from_raw_parts(std::ptr::from_ref(&e).cast::<u8>(), size_of::<DescriptorEntry>()) });
    let heap = backend.device.shared_buffer(&heap_bytes).unwrap();
    backend.chunks().residency().add(&[out.handle(), heap.handle()]);
    backend.chunks().residency().commit();
    let (pso, conv) = backend.device.compute_pipeline_dxil(&shader.dxil, &root_params(&shader), &static_samplers(&shader)).unwrap();
    let mp = Arc::new(MetalCompute {
        cost_ns: Default::default(),
        name: "mask pair".into(),
        pso,
        threadgroup: [conv.threadgroup[0].into(), conv.threadgroup[1].into(), conv.threadgroup[2].into()],
        top_level: conv.top_level.clone(),
    });
    let mut top = conv.top_level.clone();
    let mut tables = Vec::new();
    for (i, r) in root_layout(&shader).into_iter().enumerate() {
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
            RootSlot::TableUav(_) => tables.push((top.offset_of(i).unwrap(), e)),
            RootSlot::Uav(s) if s == victory_shader::emit::SLOT_DIAG => assert!(top.set_u64(i, diag::gpu(&backend))),
            RootSlot::Uav(s) if s == victory_shader::emit::SLOT_WAVE_SCRATCH => assert!(top.set_u64(i, backend.wave_scratch_gpu())),
            other => panic!("unexpected root slot {other:?}"),
        }
    }
    let op = Arc::new(MetalOp::Dispatch(MetalCmd {
        pso: mp,
        heap: Some(heap.clone()),
        sampler_heap: Some(heap.clone()),
        top: top.bytes,
        groups: [1, 1, 1],
        tables,
        loop_counts: None,
        after_barrier: true,
    }));
    assert!(backend.run(&[op]), "submission failed");
    // SAFETY: the GPU is done; inside the allocation.
    let got: Vec<u32> = unsafe { std::slice::from_raw_parts(mem.cast::<u32>(), 64) }.to_vec();
    let want: Vec<u32> = (0..64).map(|t| if t < 32 { UNWRITTEN } else { t }).collect();
    eprintln!("MASK PAIR: {:x?}", got);
    drop((out, heap));
    // SAFETY: ours, no longer used by the GPU.
    unsafe { VirtualFree(mem, 0, MEM_RELEASE) };
    assert_eq!(got, want, "threads 32-63 store their number, the others nothing");
}
