//! `VICTORY_GROUP_BASE_2D`: a console compute program that reads its group's
//! number in x and in y, translated by the real translator, converted by MSC
//! and run through `MetalBackend::run` over 3 x 2 groups. Each group stores
//! the numbers it read at a place of its own (by its number in x less the
//! base, and its number in y).
//!
//! - Switch on (the process's environment): the program asks for the group
//!   base; with base B, x reads B..B+3 and y reads 0..2 (the base is not added
//!   to y).
//! - Switch off: it asks for none; x reads 0..3 and y 0..2.
//!
//! The switch is read once per process: run this test once with
//! `VICTORY_GROUP_BASE_2D=1` and once without.

use super::*;
use victory_metal::ir::DescriptorEntry;
use victory_shader::native::{ComputeIo, HwStage, NativeProgram, ResourceType, RootParam as NativeRoot, RootType, StageIo, UsedResource};

const fn s_mov(d: u32, s: u32) -> u32 {
    0xBE80_0300 | d << 16 | s
}

const fn sop2(op: u32, d: u32, s0: u32, s1: u32) -> u32 {
    0x8000_0000 | op << 23 | d << 16 | s1 << 8 | s0
}

const fn v_mov_s(d: u32, s: u32) -> u32 {
    0x7E00_0200 | d << 17 | s
}

const S_ADD_U32: u32 = 0;
const S_SUB_U32: u32 = 1;
const S_LSHL_B32: u32 = 0x1E;
/// Inline constants 4 and 3.
const C4: u32 = 0x84;
const C3: u32 = 0x83;

/// The groups in x and in y, and the base the host gives.
const GROUPS: [u64; 2] = [3, 2];
const BASE: u32 = 1000;
/// Places a row of groups in y (each 2 dwords).
const ROW: u32 = 16;

fn program() -> NativeProgram {
    // User SGPRs: s0..s3 root constants (s0: the base, for the program's own
    // addressing), s4 the table; s5 / s6 the group's number in x / y.
    let words = [
        s_mov(12, 5),                    // s12 = group x
        s_mov(13, 6),                    // s13 = group y
        s_mov(5, 0x80),                  // s5 = 0 (the table's high word)
        0x3D << 26 | 0x02 << 18 | 8 << 6 | 2,
        125 << 25,                       // s_load_dwordx4 s[8:11], s[4:5], 0
        0xBF8C_C07F,                     // s_waitcnt lgkmcnt(0)
        sop2(S_SUB_U32, 14, 12, 0),      // s14 = x - base
        sop2(S_LSHL_B32, 15, 13, C4),    // s15 = y * 16
        sop2(S_ADD_U32, 14, 14, 15),     // s14 = y * 16 + (x - base)
        sop2(S_LSHL_B32, 14, 14, C3),    // * 8 bytes
        v_mov_s(2, 14),                  // v2 = offset
        v_mov_s(1, 12),                  // v1 = x
        0xE070_1000, 0x8002_0102,        // buffer_store_dword v1, v2, s[8:11], 0 offen
        v_mov_s(1, 13),                  // v1 = y
        0xE070_1004, 0x8002_0102,        // buffer_store_dword v1, v2, s[8:11], 0 offen offset:4
        0xBF81_0000,                     // s_endpgm
    ];
    NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 8,
        layout: vec![
            NativeRoot { root: RootType::Constants, table_offset_dwords: 0, sgprs: 4, base_register: 0, user_data: 0, slot: 0 },
            NativeRoot { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 4, slot: 1 },
        ],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 4,
            slot: 1,
        }],
        // 5 user SGPRs, group ids in x and in y.
        io: StageIo::Cs(ComputeIo { rsrc2: 5 << 1 | 1 << 7 | 1 << 8, threads: [32, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

#[test]
fn a_two_dimensional_program_counts_x_alone_from_the_group_base() {
    victory_metal::require_metal!();
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
    let _pool = victory_metal::Pool::new();
    victory_shader::emit::set_host_max_wave(32);
    let shader = victory_shader::emit::translate_native(&program()).expect("translate");
    let two_d = victory_shader::emit::group_base_2d();
    let asks = shader.user_data.iter().any(|u| u.root == RootType::Other(victory_shader::emit::USER_GROUP_BASE));
    eprintln!("GROUP BASE 2D={two_d}: asks for the base: {asks}; user data {:?}", shader.user_data);
    assert_eq!(asks, two_d, "the program reads y: a base only with VICTORY_GROUP_BASE_2D=1");
    let base = if asks { BASE } else { 0 };

    let backend = MetalBackend::new().unwrap();
    const BYTES: usize = 4096;
    // SAFETY: fresh allocations of our own (test).
    let mem = unsafe { VirtualAlloc(std::ptr::null(), BYTES, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
    assert!(!mem.is_null());
    // SAFETY: as above; the test frees nothing.
    let out = unsafe { backend.device.wrap(mem, BYTES as u64) }.unwrap();
    // SAFETY: as above.
    let heap_mem = unsafe { VirtualAlloc(std::ptr::null(), 65536, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
    // SAFETY: as above.
    let heap = unsafe { backend.device.wrap(heap_mem, 65536) }.unwrap();
    const SLOT: u32 = 7;
    // SAFETY: inside the heap allocation.
    unsafe { heap_mem.cast::<DescriptorEntry>().add(SLOT as usize).write(DescriptorEntry::buffer(out.gpu_address, BYTES as u64)) };
    // Unwritten places read as this.
    // SAFETY: inside the output allocation.
    unsafe { std::slice::from_raw_parts_mut(mem.cast::<u32>(), BYTES / 4) }.fill(0xDEAD_BEEF);
    backend.chunks().residency().add(&[out.handle(), heap.handle()]);
    backend.chunks().residency().commit();
    let (pso, conv) = backend.device.compute_pipeline_dxil(&shader.dxil, &root_params(&shader), &static_samplers(&shader)).unwrap();
    let mp = Arc::new(MetalCompute {
        cost_ns: Default::default(),
        name: "group base 2d".into(),
        pso,
        threadgroup: [conv.threadgroup[0].into(), 1, 1],
        top_level: conv.top_level.clone(),
    });
    let mut top = conv.top_level.clone();
    let mut tables = Vec::new();
    for (i, r) in root_layout(&shader).into_iter().enumerate() {
        match r {
            RootSlot::Constants(n) => {
                let mut words = vec![0u32; n as usize];
                for u in &shader.user_data {
                    match (u.root, u.slot, u.dword) {
                        (RootType::Constants, 0, 0) => words[u.index as usize] = base,
                        (RootType::Table, 1, 0) => words[u.index as usize] = SLOT * 32,
                        (RootType::Other(k), _, _) if k == victory_shader::emit::USER_GROUP_BASE => words[u.index as usize] = base,
                        _ => {}
                    }
                }
                assert!(top.set_constants(victory_shader::emit::USER_DATA_SPACE, 0, &words));
            }
            RootSlot::TableUav(1) => tables.push((top.offset_of(i).unwrap(), DescriptorEntry::buffer(out.gpu_address, BYTES as u64))),
            RootSlot::Uav(s) if s == victory_shader::emit::SLOT_DIAG => assert!(top.set_u64(i, diag::gpu(&backend))),
            other => panic!("unexpected root slot {other:?}"),
        }
    }
    let op = Arc::new(MetalOp::Dispatch(MetalCmd {
        pso: mp,
        heap: Some(heap.clone()),
        sampler_heap: Some(heap.clone()),
        top: top.bytes,
        groups: [GROUPS[0], GROUPS[1], 1],
        tables,
        loop_counts: None,
        after_barrier: true,
    }));
    assert!(backend.run(&[op]), "submission failed");
    // SAFETY: the GPU is done; inside the output allocation.
    let words = unsafe { std::slice::from_raw_parts(mem.cast::<u32>(), BYTES / 4) };
    for y in 0..GROUPS[1] as u32 {
        for x in 0..GROUPS[0] as u32 {
            let at = ((y * ROW + x) * 2) as usize;
            assert_eq!([words[at], words[at + 1]], [base + x, y], "group ({x}, {y}) with base {base}");
        }
    }
    eprintln!("GROUP BASE 2D={two_d}: base {base}: every group read x = base + its x and y = its y");
}

/// The title's `CS_RayMiss` (06bb6e728c7c99bf) and `CS_ScreenProbe_RayMiss`
/// (b48d48f8304e5bd3), as the game translates them: they read gid.x and
/// gid.y, ask for the group base only with `VICTORY_GROUP_BASE_2D=1`, and MSC
/// and Metal take the translation either way. Skipped without the F85
/// shader dump.
#[test]
fn the_ray_miss_programs_ask_for_a_group_base_with_the_switch() {
    victory_metal::require_metal!();
    let _pool = victory_metal::Pool::new();
    let dir = std::path::Path::new(r"Z:\Users\aoody743\Documents\GTA VI\metal-backend\flash\F85\all-shaders");
    if !dir.exists() {
        eprintln!("skipped: no F85 shader dump");
        return;
    }
    victory_shader::emit::set_metal_host();
    let two_d = victory_shader::emit::group_base_2d();
    let backend = MetalBackend::new().unwrap();
    for hash in ["06bb6e728c7c99bf", "b48d48f8304e5bd3"] {
        let bytes = crate::read_file(&dir.join(format!("{hash}.compute.cdxil"))).unwrap();
        let host = victory_shader::emit::translate(&bytes).unwrap();
        let bases = host.user_data.iter().filter(|u| u.root == RootType::Other(victory_shader::emit::USER_GROUP_BASE)).count();
        eprintln!("GROUP BASE 2D={two_d}: {hash}: group base words {bases}; user data {:?}", host.user_data);
        assert_eq!(bases, usize::from(two_d), "{hash}");
        backend.device.compute_pipeline_dxil(&host.dxil, &root_params(&host), &static_samplers(&host)).unwrap();
    }
}
