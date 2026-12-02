//! A wave64 lane mask held as a number, its two dwords written by two
//! instructions: lanes test the dword of their own half (`Lower::pair_high`,
//! `Structured::other_highs`). After halfwave50/VIctory-macOS-halfwave50
//! a3948c3 (GPL-3.0).

use super::lower;
use crate::native::{ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource};
use crate::{io, ir, resource, structure};

/// 64 threads in one console wave (the thread index in v0), the raw UAV's
/// descriptor loaded into s[8:11] from the table in s4, then `body`.
fn native(body: &[u32]) -> NativeProgram {
    let mut words = vec![
        0xBE85_0380, // s_mov_b32 s5, 0
        0x3D << 26 | 0x02 << 18 | 8 << 6 | 2,
        125 << 25, // s_load_dwordx4 s[8:11], s[4:5], 0
    ];
    words.extend_from_slice(body);
    words.push(0xBF81_0000); // s_endpgm
    NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 24,
        layout: vec![
            RootParam { root: RootType::Constants, table_offset_dwords: 0, sgprs: 4, base_register: 0, user_data: 0, slot: 0 },
            RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 4, slot: 1 },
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
        io: StageIo::Cs(ComputeIo { rsrc2: 5 << 1, threads: [64, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// A wave64 lane mask held as a number whose two dwords two `s_mov_b32`
/// write (`s[6:7]` = 0, all ones: the upper half), taken into EXEC; each
/// thread left stores its number. Threads 32 to 63 store, the others do not.
/// `v_mbcnt` makes it a program of console lanes, as the lane operations
/// around such masks do. After halfwave50/VIctory-macOS-halfwave50 a3948c3
/// (its `numeric_mask`, GPL-3.0; there the mask selects a `v_cndmask_b32`,
/// which here reads both registers itself).
const NUMERIC_MASK: [u32; 9] = [
    0x3420_0082, // v_lshlrev_b32 v16, 2, v0
    0xD765_0001, 0x0001_00C1, // v_mbcnt_lo_u32_b32 v1, -1, 0
    0xBE86_0380, // s_mov_b32 s6, 0
    0xBE87_03C1, // s_mov_b32 s7, -1
    0xBE8C_2406, // s_and_saveexec_b64 s[12:13], s[6:7]
    0xE070_1000, 0x8002_0010, // buffer_store_dword v0, v16, s[8:11], 0 offen
    0xBEFE_040C, // s_mov_b64 exec, s[12:13]
];

#[test]
fn the_numeric_mask_program_is_what_its_comments_say() {
    let code: Vec<u8> = NUMERIC_MASK.iter().chain(&[0xBF81_0000]).flat_map(|w| w.to_le_bytes()).collect();
    let text: Vec<String> = crate::gfx10::decode(&code).unwrap().iter().map(|i| i.text(true)).collect();
    let want = [
        "v_lshlrev_b32 v16, 2, v0",
        "v_mbcnt_lo_u32_b32 v1, -1, 0",
        "s_mov_b32 s6, 0",
        "s_mov_b32 s7, -1",
        "s_and_saveexec_b64 s[12:13], s[6:7]",
        "buffer_store_dword v0, v16, s[8:11], 0 offen",
        "s_mov_b64 exec, s[12:13]",
        "s_endpgm",
    ];
    assert_eq!(text, want);
}

/// The pair is known from its use, and lowering tests each lane against the
/// dword of its own half: without the high dword (as before) the
/// translation differs (every lane tested the low dword, so no lane stored), on a host of 32-lane waves and of 64-lane waves alike.
#[test]
fn a_numeric_mask_written_a_dword_at_a_time_keeps_its_high_dword() {
    let native = native(&NUMERIC_MASK);
    let p = ir::build(&native.code, true, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    // (s[6:7], besides the EXEC pair the program starts with)
    assert!(st.other_highs.len() >= 2, "{:?}", st.other_highs);
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(&p, &native).expect("io::raise");
    for host_wave in [64, 32] {
        let dxil = |st: &structure::Structured| {
            let was = lower::TEST_HOST_WAVE.replace(Some(host_wave));
            let l = lower::lower_counted(
                &lower::Parts { native: &native, p: &p, st, io: &io, res: &res, inputs: Vec::new(), outputs: Vec::new(), prims: Vec::new(), mesh_stride: 0, exposure_step: None },
                lower::Counted::No,
            );
            lower::TEST_HOST_WAVE.set(was);
            l.expect("lowers").dxil
        };
        let mut low_only = st.clone();
        low_only.other_highs.clear();
        assert_ne!(dxil(&st), dxil(&low_only), "host waves of {host_wave}");
    }
}
