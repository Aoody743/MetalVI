//! The lanes past a dispatch's count of threads kept as lanes outside EXEC (`tail_lanes`):
//! which programs keep them, and that a wave64 program of the structure builder's kind on
//! 32-lane host waves now lowers with a tail. Run on Metal by `victory-gpu`
//! (`metal_rt_builder_tests.rs`, `a_partial_last_group_on_metal_counts_only_its_lanes`).

use super::HostShader;
use super::lower;
use crate::native::{ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource};

const S_ENDPGM: u32 = 0xBF81_0000;
/// A wave64 program of the structure builder's kind (its root parameters in a spilled
/// user-data table, dispatched by a count of threads; `tail_lanes`): per lane the number of
/// lanes in EXEC (`s_bcnt1 exec`), the number of them below it (`v_mbcnt` of EXEC), the
/// wave's sum of `thread + 1` over the saved EXEC (the console compiler's `WaveActiveSum`)
/// and `thread + 1`, stored at 16 bytes per thread of the dispatch, and 1 added to the dword
/// at byte 4092 by every lane that runs. Shared with the Metal test in `victory-gpu`
/// (`metal_rt_builder_tests.rs`, which keeps its own copy of these words).
fn counted_program_words() -> Vec<u32> {
    let mut w = vec![
        0x8701_FF01, 0x0000_00FF, // s_and_b32 s1, s1, 0xff (the table address's bits 32-39)
        0xF400_0200, 0xFA00_0010, // s_load_dword s8, s[0:1], 0x10 (user data 20: the table)
        0xBE89_0380, // s_mov_b32 s9, 0
        0xF408_0304, 0xFA00_0000, // s_load_dwordx4 s[12:15], s[8:9], 0x0 (the UAV)
        0xBE94_107E, // s_bcnt1_i32_b64 s20, exec
        0xD765_000A, 0x0001_007E, // v_mbcnt_lo_u32_b32 v10, exec_lo, 0
        0xD766_000A, 0x0002_147F, // v_mbcnt_hi_u32_b32 v10, exec_hi, v10
        0x8F15_8602, // s_lshl_b32 s21, s2, 6 (group * 64)
        0x4A04_0015, // v_add_nc_u32 v2, s21, v0 (the thread's number in the dispatch)
        0x3406_0484, // v_lshlrev_b32 v3, 4, v2
        0x4A0E_0081, // v_add_nc_u32 v7, 1, v0
    ];
    // `WaveActiveSum(v7)` into s7 (`wave::WAVE_OR_V7_TO_S7` with v_add_nc_u32 for v_or_b32)
    w.extend(super::wave::WAVE_OR_V7_TO_S7.iter().map(|&x| if x >> 25 == 0x1C { x & !(0x3F << 25) | 0x25 << 25 } else { x }));
    w.extend([
        0x7E18_0214, // v_mov_b32 v12, s20
        0x7E1A_030A, // v_mov_b32 v13, v10
        0x7E1C_0207, // v_mov_b32 v14, s7
        0x7E1E_0307, // v_mov_b32 v15, v7
        0xE078_1000, 0x8003_0C03, // buffer_store_dwordx4 v[12:15], v3, s[12:15], 0 offen
        0x7E0C_0281, // v_mov_b32 v6, 1
        0xE0C8_0FFC, 0x8003_0600, // buffer_atomic_add v6, off, s[12:15], 0 offset:4092
        S_ENDPGM,
    ]);
    w
}

/// [`counted_program_words`] as the console has it: 64 threads, two user SGPRs (the table's
/// address) and the group number in s2; the table holds 4 constants (user data 16) and a
/// descriptor table (user data 20) whose first entry is the UAV.
fn counted_native(wave64: bool) -> NativeProgram {
    NativeProgram {
        stage: HwStage::Cs,
        wave64,
        vgprs: 16,
        layout: vec![
            RootParam { root: RootType::Constants, table_offset_dwords: 0, sgprs: 4, base_register: 0, user_data: 16, slot: 0 },
            RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 20, slot: 1 },
        ],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 4,
            dwords: 4,
            user_data: 20,
            slot: 1,
        }],
        io: StageIo::Cs(ComputeIo { rsrc2: 2 << 1 | 1 << 7, threads: [64, 1, 1] }),
        code: counted_program_words().iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

#[test]
fn the_counted_program_decodes_as_written() {
    let native = counted_native(true);
    let p = crate::spill::build(&native).unwrap();
    let names: Vec<&str> = p.blocks.iter().flat_map(|b| &b.insts).map(|i| i.name()).collect();
    for want in [
        "s_bcnt1_i32_b64", "v_mbcnt_lo_u32_b32", "v_mbcnt_hi_u32_b32", "s_lshl_b32", "v_add_nc_u32", "v_lshlrev_b32",
        "s_or_saveexec_b64", "v_permlanex16_b32", "v_readlane_b32", "buffer_store_dwordx4", "buffer_atomic_add",
    ] {
        assert!(names.contains(&want), "{want} not in {names:?}");
    }
    // the spilled table's loads are gone: the table and its UAV are user data
    assert!(!names.iter().any(|n| n.starts_with("s_load_dword ") || *n == "s_load_dword"), "{names:?}");
}

/// Which programs dispatched by a count of threads keep their lanes past the count
/// (`tail_lanes`): only those whose lanes cannot leave.
#[test]
fn only_programs_whose_lanes_cannot_leave_keep_them() {
    use lower::Counted;
    let was = lower::tail_lanes::TEST_TAIL_LANES.replace(None);
    assert_eq!(lower::tail_lanes::counted_mode(false, true, true), Counted::No);
    assert_eq!(lower::tail_lanes::counted_mode(true, false, false), Counted::Leave);
    assert_eq!(lower::tail_lanes::counted_mode(true, true, false), Counted::Keep);
    assert_eq!(lower::tail_lanes::counted_mode(true, false, true), Counted::Keep);
    lower::tail_lanes::TEST_TAIL_LANES.set(Some(false));
    assert_eq!(lower::tail_lanes::counted_mode(true, true, false), Counted::No);
    assert_eq!(lower::tail_lanes::counted_mode(true, false, false), Counted::Leave);
    lower::tail_lanes::TEST_TAIL_LANES.set(was);
}

/// A wave64 program of the builder's kind on 32-lane host waves: before `tail_lanes` it had
/// no tail (its lanes cannot leave: the halves exchange), so the host refused a partial last
/// group; now it asks for the dispatch's count of threads and lowers.
#[test]
fn a_wave64_counted_program_on_32_lane_waves_asks_for_the_count() {
    let native = counted_native(true);
    let count = |s: &HostShader| {
        s.user_data.iter().find(|u| u.root == RootType::Other(super::USER_DISPATCH_THREADS_X)).map(|u| (u.slot, u.dword))
    };
    let host = lower::TEST_HOST_WAVE.replace(Some(32));
    let tail = lower::tail_lanes::TEST_TAIL_LANES.replace(Some(true));
    let kept = super::translate_native(&native);
    lower::tail_lanes::TEST_TAIL_LANES.set(Some(false));
    let before = super::translate_native(&native);
    lower::tail_lanes::TEST_TAIL_LANES.set(tail);
    lower::TEST_HOST_WAVE.set(host);
    let kept = kept.expect("translate with the lanes kept");
    assert_eq!(count(&kept), Some((0, 64)));
    assert_eq!(count(&before.expect("translate as before")), None);
    #[cfg(windows)]
    if let Ok(mut v) = super::validator::Validator::load(super::validator::Validator::default_path().as_deref()) {
        let mut copy = kept.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    // on a host of 64-lane waves the lanes leave at once, as before
    let host = lower::TEST_HOST_WAVE.replace(Some(64));
    let wide = super::translate_native(&native);
    lower::TEST_HOST_WAVE.set(host);
    assert_eq!(count(&wide.expect("translate on 64-lane waves")), Some((0, 64)));
}
