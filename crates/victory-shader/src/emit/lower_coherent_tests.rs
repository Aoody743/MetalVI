//! Tests of `lower_coherent`: which loads are read coherently.

use super::super::tests::{lower_wave, root};
use crate::native::{ResourceType, RootType, UsedResource};

/// `s_mov_b32 s5, 0; s_load_dwordx4 s[8:11], s[4:5], 0; s_waitcnt`: the
/// table's one view in s[8:11].
const PROLOGUE: &[u32] = &[0xBE85_0380, 0x3D << 26 | 0x02 << 18 | 8 << 6 | 2, 125 << 25, 0xBF8C_C07F];

/// The compare-and-swap allocation of `CS_CollectTriangles_Meshlets`
/// (6b82bc7d22016cb5, 0x3778..0x37e8) by each wave's first lane: a plain
/// reload of the counter after a lost swap. Shared with the GPU
/// reproduction (`victory-gpu` `metal_cas_repro_tests.rs` keeps the same words), which counts
/// the tries: the most of one lane at byte 4, all of them at byte 8.
pub(crate) const CAS_LOOP: &[u32] = &[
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

fn program(body: &[u32]) -> Vec<u32> {
    let mut w = PROLOGUE.to_vec();
    w.extend_from_slice(body);
    w.push(0xBF81_0000); // s_endpgm
    w
}

fn coherent_loads(body: &[u32]) -> u32 {
    let layout = vec![root(RootType::Constants, 0, 0), root(RootType::Table, 4, 1)];
    let layout = {
        let mut l = layout;
        l[0].sgprs = 4;
        l
    };
    let used = vec![UsedResource {
        kind: ResourceType::Uav,
        root: RootType::Table,
        table_offset_dwords: 0,
        lower_bound: 0,
        stride: 0,
        dwords: 4,
        user_data: 4,
        slot: 1,
    }];
    lower_wave(&program(body), layout, used, true).expect("lowers").coherent_loads
}

/// The words are the instructions they say (the decoder's names), with the
/// loop's back edge to its head.
#[test]
fn the_cas_loop_decodes_as_written() {
    let code: Vec<u8> = program(CAS_LOOP).iter().flat_map(|w| w.to_le_bytes()).collect();
    let insts = crate::gfx10::decode(&code).unwrap();
    let text: Vec<String> = insts.iter().map(|i| i.text(true)).collect();
    let names: Vec<&str> = insts.iter().map(|i| i.name().unwrap_or("?")).collect();
    for want in ["buffer_load_dword", "v_readfirstlane_b32", "buffer_atomic_cmpswap", "v_cmpx_eq_u32", "s_andn2_b64", "s_cbranch_scc1", "buffer_atomic_umax"] {
        assert!(names.contains(&want), "{want} missing: {text:#?}");
    }
    let joined = text.join("\n");
    assert!(joined.contains("glc"), "the swap returns the old value: {joined}");
    let load = text.iter().find(|t| t.contains("buffer_load_dword")).unwrap();
    assert!(!load.contains("glc"), "the reload is plain: {load}");
}

/// The reload of a compare-and-swap retry is read coherently; with the
/// back edge gone (no loop) or with the swap gone (a loop without an
/// atomic) it stays a plain read.
#[test]
fn only_loads_in_loops_with_an_atomic_on_their_buffer_are_coherent() {
    assert_eq!(coherent_loads(CAS_LOOP), 1);
    let mut no_loop = CAS_LOOP.to_vec();
    let back = no_loop.iter().position(|&w| w == 0xBF85_FFF0).unwrap();
    no_loop[back] = 0xBF80_0000; // s_nop
    assert_eq!(coherent_loads(&no_loop), 0, "not in a loop");
    let mut no_atomic = CAS_LOOP.to_vec();
    let swap = no_atomic.iter().position(|&w| w == 0xE0C4_5000).unwrap();
    // buffer_store_dword v3, v0, s[8:11], 0 offen in place of the swap
    no_atomic[swap] = 0xE070_1000;
    assert_eq!(coherent_loads(&no_atomic), 0, "a loop without an atomic");
}
