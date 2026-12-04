//! CPU references for first-lane reads across the halves of a console wave64.

use crate::{Dispatch, FlatMemory, Limits, Mode, NoImages, Program, Schedule, run};

const OUT: u64 = 0x1000;
const THREADS: usize = 128;

// The body of the first-lane loop tested on Metal in commit 9b0ff5a9. Lanes
// with v0 < s0 stay in the loop for four iterations; the rest leave after one.
const FIRST_LANE_LOOP: &[u32] = include!("../../../tests/fixtures/shaders/first-lane-loop.txt");

// All lanes store the first active lane's thread id after restoring EXEC.
const MASKED_FIRST_LANE: &[u32] = &[
    0x3404_0082, // v_lshlrev_b32 v2, 2, v0
    0xBE98_047E, // s_mov_b64 s[24:25], exec
    0x87FE_007E, // s_and_b64 exec, exec, s[0:1]
    0x7E2E_0500, // v_readfirstlane_b32 s23, v0
    0xBEFE_0418, // s_mov_b64 exec, s[24:25]
    0x7E16_0217, // v_mov_b32 v11, s23
    0xE070_1000,
    0x8002_0B02, // buffer_store_dword v11, v2, s[8:11], 0 offen
];

fn execute(words: &[u32], wave64: bool, input: [u32; 2], schedule: Schedule) -> Vec<u32> {
    let mut user_sgprs = vec![0; 12];
    user_sgprs[..2].copy_from_slice(&input);
    user_sgprs[8] = OUT as u32;
    user_sgprs[10] = (THREADS * 4) as u32;
    user_sgprs[11] = 3 << 28; // raw buffer: bounds in bytes
    let mut code = words.to_vec();
    code.push(0xBF81_0000); // s_endpgm
    let dispatch = Dispatch {
        program: Program::from_words(&code, wave64).unwrap(),
        user_sgprs,
        rsrc2: 12 << 1,
        threads: [THREADS as u32, 1, 1],
        groups: [1, 1, 1],
        thread_limit: None,
        vgprs: 16,
        mode: Mode::CONSOLE,
        lds_bytes: None,
    };
    let mut memory = FlatMemory::new();
    memory.map(OUT, (THREADS * 4) as u64);
    let result = run(
        &dispatch,
        &mut memory,
        &mut NoImages,
        schedule,
        Limits { steps: 1_000 },
        true,
    )
    .unwrap();
    assert_eq!(result.waves, if wave64 { 2 } else { 4 });
    assert_eq!(result.log.stores.len(), THREADS);
    assert!(result.log.missed.is_empty());
    assert!(result.log.dropped.is_empty());
    memory.get_u32s(OUT, THREADS)
}

#[test]
fn first_lane_in_a_divergent_loop_is_selected_per_console_wave() {
    for live in [0, 10, 31, 32, 33, 64, 65, 96, 127, 128] {
        let expected: Vec<u32> = (0..THREADS as u32)
            .map(|lane| lane / 64 * 64 + if lane < live { 4 } else { 1 })
            .collect();
        for schedule in Schedule::CHECK {
            let actual = execute(FIRST_LANE_LOOP, true, [live, 0], schedule);
            assert_eq!(actual, expected, "live {live}, schedule {schedule:?}");
        }

        // Executing each 32-lane half independently illustrates the missing
        // coupling; it is a model, not execution of the translated DXIL.
        let halves = execute(FIRST_LANE_LOOP, false, [live, 0], Schedule::Lockstep);
        for (lane, &value) in halves.iter().enumerate() {
            let lane = lane as u32;
            assert_eq!(value, lane / 32 * 32 + if lane < live { 4 } else { 1 });
        }
        assert_ne!(
            halves, expected,
            "live {live}: the two models must be distinguishable"
        );
    }
}

#[test]
fn first_lane_uses_the_first_set_bit_across_both_halves() {
    for mask in [
        1u64,
        1 << 31,
        1 << 32,
        1 << 63,
        (1 << 63) | 1,
        (1 << 48) | (1 << 12),
    ] {
        let input = [mask as u32, (mask >> 32) as u32];
        let first = mask.trailing_zeros();
        for schedule in Schedule::CHECK {
            let actual = execute(MASKED_FIRST_LANE, true, input, schedule);
            for (lane, value) in actual.into_iter().enumerate() {
                assert_eq!(
                    value,
                    lane as u32 / 64 * 64 + first,
                    "mask {mask:#018x}, lane {lane}, schedule {schedule:?}"
                );
            }
        }
    }
}
