//! Trailing root-constant extension for vertex stages.
//!
//! Semantics ported from BareMetalVI PR #673
//! (merge `1d67e53a0edbc8741911f9f5f0c8dcbb5c6885a6`,
//!  code commit `eb1a9a283a2992984c5c99e70aeba8aad7177b17`, GPL-3.0):
//! "shader: bind trailing root constants in guessed vertex stages".
//!
//! The metadata can name only the first register of a vertex shader's last
//! constant block, while the program reads the following consecutive scalar
//! inputs. Without widening the block's SGPR count, the resource tracer maps
//! those trailing constants to no root parameter, so the vertex-table fallback
//! reads them as zero (the missing head/face model).
//!
//! In BareMetalVI this ran inside `emit/graphics.rs::infer_with` behind the
//! `GUESS_VERTEX_CONSTANT_TAIL` switch. Our tree has no inferred-VS layer and
//! no such switch; the equivalent widening is applied at the resource-tracing
//! boundary (`resource::track`), the single consumer of `NativeProgram.layout`
//! for register-to-parameter mapping. It is unconditional for vertex stages,
//! matching the upstream switch's default-on value; no long-lived behavior
//! switch is introduced (see the T1.3 status note).
//!
//! Wave-lockstep boundary: this module is standalone and is invoked only from
//! `resource::track`, which is outside the emit wave-lockstep files
//! (`emit/lower.rs`, `emit/mod.rs`, `emit/wave.rs`). The extension only grows a
//! `RootParam.sgprs` count; it never reorders or inserts parameters, so the
//! other read-only `native.layout` consumers (`emit/heap_address.rs` index by
//! parameter and read `root`; `emit/lower_group.rs` and `spill.rs` only apply to
//! compute stages) are unaffected.

use std::borrow::Cow;

use crate::ir::{Program, Reg};
use crate::native::{HwStage, RootParam, RootType};

/// Widen the last vertex constant parameter through the consecutive scalar
/// inputs the program reads on entry. Returns the original slice borrowed
/// unchanged when nothing is extended.
pub(crate) fn extend_vertex_constant_tail<'a>(
    p: &Program,
    layout: &'a [RootParam],
    stage: HwStage,
) -> Cow<'a, [RootParam]> {
    if stage != HwStage::Vs {
        return Cow::Borrowed(layout);
    }
    // The tail block is the highest user-data parameter, and it must be a
    // constant block.
    let Some((index, start)) = layout
        .iter()
        .enumerate()
        .max_by_key(|(_, param)| param.user_data)
        .filter(|(_, param)| param.root == RootType::Constants)
        .map(|(index, param)| (index, param.user_data))
    else {
        return Cow::Borrowed(layout);
    };
    // Stop at the next parameter's first user SGPR, or at 32 (the hardware
    // user-SGPR ceiling for a vertex stage). The selection above makes `start`
    // the maximum user data, so this bound is defensive, as in upstream.
    let limit = layout
        .iter()
        .map(|param| param.user_data)
        .filter(|&reg| reg > start)
        .min()
        .unwrap_or(32)
        .min(32);
    let end = u32::from(start) + layout[index].sgprs;
    let reads_scalar = |reg: u32| {
        p.inputs
            .iter()
            .any(|&(input, _)| matches!(input, Reg::S(code) if u32::from(code) == reg))
    };
    let extra = (end..u32::from(limit))
        .take_while(|&reg| reads_scalar(reg))
        .count() as u32;
    if extra == 0 {
        return Cow::Borrowed(layout);
    }
    let mut extended = layout.to_vec();
    extended[index].sgprs += extra;
    Cow::Owned(extended)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{Block, Exit, Value};

    fn vs_program(regs: &[u8]) -> Program {
        Program {
            wave64: false,
            vgprs: 256,
            // `reverse_postorder` requires a block; an empty End block is enough
            // for the pure extension and the `track` wiring test.
            blocks: vec![Block {
                offset: 0,
                preds: Vec::new(),
                phis: Vec::new(),
                insts: Vec::new(),
                exit: Exit::End,
            }],
            inputs: regs
                .iter()
                .map(|&r| (Reg::S(r), Value(u32::from(r))))
                .collect(),
        }
    }

    fn constants(slot: u8, user_data: u8, sgprs: u32) -> RootParam {
        RootParam {
            root: RootType::Constants,
            table_offset_dwords: 0,
            sgprs,
            base_register: 0,
            user_data,
            slot,
        }
    }

    fn table(slot: u8, user_data: u8, sgprs: u32) -> RootParam {
        RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs,
            base_register: 0,
            user_data,
            slot,
        }
    }

    #[test]
    fn trailing_vertex_constants_extend_through_consecutive_inputs() {
        // Mirrors upstream `a_guessed_vertex_program_binds_its_trailing_draw_constants`:
        // s10..s13 are live consecutively; s15 is a separate live-in after the
        // s14 gap and must not be folded into the block.
        let p = vs_program(&[10, 11, 12, 13, 15]);
        let layout = [constants(2, 10, 1)];
        let out = extend_vertex_constant_tail(&p, &layout, HwStage::Vs);
        assert_eq!(out[0].sgprs, 4, "s10..s13 -> four dwords");
        assert_eq!(out[0].user_data, 10);
        assert_eq!(out[0].slot, 2);
    }

    #[test]
    fn extension_stops_at_a_gap() {
        // s11 is read but s12 is missing, so the run from the block end stops
        // at s12; the later s13 is not pulled in.
        let p = vs_program(&[10, 11, 13]);
        let layout = [constants(2, 10, 1)];
        let out = extend_vertex_constant_tail(&p, &layout, HwStage::Vs);
        assert_eq!(out[0].sgprs, 2, "only s10..s11 are consecutive");
    }

    #[test]
    fn non_vertex_stage_is_untouched() {
        let p = vs_program(&[10, 11, 12]);
        let layout = [constants(2, 10, 1)];
        let out = extend_vertex_constant_tail(&p, &layout, HwStage::Ps);
        assert!(matches!(out, Cow::Borrowed(_)));
        assert_eq!(out[0].sgprs, 1);
    }

    #[test]
    fn already_covering_block_is_unchanged() {
        let p = vs_program(&[10, 11, 12, 13]);
        let layout = [constants(2, 10, 4)];
        let out = extend_vertex_constant_tail(&p, &layout, HwStage::Vs);
        assert!(matches!(out, Cow::Borrowed(_)));
        assert_eq!(out[0].sgprs, 4);
    }

    #[test]
    fn tail_parameter_must_be_constants() {
        // The highest user-data parameter is a table, so there is no tail
        // constant block to extend.
        let p = vs_program(&[10, 11, 12]);
        let layout = [constants(2, 10, 1), table(3, 12, 1)];
        let out = extend_vertex_constant_tail(&p, &layout, HwStage::Vs);
        assert!(matches!(out, Cow::Borrowed(_)));
        assert_eq!(out[0].sgprs, 1);
    }

    #[test]
    fn track_binds_trailing_vertex_constants_to_the_same_param() {
        // Integration wiring: `resource::track` must map the extended trailing
        // scalar inputs onto the one constant parameter with increasing
        // dwords, instead of dropping them as unmapped.
        let p = vs_program(&[10, 11, 12, 13]);
        let layout = [constants(2, 10, 1)];
        let resources = crate::resource::track(&p, &layout, HwStage::Vs, None).unwrap();
        let mapped: Vec<(u32, usize, u32)> = resources
            .params
            .iter()
            .map(|(v, param, dword)| (v.0, *param, *dword))
            .collect();
        assert_eq!(mapped, vec![(10, 0, 0), (11, 0, 1), (12, 0, 2), (13, 0, 3)]);
    }
}
