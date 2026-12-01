//! Capture trace for the m36 geometry gap.
//!
//! The existing m31 lines (`m31 op:`, `m31 pipeline`) keep their exact shape so
//! the old analyzer still parses. The m36 补钩 add:
//!
//! - **H1 CB identity** — one `m36 cb` line per submitted command batch:
//!   frame, source (graphics batch / compute segment), op/draw/dispatch
//!   counts, deduplicated PSO names.
//! - **H2 draw binding VA** — index/records/count/index VAs and group/thread
//!   counts per draw kind.
//! - **H3 compute binding VA** — root-table slot → VA / view id list for
//!   dispatch and indirect dispatch.
//! - **H4 per-draw DSV / stencil** — depth attachment present, stencil plane,
//!   stencil reference per draw.
//! - **H5 init resource label** — early-frame ops carry `init=1` plus the
//!   pipeline's mesh/compute/stage flags; expression/bbox/cull/skin category
//!   names still need resource descriptor naming (documented gap).
//! - **3D precondition** — per-frame draw/dispatch totals with a `scene3d`
//!   flag; a frame counts as "3D started" only when draws reach
//!   `VICTORY_METAL_TRACE_MIN_DRAWS_3D` (default 300). Samples before that
//!   flag is set are invalid for geometry conclusions.
//!
//! H6 (pso hash → shader entry name) is offline: reverse-lookup the 16-hex
//! prefix against `flash/F85/all-shaders/*.cdxil`; see `m36-shader-map.py`.

use std::sync::{Arc, Mutex, OnceLock};

use victory_metal::ir::DescriptorEntry;

use crate::backend::metal::MetalOp;
use crate::backend::metal_draw::DrawKind;
use crate::pipeline::host::HostPipeline;

/// Frames counted as the resource-init window (H5).
const INIT_FRAMES: u64 = 30;

/// Draws per frame below this: the run has not entered 3D yet (m36 was stuck
/// at ~16 ops/frame in the menu/init loop).
fn min_draws_3d() -> u64 {
    static V: OnceLock<u64> = OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("VICTORY_METAL_TRACE_MIN_DRAWS_3D")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(300)
    })
}

fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_METAL_TRACE_OPS").is_some_and(|v| v == "1"))
}

fn in_dump_window() -> bool {
    static WINDOW: OnceLock<Option<std::ops::Range<u64>>> = OnceLock::new();
    WINDOW
        .get_or_init(|| {
            let var = std::env::var_os("VICTORY_METAL_TRACE_OPS_FRAMES")?;
            let var = var.into_string().ok()?;
            let (from, to) = var.split_once('-')?;
            Some(from.parse().ok()?..to.parse().ok()?)
        })
        .as_ref()
        .map_or(true, |w| w.contains(&crate::frame::current()))
}

/// Ops dropped because the dump window had already closed.
pub(crate) static SKIPPED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Per-frame draw/dispatch totals for the 3D precondition check.
static SCENE: Mutex<(u64, u64, u64)> = Mutex::new((0, 0, 0));

/// Pipeline-creation hook (graphics and compute call the same entry).
pub(crate) fn note_pipeline(p: &HostPipeline) {
    if !enabled() {
        return;
    }
    let stages: Vec<String> = p
        .stages
        .iter()
        .map(|s| format!("{}:{}", s.shader.stage, s.shader.hash))
        .collect();
    tracing::info!(
        pso = p.name,
        compute = p.compute,
        mesh = p.mesh,
        stages = ?stages,
        slots = p.slots,
        rects = p.rects,
        "m31 pipeline"
    );
}

/// H1: summarize a submitted batch for the CB identity line.
fn summarize(ops: &[Arc<MetalOp>]) -> (usize, usize, String) {
    let mut draws = 0;
    let mut dispatches = 0;
    let mut names: Vec<&str> = Vec::new();
    for op in ops {
        let name: Option<&str> = match &**op {
            MetalOp::Draw(d) => {
                draws += 1;
                Some(&d.pso.name)
            }
            MetalOp::Dispatch(cmd) => {
                dispatches += 1;
                Some(&cmd.pso.name)
            }
            MetalOp::DispatchIndirect(d) => {
                dispatches += 1;
                Some(&d.pso.name)
            }
            _ => None,
        };
        if let Some(name) = name {
            if !names.contains(&name) {
                names.push(name);
            }
        }
    }
    (draws, dispatches, names.join(";"))
}

/// Accumulate this batch's totals; flush the previous frame's
/// `m36 scene` line when the frame number changes.
fn note_scene(frame: u64, draws: u64, dispatches: u64) {
    let mut s = SCENE.lock().unwrap_or_else(|e| e.into_inner());
    if s.0 != frame {
        if s.0 != 0 {
            let scene3d = if s.1 >= min_draws_3d() { 1 } else { 0 };
            tracing::info!(
                frame = s.0,
                draws = s.1,
                dispatches = s.2,
                scene3d,
                "m36 scene"
            );
        }
        *s = (frame, 0, 0);
    }
    s.1 += draws;
    s.2 += dispatches;
}

/// H2: format the binding VA / group description of a draw kind.
fn kind_detail(kind: &DrawKind) -> String {
    match kind {
        DrawKind::Vertices { count, instances, first, first_instance } => {
            format!("vertices count={count} instances={instances} first={first} first_instance={first_instance}")
        }
        DrawKind::Indexed { count, instances, base, first_instance, buffer, offset, index_type } => {
            let va = buffer.gpu_address + u64::from(*offset);
            format!(
                "indexed count={count} instances={instances} base={base} first_instance={first_instance} index_va=0x{va:x} idx_type={index_type}"
            )
        }
        DrawKind::Mesh { groups } => format!("mesh groups={groups:?}"),
        DrawKind::Geometry { draw, _index } => format!(
            "geometry groups={:?} object_threads={:?} mesh_threads={:?}",
            draw.groups,
            draw.object_threads,
            draw.mesh_threads
        ),
        DrawKind::Generated { indices, instances, base, first_instance } => {
            format!("generated n={} instances={instances} base={base} first_instance={first_instance}", indices.len())
        }
        DrawKind::Indirect { records, records_offset, records_va, stride, max, count, count_va: _, index } => {
            let records_va = if *records_va != 0 { *records_va } else { records.gpu_address + records_offset };
            let count_va = count.as_ref().map_or("none".to_string(), |(b, off)| format!("0x{:x}", b.gpu_address + off));
            let index_va = index.as_ref().map_or("none".to_string(), |(b, off, ty, cap)| format!("0x{:x}/{ty}/{cap}", b.gpu_address + off));
            format!(
                "indirect records_va=0x{records_va:x} stride={stride} max={max} count_va={count_va} index_va={index_va}"
            )
        }
    }
}

/// H3: root-table slot → VA/view list for a dispatch (capped for the log).
fn tables_detail(tables: &[(u32, DescriptorEntry)]) -> String {
    let cap = 12;
    let parts: Vec<String> = tables
        .iter()
        .take(cap)
        .map(|(slot, e)| format!("{slot}:0x{:x}/v{}", e.gpu_va, e.texture_view_id))
        .collect();
    let extra = tables.len().saturating_sub(cap);
    if extra > 0 {
        format!("[{}] +{extra}", parts.join(","))
    } else {
        format!("[{}]", parts.join(","))
    }
}

pub(crate) fn dump_submission(ops: &[Arc<MetalOp>]) {
    dump(ops, "batch");
}

pub(crate) fn dump_compute(ops: &[Arc<MetalOp>]) {
    dump(ops, "timeline");
}

fn dump(ops: &[Arc<MetalOp>], source: &str) {
    if !enabled() {
        return;
    }
    if !in_dump_window() {
        SKIPPED.fetch_add(ops.len(), std::sync::atomic::Ordering::Relaxed);
        return;
    }
    let frame = crate::frame::current();
    let (draws, dispatches, names) = summarize(ops);
    // H1: CB identity line.
    tracing::info!(
        frame,
        source,
        ops = ops.len(),
        draws,
        dispatches,
        pso = names,
        "m36 cb"
    );
    let init = frame < INIT_FRAMES;
    for op in ops.iter() {
        match &**op {
            MetalOp::Dispatch(cmd) => tracing::info!(
                frame,
                dispatch = %cmd.pso.name,
                groups = ?cmd.groups,
                tas = tables_detail(&cmd.tables),
                init = u8::from(init),
                "m31 op:"
            ),
            MetalOp::DispatchIndirect(d) => tracing::info!(
                frame,
                dispatch = %d.pso.name,
                max = d.max,
                records_va = format!("0x{:x}", d.records_va),
                count_va = d.count_va.map_or("none".to_string(), |v| format!("0x{v:x}")),
                stride = d.stride,
                tas = tables_detail(&d.tables),
                init = u8::from(init),
                "m31 op:"
            ),
            MetalOp::Draw(d) => {
                // H4: DSV / stencil per draw.
                let dsv = u8::from(d.targets.depth.is_some());
                let stencil = u8::from(d.targets.stencil);
                tracing::info!(
                    frame,
                    draw = %d.pso.name,
                    kind = kind_detail(&d.kind),
                    stages = d.stages.len(),
                    inputs = d.trace_inputs.len(),
                    dsv,
                    stencil,
                    stencil_ref = d.stencil_ref,
                    init = u8::from(init),
                    "m31 op:"
                );
            }
            _ => {}
        }
    }
    note_scene(frame, draws as u64, dispatches as u64);
}
