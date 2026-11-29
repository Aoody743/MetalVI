//! P3 of plan v3: draws through the independent binding layer, behind the
//! same switch as compute (`VICTORY_METAL_PREP=off|shadow|on`).
//!
//! [`build`] makes a draw's Metal form ([`MetalDraw`]) from a snapshot of
//! the title's state ([`DrawInput`]: graphics root state, heaps, vertex and
//! index views by title address, render target and depth view handles,
//! viewport, scissor, blend factor, stencil reference, topology) without
//! `draw.rs`'s record step: every stage bound by [`super::bind`] (our heaps,
//! no `sync_heap` / `refresh_slot` / `shadow::buffer_extent`), the targets
//! from the title's RTV/DSV records (cached by the records themselves), the
//! rest from the title addresses through the chunks. Shared with the record
//! step are only the Metal encoding helpers (attachments, viewport and
//! scissor conversion, console topology indices, MSC's geometry emulation).
//!
//! `shadow`: [`compare`] checks every field against what the record step
//! made; `on`: the draw runs on this result.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex};

use victory_metal::msc::{VERTEX_TABLE_SLOTS, VertexBufferEntry, vertex_table_bytes};
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT;

use super::{Bound, Cat, Input, Key, MetalBackend, Refusal, Stat, bump, compare_bound, lock, mismatch, same_memory};
use crate::backend::metal::Drop;
use crate::backend::metal_draw::{
    ConsoleTopology, DrawDrop, DrawKind, DrawKindIn, MetalDraw, MetalGraphics, StageBind, Targets, VertexFetch, console_indices, level_slice,
};
use crate::draw::{IndexView, LINE_LOOP, MetalStage, QUAD_STRIP, QUADS, RECTANGLES, Root, TRIANGLE_FAN, VertexView};
use crate::pipeline::Translated;

/// The title's state a draw reads.
pub(crate) struct DrawInput<'a> {
    pub(crate) name: &'a str,
    /// A mesh pipeline (graphics without vertex input).
    pub(crate) mesh: bool,
    /// The host pipeline's stages, in order (as `MetalGraphics::stages`).
    pub(crate) stages: &'a [&'a Translated],
    /// The graphics root arguments.
    pub(crate) roots: &'a [Root],
    pub(crate) heaps: [usize; 2],
    pub(crate) topology: u32,
    pub(crate) vertex: &'a [VertexView; 32],
    pub(crate) index: IndexView,
    pub(crate) target_handles: &'a [u64],
    pub(crate) depth_handle: u64,
    pub(crate) viewports: &'a [D3D12_VIEWPORT],
    pub(crate) scissors: &'a [RECT],
    pub(crate) blend: Option<[f32; 4]>,
    pub(crate) stencil: Option<u32>,
    /// `VICTORY_METAL_RECTS=triangles`.
    pub(crate) as_triangles: bool,
}

pub(crate) enum DrawRefusal {
    /// The draw cannot run (as the record step would refuse it).
    Drop(DrawDrop),
    /// This layer does not build it; the record step may.
    Unsupported(&'static str),
}

/// Test hook: the layer's blend factor is made wrong.
#[cfg(test)]
pub(crate) static FAULT_BLEND: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// What a stage's binding left besides its [`StageBind`] (for the shadow).
struct StageInfo {
    used: Vec<Key>,
    memory: Option<u32>,
    outcome: Drop,
    group_base_at: Option<usize>,
}

pub(crate) struct Built {
    pub(crate) draw: MetalDraw,
    stages: Vec<StageInfo>,
}

// ---------------------------------------------------------------------------
// Targets.

/// Bumped when a title resource is released (`prep::resource_gone`): an
/// attachment names its Metal texture.
pub(crate) static TARGETS_GEN: AtomicU64 = AtomicU64::new(0);
type TargetsKey = Vec<u8>;
static TARGETS: Mutex<Option<HashMap<TargetsKey, (u64, Arc<Targets>)>>> = Mutex::new(None);

/// The bytes of a view record (`descriptor::RtvRecord`: tag, flag, resource,
/// six words) at `handle`.
const RECORD_BYTES: usize = 40;

fn record_bytes(handle: u64, out: &mut Vec<u8>) {
    out.extend_from_slice(&handle.to_le_bytes());
    if handle != 0 {
        // SAFETY: a render target or depth view slot the title passed (128 bytes).
        let raw = unsafe { (handle as *const [u8; RECORD_BYTES]).read_unaligned() };
        out.extend_from_slice(&raw);
    }
}

/// The bound targets as Metal attachments: made from the title's view
/// records, kept while the records (and every title resource) are the same.
fn targets(m: &MetalBackend, i: &DrawInput<'_>) -> Arc<Targets> {
    let mut key = Vec::with_capacity((i.target_handles.len() + 1) * (RECORD_BYTES + 8));
    for &h in i.target_handles {
        record_bytes(h, &mut key);
    }
    key.push(0xdd);
    record_bytes(i.depth_handle, &mut key);
    let generation = TARGETS_GEN.load(Relaxed);
    if let Some((g, t)) = lock(&TARGETS).as_ref().and_then(|c| c.get(&key))
        && *g == generation
    {
        return t.clone();
    }
    let mut t = Targets::default();
    for (slot, &h) in t.colors.iter_mut().zip(i.target_handles) {
        let Some(record) = crate::descriptor::rtv_record(h) else { continue };
        let Some(words) = record.target_words() else { continue };
        let Some((level, slice)) = level_slice(&words, false) else { continue };
        *slot = m.attachment(record.resource, words[0], level, slice, false);
    }
    if let Some(record) = crate::descriptor::dsv_record(i.depth_handle)
        && let Some(words) = record.depth_words()
        && let Some((level, slice)) = level_slice(&words, true)
    {
        t.depth = m.attachment(record.resource, words[0], level, slice, true);
        // Depth32Float_Stencil8 (260), X32_Stencil8 (261): a stencil plane.
        t.stencil = t.depth.as_ref().is_some_and(|d| matches!(d.pixel, 260 | 261));
    }
    t.finish();
    let t = Arc::new(t);
    let mut cache = lock(&TARGETS);
    let cache = cache.get_or_insert_with(HashMap::new);
    if cache.len() >= 4096 {
        cache.clear();
    }
    cache.insert(key, (generation, t.clone()));
    t
}

// ---------------------------------------------------------------------------
// Building.

fn index_format(format: u32) -> Option<(u8, u64)> {
    match format {
        57 => Some((0, 2)), // R16_UINT
        42 => Some((1, 4)), // R32_UINT
        _ => None,
    }
}

/// The draw's Metal form from the title's state alone.
pub(crate) fn build(m: &MetalBackend, i: &DrawInput<'_>, g: Arc<MetalGraphics>, kind: DrawKindIn) -> Result<Built, DrawRefusal> {
    use DrawRefusal::Drop as No;
    bump(Stat::Draws);
    let console = match i.topology {
        TRIANGLE_FAN => Some(ConsoleTopology::TriangleFan),
        LINE_LOOP => Some(ConsoleTopology::LineLoop),
        QUADS => Some(ConsoleTopology::Quads),
        QUAD_STRIP => Some(ConsoleTopology::QuadStrip),
        _ => None,
    }
    .filter(|_| !g.mesh && g.geometry.is_none());
    let primitive = if g.mesh || g.geometry.is_some() {
        3
    } else if let Some(c) = console {
        c.primitive()
    } else if i.as_triangles && i.topology == RECTANGLES {
        3
    } else {
        crate::backend::metal_map::map_topology(i.topology as i32).ok_or(No(DrawDrop::Topology))?.primitive_type as u64 as u8
    };

    let targets = targets(m, i);
    if targets.width == 0 || !targets.fit(&g) {
        return Err(No(DrawDrop::Targets));
    }

    // Vertex fetch: the title's vertex buffers by address, wrapped on first use.
    let vertex = if g.vertex_slots == 0 {
        None
    } else {
        let mut entries = [VertexBufferEntry::default(); VERTEX_TABLE_SLOTS];
        let mut buffers = Vec::new();
        let mut chunks = m.chunks();
        for (k, entry) in entries.iter_mut().enumerate() {
            if g.vertex_slots & (1u32 << k) == 0 {
                continue;
            }
            let v = i.vertex[k];
            if v.address == 0 || v.size == 0 {
                continue;
            }
            let (buffer, offset) = chunks.window_buffer(v.address, u64::from(v.size)).ok_or(No(DrawDrop::VertexFetch))?;
            *entry = VertexBufferEntry { address: buffer.gpu_address + offset, length: v.size, stride: v.stride };
            buffers.push(buffer);
        }
        Some(Box::new(VertexFetch { table: vertex_table_bytes(&entries), _buffers: buffers }))
    };

    // Every stage through the binding layer.
    let mut stages = Vec::with_capacity(i.stages.len());
    let mut infos = Vec::with_capacity(i.stages.len());
    for (t, (top, bind)) in i.stages.iter().zip(&g.stages) {
        let input = Input { name: i.name, t, roots: i.roots, heaps: i.heaps, limit: 0, groups_xy: [1, 1], compute: false };
        match super::bind(m, &input, top.clone()) {
            Ok(Bound { stage, used, memory }) => {
                infos.push(StageInfo { used, memory, outcome: stage.outcome, group_base_at: stage.group_base_at });
                stages.push(StageBind { bind: *bind, top: stage.top, tables: stage.tables, heap: stage.heap, sampler_heap: stage.sampler_heap });
            }
            Err(Refusal::Drop(_)) => return Err(No(DrawDrop::Bind)),
            Err(Refusal::Unsupported(why)) => return Err(DrawRefusal::Unsupported(why)),
        }
    }

    let index = i.index;
    let kind = if let Some(c) = console {
        // Console topologies: list indices made here, from the vertex ids
        // or from the title's index buffer (read in place).
        match kind {
            DrawKindIn::Vertices { count, instances, first, first_instance } => {
                let src: Vec<u32> = (0..count).collect();
                DrawKind::Generated { indices: console_indices(c, &src), instances, base: first as i32, first_instance }
            }
            DrawKindIn::Indexed { count, instances, first, base, first_instance } => {
                let (_, width) = index_format(index.format).ok_or(No(DrawDrop::IndexBuffer))?;
                let first_byte = u64::from(first) * width;
                if index.address == 0 || !index.address.is_multiple_of(width) || first_byte + u64::from(count) * width > u64::from(index.size) {
                    return Err(No(DrawDrop::IndexBuffer));
                }
                let at = (index.address + first_byte) as *const u8;
                // SAFETY: inside the title's index buffer view (checked above).
                let src: Vec<u32> = unsafe {
                    if width == 2 {
                        std::slice::from_raw_parts(at.cast::<u16>(), count as usize).iter().map(|&x| u32::from(x)).collect()
                    } else {
                        std::slice::from_raw_parts(at.cast::<u32>(), count as usize).to_vec()
                    }
                };
                DrawKind::Generated { indices: console_indices(c, &src), instances, base, first_instance }
            }
            DrawKindIn::Mesh { .. } | DrawKindIn::Indirect { .. } => return Err(No(DrawDrop::IndexBuffer)),
        }
    } else if let Some(config) = g.geometry
        && !(matches!(kind, DrawKindIn::Indirect { indexed: false, .. }) && {
            static ENABLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *ENABLE.get_or_init(|| std::env::var("VICTORY_METAL_INDIRECT_RECTS").as_deref() == Ok("1"))
        })
    {
        // Rectangles: MSC's geometry emulation.
        match kind {
            DrawKindIn::Vertices { count, instances, first, first_instance } => {
                let draw = config.draw(count, instances, first, first_instance, None).ok_or(No(DrawDrop::Topology))?;
                DrawKind::Geometry { draw, _index: None }
            }
            DrawKindIn::Indexed { count, instances, first, base, first_instance } => {
                let (index_type, width) = index_format(index.format).ok_or(No(DrawDrop::IndexBuffer))?;
                let first_byte = u64::from(first) * width;
                if index.address == 0 || !index.address.is_multiple_of(width) || first_byte + u64::from(count) * width > u64::from(index.size) {
                    return Err(No(DrawDrop::IndexBuffer));
                }
                let (buffer, offset) = m.chunks().resident_window(index.address, u64::from(index.size)).ok_or(No(DrawDrop::IndexBuffer))?;
                let address = buffer.gpu_address + offset;
                let draw = config.draw(count, instances, first, first_instance, Some((index_type, address, base))).ok_or(No(DrawDrop::Topology))?;
                DrawKind::Geometry { draw, _index: Some(buffer) }
            }
            DrawKindIn::Mesh { .. } | DrawKindIn::Indirect { .. } => return Err(No(DrawDrop::Topology)),
        }
    } else {
        match kind {
            DrawKindIn::Vertices { count, instances, first, first_instance } => DrawKind::Vertices { count, instances, first, first_instance },
            DrawKindIn::Indexed { count, instances, first, base, first_instance } => {
                let (index_type, width) = index_format(index.format).ok_or(No(DrawDrop::IndexBuffer))?;
                let first_byte = u64::from(first) * width;
                if index.address == 0 || !index.address.is_multiple_of(width) || first_byte + u64::from(count) * width > u64::from(index.size) {
                    return Err(No(DrawDrop::IndexBuffer));
                }
                let (buffer, view_offset) = m.chunks().window_buffer(index.address, u64::from(index.size)).ok_or(No(DrawDrop::IndexBuffer))?;
                let offset = u32::try_from(view_offset + first_byte).map_err(|_| No(DrawDrop::IndexBuffer))?;
                DrawKind::Indexed { count, instances, base, first_instance, buffer, offset, index_type }
            }
            DrawKindIn::Mesh { groups } => DrawKind::Mesh { groups: [u64::from(groups), 1, 1] },
            DrawKindIn::Indirect { indexed, records, stride, max, count } => {
                // The records and count read in place by the GPU, translated at replay.
                let words: u64 = if indexed { 5 } else if i.mesh { 3 } else { 4 };
                let bytes = u64::from(max.saturating_sub(1)) * u64::from(stride) + words * 4;
                let mut chunks = m.chunks();
                let (rb, ro) = chunks.window_buffer(records, bytes).ok_or(No(DrawDrop::IndexBuffer))?;
                let count_buf = match count {
                    Some(at) => Some(chunks.window_buffer(at, 4).ok_or(No(DrawDrop::IndexBuffer))?),
                    None => None,
                };
                let index = if indexed {
                    let (ty, width) = index_format(index.format).ok_or(No(DrawDrop::IndexBuffer))?;
                    if index.address == 0 || index.size == 0 {
                        return Err(No(DrawDrop::IndexBuffer));
                    }
                    let (ib, io) = chunks.window_buffer(index.address, u64::from(index.size)).ok_or(No(DrawDrop::IndexBuffer))?;
                    Some((ib, io, ty, index.size / width as u32))
                } else {
                    None
                };
                DrawKind::Indirect { records: rb, records_offset: ro, records_va: records, stride, max, count: count_buf, count_va: count, index }
            }
        }
    };

    let full = victory_metal::sys::WMTViewport {
        originX: 0.0,
        originY: 0.0,
        width: f64::from(targets.width),
        height: f64::from(targets.height),
        znear: 0.0,
        zfar: 1.0,
    };
    let viewport = i.viewports.first().map_or(full, crate::backend::metal_draw::viewport);
    let scissor = match i.scissors.first() {
        Some(r) => crate::backend::metal_draw::scissor(r, targets.width, targets.height).ok_or(No(DrawDrop::Scissor))?,
        None => victory_metal::sys::WMTScissorRect { x: 0, y: 0, width: u64::from(targets.width), height: u64::from(targets.height) },
    };
    #[allow(unused_mut)]
    let mut blend = i.blend.unwrap_or([1.0; 4]);
    #[cfg(test)]
    if FAULT_BLEND.load(Relaxed) {
        blend[0] += 1.0;
    }
    Ok(Built {
        draw: MetalDraw {
            trace_inputs: Vec::new(),
            pso: g,
            targets,
            stages,
            vertex,
            viewport,
            scissor,
            blend,
            stencil_ref: i.stencil.unwrap_or(0) as u8,
            primitive,
            kind,
            after_barrier: false,
        },
        stages: infos,
    })
}

/// On mode, for `draw.rs`: this layer's draw, or `None` when it does not
/// build it (the caller asks the record step; counted).
pub(crate) fn build_on(m: &MetalBackend, i: &DrawInput<'_>, g: Arc<MetalGraphics>, kind: DrawKindIn) -> Option<Result<MetalDraw, DrawDrop>> {
    match build(m, i, g, kind) {
        Ok(b) => Some(Ok(b.draw)),
        Err(DrawRefusal::Drop(d)) => Some(Err(d)),
        Err(DrawRefusal::Unsupported(why)) => {
            let n = bump(Stat::DrawFallback);
            if n.is_power_of_two() {
                tracing::info!(n, why, pipeline = i.name, "Metal prep: draw built by the record step");
            }
            None
        }
    }
}

// ---------------------------------------------------------------------------
// Shadow comparison.

fn stage_of(s: &StageBind, outcome: Drop, group_base_at: Option<usize>) -> MetalStage {
    MetalStage { top: s.top.clone(), tables: s.tables.clone(), heap: s.heap.clone(), sampler_heap: s.sampler_heap.clone(), outcome, group_base_at }
}

/// A buffer address of the draw: equal, the same memory through another
/// wrapper (informational), or different.
fn address(m: &MetalBackend, a: u64, b: u64, name: &str, what: &dyn Fn() -> String) {
    if a == b {
        return;
    }
    let cat = if same_memory(m, a, b) { Cat::DrawWrapper } else { Cat::DrawKind };
    mismatch(cat, name, || format!("{}: old {a:#x} prep {b:#x}", what()));
}

/// Compares the record step's draw with this layer's (shadow mode).
pub(crate) fn compare(m: &MetalBackend, i: &DrawInput<'_>, old: &Result<MetalDraw, DrawDrop>, new: &Result<Built, DrawRefusal>) {
    let n = bump(Stat::DrawsCompared);
    let name = i.name;
    match (old, new) {
        (_, Err(DrawRefusal::Unsupported(why))) => mismatch(Cat::Unsupported, name, || (*why).to_string()),
        (Err(a), Err(DrawRefusal::Drop(b))) => {
            if a != b {
                mismatch(Cat::DrawOutcome, name, || format!("refused: old {a:?} prep {b:?}"));
            }
        }
        (Err(a), Ok(_)) => mismatch(Cat::DrawOldFailed, name, || format!("old refused {a:?}")),
        (Ok(_), Err(DrawRefusal::Drop(b))) => mismatch(Cat::DrawPrepFailed, name, || format!("prep refused {b:?}")),
        (Ok(o), Ok(b)) => compare_draw(m, i, o, b, n),
    }
}

fn compare_draw(m: &MetalBackend, i: &DrawInput<'_>, o: &MetalDraw, b: &Built, n: u64) {
    let name = i.name;
    let s = &b.draw;
    if !Arc::ptr_eq(&o.pso, &s.pso) {
        mismatch(Cat::Pipeline, name, || format!("old {} prep {}", o.pso.name, s.pso.name));
    }
    compare_targets(&o.targets, &s.targets, name);

    // Stages: each bound as a dispatch's, compared as P1 compares those.
    if o.stages.len() != s.stages.len() || b.stages.len() != s.stages.len() {
        mismatch(Cat::DrawStages, name, || format!("stages old {} prep {}", o.stages.len(), s.stages.len()));
    } else {
        for (k, ((os, ss), info)) in o.stages.iter().zip(&s.stages).zip(&b.stages).enumerate() {
            if os.bind != ss.bind {
                mismatch(Cat::DrawStages, name, || format!("stage {k} binds at {} vs {}", os.bind, ss.bind));
                continue;
            }
            let (Some(t), Some((template, _))) = (i.stages.get(k), s.pso.stages.get(k)) else { continue };
            let input = Input { name, t, roots: i.roots, heaps: i.heaps, limit: 0, groups_xy: [1, 1], compute: false };
            // The record step does not keep a draw stage's outcome: not compared.
            let old = stage_of(os, info.outcome, info.group_base_at);
            let new = Bound { stage: stage_of(ss, info.outcome, info.group_base_at), used: info.used.clone(), memory: info.memory };
            compare_bound(m, &input, template, &old, &new, n);
        }
    }

    // Vertex fetch table.
    match (&o.vertex, &s.vertex) {
        (None, None) => {}
        (Some(a), Some(c)) => {
            for k in 0..VERTEX_TABLE_SLOTS {
                fn entry(t: &[u8], k: usize) -> (u64, &[u8]) {
                    let e = &t[k * 16..k * 16 + 16];
                    (u64::from_le_bytes(e[..8].try_into().unwrap()), &e[8..])
                }
                let ((oa, orest), (sa, srest)) = (entry(&a.table, k), entry(&c.table, k));
                if orest != srest {
                    mismatch(Cat::VertexTable, name, || format!("slot {k}: length/stride old {orest:?} prep {srest:?}"));
                } else if oa != sa {
                    let cat = if same_memory(m, oa, sa) { Cat::DrawWrapper } else { Cat::VertexTable };
                    mismatch(cat, name, || format!("slot {k}: address old {oa:#x} prep {sa:#x}"));
                }
            }
        }
        _ => mismatch(Cat::VertexTable, name, || format!("table old {} prep {}", o.vertex.is_some(), s.vertex.is_some())),
    }

    let (ov, sv) = (o.viewport, s.viewport);
    if [ov.originX, ov.originY, ov.width, ov.height, ov.znear, ov.zfar].map(f64::to_bits)
        != [sv.originX, sv.originY, sv.width, sv.height, sv.znear, sv.zfar].map(f64::to_bits)
    {
        mismatch(Cat::Viewport, name, || format!("old {ov:?} prep {sv:?}"));
    }
    let (oc, sc) = (o.scissor, s.scissor);
    if [oc.x, oc.y, oc.width, oc.height] != [sc.x, sc.y, sc.width, sc.height] {
        mismatch(Cat::Scissor, name, || format!("old {oc:?} prep {sc:?}"));
    }
    if o.blend.map(f32::to_bits) != s.blend.map(f32::to_bits) {
        mismatch(Cat::Blend, name, || format!("old {:?} prep {:?}", o.blend, s.blend));
    }
    if o.stencil_ref != s.stencil_ref {
        mismatch(Cat::StencilRef, name, || format!("old {} prep {}", o.stencil_ref, s.stencil_ref));
    }
    if o.primitive != s.primitive {
        mismatch(Cat::Primitive, name, || format!("old {} prep {}", o.primitive, s.primitive));
    }
    compare_kind(m, &o.kind, &s.kind, name);
}

fn compare_targets(o: &Targets, s: &Targets, name: &str) {
    let describe = |a: &Option<crate::backend::metal_draw::Attachment>| {
        a.as_ref().map(|a| (a.texture.handle() as usize, a.pixel, a.level, a.slice, a.width, a.height, a.samples, a.companion.is_some(), a.twin.is_some()))
    };
    for (k, (a, c)) in o.colors.iter().zip(&s.colors).enumerate() {
        let (x, y) = (describe(a), describe(c));
        if x != y {
            mismatch(Cat::Targets, name, || format!("colour {k}: old {x:?} prep {y:?}"));
        }
    }
    let (x, y) = (describe(&o.depth), describe(&s.depth));
    if x != y {
        mismatch(Cat::Targets, name, || format!("depth: old {x:?} prep {y:?}"));
    }
    if (o.stencil, o.width, o.height, o.samples) != (s.stencil, s.width, s.height, s.samples) {
        mismatch(Cat::Targets, name, || {
            format!("stencil/size/samples old {:?} prep {:?}", (o.stencil, o.width, o.height, o.samples), (s.stencil, s.width, s.height, s.samples))
        });
    }
}

fn compare_kind(m: &MetalBackend, o: &DrawKind, s: &DrawKind, name: &str) {
    let differ = |what: String| mismatch(Cat::DrawKind, name, || what);
    match (o, s) {
        (
            DrawKind::Vertices { count, instances, first, first_instance },
            DrawKind::Vertices { count: c2, instances: i2, first: f2, first_instance: fi2 },
        ) => {
            if (count, instances, first, first_instance) != (c2, i2, f2, fi2) {
                differ(format!("vertices old {:?} prep {:?}", (count, instances, first, first_instance), (c2, i2, f2, fi2)));
            }
        }
        (
            DrawKind::Indexed { count, instances, base, first_instance, buffer, offset, index_type },
            DrawKind::Indexed { count: c2, instances: i2, base: b2, first_instance: fi2, buffer: buf2, offset: o2, index_type: t2 },
        ) => {
            if (count, instances, base, first_instance, index_type) != (c2, i2, b2, fi2, t2) {
                differ(format!("indexed old {:?} prep {:?}", (count, instances, base, first_instance, index_type), (c2, i2, b2, fi2, t2)));
            }
            address(m, buffer.gpu_address + u64::from(*offset), buf2.gpu_address + u64::from(*o2), name, &|| "index buffer".into());
        }
        (DrawKind::Mesh { groups }, DrawKind::Mesh { groups: g2 }) => {
            if groups != g2 {
                differ(format!("mesh groups old {groups:?} prep {g2:?}"));
            }
        }
        (DrawKind::Geometry { draw, .. }, DrawKind::Geometry { draw: d2, .. }) => {
            if (draw.args, draw.info, draw.groups, draw.object_threads, draw.mesh_threads) != (d2.args, d2.info, d2.groups, d2.object_threads, d2.mesh_threads) {
                differ(format!("geometry old {draw:?} prep {d2:?}"));
            }
        }
        (
            DrawKind::Generated { indices, instances, base, first_instance },
            DrawKind::Generated { indices: x2, instances: i2, base: b2, first_instance: fi2 },
        ) => {
            if (indices, instances, base, first_instance) != (x2, i2, b2, fi2) {
                differ(format!("generated: {} vs {} indices, old {:?} prep {:?}", indices.len(), x2.len(), (instances, base, first_instance), (i2, b2, fi2)));
            }
        }
        (
            DrawKind::Indirect { records, records_offset, records_va, stride, max, count, count_va, index },
            DrawKind::Indirect { records: r2, records_offset: ro2, records_va: rv2, stride: s2, max: m2, count: c2, count_va: cv2, index: x2 },
        ) => {
            if (records_va, stride, max, count_va) != (rv2, s2, m2, cv2) || count.is_some() != c2.is_some() || index.is_some() != x2.is_some() {
                differ(format!("indirect old {:?} prep {:?}", (records_va, stride, max, count_va), (rv2, s2, m2, cv2)));
            }
            address(m, records.gpu_address + records_offset, r2.gpu_address + ro2, name, &|| "indirect records".into());
            if let (Some((a, ao)), Some((b, bo))) = (count, c2) {
                address(m, a.gpu_address + ao, b.gpu_address + bo, name, &|| "indirect count".into());
            }
            if let (Some((a, ao, at, an)), Some((b, bo, bt, bn))) = (index, x2) {
                if (at, an) != (bt, bn) {
                    differ(format!("indirect index type/capacity old {:?} prep {:?}", (at, an), (bt, bn)));
                }
                address(m, a.gpu_address + ao, b.gpu_address + bo, name, &|| "indirect index buffer".into());
            }
        }
        _ => differ("another kind of draw".into()),
    }
}
