//! GPU argument translation for the four single-operation ExecuteIndirect signatures.

use crate::msc::{DRAW_ARGUMENTS_BIND_POINT, DRAW_UNIFORMS_BIND_POINT};
use crate::render::Render;
use crate::stop::StopWord;
use crate::{Buffer, CommandBuffer, Compute, ComputePipeline, Device, Error, Result};

const SOURCE: &str = include_str!("indirect.metal");
const RECORD_BYTES: u64 = 20;
const TRACE_BYTES: usize = 48;
// Both Metal and the MSC draw uniform accept 4-byte offsets on Apple silicon.
const DRAW_PARAMS_BYTES: u64 = 20;
const THREADS: u64 = 64;
pub const RECORD_LIMIT: u32 = 64;
/// Work groups a bounded indirect dispatch record keeps when it is not cut
/// in segments (multi-row records, programs without a group base).
pub const GROUPS_PER_RECORD: u32 = 32;
/// Vertex inputs (count x instances) one indirect draw record is charged in
/// the encoded-work estimate (`EncodedWork`, a diagnostic); the clamp's
/// budget is [`DRAW_INPUTS_PER_RECORD`].
pub const INPUTS_PER_RECORD: u32 = 512;
/// The clamp's vertex-input budget (count x instances) per indirect draw
/// record. It was [`INPUTS_PER_RECORD`] (512): the title's light volumes
/// (168 indices x one instance per light) were cut to 512 / lights indices
/// each, part of every light's volume, and in frame 941 of
/// framepkg-f000941-32 to 51 of 168 indices for 10 lights (LIGHT-C).
/// 2^20 keeps a bound well under the ABI's (2^26) and the fuse bounds the
/// measured time; the clamp now drops whole instances (see indirect.metal).
pub const DRAW_INPUTS_PER_RECORD: u32 = 1 << 20;
/// The clamp's object/mesh group budget per indirect mesh draw record and
/// per rectangle segment. It was [`GROUPS_PER_RECORD`] (32): the title's
/// GPU-driven mesh draws ask for 34-81 meshlet groups (shadow casters in
/// framepkg-f000941-32) and its tile rectangles for 3,600 instances (80x45
/// tiles of 32 pixels at 2560x1440), cut to 32 groups / 32 tiles.
pub const MESH_GROUPS_PER_RECORD: u32 = 4096;
/// Draws a bounded rectangle record is cut into, each of at most the group
/// budget (`record_budget().0` object groups): with 32 groups of 255
/// vertices, 16 draws cover 130,560 vertices (43,520 rectangles, a 4K
/// frame of 16x16 tiles). Before, a record was cut to its first 510 vertices
/// (the input budget): tiled lighting and post passes drew only their first
/// tiles, the regular blue blocks of the window. The rest past the segments
/// is still clamped and counted.
pub const RECT_SEGMENTS: u32 = 16;

/// Work groups a bounded dispatch record that is not cut in segments keeps
/// with `VICTORY_METAL_INDIRECT_UNCUT=on`: what a record cut in segments
/// keeps in all ([`DispatchSegments::DEFAULT`], 16 x 8,192). Only programs
/// that read the x group id alone have a group base and are cut; the
/// others (and records of more than one row) kept [`GROUPS_PER_RECORD`]
/// (32) groups. In the title these are the ray-miss and resolve programs
/// (`CS_RayMiss`, `CS_ScreenProbe_RayMiss`, `CS_ResolveScreenSpace`,
/// `CS_DummyResolve`; they read y too) and the particle light atlases
/// (`ptfx_CS_lightAtlas_*`): framepkg-f001115-32 asks `CS_RayMiss` for 940
/// groups and `CS_ScreenProbe_RayMiss` for 3,705 (one row each), and with
/// the structure builder off every ray misses, so all rays but the first
/// 32 groups' got no sky radiance (CHAR-1). The kernel still drops any
/// record over the ABI's 2^20 groups and 65,535 an axis, and the fuse
/// bounds the time.
pub const UNCUT_GROUPS_PER_RECORD: u32 = 16 * 8192;

/// How a bounded dispatch record of a program that adds a group base to its
/// group id (`victory_shader::emit::USER_GROUP_BASE`, one-dimensional
/// programs) is cut: `segments` dispatches of at most `groups` groups in x,
/// the n-th starting at group n * `groups` (the caller sets the base of
/// each). The title's final gather of indirect light asks for 115,200
/// groups in one dispatch: clamped to the group budget it drew a sliver,
/// and no host dispatch takes over 65,535 in an axis anyway.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DispatchSegments {
    pub segments: u32,
    pub groups: u32,
}

impl DispatchSegments {
    /// 16 x 8,192 groups (131,072 in all).
    pub const DEFAULT: Self = Self { segments: 16, groups: 8192 };
}

/// The per-record budget the clamp applies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecordBudget {
    /// Work groups of a dispatch record that is not cut in segments.
    pub groups: u32,
    /// Work groups of a dispatch record that is not cut in segments
    /// (the program has no group base, or the record has more than one
    /// row); the kernel takes the larger of this and [`Self::groups`].
    pub uncut: u32,
    /// Object/mesh groups of a mesh draw record or a rectangle segment.
    pub mesh_groups: u32,
    /// Vertex inputs (count x instances) of a draw record.
    pub inputs: u32,
}

impl RecordBudget {
    pub const DEFAULT: Self = Self { groups: GROUPS_PER_RECORD, uncut: GROUPS_PER_RECORD, mesh_groups: MESH_GROUPS_PER_RECORD, inputs: DRAW_INPUTS_PER_RECORD };

    /// `DEFAULT` unless `VICTORY_METAL_INDIRECT_GROUPS` /
    /// `_MESH_GROUPS` / `_INPUTS` give other values: at least 1 and at most
    /// the ABI bounds the kernel applies anyway (2^20 groups, 65,535 mesh
    /// groups, 2^26 inputs). The clamp stays on either way.
    ///
    /// `VICTORY_METAL_INDIRECT_UNCUT`: the budget of dispatch records not
    /// cut in segments. Unset, `0` or `off`: the dispatch budget
    /// (`groups`), as before; `on` or `1`: [`UNCUT_GROUPS_PER_RECORD`]; a
    /// larger number: that many (at most 2^20). Never below `groups`.
    pub fn parse(get: impl Fn(&str) -> Option<String>) -> Self {
        let var = |name: &str, default: u32, max: u32| {
            get(name).and_then(|v| v.trim().parse::<u32>().ok()).map_or(default, |v| v.clamp(1, max))
        };
        let groups = var("VICTORY_METAL_INDIRECT_GROUPS", GROUPS_PER_RECORD, 1 << 20);
        let uncut = match get("VICTORY_METAL_INDIRECT_UNCUT").as_deref().map(str::trim) {
            None | Some("" | "0" | "off") => groups,
            Some("on" | "1") => UNCUT_GROUPS_PER_RECORD,
            Some(v) => v.parse::<u32>().map_or(groups, |v| v.min(1 << 20)),
        }
        .max(groups);
        Self {
            groups,
            uncut,
            mesh_groups: var("VICTORY_METAL_INDIRECT_MESH_GROUPS", MESH_GROUPS_PER_RECORD, 65_535),
            inputs: var("VICTORY_METAL_INDIRECT_INPUTS", DRAW_INPUTS_PER_RECORD, 1 << 26),
        }
    }
}

/// The per-record budget the clamp applies ([`RecordBudget::parse`] of the
/// environment, read once). The fuse bounds the measured GPU time.
///
/// At 32 groups every indirect dispatch and rectangle draw of the 3D frames
/// was cut short (~15,000 clamp lines a run from frame ~1040): tiles of
/// the lighting and post passes left undrawn, the blue blocks of the window.
/// Dispatches and rectangles were then cut in segments; mesh draws, tile
/// rectangles of many instances and draws (512 inputs) stayed cut short
/// until the separate mesh and input budgets (LIGHT-C, 2026-11-29).
pub fn record_budget() -> RecordBudget {
    static BUDGET: std::sync::OnceLock<RecordBudget> = std::sync::OnceLock::new();
    *BUDGET.get_or_init(|| RecordBudget::parse(|k| std::env::var(k).ok()))
}

pub struct ClampCounter(Buffer, *mut u8);

impl ClampCounter {
    pub fn new(device: &Device) -> Result<Self> {
        let (b, ptr) = device.shared_buffer_mapped(&0u32.to_ne_bytes())?;
        Ok(Self(b, ptr))
    }

    /// # Safety
    /// All commands using this counter must have completed before reading.
    pub unsafe fn completed_count(&self) -> u32 {
        unsafe { self.1.cast::<u32>().read_volatile() }
    }
}

pub struct IndirectTrace {
    buffer: Buffer,
    ptr: *mut u8,
    count: u32,
}

pub struct IndirectTraceRecord {
    pub raw_count: u32,
    pub active: bool,
    pub before: [u32; 5],
    pub after: [u32; 5],
}

impl IndirectTrace {
    /// # Safety
    /// The command buffer that wrote this trace must have completed successfully.
    pub unsafe fn completed_records(&self) -> impl Iterator<Item = IndirectTraceRecord> + '_ {
        let bytes = unsafe { std::slice::from_raw_parts(self.ptr, self.count as usize * TRACE_BYTES) };
        bytes.as_chunks::<TRACE_BYTES>().0.iter().map(|bytes| {
            let word = |i: usize| u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap());
            IndirectTraceRecord {
                raw_count: word(0),
                active: word(1) != 0,
                before: std::array::from_fn(|i| word(i + 2)),
                after: std::array::from_fn(|i| word(i + 7)),
            }
        })
    }
}

#[derive(Clone, Copy, Debug)]
pub enum IndirectKind {
    Draw,
    /// Capacity of the logical index view in elements, excluding window padding.
    /// Metal index types are 0 for u16 and 1 for u32.
    DrawIndexed {
        index_capacity: u32,
        index_type: u8,
    },
    Dispatch,
    DrawMesh,
    TitleMesh1D,
    /// Non-indexed three-vertex rectangles expanded by MSC's object/mesh pair.
    Rectangles(crate::msc::GeometryConfig),
}

pub struct IndirectSource<'a> {
    pub kind: IndirectKind,
    /// Bounded dispatches only: cut in segments (see [`DispatchSegments`]).
    pub dispatch_segments: Option<DispatchSegments>,
    pub records: (&'a Buffer, u64),
    pub stride: u32,
    pub max_count: u32,
    pub count: Option<(&'a Buffer, u64)>,
}

/// The translate kernel, the budget it clamps to (None: [`record_budget`]),
/// and the stop word it reads (`crate::stop`): once raised, every record
/// it translates is empty.
pub struct IndirectTranslator(ComputePipeline, Option<RecordBudget>, &'static StopWord);

impl IndirectTranslator {
    pub fn new(device: &Device) -> Result<Self> {
        Ok(Self(
            device.compute_pipeline_msl(SOURCE, "translate_indirect")?,
            None,
            StopWord::global(device)?,
        ))
    }

    /// The same, clamping to `budget` instead of [`record_budget`] (tests, and
    /// the structure builder's own budget, `VICTORY_RT_INDIRECT_GROUPS`).
    pub fn with_budget(device: &Device, budget: RecordBudget) -> Result<Self> {
        Ok(Self(device.compute_pipeline_msl(SOURCE, "translate_indirect")?, Some(budget), StopWord::global(device)?))
    }

    /// The same translator reading `stop` instead of the process's word
    /// (tests that raise a word must not stop the others).
    pub fn with_stop(self, stop: &'static StopWord) -> Self {
        Self(self.0, self.1, stop)
    }

    /// Encodes the translation immediately before the consuming encoder.
    /// A GPU producer of records/count must precede this pass. The encoder
    /// boundary orders tracked buffers; GPU-address loads/stores also need
    /// the caller's usual resource declarations and synchronization.
    ///
    /// This handles the argument ABI, not the title's list-wide work budget
    /// or the special dispatch splitting that rewrites a root constant.
    pub fn encode(
        &self,
        device: &Device,
        command: &CommandBuffer,
        source: &IndirectSource<'_>,
    ) -> Result<Option<IndirectBatch>> {
        self.encode_impl(device, command, source, None, false, 0)
    }

    pub fn encode_bounded(&self, device: &Device, command: &CommandBuffer, source: &IndirectSource<'_>, counter: &ClampCounter) -> Result<Option<IndirectBatch>> {
        self.encode_bounded_with_trace(device, command, source, counter, false)
    }

    pub fn encode_bounded_with_trace(&self, device: &Device, command: &CommandBuffer, source: &IndirectSource<'_>, counter: &ClampCounter, trace: bool) -> Result<Option<IndirectBatch>> {
        if source.max_count > RECORD_LIMIT {
            return Err(Error("indirect record budget exceeded".into()));
        }
        self.encode_impl(device, command, source, Some(counter), trace, 0)
    }

    /// One part of a list of more than [`RECORD_LIMIT`] records: `source`
    /// names the records from record `first` of the list on (at most
    /// [`RECORD_LIMIT`] of them), its count (if any) is the whole list's.
    /// Each part is bounded and clamped like [`Self::encode_bounded`].
    pub fn encode_bounded_part(&self, device: &Device, command: &CommandBuffer, source: &IndirectSource<'_>, counter: &ClampCounter, first: u32) -> Result<Option<IndirectBatch>> {
        if source.max_count > RECORD_LIMIT {
            return Err(Error("indirect record budget exceeded".into()));
        }
        self.encode_impl(device, command, source, Some(counter), false, first)
    }

    fn encode_impl(&self, device: &Device, command: &CommandBuffer, source: &IndirectSource<'_>, counter: Option<&ClampCounter>, trace: bool, first: u32) -> Result<Option<IndirectBatch>> {
        if source.max_count == 0 {
            return Ok(None);
        }
        let (kind, words, index_limit) = match source.kind {
            IndirectKind::Draw => (0, 4, 0),
            IndirectKind::DrawIndexed {
                index_capacity,
                index_type: 0..=1,
            } => (1, 5, index_capacity),
            IndirectKind::DrawIndexed { .. } => {
                return Err(Error("invalid indirect index type".into()));
            }
            IndirectKind::Dispatch => (2, 3, 0),
            IndirectKind::DrawMesh => (10, 3, 0),
            IndirectKind::TitleMesh1D => (12, 3, 0),
            IndirectKind::Rectangles(_) => (11, 4, 0),
        };
        let stride = u64::from(source.stride);
        let (records, records_offset) = source.records;
        let records_bytes = u64::from(source.max_count - 1) * stride + words * 4;
        if stride < words * 4
            || stride % 4 != 0
            || !valid_window(records, records_offset, records_bytes)
        {
            return Err(Error("invalid indirect argument window or stride".into()));
        }
        let (count, count_offset) = source.count.unwrap_or((records, 0));
        if source.count.is_some() && !valid_window(count, count_offset, 4) {
            return Err(Error("invalid indirect count window".into()));
        }
        // Output records per source record (see `RECT_SEGMENTS`).
        let (segments, segment_groups) = match (source.kind, source.dispatch_segments) {
            (IndirectKind::Rectangles(_), _) if counter.is_some() => (RECT_SEGMENTS, 0),
            (IndirectKind::Dispatch, Some(d)) if counter.is_some() && d.segments > 1 => (d.segments, d.groups.clamp(1, 65_535)),
            _ => (1, 0),
        };
        let outputs = u64::from(source.max_count) * u64::from(segments);
        let rect = if let IndirectKind::Rectangles(cfg) = source.kind {
            Some((cfg.object_vertex_stride().ok_or_else(|| Error("invalid MSC geometry stride".into()))?, cfg.max_input_primitives))
        } else { None };
        // `Options` in indirect.metal, field by field (15 words, 60 bytes).
        let budget = self.1.unwrap_or_else(record_budget);
        let values: [u32; OPTION_WORDS] = [
            kind,
            source.stride / 4,
            source.max_count,
            u32::from(source.count.is_some()),
            index_limit,
            rect.map_or(0, |r| r.0),
            rect.map_or(0, |r| r.1),
            if counter.is_some() { budget.groups } else { 0 },
            budget.inputs,
            u32::from(trace),
            segments,
            segment_groups,
            first,
            budget.mesh_groups,
            budget.uncut.max(budget.groups),
        ];
        let mut options = [0; OPTION_WORDS * 4];
        for (dst, value) in options.as_chunks_mut::<4>().0.iter_mut().zip(values) {
            dst.copy_from_slice(&value.to_le_bytes());
        }
        let output = device.private_buffer(outputs * RECORD_BYTES)?;
        let draw_params = (kind <= 1 || rect.is_some())
            .then(|| device.private_buffer(outputs * if rect.is_some() { 48 } else { DRAW_PARAMS_BYTES }))
            .transpose()?;
        let trace = if trace {
            let (buffer, ptr) = device.shared_buffer_mapped(&vec![0; source.max_count as usize * TRACE_BYTES])?;
            Some(IndirectTrace { buffer, ptr, count: source.max_count })
        } else { None };
        command.compute(&[
            Compute::Pipeline {
                pipeline: &self.0,
                threads_per_group: [THREADS, 1, 1],
            },
            Compute::Buffer {
                buffer: records,
                offset: records_offset,
                index: 0,
            },
            Compute::Buffer {
                buffer: count,
                offset: count_offset,
                index: 1,
            },
            Compute::Buffer {
                buffer: &output,
                offset: 0,
                index: 2,
            },
            Compute::Bytes {
                bytes: &options,
                index: 3,
            },
            Compute::Buffer {
                // The kernel does not access this slot for dispatch or mesh.
                buffer: draw_params.as_ref().unwrap_or(&output),
                offset: 0,
                index: 4,
            },
            Compute::Buffer { buffer: counter.map_or(&output, |c| &c.0), offset: 0, index: 5 },
            Compute::Buffer { buffer: trace.as_ref().map_or(&output, |t| &t.buffer), offset: 0, index: 6 },
            Compute::Buffer { buffer: self.2.buffer(), offset: 0, index: 7 },
            Compute::Dispatch {
                groups: [outputs.div_ceil(THREADS), 1, 1],
            },
        ])?;
        Ok(Some(IndirectBatch {
            output,
            draw_params,
            kind: source.kind,
            count: source.max_count * segments,
            trace,
        }))
    }
}

/// Words of the translate kernel's `Options` (indirect.metal).
const OPTION_WORDS: usize = 15;

#[cfg(test)]
mod tests;

fn valid_window(buffer: &Buffer, offset: u64, bytes: u64) -> bool {
    offset.is_multiple_of(4)
        && offset
            .checked_add(bytes)
            .is_some_and(|end| end <= buffer.len)
}

/// Scratch arguments. Retain this while building and encoding the consumers.
pub struct IndirectBatch {
    output: Buffer,
    draw_params: Option<Buffer>,
    kind: IndirectKind,
    count: u32,
    trace: Option<IndirectTrace>,
}

impl IndirectBatch {
    pub fn take_trace(&mut self) -> Option<IndirectTrace> {
        self.trace.take()
    }
    /// The GPU writes exactly this many records, including inactive records
    /// (`RECT_SEGMENTS` per bounded rectangle record).
    pub fn record_count(&self) -> u32 {
        self.count
    }

    /// Use after the translation encoder; bounds are checked against max_count.
    pub fn record(&self, index: u32) -> Option<IndirectRecord<'_>> {
        (index < self.count).then(|| IndirectRecord {
            buffer: &self.output,
            offset: u64::from(index) * RECORD_BYTES,
            draw_params: self
                .draw_params
                .as_ref()
                .map(|buffer| (buffer, u64::from(index) * if matches!(self.kind, IndirectKind::Rectangles(_)) {48} else {DRAW_PARAMS_BYTES})),
            kind: self.kind,
        })
    }
}

pub struct IndirectRecord<'a> {
    pub buffer: &'a Buffer,
    pub offset: u64,
    draw_params: Option<(&'a Buffer, u64)>,
    kind: IndirectKind,
}

impl<'a> IndirectRecord<'a> {
    pub fn rectangle_bindings(&self) -> Option<[Render<'a>; 4]> {
        let IndirectKind::Rectangles(_) = self.kind else { return None };
        let (b, at) = self.draw_params?;
        Some([
            Render::ObjectBuffer { buffer: b, offset: at, index: DRAW_ARGUMENTS_BIND_POINT },
            Render::MeshBuffer { buffer: b, offset: at, index: DRAW_ARGUMENTS_BIND_POINT },
            Render::ObjectBuffer { buffer: b, offset: at + 24, index: DRAW_UNIFORMS_BIND_POINT },
            Render::MeshBuffer { buffer: b, offset: at + 24, index: DRAW_UNIFORMS_BIND_POINT },
        ])
    }
    /// Apply these just before this record's draw. Real mesh and compute
    /// functions do not use the vertex draw-parameter ABI.
    pub fn msc_vertex_bindings(&self) -> Option<[Render<'a>; 2]> {
        let (buffer, offset) = self.draw_params?;
        let mode = match self.kind {
            IndirectKind::Draw => &[0, 0],
            IndirectKind::DrawIndexed { index_type: 0, .. } => &[1, 0],
            IndirectKind::DrawIndexed { index_type: 1, .. } => &[2, 0],
            _ => return None,
        };
        Some([
            Render::VertexBuffer {
                buffer,
                offset,
                index: DRAW_ARGUMENTS_BIND_POINT,
            },
            Render::VertexBytes {
                bytes: mode,
                index: DRAW_UNIFORMS_BIND_POINT,
            },
        ])
    }
}
