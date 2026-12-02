//! Replaying a frame package (F3): title memory put back at its own
//! addresses (no remapping: the memory directory and every title pointer
//! inside buffers need them), heaps and pipelines rebuilt, then each run
//! through [`MetalBackend::run`] in order; the pages the GPU wrote are
//! compared with the package's reference.

use std::collections::HashMap;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use victory_metal::Buffer;
use victory_metal::ir::{DescriptorEntry, ResourceType, TopLevel};
use victory_metal::msc::{RootParam, StaticSampler};

use super::{
    get_params, get_runs, get_samplers, resolve_entry, resolve_top, PAGE, POp, PCompute, Reader, Ref, Resolver, TEntry,
    MEMORY_RECORD, SPECIAL_DIAG, SPECIAL_WAVE_SCRATCH,
};
use super::draw::{self, GraphicsDef, PAttachment, PDraw, PDrawKind, TexDef, VIEW_COMPANION, VIEW_SELF, VIEW_TARGET};
use crate::backend::metal::{self as metal, MetalBackend, MetalCmd, MetalCompute, MetalDispatchIndirect, MetalOp};
use crate::backend::metal_draw::{Attachment, DrawKind, MetalClear, MetalDraw, MetalGraphics, MetalResolve, MetalTexCopy, StageBind, Targets, VertexFetch};
use crate::backend::metal_texture::MetalTexture;
use victory_metal::texture::Texture;

/// One stored texture version (`textures.idx`, `reference/textures.idx`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct TexRecord {
    pub(crate) id: u32,
    pub(crate) epoch: u32,
    pub(crate) offset: u64,
    pub(crate) len: u64,
}

fn tex_records(b: &[u8], name: &str) -> Result<Vec<TexRecord>, String> {
    if !b.len().is_multiple_of(draw::TEXTURE_RECORD) {
        return Err(format!("{name}: not a whole number of records"));
    }
    let mut r = Reader::new(b);
    let mut out = Vec::new();
    while !r.done() {
        let (Some(id), Some(epoch), Some(offset), Some(len)) = (r.u32(), r.u32(), r.u64(), r.u64()) else {
            return Err(format!("{name}: truncated"));
        };
        out.push(TexRecord { id, epoch, offset, len });
    }
    Ok(out)
}

/// One stored page (`memory.idx`, `reference/memory.idx`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct MemRecord {
    pub(crate) va: u64,
    pub(crate) len: u32,
    /// The run before which the content applies (`u32::MAX`: reference).
    pub(crate) epoch: u32,
    pub(crate) offset: u64,
}

pub(crate) enum DefSource {
    Dxil { dxil: Vec<u8>, params: Vec<RootParam>, samplers: Vec<StaticSampler>, vmsc: Option<Vec<u8>> },
    Msl { source: String, function: String },
}

pub(crate) struct PipelineDef {
    pub(crate) id: u32,
    pub(crate) name: String,
    pub(crate) threadgroup: [u64; 3],
    pub(crate) layout: Vec<u8>,
    pub(crate) template: Vec<u8>,
    pub(crate) source: Option<DefSource>,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct HeapDef {
    pub(crate) id: u32,
    pub(crate) count: u32,
    pub(crate) capacity: u32,
    pub(crate) samplers: bool,
}

pub(crate) enum HeapUpdate {
    Entries { id: u32, run: u32, entries: Vec<(u32, TEntry)> },
    Strides { id: u32, run: u32, words: Vec<(u32, u32)> },
}

/// A frame package read back.
pub(crate) struct Package {
    pub(crate) dir: PathBuf,
    pub(crate) pipelines: Vec<PipelineDef>,
    pub(crate) runs: Vec<(u32, Vec<POp>)>,
    pub(crate) memory: Vec<MemRecord>,
    pub(crate) reference: Vec<MemRecord>,
    pub(crate) heaps: Vec<HeapDef>,
    pub(crate) updates: Vec<HeapUpdate>,
    pub(crate) samplers: HashMap<u32, [u32; 13]>,
    pub(crate) typed: HashMap<u32, (u64, u64, u32)>,
    pub(crate) textures: HashMap<u32, (u64, [u32; 10], bool)>,
    pub(crate) graphics: Vec<GraphicsDef>,
    pub(crate) texture_defs: Vec<TexDef>,
    pub(crate) texture_versions: Vec<TexRecord>,
    pub(crate) texture_reference: Vec<TexRecord>,
}

fn read(dir: &Path, name: &str) -> Result<Vec<u8>, String> {
    crate::read_file(&dir.join(name)).map_err(|e| format!("{name}: {e}"))
}

fn records(b: &[u8], name: &str) -> Result<Vec<MemRecord>, String> {
    if !b.len().is_multiple_of(MEMORY_RECORD) {
        return Err(format!("{name}: {} bytes is not a whole number of records", b.len()));
    }
    let mut r = Reader::new(b);
    let mut out = Vec::with_capacity(b.len() / MEMORY_RECORD);
    while !r.done() {
        let (va, len, epoch, offset, flags) = (r.u64(), r.u32(), r.u32(), r.u64(), r.u32());
        let (Some(va), Some(len), Some(epoch), Some(offset), Some(flags)) = (va, len, epoch, offset, flags) else {
            return Err(format!("{name}: truncated"));
        };
        if flags != 0 {
            return Err(format!("{name}: flags {flags:#x} (compressed pages) are not read by this build"));
        }
        out.push(MemRecord { va, len, epoch, offset });
    }
    Ok(out)
}

impl Package {
    pub(crate) fn open(dir: &Path) -> Result<Self, String> {
        let runs = get_runs(&read(dir, "ops.bin")?)?;
        let memory = records(&read(dir, "memory.idx")?, "memory.idx")?;
        let reference = records(&read(dir, "reference/memory.idx")?, "reference/memory.idx")?;

        let b = read(dir, "pipelines.bin")?;
        let mut r = Reader::new(&b);
        if r.bytes(8) != Some(b"VPKPIP01".as_slice()) {
            return Err("pipelines.bin: bad magic".into());
        }
        let bad = || "pipelines.bin: truncated".to_string();
        let n = r.u32().ok_or_else(bad)?;
        let mut pipelines = Vec::new();
        for _ in 0..n {
            let id = r.u32().ok_or_else(bad)?;
            let name = r.text().ok_or_else(bad)?;
            let threadgroup = [r.u64().ok_or_else(bad)?, r.u64().ok_or_else(bad)?, r.u64().ok_or_else(bad)?];
            let layout = r.blob().ok_or_else(bad)?.to_vec();
            let template = r.blob().ok_or_else(bad)?.to_vec();
            let source = match r.u8().ok_or_else(bad)? {
                0 => None,
                1 => {
                    let file = r.text().ok_or_else(bad)?;
                    let params = get_params(&mut r).ok_or_else(bad)?;
                    let samplers = get_samplers(&mut r).ok_or_else(bad)?;
                    let vmsc = r.text().ok_or_else(bad)?;
                    let dxil = read(dir, &format!("shaders/{file}"))?;
                    let vmsc = if vmsc.is_empty() { None } else { read(dir, &format!("shaders/{vmsc}")).ok() };
                    Some(DefSource::Dxil { dxil, params, samplers, vmsc })
                }
                2 => Some(DefSource::Msl { source: r.text().ok_or_else(bad)?, function: r.text().ok_or_else(bad)? }),
                k => return Err(format!("pipelines.bin: source kind {k}")),
            };
            pipelines.push(PipelineDef { id, name, threadgroup, layout, template, source });
        }

        let b = read(dir, "heaps.bin")?;
        let mut r = Reader::new(&b);
        if r.bytes(8) != Some(b"VPKHEP01".as_slice()) {
            return Err("heaps.bin: bad magic".into());
        }
        let bad = || "heaps.bin: truncated".to_string();
        let (mut heaps, mut updates) = (Vec::new(), Vec::new());
        while !r.done() {
            match r.u8().ok_or_else(bad)? {
                1 => heaps.push(HeapDef {
                    id: r.u32().ok_or_else(bad)?,
                    count: r.u32().ok_or_else(bad)?,
                    capacity: r.u32().ok_or_else(bad)?,
                    samplers: r.u8().ok_or_else(bad)? != 0,
                }),
                2 => {
                    let (id, run, n) = (r.u32().ok_or_else(bad)?, r.u32().ok_or_else(bad)?, r.u32().ok_or_else(bad)?);
                    let mut entries = Vec::with_capacity(n as usize);
                    for _ in 0..n {
                        entries.push((r.u32().ok_or_else(bad)?, TEntry::get(&mut r).ok_or_else(bad)?));
                    }
                    updates.push(HeapUpdate::Entries { id, run, entries });
                }
                3 => {
                    let (id, run, n) = (r.u32().ok_or_else(bad)?, r.u32().ok_or_else(bad)?, r.u32().ok_or_else(bad)?);
                    let mut words = Vec::with_capacity(n as usize);
                    for _ in 0..n {
                        words.push((r.u32().ok_or_else(bad)?, r.u32().ok_or_else(bad)?));
                    }
                    updates.push(HeapUpdate::Strides { id, run, words });
                }
                t => return Err(format!("heaps.bin: record {t}")),
            }
        }

        let b = read(dir, "resources.bin")?;
        let mut r = Reader::new(&b);
        if r.bytes(8) != Some(b"VPKRES01".as_slice()) {
            return Err("resources.bin: bad magic".into());
        }
        let bad = || "resources.bin: truncated".to_string();
        let (mut samplers, mut typed, mut textures) = (HashMap::new(), HashMap::new(), HashMap::new());
        while !r.done() {
            let tag = r.u8().ok_or_else(bad)?;
            let id = r.u32().ok_or_else(bad)?;
            match tag {
                1 => {
                    let mut w = [0u32; 13];
                    for x in &mut w {
                        *x = r.u32().ok_or_else(bad)?;
                    }
                    samplers.insert(id, w);
                }
                2 => {
                    typed.insert(id, (r.u64().ok_or_else(bad)?, r.u64().ok_or_else(bad)?, r.u32().ok_or_else(bad)?));
                }
                3 => {
                    let resource = r.u64().ok_or_else(bad)?;
                    let mut w = [0u32; 10];
                    for x in &mut w {
                        *x = r.u32().ok_or_else(bad)?;
                    }
                    textures.insert(id, (resource, w, r.u8().ok_or_else(bad)? != 0));
                }
                t => return Err(format!("resources.bin: record {t}")),
            }
        }
        // F4 files (a compute-only package of F3 has none).
        let mut graphics = Vec::new();
        if let Ok(b) = crate::read_file(&dir.join("graphics.bin")) {
            let mut r = Reader::new(&b);
            let version = match r.bytes(8) {
                Some(b"VPKGFX01") => 1,
                Some(m) if m == draw::GRAPHICS_MAGIC.as_slice() => 2,
                _ => return Err("graphics.bin: bad magic".into()),
            };
            let n = r.u32().ok_or("graphics.bin: truncated")?;
            for _ in 0..n {
                graphics.push(draw::get_graphics(&mut r, version).ok_or("graphics.bin: truncated")?);
            }
        }
        let mut texture_defs = Vec::new();
        if let Ok(b) = crate::read_file(&dir.join("textures.defs")) {
            let mut r = Reader::new(&b);
            if r.bytes(8) != Some(draw::TEXTURES_MAGIC.as_slice()) {
                return Err("textures.defs: bad magic".into());
            }
            while !r.done() {
                texture_defs.push(TexDef::get(&mut r).ok_or("textures.defs: truncated")?);
            }
        }
        let texture_versions = crate::read_file(&dir.join("textures.idx")).map_or(Ok(Vec::new()), |b| tex_records(&b, "textures.idx"))?;
        let texture_reference =
            crate::read_file(&dir.join("reference").join("textures.idx")).map_or(Ok(Vec::new()), |b| tex_records(&b, "reference/textures.idx"))?;
        Ok(Self {
            dir: dir.to_path_buf(),
            pipelines,
            runs,
            memory,
            reference,
            heaps,
            updates,
            samplers,
            typed,
            textures,
            graphics,
            texture_defs,
            texture_versions,
            texture_reference,
        })
    }

    /// The page-aligned ranges a replay needs at their own addresses
    /// (every stored page, merged where they touch).
    pub(crate) fn ranges(&self) -> Vec<(u64, u64)> {
        let mut pages: Vec<u64> = self.memory.iter().chain(&self.reference).map(|m| m.va & !(PAGE - 1)).collect();
        pages.sort_unstable();
        pages.dedup();
        let mut out: Vec<(u64, u64)> = Vec::new();
        for p in pages {
            match out.last_mut() {
                Some((s, n)) if *s + *n == p => *n += PAGE,
                _ => out.push((p, PAGE)),
            }
        }
        out
    }

    fn page_bytes(&self, file: &mut std::fs::File, m: &MemRecord) -> Result<Vec<u8>, String> {
        let mut bytes = vec![0u8; m.len as usize];
        file.seek(SeekFrom::Start(m.offset)).and_then(|_| file.read_exact(&mut bytes)).map_err(|e| format!("page {:#x}: {e}", m.va))?;
        Ok(bytes)
    }
}

/// What is already in this process where the package's memory must go:
/// (start, bytes, what) per occupied region.
pub(crate) fn conflicts(ranges: &[(u64, u64)]) -> Vec<(u64, u64, String)> {
    use windows_sys::Win32::System::Memory::{MEM_FREE, MEMORY_BASIC_INFORMATION, VirtualQuery};
    let mut out = Vec::new();
    for &(start, len) in ranges {
        let mut at = start;
        while at < start + len {
            // SAFETY: plain data filled in by the query.
            let mut m: MEMORY_BASIC_INFORMATION = unsafe { core::mem::zeroed() };
            // SAFETY: a valid out pointer of the right size.
            if unsafe { VirtualQuery(at as *const core::ffi::c_void, &mut m, size_of_val(&m)) } == 0 {
                out.push((at, start + len - at, "not queryable (outside the user address space?)".into()));
                break;
            }
            let end = (m.BaseAddress as u64 + m.RegionSize as u64).min(start + len);
            if m.State != MEM_FREE {
                out.push((at, end - at, format!("state {:#x} type {:#x} protect {:#x} (allocation at {:#x})", m.State, m.Type, m.Protect, m.AllocationBase as u64)));
            }
            at = end;
        }
    }
    out
}

/// Reserves and commits the package's ranges at their own addresses. Fails,
/// naming every conflicting region, if any of them is taken: nothing is
/// remapped. The memory stays for the life of the process.
pub(crate) fn place(pkg: &Package) -> Result<Vec<(u64, u64)>, String> {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
    let ranges = pkg.ranges();
    let taken = conflicts(&ranges);
    if !taken.is_empty() {
        let list: Vec<String> = taken.iter().map(|(s, n, what)| format!("[{s:#x}, {:#x}) {what}", s + n)).collect();
        return Err(format!("{} title ranges are taken in this process:\n{}", taken.len(), list.join("\n")));
    }
    for &(start, len) in &ranges {
        // SAFETY: the range is free (checked above); a fixed allocation there.
        let p = unsafe { VirtualAlloc(start as *const core::ffi::c_void, len as usize, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        if p as u64 != start {
            return Err(format!("VirtualAlloc({start:#x}, {len:#x}) gave {:#x}", p as u64));
        }
    }
    Ok(ranges)
}

/// Writes the pages of `epoch` into place.
fn write_epoch(pkg: &Package, file: &mut std::fs::File, epoch: u32) -> Result<usize, String> {
    let mut n = 0;
    for m in pkg.memory.iter().filter(|m| m.epoch == epoch) {
        let bytes = pkg.page_bytes(file, m)?;
        // SAFETY: placed by `place` (every stored page is in its ranges).
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), m.va as *mut u8, bytes.len()) };
        n += 1;
    }
    Ok(n)
}

#[derive(Clone, Debug, Default)]
pub(crate) struct Options {
    /// Only runs `a..b` go to the GPU (memory and heaps still follow every run).
    pub(crate) runs: Option<(u32, u32)>,
    /// F7: stop, step and watch ([`super::inspect`]).
    pub(crate) inspect: super::inspect::Inspect,
    /// Pipelines translated again ([`Retranslate`]).
    pub(crate) retranslate: Retranslate,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct Report {
    pub(crate) runs: u32,
    pub(crate) ops_run: u64,
    pub(crate) pipelines_built: u32,
    pub(crate) pipeline_errors: Vec<String>,
    pub(crate) layout_mismatches: u32,
    pub(crate) skipped_unsupported: u64,
    pub(crate) skipped_no_pipeline: u64,
    pub(crate) skipped_memory_directory: u64,
    pub(crate) skipped_unmapped: u64,
    pub(crate) zeroed_unknown: u64,
    pub(crate) zeroed_texture: u64,
    pub(crate) unmapped_title: u64,
    pub(crate) heap_capacity_mismatches: u32,
    pub(crate) pages_written: u64,
    pub(crate) failed_run: Option<u32>,
    /// The op (package numbering) the replay stopped after (`Inspect::stop_after`).
    pub(crate) stopped_after: Option<u64>,
    pub(crate) graphics_built: u32,
    pub(crate) graphics_errors: Vec<String>,
    pub(crate) textures_made: u32,
    pub(crate) texture_errors: Vec<String>,
    pub(crate) texture_uploads: u64,
    /// Texture references that could not be had (draw-side ops skipped).
    pub(crate) skipped_texture: u64,
    /// Heap texture views whose texture the package does not hold (the heap
    /// filter left them out: no op of the frame resolved them); zeroed.
    pub(crate) heap_views_without_texture: u64,
    /// Title references outside the package's memory (heap entries the
    /// filter left out, mostly); zeroed.
    pub(crate) unplaced_title: u64,
    /// `VICTORY_FRAMEPKG_TIMING`: GPU time by pipeline (or run).
    pub(crate) gpu_times: super::inspect::GpuTimes,
    /// `VICTORY_FRAMEPKG_RETRANSLATE`: pipelines made anew from the
    /// console container with this build's translator.
    pub(crate) retranslated: Vec<String>,
}

/// `VICTORY_FRAMEPKG_RETRANSLATE=<console hash>,..`: those compute
/// pipelines (named `[compute <hash>]` in the package) are not made from the
/// translation the package holds but translated again, with this build's
/// translator and its switches (say `VICTORY_GROUP_BASE_2D=1`), from the
/// console container in `VICTORY_FRAMEPKG_SHADERS` (default the F85 shader
/// dump, `<hash>.compute.cdxil`). Their recorded top levels are carried over
/// location by location (same kind, space and slot; constants up to the
/// shorter size); words the new translation adds keep its template (0), and
/// an indirect dispatch's group base place is the new translation's. Off by
/// default.
#[derive(Clone, Debug, Default)]
pub(crate) struct Retranslate {
    pub(crate) hashes: Vec<String>,
    pub(crate) dir: PathBuf,
}

impl Retranslate {
    pub(crate) fn from_env() -> Self {
        let hashes = std::env::var("VICTORY_FRAMEPKG_RETRANSLATE")
            .unwrap_or_default()
            .split(',')
            .map(|h| h.trim().to_ascii_lowercase())
            .filter(|h| h.len() == 16 && h.bytes().all(|b| b.is_ascii_hexdigit()))
            .collect();
        let dir = std::env::var_os("VICTORY_FRAMEPKG_SHADERS")
            .filter(|v| !v.is_empty())
            .map_or_else(|| PathBuf::from(r"Z:\Users\aoody743\Documents\GTA VI\metal-backend\flash\F85\all-shaders"), PathBuf::from);
        Self { hashes, dir }
    }

    /// The console hash of a package pipeline name (`[compute <hash>]`), if listed.
    fn wants(&self, name: &str) -> Option<String> {
        let h = name.strip_prefix("[compute ")?.get(..16)?.to_ascii_lowercase();
        self.hashes.contains(&h).then_some(h)
    }
}

/// How a retranslated pipeline's top level takes the recorded one.
struct Remap {
    /// The recorded pipeline's template (its own address values).
    old_template: Vec<u8>,
    /// (old offset, new offset, bytes) per location both layouts have.
    moves: Vec<(u32, u32, u32)>,
    /// Where the new translation reads its first group's number.
    group_base_at: Option<usize>,
}

impl Remap {
    fn new(old: &TopLevel, old_template: &[u8], new: &TopLevel, group_base_at: Option<usize>) -> Self {
        let size = |t: &TopLevel, i: usize| -> u32 {
            let l = &t.layout[i];
            let end = t.layout.iter().map(|m| m.offset).filter(|&o| o > l.offset).min().unwrap_or(t.bytes.len() as u32);
            match l.kind {
                ResourceType::Constant => end.saturating_sub(l.offset),
                _ => 8u32.min(end.saturating_sub(l.offset)),
            }
        };
        let mut moves = Vec::new();
        for (j, n) in new.layout.iter().enumerate() {
            if let Some(i) = old.layout.iter().position(|o| o.kind == n.kind && o.space == n.space && o.slot == n.slot) {
                moves.push((old.layout[i].offset, n.offset, size(old, i).min(size(new, j))));
            }
        }
        Self { old_template: old_template.to_vec(), moves, group_base_at }
    }

    fn at(&self, old: u32) -> Option<u32> {
        self.moves.iter().find(|m| m.0 == old).map(|m| m.1)
    }

    /// The new top level from the recorded one (`old`, resolved against the
    /// old template); address slots the recording left to the pipeline
    /// itself (`template_refs`) keep the new template's values.
    fn top(&self, old: &[u8], new_template: &[u8], template_refs: &[u32]) -> Vec<u8> {
        let mut out = new_template.to_vec();
        for &(o, n, len) in &self.moves {
            if template_refs.contains(&o) {
                continue;
            }
            let (o, n, len) = (o as usize, n as usize, len as usize);
            if o + len <= old.len() && n + len <= out.len() {
                out[n..n + len].copy_from_slice(&old[o..o + len]);
            }
        }
        out
    }
}

/// Fake title-heap keys for the replayed heaps in `MetalBackend::heaps`.
const HEAP_KEY: usize = 0x7f9a_0000_0000;

struct Replayer<'a> {
    m: &'a MetalBackend,
    pkg: &'a Package,
    heaps: HashMap<u32, (Buffer, Option<Buffer>)>,
    textures: HashMap<u32, Arc<MetalTexture>>,
    nulls: HashMap<(u32, u32), Texture>,
    /// The package's memory ranges (`Package::ranges`): title references
    /// outside them name memory the package does not hold.
    placed: Vec<(u64, u64)>,
    report: Report,
    retranslate: Retranslate,
    /// Retranslated pipelines by package pipeline id.
    remaps: HashMap<u32, Remap>,
}

impl Replayer<'_> {
    fn placed(&self, va: u64) -> bool {
        let i = self.placed.partition_point(|r| r.0 <= va);
        i > 0 && va - self.placed[i - 1].0 < self.placed[i - 1].1
    }
}

impl Resolver for Replayer<'_> {
    fn address(&mut self, r: &Ref) -> u64 {
        match *r {
            Ref::Null | Ref::RingTable | Ref::Template => 0,
            Ref::Title { va, .. } if !self.placed(va) => {
                self.report.unplaced_title += 1;
                0
            }
            Ref::Title { va, len } => {
                let gpu = self.m.chunks().window(va, u64::from(len.max(1)));
                if gpu == 0 {
                    self.report.unmapped_title += 1;
                }
                gpu
            }
            Ref::Heap { id, offset } => self.heaps.get(&id).map_or(0, |(b, _)| b.gpu_address + offset),
            Ref::HeapStrides { id, offset } => self.heaps.get(&id).and_then(|(_, s)| s.as_ref()).map_or(0, |s| s.gpu_address + offset),
            Ref::Sampler { id } => self.pkg.samplers.get(&id).and_then(|w| self.m.sampler_entry(w)).map_or(0, |e| e.gpu_va),
            Ref::Typed { id } => self.typed(id).map_or(0, |e| e.texture_view_id),
            Ref::Special { kind: SPECIAL_WAVE_SCRATCH, offset } => self.m.wave_scratch_gpu() + offset,
            Ref::Special { kind: SPECIAL_DIAG, offset } => metal::diag::gpu(self.m) + offset,
            Ref::Texture { id } => {
                let before = self.report.heap_views_without_texture;
                match self.heap_view(id) {
                    Some(v) => v,
                    None => {
                        if self.report.heap_views_without_texture == before {
                            self.report.zeroed_texture += 1;
                        }
                        0
                    }
                }
            }
            Ref::Tex { .. } => self.texture(r).map_or(0, |t| t.gpu_resource_id()),
            Ref::Special { .. } | Ref::Unknown { .. } => {
                self.report.zeroed_unknown += 1;
                0
            }
        }
    }

    fn typed(&mut self, id: u32) -> Option<DescriptorEntry> {
        let &(va, bytes, format) = self.pkg.typed.get(&id)?;
        self.m.typed_entry(va, bytes, format)
    }
}

impl Replayer<'_> {
    /// The `gpuResourceID` of heap texture view `id`, made anew on the
    /// rebuilt texture (or a null texture's, for resource 0).
    fn heap_view(&mut self, id: u32) -> Option<u64> {
        let &(resource, words, unordered) = self.pkg.textures.get(&id)?;
        if resource == 0 {
            return self.null_view(words[0], words[1]);
        }
        // Only on a texture the package made: `texture_entry` would otherwise
        // make one from the title resource at that address (none here).
        if !matches!(self.m.textures.lock().unwrap_or_else(|e| e.into_inner()).get(&(resource as usize)), Some(Some(_))) {
            self.report.heap_views_without_texture += 1;
            return None;
        }
        let n = words.iter().rposition(|&w| w != u32::MAX).map_or(0, |i| i + 1);
        let words = (n > 0).then(|| &words[..n]);
        self.m.texture_entry(resource as crate::object::This, words, unordered).map(|e| e.texture_view_id)
    }

    /// A zeroed 1x1 texture of Metal type `type_` and format `pixel`, as the
    /// backend's null views are.
    fn null_view(&mut self, type_: u32, pixel: u32) -> Option<u64> {
        use victory_metal::sys::{WMTPixelFormat, WMTTextureType, WMTTextureUsage};
        if let Some(t) = self.nulls.get(&(type_, pixel)) {
            return Some(t.gpu_resource_id());
        }
        let cube = type_ == WMTTextureType::WMTTextureTypeCube.0 || type_ == WMTTextureType::WMTTextureTypeCubeArray.0;
        let t = self
            .m
            .device
            .new_texture(&victory_metal::texture::TextureDescriptor {
                pixel_format: WMTPixelFormat(pixel),
                type_: WMTTextureType(type_),
                usage: WMTTextureUsage(1 | 2),
                options: victory_metal::sys::WMTResourceOptions(0x20),
                ..Default::default()
            })
            .ok()?;
        let zeros = self.m.device.shared_buffer(&[0; 256]).ok()?;
        let cb = self.m.queue.command_buffer().ok()?;
        let mut blit = cb.blit_encoder().ok()?;
        for slice in 0..if cube { 6 } else { 1 } {
            blit.copy_from_buffer_to_texture(&zeros, 0, 256, 256, [1, 1, 1], &t, slice, 0, [0; 3]);
        }
        blit.finish();
        metal::submit_checked(&cb, &[], true, "frame package null texture").ok()?;
        self.m.add_resident(&[t.handle()]);
        let id = t.gpu_resource_id();
        self.nulls.insert((type_, pixel), t);
        Some(id)
    }

    fn metal_texture(&self, r: &Ref) -> Option<Arc<MetalTexture>> {
        match r {
            Ref::Tex { id, .. } => self.textures.get(id).cloned(),
            _ => None,
        }
    }

    /// The Metal texture a [`Ref::Tex`] names: the texture, a target view
    /// of it (made as `MetalBackend::attachment` makes it), its companion.
    fn texture(&mut self, r: &Ref) -> Option<Texture> {
        let &Ref::Tex { id, view } = r else { return None };
        let t = self.textures.get(&id)?.clone();
        match view {
            VIEW_SELF => Some(t.texture.clone()),
            VIEW_COMPANION => t.depth_companion(&self.m.device, 0).map(|c| c.texture),
            v if v & !0xffff_ffff == VIEW_TARGET => {
                let pixel = (v & 0xffff_ffff) as u32;
                let key = (self.pkg.texture_defs.get(id as usize)?.key as usize, pixel);
                let mut views = self.m.target_views.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(v) = views.get(&key) {
                    return Some(v.clone());
                }
                let _pool = victory_metal::Pool::new();
                let mut gpu_id = 0u64;
                // SAFETY: a live texture; every level and slice, its own type.
                let made = unsafe {
                    victory_metal::sys::MTLTexture_newTextureView(
                        t.texture.handle(),
                        victory_metal::sys::WMTPixelFormat(pixel),
                        crate::backend::metal_texture::base_type(&t),
                        0,
                        t.mips as u16,
                        0,
                        t.slices.max(1) as u16,
                        crate::backend::metal_texture::identity(),
                        &mut gpu_id,
                    )
                };
                let view = Texture::from_object(victory_metal::Object::adopt(made)?);
                views.insert(key, view.clone());
                Some(view)
            }
            _ => None,
        }
    }

    fn attachment(&mut self, a: &PAttachment) -> Option<Attachment> {
        let t = self.metal_texture(&a.tex)?;
        let texture = self.texture(&a.tex)?;
        let &Ref::Tex { id, .. } = &a.tex else { return None };
        Some(Attachment {
            _owner: Some(t.clone()),
            resource: self.pkg.texture_defs.get(id as usize).map_or(0, |d| d.key as usize),
            texture,
            pixel: a.pixel,
            level: a.level,
            slice: a.slice,
            width: a.width,
            height: a.height,
            samples: a.samples,
            companion: if a.companion { t.depth_companion(&self.m.device, 0) } else { None },
            twin: if a.twin { t.twin.clone() } else { None },
        })
    }

    fn window(&self, r: &Ref) -> Option<(Buffer, u64)> {
        match *r {
            Ref::Title { va, len } if self.placed(va) => self.m.chunks().window_buffer(va, u64::from(len.max(1))),
            _ => None,
        }
    }

    fn draw(&mut self, d: &PDraw, graphics: &[Option<Arc<MetalGraphics>>]) -> Option<MetalOp> {
        let Some(pso) = graphics.get(d.pipeline as usize).cloned().flatten() else {
            self.report.skipped_no_pipeline += 1;
            return None;
        };
        let mut targets = Targets { stencil: d.targets.stencil, width: d.targets.width, height: d.targets.height, samples: d.targets.samples, ..Default::default() };
        for (i, c) in d.targets.colors.iter().enumerate() {
            if let Some(a) = c {
                let Some(a) = self.attachment(a) else {
                    self.report.skipped_texture += 1;
                    return None;
                };
                targets.colors[i] = Some(a);
            }
        }
        if let Some(a) = &d.targets.depth {
            let Some(a) = self.attachment(a) else {
                self.report.skipped_texture += 1;
                return None;
            };
            targets.depth = Some(a);
        }
        let mut stages = Vec::new();
        for s in &d.stages {
            if s.top.refs.iter().any(|(_, r)| matches!(r, Ref::Special { kind: super::SPECIAL_MEMORY_DIRECTORY | super::SPECIAL_FAULTS, .. })) {
                self.report.skipped_memory_directory += 1;
                return None;
            }
            let template = pso.stages.iter().find(|(_, b)| *b == s.bind).map(|(t, _)| t.bytes.clone()).unwrap_or_default();
            let top = resolve_top(self, &s.top, &template);
            let tables = s.tables.iter().map(|(at, e)| (*at, resolve_entry(self, e))).collect();
            stages.push(StageBind { bind: s.bind, top, tables, heap: self.heap_buffer(s.heap), sampler_heap: self.heap_buffer(s.sampler_heap) });
        }
        let vertex = d.vertex.as_ref().map(|v| {
            let mut table = [0u8; victory_metal::msc::VERTEX_TABLE_SLOTS * 16];
            let mut buffers = Vec::new();
            for ((r, length, stride), out) in v.iter().zip(table.chunks_exact_mut(16)) {
                let address = match self.window(r) {
                    Some((b, o)) => {
                        let a = b.gpu_address + o;
                        buffers.push(b);
                        a
                    }
                    None => {
                        if matches!(r, Ref::Unknown { .. }) {
                            self.report.zeroed_unknown += 1;
                        }
                        0
                    }
                };
                out[..8].copy_from_slice(&address.to_le_bytes());
                out[8..12].copy_from_slice(&length.to_le_bytes());
                out[12..].copy_from_slice(&stride.to_le_bytes());
            }
            Box::new(VertexFetch { table, _buffers: buffers })
        });
        let kind = match &d.kind {
            PDrawKind::Vertices { count, instances, first, first_instance } => {
                DrawKind::Vertices { count: *count, instances: *instances, first: *first, first_instance: *first_instance }
            }
            PDrawKind::Indexed { count, instances, base, first_instance, buffer, index_type } => {
                let Some((b, o)) = self.window(buffer).filter(|(_, o)| *o <= u64::from(u32::MAX)) else {
                    self.report.skipped_unmapped += 1;
                    return None;
                };
                DrawKind::Indexed { count: *count, instances: *instances, base: *base, first_instance: *first_instance, buffer: b, offset: o as u32, index_type: *index_type }
            }
            PDrawKind::Mesh { groups } => DrawKind::Mesh { groups: *groups },
            PDrawKind::Generated { indices, instances, base, first_instance } => {
                DrawKind::Generated { indices: indices.clone(), instances: *instances, base: *base, first_instance: *first_instance }
            }
            PDrawKind::Indirect { records, records_va, stride, max, count, count_va, index } => {
                let Some((records, records_offset)) = self.window(records) else {
                    self.report.skipped_unmapped += 1;
                    return None;
                };
                let count = match count {
                    Some(c) => Some(self.window(c).or_else(|| {
                        self.report.skipped_unmapped += 1;
                        None
                    })?),
                    None => None,
                };
                let index = match index {
                    Some((r, t, cap)) => {
                        let (b, o) = self.window(r).or_else(|| {
                            self.report.skipped_unmapped += 1;
                            None
                        })?;
                        Some((b, o, *t, *cap))
                    }
                    None => None,
                };
                DrawKind::Indirect { records, records_offset, records_va: *records_va, stride: *stride, max: *max, count, count_va: *count_va, index }
            }
            PDrawKind::Geometry { args, info, index, groups, object_threads, mesh_threads } => {
                let mut info = *info;
                let index = match index {
                    Some(r) => {
                        let Some((b, o)) = self.window(r) else {
                            self.report.skipped_unmapped += 1;
                            return None;
                        };
                        info[16..24].copy_from_slice(&(b.gpu_address + o).to_le_bytes());
                        Some(b)
                    }
                    None => None,
                };
                let draw = victory_metal::msc::GeometryDraw { args: *args, info, groups: *groups, object_threads: *object_threads, mesh_threads: *mesh_threads };
                DrawKind::Geometry { draw, _index: index }
            }
        };
        let v = d.viewport;
        let s = d.scissor;
        Some(MetalOp::Draw(MetalDraw {
            trace_inputs: Vec::new(),
            pso,
            targets: Arc::new(targets),
            stages,
            vertex,
            viewport: victory_metal::sys::WMTViewport { originX: v[0], originY: v[1], width: v[2], height: v[3], znear: v[4], zfar: v[5] },
            scissor: victory_metal::sys::WMTScissorRect { x: s[0], y: s[1], width: s[2], height: s[3] },
            blend: d.blend,
            stencil_ref: d.stencil_ref,
            primitive: d.primitive,
            kind,
            after_barrier: false,
        }))
    }

    fn graphics(&mut self, def: &GraphicsDef) -> Option<Arc<MetalGraphics>> {
        match draw::build_graphics(self.m, def) {
            Ok(g) => {
                self.report.graphics_built += 1;
                Some(Arc::new(g))
            }
            Err(e) => {
                self.report.graphics_errors.push(format!("{} ({}): {e}", def.id, def.name));
                None
            }
        }
    }

    /// A listed pipeline translated again ([`Retranslate`]).
    fn retranslated(&mut self, def: &PipelineDef, hash: &str) -> Result<MetalCompute, String> {
        let path = self.retranslate.dir.join(format!("{hash}.compute.cdxil"));
        let bytes = crate::read_file(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        victory_shader::emit::set_metal_host();
        let host = victory_shader::emit::translate(&bytes).map_err(|e| e.to_string())?;
        let (params, samplers) = (metal::root_params(&host), metal::static_samplers(&host));
        let (pso, mut c) = self.m.device.compute_pipeline_dxil(&host.dxil, &params, &samplers).map_err(|e| e.to_string())?;
        self.m.bind_static_samplers(&mut c.top_level, params.len(), &samplers)?;
        let (old, _) = TopLevel::from_layout_bytes(&def.layout).ok_or("the recorded layout does not read")?;
        let group_base_at = host
            .user_data
            .iter()
            .find(|u| u.root == victory_shader::native::RootType::Other(victory_shader::emit::USER_GROUP_BASE))
            .and_then(|u| Some(c.top_level.constants_offset(victory_shader::emit::USER_DATA_SPACE, 0)? as usize + u.index as usize * 4));
        let remap = Remap::new(&old, &def.template, &c.top_level, group_base_at);
        self.report.retranslated.push(format!(
            "{} ({}): user data {} words (group base {}), {} of {} locations carried over",
            def.id,
            def.name,
            host.user_data_dwords(),
            group_base_at.map_or_else(|| "none".to_string(), |a| format!("at {a}")),
            remap.moves.len(),
            c.top_level.layout.len()
        ));
        self.remaps.insert(def.id, remap);
        Ok(MetalCompute { cost_ns: Default::default(), name: format!("{} (retranslated)", def.name), pso, threadgroup: c.threadgroup.map(u64::from), top_level: c.top_level })
    }

    fn pipeline(&mut self, def: &PipelineDef) -> Option<Arc<MetalCompute>> {
        if let Some(hash) = self.retranslate.wants(&def.name) {
            return match self.retranslated(def, &hash) {
                Ok(p) => {
                    self.report.pipelines_built += 1;
                    Some(Arc::new(p))
                }
                Err(e) => {
                    self.report.pipeline_errors.push(format!("{} ({}) retranslated: {e}", def.id, def.name));
                    None
                }
            };
        }
        let made = match def.source.as_ref() {
            None => Err("no source recorded".to_string()),
            Some(DefSource::Dxil { dxil, params, samplers, vmsc }) => {
                let converted = vmsc.as_deref().and_then(victory_metal::msc::Converted::from_bytes);
                let made = match converted {
                    Some(c) => self.m.device.compute_pipeline_converted(&c).map(|p| (p, c)),
                    None => self.m.device.compute_pipeline_dxil(dxil, params, samplers),
                };
                made.map_err(|e| e.to_string()).and_then(|(pso, mut c)| {
                    self.m.bind_static_samplers(&mut c.top_level, params.len(), samplers)?;
                    Ok(MetalCompute { cost_ns: Default::default(), name: def.name.clone(), pso, threadgroup: c.threadgroup.map(u64::from), top_level: c.top_level })
                })
            }
            Some(DefSource::Msl { source, function }) => {
                self.m.device.compute_pipeline_msl(source, function).map_err(|e| e.to_string()).and_then(|pso| {
                    let (mut top, _) = TopLevel::from_layout_bytes(&def.layout).ok_or("bad layout")?;
                    if top.bytes.len() == def.template.len() {
                        top.bytes.clone_from(&def.template);
                    }
                    Ok(MetalCompute { cost_ns: Default::default(), name: def.name.clone(), pso, threadgroup: def.threadgroup, top_level: top })
                })
            }
        };
        match made {
            Ok(p) => {
                if p.top_level.layout_bytes() != def.layout {
                    self.report.layout_mismatches += 1;
                }
                self.report.pipelines_built += 1;
                Some(Arc::new(p))
            }
            Err(e) => {
                self.report.pipeline_errors.push(format!("{} ({}): {e}", def.id, def.name));
                None
            }
        }
    }

    fn heap_buffer(&self, r: Ref) -> Option<Buffer> {
        match r {
            Ref::Heap { id, .. } => self.heaps.get(&id).map(|(b, _)| b.clone()),
            _ => None,
        }
    }

    fn apply_updates(&mut self, run: u32) {
        let pkg = self.pkg;
        let resolved: Vec<(u32, Vec<(u32, DescriptorEntry)>, Vec<(u32, u32)>)> = pkg
            .updates
            .iter()
            .filter_map(|u| match u {
                HeapUpdate::Entries { id, run: r, entries } if *r == run => {
                    Some((*id, entries.iter().map(|(i, e)| (*i, resolve_entry(self, e))).collect(), Vec::new()))
                }
                HeapUpdate::Strides { id, run: r, words } if *r == run => Some((*id, Vec::new(), words.clone())),
                _ => None,
            })
            .collect();
        let heaps = self.m.heaps.lock().unwrap_or_else(|e| e.into_inner());
        for (id, entries, words) in resolved {
            let Some(h) = heaps.get(&(HEAP_KEY + id as usize)) else { continue };
            for (i, e) in entries {
                if i < h.capacity {
                    // SAFETY: inside the heap's `capacity` entries; the GPU is idle
                    // between runs (each run is waited for).
                    unsafe { h.entries.add(i as usize).write(e) };
                }
            }
            if let Some((_, ptr)) = h.strides {
                for (i, w) in words {
                    if i < victory_shader::emit::SLOT_STRIDES_DWORDS {
                        // SAFETY: inside the stride table (`new_heap`).
                        unsafe { ptr.add(i as usize).write(w) };
                    }
                }
            }
        }
    }

    fn compute(&mut self, c: &PCompute, pipelines: &[Option<Arc<MetalCompute>>]) -> Option<(Arc<MetalCompute>, Vec<u8>, Vec<(u32, DescriptorEntry)>)> {
        let Some(pso) = pipelines.get(c.pipeline as usize).cloned().flatten() else {
            self.report.skipped_no_pipeline += 1;
            return None;
        };
        if c.top.refs.iter().any(|(_, r)| matches!(r, Ref::Special { kind: super::SPECIAL_MEMORY_DIRECTORY | super::SPECIAL_FAULTS, .. })) {
            self.report.skipped_memory_directory += 1;
            return None;
        }
        if let Some(remap) = self.remaps.remove(&c.pipeline) {
            // Retranslated: the recorded top level, carried over to the new layout.
            let old = resolve_top(self, &c.top, &remap.old_template);
            let template_refs: Vec<u32> = c.top.refs.iter().filter(|(_, r)| matches!(r, Ref::Template)).map(|(at, _)| *at).collect();
            let top = remap.top(&old, &pso.top_level.bytes, &template_refs);
            let tables = c.tables.iter().filter_map(|(at, e)| Some((remap.at(*at)?, resolve_entry(self, e)))).collect();
            self.remaps.insert(c.pipeline, remap);
            return Some((pso, top, tables));
        }
        let top = resolve_top(self, &c.top, &pso.top_level.bytes);
        let tables = c.tables.iter().map(|(at, e)| (*at, resolve_entry(self, e))).collect();
        Some((pso, top, tables))
    }

    fn op(&mut self, op: &POp, pipelines: &[Option<Arc<MetalCompute>>], graphics: &[Option<Arc<MetalGraphics>>]) -> Option<MetalOp> {
        match op {
            POp::Dispatch { c, groups, after_barrier, loop_counts } => {
                let (pso, top, tables) = self.compute(c, pipelines)?;
                let loop_counts = loop_counts.and_then(|vas| {
                    let mut chunks = self.m.chunks();
                    let mut at = |va: u64| chunks.window_buffer(va, 4).map(|(b, o)| (va, b, o));
                    Some([at(vas[0])?, at(vas[1])?])
                });
                Some(MetalOp::Dispatch(MetalCmd {
                    pso,
                    heap: self.heap_buffer(c.heap),
                    sampler_heap: self.heap_buffer(c.sampler_heap),
                    top,
                    groups: *groups,
                    tables,
                    loop_counts,
                    after_barrier: *after_barrier,
                }))
            }
            POp::DispatchIndirect { c, records, stride, max, count, records_va, count_va, group_base_at } => {
                let window = |r: &Ref, m: &MetalBackend| match *r {
                    Ref::Title { va, len } => m.chunks().window_buffer(va, u64::from(len.max(1))),
                    _ => None,
                };
                let Some((records, records_offset)) = window(records, self.m) else {
                    self.report.skipped_unmapped += 1;
                    return None;
                };
                let count = match count {
                    Some(r) => match window(r, self.m) {
                        Some(w) => Some(w),
                        None => {
                            self.report.skipped_unmapped += 1;
                            return None;
                        }
                    },
                    None => None,
                };
                let (pso, top, tables) = self.compute(c, pipelines)?;
                let group_base_at = match self.remaps.get(&c.pipeline) {
                    Some(remap) => remap.group_base_at,
                    None => group_base_at.map(|v| v as usize),
                };
                Some(MetalOp::DispatchIndirect(MetalDispatchIndirect {
                    pso,
                    heap: self.heap_buffer(c.heap),
                    sampler_heap: self.heap_buffer(c.sampler_heap),
                    top,
                    tables,
                    records,
                    records_offset,
                    stride: *stride,
                    max: *max,
                    count,
                    records_va: *records_va,
                    count_va: *count_va,
                    group_base_at,
                }))
            }
            POp::BufferCopy { dst, src, bytes } => Some(MetalOp::BufferCopy { dst: *dst as usize, src: *src as usize, bytes: *bytes as usize }),
            POp::Draw(d) => self.draw(d, graphics),
            POp::Clear(c) => {
                let Some(target) = self.attachment(&c.target) else {
                    self.report.skipped_texture += 1;
                    return None;
                };
                Some(MetalOp::Clear(MetalClear {
                    target,
                    color: c.color,
                    depth: c.depth,
                    stencil: c.stencil,
                    has_stencil: c.has_stencil,
                    rects: c.rects.iter().map(|r| victory_metal::clear_resolve::ClearRect { left: r[0], top: r[1], right: r[2], bottom: r[3] }).collect(),
                }))
            }
            POp::Copy(c) => {
                let (Some(src), Some(dst)) = (self.metal_texture(&c.src), self.metal_texture(&c.dst)) else {
                    self.report.skipped_texture += 1;
                    return None;
                };
                Some(MetalOp::Copy(MetalTexCopy {
                    src,
                    dst,
                    whole: c.whole,
                    src_slice: c.src_slice,
                    src_level: c.src_level,
                    src_origin: c.src_origin,
                    size: c.size,
                    dst_slice: c.dst_slice,
                    dst_level: c.dst_level,
                    dst_origin: c.dst_origin,
                }))
            }
            POp::Readback { src, dst, width } => {
                let owner = self.metal_texture(src);
                let (Some(src), Some((dst, offset))) = (self.texture(src), self.window(dst)) else {
                    self.report.skipped_texture += 1;
                    return None;
                };
                Some(MetalOp::FloatRowReadback { src, _owner: owner, dst, offset, width: *width })
            }
            POp::Resolve(c) => {
                let (Some(src), Some(dst)) = (self.texture(&c.src), self.texture(&c.dst)) else {
                    self.report.skipped_texture += 1;
                    return None;
                };
                Some(MetalOp::Resolve(MetalResolve {
                    _src_owner: self.metal_texture(&c.src),
                    _dst_owner: self.metal_texture(&c.dst),
                    src,
                    src_slice: c.src_slice,
                    dst,
                    dst_level: c.dst_level,
                    dst_slice: c.dst_slice,
                    format: victory_metal::sys::WMTPixelFormat(c.format),
                    region: c.region.map(|r| victory_metal::clear_resolve::ResolveRegion { src_origin: [r[0], r[1]], dst_origin: [r[2], r[3]], size: [r[4], r[5]] }),
                }))
            }
            POp::Ambient { tex, mip, slice, size, colour } => {
                const UAV_TEXTURE2D_ARRAY: u32 = 5;
                let made = self.metal_texture(tex).and_then(|t| crate::backend::metal_ambient::MetalAmbient::new(&t, Some(&[0, UAV_TEXTURE2D_ARRAY, *mip, *slice, 1]), 1.0));
                let Some(mut a) = made.filter(|a| a.size == *size) else {
                    self.report.skipped_texture += 1;
                    return None;
                };
                a.colour = *colour;
                Some(MetalOp::Ambient(a))
            }
            POp::Unsupported { .. } => {
                self.report.skipped_unsupported += 1;
                None
            }
        }
    }
}

/// Replays `pkg` on `m`; its memory must have been placed ([`place`]).
pub(crate) fn replay(m: &MetalBackend, pkg: &Package, opts: &Options) -> Result<Report, String> {
    let _pool = victory_metal::Pool::new();
    let mut r = Replayer {
        m,
        pkg,
        heaps: HashMap::new(),
        textures: HashMap::new(),
        nulls: HashMap::new(),
        placed: pkg.ranges(),
        report: Report::default(),
        retranslate: opts.retranslate.clone(),
        remaps: HashMap::new(),
    };
    let mut pipelines: Vec<Option<Arc<MetalCompute>>> = Vec::new();
    for def in &pkg.pipelines {
        let p = r.pipeline(def);
        let at = def.id as usize;
        if pipelines.len() <= at {
            pipelines.resize(at + 1, None);
        }
        pipelines[at] = p;
    }
    let mut graphics: Vec<Option<Arc<MetalGraphics>>> = Vec::new();
    for def in &pkg.graphics {
        let g = r.graphics(def);
        let at = def.id as usize;
        if graphics.len() <= at {
            graphics.resize(at + 1, None);
        }
        graphics[at] = g;
    }
    // Textures before the heaps: heap views are made on them.
    for def in &pkg.texture_defs {
        match draw::make_texture(m, def) {
            Ok(t) => {
                let t = Arc::new(t);
                m.textures.lock().unwrap_or_else(|e| e.into_inner()).insert(def.key as usize, Some(t.clone()));
                r.textures.insert(def.id, t);
                r.report.textures_made += 1;
            }
            Err(e) => r.report.texture_errors.push(format!("texture {}: {e}", def.id)),
        }
    }
    for &(view, source) in &opts.inspect.alias {
        let (Some(def), Some(s)) = (pkg.texture_defs.get(view as usize), r.textures.get(&source).cloned()) else {
            r.report.texture_errors.push(format!("alias {view}:{source}: no such texture"));
            continue;
        };
        let type_ = victory_metal::sys::WMTTextureType(def.type_);
        match crate::backend::metal_texture::alias_view(&s.texture, victory_metal::sys::WMTPixelFormat(def.pixel), type_, s.mips, s.slices) {
            Some(texture) => {
                let t = Arc::new(crate::backend::metal_texture::MetalTexture {
                    _parent: None,
                    bytes: 0,
                    texture,
                    pixel: victory_metal::sys::WMTPixelFormat(def.pixel),
                    desc: def.desc,
                    mips: s.mips,
                    slices: s.slices,
                    companion: Default::default(),
                    twin: None,
                });
                m.add_resident(&[t.texture.handle()]);
                m.textures.lock().unwrap_or_else(|e| e.into_inner()).insert(def.key as usize, Some(t.clone()));
                r.textures.insert(view, t);
                println!("alias: texture {view} is a view of texture {source}");
            }
            None => r.report.texture_errors.push(format!("alias {view}:{source}: no view")),
        }
    }
    let mut texture_file = std::fs::File::open(pkg.dir.join("textures.bin")).ok();
    for def in &pkg.heaps {
        let h = m.new_heap(def.count, def.samplers).ok_or_else(|| format!("heap {}: could not be made", def.id))?;
        if h.capacity != def.capacity {
            r.report.heap_capacity_mismatches += 1;
        }
        r.heaps.insert(def.id, (h.buffer.clone(), h.strides.as_ref().map(|(b, _)| b.clone())));
        m.heaps.lock().unwrap_or_else(|e| e.into_inner()).insert(HEAP_KEY + def.id as usize, h);
    }
    let mut file = std::fs::File::open(pkg.dir.join("memory.bin")).map_err(|e| format!("memory.bin: {e}"))?;
    let inspect = &opts.inspect;
    let mut watcher = Watcher::new(pkg, inspect);
    let mut number = 0u64;
    'runs: for (run, ops) in &pkg.runs {
        let first = number;
        number += ops.len() as u64;
        if inspect.stop_after.is_some_and(|s| s < first) {
            break;
        }
        r.report.pages_written += write_epoch(pkg, &mut file, *run)? as u64;
        for v in pkg.texture_versions.iter().filter(|v| v.epoch == *run && !opts.inspect.alias.iter().any(|a| a.0 == v.id)) {
            let (Some(f), Some(def), Some(t)) = (texture_file.as_mut(), pkg.texture_defs.get(v.id as usize), r.textures.get(&v.id)) else { continue };
            let bytes = read_blob(f, v.offset, v.len)?;
            if draw::write_metal_texture(m, t, def, &bytes) {
                r.report.texture_uploads += 1;
            } else {
                r.report.texture_errors.push(format!("texture {}: upload failed", v.id));
            }
        }
        r.apply_updates(*run);
        if opts.runs.is_some_and(|(a, b)| *run < a || *run >= b) {
            continue;
        }
        // The run's uploads are not an op's doing.
        watcher.refresh(m, &r);
        let numbered: Vec<(u64, &POp)> = ops.iter().enumerate().map(|(i, op)| (first + i as u64, op)).collect();
        // `VICTORY_FRAMEPKG_REPEAT`: the ops it names run alone.
        let run_inspect = inspect.repeat.as_ref().map(|(part, _)| {
            let mut i = inspect.clone();
            i.alone_ops = numbered.iter().filter(|(_, op)| op_pipeline(op, pkg).contains(part.as_str())).map(|(n, _)| *n).collect();
            i
        });
        let (steps, stopped) = super::inspect::steps(numbered, run_inspect.as_ref().unwrap_or(inspect));
        r.report.runs += 1;
        for step in steps {
            if let [(n, _)] = step.as_slice() && inspect.alone(*n) {
                // Before the GPU sees it: a validation abort names its op.
                println!("step: op #{n} (run {run} op {})", n - first);
                for (_, id, texel) in inspect.fill.iter().filter(|f| f.0 == *n) {
                    println!("fill: texture {id} with {texel:02x?} before op #{n}: {}", fill_texture(m, &r, *id, texel));
                }
            }
            let ops: Vec<Arc<MetalOp>> = step.iter().filter_map(|(_, op)| r.op(op, &pipelines, &graphics)).map(Arc::new).collect();
            r.report.ops_run += ops.len() as u64;
            let repeated = match (step.as_slice(), &inspect.repeat) {
                ([(n, op)], Some((part, times))) if !ops.is_empty() && op_pipeline(op, pkg).contains(part.as_str()) => Some((*n, op_pipeline(op, pkg), *times)),
                _ => None,
            };
            if let Some((n, name, times)) = repeated {
                if !repeat_op(m, pkg, &r, &ops, (n, &name, times), inspect.restore) {
                    r.report.failed_run = Some(*run);
                    break 'runs;
                }
                continue;
            }
            let before = gpu_clock();
            if !ops.is_empty() && !m.run(&ops) {
                r.report.failed_run = Some(*run);
                break 'runs;
            }
            if inspect.timing != super::inspect::Timing::Off && !ops.is_empty() {
                let (ns, buffers, passes) = gpu_clock();
                let (ns, buffers, passes) = (ns - before.0, buffers - before.1, passes - before.2);
                let key = match (inspect.timing, step.as_slice()) {
                    (super::inspect::Timing::Ops, [(_, op)]) => op_pipeline(op, pkg),
                    _ => format!("run {run}"),
                };
                r.report.gpu_times.add(&key, ns, ops.len() as u64, buffers, passes);
            }
            if let (Some(a), Some(b)) = (step.first(), step.last()) {
                watcher.check(m, &r, *run, (a.0, b.0), first);
            }
        }
        if stopped {
            r.report.stopped_after = inspect.stop_after;
            break;
        }
    }
    Ok(r.report)
}

/// The memory a repeated op starts from ([`super::inspect::Restore`]).
struct Snapshot(Vec<(u64, Vec<u8>)>);

impl Snapshot {
    fn take(ranges: &[(u64, u64)]) -> Self {
        // SAFETY: placed by `place`; the GPU is done (every run was waited for).
        Self(ranges.iter().map(|&(va, n)| (va, unsafe { std::slice::from_raw_parts(va as *const u8, n as usize) }.to_vec())).collect())
    }

    fn restore(&self) {
        for (va, bytes) in &self.0 {
            // SAFETY: as in `take`.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), *va as *mut u8, bytes.len()) };
        }
    }

    fn bytes(&self) -> usize {
        self.0.iter().map(|(_, b)| b.len()).sum()
    }
}

/// The shader counters of the last command buffer that counted anything
/// (`metal::diag::LAST`, kept in tests only; the replay is a test).
fn last_diag() -> Vec<(u32, u32)> {
    #[cfg(test)]
    {
        std::mem::take(&mut *metal::diag::LAST.lock().unwrap_or_else(|e| e.into_inner()))
    }
    #[cfg(not(test))]
    Vec::new()
}

/// The counters as a line: budget cuts and each loop (index, threads cut,
/// header offset, the header's joined values), half-wave sync timeouts and
/// their sites.
pub(crate) fn diag_line(counts: &[(u32, u32)]) -> String {
    use victory_shader::emit::{DIAG_HALF_SYNC_TIMEOUTS, DIAG_LOOP_BUDGET, DIAG_LOOP_DWORDS, DIAG_LOOPS, DIAG_SITES};
    let get = |d: u32| counts.iter().find(|c| c.0 == d).map_or(0, |c| c.1);
    let loops: Vec<String> = counts
        .iter()
        .filter(|c| c.0 >= DIAG_LOOPS && (c.0 - DIAG_LOOPS).is_multiple_of(DIAG_LOOP_DWORDS))
        .map(|&(d, n)| {
            let values: Vec<String> = (2..DIAG_LOOP_DWORDS - 2).map(|i| format!("{:#x}", get(d + i))).collect();
            format!("loop{}:{n}@{:#x}[{}] loop_checks={} total_checks={}", (d - DIAG_LOOPS) / DIAG_LOOP_DWORDS, get(d + 1), values.join(" "), get(d + DIAG_LOOP_DWORDS - 2), get(d + DIAG_LOOP_DWORDS - 1))
        })
        .collect();
    let sites: Vec<String> = counts.iter().filter(|c| (DIAG_SITES..DIAG_LOOPS).contains(&c.0)).map(|&(d, n)| format!("{}:{n}", d - DIAG_SITES)).collect();
    format!(
        "budget cuts {} [{}], half-sync timeouts {} [{}]",
        get(DIAG_LOOP_BUDGET),
        loops.join(","),
        get(DIAG_HALF_SYNC_TIMEOUTS),
        sites.join(",")
    )
}

/// `VICTORY_FRAMEPKG_REPEAT`: runs op `n` (alone, `ops`) once as the frame
/// does and `times` more, each from the memory it started from; a
/// `repeat:` line per run. False if a run failed (the replay stops).
fn repeat_op(m: &MetalBackend, pkg: &Package, r: &Replayer<'_>, ops: &[Arc<MetalOp>], (n, name, times): (u64, &str, u32), restore: super::inspect::Restore) -> bool {
    use super::inspect::Restore;
    let ranges: Vec<(u64, u64)> = match restore {
        Restore::All => r.placed.clone(),
        Restore::Reference => pkg.reference.iter().map(|p| (p.va, u64::from(p.len))).collect(),
        Restore::None => Vec::new(),
    };
    let snapshot = Snapshot::take(&ranges);
    let groups = match &*ops[0] {
        MetalOp::Dispatch(c) => format!("{:?}", c.groups),
        MetalOp::DispatchIndirect(c) => format!("indirect max {}", c.max),
        _ => "-".into(),
    };
    println!("repeat: op #{n} {name} groups {groups}: {times} more runs, restoring {} MB ({restore:?})", snapshot.bytes() >> 20);
    let mut hashes = std::collections::BTreeMap::<String, u32>::new();
    let mut slowest = 0u64;
    for k in 0..=times {
        if k > 0 {
            snapshot.restore();
        }
        let _ = last_diag();
        let before = gpu_clock();
        let wall = std::time::Instant::now();
        let ok = m.run(ops);
        let ns = gpu_clock().0 - before.0;
        slowest = slowest.max(ns);
        let hash = memory_hash(pkg);
        *hashes.entry(hash.clone()).or_default() += 1;
        println!(
            "repeat: op #{n} run {k}: {} GPU {:.3} ms (wall {:.1} ms), {}, written pages {hash}",
            if ok { "ok" } else { "FAILED" },
            ns as f64 / 1e6,
            wall.elapsed().as_secs_f64() * 1e3,
            diag_line(&last_diag())
        );
        if !ok {
            return false;
        }
    }
    println!("repeat: op #{n} {name}: {} runs, slowest GPU {:.3} ms, results {hashes:?}", times + 1, slowest as f64 / 1e6);
    true
}

/// `VICTORY_FRAMEPKG_FILL`: every texel of texture `id` set to `texel`.
fn fill_texture(m: &MetalBackend, r: &Replayer<'_>, id: u32, texel: &[u8]) -> String {
    let (Some(def), Some(t)) = (r.pkg.texture_defs.get(id as usize), r.textures.get(&id)) else { return "no such texture".into() };
    let Some((_, total)) = def.layout() else { return "layout unknown".into() };
    if texel.is_empty() || total % texel.len() as u64 != 0 {
        return format!("{} bytes do not divide the texture's {total}", texel.len());
    }
    let bytes = texel.repeat((total / texel.len() as u64) as usize);
    if draw::write_metal_texture(m, t, def, &bytes) { "done".into() } else { "write failed".into() }
}

/// GPU time of every command buffer completed so far, their number, and
/// the render passes encoded.
fn gpu_clock() -> (u64, u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (metal::diag::GPU_NS_TOTAL.load(Relaxed), metal::diag::GPU_BUFFERS.load(Relaxed), metal::diag::RENDER_PASSES.load(Relaxed))
}

/// A short hash of every reference texture as replayed (blake3, first 8
/// bytes), in reference order: two replays are pixel-identical when these
/// agree. `None`: the texture could not be read back.
pub(crate) fn texture_hashes(m: &MetalBackend, pkg: &Package) -> Vec<(u32, Option<String>)> {
    pkg.texture_reference
        .iter()
        .map(|v| {
            let def = pkg.texture_defs.get(v.id as usize);
            let t = def.and_then(|def| m.textures.lock().unwrap_or_else(|e| e.into_inner()).get(&(def.key as usize)).cloned().flatten());
            let h = def.zip(t).and_then(|(def, t)| draw::read_metal_texture(m, &t, def)).map(|b| blake3::hash(&b).to_hex()[..16].to_string());
            (v.id, h)
        })
        .collect()
}

/// A hash of the reference pages as the replay left them (blake3, first 8 bytes).
pub(crate) fn memory_hash(pkg: &Package) -> String {
    let mut h = blake3::Hasher::new();
    for m in &pkg.reference {
        // SAFETY: placed by `place`; the GPU is done (every run was waited for).
        h.update(unsafe { std::slice::from_raw_parts(m.va as *const u8, m.len as usize) });
    }
    h.finalize().to_hex()[..16].to_string()
}

/// What a timed op is counted under: its pipeline's name, or its kind.
fn op_pipeline(op: &POp, pkg: &Package) -> String {
    match op {
        POp::Draw(d) => pkg.graphics.iter().find(|g| g.id == d.pipeline).map_or_else(|| format!("graphics {}", d.pipeline), |g| g.name.clone()),
        POp::Dispatch { c, .. } | POp::DispatchIndirect { c, .. } => {
            pkg.pipelines.iter().find(|p| p.id == c.pipeline).map_or_else(|| format!("compute {}", c.pipeline), |p| p.name.clone())
        }
        op => format!("kind {}", op.kind()),
    }
}

/// `VICTORY_FRAMEPKG_WATCH` / `_WATCH_MEM` ([`super::inspect`]): the last
/// seen hash of each watched texture and memory range.
struct Watcher {
    textures: Vec<u32>,
    memory: Vec<(u64, u64)>,
    seen: HashMap<(bool, u64), [u8; 32]>,
}

impl Watcher {
    fn new(pkg: &Package, inspect: &super::inspect::Inspect) -> Self {
        use super::inspect::Watch;
        let mut textures = match &inspect.watch {
            Watch::None => Vec::new(),
            Watch::Ids(ids) => ids.clone(),
            Watch::Written => pkg.texture_reference.iter().map(|v| v.id).collect(),
        };
        textures.sort_unstable();
        textures.dedup();
        Self { textures, memory: inspect.watch_mem.clone(), seen: HashMap::new() }
    }

    /// The watched contents now: (key, bytes) per texture and range.
    fn read(&self, m: &MetalBackend, r: &Replayer<'_>) -> Vec<((bool, u64), Vec<u8>)> {
        let mut out = Vec::new();
        for &id in &self.textures {
            let (Some(def), Some(t)) = (r.pkg.texture_defs.get(id as usize), r.textures.get(&id)) else { continue };
            if let Some(bytes) = draw::read_metal_texture(m, t, def) {
                out.push(((true, u64::from(id)), bytes));
            }
        }
        for &(va, n) in &self.memory {
            if r.placed(va) && r.placed(va + n - 1) {
                // SAFETY: placed by `place`; every run was waited for.
                out.push(((false, va), unsafe { std::slice::from_raw_parts(va as *const u8, n as usize) }.to_vec()));
            }
        }
        out
    }

    fn refresh(&mut self, m: &MetalBackend, r: &Replayer<'_>) {
        if self.textures.is_empty() && self.memory.is_empty() {
            return;
        }
        for (key, bytes) in self.read(m, r) {
            self.seen.insert(key, *blake3::hash(&bytes).as_bytes());
        }
    }

    /// Prints what changed in the step of ops `a..=b` of `run` (the run's
    /// first op is `first`).
    fn check(&mut self, m: &MetalBackend, r: &Replayer<'_>, run: u32, (a, b): (u64, u64), first: u64) {
        if self.textures.is_empty() && self.memory.is_empty() {
            return;
        }
        for (key, bytes) in self.read(m, r) {
            let hash = *blake3::hash(&bytes).as_bytes();
            if self.seen.insert(key, hash) == Some(hash) {
                continue;
            }
            let at = if a == b { format!("op #{a} (run {run} op {})", a - first) } else { format!("ops #{a}..=#{b} (run {run})") };
            match key {
                (true, id) => {
                    let def = &r.pkg.texture_defs[id as usize];
                    let stats = super::inspect::stats(def.pixel, def.width, def.height, &bytes)
                        .map_or_else(|| "(format not decoded)".to_owned(), |s| s.to_string());
                    println!("watch: {at} changed texture {id} (format {} {}x{}): {stats}", def.pixel, def.width, def.height);
                }
                (false, va) => println!("watch: {at} changed memory {va:#x}: {}", super::inspect::words(&bytes, 16)),
            }
        }
    }
}

#[derive(Clone, Debug, Default)]
pub(crate) struct Compare {
    pub(crate) pages: u64,
    pub(crate) identical: u64,
    /// (page, first differing byte, differing bytes).
    pub(crate) differing: Vec<(u64, usize, usize)>,
}

/// The pages the GPU wrote while recording, compared with memory now.
pub(crate) fn compare_reference(pkg: &Package) -> Result<Compare, String> {
    let mut file = std::fs::File::open(pkg.dir.join("reference").join("memory.bin")).map_err(|e| format!("reference/memory.bin: {e}"))?;
    let mut out = Compare::default();
    for m in &pkg.reference {
        let want = pkg.page_bytes(&mut file, m)?;
        // SAFETY: placed by `place`; the GPU is done (every run was waited for).
        let got = unsafe { std::slice::from_raw_parts(m.va as *const u8, want.len()) };
        out.pages += 1;
        let diff = want.iter().zip(got).filter(|(a, b)| a != b).count();
        if diff == 0 {
            out.identical += 1;
        } else {
            let first = want.iter().zip(got).position(|(a, b)| a != b).unwrap_or(0);
            out.differing.push((m.va, first, diff));
        }
    }
    Ok(out)
}

fn read_blob(file: &mut std::fs::File, offset: u64, len: u64) -> Result<Vec<u8>, String> {
    let mut bytes = vec![0u8; len as usize];
    file.seek(SeekFrom::Start(offset)).and_then(|_| file.read_exact(&mut bytes)).map_err(|e| format!("blob at {offset:#x}: {e}"))?;
    Ok(bytes)
}

/// The textures the frame wrote, read back from the replay's own textures
/// and compared with the reference: (texture id, first differing byte,
/// differing bytes) in `differing`.
pub(crate) fn compare_textures(m: &MetalBackend, pkg: &Package) -> Result<Compare, String> {
    let mut file = std::fs::File::open(pkg.dir.join("reference").join("textures.bin")).map_err(|e| format!("reference/textures.bin: {e}"))?;
    let mut out = Compare::default();
    for v in &pkg.texture_reference {
        let want = read_blob(&mut file, v.offset, v.len)?;
        let def = pkg.texture_defs.get(v.id as usize).ok_or("reference names an unknown texture")?;
        let t = m.textures.lock().unwrap_or_else(|e| e.into_inner()).get(&(def.key as usize)).cloned().flatten();
        out.pages += 1;
        let Some(got) = t.and_then(|t| draw::read_metal_texture(m, &t, def)) else {
            out.differing.push((u64::from(v.id), 0, want.len()));
            continue;
        };
        let diff = want.iter().zip(&got).filter(|(a, b)| a != b).count() + want.len().abs_diff(got.len());
        if diff == 0 {
            out.identical += 1;
        } else {
            let first = want.iter().zip(&got).position(|(a, b)| a != b).unwrap_or(0);
            out.differing.push((u64::from(v.id), first, diff));
        }
    }
    Ok(out)
}

/// Writes the replayed contents of every reference texture into
/// `<package>/replay/textures.{idx,bin}` (the reference's record format and
/// layout). `only`: just these textures. Returns how many were written.
pub(crate) fn dump_textures(m: &MetalBackend, pkg: &Package, out: Option<&Path>, only: Option<&[u32]>) -> Result<usize, String> {
    use std::io::Write;
    let dir = out.map_or_else(|| pkg.dir.join("replay"), Path::to_path_buf);
    crate::make_dir(&dir).map_err(|e| e.to_string())?;
    let mut bin = std::io::BufWriter::new(std::fs::File::create(dir.join("textures.bin")).map_err(|e| e.to_string())?);
    let mut idx = Vec::new();
    let mut at = 0u64;
    let mut n = 0;
    for v in pkg.texture_reference.iter().filter(|v| only.is_none_or(|o| o.contains(&v.id))) {
        let Some(def) = pkg.texture_defs.get(v.id as usize) else { continue };
        let t = m.textures.lock().unwrap_or_else(|e| e.into_inner()).get(&(def.key as usize)).cloned().flatten();
        let Some(bytes) = t.and_then(|t| draw::read_metal_texture(m, &t, def)) else { continue };
        bin.write_all(&bytes).map_err(|e| e.to_string())?;
        super::put_u32(&mut idx, v.id);
        super::put_u32(&mut idx, u32::MAX);
        super::put_u64(&mut idx, at);
        super::put_u64(&mut idx, bytes.len() as u64);
        at += bytes.len() as u64;
        n += 1;
    }
    bin.flush().map_err(|e| e.to_string())?;
    std::fs::write(dir.join("textures.idx"), idx).map_err(|e| e.to_string())?;
    Ok(n)
}

/// Writes the reference pages as the replay left them into
/// `<dir>/memory.bin`, one after the other in `reference/memory.idx` order
/// (that index gives each page's address and length). Returns the bytes.
pub(crate) fn dump_reference_memory(pkg: &Package, dir: &Path) -> Result<u64, String> {
    use std::io::Write;
    crate::make_dir(dir).map_err(|e| e.to_string())?;
    let mut bin = std::io::BufWriter::new(std::fs::File::create(dir.join("memory.bin")).map_err(|e| e.to_string())?);
    let mut n = 0u64;
    for m in &pkg.reference {
        // SAFETY: placed by `place`; the GPU is done (every run was waited for).
        let got = unsafe { std::slice::from_raw_parts(m.va as *const u8, m.len as usize) };
        bin.write_all(got).map_err(|e| e.to_string())?;
        n += u64::from(m.len);
    }
    bin.flush().map_err(|e| e.to_string())?;
    Ok(n)
}

#[cfg(test)]
mod retranslate_tests {
    use super::*;
    use victory_metal::ir::Location;

    fn loc(kind: ResourceType, space: u32, slot: u32, offset: u32) -> Location {
        Location { kind, space, slot, offset, size: 8 }
    }

    /// A recorded top level carried to a new translation's layout: the user
    /// data constants grew by one word (a group base) and every later location
    /// moved; constants and addresses land at their new places, the new word
    /// and the pipeline's own (template) slots keep the new template, and
    /// table and group-base places follow.
    #[test]
    fn a_recorded_top_level_follows_its_locations_into_a_longer_layout() {
        let ud = victory_shader::emit::USER_DATA_SPACE;
        // Old: user data 12 bytes (3 words) at 0, a table at 16, a sampler table (template) at 24.
        let old = TopLevel::new(
            vec![loc(ResourceType::Constant, ud, 0, 0), loc(ResourceType::Table, 0, 1, 16), loc(ResourceType::Table, 0, 2, 24)],
            32,
        );
        // New: user data 16 bytes (4 words) at 0, the same table at 16, the sampler table at 24, a new UAV at 32.
        let mut new = TopLevel::new(
            vec![loc(ResourceType::Constant, ud, 0, 0), loc(ResourceType::Table, 0, 1, 16), loc(ResourceType::Table, 0, 2, 24), loc(ResourceType::Uav, 9, 9, 32)],
            40,
        );
        new.bytes[24..32].copy_from_slice(&0x5a5a_u64.to_le_bytes());
        let old_template = {
            let mut t = vec![0u8; 32];
            t[24..32].copy_from_slice(&0x1111_u64.to_le_bytes());
            t
        };
        let remap = Remap::new(&old, &old_template, &new, Some(12));
        assert_eq!(remap.moves, vec![(0, 0, 16), (16, 16, 8), (24, 24, 8)]);
        let mut recorded = vec![0u8; 32];
        for (i, w) in [7u32, 8, 9].iter().enumerate() {
            recorded[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        recorded[16..24].copy_from_slice(&0xabcd_u64.to_le_bytes());
        recorded[24..32].copy_from_slice(&0x1111_u64.to_le_bytes());
        let top = remap.top(&recorded, &new.bytes, &[24]);
        let word = |at: usize| u32::from_le_bytes(top[at..at + 4].try_into().unwrap());
        assert_eq!([word(0), word(4), word(8), word(12)], [7, 8, 9, 0], "the user data, and the new word left 0");
        assert_eq!(u64::from_le_bytes(top[16..24].try_into().unwrap()), 0xabcd, "the table address carried over");
        assert_eq!(u64::from_le_bytes(top[24..32].try_into().unwrap()), 0x5a5a, "the pipeline's own value from the new template");
        assert_eq!(remap.at(16), Some(16));
        assert_eq!(remap.at(20), None);
        assert_eq!(remap.group_base_at, Some(12));
    }

    /// Locations that moved: a longer constant block pushes the table on.
    #[test]
    fn moved_locations_are_found_by_kind_space_and_slot() {
        let ud = victory_shader::emit::USER_DATA_SPACE;
        let old = TopLevel::new(vec![loc(ResourceType::Constant, ud, 0, 0), loc(ResourceType::Table, 0, 1, 16)], 24);
        let new = TopLevel::new(vec![loc(ResourceType::Constant, ud, 0, 0), loc(ResourceType::Table, 0, 1, 24)], 32);
        let remap = Remap::new(&old, &[0; 24], &new, None);
        assert_eq!(remap.moves, vec![(0, 0, 16), (16, 24, 8)]);
        assert_eq!(remap.at(16), Some(24));
        let mut recorded = vec![1u8; 24];
        recorded[16..24].copy_from_slice(&0x77_u64.to_le_bytes());
        let top = remap.top(&recorded, &new.bytes, &[]);
        assert_eq!(&top[0..16], &[1u8; 16]);
        assert_eq!(&top[16..24], &[0u8; 8], "the new constant bytes past the old block");
        assert_eq!(u64::from_le_bytes(top[24..32].try_into().unwrap()), 0x77);
    }

    #[test]
    fn retranslate_names_parse() {
        let r = Retranslate { hashes: vec!["06bb6e728c7c99bf".into()], dir: PathBuf::new() };
        assert_eq!(r.wants("[compute 06BB6E728C7C99BF]").as_deref(), Some("06bb6e728c7c99bf"));
        assert_eq!(r.wants("[compute b48d48f8304e5bd3]"), None);
        assert_eq!(r.wants("flat"), None);
    }
}
