//! Title textures on Metal (TEXTURES.md "The Metal path", first version):
//!
//! - made lazily, the first time a view of them is bound;
//! - title-filled textures (no render target / depth / unordered flag)
//!   get their console memory detiled once on the CPU (victory-formats'
//!   `Layout::detile`) and blitted in; refreshing on change comes later;
//! - textures the GPU writes are Metal's alone (the truth), never written
//!   back into title memory, as on the D3D12 path;
//! - views are Metal texture views (format, mip range, slices, swizzle from
//!   the D3D12 description words) whose `gpuResourceID` goes in the entry.

use std::sync::Arc;

use victory_metal::ir::DescriptorEntry;
use victory_metal::sys::{self, WMTPixelFormat, WMTTextureSwizzle, WMTTextureSwizzleChannels, WMTTextureType, WMTTextureUsage};
use victory_metal::texture::{Texture, TextureDescriptor};

use super::metal::MetalBackend;
use super::metal_map::{format_props, map_pixel_format};
use super::texture_partial_state::{self, PartialEntry};
use super::texture_version::{self, BindDecision, ShapeKey, WriterClass};
use crate::object::This;
use crate::resource::{ResourceDesc, texture_layout, texture_memory};

const RENDER_TARGET: u32 = 1;
const DEPTH: u32 = 2;
const UNORDERED: u32 = 4;
const TEXTURE_1D: u32 = 2;
const TEXTURE_3D: u32 = 4;

pub(crate) type TextureViewKey = (usize, [u32; 10], bool);

/// Logs why a texture or view could not be made (first 96 times).
fn fail(why: &'static str, d: Option<&ResourceDesc>, words: Option<&[u32]>) {
    // once per (reason, format, dimension, flags, view format, view dimension)
    static SEEN: std::sync::Mutex<Option<std::collections::HashSet<(&'static str, [u32; 5])>>> = std::sync::Mutex::new(None);
    let key = (
        why,
        [
            d.map_or(0, |d| d.format),
            d.map_or(0, |d| d.dimension),
            d.map_or(0, |d| d.flags),
            words.and_then(|w| w.first().copied()).unwrap_or(0),
            words.and_then(|w| w.get(1).copied()).unwrap_or(0),
        ],
    );
    {
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        let seen = seen.get_or_insert_with(Default::default);
        if seen.len() >= 256 || !seen.insert(key) {
            return;
        }
    }
    match d {
        Some(d) => tracing::warn!(
            why,
            format = d.format,
            dimension = d.dimension,
            flags = d.flags,
            width = d.width,
            height = d.height,
            depth_or_array = d.depth_or_array_size,
            mips = d.mip_levels,
            samples = d.sample_count,
            words = ?words.map(|w| &w[..w.len().min(10)]),
            "Metal texture: left empty"
        ),
        None => tracing::warn!(why, words = ?words.map(|w| &w[..w.len().min(10)]), "Metal texture: left empty"),
    }
}

pub(crate) struct MetalTexture {
    /// Alias views share their source allocation and keep it resident.
    pub(crate) _parent: Option<Arc<MetalTexture>>,
    pub(crate) texture: Texture,
    pub(crate) pixel: WMTPixelFormat,
    pub(crate) desc: ResourceDesc,
    /// Mip levels and array slices of the texture.
    pub(crate) mips: u32,
    pub(crate) slices: u32,
    /// Bytes this texture charges to the entity budget: the Metal
    /// `allocatedSize` when reported, else the title/nominal layout size
    /// (Deya012@1a1903ca `held_bytes`). Zero for a non-owning view
    /// (`alias_texture`), which allocates nothing new.
    pub(crate) bytes: u64,
    pub(crate) companion: std::sync::OnceLock<Option<super::metal_depth::DepthCompanion>>,
    /// The colour twins every shader view goes to, for a depth-stencil
    /// texture shaders write.
    pub(crate) twin: Option<Arc<super::metal_depth::StencilTwin>>,
}

impl MetalTexture {
    pub(crate) fn alias_view_of(source: Arc<MetalTexture>, desc: ResourceDesc, pixel: WMTPixelFormat, type_: WMTTextureType) -> Option<Self> {
        let texture = alias_view(&source.texture, pixel, type_, source.mips, source.slices)?;
        Some(Self {
            _parent: Some(source.clone()),
            texture,
            pixel,
            desc,
            mips: source.mips,
            slices: source.slices,
            bytes: 0,
            companion: Default::default(),
            twin: None,
        })
    }

    pub(crate) fn depth_companion(&self, device: &victory_metal::Device, dsv: u32) -> Option<super::metal_depth::DepthCompanion> {
        use super::metal_depth::DepthCompanion;
        let pixel = DepthCompanion::format(self.pixel)?;
        if dsv != 0 && pixel_format(dsv) != Some(pixel) {
            return None;
        }
        self.companion.get_or_init(|| {
            let _pool = victory_metal::Pool::new();
            match DepthCompanion::new(device, self, pixel) {
                Ok(companion) => Some(companion),
                Err(error) => {
                    tracing::debug!(%error, format = self.desc.format, "Metal: depth companion unavailable");
                    None
                }
            }
        }).clone()
    }
}

impl MetalBackend {
    /// T1.5 slice A (Deya012@1a1903ca): charge a newly created texture to the
    /// entity budget. Stage 1 is observe-only (`limit == 0`); a positive limit
    /// only raises a soft WARN — there is no texture evictor yet, so nothing
    /// is freed here.
    pub(crate) fn note_texture_created(&self, bytes: u64) {
        let mut budget = self.texture_budget.lock().unwrap_or_else(|e| e.into_inner());
        budget.add(bytes);
        if budget.over_limit() {
            tracing::warn!(
                live_mb = budget.live >> 20,
                limit_mb = budget.limit >> 20,
                over_events = budget.over_limit_events,
                "Metal texture budget over soft limit (no eviction in this stage)"
            );
        } else {
            tracing::debug!(live_mb = budget.live >> 20, limit_mb = budget.limit >> 20,
                "Metal texture budget charged");
        }
    }

    /// T1.5 slice A: release a destroyed texture's charge (saturating).
    pub(crate) fn note_texture_freed(&self, bytes: u64) {
        let mut budget = self.texture_budget.lock().unwrap_or_else(|e| e.into_inner());
        budget.remove(bytes);
    }
}

/// The Metal pixel format of a DXGI format (with the Apple GPU's depth
/// formats: no 24-bit depth).
pub(crate) fn pixel_format(dxgi: u32) -> Option<WMTPixelFormat> {
    let p = WMTPixelFormat(map_pixel_format(crate::resource::pc_format(dxgi) as i32)? as u32);
    Some(match p {
        WMTPixelFormat::WMTPixelFormatDepth24Unorm_Stencil8 => WMTPixelFormat::WMTPixelFormatDepth32Float_Stencil8,
        WMTPixelFormat::WMTPixelFormatX24_Stencil8 => WMTPixelFormat::WMTPixelFormatX32_Stencil8,
        p => p,
    })
}

struct PendingPartial {
    entry: PartialEntry,
    mapping_before_fill: Option<smallvec::SmallVec<[u64; 8]>>,
}

/// Title memory of title-filled Metal textures: address to resource.
static FILLED: std::sync::Mutex<std::collections::BTreeMap<usize, usize>> = std::sync::Mutex::new(std::collections::BTreeMap::new());
/// Title-filled textures that only had tail mips committed on first fill.
static PARTIAL_FILLED: std::sync::Mutex<std::collections::BTreeMap<usize, PartialEntry>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());
static PARTIAL_DIRTY: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static PARTIAL_HAS_REMAPS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static PARTIAL_ALL_DIRTY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static REMAP_RANGES: std::sync::Mutex<Vec<(u64, u64)>> = std::sync::Mutex::new(Vec::new());

pub(crate) fn tracks_memory(address: usize) -> bool {
    FILLED.lock().unwrap_or_else(|e| e.into_inner()).contains_key(&address)
}

pub(crate) fn forget_resource_textures(resource: usize) {
    FILLED.lock().unwrap_or_else(|e| e.into_inner()).retain(|_, &mut r| r != resource);
    texture_version::forget_resource(resource);
    if matches!(PARTIAL_FILLED.lock().unwrap_or_else(|e| e.into_inner()).remove(&resource), Some(e) if e.dirty) {
        PARTIAL_DIRTY.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
    }
}

/// TVM: register a fill that read `tiled` into `t`. Record-only unless the
/// lazy gate is on; gated by `VICTORY_METAL_TVM=1` inside the module.
fn tvm_note_fill(t: &MetalTexture, memory: u64, tiled: &[u8]) {
    if tiled.is_empty() {
        return;
    }
    let resource = FILLED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&(memory as usize))
        .copied()
        .unwrap_or(0);
    let shape = ShapeKey::new(
        memory,
        tiled.len() as u64,
        t.desc.format,
        t.mips,
        [t.desc.width as u32, t.desc.height, t.desc.depth_or_array_size as u32],
    );
    texture_version::note_fill(t.texture.handle() as usize, resource, shape, recheck::print(tiled));
}

/// Records a remapped title range in O(1) while the runtime holds `MAPPING.write()`.
/// Never touches `PARTIAL_FILLED`; [`drain_remap_partial`] applies the batch later.
pub(crate) fn note_remap_partial(at: u64, len: u64) {
    if len == 0 {
        return;
    }
    let end = at.saturating_add(len);
    {
        let mut ranges = REMAP_RANGES.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(last) = ranges.last_mut()
            && last.1 == at
        {
            last.1 = end;
        } else if ranges.len() < 65536 {
            ranges.push((at, end));
        } else {
            PARTIAL_ALL_DIRTY.store(true, std::sync::atomic::Ordering::Release);
            ranges.clear();
        }
    }
    PARTIAL_HAS_REMAPS.store(true, std::sync::atomic::Ordering::Release);
}

pub(crate) fn drain_remap_partial() {
    if !PARTIAL_HAS_REMAPS.swap(false, std::sync::atomic::Ordering::AcqRel) {
        return;
    }
    let all_dirty = PARTIAL_ALL_DIRTY.swap(false, std::sync::atomic::Ordering::AcqRel);
    let mut ranges = {
        let mut guard = REMAP_RANGES.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut *guard)
    };
    let mut partial = PARTIAL_FILLED.lock().unwrap_or_else(|e| e.into_inner());
    if partial.is_empty() {
        return;
    }
    if all_dirty {
        for v in partial.values_mut() {
            if !v.dirty {
                v.dirty = true;
                PARTIAL_DIRTY.fetch_add(1, std::sync::atomic::Ordering::Release);
            }
        }
        return;
    }
    if ranges.is_empty() {
        return;
    }
    ranges.sort_unstable();
    let mut merged: Vec<(u64, u64)> = Vec::with_capacity(ranges.len().min(4096));
    for (s, e) in ranges {
        if let Some(last) = merged.last_mut()
            && s <= last.1
        {
            last.1 = last.1.max(e);
        } else {
            merged.push((s, e));
        }
    }
    for v in partial.values_mut() {
        if v.dirty {
            continue;
        }
        let tex_end = v.mem.saturating_add(v.size);
        let idx = merged.partition_point(|&(s, _)| s < tex_end);
        if idx > 0 && merged[idx - 1].1 > v.mem {
            v.dirty = true;
            PARTIAL_DIRTY.fetch_add(1, std::sync::atomic::Ordering::Release);
        }
    }
}

const UPLOAD_ARENA_BYTES: u64 = 32 << 20;

struct UploadArena {
    buffer: Option<victory_metal::Buffer>,
    mem: *mut u8,
    capacity: u64,
    cursor: u64,
}

impl Drop for UploadArena {
    fn drop(&mut self) {
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
        // Release the Metal buffer wrapper before freeing the backing memory.
        self.buffer.take();
        if !self.mem.is_null() {
            // SAFETY: allocated by VirtualAlloc in UploadArena::new.
            unsafe { VirtualFree(self.mem.cast(), 0, MEM_RELEASE) };
            self.mem = std::ptr::null_mut();
        }
    }
}

struct PendingCopy {
    texture: victory_metal::texture::Texture,
    offset: u64,
    row: u32,
    image: u32,
    size: [u64; 3],
    slice: u32,
    mip: u32,
}

/// Reusable CPU-detile staging arena and queued texture blits flushed in one command buffer.
#[derive(Default)]
pub(crate) struct PendingUploads {
    arena: Option<UploadArena>,
    copies: Vec<PendingCopy>,
}

// SAFETY: only accessed under `MetalBackend::pending_uploads`.
unsafe impl Send for PendingUploads {}

impl PendingUploads {
    fn ensure_arena(&mut self, device: &victory_metal::Device) -> Option<&mut UploadArena> {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        if self.arena.is_none() {
            // SAFETY: fresh page-aligned 32 MiB upload arena freed on Drop.
            let mem = unsafe { VirtualAlloc(std::ptr::null(), UPLOAD_ARENA_BYTES as usize, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
            if mem.is_null() {
                return None;
            }
            // SAFETY: kept alive inside `UploadArena` until `Drop`.
            let Ok(buffer) = (unsafe { device.wrap(mem, UPLOAD_ARENA_BYTES) }) else {
                unsafe { VirtualFree(mem, 0, MEM_RELEASE) };
                return None;
            };
            self.arena = Some(UploadArena {
                buffer: Some(buffer),
                mem: mem.cast(),
                capacity: UPLOAD_ARENA_BYTES,
                cursor: 0,
            });
        }
        self.arena.as_mut()
    }

    fn flush(&mut self, queue: &victory_metal::Queue) -> bool {
        if self.copies.is_empty() {
            return true;
        }
        let succeeded = if let Some(arena) = &mut self.arena
            && let Some(buf) = &arena.buffer
            && let Ok(cb) = queue.command_buffer()
            && let Ok(mut blit) = cb.blit_encoder()
        {
            for c in &self.copies {
                blit.copy_from_buffer_to_texture(buf, c.offset, c.row, c.image, c.size, &c.texture, c.slice, c.mip, [0, 0, 0]);
            }
            blit.finish();
            super::metal::submit_checked(&cb, &[], true, "texture uploads").is_ok()
        } else {
            false
        };
        if !succeeded {
            return false;
        }
        self.copies.clear();
        if let Some(arena) = &mut self.arena {
            arena.cursor = 0;
        }
        true
    }
}

impl MetalBackend {
    pub(crate) fn flush_uploads(&self) -> bool {
        if self.uploads_pending.load(std::sync::atomic::Ordering::Acquire) == 0 {
            return true;
        }
        let _split = super::metal_split::scope(super::metal_split::B::Texture);
        let mut uploads = self.pending_uploads.lock().unwrap_or_else(|e| e.into_inner());
        if !uploads.flush(&self.queue) {
            super::metal::stop_submissions("texture upload could not complete");
            return false;
        }
        self.uploads_pending.store(0, std::sync::atomic::Ordering::Release);
        true
    }

    /// Marks `key` as a dirty partly filled texture at `mem` (tests).
    #[cfg(test)]
    pub(super) fn mark_partial_dirty_for_test(key: usize, mem: u64) {
        PARTIAL_FILLED.lock().unwrap().insert(key, PartialEntry { mem, size: 4096, first_mip: 1, dirty: true });
        PARTIAL_DIRTY.fetch_add(1, std::sync::atomic::Ordering::Release);
    }

    fn maybe_refill_partial(&self, key: usize) {
        if PARTIAL_DIRTY.load(std::sync::atomic::Ordering::Acquire) == 0 {
            return;
        }
        let entry = {
            let mut partial = PARTIAL_FILLED.lock().unwrap_or_else(|e| e.into_inner());
            partial.get_mut(&key).and_then(|v| {
                if v.dirty {
                    v.dirty = false;
                    PARTIAL_DIRTY.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
                    Some((v.mem, v.first_mip))
                } else {
                    None
                }
            })
        };
        let Some((mem, prev_first)) = entry else { return };
        if mem == 0 {
            return;
        }
        let Some(Some(t)) = self.textures.lock().unwrap_or_else(|e| e.into_inner()).get(&key).cloned() else { return };
        let first = self.fill(&t, mem as *const u8, prev_first);
        if first < prev_first {
            let mut partial = PARTIAL_FILLED.lock().unwrap_or_else(|e| e.into_inner());
            if first == 0 {
                if matches!(partial.remove(&key), Some(e) if e.dirty) {
                    PARTIAL_DIRTY.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
                }
            } else if let Some(v) = partial.get_mut(&key) {
                v.first_mip = first;
            }
        }
    }

    /// The Metal texture of title texture `r`, made (and for title-filled
    /// textures, filled) on first use.
    pub(crate) fn texture_for(&self, r: This) -> Option<Arc<MetalTexture>> {
        let key = r as usize;
        super::metal::exec_compute::external_phase_detail(63);
        // Unlock before the refill: it locks `textures` again, and a guard
        // in an `if let` scrutinee lives through the then-block (edition
        // 2024 too). Held there, a dirty partly filled texture deadlocked
        // this thread on itself: the silent freezes of 2026-11-28
        // (stage-r-stall1/3/5, stage-r-ab-learn*), during captures, draws
        // and the loading screen.
        let lookup = || self.textures.lock().unwrap_or_else(|e| e.into_inner()).get(&key).cloned();
        let cached = if let Some(cached) = lookup() {
            cached
        } else {
            super::metal::exec_compute::external_phase_detail(64);
            let (texture, reused) = self.texture_allocations.with(key, || {
                if let Some(cached) = lookup() {
                    return (cached, true);
                }
                super::metal::exec_compute::external_phase_detail(65);
                let (made, partial) = match self.make_texture(r) {
                    Some((texture, partial)) => (Some(Arc::new(texture)), partial),
                    None => (None, None),
                };
                self.textures.lock().unwrap_or_else(|e| e.into_inner()).insert(key, made.clone());
                if let Some(pending) = partial {
                    // Publish the texture first: a concurrent refill must not
                    // consume its dirty mark before the texture is visible.
                    let mut entries = PARTIAL_FILLED.lock().unwrap_or_else(|e| e.into_inner());
                    let after = crate::watch::mapping_snapshot(pending.entry.mem as usize, pending.entry.size as usize);
                    texture_partial_state::register(
                        &mut entries,
                        &PARTIAL_DIRTY,
                        key,
                        pending.entry,
                        pending.mapping_before_fill.as_ref(),
                        after.as_ref(),
                    );
                }
                (made, false)
            });
            if !reused {
                return texture;
            }
            texture
        };
        if let Some(t) = &cached {
            super::metal::exec_compute::external_phase_detail(66);
            self.maybe_refill_partial(key);
            super::metal::exec_compute::external_phase_detail(67);
            self.tvm_bind(t, key);
        }
        cached
    }

    /// TVM bind-side check: record the bind; when the lazy gate is on and the
    /// record is dirty and settled, refill here. Off by default: record-only
    /// otherwise, the legacy `recheck` scan keeps refreshing copies.
    fn tvm_bind(&self, t: &Arc<MetalTexture>, resource: usize) {
        let handle = t.texture.handle() as usize;
        let Some(shape) = texture_version::record_shape(handle) else {
            return;
        };
        let frame = crate::frame::current();
        let now = recheck::memory_now(shape.memory, shape.bytes);
        match texture_version::bind_check(handle, resource, &shape, frame, now) {
            BindDecision::RefillCandidate if texture_version::lazy_refill_enabled() => {
                let _idle = crate::backend::metal_exec::gpu_idle_for_wiring();
                self.fill(t, shape.memory as *const u8, t.mips);
                if let Some(fp) = recheck::memory_now(shape.memory, shape.bytes) {
                    texture_version::report_refill(handle, fp);
                }
            }
            _ => {}
        }
    }

    fn make_texture(&self, r: This) -> Option<(MetalTexture, Option<PendingPartial>)> {
        super::metal::exec_compute::external_phase_detail(70);
        let Some((memory, d)) = texture_memory(r) else {
            fail("not a texture", None, None);
            return None;
        };
        super::metal::exec_compute::external_phase_detail(71);
        if let Some(t) = self.alias_texture(r, &d) {
            return Some((t, None));
        }
        let fmt = if d.flags & (RENDER_TARGET | UNORDERED) != 0 {
            crate::resource::target_format(crate::resource::pc_format(d.format))
        } else {
            d.format
        };
        let Some(pixel) = pixel_format(fmt) else {
            fail("no pixel format", Some(&d), None);
            return None;
        };
        // A texture the title may use as a depth target gets a depth format
        // (its typeless or colour format says only the size): Metal takes
        // only depth formats as depth attachments (a colour one there is a
        // GPU fault). Shaders still read it, depth sampling into red.
        // Not for one shaders also write: a depth view uses a companion.
        let pixel = if d.flags & DEPTH != 0 && d.flags & UNORDERED == 0 { depth_pixel(d.format).unwrap_or(pixel) } else { pixel };
        let mips = u32::from(d.mip_levels.max(1));
        // Metal Shader Converter lowers DXIL 1D textures to height-one 2D.
        let (type_, depth, slices) = match d.dimension {
            TEXTURE_3D => (WMTTextureType::WMTTextureType3D, u32::from(d.depth_or_array_size.max(1)), 1),
            _ if d.sample_count > 1 => (WMTTextureType::WMTTextureType2DMultisample, 1, 1),
            _ if d.depth_or_array_size > 1 => (WMTTextureType::WMTTextureType2DArray, 1, u32::from(d.depth_or_array_size)),
            _ => (WMTTextureType::WMTTextureType2D, 1, 1),
        };
        // shader read | shader write | render target | pixel format view
        let mut usage = 1 | 0x10;
        if d.flags & UNORDERED != 0 {
            usage |= 2;
        }
        if d.flags & (RENDER_TARGET | DEPTH) != 0 {
            usage |= 4;
        }
        let Ok(width) = u32::try_from(d.width) else {
            fail("width", Some(&d), None);
            return None;
        };
        let desc = TextureDescriptor {
            pixel_format: pixel,
            width,
            height: if d.dimension == TEXTURE_1D { 1 } else { d.height.max(1) },
            depth,
            array_length: slices,
            type_,
            mipmap_level_count: mips,
            sample_count: d.sample_count.max(1),
            usage: WMTTextureUsage(usage as _),
            options: sys::WMTResourceOptions(0x20), // storage mode private
        };
        let _pool = victory_metal::Pool::new();
        super::metal::exec_compute::external_phase_detail(72);
        let texture = match self.device.new_texture(&desc) {
            Ok(t) => t,
            Err(e) => {
                tracing::debug!(error = %e, "newTexture");
                fail("newTexture failed", Some(&d), None);
                return None;
            }
        };
        // Shaders reach it through argument buffers (its gpuResourceID):
        // it must be resident, as title memory is (T4 §3.6).
        super::metal::exec_compute::external_phase_detail(73);
        self.add_resident(&[texture.handle()]);
        // T1.5 slice A (Deya012@1a1903ca): charge the texture entity budget
        // from the real Metal allocation size when the shim reports it, else
        // the title/nominal console layout size. The device-level census
        // (slice C) is the authoritative process-wide Metal allocated figure.
        super::metal::exec_compute::external_phase_detail(74);
        let backend_bytes = texture.allocated_size().unwrap_or(0);
        let title_bytes = texture_layout(&d)
            .and_then(|l| l.planes.first().map(|p| p.layout.size as u64))
            .unwrap_or(0);
        let bytes = super::metal_texture_budget::held_bytes(backend_bytes, title_bytes);
        let tiled_size = texture_layout(&d)
            .and_then(|l| l.planes.first().map(|p| p.layout.size))
            .unwrap_or(0);
        let twin = if super::metal_depth::StencilTwin::wanted(&d, pixel) {
            match super::metal_depth::StencilTwin::new(&self.device, &texture, &d, mips, slices) {
                Ok(twin) => {
                    self.add_resident(&twin.handles());
                    Some(Arc::new(twin))
                }
                Err(e) => {
                    tracing::debug!(error = %e, "stencil twin");
                    fail("no stencil twin", Some(&d), None);
                    None
                }
            }
        } else {
            None
        };
        let t = MetalTexture {
            _parent: None,
            texture,
            pixel,
            desc: d,
            mips,
            slices,
            bytes,
            companion: Default::default(),
            twin,
        };
        self.note_texture_created(bytes);
        let mut partial = None;
        if d.flags & (RENDER_TARGET | DEPTH | UNORDERED) == 0 {
            let mapping_before_fill = crate::watch::mapping_snapshot(memory as usize, tiled_size as usize);
            super::metal::exec_compute::external_phase_detail(75);
            let first = self.fill(&t, memory, t.mips);
            super::metal::exec_compute::external_phase_detail(76);
            FILLED.lock().unwrap_or_else(|e| e.into_inner()).insert(memory as usize, r as usize);
            if first > 0 && tiled_size > 0 {
                partial = Some(PendingPartial {
                    entry: PartialEntry {
                        mem: memory as u64,
                        size: tiled_size,
                        first_mip: first,
                        dirty: false,
                    },
                    mapping_before_fill,
                });
            }
        }
        Some((t, partial))
    }

    /// A texture the title placed, in another format, in the memory of a
    /// texture shaders write ([`crate::resource::alias_of`]): a view of
    /// that texture's Metal texture in this one's format, so it shows what
    /// the shaders wrote. Without it the two are two Metal textures, and
    /// this one is filled from title memory, which nothing writes: the
    /// title packs its bounced light as R9G9B9E5 into R32_UINT textures
    /// with compute shaders and the lighting pass samples it through
    /// R9G9B9E5 textures placed at their addresses; read as zeros, all
    /// light on geometry near the camera at night was exactly 0 (frame
    /// 1115, `NEARLIGHT-C`). The D3D12 path copies on the host instead
    /// (`crate::texture::alias`).
    fn alias_texture(&self, r: This, d: &ResourceDesc) -> Option<MetalTexture> {
        super::metal::exec_compute::external_phase_detail(77);
        let source = crate::resource::alias_of(r)?;
        let pixel = pixel_format(d.format)?;
        // The writer's own Metal texture (it is no alias itself: it is not
        // filled by the title).
        super::metal::exec_compute::external_phase_detail(78);
        let s = self.texture_for(source)?;
        let type_ = match d.dimension {
            TEXTURE_3D => WMTTextureType::WMTTextureType3D,
            _ if d.depth_or_array_size > 1 => WMTTextureType::WMTTextureType2DArray,
            _ => WMTTextureType::WMTTextureType2D,
        };
        super::metal::exec_compute::external_phase_detail(79);
        let Some(alias) = MetalTexture::alias_view_of(s.clone(), *d, pixel, type_) else {
            fail("alias view", Some(d), None);
            return None;
        };
        self.add_resident(&[alias.texture.handle()]);
        static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        if n <= 16 || n.is_power_of_two() {
            tracing::info!(
                n,
                format = d.format,
                pixel = pixel.0,
                source_pixel = s.pixel.0,
                width = d.width,
                height = d.height,
                "Metal: a texture placed over a shader-written one is a view of it"
            );
        }
        Some(alias)
    }

    /// The title rewrote the memory of a title-filled texture (the D3D12
    /// path found it changed when a list sampled it): fills its Metal copy
    /// again.
    pub(crate) fn refill_memory(&self, memory: *const u8) {
        let Some(r) = FILLED.lock().unwrap_or_else(|e| e.into_inner()).get(&(memory as usize)).copied() else { return };
        let Some(Some(t)) = self.textures.lock().unwrap_or_else(|e| e.into_inner()).get(&r).cloned() else { return };
        static COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        if n.is_power_of_two() {
            tracing::info!(refills = n, "Metal textures filled again from title memory");
        }
        // TVM: title re-staged this memory (CPU stream write) before the refill.
        texture_version::mark_dirty(t.texture.handle() as usize, WriterClass::CpuStream, memory as u64);
        let first = self.fill(&t, memory, t.mips);
        let mut partial = PARTIAL_FILLED.lock().unwrap_or_else(|e| e.into_inner());
        if first == 0 {
            if matches!(partial.remove(&r), Some(e) if e.dirty) {
                PARTIAL_DIRTY.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
            }
        } else if let Some(v) = partial.get_mut(&r) {
            v.first_mip = first;
        }
    }

    /// Detiles a title-filled texture's console memory into it (`first_mip..prev_first_mip`
    /// across slices of plane 0). Small CPU-detiled uploads batch into the shared upload arena;
    /// large/GPU-detiled uploads snapshot title memory out of `MAPPING.read()` first.
    /// Returns the finest mip filled (or `prev_first_mip` if nothing new was committed).
    fn fill(&self, t: &MetalTexture, memory: *const u8, prev_first_mip: u32) -> u32 {
        self.fill_checked(t, memory, prev_first_mip, None)
    }

    /// A recheck refill only uploads a snapshot whose sampled fingerprint settled.
    fn fill_checked(&self, t: &MetalTexture, memory: *const u8, prev_first_mip: u32, expected: Option<(u64, [u8; 16])>) -> u32 {
        use std::cell::RefCell;
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        super::metal::exec_compute::external_phase_detail(80);
        thread_local! {
            static TILE_SCRATCH: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
        }
        let Some(layout) = texture_layout(&t.desc) else { return prev_first_mip };
        let Some(plane) = layout.planes.first() else { return prev_first_mip };
        let layout = &plane.layout;
        if !layout.addressable() {
            return prev_first_mip;
        }
        let Some(props) = format_props(crate::resource::pc_format(t.desc.format) as i32) else { return prev_first_mip };
        let (bw, bh, bytes) = (props.block_width.max(1), props.block_height.max(1), props.block_size_bytes);
        let tiled_size = layout.size;
        if bytes == 0 || tiled_size == 0 || prev_first_mip == 0 {
            return prev_first_mip;
        }
        let (first_mip, read_bytes) = {
            super::metal::exec_compute::external_phase_detail(81);
            let _reading = crate::watch::title_memory_reading_range(memory as usize, tiled_size as usize);
            super::metal::exec_compute::external_phase_detail(82);
            let committed = victory_metal::chunks::committed_extent(memory as u64, tiled_size);
            let Some(first_mip) = (0..t.mips).find(|&m| layout.bytes_from(m) <= committed) else {
                return prev_first_mip;
            };
            if first_mip >= prev_first_mip {
                return prev_first_mip;
            }
            (first_mip, layout.bytes_from(first_mip))
        };
        let w = u64::from(t.desc.width as u32);
        let h = if t.desc.dimension == TEXTURE_1D { 1 } else { u64::from(t.desc.height.max(1)) };
        let d3 = if t.desc.dimension == TEXTURE_3D { u64::from(t.desc.depth_or_array_size.max(1)) } else { 1 };
        let mut plan = Vec::new();
        let mut total = 0u64;
        for slice in 0..t.slices {
            for mip in first_mip..prev_first_mip {
                let mw = (w >> mip).max(1).div_ceil(u64::from(bw));
                let mh = (h >> mip).max(1).div_ceil(u64::from(bh));
                let md = (d3 >> mip).max(1);
                let row = mw * u64::from(bytes);
                let image = row * mh;
                plan.push((slice, mip, total, row, image, md, [(w >> mip).max(1), (h >> mip).max(1), md]));
                total += (image * md).next_multiple_of(256);
            }
        }
        static MIN_BYTES: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let min_bytes = *MIN_BYTES.get_or_init(|| {
            std::env::var("VICTORY_METAL_GPU_DETILE_MIN_KB").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(4096) << 10
        });
        let worth_gpu = read_bytes >= min_bytes && layout.desc.swizzle.0 != 0;
        // Fast batched path: snapshot title memory under the reading lock, then detile directly
        // into the reusable 32 MiB upload arena without VirtualAlloc or blocking on cb.wait().
        if !worth_gpu && total <= (16 << 20) {
            return TILE_SCRATCH.with(|scratch| {
                let mut scratch = scratch.borrow_mut();
                scratch.resize(read_bytes as usize, 0);
                {
                    super::metal::exec_compute::external_phase_detail(83);
                    let _reading = crate::watch::title_memory_reading_range(memory as usize, read_bytes as usize);
                    if victory_metal::chunks::committed_extent(memory as u64, read_bytes) < read_bytes {
                        return prev_first_mip;
                    }
                    // SAFETY: verified committed and guarded against remapping.
                    super::metal::exec_compute::external_phase_detail(84);
                    unsafe { std::ptr::copy_nonoverlapping(memory, scratch.as_mut_ptr(), read_bytes as usize) };
                }
                if !super::texture_recheck_state::snapshot_matches(expected, &scratch) {
                    return prev_first_mip;
                }
                let need = total.next_multiple_of(256);
                super::metal::exec_compute::external_phase_detail(85);
                let mut uploads = self.pending_uploads.lock().unwrap_or_else(|e| e.into_inner());
                if uploads.arena.as_ref().is_some_and(|a| a.cursor + need > a.capacity) {
                    super::metal::exec_compute::external_phase_detail(86);
                    if !uploads.flush(&self.queue) {
                        super::metal::stop_submissions("texture upload arena could not flush");
                        return prev_first_mip;
                    }
                    self.uploads_pending.store(0, std::sync::atomic::Ordering::Release);
                }
                let Some(arena) = uploads.ensure_arena(&self.device) else { return prev_first_mip };
                let base = arena.cursor;
                let dst_ptr = arena.mem;
                let mut batch_copies = Vec::with_capacity(plan.len());
                super::metal::exec_compute::external_phase_detail(87);
                for &(slice, mip, at, row, image, md, size3) in &plan {
                    let offset = base + at;
                    let len = (image * md) as usize;
                    // SAFETY: `[offset .. offset + len)` is exclusively in `arena.mem` under `pending_uploads`.
                    let linear = unsafe { std::slice::from_raw_parts_mut(dst_ptr.add(offset as usize), len) };
                    if layout.detile(&scratch, mip, slice, linear, row as usize, image as usize).is_err() {
                        return prev_first_mip;
                    }
                    batch_copies.push(PendingCopy {
                        texture: t.texture.clone(),
                        offset,
                        row: row as u32,
                        image: image as u32,
                        size: size3,
                        slice,
                        mip,
                    });
                }
                arena.cursor = base + need;
                uploads.copies.extend(batch_copies);
                self.uploads_pending.fetch_add(1, std::sync::atomic::Ordering::Release);
                drop(uploads);
                super::metal::exec_compute::external_phase_detail(90);
                recheck::note_fill(t, memory as u64, &scratch[..]);
                tvm_note_fill(t, memory as u64, &scratch[..]);
                #[cfg(feature = "diagnostics")]
                stale::note_fill(t, memory as u64, &scratch[..]);
                first_mip
            });
        }

        // Large / GPU-detile path: snapshot into page-aligned source outside MAPPING.read(),
        // then run GPU detile + blit in one command buffer completely unlocked from title memory.
        let src_size = (read_bytes as usize).next_multiple_of(64 << 10);
        // SAFETY: temporary snapshot buffer freed below.
        let src_mem = unsafe { VirtualAlloc(std::ptr::null(), src_size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        if src_mem.is_null() {
            return prev_first_mip;
        }
        {
            super::metal::exec_compute::external_phase_detail(88);
            let _reading = crate::watch::title_memory_reading_range(memory as usize, read_bytes as usize);
            if victory_metal::chunks::committed_extent(memory as u64, read_bytes) < read_bytes {
                // SAFETY: ours.
                unsafe { VirtualFree(src_mem, 0, MEM_RELEASE) };
                return prev_first_mip;
            }
            // SAFETY: verified committed and guarded against remapping.
            unsafe { std::ptr::copy_nonoverlapping(memory, src_mem.cast::<u8>(), read_bytes as usize) };
        }
        let size = total.next_multiple_of(64 << 10) as usize;
        // SAFETY: a fresh allocation, released below after the GPU is done.
        let staging = unsafe { VirtualAlloc(std::ptr::null(), size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        if staging.is_null() {
            unsafe { VirtualFree(src_mem, 0, MEM_RELEASE) };
            return prev_first_mip;
        }
        let _pool = victory_metal::Pool::new();
        // SAFETY: the snapshot and staging memory live until the command buffer is waited for.
        let Ok(src_buf) = (unsafe { self.device.wrap(src_mem, src_size as u64) }) else {
            unsafe { VirtualFree(staging, 0, MEM_RELEASE) };
            unsafe { VirtualFree(src_mem, 0, MEM_RELEASE) };
            return prev_first_mip;
        };
        let Ok(buffer) = (unsafe { self.device.wrap(staging, size as u64) }) else {
            drop(src_buf);
            unsafe { VirtualFree(staging, 0, MEM_RELEASE) };
            unsafe { VirtualFree(src_mem, 0, MEM_RELEASE) };
            return prev_first_mip;
        };
        let detiler = if worth_gpu { self.detiler() } else { None };
        let params: Vec<Option<super::metal_detile::Params>> = plan
            .iter()
            .map(|&(slice, mip, ..)| {
                detiler.and_then(|_| super::metal_detile::kernel_params(layout, mip, slice))
            })
            .collect();
        let mut steps = Vec::new();
        if let Some(d) = detiler {
            for (&(_, _, at, ..), p) in plan.iter().zip(&params) {
                if let Some(p) = p {
                    d.encode(&mut steps, &src_buf, 0, &buffer, at, p);
                }
            }
        }
        // SAFETY: committed above; snapshot covers `read_bytes`.
        let tiled = unsafe { std::slice::from_raw_parts(src_mem.cast::<u8>(), read_bytes as usize) };
        if !super::texture_recheck_state::snapshot_matches(expected, tiled) {
            drop(steps);
            drop(buffer);
            drop(src_buf);
            unsafe { VirtualFree(staging, 0, MEM_RELEASE) };
            unsafe { VirtualFree(src_mem, 0, MEM_RELEASE) };
            return prev_first_mip;
        }
        // SAFETY: committed above; the GPU writes other ranges of it.
        let linear = unsafe { std::slice::from_raw_parts_mut(staging.cast::<u8>(), size) };
        for (&(slice, mip, at, row, image, md, _), p) in plan.iter().zip(&params) {
            if p.is_some() {
                continue;
            }
            let end = (at + image * md) as usize;
            if layout.detile(tiled, mip, slice, &mut linear[at as usize..end], row as usize, image as usize).is_err() {
                drop(steps);
                drop(buffer);
                drop(src_buf);
                unsafe { VirtualFree(staging, 0, MEM_RELEASE) };
                unsafe { VirtualFree(src_mem, 0, MEM_RELEASE) };
                return prev_first_mip;
            }
        }
        super::metal::exec_compute::external_phase_detail(89);
        let uploaded = if let Ok(cb) = self.queue.command_buffer() {
            let detiled = steps.is_empty() || cb.compute(&steps).is_ok();
            if detiled && let Ok(mut blit) = cb.blit_encoder() {
                for &(slice, mip, at, row, image, _md, size3) in &plan {
                    blit.copy_from_buffer_to_texture(&buffer, at, row as u32, image as u32, size3, &t.texture, slice, mip, [0, 0, 0]);
                }
                blit.finish();
                super::metal::submit_checked(&cb, &[], true, "texture detile and upload").is_ok()
            } else {
                false
            }
        } else {
            false
        };
        if uploaded {
            recheck::note_fill(t, memory as u64, tiled);
            tvm_note_fill(t, memory as u64, tiled);
            #[cfg(feature = "diagnostics")]
            stale::note_fill(t, memory as u64, tiled);
        }
        drop(buffer);
        drop(src_buf);
        // SAFETY: the GPU is done with both allocations.
        unsafe { VirtualFree(staging, 0, MEM_RELEASE) };
        unsafe { VirtualFree(src_mem, 0, MEM_RELEASE) };
        if uploaded {
            first_mip
        } else {
            super::metal::stop_submissions("texture detile or upload could not complete");
            prev_first_mip
        }
    }

    /// The entry of a texture view: `words` is the D3D12 SRV (or, with
    /// `unordered`, UAV) description, or `None` for the whole texture.
    pub(crate) fn texture_entry(&self, r: This, words: Option<&[u32]>, unordered: bool) -> Option<DescriptorEntry> {
        if r.is_null() {
            return self.null_texture(words, unordered);
        }
        let mut key_words = [u32::MAX; 10];
        if let Some(w) = words {
            for (k, v) in key_words.iter_mut().zip(w) {
                *k = *v;
            }
        }
        let key = (r as usize, key_words, unordered);
        if unordered {
            super::metal_draw::note_write(r as usize, 5);
        }
        super::metal::exec_compute::external_phase_detail(60);
        self.maybe_refill_partial(r as usize);
        self.cached_texture_entry(key, || {
            let t = self.texture_for(r)?;
            if unordered {
                // TVM: shader UAV write through this texture view.
                texture_version::mark_dirty(t.texture.handle() as usize, WriterClass::GpuUav, r as u64);
            }
            super::metal::exec_compute::external_phase_detail(68);
            self.make_entry_or_sink(&t, words, unordered)
        })
    }

    fn cached_texture_entry(
        &self,
        key: TextureViewKey,
        allocate: impl FnOnce() -> Option<(victory_metal::Object, DescriptorEntry)>,
    ) -> Option<DescriptorEntry> {
        let lookup = || self.views.lock().unwrap_or_else(|e| e.into_inner()).get(&key).map(|(_, entry)| *entry);
        super::metal::exec_compute::external_phase_detail(61);
        if let Some(entry) = lookup() {
            return Some(entry);
        }
        super::metal::exec_compute::external_phase_detail(62);
        self.view_allocations.with(key, || {
            if let Some(entry) = lookup() {
                return Some(entry);
            }
            let (view, entry) = allocate()?;
            self.views.lock().unwrap_or_else(|e| e.into_inner()).insert(key, (view, entry));
            Some(entry)
        })
    }

    fn make_entry_or_sink(&self, t: &MetalTexture, words: Option<&[u32]>, unordered: bool) -> Option<(victory_metal::Object, DescriptorEntry)> {
        if let Some(w) = words.filter(|w| unordered && partial_3d_uav(w, t)) {
            return self.allocate_partial_3d_uav(t, w);
        }
        make_texture_entry(t, words, unordered)
    }

    /// Staging 3D texture for a partial-W-range 3D UAV: Metal 3D texture views
    /// can select a mip level but not a depth slice range, so we copy
    /// `[FirstWSlice .. FirstWSlice + WSize)` of `MipSlice` into a dedicated
    /// 3D texture of that depth. Writes stay isolated to the staging texture.
    fn allocate_partial_3d_uav(&self, t: &MetalTexture, w: &[u32]) -> Option<(victory_metal::Object, DescriptorEntry)> {
        let format = view_format(t, w[0]);
        let mip = w[2];
        if mip >= t.mips {
            fail("partial 3D UAV mip out of range", Some(&t.desc), Some(w));
            return self.allocate_null_texture(Some(w), WMTTextureType::WMTTextureType3D, 1, format);
        }
        let depth = u32::from(t.desc.depth_or_array_size).checked_shr(mip).unwrap_or(0).max(1);
        let first_w = w[3];
        if first_w >= depth || w[4] == 0 {
            fail("partial 3D UAV W range empty", Some(&t.desc), Some(w));
            return self.allocate_null_texture(Some(w), WMTTextureType::WMTTextureType3D, 1, format);
        }
        let w_size = if w[4] == u32::MAX { depth - first_w } else { w[4].min(depth - first_w) };
        let mw = (t.desc.width as u32 >> mip).max(1);
        let mh = (t.desc.height >> mip).max(1);
        let desc = TextureDescriptor {
            pixel_format: t.pixel,
            width: mw,
            height: mh,
            depth: w_size,
            array_length: 1,
            type_: WMTTextureType::WMTTextureType3D,
            mipmap_level_count: 1,
            sample_count: 1,
            usage: WMTTextureUsage(1 | 2 | 0x10),
            options: sys::WMTResourceOptions(0x20),
        };
        let _pool = victory_metal::Pool::new();
        let staging = match self.device.new_texture(&desc) {
            Ok(s) => s,
            Err(_) => {
                fail("partial 3D UAV staging texture", Some(&t.desc), Some(w));
                return None;
            }
        };
        let cb = self.queue.command_buffer().ok()?;
        let mut blit = cb.blit_encoder().ok()?;
        blit.copy_from_texture_to_texture(
            &t.texture,
            0,
            mip,
            [0, 0, u64::from(first_w)],
            [u64::from(mw), u64::from(mh), u64::from(w_size)],
            &staging,
            0,
            0,
            [0, 0, 0],
        );
        blit.finish();
        super::metal::submit_checked(&cb, &[], true, "partial texture upload").ok()?;
        if format == t.pixel {
            let id = staging.gpu_resource_id();
            if id == 0 {
                fail("partial 3D UAV staging id", Some(&t.desc), Some(w));
                return None;
            }
            self.add_resident(&[staging.handle()]);
            return Some((staging.into_object(), DescriptorEntry::texture(id, 0.0, 0)));
        }
        let mut id = 0u64;
        // SAFETY: `staging` is a live 3D texture with PixelFormatView usage; the view retains it.
        let view = unsafe {
            sys::MTLTexture_newTextureView(
                staging.handle(),
                format,
                WMTTextureType::WMTTextureType3D,
                0,
                1,
                0,
                1,
                identity(),
                &mut id,
            )
        };
        let Some(view) = victory_metal::Object::adopt(view) else {
            fail("partial 3D UAV staging view failed", Some(&t.desc), Some(w));
            return None;
        };
        if id == 0 {
            id = view.gpu_resource_id();
        }
        if id == 0 {
            fail("partial 3D UAV staging view id", Some(&t.desc), Some(w));
            return None;
        }
        self.add_resident(&[staging.handle()]);
        Some((view, DescriptorEntry::texture(id, 0.0, 0)))
    }
}

pub(in crate::backend) fn make_texture_entry(t: &MetalTexture, words: Option<&[u32]>, unordered: bool) -> Option<(victory_metal::Object, DescriptorEntry)> {
    // Shaders see a twinned depth-stencil texture only through its twins.
    if let Some(twin) = &t.twin {
        return twin.entry(words, unordered);
    }
    let (format, type_, levels, slices, swizzle, min_lod, green_stencil) = match words {
        None => (t.pixel, None, (0, t.mips), (0, t.slices), identity(), 0.0, false),
        Some(w) => {
            let Some(v) = (if unordered { uav_view(w, t) } else { srv_view(w, t) }) else {
                fail(if unordered { "UAV description" } else { "SRV description" }, Some(&t.desc), Some(w));
                return None;
            };
            // Plane slice of 2D (dimension 4) and 2D array (5) SRVs.
            let plane = match (unordered, w.get(1)) {
                (false, Some(4)) => w.get(6).copied().unwrap_or(0),
                (false, Some(5)) => w.get(8).copied().unwrap_or(0),
                _ => 0,
            };
            let format = view_format_plane(t, w[0], plane);
            // D3D's G8 stencil views read stencil in green; Metal's stencil
            // formats give it in red: copy red to green.
            let green_stencil = matches!(format, WMTPixelFormat::WMTPixelFormatX32_Stencil8 | WMTPixelFormat::WMTPixelFormatX24_Stencil8)
                && g8_stencil(w[0]);
            let swizzle = if green_stencil { stencil_in_green() } else { v.swizzle };
            (format, v.type_, v.levels, v.slices, swizzle, v.min_lod, green_stencil)
        }
    };
    let type_ = type_.unwrap_or_else(|| base_type(t));
    let levels = (levels.0.min(t.mips - 1), levels.1.min(t.mips - levels.0.min(t.mips - 1)).max(1));
    // D3D12 ResourceMinLODClamp is relative to resource mip 0; Metal views rebase mip 0 to levels.0.
    let min_lod = (min_lod - levels.0 as f32).max(0.0);
    let slices = (slices.0.min(t.slices - 1), slices.1.min(t.slices - slices.0.min(t.slices - 1)).max(1));
    let type_ = view_type(t, type_, slices.1);
    // No swizzle on depth formats (not something to risk an assertion on),
    // except stencil in green on stencil views (allowed; checked on M1).
    let swizzle = if is_depth_pixel(format.0) && !green_stencil { identity() } else { swizzle };
    let swizzle = if format == WMTPixelFormat::WMTPixelFormatABGR4Unorm { abgr4_as_b4g4r4a4(swizzle) } else { swizzle };
    let mut id = 0u64;
    let _pool = victory_metal::Pool::new();
    // SAFETY: a live texture; the view is kept below.
    let view = unsafe {
        sys::MTLTexture_newTextureView(
            t.texture.handle(),
            format,
            type_,
            levels.0 as u16,
            levels.1 as u16,
            slices.0 as u16,
            slices.1 as u16,
            swizzle,
            &mut id,
        )
    };
    let Some(view) = victory_metal::Object::adopt(view) else {
        fail("newTextureView failed", Some(&t.desc), words);
        return None;
    };
    if id == 0 {
        id = view.gpu_resource_id();
    }
    if id == 0 {
        fail("no gpuResourceID", Some(&t.desc), words);
        return None;
    }
    let entry = DescriptorEntry::texture(id, min_lod, 0);
    Some((view, entry))
}

#[cfg(test)]
mod descriptor_coverage;

impl MetalBackend {
    /// A null view (D3D12 reads zeros, drops writes): a zeroed 1x1 texture
    /// of the view's type and format, one per (type, format), shared.
    /// Metal has no null texture in an argument buffer that is safe to read.
    fn null_texture(&self, words: Option<&[u32]>, unordered: bool) -> Option<DescriptorEntry> {
        let (type_, slices, format) = null_texture_shape(words, unordered);
        let key = (0usize, [type_.0, format.0, u32::MAX, 0, 0, 0, 0, 0, 0, 0], unordered);
        self.cached_texture_entry(key, || self.allocate_null_texture(words, type_, slices, format))
    }

    fn allocate_null_texture(
        &self,
        words: Option<&[u32]>,
        type_: WMTTextureType,
        slices: u32,
        format: WMTPixelFormat,
    ) -> Option<(victory_metal::Object, DescriptorEntry)> {
        let desc = TextureDescriptor {
            pixel_format: format,
            width: 1,
            height: 1,
            depth: 1,
            array_length: 1, // one slice, or one cube (whose 6 faces are `slices`)
            type_,
            mipmap_level_count: 1,
            sample_count: 1,
            usage: WMTTextureUsage(1 | 2),
            options: sys::WMTResourceOptions(0x20),
        };
        let _pool = victory_metal::Pool::new();
        let texture = match self.device.new_texture(&desc) {
            Ok(t) => t,
            Err(_) => {
                fail("null texture", None, words);
                return None;
            }
        };
        let buffer = self.device.shared_buffer(&[0; 256]).ok()?;
        let cb = self.queue.command_buffer().ok()?;
        let mut blit = cb.blit_encoder().ok()?;
        for slice in 0..slices {
            blit.copy_from_buffer_to_texture(&buffer, 0, 256, 256, [1, 1, 1], &texture, slice, 0, [0, 0, 0]);
        }
        blit.finish();
        super::metal::submit_checked(&cb, &[], true, "null texture upload").ok()?;
        let id = texture.gpu_resource_id();
        if id == 0 {
            fail("null texture id", None, words);
            return None;
        }
        self.add_resident(&[texture.handle()]);
        let entry = DescriptorEntry::texture(id, 0.0, 0);
        Some((texture.into_object(), entry))
    }
}

fn null_texture_shape(words: Option<&[u32]>, unordered: bool) -> (WMTTextureType, u32, WMTPixelFormat) {
    use WMTTextureType as T;
    let dim = words.and_then(|w| w.get(1).copied()).unwrap_or(4);
    let (type_, slices) = match dim {
        3 | 5 => (T::WMTTextureType2DArray, 1),
        8 => (T::WMTTextureType3D, 1),
        9 if !unordered => (T::WMTTextureTypeCube, 6),
        10 if !unordered => (T::WMTTextureTypeCubeArray, 6),
        _ => (T::WMTTextureType2D, 1),
    };
    let format = words
        .and_then(|w| w.first().copied())
        .filter(|&f| f != 0)
        .filter(|&f| format_props(crate::resource::pc_format(f) as i32).is_some_and(|p| !p.depth_stencil && p.block_width <= 1))
        .and_then(pixel_format)
        .unwrap_or(WMTPixelFormat::WMTPixelFormatRGBA8Unorm);
    (type_, slices, format)
}

fn mtl_view_group(p: u32) -> Option<u8> {
    match p {
        10..=14 => Some(1),
        20..=34 => Some(2),
        53..=94 => Some(3),
        103..=115 => Some(4),
        123..=125 => Some(5),
        130 | 131 => Some(10),
        132 | 133 => Some(11),
        134 | 135 => Some(12),
        140 | 141 => Some(13),
        142 | 143 => Some(14),
        150 | 151 => Some(15),
        152 | 153 => Some(16),
        _ => None,
    }
}

/// The pixel format of a view in DXGI format `wanted` of texture `t`, as
/// Metal allows it (a disallowed view is an assertion that kills the
/// thread, not an error):
/// - a depth texture: a stencil view for 8-bit integer / stencil formats,
///   else its own depth format (D3D12 reads depth as a colour format; a
///   depth view samples the same value in red);
/// - a colour texture: `wanted` only if its Metal pixel format is
///   view-compatible with the backing texture's `t.pixel` (including
///   stand-in targets whose `t.pixel` differs from `t.desc.format`), else
///   `t.pixel`.
pub(crate) fn view_format(t: &MetalTexture, wanted: u32) -> WMTPixelFormat {
    view_format_plane(t, wanted, 0)
}

/// D3D's stencil views that read stencil in green (G8): DXGI 22
/// (X32_TYPELESS_G8X24_UINT), 47 (X24_TYPELESS_G8_UINT) and the console's 120
/// (X16_TYPELESS_G8_UINT, of its D16_UNORM_S8_UINT, 118).
pub(crate) fn g8_stencil(format: u32) -> bool {
    matches!(format, 22 | 47 | 120)
}

/// Whether a view of a depth/stencil texture in DXGI format `wanted`, plane
/// `plane`, reads the stencil plane. DXGI 21 (R32_FLOAT_X8X24_TYPELESS), 46
/// (R24_UNORM_X8_TYPELESS) and 119 (R16_UNORM_X8_TYPELESS) read depth; the
/// G8 views ([`g8_stencil`]) and 62 (R8_UINT), or plane slice 1, read stencil.
/// The old rule took 21 for stencil and 22 for depth: the game reads its
/// format-19 depth through 21 and 22, so lighting that rebuilt positions
/// from depth read stencil-as-float (~0: sky with reversed Z) and the
/// material class read depth bits (depth-probe-scan-20261128).
pub(crate) fn reads_stencil(wanted: u32, plane: u32) -> bool {
    g8_stencil(wanted) || wanted == 62 || plane == 1
}

#[cfg(test)]
mod stencil_view_tests {
    use super::{g8_stencil, reads_stencil};

    /// The console reads its D16_UNORM_S8_UINT (118) through 119 (depth) and
    /// 120 (X16_TYPELESS_G8_UINT, stencil in green): its opaque GI tiling
    /// (`CS_Tiling_Generate_Opaque`) found no tile while 120 read depth.
    #[test]
    fn the_consoles_x16_g8_view_reads_stencil_in_green() {
        for f in [22, 47, 120] {
            assert!(g8_stencil(f) && reads_stencil(f, 0), "format {f}");
        }
        assert!(reads_stencil(62, 0) && !g8_stencil(62));
        for f in [21, 46, 119] {
            assert!(!reads_stencil(f, 0), "format {f} reads depth");
        }
        assert!(reads_stencil(119, 1), "plane slice 1 reads stencil");
    }
}

/// As [`view_format`], for plane slice `plane` of the view.
pub(crate) fn view_format_plane(t: &MetalTexture, wanted: u32, plane: u32) -> WMTPixelFormat {
    if wanted == 0 {
        return t.pixel;
    }
    let own = format_props(crate::resource::pc_format(t.desc.format) as i32);
    // A depth texture by its Metal format (a typeless title format made a
    // depth one, `depth_pixel`): depth formats cast to nothing else.
    if own.is_some_and(|o| o.depth_stencil) || is_depth_pixel(t.pixel.0) {
        return match (reads_stencil(wanted, plane), t.pixel) {
            (true, WMTPixelFormat::WMTPixelFormatDepth32Float_Stencil8) => WMTPixelFormat::WMTPixelFormatX32_Stencil8,
            (true, WMTPixelFormat::WMTPixelFormatDepth24Unorm_Stencil8) => WMTPixelFormat::WMTPixelFormatX24_Stencil8,
            _ => t.pixel,
        };
    }
    let Some(candidate) = pixel_format(wanted) else {
        return t.pixel;
    };
    if candidate == t.pixel || is_depth_pixel(candidate.0) {
        return t.pixel;
    }
    match (mtl_view_group(t.pixel.0), mtl_view_group(candidate.0)) {
        (Some(a), Some(b)) if a == b => candidate,
        _ => t.pixel,
    }
}

/// The view type `wanted` if Metal allows it on `t` (a disallowed view type
/// is an assertion, like a format), else the texture's own type.
fn view_type(t: &MetalTexture, wanted: WMTTextureType, slices: u32) -> WMTTextureType {
    use WMTTextureType as T;
    let base = base_type(t);
    let square = u64::from(t.desc.height) == t.desc.width;
    let ok = match (base, wanted) {
        (b, w) if b == w => true,
        (T::WMTTextureType2D | T::WMTTextureType2DArray, T::WMTTextureType2D | T::WMTTextureType2DArray) => true,
        (T::WMTTextureType2DArray, T::WMTTextureTypeCube) => square && slices == 6,
        (T::WMTTextureType2DArray, T::WMTTextureTypeCubeArray) => square && slices.is_multiple_of(6) && slices > 0,
        _ => false,
    };
    if !ok {
        return base;
    }
    // A single-slice 2D view of an array, or an array view of one slice.
    match wanted {
        T::WMTTextureType2D if slices > 1 => T::WMTTextureType2DArray,
        w => w,
    }
}

/// (red, red, zero, one): a stencil view read as D3D's G8 formats.
pub(crate) fn stencil_in_green() -> WMTTextureSwizzleChannels {
    WMTTextureSwizzleChannels { r: WMTTextureSwizzle(2), g: WMTTextureSwizzle(2), b: WMTTextureSwizzle(0), a: WMTTextureSwizzle(1) }
}

/// A view of all of `source` (every level and layer) in `pixel`, a format
/// of the same texel width ([`MetalTexture::alias_texture`]).
pub(crate) fn alias_view(source: &Texture, pixel: WMTPixelFormat, type_: WMTTextureType, mips: u32, slices: u32) -> Option<Texture> {
    let (Ok(mips), Ok(slices)) = (u16::try_from(mips.max(1)), u16::try_from(slices.max(1))) else { return None };
    let mut id = 0u64;
    let _pool = victory_metal::Pool::new();
    // SAFETY: a live texture made with the pixel-format-view usage
    // (`make_texture`); the view keeps its storage alive.
    let handle = unsafe { sys::MTLTexture_newTextureView(source.handle(), pixel, type_, 0, mips, 0, slices, identity(), &mut id) };
    victory_metal::Object::adopt(handle).map(Texture::from_object)
}

pub(crate) fn identity() -> WMTTextureSwizzleChannels {
    WMTTextureSwizzleChannels {
        r: WMTTextureSwizzle(2),
        g: WMTTextureSwizzle(3),
        b: WMTTextureSwizzle(4),
        a: WMTTextureSwizzle(5),
    }
}

/// `s` (channels of a D3D B4G4R4A4 texel) over an ABGR4Unorm texture, which
/// keeps the texel's bits but names them the other way round: Metal's alpha
/// is D3D's blue, its blue D3D's green, its green D3D's red, its red D3D's
/// alpha (`metal_packed16_tests`). Before, every read of a title-filled
/// B4G4R4A4 texture came out channel-reversed.
pub(crate) fn abgr4_as_b4g4r4a4(s: WMTTextureSwizzleChannels) -> WMTTextureSwizzleChannels {
    let c = |x: WMTTextureSwizzle| {
        WMTTextureSwizzle(match x.0 {
            2 => 3,
            3 => 4,
            4 => 5,
            5 => 2,
            other => other,
        })
    };
    WMTTextureSwizzleChannels { r: c(s.r), g: c(s.g), b: c(s.b), a: c(s.a) }
}

/// D3D12's 4-component mapping word (3 bits per channel: 0–3 a source
/// channel, 4 zero, 5 one) as Metal swizzle channels.
fn swizzle(mapping: u32) -> WMTTextureSwizzleChannels {
    let c = |i: u32| {
        WMTTextureSwizzle(match (mapping >> (3 * i)) & 7 {
            n @ 0..=3 => n as u8 + 2,
            4 => 0,
            _ => 1,
        })
    };
    WMTTextureSwizzleChannels { r: c(0), g: c(1), b: c(2), a: c(3) }
}

struct ViewShape {
    type_: Option<WMTTextureType>,
    levels: (u32, u32),
    slices: (u32, u32),
    swizzle: WMTTextureSwizzleChannels,
    min_lod: f32,
}

/// `D3D12_SHADER_RESOURCE_VIEW_DESC` words: format, dimension, mapping,
/// then (word 4) the dimension's fields.
fn srv_view(w: &[u32], t: &MetalTexture) -> Option<ViewShape> {
    if w.len() < 10 {
        return None;
    }
    let all = |n: u32, max: u32| if n == u32::MAX || n == 0 { max } else { n };
    let (type_, levels, slices, min_lod) = match w[1] {
        2 => (WMTTextureType::WMTTextureType2D, (w[4], all(w[5], t.mips)), (0, 1), f32::from_bits(w[6])),
        3 => (WMTTextureType::WMTTextureType2DArray, (w[4], all(w[5], t.mips)), (w[6], w[7]), f32::from_bits(w[8])),
        4 => (WMTTextureType::WMTTextureType2D, (w[4], all(w[5], t.mips)), (0, 1), f32::from_bits(w[7])),
        5 => (WMTTextureType::WMTTextureType2DArray, (w[4], all(w[5], t.mips)), (w[6], w[7]), f32::from_bits(w[9])),
        6 => (WMTTextureType::WMTTextureType2DMultisample, (0, 1), (0, 1), 0.0),
        8 => (WMTTextureType::WMTTextureType3D, (w[4], all(w[5], t.mips)), (0, 1), f32::from_bits(w[6])),
        9 => (WMTTextureType::WMTTextureTypeCube, (w[4], all(w[5], t.mips)), (0, 6), f32::from_bits(w[6])),
        10 => (WMTTextureType::WMTTextureTypeCubeArray, (w[4], all(w[5], t.mips)), (w[6], w[7] * 6), f32::from_bits(w[8])),
        _ => return None,
    };
    Some(ViewShape { type_: Some(type_), levels, slices, swizzle: swizzle(w[2]), min_lod })
}

/// `D3D12_UNORDERED_ACCESS_VIEW_DESC` words: format, dimension, then (word
/// 2) the dimension's fields; one mip.
fn uav_view(w: &[u32], t: &MetalTexture) -> Option<ViewShape> {
    if w.len() < 6 {
        return None;
    }
    let (type_, mip, slices) = match w[1] {
        2 => (WMTTextureType::WMTTextureType2D, w[2], (0, 1)),
        3 => (WMTTextureType::WMTTextureType2DArray, w[2], (w[3], w[4])),
        4 => (WMTTextureType::WMTTextureType2D, w[2], (0, 1)),
        5 => (WMTTextureType::WMTTextureType2DArray, w[2], (w[3], w[4])),
        8 if !partial_3d_uav(w, t) => (WMTTextureType::WMTTextureType3D, w[2], (0, 1)),
        _ => return None,
    };
    Some(ViewShape { type_: Some(type_), levels: (mip, 1), slices, swizzle: identity(), min_lod: 0.0 })
}

// Metal 3D texture views can select mip levels, not a range of depth planes.
fn partial_3d_uav(w: &[u32], t: &MetalTexture) -> bool {
    if w.len() < 5 || w[1] != 8 || t.desc.dimension != TEXTURE_3D {
        return false;
    }
    let depth = u32::from(t.desc.depth_or_array_size).checked_shr(w[2]).unwrap_or(0).max(1);
    w[3] != 0 || (w[4] != depth && w[4] != u32::MAX)
}

/// The type of texture `t` itself (what an all-levels, all-slices view of
/// it has).
pub(crate) fn base_type(t: &MetalTexture) -> WMTTextureType {
    match t.desc.dimension {
        TEXTURE_3D => WMTTextureType::WMTTextureType3D,
        _ if t.desc.sample_count > 1 => WMTTextureType::WMTTextureType2DMultisample,
        _ if t.slices > 1 => WMTTextureType::WMTTextureType2DArray,
        _ => WMTTextureType::WMTTextureType2D,
    }
}

/// The Metal depth format for a texture of DXGI format `dxgi` used as a
/// depth target: its own if it is one, else by its size and planes (the
/// 24-bit depth families as Depth32Float_Stencil8, Apple GPUs having no
/// 24-bit depth).
pub(crate) fn depth_pixel(dxgi: u32) -> Option<WMTPixelFormat> {
    let pc = crate::resource::pc_format(dxgi);
    let props = format_props(pc as i32)?;
    if props.depth_stencil {
        return pixel_format(dxgi);
    }
    Some(match pc {
        // R24G8 and R32G8X24 families: depth with stencil
        44..=47 | 19..=22 => WMTPixelFormat::WMTPixelFormatDepth32Float_Stencil8,
        _ => match props.block_size_bytes {
            2 => WMTPixelFormat::WMTPixelFormatDepth16Unorm,
            4 => WMTPixelFormat::WMTPixelFormatDepth32Float,
            _ => return None,
        },
    })
}

/// Whether Metal pixel format `p` is a depth and/or stencil format.
pub(crate) fn is_depth_pixel(p: u32) -> bool {
    matches!(p, 250 | 252 | 253 | 255 | 260 | 261 | 262)
}

/// Stale Metal copies (diagnostics builds): `VICTORY_METAL_STALE_CHECK=<path>`.
/// Every fill of a title-filled texture keeps a hash per 64 KiB of the
/// title memory it read; when `<path>` exists (looked at once a present,
/// the file is then removed) every filled texture's memory is hashed again
/// and those whose memory changed since their last fill are logged
/// (`Metal stale texture copies`): a Metal copy that holds what the memory
/// held earlier (a streaming pool slot the title reused for another
/// texture, or bytes the title wrote after the first fill). With
/// `VICTORY_METAL_STALE_REFILL=1` the stale ones are then filled again
/// (an experiment: does the picture follow). Off by default.
#[cfg(feature = "diagnostics")]
pub(crate) mod stale {
    use super::{MetalBackend, MetalTexture};
    use std::collections::HashMap;
    use std::sync::Mutex;

    const CHUNK: usize = 64 << 10;

    #[derive(Clone)]
    struct Print {
        memory: u64,
        bytes: u64,
        chunks: Vec<[u8; 8]>,
        frame: u64,
        size: [u32; 3],
        mips: u32,
        format: u32,
        pixel: u32,
        fills: u32,
    }

    static PRINTS: Mutex<Option<HashMap<usize, Print>>> = Mutex::new(None);

    fn trigger() -> Option<&'static std::path::Path> {
        static P: std::sync::OnceLock<Option<std::path::PathBuf>> = std::sync::OnceLock::new();
        P.get_or_init(|| std::env::var_os("VICTORY_METAL_STALE_CHECK").filter(|v| !v.is_empty()).map(std::path::PathBuf::from))
            .as_deref()
    }

    fn chunks(b: &[u8]) -> Vec<[u8; 8]> {
        b.chunks(CHUNK).map(|c| blake3::hash(c).as_bytes()[..8].try_into().unwrap_or([0; 8])).collect()
    }

    /// `fill` read `tiled` (its snapshot of title memory at `memory`) into `t`.
    pub(crate) fn note_fill(t: &MetalTexture, memory: u64, tiled: &[u8]) {
        if trigger().is_none() {
            return;
        }
        let key = t.texture.handle() as usize;
        let print = chunks(tiled);
        let mut g = PRINTS.lock().unwrap_or_else(|e| e.into_inner());
        let map = g.get_or_insert_with(HashMap::new);
        let fills = map.get(&key).map_or(0, |p| p.fills) + 1;
        map.insert(key, Print {
            memory,
            bytes: tiled.len() as u64,
            chunks: print,
            frame: crate::frame::current(),
            size: [t.desc.width as u32, t.desc.height, u32::from(t.desc.depth_or_array_size)],
            mips: t.mips,
            format: t.desc.format,
            pixel: t.pixel.0,
            fills,
        });
    }

    /// Once a present: the check, when its file exists.
    pub(crate) fn tick(m: &MetalBackend, frame: u64) {
        let Some(path) = trigger() else { return };
        if !path.exists() {
            return;
        }
        // A file whose text starts with `refill` refills too (one run can
        // look first and refill later).
        let asked = std::fs::read_to_string(path).is_ok_and(|t| t.trim_start().starts_with("refill"));
        let _ = std::fs::remove_file(path);
        let refill = asked || std::env::var("VICTORY_METAL_STALE_REFILL").as_deref() == Ok("1");
        let began = std::time::Instant::now();
        let prints: Vec<(usize, Print)> =
            PRINTS.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map_or_else(Vec::new, |m| m.iter().map(|(k, p)| (*k, p.clone())).collect());
        let (mut same, mut gone, mut same_bytes) = (0u64, 0u64, 0u64);
        // (key, print, changed chunks)
        let mut stale: Vec<(usize, Print, usize)> = Vec::new();
        for (key, p) in prints {
            let now = {
                let _reading = crate::watch::title_memory_reading_range(p.memory as usize, p.bytes as usize);
                if victory_metal::chunks::committed_extent(p.memory, p.bytes) < p.bytes {
                    None
                } else {
                    // SAFETY: committed, guarded against remapping while read.
                    let b = unsafe { std::slice::from_raw_parts(p.memory as *const u8, p.bytes as usize) };
                    Some(chunks(b))
                }
            };
            let Some(now) = now else {
                gone += 1;
                continue;
            };
            let changed = now.iter().zip(&p.chunks).filter(|(a, b)| a != b).count();
            if changed == 0 {
                same += 1;
                same_bytes += p.bytes;
            } else {
                stale.push((key, p, changed));
            }
        }
        stale.sort_by_key(|(_, p, _)| std::cmp::Reverse(p.bytes));
        let stale_bytes: u64 = stale.iter().map(|(_, p, _)| p.bytes).sum();
        tracing::warn!(
            frame,
            same,
            same_mb = same_bytes >> 20,
            stale = stale.len(),
            stale_mb = stale_bytes >> 20,
            memory_gone = gone,
            ms = began.elapsed().as_millis() as u64,
            refill,
            "Metal stale texture copies: title memory changed since the Metal copy was filled"
        );
        for (_, p, changed) in stale.iter().take(60) {
            tracing::warn!(
                memory = format_args!("{:#x}", p.memory),
                size = ?p.size,
                mips = p.mips,
                format = p.format,
                pixel = p.pixel,
                mb = p.bytes as f64 / 1048576.0,
                changed_chunks = changed,
                chunks = p.chunks.len(),
                filled_frame = p.frame,
                frames_since_fill = frame.saturating_sub(p.frame),
                fills = p.fills,
                "Metal stale texture copy"
            );
        }
        // Frames since the last fill, for all stale ones.
        let mut ages = [0u64; 6];
        for (_, p, _) in &stale {
            let a = frame.saturating_sub(p.frame);
            ages[match a {
                0..=9 => 0,
                10..=99 => 1,
                100..=299 => 2,
                300..=599 => 3,
                600..=999 => 4,
                _ => 5,
            }] += 1;
        }
        tracing::warn!(frame, ?ages, "Metal stale texture copies by frames since fill (<10, <100, <300, <600, <1000, more)");
        if refill {
            let wanted: std::collections::HashSet<usize> = stale.iter().map(|(k, _, _)| *k).collect();
            let textures: Vec<Arc<MetalTexture>> = m
                .textures
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .values()
                .flatten()
                .filter(|t| wanted.contains(&(t.texture.handle() as usize)))
                .cloned()
                .collect();
            let by: HashMap<usize, u64> = stale.iter().map(|(k, p, _)| (*k, p.memory)).collect();
            let mut n = 0;
            for t in &textures {
                if let Some(&mem) = by.get(&(t.texture.handle() as usize)) {
                    m.fill(t, mem as *const u8, t.mips);
                    n += 1;
                }
            }
            tracing::warn!(frame, refilled = n, of = stale.len(), "Metal stale texture copies filled again (VICTORY_METAL_STALE_REFILL=1)");
        }
    }

    use std::sync::Arc;
}

/// Texture recheck (always on since the K runs of 2026-11-30): title-filled
/// textures whose title memory changed after their Metal copy was filled
/// are found and filled again, a slice of them each present.
///
/// A title-filled texture's Metal copy is filled at first use and again
/// only when the D3D12 path's submission check finds its memory changed
/// (`refill_memory`). Textures shaders pick by index get no such check with
/// Metal-alone draws (the host pass and its rechecks are skipped), and with
/// host draws only a 48 KiB fingerprint on a schedule. The title reuses
/// streaming-pool memory for other textures and writes texture bytes after
/// their views: in game (run char3T, frame 1046) 21,138 of 45,678 filled
/// copies (2.9 GB) no longer matched their memory, and the characters'
/// faces were drawn from them (white skin with grey speckle, red blotches,
/// a red grid on the scalp; only albedo, normals right). Filling those
/// copies again (`VICTORY_METAL_STALE_REFILL`) fixed the faces in the next
/// frames.
///
/// Each fill keeps a fingerprint of what it read: 256 bytes from every 64
/// KiB and the last 256. Each present compares up to `_MS` (default 4) ms
/// of fingerprints, round robin, and fills again up to `_MB` (default 256)
/// MB of the changed ones; the rest wait for the next present.
///
/// Every filled copy is looked at, round robin (the form of runs
/// char3U2/V). Limiting the rounds to the texture views the view heaps held
/// (`bound`, an experiment) was removed: 3 of 3 runs that reached the arrest
/// scene with it stopped on a runaway `CS_CollectTriangles_Meshlets`.
/// Copies of textures the backend dropped are forgotten when a refill
/// misses them.
pub(crate) mod recheck {
    use super::{MetalBackend, MetalTexture};
    use crate::backend::texture_recheck_state::{self as state, Entry, Look};
    use std::collections::HashMap;
    use std::sync::Mutex;

    /// Presents between two scans of the heaps at least.
    const MIN_ROUND_FRAMES: u64 = 30;

    /// `VICTORY_METAL_TEXTURE_RECHECK_LOG=1`: one line per texture filled again.
    fn log_each() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var("VICTORY_METAL_TEXTURE_RECHECK_LOG").is_ok_and(|v| v.trim() == "1"))
    }

    #[derive(Default)]
    struct State {
        prints: HashMap<usize, Entry>,
        /// Last round: prints, those bound, those forgotten (texture gone).
        round: [u64; 3],
        /// The present the last round started at.
        rebuilt: u64,
        /// Round-robin order (texture handles); rebuilt when exhausted.
        order: Vec<usize>,
        cursor: usize,
        /// Found changed and settled, not yet filled again.
        changed: Vec<(usize, Entry)>,
    }

    static STATE: Mutex<Option<State>> = Mutex::new(None);

    fn budgets() -> (u64, u64) {
        static B: std::sync::OnceLock<(u64, u64)> = std::sync::OnceLock::new();
        *B.get_or_init(|| {
            let n = |k: &str, d: u64| std::env::var(k).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(d);
            (n("VICTORY_METAL_TEXTURE_RECHECK_MS", 4), n("VICTORY_METAL_TEXTURE_RECHECK_MB", 256) << 20)
        })
    }

    /// The fingerprint of `b` (a texture's tiled memory).
    pub(crate) fn print(b: &[u8]) -> [u8; 16] {
        state::print(b)
    }

    /// `fill` read `tiled` (its snapshot of title memory at `memory`) into `t`.
    pub(crate) fn note_fill(t: &MetalTexture, memory: u64, tiled: &[u8]) {
        if tiled.is_empty() {
            return;
        }
        let key = t.texture.handle() as usize;
        let mut g = STATE.lock().unwrap_or_else(|e| e.into_inner());
        let prints = &mut g.get_or_insert_with(State::default).prints;
        let refills = prints.get(&key).map_or(0, |e| e.refills);
        prints.insert(key, Entry { memory, bytes: tiled.len() as u64, print: print(tiled), pending: None, refills });
    }

    /// Fingerprint of the memory now; `None` if it is not all committed.
    fn now(memory: u64, bytes: u64) -> Option<[u8; 16]> {
        let _reading = crate::watch::title_memory_reading_range(memory as usize, bytes as usize);
        if victory_metal::chunks::committed_extent(memory, bytes) < bytes {
            return None;
        }
        // SAFETY: committed, guarded against remapping while read.
        Some(print(unsafe { std::slice::from_raw_parts(memory as *const u8, bytes as usize) }))
    }

    /// Same as [`now`], exposed for the TVM bind-side check.
    pub(crate) fn memory_now(memory: u64, bytes: u64) -> Option<[u8; 16]> {
        now(memory, bytes)
    }

    /// Rounds started (a round: every bound print once).
    static ROUNDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

    /// Since the start: fingerprints compared, found changed, filled again.
    /// (and, last, changes left alone: memory written all the time).
    pub(crate) static COUNTS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

    /// Once a present.
    pub(crate) fn tick(m: &MetalBackend, frame: u64) {
        use std::sync::atomic::Ordering::Relaxed;
        let (ms, mb) = budgets();
        let began = std::time::Instant::now();
        let deadline = std::time::Duration::from_millis(ms);
        // Compare a slice of the fingerprints (the lock is not held while
        // the memory is read).
        let mut looked = 0u64;
        loop {
            if began.elapsed() >= deadline {
                break;
            }
            let rebuild = {
                let g = STATE.lock().unwrap_or_else(|e| e.into_inner());
                let Some(st) = g.as_ref() else { return };
                if st.cursor >= st.order.len() && frame < st.rebuilt + MIN_ROUND_FRAMES {
                    // A round ended early (few bound): the heaps are scanned
                    // again only every `MIN_ROUND_FRAMES` presents.
                    break;
                }
                st.cursor >= st.order.len()
            };
            if rebuild {
                // A new round: every print, nothing scanned (textures the
                // backend dropped are forgotten when a refill misses them).
                let mut g = STATE.lock().unwrap_or_else(|e| e.into_inner());
                let Some(st) = g.as_mut() else { return };
                let forgotten = 0u64;
                st.order = st.prints.keys().copied().collect();
                st.cursor = 0;
                st.rebuilt = frame;
                st.round = [st.prints.len() as u64, st.order.len() as u64, forgotten];
                ROUNDS.fetch_add(1, Relaxed);
                let n = ROUNDS.load(Relaxed);
                if n <= 8 || n.is_power_of_two() {
                    tracing::info!(frame, round = n, prints = st.round[0], bound = st.round[1], forgotten, "Metal: texture recheck round");
                }
                if st.order.is_empty() {
                    break;
                }
                continue;
            }
            let batch: Vec<(usize, Entry)> = {
                let mut g = STATE.lock().unwrap_or_else(|e| e.into_inner());
                let Some(st) = g.as_mut() else { return };
                let end = (st.cursor + 64).min(st.order.len());
                let out = st.order[st.cursor..end].iter().filter_map(|k| st.prints.get(k).map(|e| (*k, *e))).collect();
                st.cursor = end;
                out
            };
            let mut seen = Vec::new();
            for (k, entry) in batch {
                looked += 1;
                if let Some(p) = now(entry.memory, entry.bytes) {
                    seen.push((k, entry, p));
                }
            }
            if !seen.is_empty() {
                let mut g = STATE.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(st) = g.as_mut() {
                    for (k, sampled, p) in seen {
                        let Some(e) = st.prints.get_mut(&k) else { continue };
                        match state::observe(e, &sampled, p) {
                            None => {}
                            Some(Look::Same | Look::Waiting) => st.changed.retain(|(key, _)| *key != k),
                            Some(Look::Volatile) => {
                                COUNTS[3].fetch_add(1, Relaxed);
                                st.changed.retain(|(key, _)| *key != k);
                            }
                            Some(Look::Refill) => {
                                COUNTS[1].fetch_add(1, Relaxed);
                                if let Some((_, queued)) = st.changed.iter_mut().find(|(key, _)| *key == k) {
                                    *queued = *e;
                                } else {
                                    st.changed.push((k, *e));
                                }
                            }
                        }
                    }
                }
            }
        }
        COUNTS[0].fetch_add(looked, Relaxed);
        // Fill again what was found, up to the byte budget.
        let todo: Vec<(usize, Entry)> = {
            let mut g = STATE.lock().unwrap_or_else(|e| e.into_inner());
            let Some(st) = g.as_mut() else { return };
            let mut taken = 0u64;
            let mut out = Vec::new();
            while let Some(&(k, queued)) = st.changed.last() {
                let Some(e) = st.prints.get(&k) else {
                    st.changed.pop();
                    continue;
                };
                if !state::ready(e, &queued) {
                    st.changed.pop();
                    continue;
                }
                if taken > 0 && taken + e.bytes > mb {
                    break;
                }
                taken += e.bytes;
                out.push((k, queued));
                st.changed.pop();
            }
            out
        };
        if todo.is_empty() {
            return;
        }
        let want: HashMap<usize, Entry> = todo.iter().copied().collect();
        let textures: Vec<std::sync::Arc<MetalTexture>> = m
            .textures
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .flatten()
            .filter(|t| want.contains_key(&(t.texture.handle() as usize)))
            .cloned()
            .collect();
        let mut filled = 0u64;
        // The refills write textures in place: no timeline work may read
        // them meanwhile. The timeline's commits pause and what it already
        // committed completes first (the wiring's guard, without IN_FLIGHT:
        // the uploads' own completion takes that), and the uploads have run
        // before the guard lets go. With work for the next frame in flight
        // a refill landed under it: wave halves read different texels and
        // fell out of step (half-wave sync timeouts only in recheck runs,
        // 2026-11-30 D2/D3/S1).
        let _idle = (!want.is_empty() && !textures.is_empty()).then(crate::backend::metal_exec::gpu_idle_for_wiring).flatten();
        for t in &textures {
            let key = t.texture.handle() as usize;
            if let Some(entry) = want.get(&key) {
                let still_ready = {
                    let g = STATE.lock().unwrap_or_else(|e| e.into_inner());
                    g.as_ref().and_then(|st| st.prints.get(&key)).is_some_and(|e| state::ready(e, entry))
                };
                if !still_ready {
                    continue;
                }
                let mem = entry.memory;
                if log_each() {
                    tracing::info!(
                        frame,
                        memory = format_args!("{mem:#x}"),
                        size = ?[t.desc.width, u64::from(t.desc.height), u64::from(t.desc.depth_or_array_size)],
                        mips = t.mips,
                        format = t.desc.format,
                        flags = format_args!("{:#x}", t.desc.flags),
                        "Metal: texture recheck: filled again"
                    );
                }
                let expected = entry.pending.map(|fingerprint| (entry.bytes, fingerprint));
                if m.fill_checked(t, mem as *const u8, t.mips, expected) < t.mips {
                    let mut g = STATE.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(e) = g.as_mut().and_then(|st| st.prints.get_mut(&key))
                        && e.memory == entry.memory
                        && e.bytes == entry.bytes
                        && Some(e.print) == entry.pending
                        && e.refills == entry.refills
                    {
                        e.refills = e.refills.saturating_add(1);
                    }
                    filled += 1;
                }
            }
        }
        if filled > 0 && !m.flush_uploads() {
            tracing::error!("Metal: texture recheck: the refills' uploads did not complete");
        }
        drop(_idle);
        // Textures gone from the backend: forget them.
        if (filled as usize) < todo.len() {
            let alive: std::collections::HashSet<usize> = textures.iter().map(|t| t.texture.handle() as usize).collect();
            let mut g = STATE.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(st) = g.as_mut() {
                for (k, entry) in &todo {
                    if !alive.contains(k) && st.prints.get(k) == Some(entry) {
                        st.prints.remove(k);
                    }
                }
            }
        }
        let total = COUNTS[2].fetch_add(filled, Relaxed) + filled;
        static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = SAID.fetch_add(1, Relaxed);
        if n < 20 || n.is_power_of_two() {
            tracing::info!(
                frame,
                filled,
                filled_mb = todo.iter().map(|(_, entry)| entry.bytes).sum::<u64>() >> 20,
                compared_so_far = COUNTS[0].load(Relaxed),
                changed_so_far = COUNTS[1].load(Relaxed),
                filled_so_far = total,
                left_alone_so_far = COUNTS[3].load(Relaxed),
                ms = began.elapsed().as_millis() as u64,
                "Metal: title-filled textures whose memory changed filled again"
            );
        }
    }
}
