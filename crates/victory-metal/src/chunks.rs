//! Title memory as GPU memory, without copies (DESIGN.md, "Revisions after
//! T3–T5"): a range of the title's address space is wrapped in no-copy
//! buffers, and a table gives the GPU address of every 64 KiB page of it.
//!
//! - Buffers are 2 MiB chunks where the whole chunk is mapped (T4: the
//!   cheapest size per byte), else one buffer per mapped 64 KiB page (xmem
//!   maps physical memory in 64 KiB pages, so a chunk can be partly mapped).
//! - The table has one `u64` per 64 KiB page: the GPU address of the page's
//!   first byte, 0 where nothing is wrapped. Shaders turn a title address
//!   `va` into `table[(va - base) >> 16] + (va & 0xFFFF)`.
//! - A remap (xmem changed which physical pages are behind some addresses)
//!   makes the buffers there stale: a buffer keeps the pages it saw when it
//!   was made. Callers must quiesce, invalidate and release wrappers
//!   before any mapping change, then wrap the new mapping separately.
//!
//! Every live buffer (and the table) is in one residency set ([`Chunks::residency`]),
//! which the queues that run title work must have ([`crate::Queue::add_residency_set`]):
//! shaders reach title memory through addresses, not bindings (T4 §3.6).

use std::collections::BTreeMap;

use core::ffi::c_void;

use crate::sys::obj_handle_t;
use crate::{Buffer, Device, Error, ResidencySet, Result};

mod evict;
mod mirrors;

pub use mirrors::{CLOCK, Hold, HoldScope, Lifecycle, Pins, Policy, RetireGate, Retired, tick};

pub const PAGE: u64 = 64 << 10;
pub const CHUNK: u64 = 2 << 20;
/// The least a new span covers (see [`Chunks::span_ranges`]).
pub const SPAN_MIN: u64 = 16 << 20;

/// Lookups that returned a span a remap made stale (`resident_window`
/// takes `&self`).
pub static STALE_USES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
const PAGES_PER_CHUNK: u64 = CHUNK / PAGE;

/// How one chunk is wrapped.
enum Wrapped {
    Whole(Buffer),
    /// Per mapped page (index within the chunk → buffer).
    Pages(BTreeMap<u64, Buffer>),
}

pub struct Chunks {
    device: Device,
    /// The first title address covered, chunk aligned, and the size.
    pub base: u64,
    pub size: u64,
    chunks: BTreeMap<u64, Wrapped>,
    /// Buffers over ranges that cross chunk (or page buffer) boundaries,
    /// by (start, end): a view must be contiguous in GPU addresses, and
    /// neighbouring chunk buffers are not ([`Chunks::window`]).
    spans: BTreeMap<(u64, u64), Buffer>,
    /// One u64 per page, in memory of our own that the GPU reads through
    /// `table_buffer` (no copy: written in place). Null in sparse mode.
    table: *mut u64,
    pages: usize,
    table_buffer: Option<Buffer>,
    /// Sparse mode ([`Chunks::sparse`]): page → GPU address, CPU side only.
    sparse: Option<std::collections::HashMap<u64, u64>>,
    residency: ResidencySet,
    /// Counters (wraps of whole chunks, of single pages, rewraps).
    pub stats: Stats,
    /// No new span once live spans hold this many bytes: every span wires
    /// its pages for the GPU and joins the one residency set every
    /// submission makes resident.
    pub span_cap: u64,
    /// The longest live span's length (how far back a lookup looks).
    longest_span: u64,
    /// Spans whose pages a remap changed: they still show the old ones.
    stale: std::collections::HashSet<(u64, u64)>,
    /// Where else the bytes of a title range are mapped, never remapped
    /// ([`Alias`]): spans are made there instead.
    pub alias: Option<Alias>,
    /// Where else the bytes of a title range that runs across views of
    /// pages that do not follow on are shown contiguously, never remapped
    /// ([`Mirror`]): asked when [`Chunks::alias`] has no answer.
    pub mirror: Option<Mirror>,
    /// Taken around every wrap and residency commit of title memory
    /// ([`Gate`]).
    pub gate: Option<Gate>,
    /// Who holds which mirror span ([`mirrors`]).
    mirrors: mirrors::Book,
    /// The runtime's side of a mirror's life; `None`: mirrors are never
    /// retired (as before).
    pub lifecycle: Option<Lifecycle>,
    /// Taken (once per call) before [`Chunks::retire_mirrors`] retires
    /// anything; `None`: nothing is retired.
    pub retire_gate: Option<RetireGate>,
    /// Spans at a home nobody remaps (an alias or a mirror) are added to the
    /// residency set at once but committed with the next
    /// [`Chunks::commit_pending`] (one commit per batch instead of one per
    /// span); at most [`Chunks::batch_most`] additions or bytes wait.
    pub defer_commits: bool,
    pub batch_most: (u64, u64),
    pending: Pending,
    /// Removals waiting for [`Chunks::commit_all`]; coalesced per batch
    /// (T1.5 slice B, starsix55@8cdc79fa remove-side merge).
    pending_removes: PendingRemoves,
    /// Called for every residency commit (or span wiring) that took longer
    /// than `slow_ns`, with what it was and what it carried.
    pub on_slow: Option<SlowHook>,
    pub slow_ns: u64,
}

/// Additions to the residency set not committed yet, and the spans they are.
#[derive(Debug, Default)]
struct Pending {
    adds: u64,
    bytes: u64,
    spans: std::collections::HashSet<(u64, u64)>,
}

/// Residency removals deferred until the next commit. Consecutive releases of
/// the same allocation coalesce into one `MTLResidencySet.removeAllocations`
/// batch (T1.5 slice B, semantics from starsix55/rustory-vi @ `8cdc79fa`:
/// the upstream `Heap` removal queue + `commit_heap_set`). The queue is pure
/// bookkeeping; the FFI `remove` happens in [`Chunks::flush_removes`].
#[derive(Debug, Default)]
struct PendingRemoves {
    handles: Vec<obj_handle_t>,
}

impl PendingRemoves {
    fn push(&mut self, handle: obj_handle_t) {
        // Coalesce repeated releases of the same handle within one batch.
        if !self.handles.contains(&handle) {
            self.handles.push(handle);
        }
    }

    fn extend(&mut self, handles: &[obj_handle_t]) {
        for &handle in handles {
            self.push(handle);
        }
    }

    fn len(&self) -> usize {
        self.handles.len()
    }

    fn is_empty(&self) -> bool {
        self.handles.is_empty()
    }

    fn drain(&mut self) -> Vec<obj_handle_t> {
        std::mem::take(&mut self.handles)
    }
}

thread_local! {
    static DEFERRING: core::cell::Cell<u32> = const { core::cell::Cell::new(0) };
}

/// While alive, spans this thread makes at a home nobody remaps wait for
/// the next batch commit ([`Chunks::defer_commits`]). Only for work that
/// runs after such a commit: recording title lists (a batch commits before
/// it encodes them). Outside every scope, a lookup that finds a span still
/// waiting commits the waiting additions first (it may be encoded now).
#[must_use]
pub struct DeferScope(core::marker::PhantomData<*const ()>);

impl DeferScope {
    pub fn new() -> Self {
        DEFERRING.with(|d| d.set(d.get() + 1));
        Self(core::marker::PhantomData)
    }
}

impl Default for DeferScope {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for DeferScope {
    fn drop(&mut self) {
        DEFERRING.with(|d| d.set(d.get() - 1));
    }
}

fn deferring() -> bool {
    DEFERRING.with(|d| d.get() > 0)
}

/// A slow residency commit or wiring: what (`span`, `batch`, `chunks`,
/// `prewire`, `retire`, ...), how long, how many allocations it made take
/// effect (added or removed) and their bytes.
#[derive(Clone, Copy, Debug)]
pub struct Slow {
    pub what: &'static str,
    pub ns: u64,
    pub allocations: u64,
    pub bytes: u64,
}

pub type SlowHook = fn(&Slow);

/// Called before title memory `[start, start+len)` is wrapped and wired
/// (`aliased`: at a persistent alias, never remapped); what it returns is
/// held until the wiring is done. The GPU side passes the runtime's mapping
/// gate (readers' side), so wiring never runs while xmem changes mappings:
/// a residency-set commit wiring pages that were being remapped stalled in
/// the kernel (`IOGeneralMemoryDescriptor::wireVirtual`) and froze the
/// whole process, which then could not exit (2026-11-28, spindump of
/// stage-r-clamp-trace-20261128-105906).
pub type Gate = fn(u64, u64, bool) -> Box<dyn core::any::Any>;

/// The host address of the same bytes as title range `[va, va+len)` in a
/// mapping nobody remaps (xmem's persistent views of its physical-page
/// sections), or `None` to wrap the title addresses themselves. Title
/// views of physical pages are remapped thousands of times a second while
/// streaming: a wrapper over them keeps the old pages (the GPU then reads
/// stale data, and the old pages stay wired), and wrapping the new ones
/// beside it is what panicked macOS (2026-11-26). The section's own view
/// shows every page where it always is.
pub type Alias = fn(u64, u64) -> Option<u64>;

/// The host address of title range `[va, va+len)` in a contiguous mapping
/// of our own of the same physical pages, made on demand, when the range
/// runs through title views of pages that do not follow on in their
/// section (so [`Alias`] has none); `None` to fall back to the title
/// addresses. The mapping is never remapped or unmapped; after the title
/// remaps part of the range, the same call gives another mapping (xmem's
/// `physical_mirror`). A span over the title addresses there would keep
/// the old pages (`stale_uses`, 2026-11-28). Gives (the address of `va`,
/// the mapping's first byte, its length): the span is made over the
/// mapping exactly (rounded out to 16 MiB, spans over mirrors also wired
/// their neighbours: 4.4 GB of spans in 240 s, v0b-x1).
pub type Mirror = fn(u64, u64) -> Option<(u64, u64, u64)>;

/// The kind of wrapper a GPU address of title memory is in ([`Chunks::backing_of`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Wrap {
    /// A whole 2 MiB chunk of title addresses.
    Chunk,
    /// One 64 KiB page of title addresses.
    Page,
    /// A span: over title addresses, or over an [`Alias`] (a section's
    /// persistent view).
    Span,
    /// A span over a [`Mirror`] (a mapping of our own of the pages).
    MirrorSpan,
}

/// Where the bytes behind a GPU address are ([`Chunks::backing_of`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Backing {
    /// The host address of the byte the GPU address shows.
    pub host: u64,
    pub wrap: Wrap,
    /// A span whose pages a remap changed (it still shows the old ones).
    pub stale: bool,
    /// The wrapper's first host address and length.
    pub start: u64,
    pub len: u64,
}

#[derive(Default, Debug, Clone, Copy)]
pub struct Stats {
    pub whole: u64,
    pub pages: u64,
    pub rewrapped_chunks: u64,
    pub spans: u64,
    /// Spans at title addresses (no persistent alias): these pages can be
    /// remapped under them.
    pub direct_spans: u64,
    /// Spans at a [`Mirror`] (counted in `spans`, not in `direct_spans`).
    pub mirror_spans: u64,
    /// Whole persistent views wired ahead ([`Chunks::prewire`]) and their bytes.
    pub prewired: u64,
    pub prewired_bytes: u64,
    pub refused: u64,
    /// Bytes under live span buffers (they overlap chunks and each other).
    pub span_bytes: u64,
    /// Spans refused by [`Chunks::span_cap`].
    pub capped: u64,
    /// Remaps that changed pages under a live span ([`Chunks::note_remap`]),
    /// the spans they made stale, and lookups that returned a stale span.
    pub remaps_under_spans: u64,
    pub stale_spans: u64,
    pub stale_uses: u64,
    /// Lookups that found an existing span over a mirror (an identical page
    /// list: no new mirror span).
    pub mirror_reuses: u64,
    /// Mirror spans retired and their bytes; mirrors released that never
    /// had a span; passes that retired something; passes the gate refused;
    /// spans due at the last pass but held.
    pub mirror_retired: u64,
    pub mirror_retired_bytes: u64,
    pub mirror_orphans: u64,
    pub retire_passes: u64,
    pub retire_skipped: u64,
    pub mirror_held: u64,
    /// Residency commits of this set, their total and longest time; spans
    /// whose commit was deferred to a batch commit, and batch commits.
    pub commits: u64,
    pub commit_ns: u64,
    pub commit_max_ns: u64,
    pub deferred: u64,
    pub batch_commits: u64,
}

/// Whether `[at, at+len)` is committed memory one could wrap.
#[cfg(windows)]
fn mapped(at: u64, len: u64) -> bool {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_NOACCESS, VirtualQuery};
    let mut va = at;
    while va < at + len {
        // SAFETY: plain data filled in by the query.
        let mut m: MEMORY_BASIC_INFORMATION = unsafe { core::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        if unsafe { VirtualQuery(va as *const c_void, &mut m, size_of_val(&m)) } == 0 {
            return false;
        }
        if m.State != MEM_COMMIT || m.Protect & (PAGE_NOACCESS | PAGE_GUARD) != 0 || m.Protect == 0 {
            return false;
        }
        va = m.BaseAddress as u64 + m.RegionSize as u64;
    }
    true
}

/// [`mapped`] on the native macOS host (L3 N4): readable mapped regions.
#[cfg(target_os = "macos")]
fn mapped(at: u64, len: u64) -> bool {
    committed_extent(at, len) == len
}

/// [`committed_extent`] on the native macOS host (L3 N4): mapped regions
/// that can be read, one after another without a gap.
#[cfg(target_os = "macos")]
pub fn committed_extent(va: u64, max: u64) -> u64 {
    use victory_platform::mem::{Protect, query};
    let mut at = va;
    while at < va + max {
        match query(at as usize) {
            Some(r) if r.protect.0 & Protect::READ.0 != 0 => at = (r.base + r.len) as u64,
            _ => break,
        }
    }
    at.min(va + max).saturating_sub(va)
}

/// How far committed memory runs on from `va` without a gap, at most `max`
/// bytes (0 if `va` itself is not committed): the extent a root view (an
/// unbounded pointer) is given.
#[cfg(windows)]
pub fn committed_extent(va: u64, max: u64) -> u64 {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_NOACCESS, VirtualQuery};
    let mut at = va;
    while at < va + max {
        // SAFETY: plain data filled in by the query.
        let mut m: MEMORY_BASIC_INFORMATION = unsafe { core::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        if unsafe { VirtualQuery(at as *const c_void, &mut m, size_of_val(&m)) } == 0
            || m.State != MEM_COMMIT
            || m.Protect & (PAGE_NOACCESS | PAGE_GUARD) != 0
            || m.Protect == 0
        {
            break;
        }
        at = m.BaseAddress as u64 + m.RegionSize as u64;
    }
    at.min(va + max).saturating_sub(va)
}

impl Chunks {
    /// Covers `[base, base+size)` (both rounded out to chunks). Nothing is
    /// wrapped yet: see [`Chunks::wrap`].
    pub fn new(device: &Device, base: u64, size: u64) -> Result<Self> {
        let start = base & !(CHUNK - 1);
        let end = (base + size + CHUNK - 1) & !(CHUNK - 1);
        let pages = ((end - start) / PAGE) as usize;
        // Page-aligned memory of our own (zeroed by VirtualAlloc), never
        // freed: one table per title, for the process' life.
        let bytes = (pages * 8).next_multiple_of(PAGE as usize);
        let table_mem = Self::alloc(bytes)?;
        // SAFETY: freshly committed and never released.
        let table_buffer = unsafe { device.wrap(table_mem, bytes as u64)? };
        let table = table_mem.cast::<u64>();
        let residency = ResidencySet::new(device, 4096)?;
        residency.add(&[table_buffer.handle()]);
        residency.commit();
        let table_buffer = Some(table_buffer);
        Ok(Self {
            device: device.clone(),
            base: start,
            size: end - start,
            chunks: BTreeMap::new(),
            spans: BTreeMap::new(),
            table,
            pages,
            table_buffer,
            sparse: None,
            residency,
            stats: Stats::default(),
            span_cap: u64::MAX,
            longest_span: 0,
            stale: std::collections::HashSet::new(),
            alias: None,
            mirror: None,
            gate: None,
            mirrors: mirrors::Book::default(),
            lifecycle: None,
            retire_gate: None,
            defer_commits: false,
            batch_most: (256, 1 << 30),
            pending: Pending::default(),
            pending_removes: PendingRemoves::default(),
            on_slow: None,
            slow_ns: 100_000_000,
        })
    }

    #[cfg(target_os = "macos")]
    fn alloc(bytes: usize) -> Result<*mut c_void> {
        use victory_platform::mem::{self, Protect};
        let len = bytes.next_multiple_of(mem::page_size());
        // SAFETY: a fresh allocation.
        unsafe { mem::alloc(None, len, Protect::READ_WRITE) }
            .map(|p| p.cast())
            .map_err(|e| Error(format!("allocating the chunk table: {e}")))
    }

    #[cfg(windows)]
    fn alloc(bytes: usize) -> Result<*mut c_void> {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        // SAFETY: a fresh allocation.
        let p = unsafe { VirtualAlloc(core::ptr::null(), bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        if p.is_null() { Err(Error("VirtualAlloc for the chunk table".into())) } else { Ok(p) }
    }

    /// The whole title address space (47 bits) without a GPU table: the
    /// GPU gets addresses through descriptors and root parameters
    /// ([`Chunks::window`]), which is all Metal Shader Converter's shaders
    /// need; page lookups stay on the CPU.
    pub fn sparse(device: &Device) -> Result<Self> {
        let residency = ResidencySet::new(device, 4096)?;
        Ok(Self {
            device: device.clone(),
            base: 0,
            size: 1 << 47,
            chunks: BTreeMap::new(),
            spans: BTreeMap::new(),
            table: core::ptr::null_mut(),
            pages: ((1u64 << 47) / PAGE) as usize,
            table_buffer: None,
            sparse: Some(std::collections::HashMap::new()),
            residency,
            stats: Stats::default(),
            span_cap: u64::MAX,
            longest_span: 0,
            stale: std::collections::HashSet::new(),
            alias: None,
            mirror: None,
            gate: None,
            mirrors: mirrors::Book::default(),
            lifecycle: None,
            retire_gate: None,
            defer_commits: false,
            batch_most: (256, 1 << 30),
            pending: Pending::default(),
            pending_removes: PendingRemoves::default(),
            on_slow: None,
            slow_ns: 100_000_000,
        })
    }

    /// The table, for shaders (bind it, or pass its GPU address); `None` in
    /// sparse mode.
    pub fn table(&self) -> Option<&Buffer> {
        self.table_buffer.as_ref()
    }

    /// The residency set holding every live buffer: attach it to the queues.
    pub fn residency(&self) -> &ResidencySet {
        &self.residency
    }

    /// The GPU address of title address `va`, 0 if nothing is wrapped there.
    pub fn gpu_address(&self, va: u64) -> u64 {
        if va < self.base || va >= self.base + self.size {
            return 0;
        }
        let page = self.entry((va - self.base) / PAGE);
        if page == 0 { 0 } else { page + (va % PAGE) }
    }

    /// The GPU address of `[va, va+len)` as one contiguous range: inside a
    /// single wrapped buffer it is that buffer's address; across buffers a
    /// span buffer over exactly the range (page aligned) is made once and
    /// kept until a remap there. 0 if the memory is not wrapped/mapped.
    pub fn window(&mut self, va: u64, len: u64) -> u64 {
        self.window_buffer(va, len).map_or(0, |(b, off)| b.gpu_address + off)
    }

    /// `[va, va+len)` where spans are made for it: its [`Alias`], else its
    /// [`Mirror`], else itself; and the mirror's whole range, if a mirror.
    fn home(&self, va: u64, len: u64) -> (u64, Option<(u64, u64)>) {
        if let Some(at) = self.alias.and_then(|f| f(va, len)) {
            return (at, None);
        }
        match self.mirror.and_then(|f| f(va, len)) {
            Some((at, start, bytes)) if start <= at && at + len <= start + bytes => {
                self.mirrors.knows(start, bytes);
                (at, Some((start, start + bytes)))
            }
            _ => (va, None),
        }
    }

    /// A contiguous range in a buffer already in this residency set.
    pub fn resident_window(&self, va: u64, len: u64) -> Option<(Buffer, u64)> {
        // Only at the range's home: where it has an alias or a mirror, a
        // span over its title addresses (made before, while its pages were
        // others) may show pages the title has since remapped.
        let (b, off) = self.lookup(self.home(va, len).0, len)?;
        // Not resident yet (its commit waits for the batch): only for
        // recording.
        if !deferring() && self.pending_holds(&b, off) {
            return None;
        }
        Some((b, off))
    }

    /// Whether a span found at `(b, off)` is one whose commit is waiting.
    fn pending_holds(&self, b: &Buffer, _off: u64) -> bool {
        !self.pending.spans.is_empty() && self.pending.spans.iter().any(|k| self.spans.get(k).is_some_and(|s| s.handle() == b.handle()))
    }

    fn lookup(&self, va: u64, len: u64) -> Option<(Buffer, u64)> {
        let end = va.checked_add(len)?;
        if len == 0 || va < self.base || end > self.base + self.size {
            return None;
        }
        let first = (va - self.base) / CHUNK;
        let last = (end - 1 - self.base) / CHUNK;
        if first == last {
            let chunk_va = self.base + first * CHUNK;
            match self.chunks.get(&first) {
                Some(Wrapped::Whole(b)) => return Some((b.clone(), va - chunk_va)),
                Some(Wrapped::Pages(pages)) if (va % PAGE) + len <= PAGE => {
                    let page = (va - chunk_va) / PAGE;
                    if let Some(b) = pages.get(&page) {
                        return Some((b.clone(), va % PAGE));
                    }
                }
                _ => {}
            }
        }
        // Any span holding the range, not only the one starting last
        // before it: spans of every start no further back than the longest.
        let floor = va.saturating_sub(self.longest_span);
        self.spans
            .range((floor, 0)..=(va, u64::MAX))
            .rev()
            .find(|((s, e), _)| *s <= va && end <= *e)
            .map(|(&(s, e), b)| {
                if self.stale.contains(&(s, e)) {
                    STALE_USES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                self.mirrors.handout(&(s, e));
                (b.clone(), va - s)
            })
    }

    /// Notes that the pages of `[at, at+len)` changed (counts only: the
    /// spans over them are left as they are).
    pub fn note_remap(&mut self, at: u64, len: u64) {
        let end = at.saturating_add(len);
        let floor = at.saturating_sub(self.longest_span);
        let hit: Vec<(u64, u64)> = self
            .spans
            .range((floor, 0)..(end, 0))
            .map(|(k, _)| *k)
            .filter(|&(s, e)| s < end && at < e)
            .collect();
        if !hit.is_empty() {
            self.stats.remaps_under_spans += 1;
        }
        for k in hit {
            if self.stale.insert(k) {
                self.stats.stale_spans += 1;
            }
        }
    }

    /// The range a new span over `[va, end)` covers: 2 MiB aligned and at
    /// least [`SPAN_MIN`] where the memory there is committed (candidates, widest first), so that the
    /// views of one region share a buffer (exact ranges made a span per
    /// draw: 14,000 of them before the first 3D frame, each wiring its
    /// pages, 2026-11-27); else the committed run from the page, else the
    /// pages of the range.
    fn span_ranges(va: u64, end: u64) -> Vec<(u64, u64)> {
        let need = end.next_multiple_of(PAGE);
        let page = va & !(PAGE - 1);
        let aligned = va & !(CHUNK - 1);
        let want = need.max(aligned + SPAN_MIN).next_multiple_of(CHUNK);
        let mut out = Vec::new();
        for start in [aligned, page] {
            let run = committed_extent(start, want - start) & !(PAGE - 1);
            if start + run >= need && !out.contains(&(start, start + run)) {
                out.push((start, start + run));
            }
        }
        // Metal can refuse a range over mappings of different kinds: the
        // pages of the range itself come last.
        if !out.contains(&(page, need)) && mapped(page, need - page) {
            out.push((page, need));
        }
        out
    }

    /// The buffer holding `[va, va+len)` contiguously and the range's offset
    /// in it (see [`Chunks::window`]); `None` if not wrapped/mapped.
    pub fn window_buffer(&mut self, va: u64, len: u64) -> Option<(Buffer, u64)> {
        let end = va.checked_add(len)?;
        if len == 0 || va < self.base || end > self.base + self.size {
            return None;
        }
        let (home, mirrored) = self.home(va, len);
        if let Some(window) = self.lookup(home, len) {
            if mirrored.is_some_and(|k| self.mirrors.is_mirror_span(&k)) {
                self.stats.mirror_reuses += 1;
            }
            if !deferring() && self.pending_holds(&window.0, window.1) {
                // It may be encoded now: make it resident first.
                let _gate = self.gate.map(|g| g(home, len, true));
                self.commit_pending();
            }
            return Some(window);
        }
        let aliased = home != va;
        let va = home;
        let end = va.checked_add(len)?;
        let ranges = match mirrored {
            Some(range) => vec![range],
            None => Self::span_ranges(va, end),
        };
        for (start, end) in ranges {
            if self.stats.span_bytes.saturating_add(end - start) > self.span_cap {
                self.stats.capped += 1;
                return None;
            }
            let _gate = self.gate.map(|g| g(start, end - start, aliased));
            let started = std::time::Instant::now();
            // SAFETY: committed now; the alias, where there is one, is
            // never remapped.
            match unsafe { self.device.wrap(start as *mut c_void, end - start) } {
                Ok(b) => {
                    // Clones of a mirror span are holders too (retired only
                    // once none is left).
                    let b = if mirrored.is_some() { b.tracked() } else { b };
                    self.residency.add(&[b.handle()]);
                    if self.defer_commits && aliased && deferring() {
                        // Its pages are never remapped: committed with the
                        // batch (still under the gates, by the caller).
                        self.pending.adds += 1;
                        self.pending.bytes += end - start;
                        self.pending.spans.insert((start, end));
                        self.stats.deferred += 1;
                        if self.pending.adds >= self.batch_most.0 || self.pending.bytes >= self.batch_most.1 {
                            self.commit_pending();
                        } else if let Some(slow) = self.on_slow.filter(|_| started.elapsed().as_nanos() as u64 > self.slow_ns) {
                            slow(&Slow { what: "span wrap", ns: started.elapsed().as_nanos() as u64, allocations: 1, bytes: end - start });
                        }
                    } else {
                        self.residency.commit();
                        // Waiting additions took effect with it.
                        let p = std::mem::take(&mut self.pending);
                        self.note_commit("span", started.elapsed(), 1 + p.adds, end - start + p.bytes);
                    }
                    self.spans.insert((start, end), b.clone());
                    if mirrored.is_some() {
                        self.mirrors.insert((start, end));
                        self.mirrors.handout(&(start, end));
                    }
                    self.stats.spans += 1;
                    if !aliased {
                        self.stats.direct_spans += 1;
                    }
                    if mirrored.is_some() {
                        self.stats.mirror_spans += 1;
                    }
                    self.stats.span_bytes += end - start;
                    self.longest_span = self.longest_span.max(end - start);
                    return Some((b, va - start));
                }
                Err(_) => self.stats.refused += 1,
            }
        }
        None
    }

    /// Every live wrapper of title memory as (GPU address, bytes, host
    /// address of its first byte): chunks, page buffers and spans (a span
    /// made at an [`Alias`] gives the alias's address). Read only; for the
    /// frame package (T3), which turns GPU addresses back into host ones.
    pub fn wrapped(&self) -> Vec<(u64, u64, u64)> {
        let mut out = Vec::with_capacity(self.spans.len() + self.chunks.len());
        for (&chunk, w) in &self.chunks {
            let va = self.base + chunk * CHUNK;
            match w {
                Wrapped::Whole(b) => out.push((b.gpu_address, b.len, va)),
                Wrapped::Pages(pages) => out.extend(pages.iter().map(|(&p, b)| (b.gpu_address, b.len, va + p * PAGE))),
            }
        }
        out.extend(self.spans.iter().map(|(&(s, _), b)| (b.gpu_address, b.len, s)));
        out
    }

    /// The host address the GPU address `gpu_va` shows, if it lies in a
    /// wrapper of title memory ([`Chunks::wrapped`]; a linear walk, meant
    /// for rare diagnostic use).
    pub fn title_va_of(&self, gpu_va: u64) -> Option<u64> {
        self.wrapped()
            .into_iter()
            .find(|&(g, len, _)| gpu_va >= g && gpu_va - g < len)
            .map(|(g, _, host)| host + (gpu_va - g))
    }

    /// What the GPU address `gpu_va` shows, if it lies in a wrapper of title
    /// memory: the host address and the kind of wrapper, and for a span
    /// whether a remap made it stale. A linear walk with no allocation,
    /// for diagnostics (the count watch).
    pub fn backing_of(&self, gpu_va: u64) -> Option<Backing> {
        let inside = |b: &Buffer| gpu_va >= b.gpu_address && gpu_va - b.gpu_address < b.len;
        for (&chunk, w) in &self.chunks {
            let va = self.base + chunk * CHUNK;
            match w {
                Wrapped::Whole(b) if inside(b) => {
                    return Some(Backing { host: va + (gpu_va - b.gpu_address), wrap: Wrap::Chunk, stale: false, start: va, len: b.len });
                }
                Wrapped::Pages(pages) => {
                    if let Some((&p, b)) = pages.iter().find(|(_, b)| inside(b)) {
                        let start = va + p * PAGE;
                        return Some(Backing { host: start + (gpu_va - b.gpu_address), wrap: Wrap::Page, stale: false, start, len: b.len });
                    }
                }
                Wrapped::Whole(_) => {}
            }
        }
        self.spans.iter().find(|(_, b)| inside(b)).map(|(&(s, e), b)| Backing {
            host: s + (gpu_va - b.gpu_address),
            wrap: if self.mirrors.is_mirror_span(&(s, e)) { Wrap::MirrorSpan } else { Wrap::Span },
            stale: self.stale.contains(&(s, e)),
            start: s,
            len: b.len,
        })
    }

    /// Whether `[start, start+len)` is a live span exactly (a prewired view).
    pub fn is_span(&self, start: u64, len: u64) -> bool {
        start.checked_add(len).is_some_and(|end| self.spans.contains_key(&(start, end)))
    }

    /// Wraps the whole never-remapped range `[start, start+len)` (a persistent
    /// view of a physical-page section) as one span, wired now: every view
    /// inside it then resolves to it and wires nothing more. Not counted
    /// against [`Chunks::span_cap`].
    pub fn prewire(&mut self, start: u64, len: u64) -> bool {
        let Some(end) = start.checked_add(len) else { return false };
        if len == 0 || self.spans.contains_key(&(start, end)) {
            return false;
        }
        let _gate = self.gate.map(|g| g(start, len, true));
        let started = std::time::Instant::now();
        // SAFETY: a mapping nobody remaps while its section lives.
        match unsafe { self.device.wrap(start as *mut c_void, len) } {
            Ok(b) => {
                self.residency.add(&[b.handle()]);
                self.residency.commit();
                let pending = std::mem::take(&mut self.pending);
                self.note_commit("prewire", started.elapsed(), 1 + pending.adds, len + pending.bytes);
                self.spans.insert((start, end), b);
                self.longest_span = self.longest_span.max(len);
                self.stats.prewired += 1;
                self.stats.prewired_bytes += len;
                true
            }
            Err(_) => {
                self.stats.refused += 1;
                false
            }
        }
    }

    /// Wraps every chunk touching `[at, at+len)` that is not wrapped yet.
    pub fn wrap(&mut self, at: u64, len: u64) {
        let _gate = self.gate.map(|g| g(at, len, false));
        let started = std::time::Instant::now();
        for chunk in self.chunk_range(at, len) {
            if !self.chunks.contains_key(&chunk) {
                self.wrap_chunk(chunk);
            }
        }
        self.residency.commit();
        let pending = std::mem::take(&mut self.pending);
        self.note_commit("chunks", started.elapsed(), pending.adds, len + pending.bytes);
    }

    /// Additions waiting for a commit ([`Chunks::defer_commits`]): (count, bytes).
    pub fn pending(&self) -> (u64, u64) {
        (self.pending.adds, self.pending.bytes)
    }

    /// Removals waiting for the next commit (T1.5 slice B).
    pub fn pending_removes_count(&self) -> u64 {
        self.pending_removes.len() as u64
    }

    /// Defer a residency removal until the next [`Chunks::commit_all`] /
    /// [`Chunks::commit_pending`]. Consecutive releases of the same handle
    /// coalesce into one `removeAllocations` batch (T1.5 slice B, semantics
    /// from starsix55/rustory-vi @ `8cdc79fa`: the upstream removal queue
    /// merged into the residency commit). The caller must ensure the
    /// allocation is no longer used by submitted/recorded work, as with
    /// [`Chunks::invalidate_quiesced`]; the actual FFI call is flushed at
    /// commit time, before `residency.commit()`.
    pub fn remove_resident(&mut self, handles: &[obj_handle_t]) {
        self.pending_removes.extend(handles);
    }

    /// Apply the coalesced removal batch to the residency set. Returns the
    /// number of handles removed. Called immediately before `residency.commit()`
    /// so the removals and any waiting additions land in one residency update.
    fn flush_removes(&mut self) -> u64 {
        let handles = self.pending_removes.drain();
        if handles.is_empty() {
            return 0;
        }
        self.residency.remove(&handles);
        handles.len() as u64
    }

    /// Commits the additions [`Chunks::defer_commits`] left waiting, if any
    /// (true then). The caller holds what [`Chunks::gate`] gives (the
    /// mapping gate, no GPU work in flight): it is a wiring like any other.
    pub fn commit_pending(&mut self) -> bool {
        if self.pending.adds == 0 && self.pending_removes.is_empty() {
            return false;
        }
        self.commit_all("batch", 0);
        true
    }

    /// Commits the residency set now (`what` for the slow log; `extra`:
    /// allocations added by others, e.g. the backend's own buffers), the
    /// waiting additions and coalesced removals with it. Same rule as
    /// [`Chunks::commit_pending`].
    pub fn commit_all(&mut self, what: &'static str, extra: u64) {
        let started = std::time::Instant::now();
        // Remove first, then commit: the batch's remove/add changes are all
        // applied to the set before the single `commit()` flushes them.
        let removes = self.flush_removes();
        self.residency.commit();
        let p = std::mem::take(&mut self.pending);
        if p.adds != 0 || removes != 0 {
            self.stats.batch_commits += 1;
        }
        self.note_commit(what, started.elapsed(), p.adds + extra + removes, p.bytes);
    }

    /// Counts a residency commit and reports it if slow.
    fn note_commit(&mut self, what: &'static str, took: std::time::Duration, allocations: u64, bytes: u64) {
        let ns = took.as_nanos() as u64;
        self.stats.commits += 1;
        self.stats.commit_ns += ns;
        self.stats.commit_max_ns = self.stats.commit_max_ns.max(ns);
        if ns > self.slow_ns
            && let Some(slow) = self.on_slow
        {
            slow(&Slow { what, ns, allocations, bytes });
        }
    }

    /// Removes the resident wrappers for every touched chunk and clears
    /// their GPU-address entries. Call `wrap` only after the mapping changed.
    ///
    /// # Safety
    /// No submitted or recorded work may still use these addresses, and
    /// callers must release external copies of the buffers and derived
    /// views. Exclude new users through the entire mapping change.
    pub unsafe fn invalidate_quiesced(&mut self, at: u64, len: u64) -> usize {
        let chunks = self.chunk_range(at, len);
        if chunks.is_empty() {
            return 0;
        }
        let lo = self.base + chunks.start * CHUNK;
        let hi = self.base + chunks.end * CHUNK;
        let mut old_buffers = Vec::new();
        let stale: Vec<(u64, u64)> = self.spans.keys().copied().filter(|&(s, e)| s < hi && lo < e).collect();
        for key in stale {
            if let Some(b) = self.spans.remove(&key) {
                self.stats.span_bytes -= key.1 - key.0;
                self.mirrors.remove(&key);
                old_buffers.push(b);
            }
        }
        for chunk in chunks {
            if let Some(old) = self.chunks.remove(&chunk) {
                match old {
                    Wrapped::Whole(b) => old_buffers.push(b),
                    Wrapped::Pages(m) => old_buffers.extend(m.into_values()),
                }
                self.stats.rewrapped_chunks += 1;
            }
            for p in chunk * PAGES_PER_CHUNK..(chunk + 1) * PAGES_PER_CHUNK {
                self.set(p as usize, 0);
            }
        }
        let n = evict::remove_then_release(
            old_buffers,
            |buffers| self.residency.remove(&buffers.iter().map(Buffer::handle).collect::<Vec<_>>()),
            || self.residency.commit(),
        );
        if n != 0 {
            // That commit made the deferred additions take effect too.
            self.pending = Pending::default();
        }
        n
    }

    fn chunk_range(&self, at: u64, len: u64) -> std::ops::Range<u64> {
        let lo = at.max(self.base).min(self.base + self.size);
        let hi = at.saturating_add(len).min(self.base + self.size);
        let first = (lo - self.base) / CHUNK;
        let last = if hi > lo { (hi - self.base).div_ceil(CHUNK) } else { first };
        first..last
    }

    fn wrap_chunk(&mut self, chunk: u64) {
        let va = self.base + chunk * CHUNK;
        let first_page = (chunk * PAGES_PER_CHUNK) as usize;
        if mapped(va, CHUNK) {
            // SAFETY: committed now; a later unmap is reported through
            // `remapped` before the GPU can use the stale buffer again.
            match unsafe { self.device.wrap(va as *mut c_void, CHUNK) } {
                Ok(b) => {
                    for p in 0..PAGES_PER_CHUNK as usize {
                        self.set(first_page + p, b.gpu_address + p as u64 * PAGE);
                    }
                    self.residency.add(&[b.handle()]);
                    self.chunks.insert(chunk, Wrapped::Whole(b));
                    self.stats.whole += 1;
                    return;
                }
                Err(_) => self.stats.refused += 1,
            }
        }
        let mut pages = BTreeMap::new();
        for p in 0..PAGES_PER_CHUNK {
            let pva = va + p * PAGE;
            self.set(first_page + p as usize, 0);
            if !mapped(pva, PAGE) {
                continue;
            }
            // SAFETY: as above, for one page.
            match unsafe { self.device.wrap(pva as *mut c_void, PAGE) } {
                Ok(b) => {
                    self.set(first_page + p as usize, b.gpu_address);
                    self.residency.add(&[b.handle()]);
                    pages.insert(p, b);
                    self.stats.pages += 1;
                }
                Err(_) => self.stats.refused += 1,
            }
        }
        self.chunks.insert(chunk, Wrapped::Pages(pages));
    }

    fn entry(&self, page: u64) -> u64 {
        assert!((page as usize) < self.pages);
        if let Some(map) = &self.sparse {
            return map.get(&page).copied().unwrap_or(0);
        }
        // SAFETY: in bounds of the table's memory.
        unsafe { self.table.add(page as usize).read_volatile() }
    }

    /// Writes one table entry. The GPU reads the table while work runs:
    /// entries change only between submissions that use them (the caller
    /// orders a remap before the work that needs the new pages).
    fn set(&mut self, page: usize, value: u64) {
        assert!(page < self.pages);
        if let Some(map) = &mut self.sparse {
            if value == 0 {
                map.remove(&(page as u64));
            } else {
                map.insert(page as u64, value);
            }
            return;
        }
        // SAFETY: in bounds of the table's memory.
        unsafe { self.table.add(page).write_volatile(value) };
    }
}

// The raw table pointer is only touched through &mut self / &self.
unsafe impl Send for Chunks {}

// Windows (Wine) only: file mappings, placeholders and VirtualQuery views;
// the native macOS host gets its page pool in L3 N3.
#[cfg(all(test, windows))]
mod mirror_tests;

// Windows (Wine) only: file mappings, placeholders and VirtualQuery views;
// the native macOS host gets its page pool in L3 N3.
#[cfg(all(test, windows))]
mod span_tests {
    use super::*;

    /// Views at many offsets and lengths in one region share a few spans,
    /// and each resolves to its own bytes.
    #[test]
    fn views_of_one_region_share_spans() {
        crate::require_metal!();
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        let Ok(device) = Device::first() else { return };
        let mut chunks = Chunks::sparse(&device).unwrap();
        let bytes = 64usize << 20;
        // SAFETY: a fresh allocation of our own, never freed (test).
        let base = unsafe { VirtualAlloc(core::ptr::null(), bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
        assert_ne!(base, 0);
        let mut n = 0;
        for k in 0..2000u64 {
            let va = base + (k * 7919 * 256) % (48 << 20);
            let len = 256 + (k * 104_729) % (4 << 20);
            let (b, off) = chunks.window_buffer(va, len).expect("committed");
            assert!(off + len <= b.len, "the view lies inside its span");
            // The span's first byte is the title address `va - off`.
            assert!(va - off >= base && va - off + b.len <= base + bytes as u64);
            n += 1;
        }
        assert_eq!(n, 2000);
        assert!(chunks.stats.spans <= 16, "spans: {}", chunks.stats.spans);
    }

    /// `title_va_of` inverts `window`: the GPU address of a view maps back
    /// to its host address; addresses outside every wrapper map to nothing.
    #[test]
    fn title_va_of_inverts_window() {
        crate::require_metal!();
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        let Ok(device) = Device::first() else { return };
        let mut chunks = Chunks::sparse(&device).unwrap();
        let bytes = 4usize << 20;
        // SAFETY: a fresh allocation of our own, never freed (test).
        let base = unsafe { VirtualAlloc(core::ptr::null(), bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
        assert_ne!(base, 0);
        for off in [0u64, 4096, 3 << 20, (4 << 20) - 16] {
            let gpu = chunks.window(base + off, 16);
            assert_ne!(gpu, 0);
            assert_eq!(chunks.title_va_of(gpu), Some(base + off));
        }
        let wrapped = chunks.wrapped();
        assert_eq!(wrapped.len(), 1, "one span over the whole allocation: {wrapped:x?}");
        let (g, len, _) = wrapped[0];
        assert_eq!(chunks.title_va_of(g + len), None);
        assert_eq!(chunks.title_va_of(0x10), None);
    }

    /// `backing_of` names the span a view's GPU address lies in and the
    /// host address it shows; a remap under the span marks it stale.
    #[test]
    fn backing_of_names_the_wrapper_and_its_host_address() {
        crate::require_metal!();
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        let Ok(device) = Device::first() else { return };
        let mut chunks = Chunks::sparse(&device).unwrap();
        let bytes = 4usize << 20;
        // SAFETY: a fresh allocation of our own, never freed (test).
        let base = unsafe { VirtualAlloc(core::ptr::null(), bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
        assert_ne!(base, 0);
        let gpu = chunks.window(base + 0x1234 * 4, 52);
        assert_ne!(gpu, 0);
        let b = chunks.backing_of(gpu).expect("in a span");
        assert_eq!((b.host, b.wrap, b.stale), (base + 0x1234 * 4, Wrap::Span, false));
        assert!(b.start <= b.host && b.host < b.start + b.len);
        chunks.note_remap(base, PAGE);
        assert!(chunks.backing_of(gpu).unwrap().stale);
        assert_eq!(chunks.backing_of(0x10), None);
    }

    static TITLE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    static HOST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

    /// One title view of one 64 KiB page, aliased at `HOST`.
    fn alias(va: u64, len: u64) -> Option<u64> {
        use std::sync::atomic::Ordering::SeqCst;
        let title = TITLE.load(SeqCst);
        (va >= title && va + len <= title + PAGE).then(|| HOST.load(SeqCst) + (va - title))
    }

    /// The GPU copy of `len` bytes at `offset` in `src` (the destination is
    /// in no residency set: the command buffer makes its bound buffers
    /// resident).
    pub(super) fn gpu_read(device: &Device, queue: &crate::Queue, src: &Buffer, offset: u64, len: u64) -> Vec<u8> {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        let bytes = len.next_multiple_of(PAGE);
        // SAFETY: a fresh allocation of our own, never freed (test).
        let mem = unsafe { VirtualAlloc(core::ptr::null(), bytes as usize, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        assert!(!mem.is_null());
        // SAFETY: committed memory of ours that outlives the copy.
        let dst = unsafe { device.wrap(mem, bytes) }.unwrap();
        let cb = queue.command_buffer().unwrap();
        let mut blit = cb.blit_encoder().unwrap();
        blit.copy_buffer(src, offset, &dst, 0, len);
        blit.finish();
        cb.commit();
        cb.wait().unwrap();
        // SAFETY: a shared buffer of `len` bytes the GPU is done with.
        unsafe { std::slice::from_raw_parts(mem.cast::<u8>(), len as usize).to_vec() }
    }

    /// A title view of a physical page is remapped to another page of the
    /// same section: spans go to the section's own view, so the GPU reads
    /// the page the title shows now, the old span still reads the old page
    /// (its memory never moved), and no wrapper is made over remapped
    /// title addresses.
    #[test]
    fn remapped_title_views_read_through_the_section_view() {
        crate::require_metal!();
        use std::sync::atomic::Ordering::SeqCst;
        use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
        use windows_sys::Win32::System::Memory::{CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, PAGE_READWRITE, SEC_COMMIT, UnmapViewOfFile};
        let Ok(device) = Device::first() else { return };
        let queue = device.new_queue(4).unwrap();
        let mut chunks = Chunks::sparse(&device).unwrap();
        queue.add_residency_set(chunks.residency());
        chunks.alias = Some(alias);
        let pages = 16u64;
        // SAFETY: a fresh pagefile-backed section and views of it (test).
        let (section, host) = unsafe {
            let h = CreateFileMappingW(INVALID_HANDLE_VALUE, std::ptr::null(), PAGE_READWRITE | SEC_COMMIT, 0, (pages * PAGE) as u32, std::ptr::null());
            assert!(!h.is_null());
            let v = MapViewOfFile(h, FILE_MAP_WRITE, 0, 0, (pages * PAGE) as usize);
            assert!(!v.Value.is_null());
            (h, v.Value as u64)
        };
        let title_view = |page: u64, fill: u8| {
            // SAFETY: a view of a page of our section, written whole.
            unsafe {
                let v = MapViewOfFile(section, FILE_MAP_WRITE, 0, (page * PAGE) as u32, PAGE as usize);
                assert!(!v.Value.is_null());
                std::ptr::write_bytes(v.Value.cast::<u8>(), fill, PAGE as usize);
                TITLE.store(v.Value as u64, SeqCst);
                HOST.store(host + page * PAGE, SeqCst);
                v
            }
        };
        let first = title_view(2, 0xA1);
        let (old, old_off) = chunks.window_buffer(TITLE.load(SeqCst) + 256, 4096).expect("aliased");
        assert!(gpu_read(&device, &queue, &old, old_off, 4096).iter().all(|&b| b == 0xA1));
        // The title remaps its address to page 5.
        // SAFETY: our view.
        unsafe { UnmapViewOfFile(first) };
        let second = title_view(5, 0xB2);
        let (now, now_off) = chunks.window_buffer(TITLE.load(SeqCst) + 256, 4096).expect("aliased");
        assert!(gpu_read(&device, &queue, &now, now_off, 4096).iter().all(|&b| b == 0xB2));
        assert!(gpu_read(&device, &queue, &old, old_off, 4096).iter().all(|&b| b == 0xA1));
        assert_eq!(chunks.stats.spans, 1, "both pages are in the section view's one span");
        // SAFETY: our view.
        unsafe { UnmapViewOfFile(second) };
    }

    /// Mirrors made by [`mirror`]: (section page list) → host address.
    static MIRRORS: std::sync::Mutex<Vec<(Vec<u64>, u64)>> = std::sync::Mutex::new(Vec::new());
    /// The section and the pages the title range at `TITLE` shows, one
    /// 64 KiB page each (out of order: never an alias).
    static SECTION: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    static SHOWN: std::sync::Mutex<Vec<u64>> = std::sync::Mutex::new(Vec::new());

    /// `n` pages of `section` mapped one after another in a new placeholder
    /// reservation (as xmem maps physical pages).
    pub(super) fn map_pages(section: usize, pages: &[u64]) -> u64 {
        use windows_sys::Win32::System::Memory::{MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE, MEM_REPLACE_PLACEHOLDER, MEM_RESERVE, MEM_RESERVE_PLACEHOLDER, MapViewOfFile3, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc2, VirtualFree};
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let total = pages.len() as u64 * PAGE;
        // SAFETY: a new placeholder of ours, split and replaced by views
        // of our section (test; never freed).
        unsafe {
            let base = VirtualAlloc2(GetCurrentProcess(), core::ptr::null(), total as usize, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS, core::ptr::null_mut(), 0) as u64;
            assert_ne!(base, 0);
            for (k, &p) in pages.iter().enumerate() {
                let at = base + k as u64 * PAGE;
                if k + 1 < pages.len() {
                    VirtualFree(at as *mut c_void, PAGE as usize, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER);
                }
                let v = MapViewOfFile3(section as _, GetCurrentProcess(), at as *const c_void, p * PAGE, PAGE as usize, MEM_REPLACE_PLACEHOLDER, PAGE_READWRITE, core::ptr::null_mut(), 0);
                assert_eq!(v.Value as u64, at);
            }
            base
        }
    }

    /// The title range at `TITLE` (pages `SHOWN`) in a contiguous mapping
    /// of the same pages, one per page list (xmem's `physical_mirror`).
    fn mirror(va: u64, len: u64) -> Option<(u64, u64, u64)> {
        use std::sync::atomic::Ordering::SeqCst;
        let title = TITLE.load(SeqCst);
        let shown = SHOWN.lock().unwrap().clone();
        let shown_len = shown.len() as u64 * PAGE;
        if va < title || va + len > title + shown.len() as u64 * PAGE {
            return None;
        }
        let mut mirrors = MIRRORS.lock().unwrap();
        let at = match mirrors.iter().find(|(p, _)| *p == shown) {
            Some(&(_, at)) => at,
            None => {
                let at = map_pages(SECTION.load(SeqCst), &shown);
                mirrors.push((shown, at));
                at
            }
        };
        Some((at + (va - title), at, shown_len))
    }

    /// A title range over pages of a section that do not follow on: the
    /// span is made at its mirror, never at the title addresses; the GPU
    /// reads what the title shows across the views; after the title remaps
    /// one of its pages, the same range resolves to a new mirror (the GPU
    /// reads the new page) while the old span still reads the old one, and
    /// no direct span is ever made.
    #[test]
    fn ranges_across_discontiguous_pages_are_wrapped_at_their_mirror() {
        crate::require_metal!();
        use std::sync::atomic::Ordering::SeqCst;
        use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
        use windows_sys::Win32::System::Memory::{CreateFileMappingW, PAGE_READWRITE, SEC_COMMIT};
        let Ok(device) = Device::first() else { return };
        let queue = device.new_queue(4).unwrap();
        let mut chunks = Chunks::sparse(&device).unwrap();
        queue.add_residency_set(chunks.residency());
        chunks.mirror = Some(mirror);
        // SAFETY: a fresh pagefile-backed section (test).
        let section = unsafe { CreateFileMappingW(INVALID_HANDLE_VALUE, core::ptr::null(), PAGE_READWRITE | SEC_COMMIT, 0, (16 * PAGE) as u32, core::ptr::null()) };
        assert!(!section.is_null());
        SECTION.store(section as usize, SeqCst);
        let fill = |at: u64, byte: u8| {
            // SAFETY: a mapped page of ours.
            unsafe { core::ptr::write_bytes(at as *mut u8, byte, PAGE as usize) }
        };
        // The title shows pages 7, 2, 11 at three consecutive addresses.
        let title = map_pages(section as usize, &[7, 2, 11]);
        TITLE.store(title, SeqCst);
        *SHOWN.lock().unwrap() = vec![7, 2, 11];
        for (k, byte) in [0xA7u8, 0xA2, 0xAB].into_iter().enumerate() {
            fill(title + k as u64 * PAGE, byte);
        }
        let (va, len) = (title + 0x800, 2 * PAGE + 0x1000);
        let (old, old_off) = chunks.window_buffer(va, len).expect("mirrored");
        let read = gpu_read(&device, &queue, &old, old_off, len);
        // SAFETY: the title range is mapped.
        let want = unsafe { std::slice::from_raw_parts(va as *const u8, len as usize).to_vec() };
        assert_eq!(read, want, "the GPU reads what the title shows across its views");
        assert!(read[..(PAGE - 0x800) as usize].iter().all(|&b| b == 0xA7));
        assert_eq!((chunks.stats.spans, chunks.stats.mirror_spans, chunks.stats.direct_spans), (1, 1, 0));
        assert_eq!((old.len, old_off), (3 * PAGE, 0x800), "a span over the mirror exactly");
        // A view inside the same pages: the same span, nothing more wired.
        let (again, _) = chunks.window_buffer(title + PAGE, 4096).expect("mirrored");
        assert_eq!(again.gpu_address, old.gpu_address);
        assert_eq!(chunks.stats.spans, 1);
        // The title remaps its middle page to page 4 (a new view there).
        let remapped = map_pages(section as usize, &[7, 4, 11]);
        fill(remapped + PAGE, 0xB4);
        TITLE.store(remapped, SeqCst);
        *SHOWN.lock().unwrap() = vec![7, 4, 11];
        let (now, now_off) = chunks.window_buffer(remapped + 0x800, len).expect("mirrored");
        let read = gpu_read(&device, &queue, &now, now_off, len);
        assert!(read[(PAGE - 0x800) as usize..(2 * PAGE - 0x800) as usize].iter().all(|&b| b == 0xB4), "the new page");
        let read = gpu_read(&device, &queue, &old, old_off, len);
        assert!(read[(PAGE - 0x800) as usize..(2 * PAGE - 0x800) as usize].iter().all(|&b| b == 0xA2), "the old span keeps the old page");
        assert_eq!((chunks.stats.spans, chunks.stats.mirror_spans, chunks.stats.direct_spans), (2, 2, 0));
    }

    /// Every wrap of title memory runs inside the gate (the GPU side's
    /// mapping gate): spans and chunk wraps call it first and hold what it
    /// returns until the wiring is committed; aliased spans say so.
    #[test]
    fn spans_and_chunk_wraps_are_wired_inside_the_gate() {
        crate::require_metal!();
        use std::sync::Mutex;
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        static CALLS: Mutex<Vec<(u64, u64, bool)>> = Mutex::new(Vec::new());
        static HELD: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        struct Held;
        impl Drop for Held {
            fn drop(&mut self) {
                HELD.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
            }
        }
        fn gate(start: u64, len: u64, aliased: bool) -> Box<dyn core::any::Any> {
            CALLS.lock().unwrap().push((start, len, aliased));
            HELD.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Box::new(Held)
        }
        let Ok(device) = Device::first() else { return };
        let mut chunks = Chunks::sparse(&device).unwrap();
        chunks.gate = Some(gate);
        let bytes = 8usize << 20;
        // SAFETY: a fresh allocation of our own, never freed (test).
        let base = unsafe { VirtualAlloc(core::ptr::null(), bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
        assert_ne!(base, 0);
        let (b, off) = chunks.window_buffer(base + 4096, 4096).expect("committed");
        assert!(off + 4096 <= b.len);
        // One gate per wrap attempt (a refused candidate range is tried
        // first, then a narrower one): the last made the span.
        let calls = CALLS.lock().unwrap().clone();
        assert!(!calls.is_empty() && calls.len() as u64 == 1 + chunks.stats.refused, "{calls:?}");
        let (start, len, aliased) = *calls.last().unwrap();
        assert!(start <= base + 4096 && base + 8192 <= start + len);
        assert!(!aliased);
        assert_eq!(chunks.stats.direct_spans, 1);
        // A second view in the same span wires nothing.
        let before = calls.len();
        chunks.window_buffer(base + 65536, 4096).expect("in the span");
        assert_eq!(CALLS.lock().unwrap().len(), before);
        chunks.wrap(base, 4 << 20);
        assert_eq!(CALLS.lock().unwrap().len(), before + 1, "a chunk wrap takes the gate");
        assert_eq!(HELD.load(std::sync::atomic::Ordering::SeqCst), 0, "released after the commit");
    }

    /// A range wired whole ahead resolves every view inside it to the one
    /// buffer, and making them wires nothing more (no gate call).
    #[test]
    fn views_in_a_prewired_range_wire_nothing_more() {
        crate::require_metal!();
        use std::sync::atomic::{AtomicU32, Ordering};
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        static GATES: AtomicU32 = AtomicU32::new(0);
        fn gate(_: u64, _: u64, _: bool) -> Box<dyn core::any::Any> {
            GATES.fetch_add(1, Ordering::SeqCst);
            Box::new(())
        }
        let Ok(device) = Device::first() else { return };
        let mut chunks = Chunks::sparse(&device).unwrap();
        chunks.gate = Some(gate);
        let bytes = 48u64 << 20;
        // SAFETY: a fresh allocation of our own, never freed (test).
        let base = unsafe { VirtualAlloc(core::ptr::null(), bytes as usize, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
        assert_ne!(base, 0);
        assert!(chunks.prewire(base, bytes));
        assert!(!chunks.prewire(base, bytes), "wired once");
        assert_eq!(GATES.load(Ordering::SeqCst), 1);
        assert_eq!((chunks.stats.prewired, chunks.stats.prewired_bytes), (1, bytes));
        for (off, len) in [(0u64, 256u64), (4096, 4096), (20 << 20, 1 << 20), (bytes - 4096, 4096)] {
            let (b, at) = chunks.window_buffer(base + off, len).expect("inside");
            assert_eq!((b.len, at), (bytes, off), "the prewired buffer");
        }
        assert_eq!(GATES.load(Ordering::SeqCst), 1, "no more wiring");
        assert_eq!(chunks.stats.spans, 0);
    }
}

#[cfg(test)]
mod pending_removes_tests {
    use super::PendingRemoves;

    #[test]
    fn consecutive_removes_coalesce_into_one_batch() {
        let mut q = PendingRemoves::default();
        // 10 released twice, 11 once, 12 once -> three distinct handles.
        q.extend(&[10, 11, 10, 12]);
        assert_eq!(q.len(), 3, "duplicate release of the same handle coalesced");
        q.push(11);
        assert_eq!(q.len(), 3, "a later duplicate push stays merged");
        let batch = q.drain();
        assert_eq!(batch, vec![10u64, 11, 12]);
        assert!(q.is_empty());
        // A drained queue stays empty; the next commit issues no remove FFI.
        assert!(q.drain().is_empty());
    }

    #[test]
    fn empty_remove_batch_is_a_noop() {
        let mut q = PendingRemoves::default();
        assert!(q.drain().is_empty());
        q.extend(&[]);
        assert_eq!(q.len(), 0);
        assert!(q.is_empty());
    }
}
