//! `VICTORY_METAL_COUNT_WATCH=<console hash prefix>[:<user word>:<descriptor offset>:<record stride>:<field offset>]`
//! (diagnostic, off by default): for each direct dispatch of the compute
//! pipelines whose name (`[compute <hash>]`) starts with the prefix, the
//! loop bound the program reads is read where the GPU reads it, when the
//! command buffer is planned and again when it completes, and logged.
//!
//! The default recipe is `CS_CollectTriangles_Meshlets` (6b82bc7d22016cb5),
//! whose outer loop runs `v2 += 1024` until `v2 >= s56` (0x0238..0x2d8c), with
//! `s56` the first dword of the 52-byte record `t72[gid.z]`
//! (`s_buffer_load_dwordx2 s[56:57], s[36:39], gid.z * 52`). Three runs that
//! reached the arrest scene stopped with this dispatch running away
//! (CHAR3-HANDOFF section G): a count that is garbage, or that changes
//! between our encoding and the GPU's read, would do that.
//!
//! How t72 reaches the translated program: `s[36:39]` is loaded with
//! `s_load_dwordx4 s[36:39], s[52:53], 0x20`, `s[52:53]` being user data
//! word 5, the program's second descriptor table (root slot 1, a table:
//! t71 at dword 0, t72 at dword 8, t73 at 16, ...). For a table the host
//! passes the table's byte offset in the title's view heap (`draw.rs`
//! `user_value`, `metal_prep::bind`), not a title address, and the
//! translation turns the load into a view heap index
//! (`emit/lower.rs` `heap_index`: `(word + 0x20) >> 5`). The GPU reads
//! slot `index` of the Metal view heap the dispatch bound (`MetalCmd::heap`:
//! the binding layer's own heap when `VICTORY_METAL_PREP=on`, else the
//! record step's), an `IRDescriptorTableEntry` whose `gpu_va` is a no-copy
//! wrapper of title memory ([`victory_metal::chunks`]: a chunk, a page, a
//! span over title addresses or over a section's persistent view, or a
//! span over a mirror of our own) and whose size bounds the read (past it
//! the GPU reads zeros). The record of group z is at `gpu_va + z * 52`.
//! (The console reading `word + 0x20` as a title address, as this watch
//! once did, reads unrelated low memory.)
//!
//! So for each watched dispatch: the slot's entry, the wrapper behind its
//! GPU address and the host address that wrapper shows ([`Chunks::backing_of`]),
//! the title view the slot's descriptor names now, and per group z (at
//! most 64) the dword the GPU reads (through the wrapper's host address)
//! and the dword at the title address. Flagged: a count past `1 << 20`, a
//! count that changed between planning and completion, a slot whose entry
//! changed in between, a record the wrapper shows at another host address
//! than the title's (an alias or a mirror) or from a span a remap made
//! stale, and a wrapper that shows another value than title memory does.
//! Lines are rate-limited (the first 64, then powers of two); flagged ones
//! have their own count. Off: one `OnceLock` read per command buffer,
//! nothing else. Hooked into `work::reservation` (planning) and
//! `work::observe` (completion), so both the execution timeline and the
//! synchronous path are covered without touching the execution layer.
//! Nothing here waits for a lock: a busy one leaves the reading out (`?`).
//!
//! [`Chunks::backing_of`]: victory_metal::chunks::Chunks::backing_of

use std::sync::Arc;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use victory_metal::chunks::{Backing, Wrap};
use victory_metal::ir::DescriptorEntry;

use super::{MetalCmd, MetalOp};

/// What to read (see the module comment).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Recipe {
    pub(crate) prefix: String,
    /// The user data word holding the table (its byte offset in the view heap).
    pub(crate) user_word: u32,
    /// The descriptor's byte offset in the table (the console load's offset).
    pub(crate) descriptor_offset: u64,
    pub(crate) stride: u64,
    pub(crate) field: u64,
}

/// A count past this is flagged.
pub(crate) const SANE: u32 = 1 << 20;
/// Groups in z read per dispatch, at most.
const MOST_Z: u64 = 64;
/// The console's view heap slot size, which the translation divides by.
const SLOT_BYTES: u64 = 32;

fn number(s: &str) -> Option<u64> {
    let s = s.trim();
    match s.strip_prefix("0x") {
        Some(h) => u64::from_str_radix(h, 16).ok(),
        None => s.parse().ok(),
    }
}

/// The switch's value, parsed: `None` when unset, empty or unreadable.
pub(crate) fn parse(v: Option<&str>) -> Option<Recipe> {
    let v = v?.trim();
    let mut parts = v.split(':');
    let prefix = parts.next()?.trim().to_ascii_lowercase();
    if prefix.is_empty() || !prefix.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let rest: Vec<&str> = parts.collect();
    let (user_word, descriptor_offset, stride, field) = match rest.as_slice() {
        [] => (5, 0x20, 52, 0),
        [w, d, s, f] => (u32::try_from(number(w)?).ok()?, number(d)?, number(s)?, number(f)?),
        _ => return None,
    };
    Some(Recipe { prefix, user_word, descriptor_offset, stride: stride.max(1), field })
}

fn recipe() -> Option<&'static Recipe> {
    static R: OnceLock<Option<Recipe>> = OnceLock::new();
    R.get_or_init(|| {
        let r = parse(std::env::var("VICTORY_METAL_COUNT_WATCH").ok().as_deref());
        if let Some(r) = &r {
            tracing::warn!(?r, "Metal: loop bounds of a program watched at encode and completion (VICTORY_METAL_COUNT_WATCH)");
        }
        r
    })
    .as_ref()
}

/// The view heap slot the program reads the descriptor from: the table's
/// byte offset in the heap (the user word) plus the load's offset, in
/// 32-byte slots (`emit/lower.rs` `heap_index`).
pub(crate) fn slot_index(word: u32, descriptor_offset: u64) -> u32 {
    ((u64::from(word) + descriptor_offset) / SLOT_BYTES) as u32
}

/// The bytes an entry lets the GPU read (`DescriptorEntry::buffer`'s size).
fn entry_bytes(e: &DescriptorEntry) -> u64 {
    if e.gpu_va == 0 { 0 } else { e.metadata & 0xffff_ffff }
}

/// One group's record, read once.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Count {
    pub(crate) z: u64,
    /// What the GPU reads: through the wrapper's host address; `Some(0)`
    /// past the entry's size (bounds-checked reads give zeros).
    pub(crate) gpu: Option<u32>,
    /// The dword at the title address of the record (the descriptor's view now).
    pub(crate) title: Option<u32>,
    /// Past the bytes the entry allows.
    pub(crate) outside: bool,
    /// The host address the GPU's read lands on, and the title address.
    pub(crate) host: Option<u64>,
    pub(crate) title_va: Option<u64>,
}

/// The t72 records of one dispatch as the GPU will read them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Records {
    pub(crate) word: u32,
    pub(crate) index: u32,
    /// The slot's entry in the heap the dispatch bound (`None`: not found or busy).
    pub(crate) entry: Option<DescriptorEntry>,
    /// The title range the slot's descriptor names now.
    pub(crate) title: Option<(u64, u64)>,
    /// The wrapper behind the entry's first byte.
    pub(crate) backing: Option<Backing>,
    pub(crate) counts: Vec<Count>,
}

impl Records {
    /// Some record the GPU reads from another host address than the title's.
    fn elsewhere(&self) -> bool {
        self.counts.iter().any(|c| matches!((c.host, c.title_va), (Some(h), Some(t)) if h != t))
    }

    /// Some record where the wrapper and title memory show different values.
    fn mismatch(&self) -> bool {
        self.counts.iter().any(|c| !c.outside && matches!((c.gpu, c.title), (Some(g), Some(t)) if g != t))
    }

    fn stale(&self) -> bool {
        self.backing.is_some_and(|b| b.stale)
    }
}

/// The records of groups z = 0..`z_count` (at most [`MOST_Z`]) for user
/// word `word`, with the lookups given: `slot(index)` the entry in the
/// bound heap and the title range its descriptor names; `backing(gpu)` the
/// wrapper a GPU address lies in; `read_host` and `read_title` a dword of
/// memory (`None`: not readable now).
pub(crate) fn resolve(
    r: &Recipe,
    word: u32,
    z_count: u64,
    slot: impl FnOnce(u32) -> Option<(DescriptorEntry, Option<(u64, u64)>)>,
    backing: impl Fn(u64) -> Option<Backing>,
    read_host: impl Fn(u64) -> Option<u32>,
    read_title: impl Fn(u64) -> Option<u32>,
) -> Records {
    let index = slot_index(word, r.descriptor_offset);
    let (entry, title) = match slot(index) {
        Some((e, t)) => (Some(e), t),
        None => (None, None),
    };
    let first = entry.filter(|e| e.gpu_va != 0).and_then(|e| backing(e.gpu_va));
    let counts = (0..z_count.min(MOST_Z))
        .map(|z| {
            let off = z * r.stride + r.field;
            let title_va = title.and_then(|(start, end)| (start + off + 4 <= end).then_some(start + off));
            let title_value = title_va.and_then(&read_title);
            let Some(e) = entry else {
                return Count { z, gpu: None, title: title_value, outside: false, host: None, title_va };
            };
            if off + 4 > entry_bytes(&e) {
                return Count { z, gpu: Some(0), title: title_value, outside: true, host: None, title_va };
            }
            let host = backing(e.gpu_va + off).map(|b| b.host);
            Count { z, gpu: host.and_then(&read_host), title: title_value, outside: false, host, title_va }
        })
        .collect();
    Records { word, index, entry, title, backing: first, counts }
}

/// One watched dispatch.
pub(crate) struct Watched {
    name: String,
    groups: [u64; 3],
    at_encode: Records,
}

/// The program's user-data word `index` in `c`'s top level.
fn user_word(c: &MetalCmd, index: u32) -> Option<u32> {
    let at = c.pso.top_level.constants_offset(victory_shader::emit::USER_DATA_SPACE, 0)? as usize + index as usize * 4;
    c.top.get(at..at + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()))
}

/// A dword at `va` if committed now, never waiting for the mapping gate
/// (the chunks lock may be held).
fn read_now(va: u64) -> Option<u32> {
    if va == 0 || !va.is_multiple_of(4) {
        return None;
    }
    let _reading = crate::watch::title_memory_reading_now(va as usize, 4)?;
    if victory_metal::chunks::committed_extent(va, 4) < 4 {
        return None;
    }
    // SAFETY: committed, guarded against remapping while read (a mirror
    // is only released under the chunks lock the caller holds); a racing
    // write gives a torn value, which is what this watch is for.
    Some(unsafe { std::ptr::read_volatile(va as *const u32) })
}

fn try_lock<T>(m: &std::sync::Mutex<T>) -> Option<std::sync::MutexGuard<'_, T>> {
    match m.try_lock() {
        Ok(g) => Some(g),
        Err(std::sync::TryLockError::Poisoned(e)) => Some(e.into_inner()),
        Err(std::sync::TryLockError::WouldBlock) => None,
    }
}

/// Slot `index` of the Metal view heap starting at GPU address `heap_gpu`
/// (the binding layer's, else the record step's) and the title range the
/// title heap's descriptor there names now.
fn slot_of(m: &super::MetalBackend, heap_gpu: u64, index: u32) -> Option<(DescriptorEntry, Option<(u64, u64)>)> {
    let (key, entry) = super::prep::entry_by_buffer(heap_gpu, index).or_else(|| {
        let heaps = try_lock(&m.heaps)?;
        heaps.iter().find_map(|(&key, h)| {
            if h.buffer.gpu_address != heap_gpu || index >= h.count {
                return None;
            }
            // SAFETY: index < count; a racing write replaces the entry,
            // which a torn read shows as a changed one.
            Some((key, unsafe { h.entries.add(index as usize).read_volatile() }))
        })
    })?;
    let title = crate::descriptor::heap(key as crate::object::This)
        .handle(index)
        .and_then(crate::descriptor::view)
        .and_then(|v| crate::descriptor::host::buffer_range(&v));
    Some((entry, title))
}

/// The records of dispatch `c` as the GPU reads them now.
fn records(r: &Recipe, c: &MetalCmd) -> Option<Records> {
    let m = super::backend()?;
    let word = user_word(c, r.user_word)?;
    let heap_gpu = c.heap.as_ref().map_or(0, |b| b.gpu_address);
    let chunks = try_lock(&m.chunks);
    Some(resolve(
        r,
        word,
        c.groups[2],
        |index| slot_of(m, heap_gpu, index),
        |gpu| chunks.as_ref()?.backing_of(gpu),
        read_now,
        read_now,
    ))
}

fn watch(r: &Recipe, c: &MetalCmd) -> Option<Watched> {
    let name = c.pso.name.as_str();
    let hash = name.strip_prefix("[compute ")?;
    if !hash.to_ascii_lowercase().starts_with(&r.prefix) {
        return None;
    }
    let at_encode = records(r, c)?;
    Some(Watched { name: name.to_string(), groups: c.groups, at_encode })
}

/// Watched dispatches between their encoding and their completion, by
/// operation (`Arc` address), with the operation kept so that its
/// bindings can be read again at completion: the hooks sit in
/// `work::reservation` (when a command buffer is planned) and
/// `work::observe` (when it completed, or failed with no time), so the
/// execution layer is not touched.
type Pending = std::collections::HashMap<usize, (Arc<MetalOp>, Watched)>;
static PENDING: std::sync::Mutex<Option<Pending>> = std::sync::Mutex::new(None);
/// Pending entries kept at most (dispatches that never complete are dropped
/// past this).
const MOST_PENDING: usize = 4096;

/// Hook (`work::reservation`): `ops` are being put into a command buffer.
pub(crate) fn note_encode(ops: &[Arc<MetalOp>]) {
    let Some(r) = recipe() else { return };
    for op in ops {
        let MetalOp::Dispatch(c) = &**op else { continue };
        let key = Arc::as_ptr(op) as usize;
        if PENDING.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|p| p.contains_key(&key)) {
            continue;
        }
        let Some(w) = watch(r, c) else { continue };
        // A count already past the bound: said now (the command buffer may never complete).
        if w.at_encode.counts.iter().any(|c| c.gpu.is_some_and(|v| v > SANE)) {
            let n = FLAGGED.fetch_add(1, Relaxed);
            if due(n) {
                tracing::warn!(n, "Metal count watch: a loop bound past 1<<20 at encode: {}", line(&w, &w.at_encode, None, 0));
            }
        }
        let mut g = PENDING.lock().unwrap_or_else(|e| e.into_inner());
        let p = g.get_or_insert_with(std::collections::HashMap::new);
        if p.len() >= MOST_PENDING {
            p.clear();
        }
        p.insert(key, (op.clone(), w));
    }
}

/// Hook (`work::observe`): the command buffer holding `ops` completed
/// (`gpu_ns` 0: it failed or measured nothing).
pub(crate) fn note_complete(ops: &[Arc<MetalOp>], gpu_ns: u64) {
    let Some(r) = recipe() else { return };
    let done: Vec<(Arc<MetalOp>, Watched)> = {
        let mut g = PENDING.lock().unwrap_or_else(|e| e.into_inner());
        let Some(p) = g.as_mut() else { return };
        ops.iter().filter_map(|op| p.remove(&(Arc::as_ptr(op) as usize))).collect()
    };
    for (op, w) in done {
        let MetalOp::Dispatch(c) = &*op else { continue };
        let now = records(r, c);
        complete(&w, now.as_ref(), gpu_ns);
    }
}

static LINES: AtomicU64 = AtomicU64::new(0);
static FLAGGED: AtomicU64 = AtomicU64::new(0);

fn due(n: u64) -> bool {
    n < 64 || n.is_power_of_two()
}

/// What is wrong with a dispatch's records, at planning and at completion.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Flags {
    /// A count the GPU reads past [`SANE`].
    pub(crate) insane: bool,
    /// A count the GPU reads changed in between.
    pub(crate) changed: bool,
    /// The slot's entry changed in between (the heap slot was written again
    /// while the dispatch was in flight).
    pub(crate) rewritten: bool,
    /// The GPU reads a record from another host address than the title's
    /// (an alias or a mirror).
    pub(crate) elsewhere: bool,
    /// The wrapper is a span a remap made stale.
    pub(crate) stale: bool,
    /// The wrapper and title memory show different values.
    pub(crate) mismatch: bool,
}

impl Flags {
    pub(crate) fn any(&self) -> bool {
        self.insane || self.changed || self.rewritten || self.elsewhere || self.stale || self.mismatch
    }
}

/// Judges one dispatch's records at planning (`a`) and completion (`b`).
pub(crate) fn judge(a: &Records, b: Option<&Records>) -> Flags {
    let all = || std::iter::once(a).chain(b);
    Flags {
        insane: all().any(|r| r.counts.iter().any(|c| c.gpu.is_some_and(|v| v > SANE))),
        changed: b.is_some_and(|b| a.counts.iter().zip(&b.counts).any(|(x, y)| x.gpu != y.gpu)),
        rewritten: b.is_some_and(|b| a.entry != b.entry),
        elsewhere: all().any(Records::elsewhere),
        stale: all().any(Records::stale),
        mismatch: all().any(Records::mismatch),
    }
}

fn wrap_name(w: Wrap) -> &'static str {
    match w {
        Wrap::Chunk => "chunk",
        Wrap::Page => "page",
        Wrap::Span => "span",
        Wrap::MirrorSpan => "mirror span",
    }
}

/// The log line of a dispatch (`b`: its records at completion).
fn line(w: &Watched, a: &Records, b: Option<&Records>, gpu_ns: u64) -> String {
    let opt = |v: Option<u32>| v.map_or_else(|| "?".to_string(), |v| v.to_string());
    let shown: Vec<String> = a
        .counts
        .iter()
        .enumerate()
        .map(|(i, x)| {
            let y = b.and_then(|b| b.counts.get(i));
            let mut s = if x.outside { format!("z{}=oob", x.z) } else { format!("z{}={}", x.z, opt(x.gpu)) };
            if let Some(y) = y.filter(|y| y.gpu != x.gpu) {
                s.push_str(&format!("->{}", opt(y.gpu)));
            }
            let last = y.unwrap_or(x);
            if !last.outside && last.title != last.gpu {
                s.push_str(&format!("(title {})", opt(last.title)));
            }
            s
        })
        .collect();
    let entry = |r: &Records| match r.entry {
        Some(e) => format!("entry {:#x}+{:#x}", e.gpu_va, entry_bytes(&e)),
        None => "entry ?".to_string(),
    };
    let backing = match a.backing {
        Some(k) => format!(
            "{} host {:#x} (wrapper {:#x}+{:#x}){}",
            wrap_name(k.wrap),
            k.host,
            k.start,
            k.len,
            if k.stale { " STALE" } else { "" }
        ),
        None => "backing ?".to_string(),
    };
    let title = a.title.map_or_else(|| "title ?".to_string(), |(s, e)| format!("title {s:#x}+{:#x}", e - s));
    let then = match b {
        Some(b) if b.entry != a.entry => format!(" -> {}", entry(b)),
        _ => String::new(),
    };
    format!(
        "{} groups {:?} word {:#x} slot {:#x} {}{then} {backing} {title} gpu {:.3} ms: {}",
        w.name,
        w.groups,
        a.word,
        a.index,
        entry(a),
        gpu_ns as f64 / 1e6,
        shown.join(" ")
    )
}

/// When the command buffer completed (`gpu_ns` its GPU time): the line,
/// with the records read again (`now`).
fn complete(w: &Watched, now: Option<&Records>, gpu_ns: u64) {
    let flags = judge(&w.at_encode, now);
    let n = if flags.any() { FLAGGED.fetch_add(1, Relaxed) } else { LINES.fetch_add(1, Relaxed) };
    if !due(n) {
        return;
    }
    let text = line(w, &w.at_encode, now, gpu_ns);
    if flags.any() {
        tracing::warn!(n, ?flags, "Metal count watch: {text}");
    } else {
        tracing::info!(n, "Metal count watch: {text}");
    }
}

#[cfg(test)]
#[path = "metal_count_watch_tests.rs"]
mod tests;
