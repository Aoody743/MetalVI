//! Command allocators and command lists.
//!
//! The title's inlined code writes packets into a list only while its put
//! pointer is below a limit, and calls the list's method otherwise. Our
//! lists keep the pointer and every limit at zero, so every command reaches
//! the table as a call.
//!
//! Each list records onto a host command list as its methods are called
//! (decision 0007); draw state lives in `crate::draw`. Methods not
//! written yet log once with their caller, so a run lists what to do next.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::mem::offset_of;

use crate::object::{
    self, ALLOCATOR, E_INVALIDARG, HRESULT, Iid, LIST, Object, S_OK, Table, This, guid,
};
use crate::queue::Written;
use crate::resource::PAGEABLE_IIDS;

const ALLOCATOR_IIDS: [Iid; 4] = [
    guid(
        0x6102dee4,
        0xaf59,
        0x4b09,
        [0xb9, 0x99, 0xb4, 0x4d, 0x73, 0xf0, 0x9b, 0x24],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

/// The list interfaces up to `ID3D12GraphicsCommandList6` (the table has
/// all their slots): those whose ids are the same as on PC, the console's
/// own List5 and List6 (the title asks for List6), then the
/// device child's.
const LIST_IIDS: [Iid; 10] = [
    guid(
        0x7116d91c,
        0xe7e4,
        0x47ce,
        [0xb8, 0xc6, 0xec, 0x81, 0x68, 0xf4, 0x37, 0xe5],
    ),
    guid(
        0x5b160d0f,
        0xac1b,
        0x4185,
        [0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55],
    ),
    guid(
        0x553103fb,
        0x1fe7,
        0x4557,
        [0xbb, 0x38, 0x94, 0x6d, 0x7d, 0x0e, 0x7c, 0xa7],
    ),
    guid(
        0x38c3e585,
        0xff17,
        0x412c,
        [0x91, 0x50, 0x4f, 0xc6, 0xf9, 0xd7, 0x2a, 0x28],
    ),
    guid(
        0x6fda83a7,
        0xb84c,
        0x4e38,
        [0x9a, 0xc8, 0xc7, 0xbd, 0x22, 0x01, 0x6b, 0x3d],
    ),
    guid(
        0x8754318e,
        0xd3a9,
        0x4541,
        [0x98, 0xcf, 0x64, 0x5b, 0x50, 0xdc, 0x48, 0x74],
    ),
    guid(
        0x55050859,
        0x4024,
        0x474c,
        [0x98, 0xcf, 0x64, 0x5b, 0x51, 0xdc, 0x48, 0x74],
    ),
    guid(
        0xc3827890,
        0x4024,
        0x474c,
        [0x98, 0xcf, 0x64, 0x5b, 0x51, 0xdc, 0x48, 0x74],
    ),
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
struct Allocator {
    object: Object,
    kind: u32,
}

/// The layout the title's inlined code reads.
#[repr(C)]
struct List {
    object: Object,
    kind: u32,
    /// The put pointer, then the plain, draw, API and unbiased API limits:
    /// all zero, so every inline check fails.
    put: [u64; 5],
    reserved: [u32; 64],
    /// State the inline code keeps for building packets; unused by us.
    graphics_root_headers: [u32; 128],
    compute_root_headers: [u32; 128],
    pipeline_shadow: [u32; 8],
    /// Newer titles' lists are larger: the title's state flush
    /// (title+0x32786) copies a pipeline's 32 bytes to +0x544..+0x564 and
    /// tests +0x548, so its layout runs past 0x560. Its size is unknown;
    /// this keeps our fields clear of whatever the title writes there.
    newer: [u32; 256],
    /// Ours, after the console layout: memory handed out by
    /// [`allocate_upload`], kept until the list is reset; the host list the
    /// calls record into (decision 0007), and the draw state the title set.
    uploads: std::sync::Mutex<Vec<Vec<u8>>>,
    /// Stage-A setting-method records (REPORT §3.3 / §3.9): one per list,
    /// preallocated, reset with the list. The recording thread owns the put
    /// cursor; the submit thread decodes the whole block back, so no lock.
    records: crate::record::RecordArea,
    #[cfg(target_os = "macos")]
    native_commands: std::sync::Mutex<Vec<crate::backend::metal_native::Command>>,
    #[cfg(windows)]
    host: Option<crate::host::HostList>,
    #[cfg(windows)]
    state: std::sync::Mutex<crate::draw::State>,
    /// The parts of the recording before `host`, in order, each closed: the
    /// list is cut at its waits for memory values ([`cut`]).
    #[cfg(windows)]
    earlier: Vec<Part>,
    /// The waits recorded before the first work of `host`: the queue stands
    /// at them before it runs `host`.
    #[cfg(windows)]
    gate: Vec<ValueWait>,
    /// How many of the list's Metal ops (`State::metal`) were recorded
    /// before `host`'s part began: the ops from here on are its part's.
    #[cfg(windows)]
    metal_mark: usize,
}

/// One part of a title list cut at its waits: the waits the queue stands
/// at, then the host list that runs once they are met, and where its Metal
/// ops end in the list's (`State::metal`, from the end of the part before).
#[cfg(windows)]
struct Part {
    waits: Vec<ValueWait>,
    host: crate::host::HostList,
    metal_end: usize,
}

/// [`cut`]'s choice: a wait joins the waits before the current part (cuts
/// nothing) when the part has no work yet, on the host list nor for Metal
/// (`metal_len` ops recorded, `mark` of them before the part).
///
/// A list's Metal ops run with the part of the list they were recorded in,
/// behind that part's waits only (always, since 27eda7b). Running them all
/// with the last part, after every wait, moved work recorded before a wait
/// behind it: `dispatch A, wait for X, dispatch B` ran as `wait for X, A, B`,
/// so a queue whose A (or what A releases) writes X waited for itself, and
/// the bottom-of-pipe writes of the parts before ran before their ops had.
#[cfg(any(windows, test))]
fn wait_joins_gate(host_untouched: bool, metal_len: usize, mark: usize) -> bool {
    host_untouched && metal_len == mark
}

/// A list's ops `all` cut at its parts' `ends` (each where a part's ops
/// end; the last part takes the rest): one piece per part, in order. Ends
/// out of order or past the ops are clamped (pieces stay in order and
/// together hold every op once).
#[cfg(any(windows, test))]
fn split_at_ends<T: Clone>(all: &[T], ends: impl IntoIterator<Item = usize>) -> Vec<Vec<T>> {
    let mut start = 0;
    let mut pieces: Vec<Vec<T>> = ends
        .into_iter()
        .map(|end| {
            let end = end.clamp(start, all.len());
            let piece = all[start..end].to_vec();
            start = end;
            piece
        })
        .collect();
    pieces.push(all[start..].to_vec());
    pieces
}
const _: () = assert!(offset_of!(List, put) == 0x18);
const _: () = assert!(offset_of!(List, pipeline_shadow) + 32 == 0x560);

/// Runs `f` with the host list and draw state of a title list, if there
/// is a host GPU.
#[cfg(windows)]
#[track_caller]
fn with_state(this: This, f: impl FnOnce(&crate::host::HostList, &mut crate::draw::State)) {
    let Some(list) = host_list(this) else { return };
    let _split = crate::backend::metal_split::scope(crate::backend::metal_split::B::Record);
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    // SAFETY: the title passes one of our lists.
    let state = unsafe { &(*this.cast::<List>()).state };
    f(list, &mut state.lock().unwrap_or_else(|e| e.into_inner()));
    #[cfg(feature = "diagnostics")]
    {
        crate::copystat::recorded_at(std::panic::Location::caller(), started.elapsed().as_nanos() as u64);
        crate::copystat::recorded(started);
    }
}

/// Append one stage-A setting-method record to this list's record area. The
/// recording thread owns the put cursor, so there is no lock (REPORT §3.3).
/// A record that outgrew the stack builder is dropped here, matching the
/// area's overflow rule.
#[cfg(windows)]
fn record(this: This, tag: u16, w: &crate::record::Writer) {
    // SAFETY: the title passes one of our lists.
    let list = unsafe { &mut *this.cast_mut().cast::<List>() };
    list.records.push_writer(tag, w);
}

#[cfg(all(windows, feature = "diagnostics"))]
static RECORD_AREAS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
#[cfg(all(windows, feature = "diagnostics"))]
static RECORD_DROPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn record_overflow_counts() -> (u64, u64) {
    use std::sync::atomic::Ordering;
    (
        RECORD_AREAS.load(Ordering::Relaxed),
        RECORD_DROPS.load(Ordering::Relaxed),
    )
}

/// The title ordered what comes next after what came before (a barrier, a
/// copy, a wait, a bottom-of-pipe write, a reset): the next Metal dispatch
/// does not overlap the ones before it.
#[cfg(windows)]
#[track_caller]
fn metal_ordered(this: This) {
    if crate::backend::metal::mode() == crate::backend::metal::Mode::Compute && !this.is_null() {
        with_state(this, |_, s| {
            s.metal_since_barrier = false;
            s.metal_draw_since_barrier = false;
        });
    }
}

/// The title ordered later work after earlier work in a way only draws
/// are told about (a pipeline sync, a wait for a memory value): the next
/// Metal draw does not share a merged render pass with the ones before it
/// (`backend::metal::pass_merge`). Dispatches keep their behaviour.
#[cfg(windows)]
#[track_caller]
fn metal_draws_ordered(this: This, how: crate::draw::DrawOrder) {
    if crate::backend::metal::mode() == crate::backend::metal::Mode::Compute && !this.is_null() {
        with_state(this, |_, s| s.metal_draws_ordered(how));
    }
}

/// The Metal dispatches recorded into a title list (`VICTORY_METAL`).
#[cfg(windows)]
pub(crate) fn metal_commands(this: This) -> Vec<std::sync::Arc<crate::backend::metal::MetalOp>> {
    if this.is_null() {
        return Vec::new();
    }
    // SAFETY: the title passes one of our lists.
    let state = unsafe { &(*this.cast::<List>()).state };
    state.lock().unwrap_or_else(|e| e.into_inner()).metal.clone()
}

/// The submission of `lists` has run: each gives its descriptor tables'
/// slots back ([`crate::draw::State::tables_done`]). A list cut at waits
/// keeps them: its state goes with its last part.
#[cfg(windows)]
pub(crate) fn tables_done(lists: &[This]) {
    for &this in lists {
        if this.is_null() {
            continue;
        }
        // SAFETY: the title passes our lists.
        let list = unsafe { &*this.cast::<List>() };
        if list.earlier.is_empty() {
            list.state.lock().unwrap_or_else(|e| e.into_inner()).tables_done();
        }
    }
}

/// The host list behind a title list, if there is a host GPU.
#[cfg(windows)]
pub(crate) fn host_list<'a>(this: This) -> Option<&'a crate::host::HostList> {
    if this.is_null() {
        return None;
    }
    // SAFETY: the title passes one of our lists.
    unsafe { (*this.cast::<List>()).host.as_ref() }
}

/// The host side of a submitted list, taken from it: a queue that waits
/// for a fence runs it later, and the title may reset the list meanwhile.
/// With it go the upload memory and the dynamic descriptor slots its
/// commands name, kept until it has run.
#[cfg(windows)]
pub(crate) struct Detached {
    host: crate::host::HostList,
    _uploads: Vec<Vec<u8>>,
    _state: crate::draw::State,
}

#[cfg(windows)]
impl Detached {
    pub(crate) fn host(&self) -> &crate::host::HostList {
        &self.host
    }
}

/// A host list that has run and waits to be used again, and the bytes of
/// upload memory it keeps.
#[cfg(windows)]
struct Idle(crate::host::HostList, u64);

// SAFETY: D3D12 objects are free-threaded, and an idle list is touched by
// nobody until it is taken out again.
#[cfg(windows)]
unsafe impl Send for Idle {}

/// Host lists that have run, reset and ready to record: the host side of
/// a list a queue held, or of a part of a list cut at a wait, is taken
/// from the title's list at its submission, and the title's list needs
/// another. Each was made new and thrown away after its run: a hundred a
/// frame in gameplay, each two command allocators and two lists, and for
/// four in ten a budget and an argument buffer (run 61: "104 host lists
/// made 21.2 ms" a frame, and the graphics kernel's time to free them).
#[cfg(windows)]
static IDLE: std::sync::Mutex<(Vec<Idle>, u64)> = std::sync::Mutex::new((Vec::new(), 0));

/// The most host lists kept idle, and the most upload memory they may keep
/// between them (a list keeps scratch chunks over a reset only while lists
/// do not share them, `VICTORY_SCRATCH_POOL=0`).
#[cfg(windows)]
const IDLE_MOST: (usize, u64) = (128, 256 << 20);

/// Whether host lists that have run are used again (on by default;
/// `VICTORY_LIST_POOL=0`: each is made new and thrown away, as before).
#[cfg(windows)]
fn pools() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LIST_POOL").is_none_or(|v| v != "0"))
}

/// A host list open for recording: one that has run, as a title's list is
/// after its reset, or a new one.
#[cfg(windows)]
fn fresh_list() -> Option<crate::host::HostList> {
    let idle = {
        let mut idle = IDLE.lock().unwrap_or_else(|e| e.into_inner());
        let taken = idle.0.pop();
        if let Some(Idle(_, bytes)) = &taken {
            idle.1 -= bytes;
        }
        taken
    };
    match idle {
        Some(Idle(list, _)) => Some(list),
        None => crate::host::host().and_then(|h| h.new_list().ok()),
    }
}

/// The host sides of lists whose submission has run (submissions are
/// waited for; `ran` names the ones it ran, by their place in `lists`):
/// what they held is let go, as before, and the host lists are reset and
/// kept for [`fresh_list`].
#[cfg(windows)]
pub(crate) fn recycle(lists: Vec<Detached>, ran: &[usize]) {
    if !pools() {
        return;
    }
    for (i, Detached { host, _uploads, _state }) in lists.into_iter().enumerate() {
        // The descriptor slots and the upload memory its commands named.
        drop(_state);
        drop(_uploads);
        if !ran.contains(&i) || IDLE.lock().unwrap_or_else(|e| e.into_inner()).0.len() >= IDLE_MOST.0 {
            continue;
        }
        // As the title's reset does: what the list kept for its commands
        // goes, its allocators stay.
        host.reset();
        let bytes = host.scratch_kept();
        let mut idle = IDLE.lock().unwrap_or_else(|e| e.into_inner());
        if idle.0.len() < IDLE_MOST.0 && idle.1 + bytes <= IDLE_MOST.1 {
            idle.0.push(Idle(host, bytes));
            idle.1 += bytes;
        }
    }
}

/// A wait for a memory value recorded into list `this`, with waits cut
/// into lists (`crate::queue::cuts`). On the console the queue runs the
/// list up to the wait, stands there until the value is in memory, and
/// runs on; the list's bottom-of-pipe writes before the wait are done by
/// then, and other queues may be waiting for exactly those. So the
/// recording is cut here: the host list so far is closed and kept as a
/// part of its own ([`Part`]), the title's calls record into a new host
/// list from here on, and the wait stands before that one. A submission
/// then gives the queue the parts in order ([`detach_parts`]).
///
/// A wait before any work (the first call after a reset, or a wait right
/// after another) cuts nothing: it joins the waits before the current
/// host list. Work here is host commands or Metal ops (draws recorded for
/// Metal alone leave the host list untouched); the part keeps where its
/// Metal ops end, so they run behind its waits only ([`part_ops`]).
/// shortcut: a bottom-of-pipe write is done when its part has run, not at
/// its place in the part: a queue waiting for it starts later than on the
/// console, never earlier, and nothing can wait for itself that way (a
/// part has no wait after its first work).
#[cfg(windows)]
fn cut(this: This, wait: ValueWait) {
    if this.is_null() {
        return;
    }
    // SAFETY: the title passes one of our lists; a list is recorded by one
    // thread at a time and is not submitted while it records.
    let list = unsafe { &mut *this.cast_mut().cast::<List>() };
    let Some(current) = list.host.as_ref() else {
        return;
    };
    let metal_len = list.state.lock().unwrap_or_else(|e| e.into_inner()).metal.len();
    if wait_joins_gate(current.untouched(), metal_len, list.metal_mark) {
        list.gate.push(wait);
        return;
    }
    let Some(fresh) = fresh_list() else {
        // shortcut: without a new host list the wait stands before the part
        // it was recorded in.
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!("no host list for the part after a wait: the wait moves to the part's start"));
        list.gate.push(wait);
        return;
    };
    current.close();
    static CUTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if CUTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
        tracing::info!(parts = list.earlier.len() + 2, "a list is cut at a wait for a memory value");
    }
    if let Some(done) = list.host.replace(fresh) {
        let waits = std::mem::replace(&mut list.gate, vec![wait]);
        list.earlier.push(Part { waits, host: done, metal_end: metal_len });
        list.metal_mark = metal_len;
    }
    // What the title set so far, on the new host list.
    if let Some(host) = list.host.as_ref() {
        list.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .replay(host);
    }
}

/// Whether list `this` recorded a wait for a memory value (with waits cut
/// into lists).
#[cfg(windows)]
pub(crate) fn cut_list(this: This) -> bool {
    if this.is_null() {
        return false;
    }
    // SAFETY: one of our lists, closed and submitted: nothing records
    // into it.
    let list = unsafe { &*this.cast::<List>() };
    !list.earlier.is_empty() || !list.gate.is_empty()
}

/// What a queue is given for submitted lists that were cut at their waits:
/// the waits it stands at, the host lists it runs once they are met, the
/// order those run in, and the Metal ops recorded into those parts (in
/// that order; [`part_ops`]).
#[cfg(windows)]
pub(crate) type Parts = Vec<(Vec<ValueWait>, Vec<Detached>, Vec<usize>, crate::queue::MetalOps)>;

/// Adds a part's Metal `ops` (and, without a host GPU, the textures its
/// host list's commands read: they are checked before the ops run) to an
/// entry's.
#[cfg(windows)]
fn add_part_ops(into: &mut crate::queue::MetalOps, ops: &[std::sync::Arc<crate::backend::metal::MetalOp>], host: &crate::host::HostList) {
    if ops.is_empty() {
        return;
    }
    if crate::host::null_gpu() {
        host.metal_texture_inputs(&mut into.textures);
    }
    into.commands.extend_from_slice(ops);
}

/// Takes the host sides of the submitted `lists`, part by part ([`cut`]),
/// and leaves each list a new, closed host list for its next reset, as
/// [`detach`] does. What comes back is in the order the queue runs it: a
/// new entry starts at every part that has waits; host lists without
/// waits join the entry before them. The list's upload memory and draw
/// state (its dynamic descriptor slots) go with its last part, which runs
/// last. Each entry carries the Metal ops of its parts ([`part_ops`];
/// switched off, the last entry carries all of them).
/// shortcut: a list the submission names a second time runs again only if
/// it has one part and that part is in the entry being filled; otherwise
/// the second naming is dropped (logged once).
#[cfg(windows)]
pub(crate) fn detach_parts(lists: &[This]) -> Parts {
    type Ops = Vec<std::sync::Arc<crate::backend::metal::MetalOp>>;
    let metal = crate::backend::metal::backend().is_some();
    let mut parts: Parts = vec![(Vec::new(), Vec::new(), Vec::new(), Default::default())];
    // The lists taken: where its one host list is (entry, place) and its
    // Metal ops, or none for a list of several parts.
    let mut seen: Vec<(This, Option<(usize, usize, Ops)>)> = Vec::new();
    for &this in lists {
        if this.is_null() {
            continue;
        }
        if let Some((_, at)) = seen.iter().find(|(t, _)| *t == this) {
            match at {
                Some((entry, place, ops)) if entry + 1 == parts.len() => {
                    let (_, taken, order, mine) = &mut parts[*entry];
                    order.push(*place);
                    add_part_ops(mine, ops, taken[*place].host());
                }
                _ => {
                    static ONCE: std::sync::Once = std::sync::Once::new();
                    ONCE.call_once(|| {
                        tracing::warn!("a list named twice by a submission that waits for memory values runs once")
                    });
                }
            }
            continue;
        }
        let Some(fresh) = fresh_list() else {
            continue;
        };
        // A new host list is open; the title's next call on its list is a
        // reset, which wants it closed.
        fresh.close();
        // SAFETY: one of our lists, closed and submitted: nothing records
        // into it until the title resets it.
        let list = unsafe { &mut *this.cast_mut().cast::<List>() };
        let Some(host) = list.host.replace(fresh) else {
            continue;
        };
        let earlier = std::mem::take(&mut list.earlier);
        let gate = std::mem::take(&mut list.gate);
        list.metal_mark = 0;
        let uploads = std::mem::take(&mut *list.uploads.lock().unwrap_or_else(|e| e.into_inner()));
        let state = std::mem::take(&mut *list.state.lock().unwrap_or_else(|e| e.into_inner()));
        let single = earlier.is_empty() && gate.is_empty();
        let all: Ops = if metal { state.metal.clone() } else { Vec::new() };
        let ops = split_at_ends(&all, earlier.iter().map(|part| part.metal_end));
        let mut pieces: Vec<(Vec<ValueWait>, Detached)> = earlier
            .into_iter()
            .map(|part| {
                (
                    part.waits,
                    Detached {
                        host: part.host,
                        _uploads: Vec::new(),
                        _state: Default::default(),
                    },
                )
            })
            .collect();
        pieces.push((
            gate,
            Detached {
                host,
                _uploads: uploads,
                _state: state,
            },
        ));
        let mut last = None;
        for ((waits, detached), ops) in pieces.into_iter().zip(ops) {
            if !waits.is_empty() {
                parts.push((waits, Vec::new(), Vec::new(), Default::default()));
            }
            let entry = parts.len() - 1;
            let (_, taken, order, mine) = &mut parts[entry];
            let place = taken.len();
            order.push(place);
            add_part_ops(mine, &ops, detached.host());
            taken.push(detached);
            last = Some((entry, place, ops));
        }
        seen.push((this, if single { last } else { None }));
    }
    // (The first entry is empty if the first list begins with a wait.)
    parts.retain(|(_, taken, _, _)| !taken.is_empty());
    parts
}

/// Takes the host sides of submitted lists (each once, however often the
/// submission names it) and leaves each list a new, closed host list for
/// its next reset: what was taken, and which of them run in what order.
#[cfg(windows)]
pub(crate) fn detach(lists: &[This]) -> (Vec<Detached>, Vec<usize>) {
    let mut taken: Vec<(This, Detached)> = Vec::new();
    let mut order = Vec::new();
    for &this in lists {
        if this.is_null() {
            continue;
        }
        if let Some(i) = taken.iter().position(|(t, _)| *t == this) {
            order.push(i);
            continue;
        }
        let Some(fresh) = fresh_list() else {
            continue;
        };
        // A new host list is open; the title's next call on its list is a
        // reset, which wants it closed.
        fresh.close();
        let list = this.cast_mut().cast::<List>();
        // SAFETY: one of our lists, closed and submitted: nothing records
        // into it until the title resets it.
        let (host, uploads, state) = unsafe {
            let Some(host) = (*list).host.replace(fresh) else {
                continue;
            };
            let uploads =
                std::mem::take(&mut *(*list).uploads.lock().unwrap_or_else(|e| e.into_inner()));
            let state =
                std::mem::take(&mut *(*list).state.lock().unwrap_or_else(|e| e.into_inner()));
            (host, uploads, state)
        };
        order.push(taken.len());
        taken.push((
            this,
            Detached {
                host,
                _uploads: uploads,
                _state: state,
            },
        ));
    }
    (taken.into_iter().map(|(_, d)| d).collect(), order)
}

pub(crate) extern "system" fn create_allocator(
    _: This,
    kind: u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    let allocator = Box::new(Allocator {
        object: Object::new(&ALLOCATOR_FUNCTIONS),
        kind,
    });
    object::hand_out(ALLOCATOR, allocator, iid, &ALLOCATOR_IIDS, out)
}

/// Lists start open, as in D3D12.
pub(crate) extern "system" fn create_list(
    _: This,
    _nodes: u32,
    kind: u32,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    new_list(kind, allocator, pipeline, iid, out)
}

/// The console's list creation: type, flags, node mask and barrier batch
/// size in a description.
#[repr(C)]
#[derive(Debug)]
pub(crate) struct ListDesc {
    kind: u32,
    flags: u32,
    nodes: u32,
    barrier_batch: u32,
}

pub(crate) extern "system" fn create_list_x(
    _: This,
    desc: *const ListDesc,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(?desc, "console command list");
    new_list(desc.kind, allocator, pipeline, iid, out)
}

/// `pipeline` is the list's initial pipeline (null: none), bound until the
/// title sets another, as after a reset.
fn new_list(
    kind: u32,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    tracing::debug!(kind, "command list");
    let list = Box::new(List {
        object: if crate::device::newer() {
            Object::new(&NEWER_LIST_FUNCTIONS)
        } else {
            Object::new(&LIST_FUNCTIONS)
        },
        kind,
        put: [0; 5],
        reserved: [0; 64],
        graphics_root_headers: [0; 128],
        compute_root_headers: [0; 128],
        pipeline_shadow: [0; 8],
        newer: [0; 256],
        uploads: Default::default(),
        records: crate::record::RecordArea::new(),
        #[cfg(target_os = "macos")]
        native_commands: std::sync::Mutex::new(Vec::new()),
        #[cfg(windows)]
        host: crate::host::host().and_then(|h| match h.new_list() {
            Ok(list) => Some(list),
            Err(e) => {
                tracing::warn!(error = %e, "no host command list");
                None
            }
        }),
        #[cfg(windows)]
        state: {
            let mut state = crate::draw::State::default();
            state.set_pipeline(pipeline);
            std::sync::Mutex::new(state)
        },
        #[cfg(windows)]
        earlier: Vec::new(),
        #[cfg(windows)]
        gate: Vec::new(),
        #[cfg(windows)]
        metal_mark: 0,
    });
    #[cfg(not(windows))]
    let _ = pipeline;
    // T2.3b: on non-Windows the list records into the empty command sink
    // instead of a D3D12 `HostList`; the queue submission flushes it.
    #[cfg(not(windows))]
    crate::sink::command_sink().record(crate::sink::SinkCommand::ListCreated { kind });
    object::hand_out(LIST, list, iid, &LIST_IIDS, out)
}

extern "system" fn allocator_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &ALLOCATOR_IIDS).then_some(this);
    object::answer(ALLOCATOR, iid, found, out)
}
extern "system" fn allocator_release(this: This) -> u32 {
    object::release_boxed::<Allocator>(this)
}
/// Nothing is recorded, so there is nothing to free.
extern "system" fn allocator_reset(_: This) -> HRESULT {
    S_OK
}

extern "system" fn list_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    count_slot(0);
    object::answer(LIST, iid, object::is(iid, &LIST_IIDS).then_some(this), out)
}
extern "system" fn list_release(this: This) -> u32 {
    count_slot(2);
    object::release_boxed::<List>(this)
}
extern "system" fn list_type(this: This) -> u32 {
    count_slot(8);
    // SAFETY: `this` is one of our lists.
    unsafe { (*this.cast::<List>()).kind }
}
extern "system" fn close(this: This) -> HRESULT {
    count_slot(9);
    #[cfg(windows)]
    {
        if let Some(host) = host_list(this) {
            host.close();
        }
        // Replay the stage-A records back into the portable shadow before the
        // list submits (REPORT §3.9). Coupled host resources are not resolved
        // here; a partial mirror after overflow is skipped by the decoder.
        // SAFETY: the title passes one of our lists; Close runs after recording.
        let list = unsafe { &*this.cast::<List>() };
        #[cfg(feature = "diagnostics")]
        if list.records.overflowed() {
            use std::sync::atomic::Ordering;
            RECORD_AREAS.fetch_add(1, Ordering::Relaxed);
            RECORD_DROPS.fetch_add(list.records.dropped().into(), Ordering::Relaxed);
        }
        list.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .decode_records(&list.records);
    }
    // T2.3b: list close ends the recording phase on the empty sink.
    #[cfg(not(windows))]
    crate::sink::command_sink().record(crate::sink::SinkCommand::ListClosed);
    S_OK
}
extern "system" fn reset(this: This, allocator: This, pipeline: This) -> HRESULT {
    count_slot(10);
    #[cfg(windows)]
    metal_ordered(this);
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    // Every submission of the list has run (submissions are waited for).
    // SAFETY: the title passes one of our lists.
    let uploads = unsafe { &(*this.cast::<List>()).uploads };
    uploads.lock().unwrap_or_else(|e| e.into_inner()).clear();
    // The records go back to the empty buffer like the uploads (REPORT §3.9
    // lifecycle): the list recording starts from a clean area.
    // SAFETY: the title passes one of our lists, and neither records into it
    // nor submits it during its reset.
    unsafe { &mut *this.cast_mut().cast::<List>() }.records.reset();
    #[cfg(target_os = "macos")]
    // SAFETY: the caller supplied a live list and reset excludes recording.
    unsafe { &*this.cast::<List>() }.native_commands.lock().unwrap_or_else(|e| e.into_inner()).clear();
    // The parts of a recording that was cut and never submitted go with it
    // (a submission takes the parts it runs).
    #[cfg(windows)]
    {
        // SAFETY: the title passes one of our lists, and neither records
        // into it nor submits it during its reset.
        let list = unsafe { &mut *this.cast_mut().cast::<List>() };
        list.earlier.clear();
        list.gate.clear();
        list.metal_mark = 0;
    }
    #[cfg(windows)]
    with_state(this, |host, state| {
        host.reset();
        state.reset(pipeline);
    });
    #[cfg(not(windows))]
    let _ = (this, pipeline);
    S_OK
}

/// A resource barrier as titles pass it: type, flags, then a resource and
/// either a subresource and two states (transition) or a second resource
/// (aliasing). The same layout as the host's.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Barrier {
    kind: u32,
    flags: u32,
    first: This,
    second: u64,
    last: u64,
}

/// The barrier on host resources, or `None` if it names a resource the host
/// GPU does not have (buffers so far).
#[cfg(windows)]
fn host_barrier(list: &crate::host::HostList, b: &Barrier) -> Option<Barrier> {
    use windows::core::Interface;
    let host = |r: This| crate::resource::host_resource(r).map(|h| h.as_raw().cast_const().cast());
    match b.kind {
        0 => {
            // A split barrier's first half: its second half transitions.
            const BEGIN_ONLY: u32 = 1;
            if b.flags & BEGIN_ONLY != 0 {
                return None;
            }
            // shortcut: whole resources, from the state the list tracked
            // (`HostList::transition`); subresources are not told apart.
            let wanted = crate::host::texture_state(b.last as u32);
            let (texture, before) = list.transition(b.first, wanted)?;
            Some(Barrier {
                kind: 0,
                flags: 0,
                first: texture.as_raw().cast_const().cast(),
                second: 0xffff_ffff | (u64::from(before) << 32),
                last: u64::from(crate::host::legal_state(texture, wanted)),
            })
        }
        1 => Some(Barrier {
            first: if b.first.is_null() {
                b.first
            } else {
                host(b.first)?
            },
            second: if b.second == 0 {
                0
            } else {
                host(b.second as This)? as u64
            },
            ..*b
        }),
        2 => Some(Barrier {
            first: if b.first.is_null() {
                b.first
            } else {
                // A depth texture's unordered access is its colour twin's
                // (the host gives the depth texture none): the barrier is
                // on the texture shaders write.
                match crate::resource::twin_resource(b.first) {
                    Some(twin) => twin.as_raw().cast_const().cast(),
                    None => host(b.first)?,
                }
            },
            ..*b
        }),
        _ => None,
    }
}

/// An unordered access barrier on every resource: earlier shader writes
/// finish before later work reads or writes.
const UAV_BARRIER: Barrier = Barrier {
    kind: 2,
    flags: 0,
    first: std::ptr::null(),
    second: 0,
    last: 0,
};

/// Returns the console's barrier "actions" (none).
extern "system" fn barrier(this: This, count: u32, barriers: *const Barrier) -> u32 {
    count_slot(26);
    #[cfg(windows)]
    metal_ordered(this);
    #[cfg(windows)]
    if let Some(list) = host_list(this)
        && !barriers.is_null()
    {
        // SAFETY: the title passes `count` barriers.
        let barriers = unsafe { std::slice::from_raw_parts(barriers, count as usize) };
        let mut host: Vec<Barrier> = barriers
            .iter()
            .filter_map(|b| host_barrier(list, b))
            .collect();
        // Buffers have host copies, not resources the barrier can name:
        // a barrier on one waits for every shader write before it.
        if barriers.iter().any(|b| {
            b.kind != 1 && !b.first.is_null() && crate::resource::buffer_bytes(b.first).is_some()
        }) {
            host.push(UAV_BARRIER);
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::WaitsForBuffers, 1);
        }
        if !host.is_empty() {
            use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_BARRIER;
            const _: () = assert!(size_of::<Barrier>() == size_of::<D3D12_RESOURCE_BARRIER>());
            // SAFETY: the same layout; borrowed resource pointers, never
            // released through this slice.
            let host = unsafe {
                std::slice::from_raw_parts(
                    host.as_ptr().cast::<D3D12_RESOURCE_BARRIER>(),
                    host.len(),
                )
            };
            // SAFETY: an open list and live resources.
            unsafe { list.list.ResourceBarrier(host) };
        }
    }
    0
}

/// Moves a title texture's host copy to `state` in the list, if needed.
#[cfg(windows)]
pub(crate) fn ensure_state(list: &crate::host::HostList, resource: This, state: u32) {
    use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATES as State;
    if let Some((texture, before)) = list.transition(resource, state) {
        let state = crate::host::legal_state(texture, state);
        let barrier = crate::host::transition(texture, State(before as i32), State(state as i32));
        // SAFETY: an open list and a live texture.
        unsafe { list.list.ResourceBarrier(&[barrier]) };
    }
}

#[cfg(windows)]
const COPY_DEST: u32 = 0x400;
#[cfg(windows)]
const COPY_SOURCE: u32 = 0x800;

/// `len` bytes at `offset` of a title buffer, if they are inside it.
#[cfg(windows)]
fn buffer_range(buffer: This, offset: u64, len: u64) -> Option<*mut u8> {
    let (data, size) = crate::resource::buffer_bytes(buffer)?;
    let end = offset.checked_add(len)?;
    if end > size {
        tracing::warn!(offset, len, size, "copy outside its buffer");
        return None;
    }
    // SAFETY: inside the buffer, checked above.
    Some(unsafe { data.add(offset as usize) })
}

/// Buffer to buffer: both are host memory, copied at submission.
extern "system" fn copy_buffer_region(
    this: This,
    dst: This,
    dst_offset: u64,
    src: This,
    src_offset: u64,
    len: u64,
) {
    count_slot(15);
    #[cfg(windows)]
    metal_ordered(this);
    #[cfg(windows)]
    if let Some(list) = host_list(this)
        && let Some(to) = buffer_range(dst, dst_offset, len)
        && let Some(from) = buffer_range(src, src_offset, len)
    {
        record_buffer_copy(this, list, to, from, len as usize);
    }
    #[cfg(not(windows))]
    let _ = (this, dst, dst_offset, src, src_offset, len);
}

#[cfg(windows)]
fn record_buffer_copy(this: This, list: &crate::host::HostList, to: *mut u8, from: *const u8, bytes: usize) {
    if bytes != 0 && crate::host::null_gpu() && crate::backend::metal_draw::draws_on() {
        let op = crate::backend::metal::MetalOp::BufferCopy { dst: to as usize, src: from as usize, bytes };
        // SAFETY: this is the title's live command list.
        unsafe { &(*this.cast::<List>()).state }.lock().unwrap_or_else(|e| e.into_inner()).metal.push(std::sync::Arc::new(op));
    } else {
        list.defer_copy(to, from, bytes);
    }
}

/// Whether one of two resources is a target in a stand-in format and the
/// other is not ([`crate::resource::target_format`]): their texels differ
/// in size, so the host cannot copy between them (logged once).
#[cfg(windows)]
fn unlike(dst: This, src: This) -> bool {
    let unlike = crate::resource::stands_in(dst) != crate::resource::stands_in(src);
    if unlike {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::warn!(?dst, ?src, "copy between a stand-in target and title-format texels skipped")
        });
    }
    unlike
}

extern "system" fn copy_resource(this: This, dst: This, src: This) {
    count_slot(17);
    #[cfg(windows)]
    metal_ordered(this);
    #[cfg(windows)]
    {
        let Some(list) = host_list(this) else {
            return;
        };
        if let (Some(to), Some(from)) = (
            crate::resource::host_resource(dst),
            crate::resource::host_resource(src),
        ) {
            if unlike(dst, src) {
                return;
            }
            // A source the title fills itself is uploaded first (upstream
            // PR #671): a copy read whatever the host texture held.
            if crate::texture::title_written(from) {
                crate::texture::upload(list, src, from);
            }
            // Depth textures shaders also write: what they wrote, first.
            list.twin_use(dst, false, true);
            list.twin_use(src, false, false);
            ensure_state(list, dst, COPY_DEST);
            ensure_state(list, src, COPY_SOURCE);
            crate::texture::host_written(dst);
            #[cfg(feature = "diagnostics")]
            list.note_op(|| format!("copy resource {src:?} to {dst:?}"));
            // SAFETY: an open list and live textures.
            unsafe { list.list.CopyResource(to, from) };
            if crate::backend::metal_draw::draws_on() {
                metal_copy(this, src, 0, dst, 0, [0; 3], None, true);
            }
        } else if let (Some((to, a)), Some((from, b))) = (
            crate::resource::buffer_bytes(dst),
            crate::resource::buffer_bytes(src),
        ) {
            record_buffer_copy(this, list, to, from, a.min(b) as usize);
        }
    }
    #[cfg(target_os = "macos")]
    if let Some(command) = crate::backend::metal_native::Command::copy(dst, src) {
        push_native_command(this, command);
    }
    #[cfg(not(any(windows, target_os = "macos")))]
    let _ = (this, dst, src);
}

extern "system" fn copy_resource_x(this: This, dst: This, src: This, _flags: u32) {
    count_slot(84);
    #[cfg(windows)]
    metal_ordered(this);
    copy_resource(this, dst, src);
}

/// A copy location as titles pass it, laid out as the host's: a resource,
/// then a subresource index (type 0) or a placed footprint (type 1).
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct CopyLocation {
    resource: This,
    kind: u32,
    footprint: crate::resource::PlacedFootprint,
}

/// Texture to texture on the GPU; buffer to texture through an upload
/// buffer filled at submission. Texture to buffer (read back) is not done
/// yet.
extern "system" fn copy_texture_region(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
) {
    count_slot(16);
    #[cfg(windows)]
    metal_ordered(this);
    #[cfg(windows)]
    {
        use windows::Win32::Graphics::Direct3D12::{D3D12_BOX, D3D12_TEXTURE_COPY_LOCATION};
        use windows::core::Interface;
        const FOOTPRINT: u32 = 1;
        // SAFETY: the title passes both locations (null is tolerated).
        let (Some(list), Some(&dst), Some(&src)) =
            (host_list(this), unsafe { dst.as_ref() }, unsafe {
                src.as_ref()
            })
        else {
            return;
        };
        let Some(to) = crate::resource::host_resource(dst.resource) else {
            // Texture to buffer: a read back. The list copies the texels
            // into a host buffer of ours; once it has run they go to the
            // title's buffer (`HostList::defer_read_back`).
            // The title reads two tiny float targets back every frame (5x1
            // and 1x1 RGBA32F, 80 and 16 bytes: run 90), and read a buffer
            // nobody wrote. `VICTORY_READ_BACK=0` leaves them unmade, as
            // before.
            static COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let n = COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            let made = if crate::host::null_gpu() && crate::backend::metal_draw::draws_on() {
                metal_readback_row(this, dst, [x, y, z], src, source_box)
            } else {
                read_back(list, dst, x, y, z, src, source_box)
            };
            // The GPU writes the title's buffer when the list runs (P5
            // judge, live for a few frames; nothing unless it is on).
            if made.is_ok()
                && crate::backend::metal_texown::on()
                && let Some(bytes) = dst.footprint.bytes()
                && let Some(at) = crate::resource::buffer_bytes(dst.resource).map(|(data, _)| data as usize + dst.footprint.offset as usize)
            {
                crate::backend::metal_texown::note(crate::backend::metal_texown::Kind::GpuWrite, at, bytes as usize);
            }
            if n <= 16 || n.is_multiple_of(4096) || made.is_err() {
                static REFUSED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                if made.is_err() && REFUSED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) >= 16 {
                    return;
                }
                let source = crate::resource::host_resource(src.resource).map(|r| {
                    // SAFETY: a live resource.
                    let d = unsafe { r.GetDesc() };
                    format!("{}x{} f{} mips {}", d.Width, d.Height, d.Format.0, d.MipLevels)
                });
                tracing::info!(
                    copies = n,
                    made = ?made,
                    source = ?source,
                    source_kind = src.kind,
                    destination_kind = dst.kind,
                    destination_offset = dst.footprint.offset,
                    destination_bytes = ?dst.footprint.bytes(),
                    "a texture to buffer copy (a read back)"
                );
            }
            return;
        };
        if unlike(dst.resource, src.resource) {
            return;
        }
        let mut from = src;
        let _upload; // keeps the source alive while this call records it
        #[cfg(feature = "diagnostics")]
        let mut read = None;
        if src.kind == FOOTPRINT {
            let (Some(host), Some(bytes)) = (crate::host::host(), src.footprint.bytes()) else {
                return;
            };
            let Some(data) = buffer_range(src.resource, src.footprint.offset, bytes) else {
                return;
            };
            let Some((buffer, staging)) = list.upload(host, bytes) else {
                return;
            };
            // The list owns this mapped D3D12 upload buffer. Wine can report
            // its address as MEM_FREE, so use the host-upload path.
            list.defer_fill(staging, data, bytes as usize);
            from.resource = buffer.as_raw().cast_const().cast();
            from.footprint.offset = 0;
            #[cfg(feature = "diagnostics")]
            {
                // SAFETY: a live buffer.
                read = Some((unsafe { buffer.GetGPUVirtualAddress() }, bytes));
            }
            _upload = buffer;
        } else {
            let Some(texture) = crate::resource::host_resource(src.resource) else {
                return;
            };
            list.twin_use(src.resource, false, false);
            if crate::texture::title_written(texture) {
                crate::texture::upload(list, src.resource, texture);
            }
            ensure_state(list, src.resource, COPY_SOURCE);
            from.resource = texture.as_raw().cast_const().cast();
        }
        // A depth texture shaders also write: what they wrote, first (the
        // source above too).
        list.twin_use(dst.resource, false, true);
        ensure_state(list, dst.resource, COPY_DEST);
        crate::texture::host_written(dst.resource);
        let mut to_location = dst;
        to_location.resource = to.as_raw().cast_const().cast();
        let host_box = (!source_box.is_null()).then(|| source_box.cast::<D3D12_BOX>());
        #[cfg(feature = "diagnostics")]
        {
            let text = || {
                // SAFETY: a live texture; the box is the title's or null.
                let (d, b) = unsafe { (to.GetDesc(), host_box.map(|b| *b)) };
                format!(
                    "copy to {:?} {}x{} f{} sub/kind {} at {x},{y},{z} from {:?} kind {} footprint {:?} box {b:?}",
                    dst.resource,
                    d.Width,
                    d.Height,
                    d.Format.0,
                    dst.kind,
                    src.resource,
                    src.kind,
                    (src.kind == FOOTPRINT).then_some(src.footprint)
                )
            };
            match read {
                Some(range) => list.note_read(text, range),
                None => list.note_op(text),
            }
        }
        const _: () =
            assert!(size_of::<CopyLocation>() == size_of::<D3D12_TEXTURE_COPY_LOCATION>());
        // SAFETY: an open list; both locations in the host's layout, naming
        // live resources; the box is the title's (same layout).
        unsafe {
            list.list.CopyTextureRegion(
                (&raw const to_location).cast(),
                x,
                y,
                z,
                (&raw const from).cast(),
                host_box,
            )
        };
        // Texture to texture on Metal too (F50), in list order.
        if crate::backend::metal_draw::draws_on() && src.kind == FOOTPRINT && dst.kind != FOOTPRINT {
            crate::backend::metal_draw::note_write(dst.resource as usize, 4);
        }
        if crate::backend::metal_draw::draws_on() && src.kind != FOOTPRINT && dst.kind != FOOTPRINT {
            // SAFETY: a subresource location's union starts with its index.
            let (si, di) = unsafe {
                (
                    (&raw const src.footprint).cast::<u32>().read_unaligned(),
                    (&raw const dst.footprint).cast::<u32>().read_unaligned(),
                )
            };
            // SAFETY: the title's box or null (left, top, front, right, bottom, back).
            let source = unsafe { source_box.as_ref() }.copied();
            metal_copy(this, src.resource, si, dst.resource, di, [x, y, z], source, false);
        }
    }
    #[cfg(not(windows))]
    let _ = (this, dst, x, y, z, src, source_box);
}

/// A texture copy on Metal too (`VICTORY_METAL_DRAW=1`): whole resources, or
/// subresource `si` of `src` (its `source` box, else all of it) to `di` of
/// `dst` at `at`, recorded into the list in order.
#[cfg(windows)]
#[allow(clippy::too_many_arguments)]
fn metal_copy(this: This, src: This, si: u32, dst: This, di: u32, at: [u32; 3], source: Option<[u32; 6]>, whole: bool) {
    use crate::backend::metal_copy::{decode_subresource, subresource_dims};
    let Some(m) = crate::backend::metal::backend() else { return };
    let _pool = victory_metal::Pool::new();
    let (Some(s), Some(d)) = (m.texture_for(src), m.texture_for(dst)) else { return };
    crate::backend::metal_draw::note_write(dst as usize, 2);
    // (plane, mip, slice)
    let (Some((sp, sl, ss)), Some((dp, dl, ds))) = (decode_subresource(si, s.mips, s.slices.max(1)), decode_subresource(di, d.mips, d.slices.max(1))) else {
        return;
    };
    if s.pixel.0 == 260 && d.pixel.0 == 252 &&
        (sp != 0 || dp != 0 || s.desc.sample_count > 1 || d.desc.sample_count > 1 ||
         (whole && (s.mips > 1 || d.mips > 1 || s.slices > 1 || d.slices > 1))) { return; }
    let three_d = s.desc.dimension == 4;
    let dims = subresource_dims(s.desc.width, s.desc.height.max(1), u32::from(s.desc.depth_or_array_size.max(1)), sl, three_d);
    let (origin, size) = match source {
        Some(b) => (
            [u64::from(b[0]), u64::from(b[1]), u64::from(b[2])],
            [u64::from(b[3].saturating_sub(b[0])), u64::from(b[4].saturating_sub(b[1])), u64::from(b[5].saturating_sub(b[2])).max(1)],
        ),
        None => ([0; 3], dims),
    };
    if size.contains(&0) {
        return;
    }
    let copy = crate::backend::metal_draw::MetalTexCopy {
        src: s,
        dst: d,
        whole,
        src_slice: ss,
        src_level: sl,
        src_origin: origin,
        size,
        dst_slice: ds,
        dst_level: dl,
        dst_origin: at.map(u64::from),
    };
    // SAFETY: the title passes one of our lists.
    let state = unsafe { &(*this.cast::<List>()).state };
    state.lock().unwrap_or_else(|e| e.into_inner()).metal.push(std::sync::Arc::new(crate::backend::metal::MetalOp::Copy(copy)));
}

/// Records a texture to buffer copy (a read back) of [`copy_texture_region`]
/// into `list`, or says why not.
#[cfg(windows)]
fn metal_readback_row(this: This, dst: CopyLocation, at: [u32; 3], src: CopyLocation, source_box: *const [u32; 6]) -> Result<(), &'static str> {
    if dst.kind != 1 || src.kind != 0 || src.footprint.offset as u32 != 0 || at != [0; 3] {
        return Err("unsupported Metal readback location");
    }
    let m = crate::backend::metal::backend().ok_or("no Metal device")?;
    let t = m.texture_for(src.resource).ok_or("no Metal readback source")?;
    let w = t.texture.width();
    if t.pixel.0 != 125 || t.desc.dimension != 3 || t.texture.height() != 1 || t.desc.sample_count > 1 || w > 16384 {
        return Err("not a single RGBA32F row");
    }
    // SAFETY: a non-null source box is supplied by the title for this call.
    if !source_box.is_null() && unsafe { *source_box } != [0, 0, 0, w as u32, 1, 1] {
        return Err("partial Metal readback");
    }
    let (_, [_, bytes, rows, _]) = dst.footprint.host_rows().ok_or("unknown readback footprint")?;
    if rows != 1 || bytes != w * 16 { return Err("Metal readback footprint mismatch"); }
    let ptr = buffer_range(dst.resource, dst.footprint.offset, bytes).ok_or("outside readback destination")?;
    let (buffer, offset) = m.chunks().window_buffer(ptr as u64, bytes).ok_or("unmapped readback destination")?;
    if offset % 4 != 0 { return Err("unaligned Metal readback"); }
    let op = crate::backend::metal::MetalOp::FloatRowReadback { src: t.texture.clone(), _owner: Some(t), dst: buffer, offset, width: w as u32 };
    // SAFETY: this is the title's live command list.
    unsafe { &(*this.cast::<List>()).state }.lock().unwrap_or_else(|e| e.into_inner()).metal.push(std::sync::Arc::new(op));
    Ok(())
}

#[cfg(windows)]
#[allow(clippy::too_many_arguments)] // the method's own arguments
fn read_back(
    list: &crate::host::HostList,
    dst: CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: CopyLocation,
    source_box: *const [u32; 6],
) -> Result<(), &'static str> {
    use windows::Win32::Graphics::Direct3D12::D3D12_BOX;
    use windows::core::Interface;
    const FOOTPRINT: u32 = 1;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_READ_BACK").is_none_or(|v| v != "0")) {
        return Err("switched off");
    }
    if dst.kind != FOOTPRINT || src.kind == FOOTPRINT {
        return Err("not a texture subresource into a placed footprint");
    }
    if (x, y, z) != (0, 0, 0) {
        return Err("a destination corner other than the footprint's");
    }
    let host = crate::host::host().ok_or("no host")?;
    let (footprint, [size, row, rows, pitch]) = dst.footprint.host_rows().ok_or("an unknown format")?;
    // The title's buffer holds every row at its own pitch.
    let bytes = pitch * (rows - 1) + row;
    let data = buffer_range(dst.resource, dst.footprint.offset, bytes).ok_or("a destination outside its buffer")?;
    let texture = crate::resource::host_resource(src.resource).ok_or("no host texture")?;
    let buffer = host.read_back_buffer(size).ok_or("no read-back buffer")?;
    // As a texture source of any copy: what shaders wrote to a depth twin
    // and what the title wrote itself first, then the state.
    list.twin_use(src.resource, false, false);
    if crate::texture::title_written(texture) {
        crate::texture::upload(list, src.resource, texture);
    }
    ensure_state(list, src.resource, COPY_SOURCE);
    let mut from = src;
    from.resource = texture.as_raw().cast_const().cast();
    let mut to = dst;
    to.resource = buffer.as_raw().cast_const().cast();
    to.footprint = footprint;
    let host_box = (!source_box.is_null()).then(|| source_box.cast::<D3D12_BOX>());
    #[cfg(feature = "diagnostics")]
    list.note_op(|| {
        format!(
            "read back of {:?} sub {} into buffer {:?}+{:#x}: {rows} rows of {row} bytes",
            src.resource, src.footprint.offset as u32, dst.resource, dst.footprint.offset
        )
    });
    // SAFETY: an open list; both locations in the host's layout (asserted
    // in `copy_texture_region`), naming a live texture and our buffer, which
    // the list keeps until it is reset; the box is the title's.
    unsafe {
        list.list
            .CopyTextureRegion((&raw const to).cast(), 0, 0, 0, (&raw const from).cast(), host_box)
    };
    list.defer_read_back(buffer, data, [row as usize, rows as usize, pitch as usize]);
    Ok(())
}

#[allow(clippy::too_many_arguments)] // the method's own arguments
extern "system" fn copy_texture_region_x(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
    _flags: u32,
) {
    count_slot(83);
    #[cfg(windows)]
    metal_ordered(this);
    copy_texture_region(this, dst, x, y, z, src, source_box);
}

extern "system" fn resolve(
    this: This,
    dst: This,
    dst_sub: u32,
    src: This,
    src_sub: u32,
    format: u32,
) {
    count_slot(19);
    #[cfg(windows)]
    metal_ordered(this);
    #[cfg(windows)]
    if crate::backend::metal_draw::draws_on() && metal_resolve(this, dst, dst_sub, src, src_sub, format).is_none() {
        crate::backend::metal_draw::note_write(dst as usize, 3);
    }
    #[cfg(windows)]
    if let Some(list) = host_list(this)
        && let (Some(to), Some(from)) = (
            crate::resource::host_resource(dst),
            crate::resource::host_resource(src),
        )
    {
        use windows::Win32::Foundation::RECT;
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_RESOLVE_MODE_AVERAGE, ID3D12GraphicsCommandList1,
        };
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
        use windows::core::Interface;
        const RESOLVE_DEST: u32 = 0x1000;
        const RESOLVE_SOURCE: u32 = 0x2000;
        if unlike(dst, src) {
            return;
        }
        // Depth textures shaders also write: what they wrote, first.
        list.twin_use(dst, false, true);
        list.twin_use(src, false, false);
        ensure_state(list, dst, RESOLVE_DEST);
        ensure_state(list, src, RESOLVE_SOURCE);
        crate::texture::host_written(dst);
        #[cfg(feature = "diagnostics")]
        list.note_op(|| format!("resolve {src:?} to {dst:?} format {format}"));
        // SAFETY: an open list and live textures; the region is inside both.
        unsafe {
            let (a, b) = (to.GetDesc(), from.GetDesc());
            let format = if crate::resource::stands_in(dst) { a.Format } else { DXGI_FORMAT(format as i32) };
            if (a.Width, a.Height) == (b.Width, b.Height) {
                list.list
                    .ResolveSubresource(to, dst_sub, from, src_sub, format);
            } else if let Ok(list1) = list.list.cast::<ID3D12GraphicsCommandList1>() {
                // The console clips a larger source to the destination.
                let rect = RECT {
                    left: 0,
                    top: 0,
                    right: a.Width.min(b.Width) as i32,
                    bottom: a.Height.min(b.Height) as i32,
                };
                list1.ResolveSubresourceRegion(
                    to,
                    dst_sub,
                    0,
                    0,
                    from,
                    src_sub,
                    Some(&rect),
                    format,
                    D3D12_RESOLVE_MODE_AVERAGE,
                );
            }
        }
    }
    #[cfg(not(windows))]
    let _ = (this, dst, dst_sub, src, src_sub, format);
}

#[cfg(windows)]
fn metal_resolve(this: This, dst: This, dst_sub: u32, src: This, src_sub: u32, format: u32) -> Option<()> {
    use crate::backend::metal::{MetalOp, backend};
    use crate::backend::metal_copy::decode_subresource;
    use crate::backend::metal_draw::MetalResolve;
    use crate::backend::metal_texture::{is_depth_pixel, pixel_format};
    use victory_metal::clear_resolve::ResolveRegion;

    let m = backend()?;
    let _pool = victory_metal::Pool::new();
    let (s, d) = (m.texture_for(src)?, m.texture_for(dst)?);
    if s.desc.dimension != 3 || d.desc.dimension != 3 || s.desc.sample_count <= 1
        || d.desc.sample_count > 1 || s.desc.flags & 3 == 0
    {
        return None;
    }
    let (Some((0, 0, ss)), Some((0, dl, ds))) = (
        decode_subresource(src_sub, s.mips, s.slices),
        decode_subresource(dst_sub, d.mips, d.slices),
    ) else { return None };
    let pixel = if format == 0 { d.pixel } else { pixel_format(format)? };
    if [s.pixel, d.pixel, pixel].into_iter().any(|p| is_depth_pixel(p.0))
        && (s.pixel != pixel || d.pixel != pixel || d.desc.flags & 2 == 0)
    {
        return None;
    }

    let src_size = [s.texture.width() as u32, s.texture.height() as u32];
    let dst_size = [(d.texture.width() as u32 >> dl).max(1), (d.texture.height() as u32 >> dl).max(1)];
    // Match the console's clipped resolve, using sizes at the selected mip.
    let region = (src_size != dst_size).then_some(ResolveRegion {
        src_origin: [0; 2],
        dst_origin: [0; 2],
        size: [src_size[0].min(dst_size[0]), src_size[1].min(dst_size[1])],
    });
    let op = MetalOp::Resolve(MetalResolve {
        _src_owner: Some(s.clone()),
        _dst_owner: Some(d.clone()),
        src: s.texture.clone(),
        src_slice: ss as u16,
        dst: d.texture.clone(),
        dst_level: dl as u16,
        dst_slice: ds as u16,
        format: pixel,
        region,
    });
    // SAFETY: the title passes one of our lists.
    let state = unsafe { &(*this.cast::<List>()).state };
    state.lock().unwrap_or_else(|e| e.into_inner()).metal.push(std::sync::Arc::new(op));
    Some(())
}

#[cfg(all(test, windows))]
#[path = "list/resolve_metal_tests.rs"]
mod resolve_metal_tests;

#[repr(C)]
pub(crate) struct Rect {
    left: i32,
    top: i32,
    right: i32,
    bottom: i32,
}

extern "system" fn clear_rtv(
    this: This,
    handle: u64,
    color: *const [f32; 4],
    count: u32,
    rects: *const Rect,
) {
    count_slot(52);
    #[cfg(windows)]
    {
        let (Some(list), Some(record)) = (host_list(this), crate::descriptor::rtv_record(handle))
        else {
            return;
        };
        let (Some(texture), Some(host)) = (
            crate::resource::host_resource(record.resource),
            crate::host::host(),
        ) else {
            return;
        };
        // SAFETY: the title passes four floats (null is tolerated).
        let Some(color) = (unsafe { color.as_ref() }) else {
            return;
        };
        let rects = (count > 0 && !rects.is_null()).then(|| {
            // SAFETY: the title passes `count` rectangles, laid out as the host's.
            unsafe { std::slice::from_raw_parts(rects.cast(), count as usize) }
        });
        const RENDER_TARGET: u32 = 0x4;
        let rtv = host.rtv(Some(texture), record.desc().as_ref());
        // SAFETY: an open list, a fresh view of a live texture.
        unsafe {
            if let Some((_, before)) = list.transition(record.resource, RENDER_TARGET) {
                use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATES as State;
                list.list.ResourceBarrier(&[crate::host::transition(
                    texture,
                    State(before as i32),
                    State(RENDER_TARGET as i32),
                )]);
            }
            list.list.ClearRenderTargetView(rtv, color, rects);
        }
        if crate::backend::metal_draw::draws_on() {
            metal_clear(this, record, false, Some(color.map(f64::from)), None, None, metal_rects(rects));
        }
    }
    #[cfg(target_os = "macos")]
    {
        let Some(record) = crate::descriptor::rtv_record(handle) else { return };
        // SAFETY: the title supplies four floats and `count` rectangles.
        let Some(&color) = (unsafe { color.as_ref() }) else { return };
        if count > 0 && rects.is_null() {
            return;
        }
        let rects = if count == 0 { &[] } else { unsafe { std::slice::from_raw_parts(rects, count as usize) } };
        let rects = rects.iter().map(|r| victory_metal::clear_resolve::ClearRect {
            left: r.left, top: r.top, right: r.right, bottom: r.bottom,
        }).collect();
        if let Some(command) = crate::backend::metal_native::Command::clear(record, color, rects) {
            push_native_command(this, command);
        }
    }
    #[cfg(not(any(windows, target_os = "macos")))]
    let _ = (this, handle, color, count, rects);
}

#[cfg(target_os = "macos")]
fn push_native_command(this: This, command: crate::backend::metal_native::Command) {
    // SAFETY: the title supplied one of our live lists.
    let list = unsafe { &*this.cast::<List>() };
    list.native_commands.lock().unwrap_or_else(|e| e.into_inner()).push(command);
}

#[cfg(target_os = "macos")]
pub(crate) fn native_commands(this: This) -> Vec<crate::backend::metal_native::Command> {
    // SAFETY: `execute` supplies a live list.
    let list = unsafe { &*this.cast::<List>() };
    list.native_commands.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// A whole-view clear on Metal too (`VICTORY_METAL_DRAW=1`), recorded into
/// the list in order with its draws.
#[cfg(windows)]
fn metal_clear(
    this: This,
    record: crate::descriptor::RtvRecord,
    depth_view: bool,
    color: Option<[f64; 4]>,
    depth: Option<f32>,
    stencil: Option<u8>,
    rects: Vec<victory_metal::clear_resolve::ClearRect>,
) {
    use crate::backend::metal_draw::{MetalClear, level_slice};
    let Some(m) = crate::backend::metal::backend() else { return };
    let words = if depth_view { record.depth_words() } else { record.target_words() };
    let Some(words) = words else { return };
    let Some((level, slice)) = level_slice(&words, depth_view) else { return };
    let _pool = victory_metal::Pool::new();
    let Some(target) = m.attachment(record.resource, words[0], level, slice, depth_view) else { return };
    crate::backend::metal_draw::note_write(record.resource as usize, 1);
    let has_stencil = matches!(target.pixel, 260 | 261);
    // SAFETY: the title passes one of our lists.
    let state = unsafe { &(*this.cast::<List>()).state };
    state.lock().unwrap_or_else(|e| e.into_inner()).metal.push(std::sync::Arc::new(crate::backend::metal::MetalOp::Clear(MetalClear {
        target,
        color,
        depth,
        stencil,
        has_stencil,
        rects,
    })));
}

/// The title's clear rectangles for the Metal clear (empty: the whole view).
#[cfg(windows)]
fn metal_rects(rects: Option<&[windows::Win32::Foundation::RECT]>) -> Vec<victory_metal::clear_resolve::ClearRect> {
    rects
        .unwrap_or(&[])
        .iter()
        .map(|r| victory_metal::clear_resolve::ClearRect { left: r.left, top: r.top, right: r.right, bottom: r.bottom })
        .collect()
}

/// `ClearDepthStencilView(handle, flags, depth, stencil, count, rects)`;
/// flags: 1 depth, 2 stencil.
extern "system" fn clear_dsv(
    this: This,
    handle: u64,
    flags: u32,
    depth: f32,
    stencil: u8,
    count: u32,
    rects: *const Rect,
) {
    count_slot(51);
    #[cfg(windows)]
    {
        use windows::Win32::Graphics::Direct3D12::D3D12_CLEAR_FLAGS;
        let (Some(list), Some(record)) = (host_list(this), crate::descriptor::dsv_record(handle))
        else {
            return;
        };
        let (Some(texture), Some(host)) = (
            crate::resource::host_resource(record.resource),
            crate::host::host(),
        ) else {
            return;
        };
        let rects = (count > 0 && !rects.is_null()).then(|| {
            // SAFETY: the title passes `count` rectangles, laid out as the host's.
            unsafe { std::slice::from_raw_parts(rects.cast(), count as usize) }
        });
        const DEPTH_WRITE: u32 = 0x10;
        // A depth texture shaders also write: what they wrote, first (the
        // clear may be of one slice or of some rectangles).
        list.twin_use(record.resource, false, true);
        ensure_state(list, record.resource, DEPTH_WRITE);
        if crate::resource::depth_and_unordered(record.resource) {
            crate::resource::DEPTH_UNORDERED[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        let dsv = host.dsv(texture, record.depth_desc().as_ref());
        // SAFETY: an open list, a fresh view of a live texture.
        unsafe {
            list.list
                .ClearDepthStencilView(dsv, D3D12_CLEAR_FLAGS(flags as i32 & 3), depth, stencil, rects)
        };
        if crate::backend::metal_draw::draws_on() && flags & 3 != 0 {
            metal_clear(this, record, true, None, (flags & 1 != 0).then_some(depth), (flags & 2 != 0).then_some(stencil), metal_rects(rects));
        }
    }
    #[cfg(not(windows))]
    let _ = (this, handle, flags, depth, stencil, count, rects);
}

/// `CopyMemoryToMemoryX(destination, source, size, flags)`: GPU addresses
/// are title memory, copied at submission like buffer copies (if mapped).
extern "system" fn copy_memory(this: This, dst: u64, src: u64, len: u64, _flags: u32) {
    count_slot(60);
    #[cfg(windows)]
    metal_ordered(this);
    #[cfg(windows)]
    if let Some(list) = host_list(this)
        && dst != 0
        && src != 0
    {
        let len = len as usize;
        list.defer(move || {
            if crate::texture::committed(src as *const u8, len)
                && crate::texture::committed(dst as *const u8, len)
            {
                // SAFETY: both ranges are committed title memory.
                unsafe { std::ptr::copy(src as *const u8, dst as *mut u8, len) };
            }
        });
    }
    #[cfg(not(windows))]
    let _ = (this, dst, src, len);
}

/// `DriverHintX(feature, value)`: no hints for the host.
extern "system" fn driver_hint(_: This, _feature: u64, _value: u64) -> u64 {
    count_slot(99);
    0
}

/// `DispatchX(x, y, z, flags)`: a dispatch with console flags, of which the
/// host follows one: the counts are threads, not groups (`draw.rs`
/// `THREAD_DIMENSIONS`; the ray-tracing structure builder dispatches this way).
extern "system" fn dispatch_x(this: This, x: u32, y: u32, z: u32, flags: u32) {
    count_slot(78);
    count_dispatch();
    #[cfg(windows)]
    with_state(this, |list, s| s.dispatch(list, x, y, z, flags));
    #[cfg(not(windows))]
    let _ = (this, x, y, z, flags);
}

/// `BeginQuery`/`EndQuery(heap, type, index)`: queries are answered when
/// resolved.
extern "system" fn query_mark(_: This, _heap: This, _kind: u32, _index: u32) {
    count_slot(28);
}

/// `ResolveQueryData(heap, type, first, count, buffer, offset)`: writes
/// each query's result into the buffer once the list has run. Timestamps
/// (type 2) are the GPU clock then; occlusion counts (0) say a million
/// samples passed and binary occlusion (1) visible, so nothing is culled
/// by a query.
/// shortcut: no query runs on the host GPU; results are plausible values,
/// not measured ones (time spans come out as the submission's length).
extern "system" fn resolve_queries(
    this: This,
    _heap: This,
    kind: u32,
    _first: u32,
    count: u32,
    buffer: This,
    offset: u64,
) {
    count_slot(30);
    const OCCLUSION: u32 = 0;
    const BINARY: u32 = 1;
    const TIMESTAMP: u32 = 2;
    const PIPELINE_STATISTICS: u32 = 3;
    let Some((data, size)) = crate::resource::buffer_bytes(buffer) else {
        return;
    };
    let (what, bytes) = match kind {
        OCCLUSION => (Written::Value(1 << 20), 8),
        BINARY => (Written::Value(1), 8),
        TIMESTAMP => (Written::GpuTimestamp, 8),
        PIPELINE_STATISTICS => (Written::Value(0), 88),
        _ => (Written::Value(0), 16),
    };
    if offset + u64::from(count) * bytes > size {
        return;
    }
    for i in 0..u64::from(count) {
        // Wider results are written as 8-byte pieces.
        for piece in 0..bytes / 8 {
            // SAFETY: inside the buffer, checked above.
            let at = unsafe { data.add((offset + i * bytes + piece * 8) as usize) };
            let what = if piece == 0 { what } else { Written::Value(0) };
            defer_write(this, at as u64, what, 8);
        }
    }
}

/// IUnknown 3, object 4, device child 1, allocator 2.
static ALLOCATOR_FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<ALLOCATOR, 24>());
    f[0] = allocator_query as *const ();
    f[2] = allocator_release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = allocator_reset as *const (); // 0x40
    f[9] = object::ignore as *const (); // 0x48 allocation callback
    Table::new(f)
};

extern "system" fn set_pipeline(this: This, pipeline: This) {
    count_slot(25);
    crate::pipeline::bound(pipeline);
    #[cfg(windows)]
    {
        let mut w = crate::record::Writer::new();
        w.u64(pipeline as u64);
        record(this, crate::record::tag::SET_PIPELINE, &w);
        with_state(this, |_, state| state.set_pipeline(pipeline));
    }
    #[cfg(not(windows))]
    let _ = this;
}

/// Pipeline syncs: waits for earlier work and cache flushes, at the top or
/// bottom of the pipe `(flags, control, address, size)`. Host lists order
/// their own work and every submission is waited for, so there is nothing
/// to do for host lists. Metal draws after one do not share a merged render
/// pass with those before it (PASS-D: a merged pass hoisted later draws'
/// indirect translation and shader reads over the sync).
extern "system" fn sync(this: This, _flags: u32, _control: u32, _address: u64, _size: u64) {
    count_slot(129);
    #[cfg(windows)]
    metal_draws_ordered(this, crate::draw::DrawOrder::Sync);
    #[cfg(not(windows))]
    let _ = this;
}

/// Reset with console flags `(allocator, pipeline, flags)`; the flags only
/// tune the console's command memory.
extern "system" fn reset_x(this: This, allocator: This, pipeline: This, _flags: u32) -> HRESULT {
    count_slot(137);
    reset(this, allocator, pipeline)
}

/// Newer lists' 0x4a0 `(size, alignment) -> pointer`: memory the list
/// owns until it is reset, which the CPU writes and the GPU reads at the
/// same address; null on failure. The title's BVH builder puts
/// its instance descriptions there (and wrote through our old
/// `E_NOTIMPL` as a pointer).
extern "system" fn allocate_upload(this: This, size: u64, alignment: u64) -> *mut u8 {
    count_slot(148);
    let align = usize::try_from(alignment).unwrap_or(0).max(16);
    let Some(len) = usize::try_from(size).ok().and_then(|s| s.checked_add(align)) else {
        return std::ptr::null_mut();
    };
    if this.is_null() || !align.is_power_of_two() {
        return std::ptr::null_mut();
    }
    let mut block = vec![0u8; len];
    let start = block.as_mut_ptr();
    // SAFETY: the offset is below `align`, so `size` bytes fit after it.
    let at = unsafe { start.add(start.align_offset(align)) };
    // SAFETY: the title passes one of our lists.
    let uploads = unsafe { &(*this.cast::<List>()).uploads };
    // Moving the vector keeps its heap block where it is.
    uploads.lock().unwrap_or_else(|e| e.into_inner()).push(block);
    at
}

/// Draw state the host has no use for (root signatures: ours come with
/// the pipeline; depth order and shading rate hints): any arguments,
/// nothing returned.
extern "system" fn ignored_state(_: This) {}

/// The title's draw state (decision 0007, step 3), kept for its draws or
/// set on the host list at once. Without a host GPU these do nothing.
#[cfg(windows)]
mod state {
    use super::{This, record, with_state};
    use crate::draw::{IndexView, Rect, VertexView, Viewport};
    use crate::record::{tag, Writer};
    use windows::Win32::Foundation::RECT;
    use windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT;

    /// `count` items at `items`, or none.
    fn items<'a, T>(items: *const T, count: u32) -> &'a [T] {
        if items.is_null() || count == 0 {
            return &[];
        }
        // SAFETY: the title passes `count` items.
        unsafe { std::slice::from_raw_parts(items, count as usize) }
    }

    pub(super) extern "system" fn topology(this: This, topology: u32) {
        super::count_slot(20);
        let mut w = Writer::new();
        w.u32(topology);
        record(this, tag::TOPOLOGY, &w);
        with_state(this, |list, s| s.set_topology(list, topology));
    }
    pub(super) extern "system" fn viewports(
        this: This,
        count: u32,
        viewports: *const D3D12_VIEWPORT,
    ) {
        // (Through the draw state, which keeps them for the host list
        // that continues this one after a cut: `State::replay`.)
        super::count_slot(21);
        let ports: Vec<Viewport> = items(viewports, count)
            .iter()
            .map(crate::draw::viewport_from_windows)
            .collect();
        let mut w = Writer::new();
        w.u32(ports.len() as u32);
        for v in &ports {
            w.viewport(v);
        }
        record(this, tag::VIEWPORTS, &w);
        with_state(this, |list, s| s.set_viewports(list, &ports));
    }
    pub(super) extern "system" fn scissors(this: This, count: u32, rects: *const RECT) {
        super::count_slot(22);
        let owned: Vec<Rect> = items(rects, count)
            .iter()
            .map(crate::draw::rect_from_windows)
            .collect();
        let mut w = Writer::new();
        w.u32(owned.len() as u32);
        for r in &owned {
            w.rect(r);
        }
        record(this, tag::SCISSORS, &w);
        with_state(this, |list, s| s.set_scissors(list, &owned));
    }
    pub(super) extern "system" fn blend_factor(this: This, factor: *const [f32; 4]) {
        super::count_slot(23);
        // SAFETY: the title passes four floats or null.
        let factor = unsafe { factor.as_ref() };
        let mut w = Writer::new();
        w.u32(factor.is_some() as u32);
        if let Some(f) = factor {
            for v in f {
                w.f32(*v);
            }
        }
        record(this, tag::BLEND_FACTOR, &w);
        with_state(this, |list, s| s.set_blend_factor(list, factor));
    }
    pub(super) extern "system" fn stencil_ref(this: This, reference: u32) {
        super::count_slot(24);
        let mut w = Writer::new();
        w.u32(reference);
        record(this, tag::STENCIL_REF, &w);
        with_state(this, |list, s| s.set_stencil_ref(list, reference));
    }
    pub(super) extern "system" fn depth_bounds(this: This, min: f32, max: f32) {
        super::count_slot(68);
        let mut w = Writer::new();
        w.f32(min);
        w.f32(max);
        record(this, tag::DEPTH_BOUNDS, &w);
        with_state(this, |list, s| s.set_depth_bounds(list, min, max));
    }
    pub(super) extern "system" fn heaps(this: This, count: u32, heaps: *const This) {
        super::count_slot(32);
        let owned: Vec<This> = items(heaps, count).to_vec();
        let mut w = Writer::new();
        w.u32(owned.len() as u32);
        for &h in &owned {
            w.u64(h as u64);
        }
        record(this, tag::HEAPS, &w);
        with_state(this, |_, s| s.set_heaps(&owned));
    }
    pub(super) extern "system" fn compute_table(this: This, slot: u32, handle: u64) {
        super::count_slot(35);
        let mut w = Writer::new();
        w.u32(slot);
        w.u64(handle);
        record(this, tag::COMPUTE_TABLE, &w);
        with_state(this, |_, s| s.set_table(true, slot, handle));
    }
    pub(super) extern "system" fn graphics_table(this: This, slot: u32, handle: u64) {
        super::count_slot(36);
        let mut w = Writer::new();
        w.u32(slot);
        w.u64(handle);
        record(this, tag::GRAPHICS_TABLE, &w);
        with_state(this, |_, s| s.set_table(false, slot, handle));
    }
    pub(super) extern "system" fn compute_constant(this: This, slot: u32, value: u32, offset: u32) {
        super::count_slot(37);
        with_state(this, |_, s| s.set_constants(true, slot, &[value], offset));
    }
    pub(super) extern "system" fn graphics_constant(
        this: This,
        slot: u32,
        value: u32,
        offset: u32,
    ) {
        super::count_slot(38);
        with_state(this, |_, s| s.set_constants(false, slot, &[value], offset));
    }
    pub(super) extern "system" fn compute_constants(
        this: This,
        slot: u32,
        count: u32,
        values: *const u32,
        offset: u32,
    ) {
        super::count_slot(39);
        with_state(this, |_, s| {
            s.set_constants(true, slot, items(values, count), offset)
        });
    }
    pub(super) extern "system" fn graphics_constants(
        this: This,
        slot: u32,
        count: u32,
        values: *const u32,
        offset: u32,
    ) {
        super::count_slot(40);
        let words = items(values, count);
        let mut w = Writer::new();
        w.u32(slot);
        w.u32(offset);
        w.u32(words.len() as u32);
        w.words(words);
        record(this, tag::GRAPHICS_CONSTANTS, &w);
        with_state(this, |_, s| s.set_constants(false, slot, words, offset));
    }
    /// Root constant buffer, shader resource and unordered access views.
    pub(super) extern "system" fn compute_view(this: This, slot: u32, address: u64) {
        // Registered at slots 41/43/45 (CBV/SRV/UAV); bucket under 41 until
        // the vtable slot itself is observable from the body.
        super::count_slot(41);
        with_state(this, |_, s| s.set_view(true, slot, address));
    }
    pub(super) extern "system" fn graphics_view(this: This, slot: u32, address: u64) {
        // Registered at slots 42/44/46 (CBV/SRV/UAV); bucket under 42.
        super::count_slot(42);
        let mut w = Writer::new();
        w.u32(slot);
        w.u64(address);
        record(this, tag::GRAPHICS_VIEW, &w);
        with_state(this, |_, s| s.set_view(false, slot, address));
    }
    pub(super) extern "system" fn index_buffer(this: This, view: *const IndexView) {
        super::count_slot(47);
        // SAFETY: the title passes a view or null.
        let view = unsafe { view.as_ref() };
        let mut w = Writer::new();
        w.u32(view.is_some() as u32);
        if let Some(v) = view {
            w.index(v);
        }
        record(this, tag::INDEX_BUFFER, &w);
        with_state(this, |_, s| s.set_index_buffer(view));
    }
    pub(super) extern "system" fn vertex_buffers(
        this: This,
        start: u32,
        count: u32,
        views: *const VertexView,
    ) {
        super::count_slot(48);
        let clear = views.is_null();
        let owned: Vec<VertexView> = if clear {
            Vec::new()
        } else {
            items(views, count).to_vec()
        };
        let mut w = Writer::new();
        w.u32(clear as u32);
        w.u32(start);
        w.u32(count);
        for v in &owned {
            w.vertex(v);
        }
        record(this, tag::VERTEX_BUFFERS, &w);
        with_state(this, |_, s| {
            if clear {
                s.clear_vertex_buffers(start, count);
            } else {
                s.set_vertex_buffers(start, &owned);
            }
        });
    }
    /// `(count, handles, one range, depth)`: with one range, the handles
    /// follow the first at the render target view size (128 bytes).
    pub(super) extern "system" fn targets(
        this: This,
        count: u32,
        handles: *const u64,
        one_range: i32,
        depth: *const u64,
    ) {
        let handles: Vec<u64> = if one_range != 0 && !handles.is_null() {
            // SAFETY: the title passes the first handle.
            let first = unsafe { *handles };
            (0..u64::from(count)).map(|i| first + 128 * i).collect()
        } else {
            items(handles, count).to_vec()
        };
        super::count_slot(50);
        // SAFETY: the title passes a handle or null.
        let depth = unsafe { depth.as_ref() }.copied().unwrap_or(0);
        let mut w = Writer::new();
        w.u32(handles.len() as u32);
        w.u64(depth);
        for &h in &handles {
            w.u64(h);
        }
        record(this, tag::TARGETS, &w);
        with_state(this, |list, s| s.set_targets(list, &handles, depth));
    }
    pub(super) extern "system" fn draw(
        this: This,
        vertices: u32,
        instances: u32,
        first: u32,
        first_instance: u32,
    ) {
        super::count_slot(12);
        super::count_draw();
        with_state(this, |list, s| {
            s.draw(list, vertices, instances, first, first_instance)
        });
    }
    pub(super) extern "system" fn dispatch(this: This, x: u32, y: u32, z: u32) {
        super::count_slot(14);
        super::count_dispatch();
        with_state(this, |list, s| s.dispatch(list, x, y, z, 0));
    }
    /// `DispatchMesh(x, y, z)` (the PC method of List6); the title's mesh
    /// programs take `x` groups only.
    pub(super) extern "system" fn dispatch_mesh(this: This, x: u32, y: u32, z: u32) {
        super::count_slot(127);
        super::count_draw();
        if y * z != 1 {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!(x, y, z, "a mesh dispatch with y or z groups"));
        }
        with_state(this, |list, s| s.dispatch_mesh(list, x));
    }
    /// `DispatchMeshX(x, flags, indirect arguments, payload)`.
    /// shortcut: dispatches whose group count is in GPU memory (indirect)
    /// are dropped; make them ExecuteIndirect when the title uses them.
    pub(super) extern "system" fn dispatch_mesh_x(
        this: This,
        x: u32,
        _flags: u64,
        indirect: u64,
        _payload: u64,
    ) {
        super::count_slot(98);
        super::count_draw();
        if indirect != 0 {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!("indirect mesh dispatches dropped"));
            return;
        }
        with_state(this, |list, s| s.dispatch_mesh(list, x));
    }
    pub(super) extern "system" fn draw_indexed(
        this: This,
        indices: u32,
        instances: u32,
        first: u32,
        base: i32,
        first_instance: u32,
    ) {
        super::count_slot(13);
        super::count_draw();
        with_state(this, |list, s| {
            s.draw_indexed(list, indices, instances, first, base, first_instance)
        });
    }
}

/// Without a host GPU every draw state call is ignored.
#[cfg(not(windows))]
mod state {
    pub(super) use super::dispatch;
    pub(super) use super::draw;
    pub(super) use super::draw as draw_indexed;
    pub(super) use super::draw as dispatch_mesh;
    pub(super) use super::draw as dispatch_mesh_x;
    pub(super) use super::ignored_state as blend_factor;
    pub(super) use super::ignored_state as compute_constant;
    pub(super) use super::ignored_state as compute_constants;
    pub(super) use super::ignored_state as compute_table;
    pub(super) use super::ignored_state as compute_view;
    pub(super) use super::ignored_state as graphics_constant;
    pub(super) use super::ignored_state as graphics_constants;
    pub(super) use super::ignored_state as graphics_table;
    pub(super) use super::ignored_state as graphics_view;
    pub(super) use super::ignored_state as heaps;
    pub(super) use super::ignored_state as index_buffer;
    pub(super) use super::ignored_state as scissors;
    pub(super) use super::ignored_state as stencil_ref;
    pub(super) use super::ignored_state as depth_bounds;
    pub(super) use super::ignored_state as targets;
    pub(super) use super::ignored_state as topology;
    pub(super) use super::ignored_state as vertex_buffers;
    pub(super) use super::ignored_state as viewports;
}

fn count_draw() {
    DRAWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Draws of the kinds the host does not run yet (indirect, mesh), and
/// dispatches, counted per frame for the log.
/// shortcut: dropped until their shaders translate (decision 0007).
#[cfg(not(windows))]
extern "system" fn draw(_: This) {
    count_draw();
}

/// `ExecuteIndirect(signature, max count, arguments, offset, count buffer,
/// offset)`. The title's signatures (title+0x2479466, 2026-11-24)
/// hold one argument each: draw (stride 16), indexed draw (20), dispatch
/// (12), mesh dispatch (12), and the console's single-pass dispatch, type
/// 105 (stride 12: the three group counts; its flags live in the
/// signature, the title passes none), run as a plain dispatch. They run
/// through the host's indirect execution (`State::execute_indirect`).
/// shortcut: signatures that change root arguments are dropped (logged
/// once per signature).
extern "system" fn execute_indirect(
    this: This,
    signature: This,
    max: u32,
    arguments: This,
    offset: u64,
    count: This,
    count_offset: u64,
) {
    count_slot(59);
    count_draw();
    let Some((stride, args)) = crate::signature::layout(signature) else {
        return;
    };
    let address = crate::resource::buffer_bytes(arguments).map(|(p, _)| p as u64 + offset);
    let counter = crate::resource::buffer_bytes(count).map(|(p, _)| p as u64 + count_offset);
    let mut ran = false;
    #[cfg(windows)]
    if let ([[kind, ..]], Some(address)) = (args, address)
        && (count.is_null() || counter.is_some())
    {
        const DISPATCH: u32 = 2;
        const DISPATCH_SINGLE: u32 = 105;
        let kind = if *kind == DISPATCH_SINGLE { DISPATCH } else { *kind };
        with_state(this, |list, s| {
            ran = s.execute_indirect(list, (kind, stride, max), address, counter);
        });
    } else {
        #[cfg(all(windows, feature = "diagnostics"))]
        crate::pipeline::note_why(format!(
            "indirect signature {args:?}: arguments in a buffer {}, count in a buffer {}",
            address.is_some(),
            count.is_null() || counter.is_some()
        ));
    }
    if ran {
        return;
    }
    INDIRECT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    static SEEN: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !seen.contains(&(signature as usize)) {
        seen.push(signature as usize);
        tracing::info!(
            stride,
            ?args,
            max,
            address = ?address.map(|a| format!("{a:#x}")),
            counted = !count.is_null(),
            "indirect execution dropped (first time for this signature)"
        );
    }
}

/// Indirect executions dropped since the last call.
pub(crate) fn take_indirect() -> u64 {
    INDIRECT.swap(0, std::sync::atomic::Ordering::Relaxed)
}
static INDIRECT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
fn count_dispatch() {
    DISPATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}
#[cfg(not(windows))]
extern "system" fn dispatch(_: This) {
    count_dispatch();
}
static DRAWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DISPATCHES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Draws (any kind, mesh and indirect included) and compute dispatches
/// recorded since the last call.
pub(crate) fn take_counts() -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (DRAWS.swap(0, Relaxed), DISPATCHES.swap(0, Relaxed))
}

/// Per-vtable-slot list-method call counters, sampled on the frame line to
/// confirm which setters are hot before any record-ification (REPORT §3.8).
/// Indexed by list vtable slot (0..160); `take_slot_calls` swaps each back to
/// zero. Diagnostic only: a single relaxed `fetch_add` on the call path, no
/// behaviour change.
static SLOT_CALLS: [std::sync::atomic::AtomicU64; 160] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 160];

/// Count one call to the list method installed at vtable `slot`.
pub(crate) fn count_slot(slot: usize) {
    if let Some(cell) = SLOT_CALLS.get(slot) {
        cell.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Non-zero `(slot, calls)` since the last call, each swapped back to zero.
pub(crate) fn take_slot_calls() -> Vec<(usize, u64)> {
    SLOT_CALLS
        .iter()
        .enumerate()
        .map(|(slot, cell)| {
            (
                slot,
                cell.swap(0, std::sync::atomic::Ordering::Relaxed),
            )
        })
        .filter(|(_, n)| *n > 0)
        .collect()
}

/// A GPU wait for a memory value: the list's commands after it run when
/// the 32 or 64 bits at `address` compare as asked with `reference`.
#[cfg(any(windows, test))]
#[derive(Clone, Copy, Debug)]
pub(crate) struct ValueWait {
    address: u64,
    comparison: u32,
    reference: u64,
    wide: bool,
}

#[cfg(any(windows, test))]
impl ValueWait {
    /// Whether the memory holds what is waited for now.
    /// shortcut: the comparison codes are taken to be the comparison
    /// functions' (1 never .. 8 always, value against reference); one not
    /// known counts as met, and so does memory that is not mapped.
    ///
    /// The value is read through the kernel, which reports memory that is
    /// not there instead of faulting (as the copies of title memory are
    /// read, `crate::host::copy_mapped`). Asking Windows first whether the
    /// memory is committed (`VirtualQuery`) walks the page tables to the
    /// end of the region: the title keeps these values in a 1.1 GB
    /// allocation (0xd00000000), where one question took about 8 ms, and a
    /// queue asks at every submission and every signal, for each queue that
    /// stands at a wait (the title has five queues). That was
    /// 1.0-2.2 s of every cutscene frame on the thread that submits (runs
    /// 36-49: "between its submissions ... kernel"; 47 of 110 looks at
    /// that thread in run 49 found it in this question).
    /// `VICTORY_WAIT_ASK=1` asks first, as before.
    #[cfg(windows)]
    pub(crate) fn met(&self) -> bool {
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        let met = self.holds();
        #[cfg(feature = "diagnostics")]
        {
            use crate::copystat::{C, add};
            add(C::WaitChecks, 1);
            add(C::WaitCheckNs, started.elapsed().as_nanos() as u64);
        }
        met
    }

    /// A timeline poll can run during a remap. Do not interpret a transient
    /// missing mapping as met, or block the encoder behind the remap lock.
    #[cfg(windows)]
    pub(crate) fn timeline_met(&self) -> bool {
        let (at, len) = self.place();
        crate::watch::title_memory_reading_now(at, len).is_some_and(|_reading| self.met())
    }

    /// Counts as met (unchanged, S3a counts them): no address, memory not
    /// committed (`VICTORY_WAIT_ASK=1`), a read that failed, a comparison
    /// code not known ([`silent_passes`]).
    #[cfg(windows)]
    fn holds(&self) -> bool {
        let bytes = if self.wide { 8 } else { 4 };
        if self.address == 0 {
            return true;
        }
        static ASK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *ASK.get_or_init(|| std::env::var_os("VICTORY_WAIT_ASK").is_some_and(|v| v == "1"))
            && !crate::texture::committed(self.address as *const u8, bytes)
        {
            self.silent(Silent::Unmapped);
            return true;
        }
        let Some(value) = self.current() else {
            self.silent(Silent::ReadFailed);
            return true;
        };
        if !(1..=7).contains(&self.comparison) {
            self.silent(Silent::UnknownCompare);
        }
        self.holds_for(value)
    }

    /// The value at the wait's address now (its low 32 bits for a 32-bit
    /// wait), or `None` if it could not be read.
    #[cfg(windows)]
    pub(crate) fn current(&self) -> Option<u64> {
        let bytes = if self.wide { 8 } else { 4 };
        // The low `bytes` bytes; the rest stays zero.
        let mut raw = [0u8; 8];
        crate::host::read_into(self.address as *const u8, &mut raw[..bytes]).then(|| u64::from_le_bytes(raw))
    }

    /// The comparison's name, for reports.
    pub(crate) fn cmp_name(&self) -> &'static str {
        match self.comparison {
            1 => "never",
            2 => "<",
            3 => "==",
            4 => "<=",
            5 => ">",
            6 => "!=",
            7 => ">=",
            _ => "unknown",
        }
    }

    pub(crate) fn wide(&self) -> bool {
        self.wide
    }

    /// Counts a pass that compared nothing, and logs the first few.
    #[cfg(windows)]
    fn silent(&self, why: Silent) {
        let n = SILENT[why as usize].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if n < 8 {
            tracing::warn!(
                why = ["unknown comparison", "memory not mapped", "read failed"][why as usize],
                address = format_args!("{:#x}", self.address),
                comparison = self.comparison,
                reference = self.reference,
                wide = self.wide,
                "a wait for a memory value counts as met without comparing (behaviour unchanged; counted)"
            );
        }
    }

    /// The wait as an execution-timeline tag: address, reference, and
    /// whether it is "at least" (the one comparison a GPU event wait can
    /// stand for).
    #[cfg(windows)]
    pub(crate) fn as_tag(&self) -> (u64, u64, bool) {
        let reference = if self.wide { self.reference } else { self.reference & 0xFFFF_FFFF };
        (self.address, reference, self.comparison == 7)
    }

    /// Where the value waited for is: address and bytes.
    #[cfg(windows)]
    pub(crate) fn place(&self) -> (usize, usize) {
        (self.address as usize, if self.wide { 8 } else { 4 })
    }

    /// Whether the wait is met with `value` at its address (its low half
    /// for a 32-bit wait).
    pub(crate) fn holds_for(&self, value: u64) -> bool {
        let (value, reference) = if self.wide {
            (value, self.reference)
        } else {
            (value & 0xFFFF_FFFF, self.reference & 0xFFFF_FFFF)
        };
        match self.comparison {
            1 => false,
            2 => value < reference,
            3 => value == reference,
            4 => value <= reference,
            5 => value > reference,
            6 => value != reference,
            7 => value >= reference,
            _ => true,
        }
    }
}

/// Why [`ValueWait::holds`] passed a wait without comparing.
#[cfg(any(windows, test))]
#[derive(Clone, Copy)]
#[cfg_attr(not(windows), allow(dead_code))]
enum Silent {
    UnknownCompare = 0,
    Unmapped = 1,
    ReadFailed = 2,
}

#[cfg(any(windows, test))]
static SILENT: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Memory waits passed without comparing so far: (unknown comparison,
/// memory not mapped, read failed). Behaviour unchanged; S3a counts them
/// (a forced present used to hide what they let through).
#[cfg(any(windows, test))]
pub(crate) fn silent_passes() -> [u64; 3] {
    SILENT.each_ref().map(|c| c.load(std::sync::atomic::Ordering::Relaxed))
}

fn wait_for(this: This, address: u64, comparison: u32, reference: u64, wide: bool) {
    #[cfg(windows)]
    {
        metal_ordered(this);
        let wait = ValueWait {
            address,
            comparison,
            reference,
            wide,
        };
        static SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 12 {
            tracing::info!(
                address = format_args!("{address:#x}"),
                comparison,
                reference,
                wide,
                met = wait.met(),
                "a list waits for a memory value"
            );
        }
        #[cfg(feature = "diagnostics")]
        if let Some(host) = host_list(this) {
            crate::capture::op(std::ptr::from_ref(host) as usize, || {
                format!(
                    "WAIT VALUE at {address:#x} comparison {comparison} reference {reference:#x} wide {wide} met {}",
                    wait.met()
                )
            });
        }
        metal_draws_ordered(this, crate::draw::DrawOrder::Wait);
        // The list is cut here, and the wait stands before what follows.
        cut(this, wait);
    }
    #[cfg(not(windows))]
    let _ = (this, address, comparison, reference, wide);
}
extern "system" fn wait_value(this: This, address: u64, comparison: u32, reference: u64) {
    count_slot(71);
    wait_for(this, address, comparison, reference, false);
}
extern "system" fn wait_value64(this: This, address: u64, comparison: u32, reference: u64) {
    count_slot(72);
    wait_for(this, address, comparison, reference, true);
}

/// The enhanced barriers `(group count, groups)`: buffer, texture and
/// global barriers with layouts instead of states. Every host use of a
/// title texture (clears, copies) moves its host copy to the state it needs
/// first, so only their ordering matters: one barrier on every shader
/// write (the title's buffer barriers order compute passes).
extern "system" fn barrier_groups(this: This, count: u32, _groups: *const u8) {
    count_slot(146);
    #[cfg(windows)]
    metal_ordered(this);
    // Diagnostics: counted, and left out under `VICTORY_BARRIER_TEST=groups`.
    #[cfg(all(windows, feature = "diagnostics"))]
    if count > 0 {
        crate::copystat::add(crate::copystat::C::WaitsForGroups, 1);
        if crate::copystat::barrier_test() & 1 != 0 {
            return;
        }
    }
    #[cfg(windows)]
    if count > 0
        && let Some(list) = host_list(this)
    {
        use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_BARRIER;
        // SAFETY: the same layout; no resource named.
        let barrier = unsafe { std::mem::transmute::<Barrier, D3D12_RESOURCE_BARRIER>(UAV_BARRIER) };
        // SAFETY: an open list.
        unsafe { list.list.ResourceBarrier(&[barrier]) };
    }
    #[cfg(not(windows))]
    let _ = (this, count);
}

/// The bottom-of-pipe value writes `(address, value, flush, flags)`, 32 and
/// 64 bits: done when the list has run, as the GPU would. Flag 1 writes the
/// GPU timestamp instead (64-bit form), flag 2 the system timestamp.
extern "system" fn write32(this: This, address: u64, value: u32, _flush: u32, _flags: u32) {
    count_slot(69);
    defer_write(this, address, Written::Value(u64::from(value)), 4);
    value_written(this, address, u64::from(value));
}
extern "system" fn write64(this: This, address: u64, value: u64, _flush: u32, flags: u32) {
    count_slot(70);
    const GPU_TIMESTAMP: u32 = 1;
    const SYSTEM_TIMESTAMP: u32 = 2;
    let what = match flags {
        GPU_TIMESTAMP => Written::GpuTimestamp,
        SYSTEM_TIMESTAMP => Written::SystemTimestamp,
        _ => Written::Value(value),
    };
    defer_write(this, address, what, 8);
    if let Written::Value(value) = what {
        value_written(this, address, value);
    }
}

/// The title wrote a value at the bottom of the pipe (not a timestamp, not
/// a query result): listed (diagnostics), and with `VICTORY_CUT_WRITES=1`
/// the host list is cut right behind it, so that the value is stored when
/// the card has run the list up to there, as on the console, and not when
/// the whole list has run. Lists of other queues wait for these values
/// (the title: the compute list that builds the depth pyramid
/// waits for one, and the meshlet culling of the same frame reads that
/// pyramid). Off by default: every such write then ends a host list, and
/// each part is a submission of its own.
fn value_written(this: This, address: u64, value: u64) {
    #[cfg(windows)]
    {
        if address == 0 || this.is_null() {
            return;
        }
        #[cfg(not(feature = "diagnostics"))]
        let _ = value;
        #[cfg(feature = "diagnostics")]
        if let Some(host) = host_list(this) {
            crate::capture::op(std::ptr::from_ref(host) as usize, || {
                format!("WRITE VALUE at {address:#x} value {value:#x}")
            });
        }
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("VICTORY_CUT_WRITES").is_some_and(|v| v == "1")) {
            return;
        }
        // SAFETY: the title passes one of our lists; a list is recorded by
        // one thread at a time and is not submitted while it records.
        let list = unsafe { &mut *this.cast_mut().cast::<List>() };
        let Some(current) = list.host.as_ref() else {
            return;
        };
        let Some(fresh) = fresh_list() else {
            return;
        };
        current.close();
        if let Some(done) = list.host.replace(fresh) {
            // The part so far keeps its waits; nothing stands before the
            // next one but this part itself.
            let waits = std::mem::take(&mut list.gate);
            let metal_end = list.state.lock().unwrap_or_else(|e| e.into_inner()).metal.len();
            list.earlier.push(Part { waits, host: done, metal_end });
            list.metal_mark = metal_end;
        }
        if let Some(host) = list.host.as_ref() {
            list.state
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .replay(host);
        }
    }
    #[cfg(not(windows))]
    let _ = (this, address, value);
}

fn defer_write(this: This, address: u64, what: Written, bytes: usize) {
    #[cfg(windows)]
    metal_ordered(this);
    if address == 0 {
        return;
    }
    #[cfg(windows)]
    if let Some(list) = host_list(this) {
        list.defer_write(address as *mut u8, what, bytes);
        return;
    }
    let _ = this;
    // Without a host GPU nothing runs later: write now.
    what.write(address as *mut u8, bytes);
}

/// The list methods by their slot in older titles' lists (the 2020-era
/// layout): IUnknown 3, object 4, device child 1, list 1, graphics list 96
/// (59 as on PC, then console ones), then versions 1-6 (6 + 1 + 1 + 11 + 3
/// + 13): 140 slots.
const METHODS: [(usize, *const ()); 52] = [
    (0, list_query as *const ()),
    (2, list_release as *const ()),
    (7, object::parent_device as *const ()),      // 0x38
    (8, list_type as *const ()),                  // 0x40
    (9, close as *const ()),                      // 0x48
    (10, reset as *const ()),                     // 0x50
    (12, state::draw as *const ()),               // 0x60 instanced
    (13, state::draw_indexed as *const ()),       // 0x68 indexed
    (14, state::dispatch as *const ()),           // 0x70
    (15, copy_buffer_region as *const ()),        // 0x78
    (16, copy_texture_region as *const ()),       // 0x80
    (17, copy_resource as *const ()),             // 0x88
    (19, resolve as *const ()),                   // 0x98
    (20, state::topology as *const ()),           // 0xa0
    (21, state::viewports as *const ()),          // 0xa8
    (22, state::scissors as *const ()),           // 0xb0
    (23, state::blend_factor as *const ()),       // 0xb8
    (24, state::stencil_ref as *const ()),        // 0xc0
    (25, set_pipeline as *const ()),              // 0xc8
    (26, barrier as *const ()),                   // 0xd0
    (32, state::heaps as *const ()),              // 0x100
    (33, ignored_state as *const ()),             // 0x108 compute root signature
    (34, ignored_state as *const ()),             // 0x110 graphics root signature
    (35, state::compute_table as *const ()),      // 0x118
    (36, state::graphics_table as *const ()),     // 0x120
    (37, state::compute_constant as *const ()),   // 0x128
    (38, state::graphics_constant as *const ()),  // 0x130
    (39, state::compute_constants as *const ()),  // 0x138
    (40, state::graphics_constants as *const ()), // 0x140
    (41, state::compute_view as *const ()),       // 0x148 CBV
    (42, state::graphics_view as *const ()),      // 0x150 CBV
    (43, state::compute_view as *const ()),       // 0x158 SRV
    (44, state::graphics_view as *const ()),      // 0x160 SRV
    (45, state::compute_view as *const ()),       // 0x168 UAV
    (46, state::graphics_view as *const ()),      // 0x170 UAV
    (47, state::index_buffer as *const ()),       // 0x178
    (48, state::vertex_buffers as *const ()),     // 0x180
    (50, state::targets as *const ()),            // 0x190
    (51, clear_dsv as *const ()),                 // 0x198
    (52, clear_rtv as *const ()),                 // 0x1a0
    (59, execute_indirect as *const ()),          // 0x1d8 indirect
    (60, copy_memory as *const ()),               // 0x1e0
    (68, state::depth_bounds as *const ()),       // 0x220 depth bounds
    (69, write32 as *const ()),                   // 0x228
    (70, write64 as *const ()),                   // 0x230
    (71, wait_value as *const ()),                // 0x238, 32 bits
    (72, wait_value64 as *const ()),              // 0x240, 64 bits
    (73, ignored_state as *const ()),             // 0x248 pixel shader depth order
    (83, copy_texture_region_x as *const ()),     // 0x298
    (84, copy_resource_x as *const ()),           // 0x2a0
    (124, ignored_state as *const ()),            // 0x3e0 shading rate
    (127, state::dispatch_mesh as *const ()),     // 0x3f8 mesh dispatch
];
/// The rest of [`METHODS`], kept apart only to stay readable.
const MORE_METHODS: [(usize, *const ()); 9] = [
    (28, query_mark as *const ()),             // 0xe0 BeginQuery
    (29, query_mark as *const ()),             // 0xe8 EndQuery
    (30, resolve_queries as *const ()),        // 0xf0
    (78, dispatch_x as *const ()),             // 0x270
    (98, state::dispatch_mesh_x as *const ()), // 0x310
    (99, driver_hint as *const ()),            // 0x318
    // Pipeline syncs at the top and bottom of the pipe, 0x408 and 0x410.
    (129, sync as *const ()),
    (130, sync as *const ()),
    (137, reset_x as *const ()), // 0x448
];

/// Newer titles' lists have two more methods in the console part of the
/// base list, after the clears (0x198/0x1a0 as before) and before
/// ExecuteIndirect, which moved from 0x1d8 to 0x1e8: every slot from 0x1d8
/// on is two later (taken here as starting exactly at 0x1d8). Inferred from
/// The title's call shapes: ExecuteIndirect 0x1e8, bottom-of-pipe
/// writes 0x238/0x240, waits 0x248/0x250, depth bounds 0x230, shading rate
/// 0x3f0/0x400, syncs 0x418/0x420, ResetX 0x458 (asserts on failure).
const fn newer_slot(slot: usize) -> usize {
    if slot >= 59 { slot + 2 } else { slot }
}

/// Methods only newer titles' lists have. 0x490: the enhanced barrier
/// `(group count, groups)`, with 16-byte groups `(type, count, barriers)`
/// and 40-byte buffer barriers (title+0x95e0 builds them). 0x470 `(u64)`,
/// called from the title's state flush with its result unused.
/// shortcut: 0x470's purpose is unknown; ignored until a title shows it
/// matters.
const NEWER_METHODS: [(usize, *const ()); 3] = [
    (142, ignored_state as *const ()),
    (146, barrier_groups as *const ()),
    (148, allocate_upload as *const ()),
];

const fn list_table(newer: bool) -> [*const (); 160] {
    let mut f = object::d3d12_object(object::missing_table::<LIST, 160>());
    let mut i = 0;
    while i < METHODS.len() + MORE_METHODS.len() {
        let (slot, method) = if i < METHODS.len() {
            METHODS[i]
        } else {
            MORE_METHODS[i - METHODS.len()]
        };
        f[if newer { newer_slot(slot) } else { slot }] = method;
        i += 1;
    }
    let mut i = 0;
    while newer && i < NEWER_METHODS.len() {
        f[NEWER_METHODS[i].0] = NEWER_METHODS[i].1;
        i += 1;
    }
    f
}

/// Every slot up to the limit exists and logs, for the methods newer
/// titles add.
static LIST_FUNCTIONS: Table<160> = Table::new(list_table(false));
static NEWER_LIST_FUNCTIONS: Table<160> = Table::new(list_table(true));

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::slot;

    #[test]
    fn every_inline_command_falls_back_to_the_table() {
        let null = std::ptr::null();
        let mut allocator = null;
        assert_eq!(
            create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator),
            S_OK
        );
        let mut list = null;
        let hr = create_list(null, 0, 0, allocator, null, &LIST_IIDS[1], &mut list);
        assert_eq!(hr, S_OK);
        // What the title's inline draw checks: put < draw limit.
        // SAFETY: the list is 0x560 bytes.
        let (put, draw_limit, api_limit) = unsafe {
            let at = |o: usize| list.cast::<u8>().add(o).cast::<u64>().read();
            (at(0x18), at(0x28), at(0x30))
        };
        assert!(put >= draw_limit && put >= api_limit);
        // The console's ID3D12GraphicsCommandList6, as the title asks.
        let mut same = null;
        assert_eq!(list_query(list, &LIST_IIDS[7], &mut same), S_OK);
        assert_eq!(same, list);
        assert_eq!(slot::<extern "system" fn(This) -> u32>(list, 0x10)(list), 1);
        assert_eq!(slot::<extern "system" fn(This) -> u32>(list, 0x40)(list), 0);
        assert_eq!(
            slot::<extern "system" fn(This) -> HRESULT>(list, 0x48)(list),
            S_OK
        );
        // List-owned upload memory: aligned, writable, gone at reset.
        let p = allocate_upload(list, 40, 0x100);
        assert!(!p.is_null() && (p as usize).is_multiple_of(0x100));
        // SAFETY: 40 bytes were handed out.
        unsafe { p.write_bytes(0xab, 40) };
        assert!(allocate_upload(list, 8, 0x30).is_null(), "not a power of two");
        assert_eq!(reset(list, allocator, null), S_OK);
        // SAFETY: the list is ours.
        assert!(unsafe { &(*list.cast::<List>()).uploads }.lock().unwrap().is_empty());
        let release = |o: This| slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
        assert_eq!(release(list), 0);
        assert_eq!(release(allocator), 0);
    }

    #[test]
    fn value_wait_comparisons_respect_width_and_comparison_codes() {
        let make = |comparison: u32, reference: u64, wide: bool| ValueWait {
            address: 0x1000,
            comparison,
            reference,
            wide,
        };
        let eq32 = make(3, 0xDEAD_0000_0000_0005, false);
        assert_eq!(eq32.address, 0x1000);
        // 32-bit waits mask off the upper 32 bits of both value and reference.
        assert!(eq32.holds_for(0xBEEF_0000_0000_0005));
        assert!(!eq32.holds_for(0xDEAD_0000_0000_0006));

        // 64-bit waits compare the full 64-bit values.
        let eq64 = make(3, 0x0000_0001_0000_0005, true);
        assert!(eq64.holds_for(0x0000_0001_0000_0005));
        assert!(!eq64.holds_for(0x0000_0002_0000_0005));
        assert!(make(5, 0x0000_0001_FFFF_FFFF, true).holds_for(0x0000_0002_0000_0000));

        // D3D12 comparison codes 1..=8 (never .. always) and unknown codes.
        let cases = [
            (1, [false, false, false]), // never
            (2, [true, false, false]),  // less
            (3, [false, true, false]),  // equal
            (4, [true, true, false]),   // less or equal
            (5, [false, false, true]),  // greater
            (6, [true, false, true]),   // not equal
            (7, [false, true, true]),   // greater or equal
            (8, [true, true, true]),    // always
            (0, [true, true, true]),    // unknown counts as met
            (9, [true, true, true]),    // unknown counts as met
        ];
        for (comparison, [lt, eq, gt]) in cases {
            let w = make(comparison, 10, false);
            assert_eq!(w.holds_for(9), lt, "code {comparison} lt");
            assert_eq!(w.holds_for(10), eq, "code {comparison} eq");
            assert_eq!(w.holds_for(11), gt, "code {comparison} gt");
        }
    }

    #[cfg(windows)]
    /// A list's Metal ops go with the part they were recorded in: `A; wait;
    /// B, C; wait; D` gives [A], [B, C], [D]. Out-of-range ends keep every
    /// op exactly once, in order.
    #[test]
    fn split_at_ends_keeps_ops_with_their_part() {
        let all = ['A', 'B', 'C', 'D'];
        assert_eq!(split_at_ends(&all, [1, 3]), vec![vec!['A'], vec!['B', 'C'], vec!['D']]);
        assert_eq!(split_at_ends(&all, []), vec![all.to_vec()]);
        assert_eq!(split_at_ends(&all, [0]), vec![vec![], all.to_vec()]);
        assert_eq!(split_at_ends(&all, [4]), vec![all.to_vec(), vec![]]);
        assert_eq!(split_at_ends(&all, [5, 2]), vec![all.to_vec(), vec![], vec![]]);
        let pieces = split_at_ends(&all, [3, 1]);
        assert_eq!(pieces.concat(), all.to_vec());
    }

    /// A wait after Metal work cuts the list even when its host list is
    /// untouched (draws recorded for Metal alone); before any work it joins
    /// the waits before the part; switched off, only the host list counts.
    #[test]
    fn a_wait_after_metal_work_cuts_the_list() {
        assert!(!wait_joins_gate(true, 3, 0), "Metal work before the wait: cut");
        assert!(!wait_joins_gate(true, 5, 3), "Metal work since the last cut: cut");
        assert!(wait_joins_gate(true, 3, 3), "nothing since the last cut: joins");
        assert!(wait_joins_gate(true, 0, 0), "nothing at all: joins");
        assert!(!wait_joins_gate(false, 0, 0), "host work: cut");
    }

    #[cfg(windows)]
    #[test]
    fn timeline_value_wait_stays_held_during_remap() {
        let value = 7u64;
        let wait = ValueWait {
            address: (&raw const value) as u64,
            comparison: 3,
            reference: 7,
            wide: true,
        };
        assert!(wait.timeline_met());
        let remap = crate::watch::title_memory_remapping();
        assert!(!wait.timeline_met());
        drop(remap);
        assert!(wait.timeline_met());
    }

    #[test]
    fn wait_value_vtable_slots_are_wired_in_both_list_tables() {
        let (old, new) = (list_table(false), list_table(true));
        assert_eq!(old[71], wait_value as *const ());
        assert_eq!(old[72], wait_value64 as *const ());
        assert_eq!(new[73], wait_value as *const ());
        assert_eq!(new[74], wait_value64 as *const ());
        assert_eq!(LIST_FUNCTIONS.slots[71], wait_value as *const ());
        assert_eq!(LIST_FUNCTIONS.slots[72], wait_value64 as *const ());
        assert_eq!(NEWER_LIST_FUNCTIONS.slots[73], wait_value as *const ());
        assert_eq!(NEWER_LIST_FUNCTIONS.slots[74], wait_value64 as *const ());

        // On Windows, `create_list` initializes a host GPU list via `crate::host::host()`,
        // so only exercise the no-op non-Windows list path through `create_list`.
        #[cfg(not(windows))]
        {
            let null = std::ptr::null();
            let mut allocator = null;
            assert_eq!(
                create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator),
                S_OK
            );
            let mut list = null;
            assert_eq!(
                create_list(null, 0, 0, allocator, null, &LIST_IIDS[1], &mut list),
                S_OK
            );
            // SAFETY: `list` is ours; its first field is its vtable pointer.
            let table = unsafe { *list.cast::<*const *const ()>() };
            let (slot32, slot64) = if table == NEWER_LIST_FUNCTIONS.slots.as_ptr() {
                (73 * 8, 74 * 8)
            } else {
                (71 * 8, 72 * 8)
            };
            type WaitFn = extern "system" fn(This, u64, u32, u64);
            slot::<WaitFn>(list, slot32)(list, 0, 7, 1);
            slot::<WaitFn>(list, slot64)(list, 0, 7, 1);
            assert_eq!(reset(list, allocator, null), S_OK);
            let release = |o: This| slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
            assert_eq!(release(list), 0);
            assert_eq!(release(allocator), 0);
        }
    }
}
