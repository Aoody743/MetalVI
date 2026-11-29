//! Command queues. Submitted lists run on the host GPU and are waited for,
//! so fence signals complete at once.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::object::{self, E_INVALIDARG, HRESULT, Iid, Object, QUEUE, S_OK, Table, This, guid};
use crate::resource::PAGEABLE_IIDS;

const QUEUE_IIDS: [Iid; 4] = [
    guid(
        0x0ec870a6,
        0x5d7e,
        0x4c22,
        [0x8c, 0xfc, 0x5b, 0xaa, 0xe0, 0x76, 0x16, 0xed],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct QueueDesc {
    kind: u32,
    priority: i32,
    flags: u32,
    nodes: u32,
}

/// The title reads the list type right after the header.
#[repr(C)]
struct Queue {
    object: Object,
    kind: u32,
    desc: QueueDesc,
    /// What the queue was given after a wait for a fence that had not been
    /// reached, in order; it runs when the fence gets there.
    #[cfg(windows)]
    held: std::sync::Mutex<Vec<Held>>,
}
const _: () = assert!(std::mem::offset_of!(Queue, kind) == 0x10);

/// One thing a waiting queue holds back.
#[cfg(windows)]
enum Held {
    /// The queue waits for the fence to reach the value (kept alive while
    /// it is held: the wait reads it).
    Wait(crate::fence::FenceRef, u64),
    /// A list of the next submission waits for a memory value.
    Value(crate::list::ValueWait),
    /// A submission: the lists' host sides, taken from the title's lists
    /// (which it may reset meanwhile), the order they run in, and what they
    /// recorded for Metal (run with them, after the same waits).
    Run(Vec<crate::list::Detached>, Vec<usize>, MetalOps),
    /// A signal of the queue's, due after what it holds before it (kept
    /// alive until it is given).
    Signal(crate::fence::FenceRef, u64),
}

/// What a submission's lists recorded for Metal (`VICTORY_METAL`).
#[cfg(windows)]
#[derive(Default)]
pub(crate) struct MetalOps {
    pub(crate) commands: Vec<std::sync::Arc<crate::backend::metal::MetalOp>>,
    pub(crate) textures: Vec<std::sync::Arc<crate::texture::Staging>>,
}
#[cfg(not(windows))]
pub(crate) type MetalOps = Vec<()>;

/// The Metal ops recorded into `lists`, in order.
#[allow(unused_variables)]
pub(crate) fn metal_ops(lists: &[This]) -> MetalOps {
    #[cfg(windows)]
    if crate::backend::metal::backend().is_some() {
        let mut ops = MetalOps::default();
        for &l in lists {
            let commands = crate::list::metal_commands(l);
            if !commands.is_empty() && crate::host::null_gpu()
                && let Some(host) = crate::list::host_list(l)
            {
                host.metal_texture_inputs(&mut ops.textures);
            }
            ops.commands.extend(commands);
        }
        return ops;
    }
    Default::default()
}

/// Runs a submission's Metal ops (waited for before returning).
fn run_metal(ops: &MetalOps) {
    run_metal_checked(ops);
}

/// [`run_metal`]: false if Metal refused or failed it (submission stopped).
#[allow(unused_variables)]
pub(crate) fn run_metal_checked(ops: &MetalOps) -> bool {
    #[cfg(windows)]
    if !ops.commands.is_empty()
        && let Some(m) = crate::backend::metal::backend()
    {
        if m.submissions_stopped() {
            return false;
        }
        // Null D3D12 submissions skip deferred texture checks. Perform those
        // checks after queue waits, before Metal samples the private copies.
        for texture in &ops.textures {
            if m.submissions_stopped() {
                return false;
            }
            texture.refresh();
        }
        return crate::backend::metal::package::run(m, &ops.commands);
    }
    true
}

/// The queues that hold something (their addresses).
#[cfg(windows)]
static WAITING: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());

/// Held by `release_held` while it serves queues: one caller at a time, so
/// a queue's submissions keep their order.
#[cfg(windows)]
static RELEASING: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(windows)]
fn lock<T>(mutex: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether queues wait for fences. `VICTORY_QUEUE_WAIT=0`: they do not,
/// and every submission runs when it is made (as before).
#[cfg(windows)]
fn waits() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_QUEUE_WAIT").is_none_or(|v| v != "0"))
}

/// Whether a submission is held list by list: the lists before the first
/// one whose wait for a memory value is not met run at once, and each list
/// that waits is held with the lists after it, behind its own waits.
/// Holding a submission whole made the title's queues wait for each other:
/// a graphics submission was held for a value a compute list writes, and
/// that compute list for a value an earlier list of the same graphics
/// submission writes. Nothing moved until the present forced it, and the
/// title reached its present only after waiting about 2.5 s, every frame
/// (runs 27-30: 2.4-2.9 s from the last submission to the present call,
/// 13-32 ms before waits were honoured; the frame's main graphics
/// submissions, 88 lists, ran forced, the compute lists before them).
/// On by default; `VICTORY_SPLIT_WAITS=0` holds whole submissions, as
/// before.
#[cfg(windows)]
fn split() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SPLIT_WAITS").is_none_or(|v| v != "0"))
}

/// Whether a list is cut into host lists at its waits for memory values
/// (`crate::list::cut`), and a queue runs a submission part by part: it
/// stands at each wait until the value is in memory, with everything
/// recorded before the wait run and its bottom-of-pipe writes done, as on
/// the console. Held list by list ([`split`]) a wait still held its whole
/// list: the title's lists are chains of jobs, each behind a wait for a
/// value another queue's list writes in the middle of its own chain
/// (frame 858 of run 33: a compute list of 433 commands with 13 waits;
/// graphics lists of the form "341 dispatches, wait, draws"), so two lists
/// each waited for a write behind the other's wait and only the present
/// moved them, in the wrong order.
/// On by default where waits are honoured list by list;
/// `VICTORY_CUT_WAITS=0` holds whole lists, as before.
#[cfg(windows)]
pub(crate) fn cuts() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    waits() && split() && *ON.get_or_init(|| std::env::var_os("VICTORY_CUT_WAITS").is_none_or(|v| v != "0"))
}

/// Whether a present runs what queues still hold (on by default: a wait
/// is not kept across frames). `VICTORY_WAIT_FORCE=0` keeps it held: for
/// finding out whether the title's waits reach across its presents; a
/// wait nothing ever meets then stops the title for good.
#[cfg(windows)]
fn forces() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WAIT_FORCE").is_none_or(|v| v != "0"))
}

/// A submission to a queue whose lists are cut at their waits ([`cuts`]).
/// The lists before the first one that waits run at once if the queue
/// holds nothing; the rest goes behind what the queue holds, part by part
/// (`crate::list::detach_parts`): the waits of a part, then its host
/// lists. [`release_held`] runs the queue's line as far as the values are
/// there, now and whenever a submission has run.
#[cfg(windows)]
fn submit_cut(this: This, lists: &[This]) {
    let Some(host) = crate::host::host() else {
        return;
    };
    let first = if lock(&queue(this).held).is_empty() {
        lists
            .iter()
            .position(|&l| crate::list::cut_list(l))
            .unwrap_or(lists.len())
    } else {
        0
    };
    #[cfg(feature = "diagnostics")]
    crate::capture::op(this as usize, || {
        let named: Vec<String> = lists
            .iter()
            .map(|&l| match crate::list::host_list(l) {
                Some(h) => format!("{:#x}", std::ptr::from_ref(h) as usize),
                None => format!("title {l:?}"),
            })
            .collect();
        format!(
            "SUBMIT queue kind {:?} held {} lists {named:?} (the first {first} run at once, the rest part by part)",
            Some(queue(this).kind),
            first < lists.len()
        )
    });
    // Metal: the lists run at once run their ops now; the rest go with the
    // parts they were recorded in (`crate::list::part_ops`).
    run_metal(&metal_ops(&lists[..first]));
    if first > 0 && crate::host::late() {
        // Sent to the card and not waited for: their host sides are taken
        // from the title's lists (which it may reset before they have run)
        // and come back, with their tables' slots, when they are settled.
        let (taken, order) = crate::list::detach(&lists[..first]);
        host.execute_late(taken, order);
    } else if first > 0 {
        let now: Vec<_> = lists[..first]
            .iter()
            .filter_map(|&l| crate::list::host_list(l))
            .collect();
        host.execute(&now);
        // They have run: their descriptor tables' slots are free again, as
        // on the path without cuts ([`execute`]). This path replaced that
        // one without the call, so the lists that run at once kept their
        // slots until the title's reset and the ring ran out as before
        // (run 45: 3,143 of 15,942 tables refused in one frame).
        crate::list::tables_done(&lists[..first]);
    }
    if first < lists.len() {
        let parts = crate::list::detach_parts(&lists[first..]);
        static SEEN: AtomicU64 = AtomicU64::new(0);
        if SEEN.fetch_add(1, Ordering::Relaxed) < 8 {
            tracing::info!(
                kind = queue(this).kind,
                lists = lists.len(),
                run_at_once = first,
                parts = parts.len(),
                waits = parts.iter().map(|p| p.0.len()).sum::<usize>(),
                "a submission is given to its queue part by part (its lists wait for memory values)"
            );
        }
        {
            let mut held = lock(&queue(this).held);
            for (waits, taken, order, ops) in parts {
                held.extend(waits.into_iter().map(Held::Value));
                held.push(Held::Run(taken, order, ops));
            }
        }
        let mut waiting = lock(&WAITING);
        if !waiting.contains(&(this as usize)) {
            waiting.push(this as usize);
        }
    }
    // What ran may be what another queue waits for, and what was just
    // given to the queue may be free to run already.
    release_held(false);
}

/// A submission to a queue that honours waits, list by list ([`split`]).
/// shortcut: a wait still holds its whole list, not only the commands
/// after it; and lists named twice among those held stay in one piece.
#[cfg(windows)]
fn submit_split(this: This, lists: &[This]) {
    let Some(host) = crate::host::host() else {
        return;
    };
    let by = crate::list::waits_by_list(lists);
    // Behind what the queue already holds, nothing runs now.
    let cut = if lock(&queue(this).held).is_empty() {
        (0..lists.len())
            .find(|&i| by[i].iter().any(|w| !w.met()))
            .unwrap_or(lists.len())
    } else {
        0
    };
    #[cfg(feature = "diagnostics")]
    crate::capture::op(this as usize, || {
        let named: Vec<String> = lists
            .iter()
            .map(|&l| match crate::list::host_list(l) {
                Some(h) => format!("{:#x}", std::ptr::from_ref(h) as usize),
                None => format!("title {l:?}"),
            })
            .collect();
        format!(
            "SUBMIT queue kind {:?} held {} lists {named:?} (the first {cut} run at once)",
            Some(queue(this).kind),
            cut < lists.len()
        )
    });
    if cut > 0 {
        let now: Vec<_> = lists[..cut]
            .iter()
            .filter_map(|&l| crate::list::host_list(l))
            .collect();
        host.execute(&now);
    }
    if cut < lists.len() {
        static SEEN: AtomicU64 = AtomicU64::new(0);
        if SEEN.fetch_add(1, Ordering::Relaxed) < 8 {
            tracing::info!(
                kind = queue(this).kind,
                lists = lists.len(),
                run_at_once = cut,
                waits = ?by[cut],
                "lists of a submission are held for a memory value"
            );
        }
        let rest = &lists[cut..];
        // A list's host side can be taken once.
        let twice = rest.iter().enumerate().any(|(i, l)| rest[..i].contains(l));
        let mut pieces: Vec<Held> = Vec::new();
        let mut from = cut;
        while from < lists.len() {
            // Up to the next list that waits for anything (met or not: it
            // is looked at again when its turn comes).
            let to = if twice {
                lists.len()
            } else {
                (from + 1..lists.len())
                    .find(|&i| !by[i].is_empty())
                    .unwrap_or(lists.len())
            };
            let waits: Vec<crate::list::ValueWait> = by[from..to].concat();
            pieces.extend(waits.into_iter().map(Held::Value));
            let (taken, order) = crate::list::detach(&lists[from..to]);
            pieces.push(Held::Run(taken, order, metal_ops(&lists[from..to])));
            from = to;
        }
        lock(&queue(this).held).extend(pieces);
        let mut waiting = lock(&WAITING);
        if !waiting.contains(&(this as usize)) {
            waiting.push(this as usize);
        }
    }
    // What ran may be what another queue waits for, and what was just held
    // may be free to run already.
    release_held(false);
}

/// Adds `what()` to what the queue holds, if it holds anything (it waits
/// for a fence): whether it was added.
#[cfg(windows)]
fn hold(this: This, what: impl FnOnce() -> Held) -> bool {
    if this.is_null() {
        return false;
    }
    let mut held = lock(&queue(this).held);
    if held.is_empty() {
        return false;
    }
    held.push(what());
    true
}

/// Runs what waiting queues hold as far as their fences have been reached
/// (`all`: all of it), each queue's in the order it was given. Called
/// where a fence may have moved: after a signal and after a submission (a
/// list's bottom-of-pipe write may be into a fence), never from inside
/// one.
#[cfg(windows)]
pub(crate) fn release_held(all: bool) {
    if lock(&WAITING).is_empty() {
        return;
    }
    let _one = lock(&RELEASING);
    loop {
        let queues = lock(&WAITING).clone();
        let mut moved = false;
        for q in queues {
            // SAFETY: a live queue: one released is taken off the list.
            let held = unsafe { &(*(q as *const Queue)).held };
            let mut held = lock(held);
            loop {
                match held.first() {
                    None => break,
                    Some(Held::Wait(fence, value)) if !all && fence.completed() < *value => {
                        break;
                    }
                    Some(Held::Value(wait)) if !all && !value_met(wait) => break,
                    Some(_) => {}
                }
                match held.remove(0) {
                    Held::Wait(..) => {}
                    Held::Value(wait) => {
                        // Passed at a present without being met: what the
                        // queue stood at.
                        if all && !value_met(&wait) {
                            static SEEN: AtomicU64 = AtomicU64::new(0);
                            if SEEN.fetch_add(1, Ordering::Relaxed) < 16 {
                                tracing::warn!(
                                    queue = format_args!("{q:#x}"),
                                    ?wait,
                                    "a wait for a memory value was not met at a present: the queue runs on"
                                );
                            }
                        }
                    }
                    Held::Run(lists, order, ops) => {
                        run_metal(&ops);
                        #[cfg(feature = "diagnostics")]
                        crate::capture::op(q, || {
                            format!(
                                "RUN held submission of {} lists (forced {all})",
                                order.len()
                            )
                        });
                        // Diagnostics: the part behind this one stands at
                        // waits that are met already, so the two could have
                        // been one host submission (one wait for the card,
                        // each range shaders write compared once).
                        #[cfg(feature = "diagnostics")]
                        {
                            let waits = held.iter().take_while(|h| matches!(h, Held::Value(_))).count();
                            if waits > 0
                                && matches!(held.get(waits), Some(Held::Run(..)))
                                && held[..waits].iter().all(|h| matches!(h, Held::Value(w) if w.met()))
                            {
                                crate::copystat::add(crate::copystat::C::PartsTogether, 1);
                            }
                        }
                        if crate::host::late()
                            && let Some(host) = crate::host::host()
                        {
                            // Not waited for: the host keeps the lists
                            // until they are settled.
                            host.execute_late(lists, order);
                        } else {
                            let ran = {
                                let runs: Vec<&crate::host::HostList> =
                                    order.iter().map(|&i| lists[i].host()).collect();
                                match crate::host::host() {
                                    Some(host) => {
                                        host.execute(&runs);
                                        true
                                    }
                                    None => false,
                                }
                            };
                            // They have run: their host lists are used again.
                            if ran {
                                crate::list::recycle(lists, &order);
                            }
                        }
                        if all {
                            #[cfg(feature = "diagnostics")]
                            crate::copystat::add(crate::copystat::C::Forced, 1);
                            static ONCE: AtomicBool = AtomicBool::new(false);
                            if !ONCE.swap(true, Ordering::Relaxed) {
                                tracing::warn!(
                                    "a queue still held a submission at a present: its fence was not reached"
                                );
                            }
                        }
                    }
                    // Behind what was sent to the card and not waited
                    // for, if anything was.
                    Held::Signal(fence, value) => {
                        if !crate::host::late_signal(&fence, value) {
                            fence.set(value);
                        }
                    }
                }
                moved = true;
            }
            if held.is_empty() {
                lock(&WAITING).retain(|&w| w != q);
            }
        }
        if !moved {
            break;
        }
    }
}

/// Whether a queue may pass `wait`: memory holds the value, or, with
/// submissions sent to the card without a wait (`crate::host::late`), it
/// will once those in the air have run.
#[cfg(windows)]
fn value_met(wait: &crate::list::ValueWait) -> bool {
    wait.met() || (crate::host::late() && crate::host::late_met(wait))
}

fn queue<'a>(this: This) -> &'a Queue {
    // SAFETY: called from queue methods only.
    unsafe { &*this.cast::<Queue>() }
}

pub(crate) extern "system" fn create(
    _: This,
    desc: *const QueueDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::info!(?desc, "command queue");
    let queue = Box::new(Queue {
        object: if crate::device::newer() {
            Object::new(&NEWER_FUNCTIONS)
        } else {
            Object::new(&FUNCTIONS)
        },
        kind: desc.kind,
        desc,
        #[cfg(windows)]
        held: Default::default(),
    });
    object::hand_out(QUEUE, queue, iid, &QUEUE_IIDS, out)
}

/// The console's queue description: an engine or pipe and a queue on it
/// in place of PC's priority and node mask.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct QueueDescX {
    kind: u32,
    flags: u32,
    engine_or_pipe: u32,
    queue: u32,
}

/// Device method `CreateCommandQueueX`. The host picks engines itself, so
/// the queue is created as on PC.
pub(crate) extern "system" fn create_x(
    this: This,
    desc: *const QueueDescX,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&x) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    // Info (a handful per run): which queues the title makes, and on which
    // engine or pipe. The execution timeline maps queues by `kind` only
    // (COMPUTE = 2 to its async compute queue); V0 never committed anything
    // there, so the title's async compute may come as another kind on a
    // compute engine.
    tracing::info!(desc = ?x, "console command queue");
    let desc = QueueDesc {
        kind: x.kind,
        priority: 0,
        flags: x.flags,
        nodes: 1,
    };
    let hr = create(this, &desc, iid, out);
    // The frame split's per-queue counts name the engine or pipe.
    // SAFETY: `out` is the title's out pointer; read only if it is set.
    if hr == S_OK && !out.is_null() && let made = unsafe { *out } && !made.is_null() {
        crate::backend::metal_split::queue_made(made as usize, x.kind, x.engine_or_pipe, x.queue);
    }
    hr
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(
        QUEUE,
        iid,
        object::is(iid, &QUEUE_IIDS).then_some(this),
        out,
    )
}
extern "system" fn release(this: This) -> u32 {
    let left = object::release_boxed::<Queue>(this);
    #[cfg(windows)]
    if left == 0 {
        lock(&WAITING).retain(|&q| q != this as usize);
    }
    left
}

/// Runs the lists' host lists and waits for them (decision 0007). A queue
/// that waits for a fence keeps them until the fence is reached.
extern "system" fn execute(this: This, count: u32, lists: *const This) {
    if lists.is_null() {
        return;
    }
    let _split = crate::backend::metal_split::scope(crate::backend::metal_split::B::Submit);
    // Metal ops run with their lists, after the same waits (held below, or
    // at once when nothing holds the submission). Without a host GPU they
    // run now.
    #[cfg(windows)]
    if crate::host::host().is_none() {
        // SAFETY: the title passes `count` lists.
        run_metal(&metal_ops(unsafe { std::slice::from_raw_parts(lists, count as usize) }));
    }
    #[cfg(windows)]
    if let Some(host) = crate::host::host() {
        // SAFETY: the title passes `count` lists.
        let lists = unsafe { std::slice::from_raw_parts(lists, count as usize) };
        // Stage 3 (`VICTORY_METAL_EXEC=1`): the execution timeline orders
        // and runs it; this thread does not wait.
        if !this.is_null() && crate::backend::metal_exec::on() {
            crate::backend::metal_exec::execute(this as usize, queue(this).kind, lists);
            return;
        }
        // The frame split's per-queue counts (Metal ops are counted on the
        // timeline path only: here they are gathered later, per part).
        if !this.is_null() {
            crate::backend::metal_split::executed(this as usize, queue(this).kind, lists.len(), 0);
        }
        if cuts() && !this.is_null() {
            submit_cut(this, lists);
            return;
        }
        if waits() && split() && !this.is_null() {
            submit_split(this, lists);
            return;
        }
        // A list that waits for a memory value not there yet: the queue
        // holds the submission, as it does behind a fence.
        if waits() && !this.is_null() {
            let unmet = crate::list::unmet_waits(lists);
            if !unmet.is_empty() {
                static SEEN: AtomicU64 = AtomicU64::new(0);
                if SEEN.fetch_add(1, Ordering::Relaxed) < 8 {
                    tracing::info!(kind = queue(this).kind, ?unmet, "a submission is held for a memory value");
                }
                lock(&queue(this).held).extend(unmet.into_iter().map(Held::Value));
                let mut waiting = lock(&WAITING);
                if !waiting.contains(&(this as usize)) {
                    waiting.push(this as usize);
                }
            }
        }
        let ops = metal_ops(lists);
        let mut pending = Some(ops);
        let kept = hold(this, || {
            let (taken, order) = crate::list::detach(lists);
            Held::Run(taken, order, pending.take().unwrap_or_default())
        });
        if !kept && let Some(ops) = pending.take() {
            run_metal(&ops);
        }
        // Diagnostics: the order submissions are made in, next to the
        // commands of the frame's `ops` file (which are in recording order).
        #[cfg(feature = "diagnostics")]
        crate::capture::op(this as usize, || {
            let kind = (!this.is_null()).then(|| queue(this).kind);
            // The lists as the frame's other lines name them (their host sides).
            let named: Vec<String> = lists
                .iter()
                .map(|&l| match crate::list::host_list(l) {
                    Some(h) => format!("{:#x}", std::ptr::from_ref(h) as usize),
                    None => format!("title {l:?}"),
                })
                .collect();
            format!("SUBMIT queue kind {kind:?} held {kept} lists {named:?}")
        });
        if kept {
            return;
        }
        let host_lists: Vec<_> = lists
            .iter()
            .filter_map(|&l| crate::list::host_list(l))
            .collect();
        host.execute(&host_lists);
        crate::list::tables_done(lists);
        // What the lists wrote at the bottom of the pipe may be a fence
        // another queue waits for.
        release_held(false);
        return;
    }
    let _ = this;
    static ONCE: AtomicBool = AtomicBool::new(false);
    if !ONCE.swap(true, Ordering::Relaxed) {
        tracing::warn!(count, "command lists submitted; no host GPU runs them");
    }
}

/// One present plane, 0x48 bytes (the title passes an array of them): frame
/// token, the plane's resources, then source rectangles, placement, colour
/// space, scale filter, extended descriptions and flags (unused here).
/// Series S presents two: its scene (1920x1080, black in menus) and its UI
/// (3840x2160) over it; Series X draws its UI into a single plane.
#[repr(C)]
pub(crate) struct Plane {
    token: u64,
    count: u32,
    resources: *const This,
    _source_rects: *const u8,
    _placement: *const u8,
    _color_space: u32,
    _scale_filter: u32,
    _extended_count: u32,
    _extended: *const u8,
    _flags: u32,
}
const _: () = assert!(std::mem::size_of::<Plane>() == 0x48);

/// Most planes composited at a present (the console shows up to three).
const MAX_PLANES: usize = 4;

/// The first resource of each of the `planes` planes at `params`, bottom
/// plane first (planes with no resource are skipped).
///
/// # Safety
/// `params` points at `planes` planes, each listing `count` resources.
#[cfg_attr(not(windows), allow(dead_code))]
unsafe fn plane_resources(planes: u32, params: *const Plane) -> Vec<This> {
    let mut out = Vec::new();
    if params.is_null() {
        return out;
    }
    for i in 0..(planes as usize).min(MAX_PLANES) {
        // SAFETY: i < planes (the caller's array).
        let plane = unsafe { &*params.add(i) };
        if plane.count > 0 && !plane.resources.is_null() {
            // SAFETY: the plane lists `count` > 0 resources.
            let resource = unsafe { *plane.resources };
            if !resource.is_null() {
                out.push(resource);
            }
        }
    }
    out
}
/// Submission tagged with the frame it belongs to `(count, lists, frame
/// token, flags)`; frames are paced elsewhere, so it runs as a plain one.
extern "system" fn execute_x(this: This, count: u32, lists: *const This, _token: u64, _flags: u32) {
    execute(this, count, lists);
}
/// Signal with sync settings for the top and bottom of the pipe; our
/// submissions are complete when they return, so it signals at once.
extern "system" fn signal2_x(
    this: This,
    fence: This,
    value: u64,
    _bottom: *const u8,
    _top: *const u8,
) -> HRESULT {
    signal(this, fence, value)
}
/// Markers and events only matter to profilers.
extern "system" fn marker(_: This) {}
extern "system" fn signal(this: This, fence: This, value: u64) -> HRESULT {
    if fence.is_null() {
        return E_INVALIDARG;
    }
    let _split = crate::backend::metal_split::scope(crate::backend::metal_split::B::Submit);
    if !this.is_null() {
        crate::backend::metal_split::fence_call(this as usize, queue(this).kind, false);
    }
    #[cfg(windows)]
    if !this.is_null() && crate::backend::metal_exec::on() {
        crate::backend::metal_exec::signal(queue(this).kind, fence, value);
        return S_OK;
    }
    // A queue that waits signals after what it holds.
    #[cfg(windows)]
    if hold(this, || {
        // SAFETY: the title's fence argument, held during this call.
        Held::Signal(unsafe { crate::fence::FenceRef::new(fence) }, value)
    }) {
        return S_OK;
    }
    // Behind the submissions sent to the card and not waited for: the
    // fence is set when they are settled.
    #[cfg(windows)]
    if crate::host::late() {
        // SAFETY: as above.
        let kept = unsafe { crate::fence::FenceRef::new(fence) };
        if crate::host::late_signal(&kept, value) {
            return S_OK;
        }
    }
    let _ = this;
    crate::fence::signal(fence, value)
}
/// From here on the queue runs nothing it is given until `fence` reaches
/// `value`: how the console orders work between queues (the title's
/// compute queue waits for the depth the graphics queue draws). Our
/// submissions run when they are made, so a wait for a value already
/// reached is nothing; otherwise what the queue is given next is held
/// ([`Held`]) until a signal or a list's bottom-of-pipe write gets the
/// fence there.
extern "system" fn wait(this: This, fence: This, value: u64) -> HRESULT {
    if fence.is_null() {
        return E_INVALIDARG;
    }
    let _split = crate::backend::metal_split::scope(crate::backend::metal_split::B::Submit);
    if !this.is_null() {
        crate::backend::metal_split::fence_call(this as usize, queue(this).kind, true);
    }
    #[cfg(windows)]
    if !this.is_null() && crate::backend::metal_exec::on() {
        crate::backend::metal_exec::wait(queue(this).kind, fence, value);
        return S_OK;
    }
    #[cfg(windows)]
    if !this.is_null() {
        let now = crate::fence::completed(fence);
        // Whether the title uses this at all (the first calls).
        {
            static CALLS: AtomicU64 = AtomicU64::new(0);
            if CALLS.fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::info!(kind = queue(this).kind, now, value, "a queue is told to wait for a fence");
            }
        }
        #[cfg(feature = "diagnostics")]
        crate::capture::op(this as usize, || format!("WAIT queue kind {} for fence {fence:?} value {value} (now {now})", queue(this).kind));
        let behind = {
            let mut held = lock(&queue(this).held);
            let behind = !held.is_empty() || now < value;
            if behind && waits() {
                // SAFETY: the title's fence argument, held during this call.
                let kept = unsafe { crate::fence::FenceRef::new(fence) };
                held.push(Held::Wait(kept, value));
            }
            behind
        };
        if behind {
            static SEEN: AtomicU64 = AtomicU64::new(0);
            if SEEN.fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::info!(
                    kind = queue(this).kind,
                    now,
                    value,
                    held = waits(),
                    "a queue waits for a fence not reached yet"
                );
            }
        }
        if behind && waits() {
            {
                let mut waiting = lock(&WAITING);
                if !waiting.contains(&(this as usize)) {
                    waiting.push(this as usize);
                }
            }
            // The fence may have got there meanwhile.
            release_held(false);
        }
    }
    let _ = (this, value);
    S_OK
}
/// Ticks per second of GPU timestamps (see [`Written::GpuTimestamp`]).
extern "system" fn timestamp_frequency(_: This, out: *mut u64) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null.
    unsafe { out.write(TIMESTAMP_FREQUENCY) };
    S_OK
}
const TIMESTAMP_FREQUENCY: u64 = 100_000_000;

/// What a list's bottom-of-pipe write stores when the list has run.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Written {
    Value(u64),
    /// The GPU clock: [`TIMESTAMP_FREQUENCY`] ticks per second since the
    /// process started (our GPU work is done on the CPU's timeline).
    GpuTimestamp,
    /// The CPU's performance counter.
    SystemTimestamp,
}

impl Written {
    /// Stores the low `bytes` (4 or 8) of the value at `at`.
    pub(crate) fn write(self, at: *mut u8, bytes: usize) {
        let value = match self {
            Written::Value(v) => v,
            Written::GpuTimestamp => {
                static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
                let elapsed = START.get_or_init(std::time::Instant::now).elapsed();
                (elapsed.as_nanos() / (1_000_000_000 / u128::from(TIMESTAMP_FREQUENCY))) as u64
            }
            Written::SystemTimestamp => system_timestamp(),
        };
        crate::note_write(at as usize, bytes, 1);
        // SAFETY: the title names writable GPU memory (unified with ours).
        unsafe {
            if bytes == 4 {
                at.cast::<u32>().write_unaligned(value as u32);
            } else {
                at.cast::<u64>().write_unaligned(value);
            }
        }
    }
}

fn system_timestamp() -> u64 {
    #[cfg(windows)]
    {
        let mut count = 0;
        // SAFETY: a valid out pointer.
        unsafe { windows_sys::Win32::System::Performance::QueryPerformanceCounter(&mut count) };
        count as u64
    }
    #[cfg(not(windows))]
    0
}

/// Frames presented so far.
static FRAMES: AtomicU64 = AtomicU64::new(0);

/// T8: present-to-present times, p50/p95/max every 64 frames. `ms` lists
/// the 64 times in order (whole milliseconds), so `metal_run_report.py`
/// can take percentiles and stalls over any stretch of frames.
fn frame_interval(frame: u64) {
    use std::sync::Mutex;
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    static TIMES: Mutex<Vec<f64>> = Mutex::new(Vec::new());
    let now = std::time::Instant::now();
    let Some(before) = LAST.lock().unwrap_or_else(|e| e.into_inner()).replace(now) else {
        return;
    };
    let mut times = TIMES.lock().unwrap_or_else(|e| e.into_inner());
    let ms = now.duration_since(before).as_secs_f64() * 1000.0;
    // Each stall over 1 s on its own line (the 64-frame summary hides how
    // many there were; in 3D a summary covers minutes).
    if ms > 1000.0 {
        tracing::info!(frame, ms = format!("{ms:.0}"), "T8 present stall over 1 s");
    }
    times.push(ms);
    if times.len() >= 64 {
        let ms = times.iter().map(|t| format!("{t:.0}")).collect::<Vec<_>>().join(",");
        times.sort_by(f64::total_cmp);
        let at = |p: f64| times[((times.len() - 1) as f64 * p) as usize];
        tracing::info!(
            frame,
            p50_ms = format!("{:.1}", at(0.5)),
            p95_ms = format!("{:.1}", at(0.95)),
            max_ms = format!("{:.1}", at(1.0)),
            ms,
            "T8 present-to-present over the last 64 frames"
        );
        times.clear();
    }
}

#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn presented() -> u64 {
    FRAMES.load(Ordering::Relaxed)
}

/// Shows the first plane's first resource in our window.
///
/// shortcut: one plane, no scaling or placement, the source expected in
/// the common state.
extern "system" fn present(
    this: This,
    planes: u32,
    plane_parameters: *const Plane,
    parameters: *const u8,
) -> HRESULT {
    let hr = {
        let _split = crate::backend::metal_split::scope(crate::backend::metal_split::B::Present);
        present_frame(this, planes, plane_parameters, parameters)
    };
    // The frame split: one frame ends with its present.
    if crate::backend::metal_split::on() {
        #[cfg(windows)]
        let timeline = crate::backend::metal_exec::split_counters();
        #[cfg(not(windows))]
        let timeline = None;
        crate::backend::metal_split::frame(FRAMES.load(Ordering::Relaxed), timeline);
    }
    hr
}

fn present_frame(
    _: This,
    planes: u32,
    plane_parameters: *const Plane,
    _parameters: *const u8,
) -> HRESULT {
    #[cfg(windows)]
    if crate::backend::metal::backend().is_some_and(|m| m.submissions_stopped()) {
        return 0x887a0005u32 as i32; // DXGI_ERROR_DEVICE_REMOVED
    }
    // Stage 3: what the queues were given runs first (a wait is not kept
    // across frames when `forces`).
    // M3: an asynchronous present only waits until all of it is committed;
    // its command buffer orders itself after it on the GPU.
    #[cfg(windows)]
    let present_waits = if crate::backend::metal_exec::present_async() {
        crate::backend::metal_exec::settle_for_present(forces())
    } else {
        crate::backend::metal_exec::drain(forces(), "present");
        None
    };
    #[cfg(all(windows, feature = "diagnostics"))]
    crate::copystat::present_begins();
    // Submissions sent to the card and not waited for are settled first,
    // and what that frees runs in its own order, before anything is forced.
    #[cfg(windows)]
    if crate::host::late() && !crate::host::late_free_present() {
        crate::host::settle_for_present();
        release_held(false);
        crate::host::settle_for_present();
    } else if crate::host::late() {
        // The present is sent ahead too: what waits for a value a flight
        // will write runs behind that flight, and nothing is settled here.
        release_held(false);
    }
    // shortcut: what a queue still holds at a present runs now, whatever
    // its fence: a wait is not kept across frames.
    #[cfg(windows)]
    release_held(forces());
    let frame = FRAMES.fetch_add(1, Ordering::Relaxed) + 1;
    #[cfg(windows)]
    victory_metal::chunks::tick();
    #[cfg(windows)]
    crate::backend::metal::package::frame_presented(frame);
    frame_interval(frame);
    if frame.is_power_of_two() {
        let (draws, dispatches) = crate::list::take_counts();
        #[cfg(windows)]
        let (drawn, dispatched) = {
            static DRAWN: AtomicU64 = AtomicU64::new(0);
            static DISPATCHED: AtomicU64 = AtomicU64::new(0);
            let since = |last: &AtomicU64, now: u64| now - last.swap(now, Ordering::Relaxed);
            (
                since(&DRAWN, crate::draw::drawn()),
                since(&DISPATCHED, crate::draw::dispatched()),
            )
        };
        #[cfg(not(windows))]
        let (drawn, dispatched) = (0, 0);
        tracing::info!(
            frame,
            draws,
            drawn,
            dispatches,
            dispatched,
            "frame presented (since the last line: draws and dispatches, and those run on the host)"
        );
        #[cfg(windows)]
        if frame >= 256 {
            let (hits, misses) = crate::shader_cache::counts();
            tracing::info!(hits, misses, "shaders from the cache and translated so far");
        }
    }
    #[cfg(windows)]
    if crate::backend::metal_draw::draws_on()
        && crate::backend::metal_draw::capture_every() > 0
        && planes > 0
        // SAFETY: the title passes `planes` plane descriptions.
        && let Some(plane) = unsafe { plane_parameters.as_ref() }
        && plane.count > 0
        && !plane.resources.is_null()
    {
        // SAFETY: the plane lists `count` resources.
        crate::backend::metal_draw::note_presented(unsafe { *plane.resources } as usize);
    }
    // P2: Metal's copy of the presented image, read back now and then to
    // compare with the D3D12 picture (`VICTORY_METAL_CAPTURE_EVERY`).
    #[cfg(windows)]
    if crate::backend::metal_draw::draws_on()
        && let every = crate::backend::metal_draw::capture_every()
        && every > 0
        && frame.is_multiple_of(every)
        && planes > 0
        // SAFETY: the title passes `planes` plane descriptions.
        && let Some(plane) = unsafe { plane_parameters.as_ref() }
        && plane.count > 0
        && !plane.resources.is_null()
        && let Some(m) = crate::backend::metal::backend()
    {
        // SAFETY: the plane lists `count` resources.
        let resource = unsafe { *plane.resources };
        m.capture(resource, &format!("frame{frame:06}"));
        // The planes over it (Series S: the UI), as the window shows them.
        // SAFETY: the title passes `planes` plane descriptions.
        for (i, &over) in unsafe { plane_resources(planes, plane_parameters) }.iter().enumerate().skip(1) {
            m.capture(over, &format!("frame{frame:06}-plane{i}"));
        }
        // What wrote the presented texture since the last capture.
        let writes = std::mem::take(&mut *crate::backend::metal_draw::WRITES.lock().unwrap_or_else(|e| e.into_inner()));
        let mine = writes.iter().find(|(r, _)| *r == resource as usize).map_or([0; 9], |(_, n)| *n);
        let names = crate::backend::metal_draw::WRITE_NAMES;
        tracing::info!(
            frame,
            resource = resource as usize,
            pixel = m.texture_for(resource).map_or(0, |t| t.pixel.0),
            writes = %names.iter().zip(mine).map(|(k, n)| format!("{k}={n}")).collect::<Vec<_>>().join(" "),
            textures_written = writes.len(),
            "Metal capture: writes to the presented texture"
        );
        // And to every texture the final-draw dossier follows back.
        let followed = crate::backend::metal_draw::PRESENTED.lock().unwrap_or_else(|e| e.into_inner()).clone();
        for r in followed.into_iter().filter(|&r| r != resource as usize) {
            let n = writes.iter().find(|(w, _)| *w == r).map_or([0; 9], |(_, n)| *n);
            tracing::info!(
                frame,
                resource = r,
                pixel = m.texture_for(r as This).map_or(0, |t| t.pixel.0),
                writes = %names.iter().zip(n).map(|(k, n)| format!("{k}={n}")).collect::<Vec<_>>().join(" "),
                "Metal capture: writes to a followed texture"
            );
        }
        // And the largest targets Metal drew into since the last capture.
        let mut drawn = std::mem::take(&mut *crate::backend::metal_draw::DRAWN_TARGETS.lock().unwrap_or_else(|e| e.into_inner()));
        // In first-draw order before the sort: kept so `metal_pass_diff.py`
        // can name the first pass that differs.
        let first_drawn = drawn.clone();
        drawn.sort_by_key(|&(_, area)| std::cmp::Reverse(area));
        #[cfg(feature = "diagnostics")]
        if std::env::var("VICTORY_METAL_SCENE_FRAME").ok().and_then(|v| v.parse().ok()) == Some(frame) {
            let mut seen = std::collections::HashMap::new();
            for &(r, _) in &drawn {
                let Some(t) = m.texture_for(r as This) else { continue };
                let (w, h, f) = (t.texture.width(), t.texture.height(), t.pixel.0);
                if w < 480 || h < 240 || t.desc.sample_count > 1 { continue; }
                let count = seen.entry((w, h, f)).or_insert(0);
                if *count >= 2 { continue; }
                *count += 1;
                m.capture(r as This, &format!("scene{frame:06}-{w}x{h}-fmt{f}-{r:x}"));
            }
        }
        for (k, (r, _)) in drawn.into_iter().take(6).enumerate() {
            m.capture(r as This, &format!("frame{frame:06}-rt{k}"));
            let order = first_drawn.iter().position(|&(t, _)| t == r).unwrap_or(usize::MAX);
            tracing::info!(frame, rt = k, resource = r, order, targets = first_drawn.len(), "Metal capture: a render target's place in the draw order");
        }
    }
    #[cfg(all(windows, feature = "diagnostics"))]
    {
        crate::capture::frame_drew(frame, crate::draw::drawn());
        if crate::capture::listed(frame) {
            crate::capture::dump_targets(frame);
        }
    }
    // P2-5: the picture Metal drew, in the window (`VICTORY_METAL_PRESENT`);
    // the D3D12 present is skipped when it shows.
    #[cfg(windows)]
    if crate::backend::metal_present::present_on()
        && let Some(m) = crate::backend::metal::backend()
        // SAFETY: the title passes `planes` plane descriptions.
        && let resources = unsafe { plane_resources(planes, plane_parameters) }
        && !resources.is_empty()
        && m.present_metal(&resources, present_waits.as_deref())
    {
        return S_OK;
    }
    // Not shown the Metal way: what follows reads what the queues drew.
    #[cfg(windows)]
    if present_waits.is_some() {
        crate::backend::metal_exec::drain(false, "present fallback");
    }
    #[cfg(windows)]
    if crate::backend::metal::backend().is_some_and(|m| m.submissions_stopped()) {
        return 0x887a0005u32 as i32; // Do not fall back to D3D12 after a Metal stop.
    }
    #[cfg(windows)]
    if planes > 0
        // SAFETY: the title passes `planes` plane descriptions.
        && let Some(plane) = unsafe { plane_parameters.as_ref() }
        && plane.count > 0
        && !plane.resources.is_null()
        // SAFETY: the plane lists `count` resources.
        && let resource = unsafe { *plane.resources }
        && let Some(texture) = crate::resource::host_resource(resource)
        && !crate::host::null_gpu()
        && let Some(host) = crate::host::host()
    {
        const COPY_SOURCE: u32 = 0x800;
        let state = crate::resource::host_transition(resource, COPY_SOURCE)
            .map_or(COPY_SOURCE, |(_, before)| before);
        let shown = host.present(texture, state, frame);
        crate::resource::host_transition(resource, state);
        #[cfg(feature = "diagnostics")]
        blinks(frame, resource, state, shown);
        #[cfg(not(feature = "diagnostics"))]
        let _ = shown;
    }
    #[cfg(not(windows))]
    let _ = (planes, plane_parameters);
    S_OK
}
/// Diagnostics: logs a presented frame that is black after one that was
/// not, with what was presented and how many draws ran since.
#[cfg(all(windows, feature = "diagnostics"))]
fn blinks(frame: u64, resource: This, state: u32, shown: Option<bool>) {
    static LAST: std::sync::Mutex<(bool, u64, u64)> = std::sync::Mutex::new((false, 0, 0));
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let drawn = crate::draw::drawn();
    let black = shown.unwrap_or(false);
    let draws = crate::draw::take_frame();
    if black && !last.0 {
        last.2 += 1;
        tracing::warn!(
            frame,
            resource = ?resource,
            state = format_args!("{state:#x}"),
            draws = drawn - last.1,
            copied = shown.is_some(),
            black_frames = last.2,
            levels = ?crate::capture::recent_levels(),
            "a black frame after a frame that was not"
        );
        for d in draws {
            tracing::warn!("black frame {frame}: {d}");
        }
        AFTER.store(frame + 6, Ordering::Relaxed);
    }
    // Six frames on: the levels around it (a fade or a single drop).
    static AFTER: AtomicU64 = AtomicU64::new(0);
    if AFTER.load(Ordering::Relaxed) == frame {
        tracing::warn!(frame, levels = ?crate::capture::recent_levels(), "levels after the black frame");
    }
    *last = (black, drawn, last.2);
}

/// A run of destination pages: how they are mapped (0 pool pages from
/// `start` on, 1 pool page `start` each, 2 unmapped, 3 left as they are)
/// and how many.
#[repr(C)]
pub(crate) struct PageRange {
    kind: u32,
    start: u32,
    count: u32,
}

/// The ranges mapped from a destination address on.
#[repr(C)]
pub(crate) struct PageBatch {
    destination: u64,
    count: u32,
    ranges: *const PageRange,
}

/// Bytes per mapped page.
const PAGE: u64 = 64 << 10;

/// `CopyPageMappingsBatchX(count, batches, pool, pool pages, flags)`: maps
/// pages of a pool (memory the title mapped physical pages into) at the
/// batches' addresses. The title streams textures into pool pages
/// and maps them into its tiled heap this way (title+0xf2c470, ranges of
/// one constant page or of unmapped pages). Done at once: every earlier
/// submission has run.
extern "system" fn copy_page_mappings(
    _: This,
    count: u32,
    batches: *const PageBatch,
    pool: u64,
    pool_pages: u32,
    _flags: u32,
) -> HRESULT {
    let Some(map) = crate::resource::page_mapper() else {
        return E_INVALIDARG;
    };
    let _split = crate::backend::metal_split::scope(crate::backend::metal_split::B::Remap);
    // Stage 3: nothing in flight may read pages being remapped.
    #[cfg(windows)]
    crate::backend::metal_exec::drain(false, "page mapping");
    if batches.is_null() && count > 0 {
        return E_INVALIDARG;
    }
    let batches = (count > 0).then(|| {
        // SAFETY: the title passes `count` batches.
        unsafe { std::slice::from_raw_parts(batches, count as usize) }
    });
    let mut ok = true;
    for b in batches.into_iter().flatten() {
        if b.ranges.is_null() {
            continue;
        }
        // SAFETY: each batch holds `count` ranges.
        let ranges = unsafe { std::slice::from_raw_parts(b.ranges, b.count as usize) };
        let mut at = b.destination;
        for r in ranges {
            let len = u64::from(r.count) * PAGE;
            let inside = |pages: u32| r.start.checked_add(pages).is_some_and(|e| e <= pool_pages);
            let source = pool + u64::from(r.start) * PAGE;
            ok &= match r.kind {
                0 if inside(r.count) => map(at, source, len),
                1 if inside(1) => (0..u64::from(r.count)).all(|k| map(at + k * PAGE, source, PAGE)),
                2 => map(at, 0, len),
                3 => true,
                _ => false,
            };
            at += len;
        }
    }
    if !ok {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!(pool = format_args!("{pool:#x}"), "a page mapping failed"));
    }
    S_OK
}

extern "system" fn desc(this: This, out: *mut QueueDesc) {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a description.
        unsafe { out.write(queue(this).desc) };
    }
}

/// The queue methods by their slot in older titles' queues (the 2020-era
/// layout): IUnknown 3, object 4, device child 1, queue 26 (12 as on PC,
/// then console ones).
const METHODS: [(usize, *const ()); 15] = [
    (0, query as *const ()),
    (2, release as *const ()),
    (7, object::parent_device as *const ()), // 0x38
    (10, execute as *const ()),              // 0x50
    (11, marker as *const ()),               // 0x58 set marker
    (12, marker as *const ()),               // 0x60 begin event
    (13, marker as *const ()),               // 0x68 end event
    (14, signal as *const ()),               // 0x70
    (15, wait as *const ()),                 // 0x78
    (16, timestamp_frequency as *const ()),  // 0x80
    (26, desc as *const ()),                 // 0xd0
    (29, copy_page_mappings as *const ()),   // 0xe8 page mapping batch
    (30, present as *const ()),              // 0xf0
    (33, execute_x as *const ()),            // 0x108
    (32, signal2_x as *const ()),            // 0x100
];

/// Newer titles' queues have two more methods before Signal, which moved
/// from 0x70 to 0x80: every slot from 0x70 on is two later (taken here as
/// starting exactly at 0x70, the methods before it kept in place).
/// Inferred from the title's calls: Signal 0x80 `(fence,
/// value)`, timestamp frequency 0x90 (title+0x24841a6), suspend and resume
/// 0xb8/0xc0, PresentX 0x100, the frame-token submission 0x118 `(count,
/// lists, token, flags)` (title+0x24821dd).
const fn newer_slot(slot: usize) -> usize {
    if slot >= 14 { slot + 2 } else { slot }
}

const fn queue_table(newer: bool) -> [*const (); 36] {
    let mut f = object::d3d12_object(object::missing_table::<QUEUE, 36>());
    let mut i = 0;
    while i < METHODS.len() {
        let (slot, method) = METHODS[i];
        f[if newer { newer_slot(slot) } else { slot }] = method;
        i += 1;
    }
    f
}

static FUNCTIONS: Table<36> = Table(queue_table(false));
static NEWER_FUNCTIONS: Table<36> = Table(queue_table(true));

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::slot;

    /// PresentX planes come 0x48 bytes apart: the second plane's resource (the
    /// Series S UI over its black scene plane) is found, planes without a
    /// resource are skipped, and the bottom plane stays first.
    #[test]
    fn present_planes_are_read_at_their_stride() {
        let scene = 0x1000usize as This;
        let ui = 0x2000usize as This;
        let blank = |token, count, resources: *const This| Plane {
            token,
            count,
            resources,
            _source_rects: std::ptr::null(),
            _placement: std::ptr::null(),
            _color_space: 0,
            _scale_filter: 0,
            _extended_count: 0,
            _extended: std::ptr::null(),
            _flags: 0,
        };
        let planes = [blank(7, 1, &scene), blank(7, 0, std::ptr::null()), blank(7, 1, &ui)];
        // SAFETY: three planes, each listing what its count says.
        assert_eq!(unsafe { plane_resources(3, planes.as_ptr()) }, vec![scene, ui]);
        // SAFETY: as above; only the first plane is read.
        assert_eq!(unsafe { plane_resources(1, planes.as_ptr()) }, vec![scene]);
        // SAFETY: no planes.
        assert!(unsafe { plane_resources(2, std::ptr::null()) }.is_empty());
    }

    /// Where a queue's signal is: newer layouts have it two slots later.
    /// Another test may switch layouts while this one runs, so the queue's
    /// own table decides.
    fn signal_slot(q: This) -> usize {
        // SAFETY: one of our queues; its first field is the table.
        let table = unsafe { *q.cast::<*const *const ()>() };
        if table == NEWER_FUNCTIONS.0.as_ptr() {
            0x80
        } else {
            0x70
        }
    }

    /// A signal a waiting queue holds keeps its fence: the title may release
    /// the fence before the queue gets to the signal (MVI-009, the
    /// synchronous path). The fence is set when the queue's wait is met, and
    /// destroyed only after that.
    ///
    /// Deterministic beside other tests: `release_held` serves every
    /// waiting queue (a global list), so another test's call may be the one
    /// that gives this signal and drops the last reference, on its thread.
    /// The fence's destruction is seen through `fence::tests::watch`, which
    /// records it from any thread. What is asserted holds either way: until
    /// `gate` is reached nothing of this queue's can run (its wait comes
    /// first; only a present's forced release skips waits, and no test
    /// presents), and by the time `fence::signal(gate)` returns the signal
    /// was given, because every `release_held` serves queues under one lock
    /// and takes a queue off the list only after giving what it held. That
    /// return may come from the empty-list fast path while another test's
    /// `release_held` is still inside this queue (it takes the queue off the
    /// list before letting go of the queue's `held` lock), so the test
    /// waits for that call to finish (`RELEASING`) before it asserts and
    /// releases the queue; no later call can reach the queue once it is off
    /// the list. CPU only: no device, host GPU, Metal or timeline is made
    /// (the timeline is off in unit tests).
    #[cfg(windows)]
    #[test]
    fn held_signal_keeps_its_fence_until_it_is_given() {
        let null = std::ptr::null();
        let desc = QueueDesc {
            kind: 0,
            priority: 0,
            flags: 0,
            nodes: 0,
        };
        let mut q = null;
        assert_eq!(create(null, &desc, &QUEUE_IIDS[0], &mut q), S_OK);
        let fence_iid = &crate::fence::FENCE_IIDS[0];
        let (mut gate, mut later) = (null, null);
        assert_eq!(crate::fence::create(null, 0, 0, fence_iid, &mut gate), S_OK);
        assert_eq!(
            crate::fence::create(null, 0, 0, fence_iid, &mut later),
            S_OK
        );
        let watched = crate::fence::tests::watch(later);
        let release = |o: This| slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
        // The queue waits for `gate`, then is told to signal `later`.
        assert_eq!(wait(q, gate, 1), S_OK);
        assert_eq!(signal(q, later, 5), S_OK);
        assert_eq!(crate::fence::completed(later), 0, "held behind the wait");
        // The title lets go of `later`: the held signal still holds it.
        assert_eq!(release(later), 1, "the held signal keeps a reference");
        assert_eq!(watched.destroyed(), None);
        // The wait is met: the queue gives the signal, then lets go.
        assert_eq!(crate::fence::signal(gate, 1), S_OK);
        // Whichever call gave the signal is done with the queue.
        drop(lock(&RELEASING));
        assert_eq!(
            watched.destroyed(),
            Some(5),
            "set by the held signal, then destroyed"
        );
        assert_eq!(release(gate), 0);
        assert_eq!(release(q), 0);
    }

    #[test]
    fn queue_signals_complete_at_once() {
        let null = std::ptr::null();
        let desc = QueueDesc {
            kind: 0,
            priority: 0,
            flags: 0,
            nodes: 0,
        };
        let mut q = null;
        assert_eq!(create(null, &desc, &QUEUE_IIDS[0], &mut q), S_OK);
        // SAFETY: the title reads the type at +0x10.
        assert_eq!(unsafe { q.cast::<u8>().add(0x10).cast::<u32>().read() }, 0);
        let mut fence = null;
        let fence_iid = &crate::fence::FENCE_IIDS[0];
        assert_eq!(
            crate::fence::create(null, 0, 0, fence_iid, &mut fence),
            S_OK
        );
        let signal = slot::<extern "system" fn(This, This, u64) -> HRESULT>(q, signal_slot(q));
        assert_eq!(signal(q, fence, 7), S_OK);
        assert_eq!(
            slot::<extern "system" fn(This) -> u64>(fence, 0x40)(fence),
            7
        );
        assert_eq!(slot::<extern "system" fn(This) -> u32>(q, 0x10)(q), 0);
    }

    /// The title's compute queue: `{COMPUTE, 0, pipe 1, queue 0}`.
    #[test]
    fn console_queues_are_created_as_on_pc() {
        let null = std::ptr::null();
        let desc = QueueDescX {
            kind: 2,
            flags: 0,
            engine_or_pipe: 1,
            queue: 0,
        };
        let mut q = null;
        assert_eq!(create_x(null, &desc, &QUEUE_IIDS[0], &mut q), S_OK);
        assert_eq!(queue(q).desc.kind, 2);
        let none = std::ptr::null();
        assert_eq!(create_x(null, none, &QUEUE_IIDS[0], &mut q), E_INVALIDARG);
    }

    #[test]
    fn newer_queues_have_their_methods_two_slots_later() {
        let (old, new) = (queue_table(false), queue_table(true));
        assert_eq!(old[10], new[10]); // submission stays at 0x50
        assert_eq!(old[14], new[16]); // signal 0x70 → 0x80
        assert_eq!(old[30], new[32]); // present 0xf0 → 0x100
        assert_eq!(new[35], execute_x as *const ()); // 0x118
    }

    #[test]
    fn timestamps_and_values_are_written() {
        let mut at = [0u64; 2];
        Written::Value(0x1_0000_0002).write(at.as_mut_ptr().cast(), 4);
        assert_eq!(at[0], 2);
        Written::GpuTimestamp.write(at[1..].as_mut_ptr().cast(), 8);
        let first = at[1];
        std::thread::sleep(std::time::Duration::from_millis(2));
        Written::GpuTimestamp.write(at[1..].as_mut_ptr().cast(), 8);
        assert!(at[1] > first);
    }
}
