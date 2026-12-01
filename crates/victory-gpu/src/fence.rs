//! Fences: a 64-bit value and the events waiting for it. Nothing runs on a
//! GPU yet, so only signals (the title's, later our queues') move one.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::object::{self, E_NOTIMPL, FENCE, HRESULT, Iid, Object, S_OK, Table, This, guid};
use crate::resource::PAGEABLE_IIDS;

pub(crate) const FENCE_IIDS: [Iid; 4] = [
    guid(
        0x0a753dcf,
        0xc4d8,
        0x4b91,
        [0xad, 0xf6, 0xbe, 0x5a, 0x60, 0xd9, 0x5a, 0x76],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
struct Fence {
    object: Object,
    /// Titles also read it straight from memory, at the fence's GPU
    /// address.
    value: AtomicU64,
    flags: u32,
    /// Events to set once the value reaches theirs (handles as integers).
    waiters: Mutex<Vec<(u64, usize)>>,
}

impl Drop for Fence {
    fn drop(&mut self) {
        let id = std::ptr::from_mut(self) as usize;
        WAITS.lock().unwrap_or_else(|e| e.into_inner()).retain(|w| w.fence != id);
    }
}

fn fence<'a>(this: This) -> &'a Fence {
    // SAFETY: called from fence methods only.
    unsafe { &*this.cast::<Fence>() }
}

pub(crate) extern "system" fn create(
    _: This,
    initial: u64,
    flags: u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    tracing::debug!(initial, flags, "fence");
    let fence = Box::new(Fence {
        object: Object::new(&FUNCTIONS),
        value: AtomicU64::new(initial),
        flags,
        waiters: Mutex::new(Vec::new()),
    });
    object::hand_out(FENCE, fence, iid, &FENCE_IIDS, out)
}

#[cfg(target_os = "macos")]
static EVENT_HOOK: std::sync::OnceLock<fn(usize)> = std::sync::OnceLock::new();

/// Installs the native host's implementation of signaling a title event.
#[cfg(target_os = "macos")]
pub fn set_event_hook(hook: fn(usize)) {
    let _ = EVENT_HOOK.set(hook);
}

fn set_event(event: usize) {
    #[cfg(windows)]
    // SAFETY: the title passed an event handle.
    unsafe {
        windows_sys::Win32::System::Threading::SetEvent(event as *mut c_void)
    };
    #[cfg(target_os = "macos")]
    if let Some(hook) = EVENT_HOOK.get() {
        hook(event);
    }
    #[cfg(not(any(windows, target_os = "macos")))]
    let _ = event;
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(
        FENCE,
        iid,
        object::is(iid, &FENCE_IIDS).then_some(this),
        out,
    )
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed_with::<Fence>(this, || destroyed(this))
}

/// The fence's last reference went (its memory is freed next): what
/// remembers it by address forgets it first, so a fence made later at the
/// same address starts fresh. Nothing that names it is left (a
/// [`FenceRef`] would have kept it).
fn destroyed(this: This) {
    #[cfg(test)]
    tests::destroyed(this);
    #[cfg(windows)]
    crate::backend::metal_exec::fence_destroyed(this);
    let _ = this;
}

/// A counted reference to one of our fences: `AddRef` when made, `Release`
/// when dropped. Whatever acts on a fence after the title's call returns (a
/// queue's `Signal` or `Wait` on the execution timeline, a signal a waiting
/// queue holds, a signal behind work sent to the card) holds one, so the
/// fence (its memory, and its address as its identity) outlives it.
// Its users are all Windows code (the backend, queues, the host).
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) struct FenceRef(This);

// SAFETY: the reference count is atomic, the value is atomic and the
// waiters are behind a mutex; the reference keeps the object alive.
unsafe impl Send for FenceRef {}
// SAFETY: as above; every method takes `&self`.
unsafe impl Sync for FenceRef {}

#[cfg_attr(not(windows), allow(dead_code))]
impl FenceRef {
    /// Takes a new reference to the fence at `this`.
    ///
    /// # Safety
    ///
    /// `this` is a fence made by [`create`] (a boxed [`Fence`], whose
    /// `Release` is this module's), and the caller holds one of its
    /// references for the whole call, so it is not destroyed meanwhile: the
    /// title's argument during its call, or a `FenceRef` already held.
    pub(crate) unsafe fn new(this: This) -> Self {
        object::add_ref(this);
        FenceRef(this)
    }
    /// The fence's address (the execution timeline's `FenceId`).
    pub(crate) fn address(&self) -> usize {
        self.0 as usize
    }
    pub(crate) fn completed(&self) -> u64 {
        completed(self.0)
    }
    /// [`set`] on the fence this keeps alive.
    pub(crate) fn set(&self, value: u64) {
        set(self.0, value);
    }
}

impl Clone for FenceRef {
    fn clone(&self) -> Self {
        // SAFETY: one of our fences, alive: `self` holds a reference.
        unsafe { FenceRef::new(self.0) }
    }
}

impl Drop for FenceRef {
    fn drop(&mut self) {
        release(self.0);
    }
}

impl std::fmt::Debug for FenceRef {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "FenceRef({:#x})", self.address())
    }
}
pub(crate) extern "system" fn completed(this: This) -> u64 {
    fence(this).value.load(Ordering::Acquire)
}
extern "system" fn set_event_on_completion(this: This, value: u64, event: *mut c_void) -> HRESULT {
    let fence = fence(this);
    let mut waiters = fence.waiters.lock().unwrap_or_else(|e| e.into_inner());
    let current = fence.value.load(Ordering::Acquire);
    if current >= value {
        if !event.is_null() {
            set_event(event as usize);
        }
        return S_OK;
    }
    if event.is_null() {
        // With submissions sent to the card and not waited for
        // (`crate::host::late`) the signal may be behind them: they are
        // settled, which sets it.
        #[cfg(windows)]
        if crate::host::late() {
            drop(waiters);
            crate::host::settle_for_fence();
            if fence.value.load(Ordering::Acquire) >= value {
                return S_OK;
            }
            tracing::warn!(value, "blocking fence wait not implemented");
            return E_NOTIMPL;
        }
        // shortcut: a null event means "block until reached"; nothing can
        // reach it while no GPU work runs, so fail instead of hanging.
        tracing::warn!(value, "blocking fence wait not implemented");
        return E_NOTIMPL;
    }
    waiters.push((value, event as usize));
        {
        let mut w = WAITS.lock().unwrap_or_else(|e| e.into_inner());
        if w.len() >= 4096 {
            w.remove(0);
        }
        w.push(FenceWait {
            fence: this as usize,
            wanted: value,
            current,
            since: std::time::Instant::now(),
        });
    }
    S_OK
}

// The watcher reads snapshots; the fence address is only an identifier.
struct FenceWait {
    fence: usize,
    wanted: u64,
    current: u64,
    since: std::time::Instant,
}

static WAITS: Mutex<Vec<FenceWait>> = Mutex::new(Vec::new());

/// The title's fence waits outstanding for longer than
/// `older` (fence, value wanted, value now, seconds), for the stall watch.
pub(crate) fn cpu_waits(older: std::time::Duration) -> Vec<String> {
    let waits = WAITS.lock().unwrap_or_else(|e| e.into_inner());
    waits
        .iter()
        .filter(|w| w.since.elapsed() >= older)
        .take(8)
        .map(|w| format!("fence {:#x} wants {} has {} for {} s", w.fence, w.wanted, w.current, w.since.elapsed().as_secs()))
        .collect()
}
/// The title's fence waits on the CPU not reached yet: (fence, value
/// wanted), at most 64 (the execution timeline's watchdog asks which
/// fence a title thread waits for).
pub(crate) fn pending_waits() -> Vec<(usize, u64)> {
    WAITS.lock().unwrap_or_else(|e| e.into_inner()).iter().take(64).map(|w| (w.fence, w.wanted)).collect()
}
/// Moves the fence to `value` and sets the events that waited for it. The
/// caller holds a reference for the whole call: the title may see the value
/// (and release its own) before this returns.
pub(crate) fn set(this: This, value: u64) {
    let fence = fence(this);
    let mut waiters = fence.waiters.lock().unwrap_or_else(|e| e.into_inner());
    fence.value.store(value, Ordering::Release);
        WAITS.lock().unwrap_or_else(|e| e.into_inner()).retain_mut(|w| {
        if w.fence != this as usize {
            return true;
        }
        w.current = value;
        w.wanted > value
    });
    waiters.retain(|&(wanted, event)| {
        let reached = wanted <= value;
        if reached {
            set_event(event);
        }
        !reached
    });
}
pub(crate) extern "system" fn signal(this: This, value: u64) -> HRESULT {
    set(this, value);
    #[cfg(windows)]
    crate::backend::metal_exec::cpu_signal(this, value);
    // A queue may have waited for it: what it held runs now.
    #[cfg(any(windows, target_os = "macos"))]
    crate::queue::release_held();
    S_OK
}

extern "system" fn creation_flags(this: This) -> u32 {
    fence(this).flags
}
/// Where the value lives (GPU addresses are CPU addresses).
extern "system" fn gpu_address(this: This) -> u64 {
    (&raw const fence(this).value) as u64
}

/// IUnknown 3, object 4, device child 1, fence 3, fence 1 (2, a console
/// one among them).
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<FENCE, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = completed as *const (); // 0x40
    f[9] = set_event_on_completion as *const (); // 0x48
    f[10] = signal as *const (); // 0x50
    f[11] = creation_flags as *const (); // 0x58
    f[12] = gpu_address as *const (); // 0x60
    Table::new(f)
};

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::object::slot;

    /// Destructions of the fences tests watch, from whatever thread drops
    /// the last reference: (address, watch, value then). A live fence's
    /// address names it alone, so a watch taken while it lives sees its
    /// destruction and no other fence's.
    static WATCHES: Mutex<(u64, Vec<(usize, u64, Option<u64>)>)> = Mutex::new((0, Vec::new()));

    fn watches() -> std::sync::MutexGuard<'static, (u64, Vec<(usize, u64, Option<u64>)>)> {
        WATCHES.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub(super) fn destroyed(this: This) {
        // The memory is still there: the value is read through the fence.
        let value = completed(this);
        if let Some(w) = watches()
            .1
            .iter_mut()
            .find(|w| w.0 == this as usize && w.2.is_none())
        {
            w.2 = Some(value);
        }
    }

    /// A watch on the live fence `f` (the caller holds a reference).
    pub(crate) struct Watch(u64);

    pub(crate) fn watch(f: This) -> Watch {
        let mut w = watches();
        w.0 += 1;
        let id = w.0;
        w.1.push((f as usize, id, None));
        Watch(id)
    }

    impl Watch {
        /// The fence's value when it was destroyed, if it has been.
        pub(crate) fn destroyed(&self) -> Option<u64> {
            watches().1.iter().find(|w| w.1 == self.0).and_then(|w| w.2)
        }
    }

    fn new_fence(initial: u64) -> (This, Watch) {
        let mut f = std::ptr::null();
        assert_eq!(
            create(std::ptr::null(), initial, 0, &FENCE_IIDS[0], &mut f),
            S_OK
        );
        (f, watch(f))
    }

    fn title_add_ref(f: This) -> u32 {
        slot::<extern "system" fn(This) -> u32>(f, 0x08)(f)
    }

    fn title_release(f: This) -> u32 {
        slot::<extern "system" fn(This) -> u32>(f, 0x10)(f)
    }

    // A reference moves to the encoder and completion threads.
    const _: () = {
        const fn send_sync<T: Send + Sync>() {}
        send_sync::<FenceRef>();
    };

    /// `FenceRef` counts as a reference: the title's release is not the last
    /// while one is held, and the last of them destroys the fence once.
    #[test]
    fn fence_refs_count_as_references() {
        let (f, watched) = new_fence(0);
        // SAFETY: a fence just made; the test holds its reference.
        let kept = unsafe { FenceRef::new(f) };
        assert_eq!(kept.address(), f as usize);
        let again = kept.clone();
        assert_eq!(title_add_ref(f), 4, "the title's, two kept, this one");
        assert_eq!(title_release(f), 3);
        drop(again);
        assert_eq!(title_release(f), 1, "the title let go of its own");
        assert_eq!(watched.destroyed(), None, "a kept reference holds it");
        set(f, 7);
        assert_eq!(completed(f), 7, "still usable through the kept reference");
        drop(kept);
        assert_eq!(
            watched.destroyed(),
            Some(7),
            "destroyed by the last reference, before its memory went"
        );
    }

    /// MVI-009 U1: the title sees the value (or its event) and releases its
    /// only reference while the signal's `set` may still be running. A
    /// queued signal holds a `FenceRef` for the whole of it, so the
    /// title's release cannot free the fence underneath.
    #[test]
    fn title_release_after_completion_waits_for_the_signal() {
        let (f, watched) = new_fence(0);
        // SAFETY: as above.
        let signal = unsafe { FenceRef::new(f) };
        set(f, 1);
        // The title polls, sees 1, releases.
        assert_eq!(completed(f), 1);
        assert_eq!(title_release(f), 1);
        assert_eq!(watched.destroyed(), None);
        // `set` would still be touching the fence here; then its op retires.
        drop(signal);
        assert_eq!(watched.destroyed(), Some(1));
    }

    /// The title releases first (a signal still queued): the fence lives
    /// until the queued signal retires, and its hook sees the value.
    #[test]
    fn early_release_is_destroyed_when_the_queued_signal_retires() {
        let (f, watched) = new_fence(3);
        // SAFETY: as above.
        let queued = unsafe { FenceRef::new(f) };
        assert_eq!(title_release(f), 1);
        assert_eq!(watched.destroyed(), None);
        set(f, 4);
        drop(queued);
        assert_eq!(watched.destroyed(), Some(4));
    }

    /// The destroy hook runs once per fence, before the next fence can be
    /// given its address: a fence made right after starts from its own
    /// initial value (and the timeline, told first, from fresh state).
    #[test]
    fn destroy_runs_before_the_address_is_reused() {
        let (a, a_watched) = new_fence(0);
        set(a, 9);
        assert_eq!(title_release(a), 0);
        assert_eq!(a_watched.destroyed(), Some(9));
        let (b, b_watched) = new_fence(0);
        assert_eq!(
            completed(b),
            0,
            "its own initial value, at a's address or not"
        );
        assert_eq!(b_watched.destroyed(), None, "a's destruction is not b's");
        assert_eq!(title_release(b), 0);
        assert_eq!(b_watched.destroyed(), Some(0));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn native_hook_signals_waiting_events() {
        use std::sync::atomic::AtomicUsize;

        static LAST: AtomicUsize = AtomicUsize::new(0);
        set_event_hook(|event| LAST.store(event, Ordering::Relaxed));
        let (fence, _) = new_fence(0);
        let event = std::ptr::without_provenance_mut::<c_void>(23);
        assert_eq!(set_event_on_completion(fence, 2, event), S_OK);
        assert_eq!(LAST.load(Ordering::Relaxed), 0);
        set(fence, 2);
        assert_eq!(LAST.swap(0, Ordering::Relaxed), 23);
        assert_eq!(set_event_on_completion(fence, 2, event), S_OK);
        assert_eq!(LAST.load(Ordering::Relaxed), 23);
        assert_eq!(title_release(fence), 0);
    }

    #[cfg(windows)]
    #[test]
    fn signals_set_waiting_events() {
        use windows_sys::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
        use windows_sys::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

        let mut f = std::ptr::null();
        assert_eq!(create(std::ptr::null(), 1, 0, &FENCE_IIDS[0], &mut f), S_OK);
        assert_eq!(slot::<extern "system" fn(This) -> u64>(f, 0x40)(f), 1);
        // SAFETY: plain auto-reset event.
        let event = unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) };
        assert!(!event.is_null());
        let wait = slot::<extern "system" fn(This, u64, *mut c_void) -> HRESULT>(f, 0x48);
        let signal = slot::<extern "system" fn(This, u64) -> HRESULT>(f, 0x50);
        assert_eq!(wait(f, 5, event), S_OK);
        // SAFETY: a valid event.
        assert_ne!(unsafe { WaitForSingleObject(event, 0) }, WAIT_OBJECT_0);
        assert_eq!(signal(f, 5), S_OK);
        // SAFETY: as above.
        assert_eq!(unsafe { WaitForSingleObject(event, 0) }, WAIT_OBJECT_0);
        assert_eq!(wait(f, 5, event), S_OK, "already reached");
        // SAFETY: as above.
        assert_eq!(unsafe { WaitForSingleObject(event, 0) }, WAIT_OBJECT_0);
        assert_eq!(wait(f, 9, std::ptr::null_mut()), E_NOTIMPL);
        // The title reads the value at the fence's address.
        let at = slot::<extern "system" fn(This) -> u64>(f, 0x60)(f);
        // SAFETY: the fence's value.
        assert_eq!(unsafe { *(at as *const u64) }, 5);
                {
            assert_eq!(wait(f, 9, event), S_OK);
            assert_eq!(signal(f, 7), S_OK);
            let prefix = format!("fence {:#x} wants 9 has 7 ", f as usize);
            assert!(cpu_waits(std::time::Duration::ZERO).iter().any(|line| line.starts_with(&prefix)));
        }
        assert_eq!(slot::<extern "system" fn(This) -> u32>(f, 0x10)(f), 0);
                {
            let waits = WAITS.lock().unwrap_or_else(|e| e.into_inner());
            assert!(!waits.iter().any(|w| w.fence == f as usize));
        }
        // SAFETY: ours.
        unsafe { CloseHandle(event) };
    }
}
