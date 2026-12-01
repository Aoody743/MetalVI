//! What `host_posix`'s memory functions ask of the console memory module
//! (`xmem`), until the native host gets its page pool (MetalVI: Native-Victory
//! routes these to its `xmem_physical`; ours stays Windows-only for now).
//! Nothing here tracks owners or physical-page views: a region is plain
//! Mach VM.

use std::cell::RefCell;

use victory_platform::mem;

thread_local! {
    // T2.1 shim: the active host-call stack. Upstream `xmem_physical` tracks the
    // outermost call plus its title return address; A-5 replaces this with the
    // real implementation. `enter` pushes and the returned guard pops on drop.
    static CALL_STACK: RefCell<Vec<&'static str>> = const { RefCell::new(Vec::new()) };
}

/// Owner tracking (`VICTORY_TRACE_OWNERS` upstream) is not here.
pub(crate) fn tracing_owners() -> bool {
    false
}

/// A host memory call in progress (upstream: for owner tracking).
pub(crate) struct Entered {
    _name: &'static str,
}

pub(crate) fn enter(call: &'static str) -> Entered {
    CALL_STACK.with(|stack| stack.borrow_mut().push(call));
    Entered { _name: call }
}

impl Drop for Entered {
    fn drop(&mut self) {
        CALL_STACK.with(|stack| {
            stack.borrow_mut().pop();
        });
    }
}

/// Name of the host call currently active on this thread (`""` outside one).
pub(crate) fn current_call() -> &'static str {
    CALL_STACK.with(|stack| stack.borrow().last().copied().unwrap_or(""))
}

/// Who made a region (nothing recorded here).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Owner;

impl Owner {
    pub(crate) fn now() -> Owner {
        Owner
    }
}

/// One side of a conflict, for the owner trace upstream.
#[allow(dead_code)]
pub(crate) struct Held {
    pub(crate) what: &'static str,
    pub(crate) owner: Option<Owner>,
    pub(crate) base: usize,
    pub(crate) len: usize,
    pub(crate) pool: usize,
    pub(crate) index: usize,
}

pub(crate) fn freeing(_case: &'static str, _region: &Held) {}

/// `VirtualFree(MEM_DECOMMIT)` of `[base, base + len)`: the pages go back,
/// zeroed, the range stays reserved.
pub(crate) fn decommit(base: usize, len: usize) -> bool {
    // SAFETY: the caller checked the range lies in a region of ours.
    unsafe { mem::decommit(base as *mut u8, len) }.is_ok()
}
