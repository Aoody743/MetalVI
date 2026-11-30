//! What `host_posix`'s memory functions ask of the console memory module
//! (`xmem`), until the native host gets its page pool (MetalVI: Native-Victory
//! routes these to its `xmem_physical`; ours stays Windows-only for now).
//! Nothing here tracks owners or physical-page views: a region is plain
//! Mach VM.

use victory_platform::mem;

/// Owner tracking (`VICTORY_TRACE_OWNERS` upstream) is not here.
pub(crate) fn tracing_owners() -> bool {
    false
}

/// A host memory call in progress (upstream: for owner tracking).
pub(crate) struct Entered;

pub(crate) fn enter(_call: &'static str) -> Entered {
    Entered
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
