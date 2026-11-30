//! `VICTORY_AUDIO_VOLUME=0`: the title's own sound is silenced, nothing else.
//!
//! The title's XAudio2 is linked into it; it plays through WASAPI, which it
//! reaches with `CoCreateInstance(MMDeviceEnumerator)`. With the switch at
//! `0`, the objects along that path (enumerator → device → audio client →
//! render client) get a method table of their own in which
//! `IAudioRenderClient::ReleaseBuffer` adds `AUDCLNT_BUFFERFLAGS_SILENT`.
//! The title keeps its audio device and its timing (without a device it
//! stops at the title screen), and the rest of the host's sound is
//! untouched. Any other value, or unset: `CoCreateInstance` is the host's
//! own call with nothing changed.
//!
//! On the native macOS host the audio objects are `host_posix`'s, which ask
//! [`muted`] themselves (`host_posix::wasapi`), so nothing is registered.
#![cfg_attr(not(windows), allow(dead_code))]

use std::ffi::c_void;
use std::sync::OnceLock;

use crate::{HleExport, HleModule};

type HResult = i32;
const E_FAIL: HResult = 0x8000_4005_u32 as i32;
const AUDCLNT_BUFFERFLAGS_SILENT: u32 = 0x2;

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Guid(u32, u16, u16, [u8; 8]);

const CLSID_MM_DEVICE_ENUMERATOR: Guid =
    Guid(0xBCDE_0395, 0xE52F, 0x467C, [0x8E, 0x3D, 0xC4, 0x57, 0x92, 0x91, 0x69, 0x2E]);
const IID_AUDIO_CLIENTS: [Guid; 3] = [
    Guid(0x1CB9_AD4C, 0xDBFA, 0x4C32, [0xB1, 0x78, 0xC2, 0xF5, 0x68, 0xA7, 0x03, 0xB2]),
    Guid(0x7267_78CD, 0xF60A, 0x4EDA, [0x82, 0xDE, 0xE4, 0x76, 0x10, 0xCD, 0x78, 0xAA]),
    Guid(0x7ED4_EE07, 0x8E67, 0x4CD4, [0x8C, 0x1A, 0x2B, 0x7A, 0x59, 0x87, 0xAD, 0x42]),
];
const IID_AUDIO_RENDER_CLIENT: Guid =
    Guid(0xF294_ACFC, 0x3146, 0x4483, [0xA7, 0xBF, 0xAD, 0xDC, 0xA7, 0xC2, 0x60, 0xE2]);

/// Method numbers (IUnknown's three come first).
mod slot {
    pub const ENUM_ENDPOINTS: usize = 3; // IMMDeviceEnumerator, of 8
    pub const DEFAULT_ENDPOINT: usize = 4;
    pub const GET_DEVICE: usize = 5;
    pub const COLLECTION_ITEM: usize = 4; // IMMDeviceCollection, of 5
    pub const ACTIVATE: usize = 3; // IMMDevice, of 7
    pub const GET_SERVICE: usize = 14; // IAudioClient, of 15
    pub const RELEASE_BUFFER: usize = 4; // IAudioRenderClient, of 5
}

pub(crate) fn muted() -> bool {
    static MUTED: OnceLock<bool> = OnceLock::new();
    *MUTED.get_or_init(|| parse(&std::env::var("VICTORY_AUDIO_VOLUME").unwrap_or_default()))
}

/// Only `0` (any spelling of zero) mutes.
fn parse(v: &str) -> bool {
    v.trim().parse::<f32>().is_ok_and(|level| level == 0.0)
}

/// Gives `object` (a COM object: its first word is its method table) a
/// copy of its table with entry `at` replaced by `to`, and returns the
/// entry it replaced. None when that entry already is `to` (the object was
/// handed out before): nothing changes.
///
/// # Safety
/// `object` must be a live COM object whose table has at least `methods`
/// entries. The copy is leaked: the object may outlive any owner here.
unsafe fn redirect(object: *mut c_void, methods: usize, at: usize, to: usize) -> Option<usize> {
    // SAFETY: per the contract.
    unsafe {
        let table = *(object as *const *const usize);
        let mut copy: Vec<usize> = std::slice::from_raw_parts(table, methods).to_vec();
        if copy[at] == to {
            return None;
        }
        let original = copy[at];
        copy[at] = to;
        *(object as *mut *const usize) = Box::leak(copy.into_boxed_slice()).as_ptr();
        Some(original)
    }
}

/// One redirected method: its host original (the first one seen; one
/// implementation per interface in the process).
struct Hook(OnceLock<usize>);

impl Hook {
    const fn new() -> Self {
        Hook(OnceLock::new())
    }

    /// # Safety
    /// As [`redirect`]; `object` may be null.
    unsafe fn install(&self, object: *mut c_void, methods: usize, at: usize, to: *const ()) {
        if object.is_null() {
            return;
        }
        // SAFETY: per the contract.
        if let Some(original) = unsafe { redirect(object, methods, at, to as usize) } {
            let _ = self.0.set(original);
        }
    }

    fn original(&self) -> Option<usize> {
        self.0.get().copied()
    }
}

static DEFAULT_ENDPOINT: Hook = Hook::new();
static GET_DEVICE: Hook = Hook::new();
static ENUM_ENDPOINTS: Hook = Hook::new();
static COLLECTION_ITEM: Hook = Hook::new();
static ACTIVATE: Hook = Hook::new();
static GET_SERVICE: Hook = Hook::new();
static RELEASE_BUFFER: Hook = Hook::new();

unsafe fn hook_device(device: *mut c_void) {
    // SAFETY: a device the host just returned.
    unsafe { ACTIVATE.install(device, 7, slot::ACTIVATE, activate as *const ()) };
}

#[allow(non_snake_case)]
unsafe extern "system" fn CoCreateInstance(
    clsid: *const Guid,
    outer: *mut c_void,
    context: u32,
    iid: *const Guid,
    out: *mut *mut c_void,
) -> HResult {
    type F = unsafe extern "system" fn(*const Guid, *mut c_void, u32, *const Guid, *mut *mut c_void) -> HResult;
    static REAL: OnceLock<Option<usize>> = OnceLock::new();
    let Some(real) = *REAL.get_or_init(|| crate::host::function("ole32.dll", "CoCreateInstance")) else {
        return E_FAIL;
    };
    // SAFETY: the host's call with the title's arguments.
    let hr = unsafe { std::mem::transmute::<usize, F>(real)(clsid, outer, context, iid, out) };
    // SAFETY: on success `out` holds the object; `clsid` is the title's.
    unsafe {
        if hr >= 0 && muted() && !clsid.is_null() && *clsid == CLSID_MM_DEVICE_ENUMERATOR && !out.is_null() {
            let e = *out;
            DEFAULT_ENDPOINT.install(e, 8, slot::DEFAULT_ENDPOINT, default_endpoint as *const ());
            GET_DEVICE.install(e, 8, slot::GET_DEVICE, get_device as *const ());
            ENUM_ENDPOINTS.install(e, 8, slot::ENUM_ENDPOINTS, enum_endpoints as *const ());
        }
    }
    hr
}

unsafe extern "system" fn default_endpoint(this: *mut c_void, flow: u32, role: u32, out: *mut *mut c_void) -> HResult {
    type F = unsafe extern "system" fn(*mut c_void, u32, u32, *mut *mut c_void) -> HResult;
    let Some(f) = DEFAULT_ENDPOINT.original() else { return E_FAIL };
    // SAFETY: the host's method; on success `out` holds a device.
    unsafe {
        let hr = std::mem::transmute::<usize, F>(f)(this, flow, role, out);
        if hr >= 0 && !out.is_null() {
            hook_device(*out);
        }
        hr
    }
}

unsafe extern "system" fn get_device(this: *mut c_void, id: *const u16, out: *mut *mut c_void) -> HResult {
    type F = unsafe extern "system" fn(*mut c_void, *const u16, *mut *mut c_void) -> HResult;
    let Some(f) = GET_DEVICE.original() else { return E_FAIL };
    // SAFETY: as above.
    unsafe {
        let hr = std::mem::transmute::<usize, F>(f)(this, id, out);
        if hr >= 0 && !out.is_null() {
            hook_device(*out);
        }
        hr
    }
}

unsafe extern "system" fn enum_endpoints(this: *mut c_void, flow: u32, mask: u32, out: *mut *mut c_void) -> HResult {
    type F = unsafe extern "system" fn(*mut c_void, u32, u32, *mut *mut c_void) -> HResult;
    let Some(f) = ENUM_ENDPOINTS.original() else { return E_FAIL };
    // SAFETY: as above; on success `out` holds a device collection.
    unsafe {
        let hr = std::mem::transmute::<usize, F>(f)(this, flow, mask, out);
        if hr >= 0 && !out.is_null() {
            COLLECTION_ITEM.install(*out, 5, slot::COLLECTION_ITEM, collection_item as *const ());
        }
        hr
    }
}

unsafe extern "system" fn collection_item(this: *mut c_void, n: u32, out: *mut *mut c_void) -> HResult {
    type F = unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> HResult;
    let Some(f) = COLLECTION_ITEM.original() else { return E_FAIL };
    // SAFETY: as above.
    unsafe {
        let hr = std::mem::transmute::<usize, F>(f)(this, n, out);
        if hr >= 0 && !out.is_null() {
            hook_device(*out);
        }
        hr
    }
}

unsafe extern "system" fn activate(
    this: *mut c_void,
    iid: *const Guid,
    context: u32,
    params: *const c_void,
    out: *mut *mut c_void,
) -> HResult {
    type F = unsafe extern "system" fn(*mut c_void, *const Guid, u32, *const c_void, *mut *mut c_void) -> HResult;
    let Some(f) = ACTIVATE.original() else { return E_FAIL };
    // SAFETY: as above; an audio client when `iid` names one.
    unsafe {
        let hr = std::mem::transmute::<usize, F>(f)(this, iid, context, params, out);
        if hr >= 0 && !out.is_null() && !iid.is_null() && IID_AUDIO_CLIENTS.contains(&*iid) {
            GET_SERVICE.install(*out, 15, slot::GET_SERVICE, get_service as *const ());
        }
        hr
    }
}

unsafe extern "system" fn get_service(this: *mut c_void, iid: *const Guid, out: *mut *mut c_void) -> HResult {
    type F = unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HResult;
    let Some(f) = GET_SERVICE.original() else { return E_FAIL };
    // SAFETY: as above; a render client when `iid` names one.
    unsafe {
        let hr = std::mem::transmute::<usize, F>(f)(this, iid, out);
        if hr >= 0 && !out.is_null() && !iid.is_null() && *iid == IID_AUDIO_RENDER_CLIENT {
            RELEASE_BUFFER.install(*out, 5, slot::RELEASE_BUFFER, release_buffer as *const ());
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::info!("audio: the title's sound is muted (VICTORY_AUDIO_VOLUME=0)"));
        }
        hr
    }
}

unsafe extern "system" fn release_buffer(this: *mut c_void, frames: u32, flags: u32) -> HResult {
    type F = unsafe extern "system" fn(*mut c_void, u32, u32) -> HResult;
    let Some(f) = RELEASE_BUFFER.original() else { return E_FAIL };
    // SAFETY: the host's method; the buffer it hands back is played as silence.
    unsafe { std::mem::transmute::<usize, F>(f)(this, frames, flags | AUDCLNT_BUFFERFLAGS_SILENT) }
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "wasapi",
        dlls: &["api-ms-win-core-com-l1-1-0.dll", "ole32.dll"],
        exports: vec![HleExport { name: "CoCreateInstance", address: CoCreateInstance as *const () as usize }],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_zero_mutes() {
        assert!(parse("0"));
        assert!(parse(" 0.0 "));
        assert!(!parse(""));
        assert!(!parse("0.5"));
        assert!(!parse("1"));
        assert!(!parse("off"));
    }

    /// A fake COM object: the redirect changes only this object's table,
    /// and a second redirect of the same entry changes nothing.
    #[test]
    fn redirect_replaces_one_entry_of_this_object_once() {
        static TABLE: [usize; 4] = [10, 11, 12, 13];
        let mut a: *const usize = TABLE.as_ptr();
        let b: *const usize = TABLE.as_ptr();
        // SAFETY: `a` is a pointer-sized object whose table has 4 entries.
        unsafe {
            assert_eq!(redirect((&raw mut a).cast(), 4, 2, 99), Some(12));
            assert_eq!(redirect((&raw mut a).cast(), 4, 2, 99), None);
            assert_eq!(std::slice::from_raw_parts(a, 4), &[10, 11, 99, 13]);
            assert_eq!(std::slice::from_raw_parts(b, 4), &[10, 11, 12, 13]);
        }
    }
}
