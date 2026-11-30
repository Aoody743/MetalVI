//! What the native macOS host (L3 N4) uses in place of Wine:
//! libvictorymetal.dylib's two native-only entries (not in winemetal.h, so
//! not in the generated [`crate::sys`]).
//!
//! * [`set_event_hook`]: the unix side signals a "Win32 event" when a shared
//!   event reaches a value (`MTLSharedEvent_setWin32EventAtValue`); under Wine
//!   that is `NtSetEvent`, natively it calls this hook with the handle the
//!   host passed.
//! * [`view_from_layer`]: the view-from-HWND call takes the host's
//!   `CAMetalLayer` (Wine asks winemac.drv for an HWND's view).

use core::ffi::c_void;

use crate::sys::{self, obj_handle_t};
use crate::Device;

/// Sets the function the unix side calls with an event handle when a shared
/// event it was given (`MTLSharedEvent_setWin32EventAtValue`) reaches its
/// value; runs on the listener's run-loop thread. False if the library is not
/// the native one.
pub fn set_event_hook(hook: extern "C" fn(handle: *mut c_void)) -> bool {
    let f = sys::symbol(b"WMTSetEventHook\0");
    if f.is_null() {
        return false;
    }
    // SAFETY: the native library's `void WMTSetEventHook(void (*)(void *))`.
    unsafe { core::mem::transmute::<*const c_void, unsafe extern "C" fn(extern "C" fn(*mut c_void))>(f)(hook) };
    true
}

/// Gives `layer` (a `CAMetalLayer`, the host's) `device` and returns it as a
/// view (released on drop, as `ReleaseMetalView` does) and as the layer
/// handle (+1, the caller's to release).
///
/// # Safety
/// `layer` must be a live `CAMetalLayer`.
pub unsafe fn view_from_layer(layer: *mut c_void, device: &Device) -> Option<(MetalView, obj_handle_t)> {
    let f = sys::symbol(b"CreateMetalViewFromLayer\0");
    if f.is_null() {
        return None;
    }
    let mut out = 0;
    // SAFETY: the native library's
    // `obj_handle_t CreateMetalViewFromLayer(void *, obj_handle_t, obj_handle_t *)`.
    let view = unsafe {
        core::mem::transmute::<*const c_void, unsafe extern "C" fn(*mut c_void, obj_handle_t, *mut obj_handle_t) -> obj_handle_t>(f)(
            layer,
            device.handle(),
            &mut out,
        )
    };
    (view != 0).then_some((MetalView(view), out))
}

/// A view made by [`view_from_layer`].
pub struct MetalView(obj_handle_t);

impl MetalView {
    pub fn handle(&self) -> obj_handle_t {
        self.0
    }
}

impl Drop for MetalView {
    fn drop(&mut self) {
        // SAFETY: a view of ours.
        unsafe { sys::ReleaseMetalView(self.0) }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::{Duration, Instant};

    use super::*;
    use crate::Pool;
    use crate::events::SharedEvent;

    #[link(name = "objc")]
    unsafe extern "C" {
        fn objc_getClass(name: *const u8) -> *mut c_void;
        fn sel_registerName(name: *const u8) -> *mut c_void;
        fn objc_msgSend();
    }

    /// `[[cls alloc] init]`-style zero-argument message.
    unsafe fn send0(obj: *mut c_void, sel: &[u8]) -> *mut c_void {
        // SAFETY: a zero-argument message returning an object; the caller
        // names one the receiver answers.
        unsafe {
            let f: unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void =
                core::mem::transmute(objc_msgSend as *const ());
            f(obj, sel_registerName(sel.as_ptr()))
        }
    }

    static SEEN: AtomicUsize = AtomicUsize::new(0);

    extern "C" fn hook(handle: *mut c_void) {
        SEEN.store(handle as usize, Ordering::SeqCst);
    }

    /// The shared event's value reaches what the host asked for, and the
    /// unix side calls the host's hook with the host's handle (in place of
    /// `NtSetEvent`).
    #[test]
    #[ignore = "requires Metal"]
    fn a_shared_event_value_calls_the_hosts_event_hook() {
        crate::require_metal!();
        let _pool = Pool::new();
        let device = Device::first().unwrap();
        assert!(set_event_hook(hook), "not the native library");
        let event = SharedEvent::new(&device).unwrap();
        // SAFETY: plain calls of the native library.
        let listener = unsafe { sys::SharedEventListener_create() };
        assert_ne!(listener, 0);
        let runner = std::thread::spawn(move || {
            // SAFETY: runs the listener's run loop until it is destroyed.
            unsafe { sys::SharedEventListener_start(listener) }
        });
        let token = 0x5EED_0001usize as *mut c_void;
        // SAFETY: a live event and listener; the token is only passed back.
        unsafe { sys::MTLSharedEvent_setWin32EventAtValue(event.handle(), listener, token, 3) };
        event.signal(3);
        let t = Instant::now();
        while SEEN.load(Ordering::SeqCst) != token as usize && t.elapsed() < Duration::from_secs(5) {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(SEEN.load(Ordering::SeqCst), token as usize, "hook not called");
        // SAFETY: the listener started above.
        unsafe { sys::SharedEventListener_destroy(listener) };
        runner.join().unwrap();
    }

    /// A `CAMetalLayer` made here (no window) becomes the view and layer of
    /// the device, as an HWND does under Wine.
    #[test]
    #[ignore = "requires Metal"]
    fn a_ca_metal_layer_becomes_the_view_and_layer() {
        crate::require_metal!();
        let _pool = Pool::new();
        let device = Device::first().unwrap();
        // SAFETY: CAMetalLayer answers new; QuartzCore is linked by the library.
        let layer = unsafe { send0(objc_getClass(c"CAMetalLayer".as_ptr().cast()), b"new\0") };
        assert!(!layer.is_null());
        // SAFETY: a live CAMetalLayer.
        let (view, out) = unsafe { view_from_layer(layer, &device) }.expect("view");
        assert_eq!(view.handle(), layer as obj_handle_t);
        assert_eq!(out, layer as obj_handle_t);
        // SAFETY: `device` is a property of CAMetalLayer.
        let got = unsafe { send0(layer, b"device\0") };
        assert_eq!(got as obj_handle_t, device.handle());
        drop(crate::Object::adopt(out));
        drop(view);
        // SAFETY: our +1 from `new`.
        unsafe { send0(layer, b"release\0") };
    }
}
