//! Committed read-write memory for the smoke binaries: `VirtualAlloc` under
//! Wine, Mach VM on the native macOS host (L3 N4). Never freed (one run).

use core::ffi::c_void;

#[cfg(windows)]
pub fn alloc_rw(len: usize) -> *mut c_void {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
    // SAFETY: a fresh allocation.
    unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }
}

#[cfg(target_os = "macos")]
pub fn alloc_rw(len: usize) -> *mut c_void {
    use victory_platform::mem::{self, Protect};
    let len = len.next_multiple_of(mem::page_size());
    // SAFETY: a fresh allocation.
    unsafe { mem::alloc(None, len, Protect::READ_WRITE) }.map_or(std::ptr::null_mut(), |p| p.cast())
}
