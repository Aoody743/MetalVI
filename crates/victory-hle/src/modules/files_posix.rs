//! `files` on the native macOS host (MetalVI L3): the drive table and the
//! kernel32/CRT file functions are `host_posix`'s (`host_posix::files`,
//! `host_posix::ucrt`), which map title paths themselves, so nothing is
//! registered here. What other modules use of `files` is kept: [`host!`]
//! (the host's own function by name, here `host_posix`'s) and [`mount`].
//!
//! The Windows `files.rs` also routes reads into title memory past the GPU
//! side's write guards (`kernel_will_write`); there is no such guard on the
//! native host yet.

use std::path::Path;

/// The host's own function: what the import would have been bound to.
macro_rules! host {
    ($dll:literal, $name:literal: $ty:ty) => {{
        static ADDRESS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        let address = *ADDRESS.get_or_init(|| {
            crate::host::function($dll, $name)
                .unwrap_or_else(|| panic!("the host lacks {}!{}", $dll, $name))
        });
        // SAFETY: the host exports this function with this signature.
        unsafe { std::mem::transmute::<usize, $ty>(address) }
    }};
}
#[allow(unused_imports)]
pub(crate) use host;

/// Gives the host folder `root` a drive letter (the same one if it already
/// has one).
pub fn mount(root: &Path) -> Option<char> {
    crate::host_posix::files::mount(root)
}

/// Mounts `root` as drive `letter`, replacing what it held.
pub fn mount_at(letter: char, root: &Path) {
    crate::host_posix::files::mount_at(letter, root)
}
