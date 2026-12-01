//! The native macOS path: map a title's PE image into a macOS process with
//! no Windows loader and no Wine, bind its imports against `victory-hle`,
//! and run it.
//!
//! * [`image`] maps, relocates and protects an image (any macOS host);
//! * [`teb`], [`bridge`] and [`run`] run x86-64 title code under Rosetta, in
//!   an x86-64 macOS process: the TEB at `gs:`, static TLS, and the
//!   Windows-to-System V calling-convention bridge;
//! * [`bind`] fills an image's IAT through those bridges.
//!
//! `docs/native-host.md` explains the design and the interfaces other
//! components (the Metal backend, the recompiler) code against.
//!
//! From LakshanSivakumar/Native-Victory-macOS 2681728 `crates/victory-loader/src/native/mod.rs`, GPL-3.0.

pub mod dll;
mod image;
pub mod seh;

pub use image::{NativeImage, TlsTemplate};

#[cfg(target_arch = "aarch64")]
pub mod guest;

#[cfg(target_arch = "x86_64")]
mod bind;
#[cfg(target_arch = "x86_64")]
pub mod bridge;
#[cfg(target_arch = "x86_64")]
pub mod console;
#[cfg(target_arch = "x86_64")]
pub mod dump;
// T2.1 M5: object-lookup exit-on-int3 patch (x86_64/Rosetta). Registered for the
// dispatch breakpoint path; behavioral wiring into seh/dispatch.rs lands with the
// dispatch divergence merge (module + its 6 unit tests compile and pass on x86_64).
#[cfg(target_arch = "x86_64")]
pub(crate) mod lookup_exit;
// T2.1 M10: macOS load-time Rosetta loop scanner (R7/R8/R9/R10/R13); pure decoder,
// scanner and trampoline builders plus its 2 unit tests. The image.rs load-time hook
// (R11, must run before finalize() changes page protection) is deferred to the
// image/dispatch divergence merge; until wired the module is dead-code.
#[cfg(all(target_arch = "x86_64", target_os = "macos"))]
pub(crate) mod rosetta_loops;
// T2.1 M7: exact write watch on a title memory range (#9). Mutually exclusive with
// victory_platform::watch via a CAS owner claim plus the VICTORY_POOL_WATCH opt-in;
// default off, so the platform watch keeps owning SIGSEGV.
#[cfg(all(target_arch = "x86_64", target_os = "macos"))]
pub(crate) mod pool_watch;
#[cfg(target_arch = "x86_64")]
mod run;
#[cfg(target_arch = "x86_64")]
pub mod teb;
#[cfg(target_arch = "x86_64")]
pub mod threadctl;

#[cfg(target_arch = "x86_64")]
pub use bind::bind_imports;
#[cfg(target_arch = "x86_64")]
pub use bridge::{
    bridged_copy_of, bridged_table, call_win64, declare_direct, declare_win64, exit_title_thread,
    expose_object, host_callbacks, is_bridged, is_title_code,
};
#[cfg(target_arch = "x86_64")]
pub use run::{
    attach, attach_dll, disable_thread_calls, register_dll_thread_notices,
    register_thread_callbacks, run_entry, run_entry_with, spawn_title_thread,
    spawn_title_thread_with,
};

#[cfg(target_arch = "aarch64")]
pub use guest::{call_win64, exit_title_thread, is_title_code};
