//! Kernel-style synchronisation objects: events, semaphores and
//! wait-on-address, the three things title threads block on.
//!
//! From LakshanSivakumar/Native-Victory-macOS 2681728 `crates/victory-platform/src/sync.rs`, GPL-3.0.

#[cfg(windows)]
#[path = "win32/sync.rs"]
mod imp;
#[cfg(target_os = "macos")]
#[path = "macos/sync.rs"]
mod imp;

pub use imp::*;
