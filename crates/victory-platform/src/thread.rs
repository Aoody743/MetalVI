//! Threads: start with a chosen stack size, join for an exit code, identify.
//!
//! From LakshanSivakumar/Native-Victory-macOS 2681728 `crates/victory-platform/src/thread.rs`, GPL-3.0.

#[cfg(windows)]
#[path = "win32/thread.rs"]
mod imp;
#[cfg(target_os = "macos")]
#[path = "macos/thread.rs"]
mod imp;

pub use imp::*;
