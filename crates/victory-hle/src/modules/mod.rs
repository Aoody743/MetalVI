//! Implementations, one module per area of the console API.
//!
//! Adding an API: write an `extern "system"` function named exactly like
//! the import, then list it with `hle_export!` in the module's `module()`.
//! Run `victory census` over your titles to see what is still missing.
//!
//! Planned areas (driven by census results, not by completeness):
//! `file` (package paths), `thread` (TLS callbacks for title threads),
//! `xaudio2`, `xstore` stubs.

#[cfg(any(windows, all(target_os = "macos", target_arch = "x86_64")))]
pub mod apu;
pub mod audio;
pub mod d3d12x;
pub mod display;
pub mod dsp;
#[cfg(any(windows, all(target_os = "macos", target_arch = "x86_64")))]
pub mod dstorage;
// T2.1: mac-only private block cache; wired into dstorage's mac branch during B-2 merge.
#[cfg(target_os = "macos")]
mod read_cache;
// T2.1 A-7: fault-stack release history (x86_64/Rosetta); depends on victory_loader
// native::seh::fault_stack (M8). mac+x86_64 only; diagnostic, not registered in all().
#[cfg(all(target_arch = "x86_64", target_os = "macos"))]
pub(crate) mod xmem_released;
#[cfg(windows)]
pub mod files;
#[cfg(all(target_os = "macos", target_arch = "x86_64"))]
#[path = "files_posix.rs"]
pub mod files;
pub mod gameinput;
pub mod kernel;
#[cfg(any(windows, all(target_os = "macos", target_arch = "x86_64")))]
pub mod lifecycle;
#[cfg(windows)]
pub mod media;
#[cfg(any(windows, all(target_os = "macos", target_arch = "x86_64")))]
pub mod net;
pub mod speech;
pub mod rpcrt4;
pub mod storage;
pub mod xasync;
#[cfg(any(windows, all(target_os = "macos", target_arch = "x86_64")))]
pub mod wasapi;
pub mod xg;
pub mod xgame;
pub mod xgameruntime;
pub mod xgamesave;
pub mod xgameui;
#[cfg(windows)]
pub mod xmem;
pub mod xnetworking;
pub mod xpackage;
pub mod xstore;
pub mod xsystem;
pub mod xuser;

use crate::HleModule;

pub(crate) fn all() -> Vec<HleModule> {
    let mut all = vec![
        kernel::module(),
        xgameruntime::module(),
        gameinput::module(),
        d3d12x::module(),
        audio::module(),
        dsp::module(),
        xg::module(),
    ];
    all.push(rpcrt4::module());
    #[cfg(any(windows, all(target_os = "macos", target_arch = "x86_64")))]
    all.push(apu::module());
    #[cfg(windows)]
    all.push(media::module());
    #[cfg(any(windows, all(target_os = "macos", target_arch = "x86_64")))]
    all.push(dstorage::module());
    #[cfg(windows)]
    all.push(files::module());
    #[cfg(any(windows, all(target_os = "macos", target_arch = "x86_64")))]
    all.push(lifecycle::module());
    #[cfg(any(windows, all(target_os = "macos", target_arch = "x86_64")))]
    all.push(net::module());
    #[cfg(windows)]
    all.push(xmem::module());
    #[cfg(all(target_os = "macos", target_arch = "x86_64"))]
    all.push(crate::host_posix::xmem::module());
    #[cfg(windows)]
    all.push(xsystem::module());
    #[cfg(windows)]
    all.push(wasapi::module());
    all
}
