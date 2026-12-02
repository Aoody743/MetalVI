//! D3D12.X on host D3D12.
//!
//! D3D12.X records commands from code inlined into the title, which writes
//! packets into the command list while its put pointer is below a limit and
//! calls the list's method otherwise. Our lists keep the limits at zero, so
//! every command arrives here as a call, to be run on host D3D12. The
//! title's GPU addresses are CPU addresses (console memory is unified).
//!
//! [`device`] is the device object titles create, [`dxgi`] its adapter side,
//! [`resource`] heaps and resources, [`fence`] fences, [`queue`] command
//! queues, [`list`] command allocators and lists, [`descriptor`]
//! descriptor heaps, [`root`] root signatures, [`query`] query heaps,
//! [`signature`] command signatures, [`pipeline`] pipeline states,
//! [`frame`] frame pacing, [`object`] what all console graphics objects
//! share, [`console`] which console model the title sees. Planned:
//! `present` (swap chain).

#[cfg(all(windows, feature = "diagnostics"))]
mod capture;
pub(crate) mod backend;
#[cfg(target_os = "macos")]
pub use backend::metal_native::set_native_present_layer;
pub mod clock;
pub mod console;
#[cfg(all(windows, feature = "diagnostics"))]
mod copystat;
#[cfg(all(windows, feature = "diagnostics"))]
mod dsvlog;
pub mod descriptor;
mod descriptor_core;
pub mod device;
#[cfg(any(windows, test))]
mod dispatch_dims;
mod exposure_rate;
#[cfg(windows)]
mod draw;
pub mod dxgi;
pub mod fence;
pub mod frame;
// T3.1 phase 1: CPU BVH rehydration expansion core + BM copy-trace classifier.
// Pure-CPU modules; live rehydrate/trace hooks are wired only after T2.4.
mod hwrt;
#[cfg(windows)]
mod fx;
#[cfg(windows)]
mod host;
#[cfg(windows)]
mod indirect;
#[cfg(windows)]
mod inplace;
pub mod list;
pub mod object;
pub mod pipeline;
#[cfg(windows)]
mod primitive;
pub mod query;
pub mod queue;
mod record;
mod read_marks;
pub mod resource;
pub(crate) mod sink;
pub mod root;
#[cfg(windows)]
mod sampler;
#[cfg(windows)]
pub mod shader_cache;
#[cfg(windows)]
mod memory;
#[cfg(windows)]
mod shadow;
pub mod signature;
// VICTORY_SLOT_GROUP semantic port (pragyaangaur #918); pure-std module so
// its unit tests run on every target. The scheduler hook is windows-only
// (draw.rs), but the layer itself is target-independent.
mod slot_group;
mod state;
#[cfg(windows)]
mod texture;
#[cfg(windows)]
mod watch;

#[cfg(windows)]
pub use backend::watch::on_stall;
#[cfg(windows)]
pub use host::on_failure;
#[cfg(windows)]
pub use backend::metal_warm;
#[cfg(windows)]
pub use backend::metal_defaults::metal_by_default;
#[cfg(windows)]
pub use backend::metal::{set_physical_alias, set_physical_mirror};
#[cfg(windows)]
pub use backend::metal_mirrors::set_mirror_lifecycle;
#[cfg(windows)]
pub use backend::metal::{title_memory_persistent, title_memory_persistent_gone};

/// T1.2: bounded, idempotent, gated process-exit save of the Metal pipeline
/// archive. The backend singleton is never dropped, so the host calls this on
/// its normal exit path; it must not be wired to the circuit-breaker `stop()`
/// / `stop_submissions` (the upstream `tripped()` path skips the flush).
#[cfg(any(windows, target_os = "macos"))]
pub fn flush_pipeline_archive() {
    backend::metal_archive::flush_for_shutdown();
}

/// Opens the same Metal archive used by the graphics backend on macOS.
#[cfg(target_os = "macos")]
pub fn open_native_pipeline_archive(device: &victory_metal::Device, cache_dir: &std::path::Path) {
    backend::metal_archive::open_at(device, Some(cache_dir));
}

#[cfg(all(windows, feature = "diagnostics"))]
pub fn present_count() -> u64 {
    queue::presented()
}

#[cfg(all(windows, feature = "diagnostics"))]
pub fn stall_locks() -> Vec<(&'static str, usize)> {
    let mut locks = vec![
        ("shadow.BUFFERS", shadow::buffers_lock_address()),
        ("watch.GUARDS", watch::guards_lock_address()),
    ];
    locks.extend(backend::metal::stall_locks());
    locks
}

/// Set by the runtime: notes our own writes into title memory (address,
/// bytes, kind: 1 a bottom-of-pipe write) for its crash reports
/// (`victory_loader::writelog`).
pub static WRITE_NOTE: std::sync::OnceLock<fn(usize, usize, u8)> = std::sync::OnceLock::new();

pub(crate) fn note_write(at: usize, len: usize, kind: u8) {
    // And for the texture ownership judge (P5; nothing unless it is on).
    #[cfg(windows)]
    {
        use backend::metal_texown::{Kind, note};
        note(if kind == 1 { Kind::BottomOfPipe } else { Kind::HostCopy }, at, len);
    }
    if let Some(note) = WRITE_NOTE.get() {
        note(at, len, kind);
    }
}
/// The runtime gave the title fresh memory at `[at, at + len)` (a new
/// allocation, perhaps where a released resource was): for the texture
/// ownership judge (P5, `VICTORY_METAL_TEXOWN=shadow`; nothing otherwise).
#[cfg(windows)]
pub fn title_memory_allocated(at: usize, len: usize) {
    backend::metal_texown::note(backend::metal_texown::Kind::Reuse, at, len);
}

#[cfg(windows)]
pub use inplace::{title_memory_freeing, title_memory_section, title_memory_view};
#[cfg(windows)]
pub use watch::{
    Remapping, fault_tracking, note_memory_changed, title_memory_reading, title_memory_reading_range,
    title_memory_remapped, title_memory_remapping, title_memory_remapping_range,
    writing as kernel_will_write,
};

/// A whole file, read without asking for its size or other metadata.
/// `std::fs::read` and `read_to_end` call `File::metadata()`, which Wine
/// answers with `NtQueryVolumeInformationFile`: an ioctl to its mount
/// manager whose completion runs as a system APC inside Wine's virtual
/// memory lock. Under Rosetta a thread was paused there by SIGUSR1 with the
/// lock held, and every other thread then waited on it for good: the game
/// froze right after a pipeline worker looked up a cached shader. From
/// VIctory for macOS (pragyaangaur/VIctory-macOS #72, GPL-3.0).
pub fn read_file(path: &std::path::Path) -> std::io::Result<Vec<u8>> {
    use std::io::Read;
    let mut file = std::fs::File::open(path)?;
    let mut out = Vec::new();
    let mut chunk = vec![0u8; 1 << 16];
    loop {
        match file.read(&mut chunk) {
            Ok(0) => return Ok(out),
            Ok(n) => out.extend_from_slice(&chunk[..n]),
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
}

/// Makes a folder without asking for an existing one's metadata (which
/// `create_dir_all` does, see [`read_file`]). VIctory for macOS #75.
pub fn make_dir(dir: &std::path::Path) -> std::io::Result<()> {
    match std::fs::create_dir(dir) {
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => std::fs::create_dir_all(dir),
        made => made,
    }
}

#[cfg(test)]
mod read_file_tests {
    #[test]
    fn whole_files_come_back_unchanged() {
        let dir = tempfile::tempdir().unwrap();
        for len in [0usize, 1, 65_535, 65_536, 65_537, 300_000] {
            let path = dir.path().join(format!("f{len}"));
            let data: Vec<u8> = (0..len).map(|i| (i * 7) as u8).collect();
            std::fs::write(&path, &data).unwrap();
            assert_eq!(super::read_file(&path).unwrap(), data, "{len} bytes");
        }
        assert!(super::read_file(&dir.path().join("missing")).is_err());
        let sub = dir.path().join("a").join("b");
        super::make_dir(&sub).unwrap();
        super::make_dir(&sub).unwrap();
        assert!(sub.is_dir());
    }
}
