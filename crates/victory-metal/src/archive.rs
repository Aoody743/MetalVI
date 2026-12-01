//! A pipeline binary archive (`MTLBinaryArchive`, PLAN-NATIVE-METAL P8 / G.1):
//! GPU binaries of pipelines made in one run are kept on disk and looked up
//! in the next, so a cold start does not compile every pipeline again.
//!
//! Every pipeline this crate makes goes through [`create`]: with an archive
//! installed ([`install`]) it is first asked for with
//! `MTLPipelineOptionFailOnBinaryArchiveMiss` (a hit: no compile); a miss
//! makes it again with the archive as the serialization target, which
//! compiles it and adds its functions. [`PipelineArchive::save`] writes the
//! archive (to a temporary file, then renamed over the old one).
//!
//! Lookups are keyed by Metal on the functions and the descriptor, so a
//! changed shader or state simply misses; an OS or GPU compiler update
//! misses too. Nothing here decides when to save: the caller does
//! ([`PipelineArchive::should_save`]).

use std::collections::HashSet;
use std::ffi::CString;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

use crate::sys::{self, obj_handle_t};
use crate::{Device, Error, Object, Pool, Result, error_text};

/// B2: rename attempts before the delete-then-rename fallback, and the base
/// linear backoff between attempts. On Wine a target held by Metal/mmap can
/// make `rename` fail with ERROR_ACCESS_DENIED(5) / SHARING_VIOLATION(32); a
/// short retry plus a delete fallback usually clears it.
const REPLACE_ATTEMPTS: u32 = 5;
const REPLACE_BACKOFF: Duration = Duration::from_millis(20);

/// What a pipeline creation call is given for the archive: copied into the
/// `binary_archives_for_lookup` / `binary_archive_for_serialization` /
/// `fail_on_binary_archive_miss` fields of its info struct.
#[derive(Clone, Copy, Debug)]
pub struct Lookup {
    pub archives: *const obj_handle_t,
    pub count: u8,
    pub serialize: obj_handle_t,
    pub fail_on_miss: bool,
}

impl Lookup {
    /// No archive at all (what every call did before P8).
    pub const NONE: Lookup = Lookup { archives: std::ptr::null(), count: 0, serialize: 0, fail_on_miss: false };
}

/// Counters of one archive (this process).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    /// Pipelines found in the archive (no compile).
    pub hits: u64,
    /// Pipelines compiled and added.
    pub misses: u64,
    /// Pipelines that failed even without the archive (real errors).
    pub failed: u64,
    /// `add*PipelineFunctions` failures the unix side counted (all archives).
    pub add_failures: u64,
    /// Successful saves, and pipelines added since the last one.
    pub saves: u64,
    pub unsaved: u64,
    /// Whether the archive was loaded from an existing file.
    pub loaded: bool,
}

pub struct PipelineArchive {
    object: Object,
    /// More archives looked in after `object` (read-only mode, see
    /// [`PipelineArchive::also_look_in`]).
    extra: Vec<Object>,
    /// The file as this (Windows) process names it, and as Metal does.
    path: PathBuf,
    loaded: bool,
    hits: AtomicU64,
    misses: AtomicU64,
    failed: AtomicU64,
    saves: AtomicU64,
    unsaved: AtomicU64,
    last_save: Mutex<Instant>,
    /// Creations that may add hold it shared; a save holds it exclusively
    /// (Metal does not promise add and serialize may overlap).
    gate: RwLock<()>,
}

// SAFETY: the archive is an Objective-C object handle; Metal binary
// archives may be used from any thread (adds and saves are serialized by
// `gate`).
unsafe impl Send for PipelineArchive {}
unsafe impl Sync for PipelineArchive {}

/// The unix path Metal needs for a path this process uses: `Z:\a\b` (Wine's
/// root drive) or an already-unix `/a/b`. Other drives are not mapped here.
pub fn unix_path(path: &Path) -> Option<String> {
    let s = path.to_str()?;
    if s.starts_with('/') {
        return Some(s.to_owned());
    }
    let b = s.as_bytes();
    if b.len() >= 3 && b[0].eq_ignore_ascii_case(&b'z') && b[1] == b':' && (b[2] == b'\\' || b[2] == b'/') {
        return Some(s[2..].replace('\\', "/"));
    }
    None
}

/// B1: normalize a Windows/Wine default-directory path to the unix form the
/// Metal FFI accepts. `/`-prefixed paths pass through unchanged; Wine's `Z:`
/// root maps to the unix root (same as [`unix_path`]); any other drive
/// (`C:\`, `D:\`, ...) is mapped under `<wineprefix>/drive_<lower-letter>/...`.
/// A non-`Z:` drive without a `wineprefix` returns `None` (the caller must not
/// guess a prefix). This does NOT relax [`unix_path`]/[`c_path`]: those still
/// accept only unix and `Z:` paths, and the `C:\` guard test stays in place.
pub fn dos_to_unix(path: &Path, wineprefix: Option<&Path>) -> Option<String> {
    let s = path.to_str()?;
    if s.starts_with('/') {
        return Some(s.to_owned());
    }
    let b = s.as_bytes();
    if b.len() < 2 || b[1] != b':' {
        return None;
    }
    let drive = b[0].to_ascii_lowercase() as char;
    // Drop the `C:` prefix and any leading slash/backslash, then normalize
    // separators to `/`.
    let rest = s[2..].trim_start_matches(['\\', '/']).replace('\\', "/");
    if drive == 'z' {
        // Wine's Z: drive is the unix root; keep the prior unix_path shape.
        return Some(format!("/{rest}"));
    }
    let prefix = wineprefix?.to_str()?;
    if prefix.is_empty() {
        return None;
    }
    let prefix = prefix.trim_end_matches('/');
    if rest.is_empty() {
        Some(format!("{prefix}/drive_{drive}"))
    } else {
        Some(format!("{prefix}/drive_{drive}/{rest}"))
    }
}

/// The path this (Windows) process can open for a unix or Windows path.
fn windows_path(path: &Path) -> PathBuf {
    match path.to_str() {
        Some(s) if s.starts_with('/') => PathBuf::from(format!("Z:{}", s.replace('/', "\\"))),
        _ => path.to_path_buf(),
    }
}

fn c_path(path: &Path) -> Result<CString> {
    let unix = unix_path(path).ok_or_else(|| Error(format!("{}: not on Wine's Z: drive", path.display())))?;
    CString::new(unix).map_err(|_| Error("archive path has a NUL".into()))
}

fn new_archive(device: &Device, url: Option<&CString>) -> Result<Object> {
    let _pool = Pool::new();
    let mut err = 0;
    // SAFETY: a live device; url is NUL terminated or null (an empty archive).
    let handle = unsafe {
        sys::MTLDevice_newBinaryArchive(device.handle(), url.map_or(std::ptr::null(), |u| u.as_ptr()), &mut err)
    };
    match Object::adopt(handle) {
        Some(object) => {
            if err != 0 {
                // SAFETY: err_out objects come back retained.
                unsafe { sys::NSObject_release(err) };
            }
            Ok(object)
        }
        None => Err(error_text(err, "newBinaryArchive")),
    }
}

impl PipelineArchive {
    /// The archive at `path` (unix or `Z:\` path), loaded when the file is
    /// there and readable, otherwise empty. A file Metal will not load is
    /// moved aside to `<path>.bad`. The second value says why a file that
    /// was there did not load.
    pub fn open(device: &Device, path: &Path) -> Result<(Self, Option<String>)> {
        let path = windows_path(path);
        let mut why = None;
        let mut loaded = false;
        let object = if std::fs::metadata(&path).is_ok_and(|m| m.len() > 0) {
            match new_archive(device, Some(&c_path(&path)?)) {
                Ok(o) => {
                    loaded = true;
                    o
                }
                Err(e) => {
                    why = Some(e.to_string());
                    // B4: move the unreadable file aside with a unique name,
                    // never swallowing the rename error and never piling up
                    // more than one side-car per path in this process launch.
                    sidecar_corrupt_archive(&path, &e);
                    new_archive(device, None)?
                }
            }
        } else {
            c_path(&path)?;
            new_archive(device, None)?
        };
        Ok((
            Self {
                object,
                extra: Vec::new(),
                path,
                loaded,
                hits: AtomicU64::new(0),
                misses: AtomicU64::new(0),
                failed: AtomicU64::new(0),
                saves: AtomicU64::new(0),
                unsaved: AtomicU64::new(0),
                last_save: Mutex::new(Instant::now()),
                gate: RwLock::new(()),
            },
            why,
        ))
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Also looks pipelines up in the archive at `path` (loaded, never
    /// written): several archives filled offline, one per frame package
    /// (adding to a loaded archive and saving it failed with "Invalid
    /// request data"). False if the file did not load.
    pub fn also_look_in(&mut self, device: &Device, path: &Path) -> Result<bool> {
        let path = windows_path(path);
        if !std::fs::metadata(&path).is_ok_and(|m| m.len() > 0) {
            return Ok(false);
        }
        self.extra.push(new_archive(device, Some(&c_path(&path)?))?);
        Ok(true)
    }

    pub fn handle(&self) -> obj_handle_t {
        self.object.handle()
    }

    pub fn stats(&self) -> Stats {
        Stats {
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            failed: self.failed.load(Ordering::Relaxed),
            add_failures: add_failures(),
            saves: self.saves.load(Ordering::Relaxed),
            unsaved: self.unsaved.load(Ordering::Relaxed),
            loaded: self.loaded,
        }
    }

    /// Whether there is something new worth writing: `every` pipelines
    /// added, or any once `after` passed since the last save.
    pub fn should_save(&self, every: u64, after: Duration) -> bool {
        let n = self.unsaved.load(Ordering::Relaxed);
        let elapsed = self.last_save.lock().unwrap_or_else(|e| e.into_inner()).elapsed();
        save_threshold_reached(n, elapsed, every, after)
    }

    /// Writes the archive (temporary file, then renamed over `path`).
    /// Returns the bytes written.
    pub fn save(&self) -> Result<u64> {
        let _gate = self.gate.write().unwrap_or_else(|e| e.into_inner());
        self.save_locked(None)
    }

    /// Save body with the write gate already held. `cancel` is used only by the
    /// bounded exit flush: it is checked immediately before the blocking
    /// serialize FFI and again after it returns, so a timed-out shutdown save
    /// neither starts nor publishes a serialize. Periodic saves pass `None`.
    fn save_locked(&self, cancel: Option<&AtomicBool>) -> Result<u64> {
        let added = self.unsaved.swap(0, Ordering::AcqRel);
        *self.last_save.lock().unwrap_or_else(|e| e.into_inner()) = Instant::now();
        let tmp = self.path.with_extension(format!("tmp{}", std::process::id()));
        let _ = std::fs::remove_file(&tmp);
        let url = c_path(&tmp)?;
        let _pool = Pool::new();
        let mut err = 0;
        // B3: the exit budget expired before we entered the FFI; do not
        // serialize, restore the pending count and drop the temp file.
        if cancel_requested(cancel) {
            self.unsaved.fetch_add(added, Ordering::AcqRel);
            let _ = std::fs::remove_file(&tmp);
            return Err(Error("shutdown save cancelled before serialize".into()));
        }
        // SAFETY: a live archive; url is NUL terminated.
        unsafe { sys::MTLBinaryArchive_serialize(self.handle(), url.as_ptr(), &mut err) };
        if err != 0 {
            self.unsaved.fetch_add(added, Ordering::AcqRel);
            let _ = std::fs::remove_file(&tmp);
            return Err(error_text(err, "MTLBinaryArchive serialize"));
        }
        // B3: the host timed out while the FFI was in flight; do not publish
        // the result. The blocking FFI call itself cannot be interrupted.
        if cancel_requested(cancel) {
            self.unsaved.fetch_add(added, Ordering::AcqRel);
            let _ = std::fs::remove_file(&tmp);
            return Err(Error("shutdown save cancelled after serialize".into()));
        }
        let bytes = std::fs::metadata(&tmp).map(|m| m.len()).unwrap_or(0);
        // B2: retry a locked-target rename with backoff, then delete the target
        // and rename once more. A final failure is logged with errno/kind and
        // returned (never swallowed); the tmp file is removed on every path.
        let replace = atomic_replace_policy(
            || std::fs::rename(&tmp, &self.path),
            || std::fs::remove_file(&self.path),
            |d| std::thread::sleep(d),
            REPLACE_ATTEMPTS,
            REPLACE_BACKOFF,
        );
        if let Err(f) = replace {
            self.unsaved.fetch_add(added, Ordering::AcqRel);
            let _ = std::fs::remove_file(&tmp);
            eprintln!(
                "WARN Metal pipeline archive replace failed path={} tmp={} rename_kind={:?} rename_os={:?} final_kind={:?} final_os={:?} delete_kind={:?} delete_os={:?}: {f}",
                self.path.display(),
                tmp.display(),
                f.last_rename.kind(),
                f.last_rename.raw_os_error(),
                f.final_rename.kind(),
                f.final_rename.raw_os_error(),
                f.delete.as_ref().map(|e| e.kind()),
                f.delete.as_ref().and_then(|e| e.raw_os_error()),
            );
            return Err(Error(format!(
                "rename {} -> {} failed after retry/delete: {f}",
                tmp.display(),
                self.path.display()
            )));
        }
        self.saves.fetch_add(1, Ordering::Relaxed);
        Ok(bytes)
    }

    /// Explicit synchronous save for process exit. No-op when nothing was added
    /// since the last save (idempotent): returns the bytes written, or `0` when
    /// skipped. The backend's exit hook calls this so pipelines added in the
    /// final seconds are not lost; the periodic [`Self::save`] path is unchanged.
    /// Semantic port of Deya012/gta6-macos-metal@1a1903ca `save_pipeline_archives`
    /// and starsix55/rustory-vi@bdb05dea `flush_all`.
    pub fn flush(&self) -> Result<u64> {
        if !flush_needed(self.unsaved.load(Ordering::Relaxed)) {
            return Ok(0);
        }
        self.save()
    }

    /// Bounded, non-blocking normal-exit save. Returns the bytes written on
    /// success, or a [`ShutdownSkip`] reason when the save is deliberately
    /// skipped (or failed). Unlike [`Self::flush`] this never queues behind a
    /// periodic save: if the write lock is held it returns
    /// [`ShutdownSkip::Busy`] immediately, and an archive already larger than
    /// `max_bytes` is skipped to avoid a long serialize on the shutdown path
    /// (the runtime checkpoint already persisted the hot pipelines).
    ///
    /// Semantic port of starsix55/rustory-vi@bdb05dea
    /// `ArchiveSlot::save_for_shutdown` (16 MiB cap + `writing.try_lock`).
    pub fn flush_for_shutdown(
        &self,
        max_bytes: u64,
        cancel: Option<&AtomicBool>,
    ) -> std::result::Result<u64, ShutdownSkip> {
        let unsaved = self.unsaved.load(Ordering::Relaxed);
        let disk_bytes = std::fs::metadata(&self.path).map(|m| m.len()).unwrap_or(0);
        // B3: acquire the write lock once and hold it across the gate decision
        // and the save, eliminating the probe-then-relock TOCTOU. A held lock
        // means a periodic save is in progress -> Busy immediately.
        let _gate = match self.gate.try_write() {
            Ok(guard) => guard,
            Err(_) => return Err(ShutdownSkip::Busy),
        };
        // We own the lock, so the pure decision sees lock_held=false.
        if let Some(skip) = shutdown_skip_reason(unsaved, disk_bytes, max_bytes, false) {
            return Err(skip);
        }
        self.save_locked(cancel).map_err(|e| {
            eprintln!("Metal pipeline archive shutdown save failed: {e}");
            ShutdownSkip::SaveFailed
        })
    }

    /// Makes one pipeline through the archive (see the module docs).
    /// `make(lookup, &mut err)` runs the creation call with `lookup` copied
    /// into its info struct and returns the new (+1) pipeline handle or 0.
    pub fn create(&self, make: &dyn Fn(Lookup, &mut obj_handle_t) -> obj_handle_t, what: &str) -> Result<Object> {
        let archives: Vec<obj_handle_t> = std::iter::once(self.handle()).chain(self.extra.iter().map(Object::handle)).collect();
        let mut err = 0;
        let lookup = Lookup { archives: archives.as_ptr(), count: archives.len().min(255) as u8, serialize: 0, fail_on_miss: true };
        if let Some(pso) = Object::adopt(make(lookup, &mut err)) {
            release_error(err);
            self.hits.fetch_add(1, Ordering::Relaxed);
            return Ok(pso);
        }
        release_error(err);
        let mut err = 0;
        let pso = if read_only() {
            // Look up only: a miss compiles as without an archive.
            make(Lookup::NONE, &mut err)
        } else {
            let _gate = self.gate.read().unwrap_or_else(|e| e.into_inner());
            let add = Lookup { archives: archives.as_ptr(), count: 1, serialize: self.handle(), fail_on_miss: false };
            make(add, &mut err)
        };
        match Object::adopt(pso) {
            Some(pso) => {
                release_error(err);
                let n = self.misses.fetch_add(1, Ordering::Relaxed);
                if !read_only() {
                    self.unsaved.fetch_add(1, Ordering::Relaxed);
                }
                // `VICTORY_METAL_ARCHIVE_TRACE=1`: which pipeline was the
                // n-th added (a failed save names one by its number).
                static TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                if *TRACE.get_or_init(|| std::env::var("VICTORY_METAL_ARCHIVE_TRACE").as_deref() == Ok("1")) {
                    eprintln!("Metal pipeline archive: added n={n} what={what}");
                }
                Ok(pso)
            }
            None => {
                self.failed.fetch_add(1, Ordering::Relaxed);
                Err(error_text(err, what))
            }
        }
    }
}

fn release_error(err: obj_handle_t) {
    if err != 0 {
        // SAFETY: err_out objects come back retained.
        unsafe { sys::NSObject_release(err) };
    }
}

/// How many archive adds the unix side saw fail (0 for an older build).
pub fn add_failures() -> u64 {
    let f = sys::symbol(b"VM_ArchiveAddFailures\0");
    if f.is_null() {
        return 0;
    }
    // SAFETY: msc.h's signature.
    unsafe { core::mem::transmute::<*const core::ffi::c_void, unsafe extern "C" fn() -> u64>(f)() }
}

/// Whether an explicit flush has work to write (the idempotency gate).
fn flush_needed(unsaved: u64) -> bool {
    unsaved > 0
}

/// Pure periodic-save threshold: pending pipelines, and either the count
/// threshold `every` reached or `after` elapsed since the last save. The time
/// branch is the 20 s `MAX_SAVE_DEFER` forced checkpoint: a compile burst that
/// stays under `every` pipelines still persists once `after` passes.
fn save_threshold_reached(unsaved: u64, since_last_save: Duration, every: u64, after: Duration) -> bool {
    unsaved > 0 && (unsaved >= every || since_last_save >= after)
}

/// Why a normal-exit flush was skipped. Mirrors starsix55/rustory-vi@bdb05dea
/// `ArchiveSlot::save_for_shutdown`; the exit path must be non-blocking and
/// bounded because a large archive serialize can collide with the title
/// watchdog.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShutdownSkip {
    /// Nothing was added since the last save.
    Clean,
    /// A periodic save holds the write lock; do not queue behind it at exit.
    Busy,
    /// The on-disk archive is already larger than the shutdown cap; its
    /// serialize would be too slow (the runtime checkpoint kept the hot ones).
    Oversized,
    /// The serialize/rename failed after the gate passed.
    SaveFailed,
}

/// Pure exit-flush gate. `unsaved` is the pending count, `disk_bytes` the
/// current archive file size, `max_bytes` the shutdown cap, `lock_held`
/// whether a save is in progress. Returns `None` when saving may proceed.
/// Order mirrors upstream: clean first, then the non-blocking lock, then size.
pub fn shutdown_skip_reason(
    unsaved: u64,
    disk_bytes: u64,
    max_bytes: u64,
    lock_held: bool,
) -> Option<ShutdownSkip> {
    if unsaved == 0 {
        return Some(ShutdownSkip::Clean);
    }
    if lock_held {
        return Some(ShutdownSkip::Busy);
    }
    if disk_bytes > max_bytes {
        return Some(ShutdownSkip::Oversized);
    }
    None
}

/// Error from the atomic-replace retry policy, carrying the last retry rename
/// error, an optional target-delete error, and the final fallback rename error.
#[derive(Debug)]
struct ReplaceFailure {
    last_rename: std::io::Error,
    delete: Option<std::io::Error>,
    final_rename: std::io::Error,
}

impl std::fmt::Display for ReplaceFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "rename failed: {}", self.last_rename)?;
        if let Some(d) = &self.delete {
            write!(f, "; delete target failed: {d}")?;
        }
        write!(f, "; fallback rename failed: {}", self.final_rename)
    }
}

/// Pure retry/degrade policy for replacing a target with a temp file (B2).
/// `rename` performs one `tmp -> target` rename; `remove_target` deletes a
/// target held by Metal/mmap before the fallback rename; `sleep` is the
/// backoff. The operations are injected so the policy is CPU-testable without
/// touching the filesystem. It retries `attempts` times with linear backoff,
/// then deletes the target and tries the rename once more; `Ok(())` means the
/// target was replaced.
fn atomic_replace_policy(
    mut rename: impl FnMut() -> std::io::Result<()>,
    mut remove_target: impl FnMut() -> std::io::Result<()>,
    mut sleep: impl FnMut(Duration),
    attempts: u32,
    backoff: Duration,
) -> std::result::Result<(), ReplaceFailure> {
    let mut last_rename = None;
    for attempt in 0..attempts {
        match rename() {
            Ok(()) => return Ok(()),
            Err(e) => {
                last_rename = Some(e);
                if attempt + 1 < attempts {
                    sleep(backoff.saturating_mul(attempt + 1));
                }
            }
        }
    }
    let delete = match remove_target() {
        Ok(()) => None,
        Err(e) => Some(e),
    };
    match rename() {
        Ok(()) => Ok(()),
        Err(final_rename) => Err(ReplaceFailure {
            last_rename: last_rename.expect("at least one rename attempt"),
            delete,
            final_rename,
        }),
    }
}

/// B3: read the shutdown cancellation flag. `None` (a periodic save) never
/// cancels. The host sets the flag after its exit-wait budget expires; the save
/// checks it immediately before and after the blocking serialize FFI.
fn cancel_requested(cancel: Option<&AtomicBool>) -> bool {
    cancel.is_some_and(|c| c.load(Ordering::Acquire))
}

/// B4: paths already side-carred in this process launch, so a repeated
/// `open()` of the same corrupt file does not pile up a directory of `.bad`
/// files.
static BAD_SIDED: Mutex<Option<HashSet<PathBuf>>> = Mutex::new(None);

/// Claim the one side-car action for `path` in this launch. Returns `true`
/// only on the first claim; later calls for the same path return `false`.
fn claim_sidecar(handled: &mut HashSet<PathBuf>, path: &Path) -> bool {
    if handled.contains(path) {
        return false;
    }
    handled.insert(path.to_path_buf());
    true
}

/// B4: choose a non-colliding side-car destination for a corrupt archive.
/// The plain `<path>.bad` is preferred when free; otherwise a unique suffix
/// from `suffix(n)` is appended (`<path>.bad-<n>`) until an unused name is
/// found. `exists` and `suffix` are injected so the policy is CPU-testable
/// without touching the filesystem; the returned path never already exists.
fn bad_sidecar_candidate(
    path: &Path,
    exists: impl Fn(&Path) -> bool,
    mut suffix: impl FnMut(u32) -> String,
) -> PathBuf {
    let base = path.with_extension("bad");
    if !exists(&base) {
        return base;
    }
    let mut n = 1u32;
    loop {
        let candidate = path.with_extension(format!("bad-{}", suffix(n)));
        if !exists(&candidate) {
            return candidate;
        }
        n += 1;
    }
}

/// Move an unreadable archive aside (B4). At most one side-car per path per
/// process launch; the destination is unique so an existing `.bad` is never
/// overwritten; any rename failure is logged with kind/raw_os_error instead of
/// being swallowed.
fn sidecar_corrupt_archive(path: &Path, load_error: &dyn std::fmt::Display) {
    let mut guard = BAD_SIDED.lock().unwrap_or_else(|e| e.into_inner());
    let handled = guard.get_or_insert_with(HashSet::new);
    if !claim_sidecar(handled, path) {
        eprintln!(
            "INFO Metal pipeline archive corrupt but already side-carred this launch: {}",
            path.display()
        );
        return;
    }
    let candidate = bad_sidecar_candidate(path, |p| p.exists(), |n| n.to_string());
    match std::fs::rename(path, &candidate) {
        Ok(()) => eprintln!(
            "WARN Metal pipeline archive unreadable, moved aside to {}: {load_error}",
            candidate.display()
        ),
        Err(re) => eprintln!(
            "WARN Metal pipeline archive side-car rename failed src={} dst={} kind={:?} os={:?}: {re}; load error: {load_error}",
            path.display(),
            candidate.display(),
            re.kind(),
            re.raw_os_error(),
        ),
    }
}

static GLOBAL: RwLock<Option<Arc<PipelineArchive>>> = RwLock::new(None);

/// Makes `archive` the one every pipeline of this crate goes through
/// (`None`: none, as before P8).
pub fn install(archive: Option<Arc<PipelineArchive>>) {
    *GLOBAL.write().unwrap_or_else(|e| e.into_inner()) = archive;
}

/// `VICTORY_METAL_ARCHIVE_READONLY=1`: the archive is only looked in; a
/// miss compiles without adding and nothing is saved. For an archive filled
/// offline by one-thread frame-package replays: in game runs every save
/// failed ("cannot pack ... missing 'vertex' stage in pipeline no. N", 11-29
/// runs AR1/AR2) while a replay of the same 783 pipelines saved whole.
pub fn read_only() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    FORCED_READ_ONLY.load(Ordering::Acquire) || *ON.get_or_init(|| std::env::var("VICTORY_METAL_ARCHIVE_READONLY").as_deref() == Ok("1"))
}

static FORCED_READ_ONLY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Makes [`read_only`] true for the process (archives filled offline, such
/// as a directory of `compute-NNN.metalar`). Call before [`install`].
pub fn force_read_only() {
    FORCED_READ_ONLY.store(true, Ordering::Release);
}

/// The installed archive, if any.
pub fn installed() -> Option<Arc<PipelineArchive>> {
    GLOBAL.read().unwrap_or_else(|e| e.into_inner()).clone()
}

/// Explicit process-level save for exit / normal shutdown. Writes the
/// installed archive's pending pipelines synchronously. Returns the number of
/// pipelines still unsaved (`0` means everything was written, or nothing was
/// installed). `budget` is accepted to align with upstream
/// `save_pipeline_archives(Duration)`; phase one ignores it because our FFI
/// `serialize` writes the whole archive in one call (no split/budget queue).
///
/// Semantic port of Deya012/gta6-macos-metal@1a1903ca `save_pipeline_archives`.
/// The upstream `OPEN: Vec<Weak<Archive>>` is unnecessary here: our process
/// holds at most one installed archive in [`GLOBAL`]. The backend exit hook
/// calls this on a bounded thread (see `victory_gpu::backend::metal_archive::flush`).
pub fn save_installed(_budget: Duration) -> usize {
    let Some(archive) = installed() else { return 0 };
    match archive.flush() {
        Ok(_) => 0,
        Err(e) => {
            eprintln!("Metal pipeline archive save_installed failed: {e}");
            archive.stats().unsaved as usize
        }
    }
}

/// One pipeline creation through the installed archive, or straight
/// through without one.
pub(crate) fn create(make: &dyn Fn(Lookup, &mut obj_handle_t) -> obj_handle_t, what: &str) -> Result<Object> {
    match installed() {
        Some(archive) => archive.create(make, what),
        None => {
            let mut err = 0;
            let pso = make(Lookup::NONE, &mut err);
            match Object::adopt(pso) {
                Some(pso) => {
                    release_error(err);
                    Ok(pso)
                }
                None => Err(error_text(err, what)),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;
kernel void twice(device uint* b [[buffer(0)]], uint i [[thread_position_in_grid]]) { b[i] *= 2; }
kernel void thrice(device uint* b [[buffer(0)]], uint i [[thread_position_in_grid]]) { b[i] *= 3; }
kernel void square(device uint* b [[buffer(0)]], uint i [[thread_position_in_grid]]) { b[i] *= b[i]; }
"#;

    /// Run twice (two processes) with `VICTORY_ARCHIVE_TEST` = a `Z:\` path of a file that
    /// does not exist yet: the first run compiles three pipelines (misses) and saves; the
    /// second loads the file and finds all three (hits, no compile).
    #[test]
    #[ignore = "run twice under Wine with VICTORY_ARCHIVE_TEST=<Z: path>"]
    fn archive_hits_across_processes() {
        let Some(path) = std::env::var_os("VICTORY_ARCHIVE_TEST") else { return };
        let _pool = Pool::new();
        let device = Device::first().unwrap();
        let (archive, why) = PipelineArchive::open(&device, Path::new(&path)).unwrap();
        assert!(why.is_none(), "{why:?}");
        let loaded = archive.stats().loaded;
        install(Some(Arc::new(archive)));
        let library = device.library_msl(SOURCE).unwrap();
        let start = Instant::now();
        for f in ["twice", "thrice", "square"] {
            device.compute_pipeline_from_library(&library, f).unwrap();
        }
        let ms = start.elapsed().as_secs_f64() * 1e3;
        let archive = installed().unwrap();
        let s = archive.stats();
        println!("ARCHIVE loaded={loaded} hits={} misses={} failed={} add_failures={} ms={ms:.1}", s.hits, s.misses, s.failed, s.add_failures);
        if loaded {
            assert_eq!((s.hits, s.misses, s.failed), (3, 0, 0));
        } else {
            assert_eq!((s.hits, s.misses, s.failed), (0, 3, 0));
            assert!(archive.should_save(3, Duration::from_secs(3600)));
            let bytes = archive.save().unwrap();
            println!("ARCHIVE saved {bytes} bytes");
            assert!(bytes > 0);
            assert!(!archive.should_save(1, Duration::ZERO));
        }
        install(None);
    }

    #[test]
    fn unix_paths() {
        assert_eq!(unix_path(Path::new(r"Z:\Users\a\c d\x.metalar")).as_deref(), Some("/Users/a/c d/x.metalar"));
        assert_eq!(unix_path(Path::new(r"z:/tmp/x")).as_deref(), Some("/tmp/x"));
        assert_eq!(unix_path(Path::new("/tmp/x")).as_deref(), Some("/tmp/x"));
        assert_eq!(unix_path(Path::new(r"C:\x")), None);
        assert_eq!(windows_path(Path::new("/tmp/a b/x")), PathBuf::from(r"Z:\tmp\a b\x"));
    }

    #[test]
    fn save_installed_without_archive_is_noop_and_flush_gate_is_idempotent() {
        assert!(!flush_needed(0));
        assert!(flush_needed(1));
        // No archive installed in a plain `--lib` test process: exit flush is a no-op.
        assert_eq!(save_installed(Duration::from_secs(3)), 0);
    }

    #[test]
    #[ignore = "needs a real Metal device; run with VICTORY_ARCHIVE_TEST=<Z: path> under Wine/macOS"]
    fn flush_after_compile_is_idempotent() {
        let Some(path) = std::env::var_os("VICTORY_ARCHIVE_TEST") else { return };
        let _pool = Pool::new();
        let device = Device::first().unwrap();
        let (archive, _) = PipelineArchive::open(&device, Path::new(&path)).unwrap();
        install(Some(Arc::new(archive)));
        let library = device.library_msl(SOURCE).unwrap();
        device.compute_pipeline_from_library(&library, "twice").unwrap();
        let archive = installed().unwrap();
        let first = archive.flush().unwrap();
        assert!(first > 0, "the first flush writes the added pipeline");
        let second = archive.flush().unwrap();
        assert_eq!(second, 0, "a second flush after a successful save is a no-op");
        install(None);
    }

    #[test]
    fn save_threshold_needs_pending_and_count_or_time() {
        let after = Duration::from_secs(20);
        // No pending pipelines: never save, even after a long idle.
        assert!(!save_threshold_reached(0, Duration::from_secs(100), 64, after));
        // Pending but below the count and before the 20 s defer: wait.
        assert!(!save_threshold_reached(1, Duration::from_secs(19), 64, after));
        // Count threshold reached.
        assert!(save_threshold_reached(64, Duration::ZERO, 64, after));
        // 20 s forced checkpoint: a small burst persists even under the count.
        assert!(save_threshold_reached(1, Duration::from_secs(20), 64, after));
    }

    #[test]
    fn shutdown_skip_gate_order_and_16mib_boundary() {
        const MAX: u64 = 16 * 1024 * 1024;
        // Nothing pending -> clean even with the lock held or a huge file.
        assert_eq!(shutdown_skip_reason(0, 999, MAX, true), Some(ShutdownSkip::Clean));
        // Pending + lock busy -> busy (checked before size).
        assert_eq!(shutdown_skip_reason(3, 0, MAX, true), Some(ShutdownSkip::Busy));
        // Pending + free lock + over the cap -> oversized.
        assert_eq!(shutdown_skip_reason(3, MAX + 1, MAX, false), Some(ShutdownSkip::Oversized));
        // Exactly at the cap is allowed (the upstream test is strictly greater).
        assert_eq!(shutdown_skip_reason(3, MAX, MAX, false), None);
        // Small file, free lock, pending -> proceed.
        assert_eq!(shutdown_skip_reason(3, 1024, MAX, false), None);
    }

    #[test]
    fn replace_policy_succeeds_on_first_rename_without_delete() {
        let mut renames = 0;
        let mut deletes = 0;
        let mut sleeps = Vec::new();
        let r = atomic_replace_policy(
            || {
                renames += 1;
                Ok(())
            },
            || {
                deletes += 1;
                Ok(())
            },
            |d| sleeps.push(d),
            5,
            Duration::from_millis(20),
        );
        assert!(r.is_ok());
        assert_eq!(renames, 1);
        assert_eq!(deletes, 0, "delete fallback only runs after retries exhaust");
        assert!(sleeps.is_empty());
    }

    #[test]
    fn replace_policy_retries_with_linear_backoff_then_succeeds() {
        let mut renames = 0;
        let mut deletes = 0;
        let mut sleeps = Vec::new();
        let r = atomic_replace_policy(
            || {
                renames += 1;
                // First two attempts hit SHARING_VIOLATION(32), third succeeds.
                if renames < 3 {
                    Err(std::io::Error::from_raw_os_error(32))
                } else {
                    Ok(())
                }
            },
            || {
                deletes += 1;
                Ok(())
            },
            |d| sleeps.push(d),
            5,
            Duration::from_millis(20),
        );
        assert!(r.is_ok(), "{r:?}");
        assert_eq!(renames, 3);
        assert_eq!(deletes, 0);
        assert_eq!(sleeps, vec![Duration::from_millis(20), Duration::from_millis(40)]);
    }

    #[test]
    fn replace_policy_deletes_target_then_renames_after_retries_exhausted() {
        let mut renames = 0;
        let mut deletes = 0;
        let r = atomic_replace_policy(
            || {
                renames += 1;
                // The first three attempts fail (target locked); after the
                // delete fallback the fourth rename succeeds.
                if renames <= 3 {
                    Err(std::io::Error::from_raw_os_error(5))
                } else {
                    Ok(())
                }
            },
            || {
                deletes += 1;
                Ok(())
            },
            |_| {},
            3,
            Duration::from_millis(1),
        );
        assert!(r.is_ok(), "{r:?}");
        assert_eq!(renames, 4, "3 retries + 1 post-delete rename");
        assert_eq!(deletes, 1);
    }

    #[test]
    fn replace_policy_reports_failure_when_post_delete_rename_also_fails() {
        let mut renames = 0;
        let r = atomic_replace_policy(
            || {
                renames += 1;
                Err(std::io::Error::from_raw_os_error(32))
            },
            || Ok(()),
            |_| {},
            2,
            Duration::from_millis(1),
        );
        let f = r.expect_err("final rename fails");
        assert_eq!(renames, 3, "2 retries + 1 final rename");
        assert_eq!(f.last_rename.raw_os_error(), Some(32));
        assert_eq!(f.final_rename.raw_os_error(), Some(32));
        assert!(f.delete.is_none(), "delete succeeded");
    }

    #[test]
    fn replace_policy_records_delete_failure_and_last_rename() {
        let r = atomic_replace_policy(
            || Err(std::io::Error::from_raw_os_error(5)),
            || Err(std::io::Error::from_raw_os_error(13)),
            |_| {},
            1,
            Duration::from_millis(1),
        );
        let f = r.expect_err("rename fails");
        assert_eq!(f.last_rename.raw_os_error(), Some(5));
        assert_eq!(f.delete.as_ref().and_then(|e| e.raw_os_error()), Some(13));
        assert_eq!(f.final_rename.raw_os_error(), Some(5));
    }

    #[test]
    fn shutdown_cancel_predicate_none_and_flag() {
        // Periodic saves pass None and are never cancelled.
        assert!(!cancel_requested(None));
        let flag = AtomicBool::new(false);
        assert!(!cancel_requested(Some(&flag)));
        flag.store(true, Ordering::Release);
        assert!(cancel_requested(Some(&flag)));
    }

    #[test]
    fn bad_sidecar_prefers_plain_bad_when_free() {
        let path = Path::new("/cache/foo.metalar");
        let got = bad_sidecar_candidate(path, |_| false, |n| n.to_string());
        assert_eq!(got, PathBuf::from("/cache/foo.bad"));
    }

    #[test]
    fn bad_sidecar_unique_when_bad_exists_and_never_overwrites() {
        let path = Path::new("/cache/foo.metalar");
        // The plain .bad and .bad-1 already exist on disk; .bad-2 is free.
        let existing: HashSet<PathBuf> = [
            PathBuf::from("/cache/foo.bad"),
            PathBuf::from("/cache/foo.bad-1"),
        ]
        .into_iter()
        .collect();
        let exists = |p: &Path| existing.contains(p);
        let got = bad_sidecar_candidate(path, exists, |n| n.to_string());
        assert_eq!(got, PathBuf::from("/cache/foo.bad-2"));
        assert!(!existing.contains(&got), "must never return an existing destination");
    }

    #[test]
    fn bad_sidecar_skips_every_existing_suffix_until_free() {
        let path = Path::new("/cache/foo.metalar");
        // Base .bad plus .bad-1..=4 all exist; .bad-5 is the first free name.
        let mut existing: HashSet<PathBuf> = [PathBuf::from("/cache/foo.bad")].into_iter().collect();
        for n in 1..=4 {
            existing.insert(PathBuf::from(format!("/cache/foo.bad-{n}")));
        }
        let exists = |p: &Path| existing.contains(p);
        let got = bad_sidecar_candidate(path, exists, |n| format!("{n}"));
        assert_eq!(got, PathBuf::from("/cache/foo.bad-5"));
    }

    #[test]
    fn sidecar_claim_is_once_per_launch_per_path() {
        let mut handled = HashSet::new();
        let p = Path::new("/cache/foo.metalar");
        assert!(claim_sidecar(&mut handled, p));
        assert!(!claim_sidecar(&mut handled, p), "same path only once per launch");
        assert!(claim_sidecar(&mut handled, Path::new("/cache/bar.metalar")));
    }

    #[test]
    fn dos_to_unix_maps_drive_under_wineprefix() {
        let prefix = Path::new("/home/aoody/.wine");
        let got = dos_to_unix(Path::new(r"C:\users\x\AppData\Local"), Some(prefix));
        assert_eq!(
            got.as_deref(),
            Some("/home/aoody/.wine/drive_c/users/x/AppData/Local")
        );
    }

    #[test]
    fn dos_to_unix_lowercases_uppercase_drive_letter() {
        let prefix = Path::new("/w");
        let got = dos_to_unix(Path::new(r"D:\Games\GTA VI"), Some(prefix));
        assert_eq!(got.as_deref(), Some("/w/drive_d/Games/GTA VI"));
    }

    #[test]
    fn dos_to_unix_other_drive_without_prefix_is_none() {
        assert_eq!(dos_to_unix(Path::new(r"C:\users\x"), None), None);
        // A prefix that is empty/unusable also yields None.
        assert_eq!(dos_to_unix(Path::new(r"D:\x"), Some(Path::new(""))), None);
    }

    #[test]
    fn dos_to_unix_keeps_unix_and_z_drive_unchanged() {
        // Already-unix paths pass through even with a prefix present.
        assert_eq!(
            dos_to_unix(Path::new("/home/x/.cache"), Some(Path::new("/w"))).as_deref(),
            Some("/home/x/.cache")
        );
        // Z: maps to the unix root and does not require a prefix.
        assert_eq!(dos_to_unix(Path::new(r"Z:\users\x"), Some(Path::new("/w"))).as_deref(), Some("/users/x"));
        assert_eq!(dos_to_unix(Path::new(r"Z:\a\b"), None).as_deref(), Some("/a/b"));
    }
}
