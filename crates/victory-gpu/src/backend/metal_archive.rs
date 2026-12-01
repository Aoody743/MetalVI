//! The Metal backend's pipeline binary archive (PLAN-NATIVE-METAL P8 / T1.2):
//! opened when the backend starts, saved every so often while pipelines are
//! being added, and flushed on normal process exit, so the next run finds the
//! GPU binaries instead of compiling.
//!
//! `VICTORY_METAL_ARCHIVE` (default ON when unset/empty):
//! - unset or empty: `<metal cache dir>/pipelines-<device>-<hash>.metalar`
//!   (the directory of `VICTORY_METAL_CACHE`, else `<VICTORY_CACHE_DIR>/metal`,
//!   else the platform user cache `victory/cache/metal`);
//! - `0`: explicitly off;
//! - `1`: the default path (same as unset);
//! - anything else: that file (`Z:\...` or a unix path), or a directory:
//!   every `*.metalar` in it, looked in only (read-only, nothing saved).
//!
//! `VICTORY_NO_PIPELINE_ARCHIVE=1` is the highest-priority kill switch: the
//! archive is off regardless of `VICTORY_METAL_ARCHIVE`.
//!
//! `VICTORY_METAL_ARCHIVE_READONLY=1` forces read-only lookup for a file;
//! `VICTORY_METAL_ARCHIVE_SAVE_EVERY` (default 64) pipelines added, or any added
//! and `VICTORY_METAL_ARCHIVE_SAVE_SECS` (default 20) passed, start a save on a
//! thread of its own. `VICTORY_METAL_ARCHIVE_TRACE=1` traces per-pipeline adds in
//! the metal crate. The normal-exit flush (`flush_for_shutdown`) is bounded,
//! idempotent and gated (non-blocking try-lock + 16 MiB size cap).
//!
//! Semantic port of Deya012/gta6-macos-metal@1a1903ca (default-on, device
//! identity, directory retention, exit save) and starsix55/rustory-vi@bdb05dea
//! (shutdown flush). The upstream objc2 pending-add queue / split writer /
//! compile deadline are not ported: our FFI adds pipelines during PSO creation
//! via `binary_archive_for_serialization` and `serialize` writes the whole
//! archive in one call.

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant, SystemTime};

use victory_metal::Device;
use victory_metal::archive::{self, PipelineArchive, ShutdownSkip};

/// Schema tag folded into the default file identity. Bump when the on-disk
/// archive layout changes incompatibly (old files are then ignored, not deleted).
const ARCHIVE_SCHEMA: &str = "metal-pipeline-v1";

/// Directory load caps for a read-only directory of archive parts, ported
/// semantically from Deya012@1a1903ca (`MAX_ARCHIVE_BYTES` / `MAX_ARCHIVE_FILES`
/// / `BIG_ARCHIVE_BYTES`). Selection only decides which files to load; a
/// directory is never deleted (read-only mode).
const MAX_ARCHIVE_BYTES: u64 = 2 * 1024 * 1024 * 1024;
const MAX_ARCHIVE_FILES: usize = 64;
const BIG_ARCHIVE_BYTES: u64 = 256 * 1024 * 1024;
/// Normal-exit flush size cap (starsix55/rustory-vi@bdb05dea
/// `MAX_SHUTDOWN_SAVE_BYTES`): serializing a larger archive can exceed the
/// title shutdown watchdog, while the runtime checkpoint already persisted
/// the hot pipelines.
const MAX_SHUTDOWN_SAVE_BYTES: u64 = 16 * 1024 * 1024;

fn env_u64(name: &str, default: u64) -> u64 {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default)
}

/// The resolved archive target before touching the filesystem or a device.
#[derive(Clone, Debug, PartialEq, Eq)]
enum ArchiveTarget {
    /// Explicitly disabled (`0` or the kill switch).
    Off,
    /// The default per-device file in the resolved cache directory.
    Default,
    /// A caller-supplied file or directory path.
    Path(PathBuf),
}

/// Pure environment decision table (no GPU, no filesystem), so the default-on
/// semantics and the kill switch are unit-testable offline.
fn resolve_target(getenv: &impl Fn(&str) -> Option<OsString>) -> ArchiveTarget {
    // Highest-priority kill switch.
    if getenv("VICTORY_NO_PIPELINE_ARCHIVE")
        .as_ref()
        .and_then(|v| v.to_str())
        == Some("1")
    {
        return ArchiveTarget::Off;
    }
    let Some(raw) = getenv("VICTORY_METAL_ARCHIVE") else {
        return ArchiveTarget::Default; // unset: default on
    };
    let s = raw.to_str().unwrap_or("").trim().to_owned();
    if s.is_empty() || s == "1" {
        ArchiveTarget::Default
    } else if s == "0" {
        ArchiveTarget::Off
    } else {
        ArchiveTarget::Path(PathBuf::from(s))
    }
}

/// The cache directory for the default archive: `VICTORY_METAL_CACHE` (the
/// metal-specific dir directly), else `<VICTORY_CACHE_DIR>/metal`, else the
/// platform user cache `victory/cache/metal` (mirrors victory-core's default
/// cache dir so default-on works with no environment set).
fn default_archive_dir() -> Option<PathBuf> {
    let raw = default_archive_dir_raw()?;
    normalize_default_dir(raw)
}

/// Raw cache directory resolved from the environment, before Wine DOS->unix
/// normalization.
fn default_archive_dir_raw() -> Option<PathBuf> {
    let nonempty = |v: Option<OsString>| v.filter(|v| !v.is_empty()).map(PathBuf::from);
    if let Some(d) = nonempty(std::env::var_os("VICTORY_METAL_CACHE")) {
        return Some(d);
    }
    if let Some(d) = nonempty(std::env::var_os("VICTORY_CACHE_DIR")) {
        return Some(d.join("metal"));
    }
    if let Some(d) = nonempty(std::env::var_os("LOCALAPPDATA")) {
        return Some(d.join("victory").join("cache").join("metal"));
    }
    if let Some(d) = nonempty(std::env::var_os("XDG_CACHE_HOME")) {
        return Some(d.join("victory").join("cache").join("metal"));
    }
    if let Some(h) = nonempty(std::env::var_os("HOME")) {
        return Some(h.join(".cache").join("victory").join("cache").join("metal"));
    }
    None
}

/// B1: normalize the resolved default directory for the Metal FFI. Unix and
/// `Z:` paths pass through; a `C:\`-style drive path is mapped to
/// `<WINEPREFIX>/drive_<letter>/...`. Without WINEPREFIX we do not guess a
/// prefix: warn and disable the archive so the backend keeps compiling.
fn normalize_default_dir(dir: PathBuf) -> Option<PathBuf> {
    let wineprefix = std::env::var_os("WINEPREFIX").map(PathBuf::from);
    match victory_metal::archive::dos_to_unix(&dir, wineprefix.as_deref()) {
        Some(unix) => Some(PathBuf::from(unix)),
        None => {
            tracing::warn!(
                dir = %dir.display(),
                "Metal pipeline archive default directory is not on Z: and WINEPREFIX is unset; archive disabled (continuing to compile)"
            );
            None
        }
    }
}

/// Readable device slug: lowercase ASCII alphanumerics, other chars `-`,
/// truncated to 32 chars. The short blake3 hash below removes collision risk
/// from sanitizing the full display name.
fn device_slug(device_name: &str) -> String {
    let slug: String = device_name
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c.to_ascii_lowercase() } else { '-' })
        .collect::<String>();
    let slug = slug.trim_matches('-');
    if slug.is_empty() {
        "device".to_string()
    } else {
        slug.chars().take(32).collect()
    }
}

/// The default archive file name for a device:
/// `pipelines-<readable-slug>-<schema+arch+name blake3 short hash>.metalar`.
/// The hash folds the schema tag, the build arch and the raw device name so a
/// different device/arch/schema gets a distinct file; descriptor/function
/// bytes are keyed by Metal internally and are NOT hashed here.
fn archive_name_for(device_name: &str) -> String {
    let mut hasher = blake3::Hasher::new();
    hasher.update(ARCHIVE_SCHEMA.as_bytes());
    hasher.update(b"\0");
    hasher.update(std::env::consts::ARCH.as_bytes());
    hasher.update(b"\0");
    hasher.update(device_name.as_bytes());
    let hex = format!("{}", hasher.finalize().to_hex());
    let short: String = hex.chars().take(8).collect();
    format!("pipelines-{}-{short}.metalar", device_slug(device_name))
}

/// The archive file `VICTORY_METAL_ARCHIVE` asks for, if any.
fn wanted_path(device: &Device, cache_dir: Option<&Path>) -> Option<PathBuf> {
    match resolve_target(&|k| std::env::var_os(k)) {
        ArchiveTarget::Off => None,
        ArchiveTarget::Path(p) => Some(p),
        ArchiveTarget::Default => {
            let dir = cache_dir.map(Path::to_path_buf).or_else(default_archive_dir)?;
            let _ = crate::make_dir(&dir);
            // Log the raw name: the on-disk name is a slug+hash and must stay
            // traceable to the physical device.
            tracing::info!(device = %device.name(), archive = %dir.display(), "Metal pipeline archive default path");
            Some(dir.join(archive_name_for(&device.name())))
        }
    }
}

/// Opens and installs the archive `VICTORY_METAL_ARCHIVE` asks for. With
/// `VICTORY_METAL_ARCHIVE_READONLY=1` it may name several files separated
/// by `;`, all looked in (filled offline from frame-package replays).
#[cfg(windows)]
pub(crate) fn open(device: &Device) {
    open_at(device, None);
}

pub(crate) fn open_at(device: &Device, cache_dir: Option<&Path>) {
    let Some(path) = wanted_path(device, cache_dir) else { return };
    let text = path.to_string_lossy().into_owned();
    // A directory: every `*.metalar` in it, looked in only (the offline
    // compute archives of `victory-warm-metal --archive <dir>`).
    let listed = archive_dir(&path);
    if let Some(files) = &listed {
        if files.is_empty() {
            tracing::warn!(dir = %path.display(), "Metal pipeline archive: no .metalar files in the directory");
            return;
        }
        archive::force_read_only();
    }
    let mut paths: Vec<PathBuf> = if let Some(files) = listed {
        // Read-only directory: select which parts to load under the retention
        // caps (never delete user files).
        let kept = keep_files(&files, MAX_ARCHIVE_BYTES, MAX_ARCHIVE_FILES, BIG_ARCHIVE_BYTES);
        if kept.len() < files.len() {
            tracing::info!(kept = kept.len(), total = files.len(),
                "Metal pipeline archive: directory load plan trimmed by retention caps");
        }
        kept
    } else if archive::read_only() {
        text.split(';').map(str::trim).filter(|p| !p.is_empty()).map(PathBuf::from).collect()
    } else {
        vec![path.clone()]
    };
    if paths.is_empty() {
        return;
    }
    let path = paths.remove(0);
    match PipelineArchive::open(device, &path) {
        Ok((mut a, why)) => {
            for more in &paths {
                match a.also_look_in(device, more) {
                    Ok(true) => tracing::info!(path = %more.display(), "Metal pipeline archive: also looked in"),
                    Ok(false) => tracing::warn!(path = %more.display(), "Metal pipeline archive: no such file"),
                    Err(e) => tracing::warn!(path = %more.display(), error = %e, "Metal pipeline archive did not load"),
                }
            }
            if let Some(why) = why {
                tracing::warn!(path = %path.display(), error = %why, "Metal pipeline archive did not load (moved aside); starting empty");
            }
            let bytes = std::fs::metadata(a.path()).map(|m| m.len()).unwrap_or(0);
            tracing::info!(path = %a.path().display(), loaded = a.stats().loaded, bytes,
                bounds_policy = ?victory_metal::msc::bounds_policy(),
                bounds_policy_supported = victory_metal::msc::bounds_policy_supported(),
                "Metal pipeline archive");
            archive::install(Some(Arc::new(a)));
        }
        Err(e) => tracing::warn!(path = %path.display(), error = %e, "no Metal pipeline archive"),
    }
}

/// The `*.metalar` files of `path` when it is a directory, newest-first by
/// modification time (ties broken by path ascending for determinism), else `None`.
fn archive_dir(path: &Path) -> Option<Vec<PathBuf>> {
    if !std::fs::metadata(path).is_ok_and(|m| m.is_dir()) {
        return None;
    }
    Some(archive_files(path))
}

/// Enumerates `*.metalar` files in a directory, newest first.
fn archive_files(dir: &Path) -> Vec<PathBuf> {
    let mut files: Vec<(PathBuf, SystemTime)> = std::fs::read_dir(dir)
        .map(|rd| {
            rd.flatten()
                .filter(|e| e.path().extension().is_some_and(|x| x == "metalar"))
                .map(|e| {
                    let mtime = e.metadata().and_then(|m| m.modified()).unwrap_or(SystemTime::UNIX_EPOCH);
                    (e.path(), mtime)
                })
                .collect()
        })
        .unwrap_or_default();
    files.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    files.into_iter().map(|(p, _)| p).collect()
}

/// One retention run: files sharing a run key (e.g. `compute-001`/`compute-002`
/// group to `compute`), with their total byte size and big-warm flag.
struct Run {
    key: String,
    files: Vec<(PathBuf, u64)>,
    bytes: u64,
    big: bool,
}

/// Best-effort run grouping key: strip a trailing decimal sequence segment
/// (`compute-001` -> `compute`). Hash-suffixed device names contain letters and
/// are left untouched. Adapted from Deya012@1a1903ca `run_of` (the upstream
/// `<prefix>-<secs>-<pid>-<seq>-<write>` layout is not emitted by our writer).
fn run_of(path: &Path) -> String {
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
    if let Some(idx) = stem.rfind(['-', '_']) {
        let tail = &stem[idx + 1..];
        if !tail.is_empty() && tail.len() <= 6 && tail.chars().all(|c| c.is_ascii_digit()) {
            return stem[..idx].to_string();
        }
    }
    stem.to_string()
}

/// Selects which runs to load. `runs` must be newest-first. Big warm runs take
/// the byte budget first (newest first); small runs then fill what remains
/// newest-first under the small-file count cap; the newest run is always kept.
/// Semantic port of Deya012@1a1903ca `keep_runs`.
fn keep_runs(runs: &[Run], max_bytes: u64, max_files: usize, _big_bytes: u64) -> Vec<bool> {
    let mut keep = vec![false; runs.len()];
    let mut total = 0u64;
    let mut fits = |bytes: u64| match total.checked_add(bytes).filter(|t| *t <= max_bytes) {
        Some(t) => {
            total = t;
            true
        }
        None => false,
    };
    for (i, r) in runs.iter().enumerate().filter(|(_, r)| r.big) {
        if fits(r.bytes) {
            keep[i] = true;
        }
    }
    let mut small_files = 0usize;
    let mut count_full = false;
    for (i, r) in runs.iter().enumerate().filter(|(_, r)| !r.big) {
        count_full |= small_files > 0 && small_files + r.files.len() > max_files;
        if count_full {
            continue;
        }
        if fits(r.bytes) {
            keep[i] = true;
            small_files += r.files.len();
        }
    }
    keep
}

/// Selects the archive files to load from a read-only directory, grouping them
/// into runs and applying [`keep_runs`]. Pure: never deletes files. Semantic
/// port of Deya012@1a1903ca `keep_files`.
fn keep_files(files: &[PathBuf], max_bytes: u64, max_files: usize, big_bytes: u64) -> Vec<PathBuf> {
    let mut runs: Vec<Run> = Vec::new();
    for path in files {
        let key = run_of(path);
        let len = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
        if let Some(run) = runs.iter_mut().find(|r| r.key == key) {
            run.files.push((path.clone(), len));
            run.bytes = run.bytes.saturating_add(len);
        } else {
            runs.push(Run { key, files: vec![(path.clone(), len)], bytes: len, big: false });
        }
    }
    for run in &mut runs {
        run.big = run.bytes >= big_bytes;
    }
    let keep = keep_runs(&runs, max_bytes, max_files, big_bytes);
    let mut out = Vec::new();
    for (run, keep) in runs.iter().zip(keep) {
        if keep {
            for (path, _) in &run.files {
                out.push(path.clone());
            }
        }
    }
    out
}

static SAVING: AtomicBool = AtomicBool::new(false);
/// Set once the exit flush has been started, so repeated exit calls are no-ops.
static FLUSHED: AtomicBool = AtomicBool::new(false);

fn save(a: &PipelineArchive) {
    let start = Instant::now();
    match a.save() {
        Ok(bytes) => {
            let s = a.stats();
            tracing::info!(hits = s.hits, misses = s.misses, failed = s.failed, add_failures = s.add_failures,
                saves = s.saves, bytes, ms = start.elapsed().as_millis() as u64, "Metal pipeline archive saved");
        }
        Err(e) => tracing::warn!(error = %e, "Metal pipeline archive save failed"),
    }
}

/// After a pipeline was made: starts a save when enough is new.
pub(crate) fn tick() {
    let Some(a) = archive::installed() else { return };
    let every = env_u64("VICTORY_METAL_ARCHIVE_SAVE_EVERY", 64).max(1);
    let after = Duration::from_secs(env_u64("VICTORY_METAL_ARCHIVE_SAVE_SECS", 20));
    if !a.should_save(every, after) || SAVING.swap(true, Ordering::AcqRel) {
        return;
    }
    let spawned = std::thread::Builder::new().name("metal-archive-save".into()).spawn(move || {
        let _pool = victory_metal::Pool::new();
        save(&a);
        SAVING.store(false, Ordering::Release);
    });
    if spawned.is_err() {
        SAVING.store(false, Ordering::Release);
    }
}

/// Normal-process-exit save, bounded and idempotent. The first call spawns a
/// worker (the caller waits at most 6 s); the worker runs the archive's
/// starsix `flush_for_shutdown` gate (single non-blocking write-lock + 16 MiB
/// size cap), so a busy periodic save or an oversized archive is skipped
/// instead of blocking shutdown. Later calls return immediately. On timeout the
/// host sets a cancellation flag: the worker checks it before entering the
/// serialize FFI and after it returns, so it neither starts nor publishes a
/// late serialize (the in-flight FFI call itself cannot be interrupted), and an
/// `info!` records that this run's last save may be missing.
///
/// The host-side bounded-thread shape follows Deya012@1a1903ca
/// `save_pipeline_archives`; the gate semantics follow starsix55/rustory-vi
/// @bdb05dea `flush_for_shutdown`. This is wired only to the normal exit path
/// (`apps/victory` after the title main thread joins), never to the circuit
/// breaker `metal::stop_submissions` (the upstream `tripped()` path skips flush).
pub(crate) fn flush_for_shutdown() {
    if FLUSHED.swap(true, Ordering::AcqRel) {
        return;
    }
    let (tx, rx) = std::sync::mpsc::channel::<Result<u64, ShutdownSkip>>();
    // B3: shared cancellation flag. The host sets it when the 6 s wait budget
    // expires; the worker checks it before/after the blocking serialize FFI.
    let cancel = Arc::new(AtomicBool::new(false));
    let cancel_worker = Arc::clone(&cancel);
    let spawned = std::thread::Builder::new()
        .name("metal-archive-exit-flush".into())
        .spawn(move || {
            let _pool = victory_metal::Pool::new();
            // Give a periodic save that just started a short window to finish;
            // the archive's own try-lock gate is authoritative and non-blocking.
            let mut waited = 0u64;
            while SAVING.load(Ordering::Acquire)
                && waited < 3000
                && !cancel_worker.load(Ordering::Acquire)
            {
                std::thread::sleep(Duration::from_millis(50));
                waited += 50;
            }
            if cancel_worker.load(Ordering::Acquire) {
                // Host gave up before the save started; do not enter the FFI.
                return;
            }
            let result = archive::installed()
                .map(|a| a.flush_for_shutdown(MAX_SHUTDOWN_SAVE_BYTES, Some(cancel_worker.as_ref())))
                .unwrap_or_else(|| Err(ShutdownSkip::Clean));
            let _ = tx.send(result);
        });
    if spawned.is_err() {
        FLUSHED.store(false, Ordering::Release);
        return;
    }
    match rx.recv_timeout(Duration::from_secs(6)) {
        Ok(Ok(bytes)) => tracing::info!(bytes, "Metal pipeline archive flushed on normal exit"),
        Ok(Err(ShutdownSkip::Clean)) => {
            tracing::debug!("Metal pipeline archive exit flush skipped: clean")
        }
        Ok(Err(ShutdownSkip::Busy)) => {
            tracing::info!("Metal pipeline archive exit flush skipped: periodic save busy")
        }
        Ok(Err(ShutdownSkip::Oversized)) => tracing::info!(
            cap_bytes = MAX_SHUTDOWN_SAVE_BYTES,
            "Metal pipeline archive exit flush skipped: over the shutdown size cap"
        ),
        Ok(Err(ShutdownSkip::SaveFailed)) => {
            tracing::info!("Metal pipeline archive exit flush failed during save")
        }
        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
            // B3: tell the detached worker to stop before/after the FFI; the
            // in-flight serialize cannot be killed, but no publish follows.
            cancel.store(true, Ordering::Release);
            tracing::info!(
                "Metal pipeline archive exit flush worker did not finish within 6 s; the last save of this run may be missing"
            );
        }
        Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {}
    }
}

#[cfg(test)]
mod dir_tests {
    use super::*;

    #[test]
    fn a_directory_lists_its_archives_sorted() {
        let dir = std::env::temp_dir().join(format!("victory-archive-dir-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        for f in ["compute-001.metalar", "compute-000.metalar", "notes.txt"] {
            std::fs::write(dir.join(f), b"x").unwrap();
        }
        let files = super::archive_dir(&dir).unwrap();
        let names: Vec<_> = files.iter().map(|p| p.file_name().unwrap().to_str().unwrap().to_owned()).collect();
        assert_eq!(names, ["compute-000.metalar", "compute-001.metalar"]);
        assert!(super::archive_dir(&dir.join("compute-000.metalar")).is_none(), "a file is not a directory");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn env_decision_table_defaults_on_and_kill_switch_wins() {
        use std::collections::HashMap;
        fn env<'a>(map: &'a HashMap<&str, &str>) -> impl Fn(&str) -> Option<OsString> + 'a {
            move |k| map.get(k).map(|v| OsString::from(*v))
        }
        // Unset / empty / "1" -> default on.
        assert_eq!(resolve_target(&env(&HashMap::new())), ArchiveTarget::Default);
        assert_eq!(resolve_target(&env(&[("VICTORY_METAL_ARCHIVE", "")].into())), ArchiveTarget::Default);
        assert_eq!(resolve_target(&env(&[("VICTORY_METAL_ARCHIVE", "1")].into())), ArchiveTarget::Default);
        // "0" -> off.
        assert_eq!(resolve_target(&env(&[("VICTORY_METAL_ARCHIVE", "0")].into())), ArchiveTarget::Off);
        // A literal path is passed through.
        assert_eq!(
            resolve_target(&env(&[("VICTORY_METAL_ARCHIVE", r"Z:\cache\p.metalar")].into())),
            ArchiveTarget::Path(PathBuf::from(r"Z:\cache\p.metalar"))
        );
        // Kill switch wins over every archive value.
        let mut m = HashMap::new();
        m.insert("VICTORY_NO_PIPELINE_ARCHIVE", "1");
        m.insert("VICTORY_METAL_ARCHIVE", "1");
        assert_eq!(resolve_target(&env(&m)), ArchiveTarget::Off);
        let mut m = HashMap::new();
        m.insert("VICTORY_NO_PIPELINE_ARCHIVE", "1");
        m.insert("VICTORY_METAL_ARCHIVE", r"Z:\x.metalar");
        assert_eq!(resolve_target(&env(&m)), ArchiveTarget::Off);
    }

    #[test]
    fn default_file_name_is_stable_readable_and_hashed() {
        let a = archive_name_for("Apple M1 Max");
        let b = archive_name_for("Apple M1 Max");
        assert_eq!(a, b, "same device -> same name");
        assert!(a.starts_with("pipelines-apple-m1-max-"), "readable slug prefix: {a}");
        assert!(a.ends_with(".metalar"));
        let hash_part = a.trim_end_matches(".metalar").rsplit('-').next().unwrap();
        assert_eq!(hash_part.len(), 8, "short blake3 hash: {hash_part}");
        assert!(hash_part.chars().all(|c| c.is_ascii_hexdigit()));
        // A different device yields a different file identity.
        assert_ne!(a, archive_name_for("Apple M2 Ultra"));
    }

    #[test]
    fn run_of_groups_sequenced_parts_but_keeps_hashed_names() {
        assert_eq!(run_of(Path::new("compute-001.metalar")), "compute");
        assert_eq!(run_of(Path::new("compute-002.metalar")), "compute");
        assert_eq!(run_of(Path::new("pipelines-apple-deadbeef.metalar")), "pipelines-apple-deadbeef");
    }

    #[test]
    fn keep_runs_prefers_big_warm_then_newest_small_under_caps() {
        const MIB: u64 = 1 << 20;
        // Newest-first: a small run then an 800 MiB warm (oldest).
        let mut runs = vec![
            Run { key: "small".into(), files: vec![(PathBuf::from("s0"), 2 * MIB)], bytes: 2 * MIB, big: false },
            Run { key: "warm".into(), files: vec![(PathBuf::from("warm"), 800 * MIB)], bytes: 800 * MIB, big: true },
        ];
        let keep = keep_runs(&runs, 2048 * MIB, 64, 256 * MIB);
        assert!(keep[0] && keep[1], "both fit the byte budget");
        // Over the byte cap: the older big warm (1100 MiB) is dropped, newest small kept.
        runs[1].bytes = 1100 * MIB;
        runs[1].big = true;
        let keep = keep_runs(&runs, 1024 * MIB, 64, 256 * MIB);
        assert!(keep[0], "newest small kept");
        assert!(!keep[1], "older big over cap dropped");
        // Count cap: the newest small run is always kept; later small runs drop.
        let many: Vec<Run> = (0..70)
            .map(|i| Run { key: format!("r{i}"), files: vec![(PathBuf::from(format!("r{i}")), MIB)], bytes: MIB, big: false })
            .collect();
        let keep = keep_runs(&many, u64::MAX, 64, 256 * MIB);
        assert!(keep[0], "the newest run is kept regardless of the count cap");
        assert_eq!(keep.iter().filter(|k| **k).count(), 64, "only 64 small runs kept");
    }
}
