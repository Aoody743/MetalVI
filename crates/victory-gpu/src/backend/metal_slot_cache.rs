//! Which Metal heap slots are already up to date, so a dispatch's record
//! step does not re-resolve them (stage 4: the D3D12-era per-dispatch heap
//! sync and slot refresh brought to 0 in the steady state).
//!
//! A slot is clean when it was resolved, with nothing missing, from the same
//! title descriptor (handle) at the current generation. It stops being clean
//! when the title writes that descriptor (`note_slot_dirty`), and every slot
//! stops being clean when anything an entry depends on may have changed:
//! title memory remapped (a view's home address follows the physical alias,
//! and partly remapped textures are refilled on resolve), a resource or a
//! heap released. Entries whose resolution was missing something are never
//! clean, so they are retried every time, as before.
//!
//! On with the execution timeline. `VICTORY_METAL_SLOT_CACHE=1` forces it on
//! and `=0` forces it off; otherwise it follows `VICTORY_METAL_EXEC`. That
//! switch is on by default since 2026-11-29, including when it is unset, and
//! off for `=0` or any other value. While a frame package is recorded, and in
//! unit tests, an unset timeline stays off, and so does this cache: the
//! record path is unchanged there.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

static GENERATION: AtomicU64 = AtomicU64::new(1);
static CLEAN: Mutex<Option<HashMap<(usize, u32), (u64, u64)>>> = Mutex::new(None);
/// More than this many clean slots: start over (bounded memory).
const MOST: usize = 1 << 20;

/// `VICTORY_METAL_SLOT_CACHE=1` forces the cache on and `=0` forces it off.
/// Otherwise it follows the execution timeline's switch: on when
/// `VICTORY_METAL_EXEC` is `1` or unset, off for any other value.
/// `timeline_default` is that unset case (on since 2026-11-29, except while
/// a frame package is recorded and in unit tests).
fn enabled_for(slot_cache: Option<&str>, exec: Option<&str>, timeline_default: bool) -> bool {
    match slot_cache {
        Some("1") => true,
        Some("0") => false,
        _ => match exec {
            Some("1") => true,
            Some(v) if !v.is_empty() => false,
            _ => timeline_default,
        },
    }
}

pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let slot_cache = std::env::var("VICTORY_METAL_SLOT_CACHE");
        let exec = std::env::var("VICTORY_METAL_EXEC");
        // Same unset default as `metal_exec::on`. Checking `EXEC == "1"`
        // left the cache off on a default run: the variable is unset, not
        // "1", so every dispatch re-resolved slots the timeline path had
        // already learned to skip. This does not ask whether the timeline
        // object started. The cache belongs to the record step, and `=1`
        // used to enable it even when the timeline could not start.
        let timeline_default = !cfg!(test) && !super::metal::package::recording_requested();
        enabled_for(
            slot_cache.as_deref().ok(),
            exec.as_deref().ok(),
            timeline_default,
        )
    })
}

/// The current generation (read before resolving, passed to [`mark`]).
pub(crate) fn generation() -> u64 {
    GENERATION.load(Ordering::Acquire)
}

/// Everything may have changed: no slot is clean any more.
pub(crate) fn stale() {
    GENERATION.fetch_add(1, Ordering::AcqRel);
}

/// The title wrote the descriptor of this slot.
pub(crate) fn dirty(heap: usize, index: u32) {
    if let Some(m) = CLEAN.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        m.remove(&(heap, index));
    }
}

pub(crate) fn is_clean(heap: usize, index: u32, handle: u64) -> bool {
    let g = generation();
    CLEAN
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(|m| m.get(&(heap, index)).copied())
        == Some((handle, g))
}

/// The slot was resolved from `handle`, nothing missing, at `generation`.
pub(crate) fn mark(heap: usize, index: u32, handle: u64, generation: u64) {
    let mut m = CLEAN.lock().unwrap_or_else(|e| e.into_inner());
    let m = m.get_or_insert_with(HashMap::new);
    if m.len() >= MOST {
        m.clear();
    }
    m.insert((heap, index), (handle, generation));
}

/// [`crate::shadow::buffer_extent`] for a root view's address, remembered
/// per recording thread until a title buffer is registered or released
/// (`shadow::buffers_version`): the record step no longer takes the title
/// buffer table's lock per root view in the steady state. `None` (the
/// address is in no title buffer) is not remembered, so the caller's
/// fallback runs every time, as before. The bool is whether it was looked up.
pub(crate) fn root_extent(va: u64) -> (Option<(u64, u64)>, bool) {
    use std::cell::RefCell;
    thread_local! {
        static EXTENTS: RefCell<HashMap<u64, (u64, (u64, u64))>> = RefCell::new(HashMap::new());
    }
    let version = crate::shadow::buffers_version();
    if let Some(hit) = EXTENTS.with_borrow(|m| m.get(&va).copied())
        && hit.0 == version
    {
        return (Some(hit.1), false);
    }
    let found = crate::shadow::buffer_extent(va);
    if let Some(extent) = found {
        EXTENTS.with_borrow_mut(|m| {
            if m.len() >= MOST {
                m.clear();
            }
            m.insert(va, (version, extent));
        });
    }
    (found, true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn follows_the_timeline_default() {
        // (slot cache, exec, timeline default, cache on)
        // Unset/unset with the timeline's default on is a default run since
        // 2026-11-29. That case used to stay off, because only EXEC=1 counted.
        let cases = [
            (None, None, true, true),
            (None, None, false, false),
            (None, Some("1"), false, true),
            (None, Some("0"), true, false),
            (None, Some(""), true, true),
            (None, Some("no"), true, false),
            (Some("1"), Some("0"), false, true),
            (Some("0"), Some("1"), true, false),
            (Some("0"), None, true, false),
            (Some(""), None, true, true),
            (Some("maybe"), Some("1"), false, true),
        ];
        for (slot_cache, exec, timeline_default, want) in cases {
            assert_eq!(
                enabled_for(slot_cache, exec, timeline_default),
                want,
                "slot={slot_cache:?} exec={exec:?} timeline_default={timeline_default}"
            );
        }
    }

    #[test]
    fn slots_stop_being_clean_on_writes_and_staleness() {
        let (heap, other) = (0x51_0000usize, 0x52_0000usize);
        let g = generation();
        mark(heap, 3, 0xaa, g);
        mark(other, 3, 0xbb, g);
        assert!(is_clean(heap, 3, 0xaa));
        // Another descriptor at the same slot is not the one resolved.
        assert!(!is_clean(heap, 3, 0xab));
        dirty(heap, 3);
        assert!(!is_clean(heap, 3, 0xaa));
        assert!(is_clean(other, 3, 0xbb));
        stale();
        assert!(!is_clean(other, 3, 0xbb));
        // Resolved before a staleness that came during the resolve: not clean.
        let before = generation();
        stale();
        mark(heap, 4, 0xcc, before);
        assert!(!is_clean(heap, 4, 0xcc));
    }

    #[test]
    fn root_extents_follow_title_buffers() {
        let (resource, start) = (0x7a_0001usize, 0x7a51_0000_0000u64);
        assert_eq!(root_extent(start + 8).0, None);
        crate::shadow::register(resource, start, 0x1000);
        assert_eq!(
            root_extent(start + 8),
            (Some((start, start + 0x1000)), true)
        );
        // Remembered: no lookup the second time.
        assert_eq!(
            root_extent(start + 8),
            (Some((start, start + 0x1000)), false)
        );
        // Released and registered again with another size: looked up anew.
        crate::shadow::unregister(resource, start);
        assert_eq!(root_extent(start + 8).0, None);
        crate::shadow::register(resource, start, 0x2000);
        assert_eq!(
            root_extent(start + 8),
            (Some((start, start + 0x2000)), true)
        );
        crate::shadow::unregister(resource, start);
    }
}
