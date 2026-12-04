//! Registration of partially streamed textures after their initial fill.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PartialEntry {
    pub(super) mem: u64,
    pub(super) size: u64,
    pub(super) first_mip: u32,
    pub(super) dirty: bool,
}

/// Take the partial and texture tables in the same order for publishing,
/// forgetting and completing a refill.
pub(super) fn with_locked<T, R>(
    entries: &Mutex<BTreeMap<usize, PartialEntry>>,
    textures: &Mutex<HashMap<usize, Option<Arc<T>>>>,
    f: impl FnOnce(&mut BTreeMap<usize, PartialEntry>, &mut HashMap<usize, Option<Arc<T>>>) -> R,
) -> R {
    let mut entries = entries.lock().unwrap_or_else(|e| e.into_inner());
    let mut textures = textures.lock().unwrap_or_else(|e| e.into_inner());
    f(&mut entries, &mut textures)
}

pub(super) fn remove(
    entries: &mut BTreeMap<usize, PartialEntry>,
    dirty_count: &AtomicUsize,
    key: usize,
) {
    if entries.remove(&key).is_some_and(|entry| entry.dirty) {
        dirty_count.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Claim a dirty partial only when its matching texture is also available.
pub(super) fn take<T>(
    entries: &mut BTreeMap<usize, PartialEntry>,
    textures: &HashMap<usize, Option<Arc<T>>>,
    dirty_count: &AtomicUsize,
    key: usize,
) -> Option<(u64, u32, Arc<T>)> {
    let entry = entries.get_mut(&key)?;
    if !entry.dirty || entry.mem == 0 {
        return None;
    }
    let texture = textures.get(&key)?.as_ref()?.clone();
    entry.dirty = false;
    dirty_count.fetch_sub(1, Ordering::AcqRel);
    Some((entry.mem, entry.first_mip, texture))
}

/// Ignore an old refill once the same resource address names another texture.
pub(super) fn finish<T>(
    entries: &mut BTreeMap<usize, PartialEntry>,
    textures: &HashMap<usize, Option<Arc<T>>>,
    dirty_count: &AtomicUsize,
    key: usize,
    texture: &Arc<T>,
    first_mip: u32,
) {
    if !textures
        .get(&key)
        .and_then(Option::as_ref)
        .is_some_and(|current| Arc::ptr_eq(current, texture))
    {
        return;
    }
    if first_mip == 0 {
        remove(entries, dirty_count, key);
    } else if let Some(entry) = entries.get_mut(&key) {
        entry.first_mip = entry.first_mip.min(first_mip);
    }
}

pub(super) fn register<T: PartialEq>(
    entries: &mut BTreeMap<usize, PartialEntry>,
    dirty_count: &AtomicUsize,
    key: usize,
    mut entry: PartialEntry,
    before: Option<&T>,
    after: Option<&T>,
) {
    let was_dirty = entries.get(&key).is_some_and(|old| old.dirty);
    // An unavailable snapshot means a mapping change was in progress.
    // Keep any existing dirty mark until a refill actually consumes it.
    entry.dirty = was_dirty || !matches!((before, after), (Some(a), Some(b)) if a == b);
    entries.insert(key, entry);
    if !was_dirty && entry.dirty {
        dirty_count.fetch_add(1, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry() -> PartialEntry {
        PartialEntry {
            mem: 0x10000,
            size: 0x20000,
            first_mip: 3,
            dirty: false,
        }
    }

    #[test]
    fn remap_consumed_before_registration_still_schedules_a_retry() {
        let mut entries = BTreeMap::new();
        let dirty_count = AtomicUsize::new(0);
        let snapshot_before_fill = vec![20];
        let snapshot_after_remap = vec![22];

        // The remap can be drained while the partial-texture table is empty.
        assert!(entries.is_empty());
        register(
            &mut entries,
            &dirty_count,
            7,
            entry(),
            Some(&snapshot_before_fill),
            Some(&snapshot_after_remap),
        );

        assert!(entries[&7].dirty);
        assert_eq!(entries[&7].first_mip, 3);
        assert_eq!(dirty_count.load(Ordering::Acquire), 1);
    }

    #[test]
    fn an_in_progress_or_unobservable_remap_schedules_a_retry() {
        let mut entries = BTreeMap::new();
        let dirty_count = AtomicUsize::new(0);
        let version = vec![20];
        register(&mut entries, &dirty_count, 1, entry(), Some(&version), None);
        register(&mut entries, &dirty_count, 2, entry(), None, Some(&version));
        register::<Vec<u64>>(&mut entries, &dirty_count, 3, entry(), None, None);
        assert!(entries.values().all(|entry| entry.dirty));
        assert_eq!(dirty_count.load(Ordering::Acquire), 3);
    }

    #[test]
    fn unchanged_mapping_stays_clean_and_replacement_keeps_count_exact() {
        let mut entries = BTreeMap::new();
        let dirty_count = AtomicUsize::new(0);
        let before = vec![20];
        let after = vec![22];

        register(
            &mut entries,
            &dirty_count,
            7,
            entry(),
            Some(&before),
            Some(&before),
        );
        assert!(!entries[&7].dirty);
        assert_eq!(dirty_count.load(Ordering::Acquire), 0);

        register(
            &mut entries,
            &dirty_count,
            7,
            entry(),
            Some(&before),
            Some(&after),
        );
        register(
            &mut entries,
            &dirty_count,
            7,
            entry(),
            Some(&before),
            Some(&after),
        );
        assert!(entries[&7].dirty);
        assert_eq!(dirty_count.load(Ordering::Acquire), 1);

        register(
            &mut entries,
            &dirty_count,
            7,
            entry(),
            Some(&after),
            Some(&after),
        );
        assert!(entries[&7].dirty);
        assert_eq!(dirty_count.load(Ordering::Acquire), 1);
    }

    #[test]
    fn refill_waits_for_partial_registration_before_seeing_the_texture() {
        use std::sync::mpsc;

        let entries = Mutex::new(BTreeMap::new());
        let textures = Mutex::new(HashMap::new());
        let dirty_count = AtomicUsize::new(0);
        let (registered, wait_registered) = mpsc::channel();
        let (resume, wait_resume) = mpsc::channel();

        std::thread::scope(|scope| {
            let (entries_ref, textures_ref, dirty_ref) = (&entries, &textures, &dirty_count);
            scope.spawn(move || {
                with_locked(entries_ref, textures_ref, |partial, textures| {
                    register(partial, dirty_ref, 7, entry(), Some(&20), Some(&20));
                    registered.send(()).unwrap();
                    wait_resume.recv().unwrap();
                    textures.insert(7, Some(Arc::new(1)));
                });
            });
            wait_registered.recv().unwrap();
            assert!(textures.try_lock().is_err());
            scope.spawn(|| {
                let texture = textures
                    .lock()
                    .unwrap()
                    .get(&7)
                    .unwrap()
                    .as_ref()
                    .unwrap()
                    .clone();
                with_locked(&entries, &textures, |partial, textures| {
                    finish(partial, textures, &dirty_count, 7, &texture, 0);
                });
            });
            resume.send(()).unwrap();
        });
        assert!(entries.lock().unwrap().is_empty());
        assert_eq!(dirty_count.load(Ordering::Acquire), 0);
    }

    #[test]
    fn forget_cannot_leave_a_partial_without_its_published_texture() {
        use std::sync::mpsc;

        let entries = Mutex::new(BTreeMap::new());
        let textures = Mutex::new(HashMap::new());
        let dirty_count = AtomicUsize::new(0);
        let (registered, wait_registered) = mpsc::channel();
        let (resume, wait_resume) = mpsc::channel();

        std::thread::scope(|scope| {
            let (entries_ref, textures_ref, dirty_ref) = (&entries, &textures, &dirty_count);
            scope.spawn(move || {
                with_locked(entries_ref, textures_ref, |partial, textures| {
                    register(partial, dirty_ref, 7, entry(), Some(&20), Some(&22));
                    registered.send(()).unwrap();
                    wait_resume.recv().unwrap();
                    textures.insert(7, Some(Arc::new(1)));
                });
            });
            wait_registered.recv().unwrap();
            assert!(entries.try_lock().is_err());
            scope.spawn(|| {
                with_locked(&entries, &textures, |partial, textures| {
                    remove(partial, &dirty_count, 7);
                    textures.remove(&7);
                });
            });
            resume.send(()).unwrap();
        });
        assert!(entries.lock().unwrap().is_empty());
        assert!(textures.lock().unwrap().is_empty());
        assert_eq!(dirty_count.load(Ordering::Acquire), 0);
    }

    #[test]
    fn an_old_refill_cannot_change_a_reused_resources_partial_state() {
        let entries = Mutex::new(BTreeMap::new());
        let textures = Mutex::new(HashMap::new());
        let dirty_count = AtomicUsize::new(0);
        let old_texture = Arc::new(1);
        let new_texture = Arc::new(2);

        with_locked(&entries, &textures, |partial, textures| {
            register(partial, &dirty_count, 7, entry(), Some(&20), Some(&22));
            textures.insert(7, Some(old_texture.clone()));
        });
        let (_, _, claimed) = with_locked(&entries, &textures, |partial, textures| {
            take(partial, textures, &dirty_count, 7).unwrap()
        });
        with_locked(&entries, &textures, |partial, textures| {
            remove(partial, &dirty_count, 7);
            textures.remove(&7);
            register(partial, &dirty_count, 7, entry(), Some(&30), Some(&32));
            textures.insert(7, Some(new_texture.clone()));
        });
        with_locked(&entries, &textures, |partial, textures| {
            finish(partial, textures, &dirty_count, 7, &claimed, 0);
        });
        assert_eq!(
            entries.lock().unwrap().get(&7),
            Some(&PartialEntry {
                dirty: true,
                ..entry()
            })
        );
        assert_eq!(dirty_count.load(Ordering::Acquire), 1);
    }

    #[test]
    fn unavailable_texture_does_not_consume_a_dirty_partial() {
        let mut entries = BTreeMap::new();
        let textures: HashMap<usize, Option<Arc<()>>> = HashMap::new();
        let dirty_count = AtomicUsize::new(0);
        register(&mut entries, &dirty_count, 7, entry(), Some(&20), Some(&22));
        assert!(take(&mut entries, &textures, &dirty_count, 7).is_none());
        assert!(entries[&7].dirty);
        assert_eq!(dirty_count.load(Ordering::Acquire), 1);
    }
}
