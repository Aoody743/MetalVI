//! Registration of partially streamed textures after their initial fill.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PartialEntry {
    pub(super) mem: u64,
    pub(super) size: u64,
    pub(super) first_mip: u32,
    pub(super) dirty: bool,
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
}
