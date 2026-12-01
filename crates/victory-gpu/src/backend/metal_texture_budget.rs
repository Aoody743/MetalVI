//! Real-allocation texture entity budget for the Metal backend.
//!
//! Ported by semantics from Deya012/gta6-macos-metal @ `1a1903ca`
//! (`crates/victory-gpu/src/native/textures.rs`: `Budget{limit,live}`,
//! `Tracked.bytes`, `held_bytes`, `suggested_texture_budget`,
//! `MIN_TEXTURE_BUDGET`). The upstream backend is generic over a
//! `ResourceBackend` and has an LRU evictor; this backend is concrete
//! (`MetalTexture`/`MetalBackend`) and currently has no texture evictor, so
//! stage 1 is observe-only: `limit == 0` means "do not enforce", while `live`
//! still accumulates the bytes of the textures the backend holds.
//!
//! The byte charged per texture is the Metal `allocatedSize` when the shim
//! reports it, otherwise the title/nominal console layout size
//! ([`held_bytes`]); this is the "real allocation size, not nominal size"
//! correction the card asks for. [`choose_evictions`] and [`distinct_bytes`]
//! are the pure eviction choice and the distinct-byte count. Nothing calls
//! them, so a live Metal texture is never freed and the Windows texture path
//! does not use them. Soft enforcement stays observe-only (`limit == 0`).
//! This file does not touch the `metal_work.rs` fuse constants.

use std::collections::HashSet;
use std::hash::Hash;
use std::sync::{Condvar, Mutex};

const MIB: u64 = 1 << 20;

/// Upstream `MIN_TEXTURE_BUDGET = 1536 MiB`: the suggested budget never drops
/// below this floor even on a small reported working set.
pub(crate) const MIN_TEXTURE_BUDGET: u64 = 1536 * MIB;

/// Upstream `held_bytes`: the backend's real allocation size wins when it can
/// report one (`backend_bytes != 0`); otherwise fall back to the title/nominal
/// size so the budget still tracks something when the query is unavailable.
pub(crate) fn held_bytes(backend_bytes: u64, title_bytes: u64) -> u64 {
    if backend_bytes == 0 {
        title_bytes
    } else {
        backend_bytes
    }
}

/// Upstream `suggested_texture_budget`: the device working set minus the title
/// memory already charged, floored at [`MIN_TEXTURE_BUDGET`].
pub(crate) fn suggested_texture_budget(working_set: u64, title_memory: u64) -> u64 {
    working_set.saturating_sub(title_memory).max(MIN_TEXTURE_BUDGET)
}

/// Which of `candidates` `(key, bytes, last use)` to give up to free `over`
/// bytes. Least-recently-used first; an equal last use keeps the lower key
/// first, so map order cannot change the choice. The candidate that crosses
/// `over` is included. Returns no keys when `candidates` is empty or `over`
/// is 0.
///
/// Choice only. Callers do not free a live Metal texture from this function.
#[allow(dead_code)]
pub(super) fn choose_evictions(mut candidates: Vec<(usize, u64, u64)>, over: u64) -> Vec<usize> {
    candidates.sort_unstable_by_key(|&(key, _, used)| (used, key));
    let mut freed = 0u64;
    candidates
        .into_iter()
        .take_while(|&(_, bytes, _)| {
            let more = freed < over;
            freed += bytes;
            more
        })
        .map(|(key, ..)| key)
        .collect()
}

/// Bytes covered by `(start, length)` ranges, each byte once. Overlaps, a
/// range contained in another, and copies of the same range count once.
/// Adjacent ranges both count; a gap between them does not.
#[allow(dead_code)]
pub(super) fn distinct_bytes(mut ranges: Vec<(usize, usize)>) -> u64 {
    ranges.sort_unstable();
    let (mut total, mut end) = (0u64, 0usize);
    for (start, len) in ranges {
        let stop = start.saturating_add(len);
        if stop > end {
            total += (stop - start.max(end)) as u64;
            end = stop;
        }
    }
    total
}

/// Process-wide texture entity budget.
///
/// `limit == 0` is observe-only (the default until a run measures `live`);
/// `limit > 0` enables the soft over-limit WARN counter. There is no eviction
/// in this stage, so an over-limit `live` never frees textures.
#[derive(Debug, Default)]
pub(crate) struct TextureBudget {
    /// Soft cap in bytes; 0 = no enforcement.
    pub(crate) limit: u64,
    /// Current bytes charged to live Metal textures.
    pub(crate) live: u64,
    /// Number of false→true crossings of `limit` while `limit > 0`.
    pub(crate) over_limit_events: u64,
}

impl TextureBudget {
    pub(crate) fn new(limit: u64) -> Self {
        Self { limit, live: 0, over_limit_events: 0 }
    }

    /// Charge a newly created texture. Counts a crossing only on the
    /// transition from within-limit to over-limit (not on every add while
    /// already over).
    pub(crate) fn add(&mut self, bytes: u64) {
        let was_over = self.over_limit();
        self.live = self.live.saturating_add(bytes);
        if !was_over && self.over_limit() {
            self.over_limit_events = self.over_limit_events.saturating_add(1);
        }
    }

    /// Release a destroyed texture; saturating so a mismatched remove can
    /// never underflow the counter.
    pub(crate) fn remove(&mut self, bytes: u64) {
        self.live = self.live.saturating_sub(bytes);
    }

    pub(crate) fn over_limit(&self) -> bool {
        self.limit > 0 && self.live > self.limit
    }
}

/// Serializes allocation for a cache key without blocking creation of other
/// keys during a Metal upload. Keep only the keys currently being built.
pub(super) struct AllocationGate<K> {
    pending: Mutex<HashSet<K>>,
    ready: Condvar,
}

impl<K> Default for AllocationGate<K> {
    fn default() -> Self {
        Self { pending: Mutex::new(HashSet::new()), ready: Condvar::new() }
    }
}

impl<K: Copy + Eq + Hash> AllocationGate<K> {
    /// The caller must recheck its cache inside `allocate`.
    pub(super) fn with<T>(&self, key: K, allocate: impl FnOnce() -> T) -> T {
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        while !pending.insert(key) {
            pending = self.ready.wait(pending).unwrap_or_else(|e| e.into_inner());
        }
        drop(pending);
        let _claim = AllocationClaim { gate: self, key };
        allocate()
    }
}

struct AllocationClaim<'a, K: Eq + Hash> {
    gate: &'a AllocationGate<K>,
    key: K,
}

impl<K: Eq + Hash> Drop for AllocationClaim<'_, K> {
    fn drop(&mut self) {
        self.gate.pending.lock().unwrap_or_else(|e| e.into_inner()).remove(&self.key);
        self.gate.ready.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn held_bytes_prefers_real_allocation_and_falls_back_to_title() {
        // Shim reports the real size: it wins even if the nominal differs.
        assert_eq!(held_bytes(12_345, 9_999), 12_345);
        // Query unavailable (0): use the title/nominal size.
        assert_eq!(held_bytes(0, 9_999), 9_999);
        // Both zero stays zero (no phantom charge).
        assert_eq!(held_bytes(0, 0), 0);
    }

    #[test]
    fn suggested_budget_subtracts_title_memory_and_floors() {
        // 20 GiB working set, 8 GiB title memory -> 12 GiB.
        assert_eq!(suggested_texture_budget(20 << 30, 8 << 30), 12 << 30);
        // Title memory larger than the working set saturates at 0 then floors.
        assert_eq!(suggested_texture_budget(4 << 30, 8 << 30), MIN_TEXTURE_BUDGET);
        // A tiny working set still gets the 1.5 GiB floor.
        assert_eq!(suggested_texture_budget(512 << 20, 0), MIN_TEXTURE_BUDGET);
        // Zero working set (query missing) -> floor, not zero.
        assert_eq!(suggested_texture_budget(0, 0), MIN_TEXTURE_BUDGET);
    }

    #[test]
    fn live_accumulates_and_releases_without_underflow() {
        let mut b = TextureBudget::new(0); // observe-only
        b.add(100);
        b.add(250);
        assert_eq!(b.live, 350);
        b.remove(120);
        assert_eq!(b.live, 230);
        // Removing more than charged saturates at 0, never wraps.
        b.remove(10_000);
        assert_eq!(b.live, 0);
        assert_eq!(b.over_limit_events, 0, "limit 0 never counts crossings");
        assert!(!b.over_limit());
    }

    #[test]
    fn over_limit_counts_only_the_crossing_transition() {
        let mut b = TextureBudget::new(1000);
        b.add(400);
        assert!(!b.over_limit());
        assert_eq!(b.over_limit_events, 0);
        b.add(700); // 1100 > 1000: one crossing
        assert!(b.over_limit());
        assert_eq!(b.over_limit_events, 1);
        b.add(10); // still over: no new crossing
        assert_eq!(b.over_limit_events, 1);
        b.remove(200); // 910 <= 1000: back under
        assert!(!b.over_limit());
        b.add(200); // 1110 > 1000: a second crossing
        assert_eq!(b.over_limit_events, 2);
    }

    #[test]
    fn concurrent_misses_publish_one_allocation() {
        use std::sync::Barrier;
        use std::sync::atomic::{AtomicUsize, Ordering};

        let gate = AllocationGate::default();
        let start = Barrier::new(8);
        let built = AtomicUsize::new(0);
        let cached = AtomicUsize::new(0);
        std::thread::scope(|s| {
            for _ in 0..8 {
                s.spawn(|| {
                    assert_eq!(cached.load(Ordering::Relaxed), 0);
                    start.wait();
                    let id = gate.with(1, || {
                        let id = cached.load(Ordering::Relaxed);
                        if id != 0 {
                            return id;
                        }
                        let id = built.fetch_add(1, Ordering::Relaxed) + 1;
                        // Aliases may recursively create a different cache key.
                        gate.with(2, || cached.store(id, Ordering::Relaxed));
                        id
                    });
                    assert_eq!(id, 1);
                });
            }
        });
        assert_eq!(built.into_inner(), 1);
        assert!(gate.pending.into_inner().unwrap().is_empty());
    }

    #[test]
    fn choose_evictions_returns_no_keys_for_empty_or_zero_over() {
        let candidates = vec![(1usize, 100u64, 5u64)];
        assert_eq!(choose_evictions(Vec::new(), 500), Vec::<usize>::new());
        assert_eq!(choose_evictions(candidates, 0), Vec::<usize>::new());
    }

    #[test]
    fn choose_evictions_takes_least_recent_and_lower_key_on_a_tie() {
        // (key, bytes, last use). 2 is oldest. 3 and 4 share a last use; 1 is newest.
        let candidates = vec![(1, 100, 5), (2, 100, 1), (3, 100, 3), (4, 100, 3)];
        assert_eq!(choose_evictions(candidates, 10_000), vec![2, 3, 4, 1]);
    }

    #[test]
    fn choose_evictions_includes_the_candidate_that_crosses_over() {
        let candidates = vec![(1, 100, 5), (2, 100, 1), (3, 100, 3), (4, 100, 3)];
        // One byte still takes the oldest candidate, whose 100 bytes cross the line.
        assert_eq!(choose_evictions(candidates.clone(), 1), vec![2]);
        // 2 then 3 (the lower key of the tie). 3 crosses 150; 4 is not taken.
        assert_eq!(choose_evictions(candidates.clone(), 150), vec![2, 3]);
        // Exactly 300 stops before the newest key. freed == over does not take another.
        assert_eq!(choose_evictions(candidates, 300), vec![2, 3, 4]);
    }

    #[test]
    fn distinct_bytes_merges_overlap_contained_and_adjacent_ranges() {
        assert_eq!(distinct_bytes(vec![]), 0);
        // Copies of the same range count once.
        assert_eq!(distinct_bytes(vec![(0, 100), (0, 100)]), 100);
        // Overlap: 0..100 and 50..150 cover 150 bytes.
        assert_eq!(distinct_bytes(vec![(50, 100), (0, 100)]), 150);
        // 10..30 is contained in 0..100. The disjoint 200..210 adds 10.
        assert_eq!(distinct_bytes(vec![(0, 100), (10, 20), (200, 10)]), 110);
        // Adjacent ranges share an endpoint and both count.
        assert_eq!(distinct_bytes(vec![(0, 100), (100, 1)]), 101);
    }
}
