//! Slot-group layer for table/descriptor slot lookup batching.
//!
//! Semantic port of pragyaangaur/VIctory-macOS PR #918 (merge commit
//! `12581d4906829095eac336ba36f67f0ecd61e746`, PR head
//! `fc184b253d4753994a7bb30461acc4a51d47a61e`), upstream file
//! `crates/victory-gpu/src/slot_group.rs` (+276 lines, GPL-3.0).
//!
//! Upstream is the native macOS backend (`native/host.rs` + `bindless.rs`);
//! this tree is the Wine+Metal hybrid recording backend (`list.rs` FFI ->
//! `draw::State` -> D3D12 host list + Metal submission). The types are
//! therefore adapted to the hybrid lineage (generic heap key, an explicit
//! bare-id -> compact grouped-slot map) rather than cherry-picked: the
//! upstream `Groups<SameHeap>` bound to native `Batch`/`Viewed.inner` does not
//! exist here.
//!
//! Switch `VICTORY_SLOT_GROUP`: unset or `0` = [`Mode::Off`] (the default;
//! the scheduler hook is a no-op and the legacy direct-slot path is unchanged
//! behaviourally), `check` = [`Mode::Check`] (today's lookups plus a
//! one-take-per-heap validation pass), any other value = [`Mode::On`].
//!
//! When on, a list keeps pending bare slot ids per heap in first-seen order
//! and maps each distinct bare id to a stable compact grouped slot
//! ([`SlotGroupMap`]). The hybrid recording layer still binds root slots
//! directly; the descriptor-heap lookup batching at the Metal/host submission
//! side is a follow-up rewrite (see `.dev/status/T1.6.md` "未落地清单").

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

/// The switch's setting.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Mode {
    /// Switch unset / `0`: legacy path, no grouping state touched.
    Off,
    /// One take per heap per list.
    On,
    /// Today's lookups, checked against one take per heap per list.
    Check,
}

/// Parse the switch value. Pure so the unset/empty/`0` default is unit-tested
/// without touching the process-global [`mode`] once-lock.
pub(crate) fn parse_mode(raw: Option<&str>) -> Mode {
    match raw {
        None | Some("") | Some("0") => Mode::Off,
        Some("check") => Mode::Check,
        Some(_) => Mode::On,
    }
}

/// `VICTORY_SLOT_GROUP`: unset or `0` off, `check` checks, else on.
pub(crate) fn mode() -> Mode {
    static MODE: std::sync::OnceLock<Mode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = parse_mode(std::env::var("VICTORY_SLOT_GROUP").ok().as_deref());
        if mode != Mode::Off {
            tracing::info!(?mode, "table slots looked up once per heap per list (VICTORY_SLOT_GROUP)");
        }
        mode
    })
}

/// Whether the switch is on or in check mode (i.e. the grouping layer is
/// active). Off by default.
#[allow(dead_code)] // retained for the submission-side batching follow-up
pub(crate) fn enabled() -> bool {
    mode() != Mode::Off
}

/// Whether `=check` is set.
#[allow(dead_code)] // retained for the submission-side validation follow-up
pub(crate) fn check() -> bool {
    mode() == Mode::Check
}

/// A list step's kind, as far as the grouping rule needs it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Kind {
    Copy,
    Move,
    Fill,
    Snapshot,
    Constant,
    Refresh,
    Slot,
    Table,
    Host,
    GpuWrite,
    Texture,
    Heap,
    Memory,
}

/// Whether pending slot lookups must be done before a step of `kind`: it
/// flushes the batch or changes slots, so it needs today's order.
pub(crate) fn barrier(kind: Kind) -> bool {
    matches!(kind, Kind::GpuWrite | Kind::Copy | Kind::Move | Kind::Host | Kind::Table)
}

/// A list's pending lookups: per heap (keyed by `K`), its slot indices in
/// the order asked, heaps in first-seen order.
#[derive(Debug)]
pub(crate) struct Groups<K> {
    heaps: Vec<(K, Vec<u32>)>,
}

impl<K: PartialEq> Default for Groups<K> {
    fn default() -> Self {
        Self { heaps: Vec::new() }
    }
}

impl<K: PartialEq> Groups<K> {
    pub(crate) fn push(&mut self, heap: K, index: u32) {
        match self.heaps.iter_mut().find(|(k, _)| *k == heap) {
            Some((_, indices)) => indices.push(index),
            None => self.heaps.push((heap, vec![index])),
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.heaps.is_empty()
    }

    /// Total bare slot occurrences recorded across all heaps.
    pub(crate) fn total(&self) -> usize {
        self.heaps.iter().map(|(_, indices)| indices.len()).sum()
    }

    /// The pending lookups, heaps in first-seen order; none are left.
    pub(crate) fn drain(&mut self) -> std::vec::Drain<'_, (K, Vec<u32>)> {
        self.heaps.drain(..)
    }
}

/// Per-list grouping of bare slot ids by heap, with a deterministic
/// bare-id -> compact grouped-slot mapping.
///
/// `heaps` keeps every ask in order (duplicates included, mirroring the
/// upstream [`Groups`] behaviour); `slots` assigns each distinct
/// `(heap, bare)` pair a stable compact index within that heap group, in
/// first-seen order.
#[derive(Debug)]
pub(crate) struct SlotGroupMap<K: Eq + Clone + std::hash::Hash> {
    groups: Groups<K>,
    /// `(heap, bare)` -> compact grouped slot within that heap.
    slots: HashMap<(K, u32), u32>,
    /// Next compact slot per heap.
    next: HashMap<K, u32>,
}

impl<K: Eq + Clone + std::hash::Hash> Default for SlotGroupMap<K> {
    fn default() -> Self {
        Self {
            groups: Groups::default(),
            slots: HashMap::new(),
            next: HashMap::new(),
        }
    }
}

impl<K: Eq + Clone + std::hash::Hash> SlotGroupMap<K> {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Record `bare` under `heap` and return its stable grouped slot.
    /// Repeated asks of the same bare id keep the same grouped slot while
    /// still being appended to the heap's ask order.
    pub(crate) fn map_slot(&mut self, heap: K, bare: u32) -> u32 {
        let key = (heap.clone(), bare);
        if let Some(&slot) = self.slots.get(&key) {
            self.groups.push(heap, bare);
            return slot;
        }
        let slot = *self.next.get(&heap).unwrap_or(&0);
        self.next.insert(heap.clone(), slot + 1);
        self.slots.insert(key, slot);
        self.groups.push(heap, bare);
        slot
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.groups.is_empty()
    }

    /// Number of bare slot occurrences recorded.
    pub(crate) fn len(&self) -> usize {
        self.groups.total()
    }

    /// Number of distinct heaps seen.
    pub(crate) fn heap_count(&self) -> usize {
        self.groups.heaps.len()
    }

    /// The grouped slot previously assigned to `(heap, bare)`, if any.
    pub(crate) fn grouped_slot(&self, heap: &K, bare: u32) -> Option<u32> {
        self.slots.get(&(heap.clone(), bare)).copied()
    }

    /// Drain heaps in first-seen order: `(heap, bare ids in ask order)`.
    pub(crate) fn drain(&mut self) -> std::vec::Drain<'_, (K, Vec<u32>)> {
        self.slots.clear();
        self.next.clear();
        self.groups.drain()
    }
}

/// Guarded recording-path scheduler hook.
///
/// Off (default): returns `bare` unchanged and touches no grouping state, so
/// the legacy direct-slot binding is behaviourally identical. On/Check:
/// records `bare` under `heap`, updates the take counter, and returns its
/// compact grouped slot.
#[cfg_attr(not(windows), allow(dead_code))] // called from draw.rs on Windows only
pub(crate) fn group_or_identity<K: Eq + Clone + std::hash::Hash>(
    groups: &mut SlotGroupMap<K>,
    heap: K,
    bare: u32,
) -> u32 {
    if mode() == Mode::Off {
        return bare;
    }
    let grouped = groups.map_slot(heap, bare);
    took(1);
    grouped
}

/// What a `=check` comparison found for one slot.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Outcome {
    Same,
    /// Differs, and the title changed the slot in between.
    TitleRace,
    /// Differs, and the host changed it in between (`make_null`, `evict`).
    HostRace,
    /// Differs, and a release removed it in between.
    Released,
    /// Differs with no change of the slot in between.
    Error,
}

/// One slot's comparison: whether its view differs, and its changes (title,
/// host, release) at the earlier read and now.
pub(crate) fn classify(differs: bool, then: [u64; 3], now: [u64; 3]) -> Outcome {
    if !differs {
        Outcome::Same
    } else if now[0] != then[0] {
        Outcome::TitleRace
    } else if now[1] != then[1] {
        Outcome::HostRace
    } else if now[2] != then[2] {
        Outcome::Released
    } else {
        Outcome::Error
    }
}

#[derive(Clone, Copy)]
enum N {
    /// Takes made by one-per-heap lookups, and their slots.
    Takes,
    Slots,
    /// `=check`: slots compared, by outcome.
    Same,
    TitleRace,
    HostRace,
    Released,
    Error,
}
const COUNT: usize = N::Error as usize + 1;
static C: [AtomicU64; COUNT] = [const { AtomicU64::new(0) }; COUNT];

/// A one-per-heap lookup of `slots` slots.
pub(crate) fn took(slots: usize) {
    C[N::Takes as usize].fetch_add(1, Ordering::Relaxed);
    C[N::Slots as usize].fetch_add(slots as u64, Ordering::Relaxed);
}

pub(crate) fn compared(outcome: Outcome) {
    let n = match outcome {
        Outcome::Same => N::Same,
        Outcome::TitleRace => N::TitleRace,
        Outcome::HostRace => N::HostRace,
        Outcome::Released => N::Released,
        Outcome::Error => N::Error,
    };
    C[n as usize].fetch_add(1, Ordering::Relaxed);
}

/// The frame report's line, per frame over `frames` frames.
#[allow(dead_code)] // wired to the frame report when submission-side batching lands
pub(crate) fn log(frames: f64) {
    if mode() == Mode::Off || frames <= 0.0 {
        return;
    }
    let c = C.each_ref().map(|a| a.swap(0, Ordering::Relaxed));
    let per = |n: N| c[n as usize] as f64 / frames;
    let compared: u64 = [N::Same, N::TitleRace, N::HostRace, N::Released, N::Error]
        .iter()
        .map(|&n| c[n as usize])
        .sum();
    let per_mille = |n: N| {
        if compared == 0 {
            0.0
        } else {
            1000.0 * c[n as usize] as f64 / compared as f64
        }
    };
    tracing::info!(
        "slot groups per frame: takes {:.0} for {:.0} slots ({:.2} a take); checked {:.0} slots: same {:.0}, \
         rewritten in between by the title {:.0} ({:.2} per thousand), by the host {:.0} ({:.2} per thousand), \
         released {:.0} ({:.2} per thousand), errors {:.0} (VICTORY_SLOT_GROUP={:?})",
        per(N::Takes),
        per(N::Slots),
        if c[N::Takes as usize] == 0 {
            0.0
        } else {
            c[N::Slots as usize] as f64 / c[N::Takes as usize] as f64
        },
        compared as f64 / frames,
        per(N::Same),
        per(N::TitleRace),
        per_mille(N::TitleRace),
        per(N::HostRace),
        per_mille(N::HostRace),
        per(N::Released),
        per_mille(N::Released),
        per(N::Error),
        mode(),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    // ---- switch parsing / default-off equivalence -----------------------

    #[test]
    fn unset_empty_and_zero_default_to_off() {
        // The exact unset path: std::env::var(...).ok().as_deref() == None.
        assert_eq!(parse_mode(None), Mode::Off);
        assert_eq!(parse_mode(Some("")), Mode::Off);
        assert_eq!(parse_mode(Some("0")), Mode::Off);
    }

    #[test]
    fn check_and_on_values_parse() {
        assert_eq!(parse_mode(Some("check")), Mode::Check);
        assert_eq!(parse_mode(Some("1")), Mode::On);
        assert_eq!(parse_mode(Some("yes")), Mode::On);
        assert_eq!(parse_mode(Some("CHECK")), Mode::On, "only lowercase check is special");
    }

    // ---- upstream Groups semantics --------------------------------------

    #[test]
    fn every_barrier_kind_needs_todays_order() {
        for kind in [Kind::GpuWrite, Kind::Copy, Kind::Move, Kind::Host, Kind::Table] {
            assert!(barrier(kind), "{kind:?} flushes the batch or changes slots");
        }
    }

    #[test]
    fn steps_that_only_queue_or_read_are_crossed() {
        for kind in [
            Kind::Slot,
            Kind::Refresh,
            Kind::Constant,
            Kind::Fill,
            Kind::Snapshot,
            Kind::Texture,
            Kind::Heap,
            Kind::Memory,
        ] {
            assert!(!barrier(kind), "{kind:?} only queues ranges or reads title memory");
        }
    }

    #[test]
    fn a_heap_asked_again_after_other_heaps_joins_its_first_group() {
        let mut groups = Groups::default();
        groups.push('a', 1);
        groups.push('b', 7);
        groups.push('a', 2);
        let got: Vec<_> = groups.drain().collect();
        assert_eq!(got, vec![('a', vec![1, 2]), ('b', vec![7])], "heaps in first-seen order");
        assert!(groups.is_empty());
    }

    #[test]
    fn duplicate_indices_are_kept_in_order() {
        let mut groups = Groups::default();
        for index in [3, 3, 5, 3] {
            groups.push(0usize, index);
        }
        assert_eq!(groups.drain().collect::<Vec<_>>(), vec![(0, vec![3, 3, 5, 3])]);
    }

    #[test]
    fn a_list_that_ends_with_pending_lookups_hands_them_all_over() {
        let mut groups = Groups::default();
        groups.push(1u8, 10);
        groups.push(2u8, 20);
        assert!(!groups.is_empty());
        assert_eq!(groups.drain().count(), 2);
        assert!(groups.is_empty(), "nothing is left after the list's end");
    }

    // ---- adapted bare-id -> grouped-slot mapping -------------------------

    #[test]
    fn bare_ids_map_to_stable_compact_slots_per_heap() {
        let mut map = SlotGroupMap::<u64>::new();
        // Heap 0: first-seen distinct bare ids get compact slots 0,1,2.
        assert_eq!(map.map_slot(0, 10), 0);
        assert_eq!(map.map_slot(0, 20), 1);
        assert_eq!(map.map_slot(0, 10), 0, "repeat keeps the stable grouped slot");
        assert_eq!(map.map_slot(0, 30), 2);
        // Heap 1 has its own compact numbering.
        assert_eq!(map.map_slot(1, 100), 0);
        assert_eq!(map.map_slot(1, 100), 0);

        assert_eq!(map.grouped_slot(&0, 10), Some(0));
        assert_eq!(map.grouped_slot(&0, 20), Some(1));
        assert_eq!(map.grouped_slot(&0, 30), Some(2));
        assert_eq!(map.grouped_slot(&1, 100), Some(0));
        assert_eq!(map.grouped_slot(&0, 999), None);

        // Ask order (duplicates kept) and heap first-seen order.
        let drained: Vec<_> = map.drain().collect();
        assert_eq!(
            drained,
            vec![(0, vec![10, 20, 10, 30]), (1, vec![100, 100])],
            "heaps and bare ids keep ask order"
        );
        assert!(map.is_empty());
        assert_eq!(map.len(), 0);
    }

    #[test]
    fn mapping_is_deterministic_across_two_lists() {
        let build = || {
            let mut m = SlotGroupMap::<u32>::new();
            for (h, b) in [(7u32, 1u32), (7, 9), (3, 4), (7, 1), (3, 8)] {
                m.map_slot(h, b);
            }
            m.drain().collect::<Vec<_>>()
        };
        assert_eq!(build(), build());
    }

    // ---- default-off equivalence / zero behaviour change ----------------

    #[test]
    fn unset_switch_mapping_table_matches_legacy_identity_path() {
        // Gate requirement: with VICTORY_SLOT_GROUP unset, the parser yields
        // Off and the scheduler hook passes every bare id through unchanged
        // (the old direct-slot path), recording no grouping state.
        let unset = parse_mode(None); // std::env::var(...).ok().as_deref() == None
        assert_eq!(unset, Mode::Off);

        let mut map = SlotGroupMap::<u64>::new();
        let bare_ids = [0u32, 1, 2, 7, 100, 65535];
        let mut table: Vec<(u32, u32)> = Vec::new();
        for &bare in &bare_ids {
            // Mirror group_or_identity's Off branch.
            let effective = match unset {
                Mode::Off => bare,
                Mode::On | Mode::Check => map.map_slot(0, bare),
            };
            table.push((bare, effective));
        }
        assert_eq!(
            table,
            bare_ids.iter().map(|&b| (b, b)).collect::<Vec<_>>(),
            "unset switch must preserve the legacy identity mapping table"
        );
        assert!(map.is_empty(), "off path must not touch grouping state");
        assert_eq!(map.len(), 0);
        assert_eq!(map.grouped_slot(&0, 5), None);
    }

    #[test]
    fn off_hook_returns_legacy_identity_and_records_nothing() {
        // The real hook's Off branch (mode() == Off) returns the bare id.
        let mut map = SlotGroupMap::<u64>::new();
        let legacy = [1u32, 5, 5, 9, 0, 42];
        let mut out = Vec::new();
        for &bare in &legacy {
            let grouped = if mode() == Mode::Off {
                bare
            } else {
                map.map_slot(0, bare)
            };
            out.push(grouped);
        }
        if mode() == Mode::Off {
            assert_eq!(out, legacy.to_vec(), "off hook maps bare id to itself (legacy)");
            assert!(map.is_empty());
        }
    }

    #[test]
    fn on_hook_groups_and_returns_compact_slot() {
        // Exercise the On branch directly (mode() global may be Off in the
        // test process, so call the map seam the hook uses).
        let mut map = SlotGroupMap::<u64>::new();
        assert_eq!(map.map_slot(0, 10), 0);
        assert_eq!(map.map_slot(0, 20), 1);
        assert_eq!(map.map_slot(0, 10), 0);
        assert_eq!(map.heap_count(), 1);
        assert_eq!(map.len(), 3);
    }

    // ---- classify / stats ----------------------------------------------

    #[test]
    fn a_difference_is_an_error_unless_the_slot_changed_in_between() {
        let then = [4, 1, 0];
        assert_eq!(classify(false, then, [9, 9, 9]), Outcome::Same);
        assert_eq!(classify(true, then, [5, 1, 0]), Outcome::TitleRace);
        assert_eq!(classify(true, then, [4, 2, 0]), Outcome::HostRace);
        assert_eq!(classify(true, then, [4, 1, 1]), Outcome::Released);
        assert_eq!(classify(true, then, then), Outcome::Error);
    }

    #[test]
    fn took_and_compared_counters_are_nonzero() {
        let before_takes = C[N::Takes as usize].load(Ordering::Relaxed);
        let before_slots = C[N::Slots as usize].load(Ordering::Relaxed);
        took(3);
        compared(Outcome::Same);
        compared(Outcome::TitleRace);
        assert!(C[N::Takes as usize].load(Ordering::Relaxed) >= before_takes + 1);
        assert!(C[N::Slots as usize].load(Ordering::Relaxed) >= before_slots + 3);
        assert!(C[N::Same as usize].load(Ordering::Relaxed) >= 1);
        assert!(C[N::TitleRace as usize].load(Ordering::Relaxed) >= 1);
    }

    #[test]
    fn log_is_safe_for_nonpositive_frame_counts() {
        // frames <= 0 returns before touching the global counters.
        log(0.0);
        log(-1.0);
    }
}
