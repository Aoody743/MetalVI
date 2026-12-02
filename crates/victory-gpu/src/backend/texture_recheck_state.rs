//! State and snapshot checks for title-filled texture rechecks.

const STEP: usize = 64 << 10;
const SAMPLE: usize = 256;
pub(super) const MOST_REFILLS: u32 = 3;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Entry {
    pub memory: u64,
    pub bytes: u64,
    pub print: [u8; 16],
    pub pending: Option<[u8; 16]>,
    pub refills: u32,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Look {
    Same,
    Waiting,
    Refill,
    Volatile,
}

pub(super) fn look(e: &mut Entry, now: [u8; 16]) -> Look {
    if now == e.print {
        e.pending = None;
        return Look::Same;
    }
    let settled = e.pending == Some(now);
    e.pending = Some(now);
    if !settled {
        Look::Waiting
    } else if e.refills >= MOST_REFILLS {
        Look::Volatile
    } else {
        Look::Refill
    }
}

/// A delayed observation is meaningful only for the entry it sampled.
pub(super) fn observe(e: &mut Entry, sampled: &Entry, now: [u8; 16]) -> Option<Look> {
    (*e == *sampled).then(|| look(e, now))
}

/// A queued refill must still refer to the entry that was found settled.
pub(super) fn ready(e: &Entry, queued: &Entry) -> bool {
    e == queued && e.pending.is_some_and(|p| p != e.print) && e.refills < MOST_REFILLS
}

/// Fingerprint of the texture's tiled title memory.
pub(super) fn print(b: &[u8]) -> [u8; 16] {
    let mut h = blake3::Hasher::new();
    let mut at = 0;
    while at < b.len() {
        h.update(&b[at..(at + SAMPLE).min(b.len())]);
        at += STEP;
    }
    h.update(&b[b.len().saturating_sub(SAMPLE)..]);
    h.update(&(b.len() as u64).to_le_bytes());
    h.finalize().as_bytes()[..16].try_into().unwrap_or([0; 16])
}

/// Require the same length and sampled fingerprint as the settled observation.
/// As with the recheck itself, changes outside the sampled bytes are not seen.
pub(super) fn snapshot_matches(expected: Option<(u64, [u8; 16])>, tiled: &[u8]) -> bool {
    expected.is_none_or(|(bytes, fingerprint)| bytes == tiled.len() as u64 && print(tiled) == fingerprint)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry() -> Entry {
        Entry { memory: 1, bytes: 4, print: print(b"old!"), pending: None, refills: 0 }
    }

    #[test]
    fn changed_memory_must_settle_before_refill() {
        let mut e = entry();
        let changed = print(b"new!");
        assert_eq!(look(&mut e, changed), Look::Waiting);
        assert_eq!(look(&mut e, changed), Look::Refill);
        assert!(ready(&e, &e));
        assert!(snapshot_matches(Some((4, changed)), b"new!"));
        assert!(!snapshot_matches(Some((4, changed)), b"next"));
        assert!(!snapshot_matches(Some((5, changed)), b"new!"));
        assert!(snapshot_matches(None, b"next"));
    }

    #[test]
    fn a_second_change_must_settle_again() {
        let mut e = entry();
        assert_eq!(look(&mut e, [2; 16]), Look::Waiting);
        assert_eq!(look(&mut e, [3; 16]), Look::Waiting);
        assert_eq!(look(&mut e, [3; 16]), Look::Refill);
        e.print = [3; 16];
        e.pending = None;
        e.refills = MOST_REFILLS;
        assert_eq!(look(&mut e, [4; 16]), Look::Waiting);
        assert_eq!(look(&mut e, [4; 16]), Look::Volatile);
        assert_eq!(look(&mut e, [3; 16]), Look::Same);
        assert_eq!(e.pending, None);
    }

    #[test]
    fn stale_observations_and_queued_entries_do_not_touch_reused_handles() {
        let old = entry();
        let mut replacement = Entry { memory: 2, ..old };
        assert_eq!(observe(&mut replacement, &old, print(b"new!")), None);
        assert_eq!(replacement.pending, None);
        assert!(!ready(&replacement, &old));

        let mut settled = old;
        settled.pending = Some(print(b"new!"));
        let queued = settled;
        settled.pending = Some(print(b"next"));
        assert!(!ready(&settled, &queued));
    }

    #[test]
    fn same_and_volatile_entries_are_not_refilled() {
        let mut e = entry();
        e.pending = Some(print(b"new!"));
        let original = e.print;
        assert_eq!(look(&mut e, original), Look::Same);
        assert!(!ready(&e, &e));
        e.refills = MOST_REFILLS;
        let changed = print(b"new!");
        assert_eq!(look(&mut e, changed), Look::Waiting);
        assert_eq!(look(&mut e, changed), Look::Volatile);
        assert!(!ready(&e, &e));
    }
}
