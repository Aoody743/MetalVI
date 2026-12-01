//! `BAREMETAL_TRACE_BVH_COPIES=1` (#496, #227): logs the BVH builder's copy-shaped dispatches and
//! flags a structure copy past the reported size or into another structure. The switch page says
//! what each line means. Off, a dispatch pays one `OnceLock` load. Hooked from `ic_trace`.
//
// T3.1 phase 1 adaptation (BareMetalVI/BareMetalVI@9b1ad561e2210dc02ea3d03625566a73cbfb24b8):
// only the pure classification core (upstream lines 15-140) is ported. The live GPU snapshot and
// present hooks (`is_enabled`, `after`, `row_words`, `head_now`, `present`, `log_snap`, `State`,
// `Snap` and the global statics) depend on `baremetal_gpu` live types (`MetalList`/`MetalTitle`,
// `Root`/`View`, `ResourceBackend`, `Metal`, `crate::pipeline::*`) that do not exist in this repo;
// they are deferred to phase 2 after T2.4. The upstream `super::list::View` enum is replaced by the
// local `CopyView` below; the live backend mapping is wired in phase 2. Test assertions are unchanged.

use std::collections::BTreeMap;

/// D3D12 places ray-tracing structures on 256-byte boundaries.
const STRUCTURE_ALIGN: u64 = 256;

/// The two root-view kinds the copy-shape classifier distinguishes. In the
/// upstream crate these are `baremetal_gpu::native::list::View::Srv/Uav`; the
/// live mapping to our backend views is added in phase 2 (T2.4).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CopyView {
    Srv,
    Uav,
}

/// A root SRV in parameter 0 and a root UAV in parameter 1, and no other root view.
pub(crate) fn is_copy_shape(views: &[(u8, CopyView)]) -> bool {
    let mut v = views.to_vec();
    v.sort_by_key(|&(slot, _)| slot);
    v == [(0, CopyView::Srv), (1, CopyView::Uav)]
}

/// The bytes the copy program moves for a source whose header dword 1 is `dword1` (#227).
pub(crate) fn header_size(dword1: u32) -> u64 {
    u64::from(dword1) * 64 + 64
}

/// Whether a copy of `size` bytes runs past the size the title last reported for its source.
pub(crate) fn past_reported(size: u64, reported: Option<u64>) -> bool {
    reported.is_some_and(|r| size > r)
}

pub(crate) fn ranges_overlap(a: u64, a_len: u64, b: u64, b_len: u64) -> bool {
    a_len > 0 && b_len > 0 && a < b.saturating_add(b_len) && b < a.saturating_add(a_len)
}

/// A known structure: its size, first two header dwords and the present it was last seen at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Structure {
    pub(crate) size: u64,
    pub(crate) head: [u32; 2],
    pub(crate) frame: u64,
}

/// A known structure a range meets, and whether its header still reads as last seen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Met {
    pub(crate) at: u64,
    pub(crate) structure: Structure,
    pub(crate) intact: bool,
}

/// The structures seen so far, by address.
#[derive(Default)]
pub(crate) struct Structures {
    map: BTreeMap<u64, Structure>,
}

impl Structures {
    pub(crate) fn note(&mut self, at: u64, structure: Structure) {
        if at == 0 || structure.size == 0 {
            return;
        }
        self.map.insert(at, structure);
    }

    /// The structures other than the one at `at` that `[at, at + size)` meets. `head_now` reads a
    /// header as it is now. A structure whose header changed is reported once and forgotten.
    pub(crate) fn meets(
        &mut self,
        at: u64,
        size: u64,
        head_now: impl Fn(u64) -> Option<[u32; 2]>,
    ) -> Vec<Met> {
        let met: Vec<Met> = self
            .map
            .range(..at.saturating_add(size))
            .filter(|&(&a, s)| a != at && ranges_overlap(at, size, a, s.size))
            .map(|(&a, s)| Met {
                at: a,
                structure: *s,
                intact: head_now(a) == Some(s.head),
            })
            .collect();
        for m in met.iter().filter(|m| !m.intact) {
            self.map.remove(&m.at);
        }
        met
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.map.len()
    }
}

/// What a dispatch of the copy shape turned out to be.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    /// The source and the destination are one address.
    InPlace,
    /// The source is not 256-byte aligned, so it is not a structure.
    Record,
    /// The destination starts with the source's header: `size` bytes copied.
    Copy { size: u64 },
    /// A post-build size written to the destination.
    Info { reported: u64 },
}

/// Classifies one dispatch from its addresses and the first dwords of each end after it ran.
pub(crate) fn classify(src_at: u64, dst_at: u64, src: &[u32], dst: &[u32]) -> Option<Kind> {
    let ([s0, s1, ..], [d0, d1, ..]) = (src, dst) else {
        return None;
    };
    Some(if src_at == dst_at {
        Kind::InPlace
    } else if !src_at.is_multiple_of(STRUCTURE_ALIGN) {
        Kind::Record
    } else if [s0, s1] == [d0, d1] && dst_at.is_multiple_of(STRUCTURE_ALIGN) {
        Kind::Copy {
            size: header_size(*s1),
        }
    } else {
        Kind::Info {
            reported: u64::from(*d0) | u64::from(*d1) << 32,
        }
    })
}

#[cfg(test)]
#[path = "bvh_copy_trace_tests.rs"]
mod tests;
