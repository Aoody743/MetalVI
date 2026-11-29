//! `VICTORY_METAL_SLOT_SAFE=1` (off by default until a game run confirms
//! it): view heap slots brought up to date before a command buffer is
//! committed.
//!
//! A slot of a Metal view heap is written when a dispatch binds it: the
//! descriptors the title wrote since (`note_slot_dirty`) and the slots a
//! remap made stale are resolved then, not when the title writes them. A
//! title list recorded before such a write reads the slot when it runs
//! (descriptors are read at execution, so the title may write them after
//! recording), and unless another dispatch binds the heap first it reads
//! the previous entry: last frame's buffer, or a mirror of pages the title
//! has since remapped. Here, before the commit, every such slot of the
//! heaps the batch's ops bound is resolved: the binding layer's heaps
//! (`metal_prep::sync`: title writes and remap-stale buffer views) and the
//! record step's (`sync_heap`: title writes).

use std::collections::HashSet;
use std::sync::Arc;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

use super::{DIRTY_SLOTS, MetalBackend, MetalOp, prep};

/// Set by every title descriptor write noted for the record step's heaps;
/// cleared once none of its heaps has a write left to sync.
pub(super) static RECORD_DIRTY: AtomicBool = AtomicBool::new(false);

/// The switch's value: on only for `1`.
pub(crate) fn parse(v: Option<&str>) -> bool {
    v.is_some_and(|v| v.trim() == "1")
}

pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse(std::env::var("VICTORY_METAL_SLOT_SAFE").ok().as_deref());
        if on {
            tracing::warn!("VICTORY_METAL_SLOT_SAFE=1: heap slots written or made stale after recording are resolved before each commit");
        }
        on
    })
}

/// The GPU addresses of the view and sampler heaps `ops` bind.
pub(crate) fn heaps_of(ops: &[Arc<MetalOp>]) -> HashSet<u64> {
    let mut out = HashSet::new();
    let mut add = |h: &Option<victory_metal::Buffer>| {
        if let Some(b) = h {
            out.insert(b.gpu_address);
        }
    };
    for op in ops {
        match &**op {
            MetalOp::Dispatch(c) => {
                add(&c.heap);
                add(&c.sampler_heap);
            }
            MetalOp::DispatchIndirect(c) => {
                add(&c.heap);
                add(&c.sampler_heap);
            }
            MetalOp::Draw(d) => {
                for s in &d.stages {
                    add(&s.heap);
                    add(&s.sampler_heap);
                }
            }
            MetalOp::Clear(_) | MetalOp::Copy(_) | MetalOp::FloatRowReadback { .. } | MetalOp::BufferCopy { .. } | MetalOp::Resolve(_) | MetalOp::Ambient(_) => {}
        }
    }
    out
}

impl MetalBackend {
    /// Before the command buffer holding `ops` is committed: resolves the
    /// slots of the heaps they bind that the title wrote, or a remap made
    /// stale, since they were last resolved. Does nothing unless
    /// `VICTORY_METAL_SLOT_SAFE=1`; one atomic load per layer when nothing
    /// changed. False if a heap could not be synced (its uploads failed).
    pub(crate) fn sync_pending_slots(&self, ops: &[Arc<MetalOp>]) -> bool {
        if !on() {
            return true;
        }
        let heaps = heaps_of(ops);
        if heaps.is_empty() {
            return true;
        }
        self.sync_slots(Some(&heaps))
    }

    /// [`Self::sync_pending_slots`] for every heap (for a caller that does
    /// not know the ops, such as the execution timeline's prepare hook).
    pub(crate) fn sync_all_pending_slots(&self) -> bool {
        if !on() {
            return true;
        }
        self.sync_slots(None)
    }

    /// Both layers' slots of the heaps whose buffers are in `heaps` (all: `None`).
    pub(crate) fn sync_slots(&self, heaps: Option<&HashSet<u64>>) -> bool {
        prep::sync(self, heaps);
        if !RECORD_DIRTY.swap(false, Ordering::AcqRel) {
            return true;
        }
        let dirty: Vec<usize> = DIRTY_SLOTS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map(|m| m.iter().filter(|(_, s)| !s.is_empty()).map(|(&k, _)| k).collect())
            .unwrap_or_default();
        // Only heaps the record step made (a title heap it never bound has
        // no Metal heap to write; its bind syncs it).
        let (due, left_out): (Vec<usize>, Vec<usize>) = {
            let made = self.heaps.lock().unwrap_or_else(|e| e.into_inner());
            let known: Vec<usize> = dirty.into_iter().filter(|k| made.contains_key(k)).collect();
            known.into_iter().partition(|k| heaps.is_none_or(|set| made.get(k).is_some_and(|h| set.contains(&h.buffer.gpu_address))))
        };
        let mut ok = true;
        for key in due {
            let heap = crate::descriptor::heap(key as crate::object::This);
            ok &= self.sync_heap(key, heap.count(), heap.samplers()).is_some();
        }
        if !left_out.is_empty() || !ok {
            RECORD_DIRTY.store(true, Ordering::Release);
        }
        ok
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_is_on_only_for_one() {
        assert!(!parse(None));
        assert!(!parse(Some("")));
        assert!(!parse(Some("0")));
        assert!(!parse(Some("on")));
        assert!(parse(Some("1")));
    }
}
