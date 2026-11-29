//! LDS addresses past the program's allocation, as the console treats them.
//!
//! The console bounds a workgroup's LDS accesses by its allocation: a read
//! past it returns 0, a write or an atomic there does nothing (and an atomic
//! returns 0). The host's group-shared array is the allocation followed by
//! the wave64-on-wave32 helpers' slots (`half_sync` counters, `exchange`
//! slots, `wave_base`'s counter), and past the array the access is
//! undefined. `a1bf269d5b19f025` (a radix sort pass) writes its prefix sums
//! at `1280 + 4 * (group * 256 + thread)`: past its 2,560 bytes for every
//! group but the first, and in group 1 right over the half-wave sync
//! counters. Its halves then waited at syncs whose counters another half had
//! overwritten (site 48, about once a dispatch in game, 2026-11-30 J1–J3).
//!
//! So every LDS access checks its dword against the allocation: reads give 0
//! past it, writes and atomics there are skipped. (A constant address folds
//! the check away.) Tested on Metal: victory-gpu
//! `half_sync_repro_tests::writes_past_the_lds_allocation_leave_the_half_sync_slots_alone`.

use super::*;

impl Lower<'_> {
    /// The LDS dword at byte `a + bytes` (dword-aligned): its pointer, at
    /// dword 0 when past the program's allocation, and whether it is inside.
    pub(super) fn lds_dword(&mut self, a: V, bytes: u32) -> (V, V) {
        let c = self.cur;
        let o = self.s.m.i32(bytes);
        let at = self.s.m.bin(c, Bin::Add, a, o);
        let two = self.s.m.i32(2);
        let index = self.s.m.bin(c, Bin::LShr, at, two);
        let own = self.s.m.i32(self.lds_own);
        let inside = self.s.m.cmp(c, pred::IULT, index, own);
        let zero = self.s.m.i32(0);
        let index = self.s.m.select(c, inside, index, zero);
        let lds = self.s.lds();
        (self.s.m.element(c, lds, index), inside)
    }

    /// A value read at an LDS dword: 0 when it was past the allocation.
    pub(super) fn lds_inside(&mut self, inside: V, x: V) -> V {
        let zero = self.s.m.i32(0);
        self.s.m.select(self.cur, inside, x, zero)
    }

    /// The lanes that write or update an LDS dword: those of `guard` (all
    /// without one) whose dword is inside the allocation.
    pub(super) fn lds_guard(&mut self, guard: Option<V>, inside: V) -> V {
        match guard {
            Some(g) => self.s.m.bin(self.cur, Bin::And, g, inside),
            None => inside,
        }
    }

    /// An LDS atomic's result `r`: 0 in the lanes of `guard` (all without
    /// one) whose dword was past the allocation; other lanes keep `r`.
    pub(super) fn lds_outside_zero(&mut self, guard: Option<V>, inside: V, r: V) -> V {
        let c = self.cur;
        let t = self.s.m.bool(true);
        let outside = self.s.m.bin(c, Bin::Xor, inside, t);
        let zeroed = match guard {
            Some(g) => self.s.m.bin(c, Bin::And, g, outside),
            None => outside,
        };
        let zero = self.s.m.i32(0);
        self.s.m.select(c, zeroed, zero, r)
    }
}

