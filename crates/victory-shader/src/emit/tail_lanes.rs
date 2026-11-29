//! The lanes past a dispatch's count of threads, kept running as lanes outside EXEC.
//!
//! The console's `DispatchX` launches the last thread group of a dispatch counted in threads
//! with the lanes past the count switched off: they are outside EXEC from the first
//! instruction, a wave none of whose lanes is counted is not launched, and the group's
//! barriers wait only for the waves that were. The structure builder's programs
//! (`XboxBvhBuilder.dll`, [`crate::spill::is_spilled`]) count on it: `s_bcnt1 exec` is the
//! number of counted lanes, a wave prefix over the saved EXEC leaves the others out, and
//! nothing of theirs is stored.
//!
//! [`Counted::Leave`] has those lanes leave at once (`shader.rs`
//! `USER_DISPATCH_THREADS_X`). That needs every remaining lane to finish on its own: not
//! where two host waves of 32 stand for a console wave of 64 and exchange their halves
//! through LDS (a half whose lanes all left never arrives and the other waits for it until
//! the poll limit), nor where a group barrier would wait for lanes that left. Before
//! [`Counted::Keep`] such programs had no tail at all, so the host refused a partial last
//! group (`victory-gpu` `dispatch_dims::plan`) and the builder was turned off (run
//! `run3-rtB-1129-1020`: Box32Rehydration, `28918b7150a7aad5`, wave64 on 32-lane waves).
//!
//! [`Counted::Keep`] keeps the lanes past the count running through the same code, so
//! exchanges and barriers meet as with a full group, but makes them count as lanes outside
//! EXEC where the console could tell the difference:
//! - their memory side effects (buffer, image and global stores and atomics, LDS writes and
//!   atomics) and their loads by address are guarded by `inside` ([`Lower::inside`]);
//! - every lane mask read as data that holds only lanes in EXEC (a ballot: `s_bcnt1 exec`,
//!   `v_mbcnt`, `s_ff1`), every wave reduction or prefix of a whole-wave section over the
//!   saved EXEC, a wave-wide branch decision, "some lane" SCC and the first lane under a
//!   guard leave them out.
//!
//! What the host still does differently (shortcuts): a cross-lane read outside a whole-wave
//! section (`ds_swizzle`, `ds_bpermute`, DPP, `v_permlane*`, `v_readlane`) of a lane past
//! the count gives that lane's value, where the console gives 0 or the stale register;
//! a mask that holds lanes outside EXEC (a complement of EXEC, a constant) read as data
//! gives the bits those lanes compute; a wave none of whose lanes is counted runs (its side
//! effects guarded, its loops bounded by [`super::LOOP_LIMIT`]). The builder's programs read
//! other lanes only from lower ones (scans) or under the saved EXEC (reductions); the
//! counted lanes are always the lowest of the group.
//!
//! `VICTORY_TAIL_LANES=0`: no [`Counted::Keep`]; those programs have no tail, as before.

use super::*;

/// How the lanes past a dispatch's count of threads are treated ([`super::lower_counted`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Counted {
    /// The program is not dispatched by a count of threads: every lane is counted.
    No,
    /// The lanes past the count leave at once.
    Leave,
    /// The lanes past the count run on as lanes outside EXEC (see the module).
    Keep,
}

/// Whether programs whose lanes cannot leave keep them as lanes outside EXEC
/// (`VICTORY_TAIL_LANES`, on unless `0`).
pub(crate) fn tail_lanes_on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_TAIL_LANES.get() {
        return on;
    }
    std::env::var_os("VICTORY_TAIL_LANES").is_none_or(|v| v != "0")
}

#[cfg(test)]
thread_local! {
    /// A test's choice for [`tail_lanes_on`], for its thread only.
    pub(crate) static TEST_TAIL_LANES: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Whether the title dispatches the program by a count of threads whose last group may be
/// partial: the structure builder's programs of one dimension. Their lanes past the count must
/// not act as counted lanes (they count the lanes of a wave and store). They leave at once,
/// except where a group barrier would wait for lanes that left or where two host waves of 32
/// stand for a console wave (they exchange, which takes all lanes): there they run on as lanes
/// outside EXEC.
pub(super) fn counted_in_threads(parts: &Parts) -> Counted {
    let StageIo::Cs(cs) = &parts.native.io else {
        return Counted::No;
    };
    let counted = cs.threads[0] > 1 && cs.threads[1..] == [1, 1] && crate::spill::is_spilled(parts.native);
    let half_waves = parts.native.wave64 && host_max_wave() < 64;
    let barrier = parts.p.blocks.iter().flat_map(|b| &b.insts).any(|i| i.name() == "s_barrier");
    counted_mode(counted, half_waves, barrier)
}

/// Whether a program counted in threads (`counted`) must keep its lanes past the count:
/// a console wave of 64 run as two host waves of 32 (`half_waves`), or a group barrier.
pub(crate) fn counted_mode(counted: bool, half_waves: bool, barrier: bool) -> Counted {
    match (counted, half_waves || barrier) {
        (false, _) => Counted::No,
        (true, false) => Counted::Leave,
        (true, true) if tail_lanes_on() => Counted::Keep,
        (true, true) => Counted::No,
    }
}

impl Lower<'_> {
    /// [`Counted::Keep`]: the dispatch's count of threads (0: all of every group) asked of the
    /// host, so that it may launch a partial last group.
    pub(super) fn keep_tail(&mut self) {
        let width = self.s.threads.expect("compute thread count")[0];
        let _ = self.host_word(RootType::Other(crate::emit::USER_DISPATCH_THREADS_X), 0, width);
        self.keep_tail = true;
    }

    /// [`Counted::Keep`]: whether this lane is counted (its X thread number in the dispatch is
    /// below the count, or the count is 0), made in the entry block on first use (after the
    /// wave halves have taken their thread numbers). None: every lane is.
    pub(super) fn inside(&mut self) -> Option<V> {
        if !self.keep_tail {
            return None;
        }
        if let Some(v) = self.inside {
            return Some(v);
        }
        let e = self.s.entry;
        let width = self.s.threads.expect("compute thread count")[0];
        let limit = self.host_word(RootType::Other(crate::emit::USER_DISPATCH_THREADS_X), 0, width);
        let Val::I32(group) = self.compute_id("groupId.i32", 94, 0) else {
            unreachable!()
        };
        // the console's thread number, as the program sees it (the counted lanes are the
        // lowest of the group, and with two host waves a console wave's lowest lanes)
        let Val::I32(thread) = self.thread_id(0) else {
            unreachable!()
        };
        let width = self.s.m.i32(width);
        let first = self.s.m.bin(e, Bin::Mul, group, width);
        let zero = self.s.m.i32(0);
        let all = self.s.m.cmp(e, pred::EQ, limit, zero);
        let before = self.s.m.cmp(e, pred::IULT, first, limit);
        let left = self.s.m.bin(e, Bin::Sub, limit, first);
        let below = self.s.m.cmp(e, pred::IULT, thread, left);
        let below = self.s.m.bin(e, Bin::And, before, below);
        let v = self.s.m.bin(e, Bin::Or, all, below);
        self.inside = Some(v);
        Some(v)
    }

    /// `bit` (a lane's bit of a mask that holds only lanes in EXEC) of a counted lane; 0 for
    /// the others.
    pub(super) fn counted_bit(&mut self, bit: V, at: usize) -> V {
        match self.inside() {
            Some(inside) => self.s.m.bin(at, Bin::And, bit, inside),
            None => bit,
        }
    }

    /// [`Self::counted_bit`] for the bit of mask `lo` (a low dword) where it is one of the
    /// masks that hold only lanes in EXEC; else `bit`.
    pub(super) fn counted_mask_bit(&mut self, lo: Value, bit: V, at: usize) -> V {
        if self.keep_tail && self.x.st.active.contains(&lo) {
            self.counted_bit(bit, at)
        } else {
            bit
        }
    }

    /// A lane's vote `mine` for a branch the wave takes together when some lane's holds
    /// (`any`) or when every lane's does: a lane past the count speaks neither way.
    pub(super) fn counted_vote(&mut self, mine: V, any: bool, at: usize) -> V {
        match self.inside() {
            Some(inside) if any => self.s.m.bin(at, Bin::And, mine, inside),
            Some(inside) => {
                let t = self.s.m.bool(true);
                let outside = self.s.m.bin(at, Bin::Xor, inside, t);
                self.s.m.bin(at, Bin::Or, mine, outside)
            }
            None => mine,
        }
    }

    /// The guard `g` of instruction `i` of IR block `b`, and [`Self::inside`] where it is one
    /// of [`Self::tail_guarded`]: a lane past the count stores nothing.
    pub(super) fn tail_guard(&mut self, b: usize, i: usize, g: Option<V>) -> Option<V> {
        if !self.keep_tail || !Self::tail_guarded(&self.x.p.blocks[b].insts[i]) {
            return g;
        }
        let c = self.cur;
        let inside = self.inside().expect("keep_tail");
        Some(match g {
            Some(g) => self.s.m.bin(c, Bin::And, g, inside),
            None => inside,
        })
    }

    /// Whether `inst` has a memory side effect (or reads memory by address) that a lane
    /// outside EXEC does not have: guarded by [`Self::inside`] under [`Counted::Keep`].
    pub(super) fn tail_guarded(inst: &Inst) -> bool {
        let name = inst.name();
        match inst.fields {
            Fields::Buffer { .. } | Fields::Image { .. } => {
                name.contains("store") || name.contains("atomic")
            }
            // loads too: a lane past the count reads at an address of its own making, which
            // the memory directory would note as a page to map
            Fields::Flat { .. } => true,
            Fields::Ds { .. } => {
                !(name.starts_with("ds_read") || name.starts_with("ds_swizzle") || name.contains("permute"))
            }
            _ => false,
        }
    }
}
