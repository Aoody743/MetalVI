//! Half-wave sync of a console wave's two host wave32 halves (`Lower::half_sync_at`).

use super::*;

impl Lower<'_> {
    /// Synchronizes only the two host wave32 halves of this thread's console wave via a
    /// bounded per-wave LDS atomic counter + TGSM memory fence (`dx.op.barrier(8)`), without
    /// waiting for other console waves in the threadgroup. Returns the continuation block.
    pub(super) fn half_sync_at(&mut self, at: usize) -> usize {
        let Some((sync_base, n_waves)) = self.half_sync_slot else {
            self.group_sync(at);
            return at;
        };
        let i32t = self.s.t.i32;
        let i1t = self.s.t.i1;
        let void = self.s.t.void;
        let w = if n_waves == 1 {
            self.s.m.i32(0)
        } else {
            self.console_wave()
        };
        let base_v = self.s.m.i32(sync_base);
        let sync_idx = self.s.m.bin(at, Bin::Add, base_v, w);
        let fence_mode = self.s.m.i32(self.scratch_fence_mode()); // TGSM (+ UAV when spilled) memory fence only (no group exec sync bit 1)
        self.s.op(at, "barrier", Attr::NoDuplicate, void, 80, &[fence_mode]);

        let (arr_do, arr_join, spin_hdr, spin_poll, poll_do, poll_join, spin_done) = (
            self.s.m.new_block(),
            self.s.m.new_block(),
            self.s.m.new_block(),
            self.s.m.new_block(),
            self.s.m.new_block(),
            self.s.m.new_block(),
            self.s.m.new_block(),
        );
        self.s.m.move_term(at, spin_done);

        let (zero, one, two) = (self.s.m.i32(0), self.s.m.i32(1), self.s.m.i32(2));
        let is_first = self.s.op(at, "waveIsFirstLane", Attr::NoUnwind, i1t, 110, &[]);
        self.s.flags |= flags::WAVE_OPS;
        self.s.m.terminate(at, Term::CondBr(is_first, arr_do, arr_join));

        let old = self.scratch_atomic(arr_do, Rmw::Add, sync_idx, one);
        self.s.m.terminate(arr_do, Term::Br(arr_join));

        let old_phi = self.s.m.phi(arr_join, i32t);
        self.s.m.set_phi(old_phi, vec![(old, arr_do), (zero, at)]);
        let old_b = self.s.op(arr_join, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[old_phi]);
        let mask_even = self.s.m.i32(!1u32);
        let even = self.s.m.bin(arr_join, Bin::And, old_b, mask_even);
        let target = self.s.m.bin(arr_join, Bin::Add, even, two);
        let init_cur = self.s.m.bin(arr_join, Bin::Add, old_b, one);
        // Once a sync of this wave timed out (its other half left, cut by
        // the loop budget, say), later syncs do not wait: a half alone
        // otherwise spends 65,536 polls (about 10 ms) at every site of every
        // loop iteration, and a runaway CS_CollectTriangles_Meshlets held
        // the GPU for minutes after the process was gone (2026-11-30 W1).
        let gone_g = match self.half_gone {
            Some(g) => g,
            None => {
                let g = self.s.m.private_global("victory.half_gone", zero);
                self.half_gone = Some(g);
                g
            }
        };
        let gone_v = self.s.m.load(arr_join, gone_g);
        let gone = self.s.m.cmp(arr_join, pred::NE, gone_v, zero);
        self.s.m.terminate(arr_join, Term::CondBr(gone, spin_done, spin_hdr));

        let cur_phi = self.s.m.phi(spin_hdr, i32t);
        let it_phi = self.s.m.phi(spin_hdr, i32t);
        let ne_target = self.s.m.cmp(spin_hdr, pred::NE, cur_phi, target);
        let diff = self.s.m.bin(spin_hdr, Bin::Sub, target, cur_phi);
        let sign_bit = self.s.m.i32(0x8000_0000);
        let max_it = self.s.m.i32(65536);
        let not_passed = self.s.m.cmp(spin_hdr, pred::IULT, diff, sign_bit);
        let under_lim = self.s.m.cmp(spin_hdr, pred::IULT, it_phi, max_it);
        let cond1 = self.s.m.bin(spin_hdr, Bin::And, ne_target, not_passed);
        let cond = self.s.m.bin(spin_hdr, Bin::And, cond1, under_lim);
        // Leaving at the poll limit means the other half never came: counted per site in
        // `SLOT_DIAG` (by the wave's first lane), which the host reports as an error.
        let (timed_chk, timed_bump) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(spin_hdr, Term::CondBr(cond, spin_poll, timed_chk));
        let timed = self.s.m.cmp(timed_chk, pred::IUGE, it_phi, max_it);
        // Remember it: the rest of this thread's syncs skip their waits.
        let was = self.s.m.load(timed_chk, gone_g);
        let now_gone = self.s.m.select(timed_chk, timed, one, was);
        self.s.m.store(timed_chk, gone_g, now_gone);
        let first_t = self.s.op(timed_chk, "waveIsFirstLane", Attr::NoUnwind, i1t, 110, &[]);
        let bump = self.s.m.bin(timed_chk, Bin::And, timed, first_t);
        self.s.m.terminate(timed_chk, Term::CondBr(bump, timed_bump, spin_done));
        let site = self.sync_sites;
        self.sync_sites += 1;
        if std::env::var_os("VICTORY_WAVE_WHY").is_some() {
            let offset = self.x.p.blocks.get(self.cur_ir).map_or(0, |b| b.offset);
            eprintln!("WAVE64-SYNC-SITE {site}: IR block {} at {offset:#x}", self.cur_ir);
        }
        let site_dword = (super::super::shader::DIAG_SITES + site).min(super::super::shader::DIAG_LOOPS - 1);
        self.diag_bump(timed_bump, &[super::super::shader::DIAG_HALF_SYNC_TIMEOUTS, site_dword]);
        self.s.m.terminate(timed_bump, Term::Br(spin_done));

        let is_first_p = self.s.op(spin_poll, "waveIsFirstLane", Attr::NoUnwind, i1t, 110, &[]);
        self.s.m.terminate(spin_poll, Term::CondBr(is_first_p, poll_do, poll_join));

        let loaded = self.scratch_atomic(poll_do, Rmw::Or, sync_idx, zero);
        self.s.m.terminate(poll_do, Term::Br(poll_join));

        let lphi = self.s.m.phi(poll_join, i32t);
        self.s.m.set_phi(lphi, vec![(loaded, poll_do), (zero, spin_poll)]);
        let next_cur = self.s.op(poll_join, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[lphi]);
        let next_it = self.s.m.bin(poll_join, Bin::Add, it_phi, one);
        // Every 256th poll of a compute program also reads the GPU stop word
        // and leaves the wait once it is raised: a wave whose other half was
        // cut by the loop budget (or never came) otherwise spins up to 65,536
        // polls at each site even after a safety stop. (A word raised while a
        // command buffer already runs is not reliably seen by it: its atomic
        // `or 0` works on the GPU's cached line. Work committed after a stop
        // starts with the word raised.)
        let stop_chk = self.stop_poll_in_spin(poll_join, next_it, spin_hdr, spin_done);
        let mut cur_in = vec![(init_cur, arr_join), (next_cur, poll_join)];
        let mut it_in = vec![(zero, arr_join), (next_it, poll_join)];
        if let Some(chk) = stop_chk {
            cur_in.push((next_cur, chk));
            it_in.push((next_it, chk));
        }
        self.s.m.set_phi(cur_phi, cur_in);
        self.s.m.set_phi(it_phi, it_in);

        self.s.op(spin_done, "barrier", Attr::NoDuplicate, void, 80, &[fence_mode]);
        // (a loop entered from `at` kept naming it: 926c46bab3b86bd6 and
        // a10179ab7eda0dc3, which crashed Metal Shader Converter)
        self.moved(at, spin_done);
        if self.cur == at {
            self.cur = spin_done;
        }
        spin_done
    }
}
