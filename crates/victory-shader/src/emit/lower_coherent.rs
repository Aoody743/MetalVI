//! Plain buffer reads that a loop makes around its own atomics on the same
//! buffer, read device-coherently.
//!
//! The console's compare-and-swap retry (`CS_CollectTriangles_Meshlets`,
//! 6b82bc7d22016cb5, 0x3778..0x37e8): `buffer_load_dword` (no `glc`) of a
//! counter, a new value made from it, `buffer_atomic_cmpswap ... glc`, and
//! for the lanes whose swap lost, back to the plain load. On the console the
//! reload sees what the winning swap wrote. On Metal a plain device read may
//! be served from a cache the atomics (done at the device) do not update:
//! the reload keeps returning the value the swap already lost against, every
//! retry loses, and the thread spins until the loop budget cuts it.
//!
//! So a 32-bit buffer load without `glc` inside a loop that also does a
//! buffer atomic through the same descriptor is lowered as an atomic OR
//! with 0 (as the wave scratch is read, `scratch_load`): the device's own
//! value, at the cost of an atomic per read. Only those loads: a loop
//! without an atomic, or one whose atomics go to another buffer, keeps its
//! plain reads. `VICTORY_COHERENT_LOOP_LOADS=0` turns it off (A/B only).

use super::*;
use crate::ir::Block;

/// 0: unset (the switch decides), 1: off, 2: on.
static SET: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Whether loads in atomic loops are read coherently: as
/// [`set_coherent_loop_loads`] said, else on unless `VICTORY_COHERENT_LOOP_LOADS=0`.
pub(super) fn on() -> bool {
    static ENV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    match SET.load(std::sync::atomic::Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => *ENV.get_or_init(|| std::env::var_os("VICTORY_COHERENT_LOOP_LOADS").is_none_or(|v| v != "0")),
    }
}

/// Overrides the switch for later translations (A/B tests: the old and the
/// new lowering in one process).
pub fn set_coherent_loop_loads(on: bool) {
    SET.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
}

/// The blocks of each natural loop: per back edge (a block to a successor
/// no later in reverse postorder), its header and every block that reaches
/// the edge's source without passing the header.
fn loops(blocks: &[Block]) -> Vec<HashSet<usize>> {
    let order = crate::ir::reverse_postorder(blocks);
    let mut place = vec![usize::MAX; blocks.len()];
    for (n, &b) in order.iter().enumerate() {
        place[b] = n;
    }
    let mut out = Vec::new();
    for &q in &order {
        for h in blocks[q].exit.successors() {
            if place.get(h).is_none_or(|&p| p > place[q]) {
                continue;
            }
            let mut body = HashSet::from([h, q]);
            let mut stack = vec![q];
            while let Some(b) = stack.pop() {
                if b == h {
                    continue;
                }
                for &p in &blocks[b].preds {
                    if place.get(p).is_some_and(|&n| n != usize::MAX) && body.insert(p) {
                        stack.push(p);
                    }
                }
            }
            out.push(body);
        }
    }
    out
}

/// The sites of 32-bit buffer loads without `glc` inside a loop that also
/// does a buffer atomic through the same descriptor (`descriptor`: the
/// source of the descriptor an instruction uses).
pub(super) fn coherent_load_sites<'s>(blocks: &[Block], descriptor: impl Fn(Site) -> Option<&'s Source>) -> HashSet<Site> {
    let mut out = HashSet::new();
    for body in loops(blocks) {
        let sites = || body.iter().flat_map(|&b| (0..blocks[b].insts.len()).map(move |i| (b, i)));
        let atomics: Vec<&Source> = sites()
            .filter(|&(b, i)| blocks[b].insts[i].name().starts_with("buffer_atomic_"))
            .filter_map(&descriptor)
            .collect();
        if atomics.is_empty() {
            continue;
        }
        for (b, i) in sites() {
            let inst = &blocks[b].insts[i];
            let plain = matches!(inst.fields, Fields::Buffer { cache, .. } if !cache.glc);
            if inst.name() == "buffer_load_dword" && plain && descriptor((b, i)).is_some_and(|s| atomics.contains(&s)) {
                out.insert((b, i));
            }
        }
    }
    out
}

impl<'a> Lower<'a> {
    /// The dword a coherent load site reads (`buffer`'s raw path: the byte
    /// `off` plus a raw buffer's index, or a structured buffer's element),
    /// through the view of `src` as an unordered access view.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn coherent_buffer_load(
        &mut self,
        site: Site,
        src: &Source,
        used: Option<&'a UsedResource>,
        u: u32,
        index: Option<V>,
        off: V,
        guard: Option<V>,
    ) -> Result<V, Why> {
        let iu = self.s.m.undef(self.s.t.i32);
        let (h, coords) = match index {
            Some(index) if used.is_some_and(|u| u.stride == 1) => {
                let byte = self.s.m.bin(self.cur, Bin::Add, index, off);
                (self.handle(site, src, false, (11 | u, 0))?, [byte, iu, iu])
            }
            Some(index) => {
                let stride = used.map_or(0, |u| u.stride);
                if stride < 4 || !stride.is_multiple_of(4) {
                    return Err("a structured buffer of unknown stride");
                }
                (self.handle(site, src, false, (12 | u, stride))?, [index, off, iu])
            }
            None => (self.handle(site, src, false, (11 | u, 0))?, [off, iu, iu]),
        };
        Ok(self.coherent_load(h, coords, guard))
    }

    /// A coherent read of the dword at `coords` of the buffer `h` (an atomic
    /// OR with 0), for lanes `guard`: the value, 0 in lanes that do not run.
    fn coherent_load(&mut self, h: V, coords: [V; 3], guard: Option<V>) -> V {
        let i32t = self.s.t.i32;
        let (or, zero) = (self.s.m.i32(2), self.s.m.i32(0));
        let at = self.begin_guarded(guard);
        let mut args = vec![h, or];
        args.extend(coords);
        args.push(zero);
        let r = self.s.op(self.cur, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &args);
        self.coherent_loads += 1;
        self.end_guarded(at, &[(r, zero)])[0]
    }
}

#[cfg(test)]
#[path = "lower_coherent_tests.rs"]
mod tests;
