//! Console-only instructions (Zen 2 has them, Rosetta does not) on the native
//! macOS host: MetalVI's patch-once handling (`console_patch.rs`), not part
//! of the imported Native-Victory-macOS code.
//!
//! The signal handler (`seh/signal.rs`) can emulate `clzero`, `monitorx`,
//! `mwaitx`, SSE4a and cache-line write-backs in place, but then every run
//! of such a site is a signal. Instead, the first trap at a site the decoder
//! knows (`console_insn_decode.rs`) goes on to the dispatcher, where Rust runs
//! with the host's GS base; [`on_trap`] emulates the instruction once and
//! rewrites the site so it never traps again, exactly as the Windows path does
//! (`console_insn.rs` + `console_patch.rs`). A site that cannot be patched is
//! remembered in a lock-free table the signal handler reads, and from then on
//! emulated in the handler every time, as before.
//!
//! The handler side ([`wants_dispatch`]) only reads bytes and atomics: in the
//! handler GS is still the title's TEB, so nothing there may touch
//! thread-local storage, `errno` or the allocator.

#[path = "../console_insn_decode.rs"]
mod decode;
#[path = "../console_patch.rs"]
pub(crate) mod patch;

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

use decode::ConsoleOnly;
use victory_platform::mem::{self, Protect};

use super::seh::context::{
    Context, EXCEPTION_BREAKPOINT, EXCEPTION_ILLEGAL_INSTRUCTION, RAX, RCX, RDX,
};

/// Sites [`on_trap`] could not patch (or with `VICTORY_INSN_PATCH=0`): the
/// signal handler emulates them in place. Open addressing, never removed; a
/// full table sends the rest through the dispatcher every time (correct,
/// slower).
const REFUSED_SLOTS: usize = 512;
static REFUSED: [AtomicUsize; REFUSED_SLOTS] = [const { AtomicUsize::new(0) }; REFUSED_SLOTS];

/// Traps [`on_trap`] handled, emulations, and sites patched (for tests and the
/// thread dump).
static TRAPS: AtomicU64 = AtomicU64::new(0);

fn slot_of(site: usize) -> usize {
    (site ^ (site >> 9)) % REFUSED_SLOTS
}

fn note_refused(site: usize) {
    let start = slot_of(site);
    for i in 0..REFUSED_SLOTS {
        let slot = &REFUSED[(start + i) % REFUSED_SLOTS];
        match slot.compare_exchange(0, site, Relaxed, Relaxed) {
            Ok(_) => return,
            Err(v) if v == site => return,
            Err(_) => {}
        }
    }
}

fn is_refused(site: usize) -> bool {
    let start = slot_of(site);
    for i in 0..REFUSED_SLOTS {
        match REFUSED[(start + i) % REFUSED_SLOTS].load(Relaxed) {
            0 => return false,
            v if v == site => return true,
            _ => {}
        }
    }
    false
}

/// Whether the illegal instruction `code` at `rip` should go to the
/// dispatcher (to be patched there) rather than be emulated in the signal
/// handler. Signal safe: reads `code` and atomics only.
pub(crate) fn wants_dispatch(rip: usize, code: &[u8]) -> bool {
    let Some((what, _)) = decode::decode(code) else {
        return false;
    };
    let patchable = matches!(
        what,
        ConsoleOnly::Clwb
            | ConsoleOnly::Monitorx
            | ConsoleOnly::Mwaitx
            | ConsoleOnly::Rdpru
            | ConsoleOnly::Clzero
            | ConsoleOnly::ClzeroLoop { .. }
            | ConsoleOnly::Rdpid(_)
            | ConsoleOnly::Extrq { src: None, .. }
            | ConsoleOnly::Insertq { reg: false, .. }
    );
    patchable && !is_refused(rip)
}

/// `(traps, patched, refused)`: traps the dispatcher handled here, sites
/// patched, sites left trapping.
pub fn stats() -> (u64, u64, u64) {
    (
        TRAPS.load(Relaxed),
        patch::PATCHED.load(Relaxed),
        patch::REFUSED.load(Relaxed),
    )
}

/// Whether `[va, va + bytes)` is mapped readable (`console_patch` asks this
/// before it reads code around a site).
pub(crate) fn readable(va: usize, bytes: usize) -> bool {
    let Some(end) = va.checked_add(bytes) else { return false };
    let mut at = va;
    while at < end {
        let Some(r) = mem::query(at) else { return false };
        if r.protect.0 & Protect::READ.0 == 0 {
            return false;
        }
        at = r.base + r.len;
    }
    true
}

/// Where the committed, writable memory from `va` ends, at most `end`.
fn writable_to(va: usize, end: usize) -> Option<usize> {
    let r = mem::query(va)?;
    let rw = Protect::READ_WRITE.0;
    (r.protect.0 & rw == rw).then(|| (r.base + r.len).min(end))
}

/// An exception the dispatcher is about to hand to the title: a trap at a
/// site being patched runs it again, and a console-only instruction is
/// emulated, its site patched, and the thread continues after it. Returns
/// whether `ctx` should simply be resumed.
pub(crate) fn on_trap(ctx: &mut Context, code: u32) -> bool {
    let rip = ctx.rip as usize;
    if (code == EXCEPTION_BREAKPOINT || code == EXCEPTION_ILLEGAL_INSTRUCTION)
        && let Some(at) = patch::retry_at(rip, code == EXCEPTION_BREAKPOINT)
    {
        ctx.rip = at as u64;
        return true;
    }
    if code != EXCEPTION_ILLEGAL_INSTRUCTION || !readable(rip, 1) {
        return false;
    }
    let n = (1..=16).rev().find(|&n| readable(rip, n)).unwrap_or(0);
    // SAFETY: `n` bytes at `rip` are readable.
    let bytes = unsafe { std::slice::from_raw_parts(rip as *const u8, n) };
    let Some((what, len)) = decode::decode(bytes) else { return false };
    match emulate(ctx, what, &bytes[..len]) {
        Emulated::No => return false,
        // A clzero loop that reached memory it cannot write: it runs again
        // from there (and faults as the real one would); no patch yet.
        Emulated::Again => return true,
        Emulated::Done => {}
    }
    TRAPS.fetch_add(1, Relaxed);
    patch::patch(rip, what, len, &bytes[..len]);
    if patch::retry_at(rip, false).is_none() {
        // Not patched: the signal handler emulates it from now on.
        note_refused(rip);
    }
    ctx.rip += len as u64;
    true
}

/// What [`emulate`] did.
enum Emulated {
    /// Done: step over the instruction and patch the site.
    Done,
    /// Resume at the same instruction (registers updated).
    Again,
    /// Not emulated: the title's own trap, or a fault the real one has too.
    No,
}

/// The instruction's effect on `ctx`, as `console_insn::emulate` does on
/// Windows.
fn emulate(ctx: &mut Context, what: ConsoleOnly, code: &[u8]) -> Emulated {
    match what {
        ConsoleOnly::Ud2 => return Emulated::No,
        ConsoleOnly::Clwb | ConsoleOnly::Monitorx => {}
        ConsoleOnly::Mwaitx => std::hint::spin_loop(),
        ConsoleOnly::Clzero => {
            let a32 = code[..code.len() - 3].contains(&0x67);
            let rax = ctx.gpr[RAX];
            let line = (if a32 { rax & 0xFFFF_FFFF } else { rax } as usize) & !63;
            if writable_to(line, line + 64) != Some(line + 64) {
                return Emulated::No;
            }
            // SAFETY: the 64-byte line is mapped writable.
            unsafe { std::ptr::write_bytes(line as *mut u8, 0, 64) };
        }
        ConsoleOnly::ClzeroLoop { end_reg } => {
            let end = ctx.gpr[end_reg as usize & 15] as usize;
            let start = ctx.gpr[RAX] as usize;
            if end > start && end - start < 2 << 30 {
                let mut at = start;
                while at < end {
                    let Some(to) = writable_to(at, end) else { break };
                    // SAFETY: mapped writable from `at` to `to`.
                    unsafe { std::ptr::write_bytes(at as *mut u8, 0, to - at) };
                    at = to;
                }
                if at == start {
                    return Emulated::No;
                }
                if at < end {
                    // The rest is not writable: the loop goes on there and
                    // faults as the real one would.
                    ctx.gpr[RAX] = at as u64;
                    return Emulated::Again;
                }
            }
            ctx.gpr[RAX] = end as u64;
        }
        ConsoleOnly::Rdpru => {
            let v = if ctx.gpr[RCX] as u32 <= 1 { tsc() } else { 0 };
            ctx.gpr[RAX] = v & 0xFFFF_FFFF;
            ctx.gpr[RDX] = v >> 32;
        }
        // The processor number: 0, as the patched code answers.
        ConsoleOnly::Rdpid(r) => ctx.gpr[r as usize & 15] = 0,
        ConsoleOnly::Extrq { dst, src, len, idx } => {
            let (len, idx) = match src {
                Some(s) => {
                    let c = ctx.xmm(s as usize & 15);
                    (c[0], c[1])
                }
                None => (len, idx),
            };
            let d = ctx.xmm_mut(dst as usize & 15);
            let low = decode::extrq(u64::from_le_bytes(d[..8].try_into().unwrap()), len, idx);
            d[..8].copy_from_slice(&low.to_le_bytes());
            d[8..].fill(0);
        }
        ConsoleOnly::Insertq { dst, src, reg, len, idx } => {
            let s = *ctx.xmm(src as usize & 15);
            let (len, idx) = if reg { (s[8], s[9]) } else { (len, idx) };
            let d = ctx.xmm_mut(dst as usize & 15);
            let low = decode::insertq(
                u64::from_le_bytes(d[..8].try_into().unwrap()),
                u64::from_le_bytes(s[..8].try_into().unwrap()),
                len,
                idx,
            );
            d[..8].copy_from_slice(&low.to_le_bytes());
            d[8..].fill(0);
        }
    }
    Emulated::Done
}

fn tsc() -> u64 {
    // SAFETY: rdtsc has no preconditions (Rosetta implements it).
    unsafe { core::arch::x86_64::_rdtsc() }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refused_sites_are_found_and_others_are_not() {
        let a = 0x7_1234_5678;
        assert!(!is_refused(a));
        note_refused(a);
        note_refused(a);
        assert!(is_refused(a));
        assert!(!is_refused(a + 1));
    }

    #[test]
    fn only_patchable_console_instructions_go_to_the_dispatcher() {
        let site = 0x7_0000_1000;
        // monitorx, clzero, and the clzero loop: patched in the dispatcher.
        assert!(wants_dispatch(site, &[0x0F, 0x01, 0xFA, 0x90]));
        assert!(wants_dispatch(site, &[0x0F, 0x01, 0xFC, 0x90]));
        // ud2 is the title's own trap; plain code is not ours.
        assert!(!wants_dispatch(site, &[0x0F, 0x0B]));
        assert!(!wants_dispatch(site, &[0x90, 0x90]));
    }
}
