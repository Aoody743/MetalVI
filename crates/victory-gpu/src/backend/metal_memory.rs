//! Title memory by address on Metal (`victory_shader::emit::SLOT_MEMORY`),
//! the contract `crate::memory` keeps for D3D12: a directory with, per
//! 64 KiB page of title address space, the number of the view that holds
//! the page (0: none) and the page's byte offset in it; view `n` at view
//! heap slot `base + n` (slot `base` reads zeros); the pages shaders found
//! empty in the faults buffer, read once a frame.
//!
//! Zero copy: a view is a span over title memory itself
//! (`Chunks::window_buffer`, which wraps xmem's physical pages through
//! their persistent section view), so what a shader stores lands in title
//! memory and nothing is copied either way.
//!
//! What a dispatch names is made ready before it, as `crate::memory` does:
//! the 4 MiB window around each root view, around each pair of root
//! constants that is a title address and around each root constant that is
//! one in 256-byte units, and the window after each.
//! shortcut: what a stage reaches only through pointers it reads out of
//! memory gets its view from the fault list, a frame late.
//!
//! Generations (2026-11-29): view numbers come in two halves of [`copies`]
//! each, used by generations in turn, each with its own directory. When the
//! current half is used up, the other one is taken back once no recorded op
//! that used the generation before is alive ([`lease`]); its directory is
//! cleared and its numbers given out again. Before, the numbers ran out for
//! good (the RT builder used 8,192 in a minute) and every page named after
//! that read 0, for every shader that reads memory by address.

use super::MetalBackend;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, Weak};
use victory_metal::Buffer;
use victory_metal::ir::DescriptorEntry;
use victory_shader::emit::{MEMORY_FAULTS, MEMORY_PAGES};

/// Views that can be numbered (the run of heap slots is one longer):
/// `VICTORY_METAL_MEMORY_VIEWS` (default 1024, 1024..=16384, read once: every
/// view heap is sized with it). The ray-tracing structure builder used all
/// 1024 within its first frames in game (11-29 run rtA) and was turned off.
pub(crate) fn copies() -> u32 {
    static N: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *N.get_or_init(|| parse_copies(std::env::var("VICTORY_METAL_MEMORY_VIEWS").ok().as_deref()))
}

/// Numbered slots after each view heap: both halves ([`Halves`]).
pub(crate) fn slots() -> u32 {
    2 * copies()
}

fn parse_copies(v: Option<&str>) -> u32 {
    v.and_then(|v| v.trim().parse::<u32>().ok()).map_or(1024, |n| n.clamp(1024, 16384))
}
/// A window named around an address (as `crate::memory`).
const WINDOW: u64 = 4 << 20;
/// A directory page.
const PAGE: u64 = 1 << 16;

struct View {
    /// Keeps the span alive (it is in the backend's residency set); `None`:
    /// a number skipped when a generation began in the upper half.
    _span: Option<Buffer>,
    entry: DescriptorEntry,
}

/// View numbers in two halves of `half` each. Generation `generation` gives out
/// the numbers of half `generation % 2` in order (`next` is the next one).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Halves {
    half: u32,
    generation: u64,
    next: u32,
}

impl Halves {
    fn new(half: u32) -> Self {
        Self { half, generation: 0, next: 1 }
    }
    fn lo(&self) -> u32 {
        (self.generation % 2) as u32 * self.half + 1
    }
    fn hi(&self) -> u32 {
        self.lo() + self.half - 1
    }
    fn has_room(&self) -> bool {
        self.next <= self.hi()
    }
    /// The next number of this generation (`has_room` first).
    fn take(&mut self) -> u32 {
        let n = self.next;
        self.next += 1;
        n
    }
    /// The highest number given out in this generation (`lo - 1` if none).
    fn last(&self) -> u32 {
        self.next - 1
    }
    /// The next generation, in the other half.
    fn advance(&mut self) {
        self.generation += 1;
        self.next = self.lo();
    }
}

/// Whether no op recorded with views of generation `generation` is alive (dead
/// leases are dropped on the way).
fn generation_free<T>(leases: &mut Vec<(Weak<T>, u64)>, generation: u64) -> bool {
    leases.retain(|(op, _)| op.strong_count() > 0);
    !leases.iter().any(|&(_, g)| g == generation)
}

/// The views a heap's run has written: `made` before, `last` the highest
/// number of the current generation. Below `made` stays as it is (numbers
/// given out again lower `made` when they are, [`MetalBackend::map`]).
fn run_entries(views: &[View], made: u32, last: u32) -> Vec<DescriptorEntry> {
    if made >= last {
        return Vec::new();
    }
    views[made as usize..(last as usize).min(views.len())].iter().map(|v| v.entry).collect()
}

struct State {
    /// Per generation parity (`Halves::generation % 2`).
    directories: [(Buffer, *mut u32); 2],
    faults: (Buffer, *mut u32),
    /// View `n` is `views[n - 1]`.
    views: Vec<View>,
    /// Per Metal view heap: views 1 to this have their slot written.
    heaps: HashMap<usize, u32>,
    frame: u64,
    refused: u64,
    halves: Halves,
    /// Ops recorded with views of a generation (weak: an op dropped once it
    /// ran, its list reset, frees its generation).
    leases: Vec<(Weak<super::MetalOp>, u64)>,
}

impl State {
    fn directory(&self) -> (u64, *mut u32) {
        let d = &self.directories[(self.halves.generation % 2) as usize];
        (d.0.gpu_address, d.1)
    }
}

thread_local! {
    /// Generations whose views the op being recorded on this thread uses.
    static USED: std::cell::RefCell<Vec<u64>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// A new op starts recording on this thread (`metal_mirrors::record_scope`).
pub(crate) fn begin_record() {
    USED.with(|u| u.borrow_mut().clear());
}

/// `op` was recorded with the views asked for since [`begin_record`]: it
/// holds their generations until it is dropped (`metal_mirrors::attach`).
pub(crate) fn lease(op: &Arc<super::MetalOp>) {
    let used: Vec<u64> = USED.with(|u| std::mem::take(&mut *u.borrow_mut()));
    if used.is_empty() {
        return;
    }
    let mut guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(st) = guard.as_mut() {
        for g in used {
            st.leases.push((Arc::downgrade(op), g));
        }
    }
}

// SAFETY: the pointers are into allocations the state owns; all access is
// under the mutex.
unsafe impl Send for State {}

static STATE: Mutex<Option<State>> = Mutex::new(None);

/// The directory's and the faults buffer's (GPU address, bytes), if made
/// (read only, for the frame package: these addresses are this backend's).
pub(crate) fn own_ranges() -> Option<[(u64, u64); 3]> {
    let guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let st = guard.as_ref()?;
    let [a, b] = &st.directories;
    Some([(a.0.gpu_address, a.0.len), (b.0.gpu_address, b.0.len), (st.faults.0.gpu_address, st.faults.0.len)])
}

/// What a dispatch binds.
pub(crate) struct Ready {
    pub(crate) directory: u64,
    pub(crate) faults: u64,
    /// The view heap slot of the null view; view `n` is `n` further.
    pub(crate) base: u32,
}

impl MetalBackend {
    /// Zeroed memory of our own wrapped for the GPU and made resident.
    fn own_buffer(&self, bytes: usize) -> Option<(Buffer, *mut u32)> {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        let bytes = bytes.next_multiple_of(64 << 10);
        // SAFETY: a fresh allocation, zeroed, never freed.
        let mem = unsafe { VirtualAlloc(std::ptr::null(), bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        if mem.is_null() {
            return None;
        }
        // SAFETY: as above.
        let buffer = unsafe { self.device.wrap(mem, bytes as u64) }.ok()?;
        self.add_resident(&[buffer.handle()]);
        Some((buffer, mem.cast()))
    }

    /// Before a dispatch whose shader reads title memory by address: views
    /// of what its root arguments name (`addresses`: its root views,
    /// `constants`: its root constants), every numbered view in the run of
    /// slots after the `count` slots of view heap `heap`. `None` if the
    /// backend cannot hold them; the dispatch is then dropped.
    pub(crate) fn memory_ready(&self, heap: usize, count: u32, addresses: &[u64], constants: &[u32]) -> Option<Ready> {
        self.memory_ready_with(heap, addresses, constants, |first, made, entries| self.memory_run(heap, count, first, made, entries))
    }

    /// As [`Self::memory_ready`], the numbered views written by `run`
    /// (`first`: the run is new, write its null view; then the views from
    /// number `made + 1` on), which gives the run's first slot; `key` names
    /// the heap in the table of what each heap has (the P1 binding layer's
    /// heaps have their own, `metal_prep`).
    pub(crate) fn memory_ready_with(
        &self,
        heap: usize,
        addresses: &[u64],
        constants: &[u32],
        run: impl FnOnce(bool, u32, &[DescriptorEntry]) -> Option<u32>,
    ) -> Option<Ready> {
        let mut guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
        if guard.is_none() {
            let directories = [self.own_buffer(MEMORY_PAGES as usize * 8)?, self.own_buffer(MEMORY_PAGES as usize * 8)?];
            let faults = self.own_buffer(MEMORY_FAULTS as usize * 4)?;
            *guard = Some(State {
                directories,
                faults,
                views: Vec::new(),
                heaps: HashMap::new(),
                frame: u64::MAX,
                refused: 0,
                halves: Halves::new(copies()),
                leases: Vec::new(),
            });
        }
        let st = guard.as_mut()?;
        let frame = crate::frame::current();
        if st.frame != frame {
            st.frame = frame;
            // Leases of ops gone (once a frame: one per op recorded).
            st.leases.retain(|(op, _)| op.strong_count() > 0);
            self.take_faults(st);
        }
        for &address in addresses {
            self.name(st, address);
        }
        // A title address in two constants (low dword, then bits 32 to
        // 39), or in one in 256-byte units (as `crate::memory`).
        for (i, &c) in constants.iter().enumerate() {
            if let Some(&high) = constants.get(i + 1)
                && (1..=0xFF).contains(&high)
                && c >= 0x1_0000
            {
                self.name(st, u64::from(c) | u64::from(high) << 32);
            }
            if c >= 0x0100_0000 {
                self.name(st, u64::from(c) << 8);
            }
        }
        let made = st.heaps.get(&heap).copied();
        let last = st.halves.last();
        let entries = run_entries(&st.views, made.unwrap_or(0), last);
        let base = run(made.is_none(), made.unwrap_or(0), &entries)?;
        st.heaps.insert(heap, made.unwrap_or(0).max(last));
        let generation = st.halves.generation;
        USED.with(|u| {
            let mut u = u.borrow_mut();
            if !u.contains(&generation) {
                u.push(generation);
            }
        });
        Some(Ready { directory: st.directory().0, faults: st.faults.0.gpu_address, base })
    }

    /// The pages shaders found without a view since the last look: their
    /// views are made now, for the frames to come.
    fn take_faults(&self, st: &mut State) {
        let mut pages = Vec::new();
        for i in 1..MEMORY_FAULTS as usize {
            // SAFETY: inside the faults buffer; the GPU may be writing, a
            // number missed now is written again.
            let at = unsafe { st.faults.1.add(i) };
            // SAFETY: as above.
            let page = unsafe { at.read_volatile() };
            if page != 0 {
                pages.push(page);
                // SAFETY: as above.
                unsafe { at.write_volatile(0) };
            }
        }
        if !pages.is_empty() {
            static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 50 {
                tracing::warn!(
                    pages = pages.len(),
                    first = format_args!("{:#x}", u64::from(pages[0]) * PAGE),
                    views = st.views.len(),
                    "Metal: title memory by address: shaders touched pages without a view (those accesses read 0 or were dropped); views are made now"
                );
            }
        }
        for page in pages {
            self.name(st, u64::from(page) * PAGE);
        }
    }

    /// The window around `address` and the one after it.
    fn name(&self, st: &mut State, address: u64) {
        self.map(st, address);
        self.map(st, (address & !(WINDOW - 1)) + WINDOW);
    }

    /// A view of the committed memory of `address`'s window from its page on
    /// (from the window's start where that is committed too), its pages
    /// entered in the directory where they have none yet.
    fn map(&self, st: &mut State, address: u64) {
        let page = address / PAGE;
        if address == 0 || page >= u64::from(MEMORY_PAGES) - 1 {
            return;
        }
        // SAFETY: page < MEMORY_PAGES, the directory holds 2 dwords each.
        if unsafe { st.directory().1.add(2 * page as usize).read() } != 0 {
            return;
        }
        if !st.halves.has_room() && !Self::next_generation(st) {
            static FULL: std::sync::Once = std::sync::Once::new();
            FULL.call_once(|| {
                tracing::warn!(copies = copies(), generation = st.halves.generation, leases = st.leases.len(),
                    "Metal: title memory by address: every view number is taken and ops of the generation before are alive; further pages read 0")
            });
            // The structure builder's stages would store into pages that
            // drop the stores from here on: none runs any more.
            crate::pipeline::builder_off("title memory by address has no view numbers left");
            return;
        }
        let window = address & !(WINDOW - 1);
        let from_page = address & !(PAGE - 1);
        let (start, len) = match victory_metal::chunks::committed_extent(window, WINDOW) {
            0 => (from_page, victory_metal::chunks::committed_extent(from_page, window + WINDOW - from_page)),
            n => (window, n),
        };
        let len = len & !(PAGE - 1);
        if len < PAGE {
            st.refused += 1;
            return;
        }
        // Views are kept for good (and keep the span).
        let Some((span, offset)) = crate::backend::metal_mirrors::forever(|| self.chunks().window_buffer(start, len)) else {
            st.refused += 1;
            return;
        };
        let entry = DescriptorEntry::buffer(span.gpu_address + offset, len);
        let n = st.halves.take();
        let at = (n - 1) as usize;
        while st.views.len() < at {
            st.views.push(View { _span: None, entry: DescriptorEntry::NULL });
        }
        let view = View { _span: Some(span), entry };
        if at < st.views.len() {
            st.views[at] = view;
        } else {
            st.views.push(view);
        }
        // Heaps that had this number's slot written (an older generation's
        // view) write it again.
        for made in st.heaps.values_mut() {
            *made = (*made).min(n - 1);
        }
        let directory = st.directory().1;
        for p in start / PAGE..(start + len) / PAGE {
            let at = 2 * p as usize;
            // SAFETY: p < MEMORY_PAGES - 1 (checked for the first page; the
            // window is 4 MiB), inside the directory.
            unsafe {
                if p < u64::from(MEMORY_PAGES) && directory.add(at).read() == 0 {
                    directory.add(at + 1).write((p * PAGE - start) as u32);
                    directory.add(at).write(n);
                }
            }
        }
    }

    /// Starts the next generation if the other half is free (no op recorded
    /// with the generation before this one is alive): clears its directory.
    fn next_generation(st: &mut State) -> bool {
        if let Some(older) = st.halves.generation.checked_sub(1)
            && !generation_free(&mut st.leases, older)
        {
            return false;
        }
        st.halves.advance();
        // SAFETY: the directory holds 2 dwords per page; nothing alive reads
        // it (its generation's ops are gone).
        unsafe { std::ptr::write_bytes(st.directory().1, 0, MEMORY_PAGES as usize * 2) };
        static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let n = SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if n < 8 || n.is_power_of_two() {
            tracing::info!(generation = st.halves.generation, numbers = format_args!("{}..={}", st.halves.lo(), st.halves.hi()), leases = st.leases.len(),
                "Metal: title memory by address: view numbers taken back (a new generation)");
        }
        true
    }
}

#[cfg(test)]
mod generation_tests {
    use super::*;

    #[test]
    fn halves_alternate() {
        let mut h = Halves::new(4);
        assert_eq!((h.lo(), h.hi(), h.last()), (1, 4, 0));
        for n in 1..=4 {
            assert!(h.has_room());
            assert_eq!(h.take(), n);
        }
        assert!(!h.has_room());
        h.advance();
        assert_eq!((h.generation, h.lo(), h.hi(), h.last()), (1, 5, 8, 4));
        assert_eq!(h.take(), 5);
        h.advance();
        assert_eq!((h.generation, h.lo(), h.next), (2, 1, 1));
    }

    #[test]
    fn a_generation_is_free_once_its_ops_are_dropped() {
        let a = Arc::new(1u8);
        let b = Arc::new(2u8);
        let mut leases = vec![(Arc::downgrade(&a), 0), (Arc::downgrade(&b), 1)];
        assert!(!generation_free(&mut leases, 0));
        assert!(generation_free(&mut leases, 2));
        drop(a);
        assert!(generation_free(&mut leases, 0));
        assert_eq!(leases.len(), 1, "dead leases are dropped");
        assert!(!generation_free(&mut leases, 1));
    }

    #[test]
    fn runs_write_only_what_changed() {
        let v = |k: u64| View { _span: None, entry: DescriptorEntry::buffer(0x1000 * k, 64) };
        let views: Vec<View> = (1..=6).map(v).collect();
        // A new heap in generation 0 with 3 views: all three.
        assert_eq!(run_entries(&views, 0, 3).len(), 3);
        // Up to date: nothing.
        assert!(run_entries(&views, 3, 3).is_empty());
        // Ahead of the generation (a heap written in the upper half while
        // the lower one is given out again): nothing until numbers lower it.
        assert!(run_entries(&views, 6, 2).is_empty());
        assert_eq!(run_entries(&views, 1, 2), vec![views[1].entry]);
    }
}

#[cfg(test)]
mod copies_tests {
    #[test]
    fn view_count_switch_parses_and_clamps() {
        assert_eq!(super::parse_copies(None), 1024);
        assert_eq!(super::parse_copies(Some("4096")), 4096);
        assert_eq!(super::parse_copies(Some("10")), 1024);
        assert_eq!(super::parse_copies(Some("99999")), 16384);
        assert_eq!(super::parse_copies(Some("many")), 1024);
    }
}
