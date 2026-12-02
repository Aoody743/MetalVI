//! Console virtual and physical memory on the native macOS host.

#![allow(non_snake_case)]

use super::{
    GRANULARITY as PAGE, MEM_COMMIT, MEM_RESERVE, adopt_region, enter, forget_region, lock,
    protection, region_at, region_of,
};
use crate::{HleModule, hle_export};
use std::alloc::{Layout, alloc, dealloc};
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::ptr::{self, null_mut};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex};
use victory_loader::{native::call_win64, writelog};
use victory_platform::mem::{self, PagePool, Protect};

const LARGE_PAGE: usize = 2 << 20;
const PAGES_2M: u32 = 0x2000_0000;
const PAGES_64K_BIT: u32 = 0x0040_0000;
const PAGES_64K: u32 = PAGES_2M | PAGES_64K_BIT;
const MEM_REPLACE_PLACEHOLDER: u32 = 0x4000;
const GRAPHICS: u64 = 3;
const ADDRESS_32BIT: u64 = 4;
const ALLOC_32BIT: u64 = 1 << 33;
const HEADER: usize = 2 * size_of::<usize>();

fn address_range(flags: u64) -> (usize, usize) {
    if flags & ADDRESS_32BIT != 0 {
        return (PAGE, u32::MAX as usize);
    }
    let field = flags >> 12 & 7;
    let bits = if field == 0 { 40 } else { 47 - field };
    (1 << 32, (1 << bits) - 1)
}

pub(crate) extern "system" fn XMemVirtualAlloc(
    address: *mut c_void,
    size: usize,
    kind: u32,
    flags: u64,
    protect: u32,
) -> *mut c_void {
    let _call = enter("XMemVirtualAlloc");
    let at = address as usize;
    let reserve_only = kind & PAGES_64K == PAGES_64K && kind & MEM_COMMIT == 0;
    let commit = kind & MEM_COMMIT != 0;
    let alignment = if kind & PAGES_64K == PAGES_2M {
        LARGE_PAGE
    } else {
        PAGE
    };
    let Some(prot) = protection(match protect & 0xff {
        0 => 1,
        p => p,
    }) else {
        return null_mut();
    };
    if size == 0 || at.checked_add(size).is_none() {
        return null_mut();
    }
    let p = if at != 0 && reserve_only && kind & MEM_REPLACE_PLACEHOLDER != 0 {
        // Split placeholders are represented by a single reservation on Mach.
        let _physical = lock(&PHYSICAL);
        if region_of(at, size).is_err() {
            return null_mut();
        }
        address
    } else if at != 0 && commit && kind & MEM_RESERVE == 0 {
        let page_size = mem::page_size();
        let start = at & !(page_size - 1);
        let Some(end) = (at + size).checked_next_multiple_of(page_size) else {
            return null_mut();
        };
        let _physical = lock(&PHYSICAL);
        if region_of(start, end - start).is_err() {
            return null_mut();
        }
        // SAFETY: a checked part of the title's reservation.
        if unsafe { mem::commit(start as *mut u8, end - start, prot) }.is_err() {
            return null_mut();
        }
        start as *mut c_void
    } else {
        if !(commit || reserve_only || kind & MEM_RESERVE != 0) || !at.is_multiple_of(alignment) {
            return null_mut();
        }
        let Some(len) = size
            .checked_next_multiple_of(alignment)
            .filter(|&len| at.checked_add(len).is_some())
        else {
            return null_mut();
        };
        let (low, high) = address_range(flags);
        let _physical = lock(&PHYSICAL);
        // SAFETY: both forms create a fresh reservation, and a fixed address fails if occupied.
        let Ok(p) = (unsafe {
            if at == 0 {
                mem::reserve_in(low, high, len, alignment)
            } else {
                mem::reserve(Some(at), len)
            }
        }) else {
            return null_mut();
        };
        // SAFETY: the reservation just made.
        if commit && unsafe { mem::commit(p, len, prot) }.is_err() {
            // SAFETY: no pointer to this reservation has been handed to the caller.
            let _ = unsafe { mem::release(p, len) };
            return null_mut();
        }
        adopt_region(p as usize, len);
        p.cast()
    };
    writelog::note(p as usize, size, writelog::Source::XMemVirtualAlloc);
    p
}

#[derive(Default)]
#[repr(C)]
struct BasicInformation {
    host: [u64; 6],
    flags: u64,
    tag_code: u32,
    tag: [u8; 4],
}

extern "system" fn XMemVirtualQuery(
    process: isize,
    address: *const c_void,
    out: *mut BasicInformation,
) -> i32 {
    if out.is_null() {
        return 0;
    }
    let mut info = BasicInformation::default();
    let host = info.host.as_mut_ptr().cast::<u8>();
    if super::system::VirtualQueryEx(process, address, host, size_of_val(&info.host)) == 0 {
        return 0;
    }
    // SAFETY: the state field at byte 32 is in the host's populated 48-byte structure.
    let state = unsafe { host.add(32).cast::<u32>().read_unaligned() };
    // The console and CPU see the same buffers. The BVH builder checks these bits.
    if state == MEM_COMMIT {
        info.flags = GRAPHICS;
    }
    // SAFETY: the title passes room for the console's complete structure.
    unsafe { out.write(info) };
    1
}

static HOOKS: AtomicUsize = AtomicUsize::new(0);

/// Points the allocator at the main image's optional `__XMemAllocationHooks__` export.
///
/// # Safety
/// The address, if present, must contain two aligned Guest Win64 function pointers
/// (or null entries) and remain readable until no title call can use the export.
pub unsafe fn set_allocation_hooks(address: Option<usize>) {
    HOOKS.store(address.unwrap_or(0), Ordering::Release);
}

fn allocation_hook(slot: usize) -> usize {
    let at = HOOKS.load(Ordering::Acquire);
    if at == 0 {
        return 0;
    }
    // SAFETY: the runner supplies the mapped pair of pointers. The title may set either slot.
    unsafe { (at as *const usize).add(slot).read_volatile() }
}

extern "system" fn XMemAlloc(size: usize, attributes: u64) -> *mut c_void {
    let hook = allocation_hook(0);
    if hook == 0 {
        return XMemAllocDefault(size, attributes);
    }
    // SAFETY: this slot is the guest's XMem allocation routine.
    let at = unsafe { call_win64(hook, &[size as u64, attributes]) } as usize;
    writelog::note(at, size, writelog::Source::XMemAlloc);
    at as *mut c_void
}

extern "system" fn XMemFree(address: *mut c_void, attributes: u64) {
    let hook = allocation_hook(1);
    if hook == 0 {
        XMemFreeDefault(address, attributes);
    } else {
        writelog::note(address as usize, 1, writelog::Source::XMemFree);
        // SAFETY: this slot is the guest's XMem free routine.
        unsafe { call_win64(hook, &[address as u64, attributes]) };
    }
}

extern "system" fn XMemAllocDefault(size: usize, attributes: u64) -> *mut c_void {
    if attributes & ALLOC_32BIT != 0 {
        return XMemVirtualAlloc(
            null_mut(),
            size,
            MEM_RESERVE | MEM_COMMIT,
            GRAPHICS | ADDRESS_32BIT,
            4,
        );
    }
    let alignment = 1usize << ((attributes >> 24) & 0x1f).max(4);
    let Some(layout) = size
        .checked_add(alignment)
        .and_then(|n| Layout::from_size_align(n, alignment).ok())
    else {
        return null_mut();
    };
    // SAFETY: the checked layout is nonempty. Padding leaves space for the deallocation header.
    unsafe {
        let block = alloc(layout);
        if block.is_null() {
            return null_mut();
        }
        let user = block.add(alignment);
        user.sub(HEADER)
            .cast::<[usize; 2]>()
            .write([layout.size(), alignment]);
        user.cast()
    }
}

extern "system" fn XMemFreeDefault(address: *mut c_void, attributes: u64) {
    if address.is_null() {
        return;
    }
    if attributes & ALLOC_32BIT != 0 {
        writelog::note(address as usize, 1, writelog::Source::XMemVirtualFree);
        super::VirtualFree(address, 0, super::MEM_RELEASE);
    } else {
        let user = address.cast::<u8>();
        // SAFETY: the pointer came from XMemAllocDefault with the same attributes.
        unsafe {
            let [size, align] = user.sub(HEADER).cast::<[usize; 2]>().read();
            dealloc(
                user.sub(align),
                Layout::from_size_align_unchecked(size, align),
            );
        }
    }
}

extern "system" fn XMemIsToolsMemAvailable() -> i32 {
    0
}

// Page handles advance in 4 KiB frames. The title stores each handle shifted right by 4.
const FRAMES: usize = PAGE >> 12;
const FIRST_FRAME: usize = 0x10_0000;
const FRAME_LIMIT: usize = (1 << 21) * FRAMES;

#[derive(Clone)]
struct Page {
    pool: Arc<PagePool>,
    index: usize,
}

impl Page {
    fn follows(&self, first: &Page, distance: usize) -> bool {
        Arc::ptr_eq(&self.pool, &first.pool) && self.index == first.index + distance
    }
}

struct Physical {
    next_frame: usize,
    pages: BTreeMap<usize, Page>,
    mapped: BTreeMap<usize, Page>,
}

static PHYSICAL: LazyLock<Mutex<Physical>> = LazyLock::new(|| {
    Mutex::new(Physical {
        next_frame: FIRST_FRAME,
        pages: BTreeMap::new(),
        mapped: BTreeMap::new(),
    })
});

pub(super) fn with_virtual_regions<T>(f: impl FnOnce() -> T) -> T {
    let _physical = lock(&PHYSICAL);
    f()
}

pub(crate) extern "system" fn XMemAllocatePhysicalPages(
    _flags: u64,
    count: *mut usize,
    pages: *mut usize,
) -> i32 {
    if count.is_null() || pages.is_null() {
        return 0;
    }
    // SAFETY: the title passes a count and an array of that many page handles.
    let requested = unsafe { count.read() };
    let mut physical = lock(&PHYSICAL);
    let first = physical.next_frame;
    let available = (FRAME_LIMIT - first) / FRAMES;
    if requested == 0 || requested > available {
        // SAFETY: the input count is also the output count.
        unsafe { count.write(0) };
        return 0;
    }
    let pool = match PagePool::new(requested * PAGE) {
        Ok(pool) => Arc::new(pool),
        Err(error) => {
            tracing::warn!(requested, %error, "XMemAllocatePhysicalPages failed");
            // SAFETY: the input count is also the output count.
            unsafe { count.write(0) };
            return 0;
        }
    };
    physical.next_frame += requested * FRAMES;
    for index in 0..requested {
        let number = first + index * FRAMES;
        physical.pages.insert(
            number,
            Page {
                pool: pool.clone(),
                index,
            },
        );
        // SAFETY: the title passes a writable array of the requested length.
        unsafe { pages.add(index).write(number) };
    }
    1
}

pub(crate) extern "system" fn XMemFreePhysicalPages(n: usize, pages: *const usize) -> i32 {
    if pages.is_null() || n > FRAME_LIMIT / FRAMES {
        return 0;
    }
    let mut physical = lock(&PHYSICAL);
    // SAFETY: the title passes n handles. The mapped views keep their own pool references.
    for &page in unsafe { std::slice::from_raw_parts(pages, n) } {
        physical.pages.remove(&page);
    }
    1
}

fn replace_pages(physical: &mut Physical, base: usize, n: usize, first: Option<&Page>) -> bool {
    let len = n * PAGE;
    // SAFETY: map entry points validate the range is owned while the physical mutex is held.
    let changed = unsafe {
        match first {
            Some(page) => page
                .pool
                .map_over(page.index * PAGE, len, base, Protect::READ_WRITE),
            None => mem::unmap_over(base as *mut u8, len),
        }
    };
    if let Err(error) = changed {
        tracing::warn!(base, len, %error, "XMem physical mapping failed");
        return false;
    }
    for index in 0..n {
        let at = base + index * PAGE;
        if let Some(page) = first {
            physical.mapped.insert(
                at,
                Page {
                    pool: page.pool.clone(),
                    index: page.index + index,
                },
            );
        } else {
            physical.mapped.remove(&at);
        }
    }
    true
}

fn owned_pages(base: usize, len: usize) -> bool {
    base != 0
        && base.is_multiple_of(PAGE)
        && base.checked_add(len).is_some()
        && region_of(base, len).is_ok()
}

pub(crate) extern "system" fn XMemMapPhysicalPages(
    address: *mut c_void,
    n: usize,
    pages: *const usize,
) -> *mut c_void {
    let _call = enter("XMemMapPhysicalPages");
    if n == 0 {
        return address;
    }
    let Some(len) = n.checked_mul(PAGE) else {
        return null_mut();
    };
    let base = address as usize;
    let mut physical = lock(&PHYSICAL);
    if !owned_pages(base, len) {
        return null_mut();
    }
    if pages.is_null() {
        return if replace_pages(&mut physical, base, n, None) {
            address
        } else {
            null_mut()
        };
    }
    // SAFETY: the title passes n handles, with n bounded by the owned address range.
    let pages = unsafe { std::slice::from_raw_parts(pages, n) };
    if pages.iter().any(|page| !physical.pages.contains_key(page)) {
        return null_mut();
    }
    let mut index = 0;
    while index < n {
        let first = physical.pages[&pages[index]].clone();
        let run = 1 + pages[index + 1..]
            .iter()
            .enumerate()
            .take_while(|(offset, page)| physical.pages[*page].follows(&first, offset + 1))
            .count();
        if !replace_pages(&mut physical, base + index * PAGE, run, Some(&first)) {
            return null_mut();
        }
        index += run;
    }
    address
}

extern "system" fn XMemMapPhysicalPagesScatter(
    addresses: *const *mut c_void,
    n: usize,
    pages: *const usize,
) -> i32 {
    let _call = enter("XMemMapPhysicalPagesScatter");
    if addresses.is_null() || n > FRAME_LIMIT / FRAMES {
        return 0;
    }
    // SAFETY: the title passes n addresses and, if not null, n handles.
    let addresses = unsafe { std::slice::from_raw_parts(addresses, n) };
    let pages = (!pages.is_null()).then(|| unsafe { std::slice::from_raw_parts(pages, n) });
    let page_at = |i| pages.map_or(0, |p| p[i]);
    let mut physical = lock(&PHYSICAL);
    for (i, &address) in addresses.iter().enumerate() {
        let page = page_at(i);
        if !owned_pages(address as usize, PAGE)
            || (page != 0 && !physical.pages.contains_key(&page))
        {
            return 0;
        }
    }
    let mut index = 0;
    while index < n {
        let base = addresses[index] as usize;
        let first = physical.pages.get(&page_at(index)).cloned();
        let mut run = 1;
        while index + run < n
            && base.checked_add(run * PAGE) == Some(addresses[index + run] as usize)
            && match &first {
                Some(first) => physical.pages.get(&page_at(index + run)).is_some_and(|page| page.follows(first, run)),
                None => page_at(index + run) == 0,
            }
            // Adjacent title reservations may be independent allocations.
            && owned_pages(base, (run + 1) * PAGE)
        {
            run += 1;
        }
        if !replace_pages(&mut physical, base, run, first.as_ref()) {
            return 0;
        }
        index += run;
    }
    1
}

fn touched_pages(pages: &[usize], offset: usize, len: usize) -> Option<&[usize]> {
    if len == 0 {
        return Some(&[]);
    }
    let end = offset.checked_add(len)?;
    pages.get(offset / PAGE..end.div_ceil(PAGE))
}

pub(crate) fn pages_known(pages: &[usize], offset: usize, len: usize) -> bool {
    let physical = lock(&PHYSICAL);
    touched_pages(pages, offset, len)
        .is_some_and(|pages| pages.iter().all(|page| physical.pages.contains_key(page)))
}

pub(crate) fn write_physical(pages: &[usize], offset: usize, mut data: &[u8]) -> bool {
    let physical = lock(&PHYSICAL);
    let Some(pages) = touched_pages(pages, offset, data.len()) else {
        return false;
    };
    if pages.iter().any(|page| !physical.pages.contains_key(page)) {
        return false;
    }
    let mut within = offset % PAGE;
    for page in pages {
        let page = &physical.pages[page];
        let len = data.len().min(PAGE - within);
        let Ok(window) = page.pool.window(page.index * PAGE + within, len) else {
            return false;
        };
        // SAFETY: this window is writable for len bytes, and data is a separate staging slice.
        unsafe { ptr::copy_nonoverlapping(data.as_ptr(), window.as_mut_ptr(), len) };
        data = &data[len..];
        within = 0;
    }
    true
}

pub(super) fn release_region(base: usize) -> Option<usize> {
    let mut physical = lock(&PHYSICAL);
    let (_, len) = region_at(base).filter(|&(start, _)| start == base)?;
    // SAFETY: the full owned region, with physical mappings synchronized under this mutex.
    unsafe { mem::release(base as *mut u8, len) }.ok()?;
    forget_region(base);
    let addresses: Vec<_> = physical
        .mapped
        .range(base..base + len)
        .map(|(&at, _)| at)
        .collect();
    for at in addresses {
        physical.mapped.remove(&at);
    }
    Some(len)
}

pub(super) fn decommit_owned(base: usize, len: usize) -> bool {
    let physical = lock(&PHYSICAL);
    if region_of(base, len).is_err() {
        return false;
    }
    let end = base + len;
    let mut cursor = base;
    let mut aliases = physical.mapped.range((base & !(PAGE - 1))..end).peekable();
    while let Some((&at, _)) = aliases.next() {
        if cursor < at {
            // SAFETY: owned anonymous pages up to the next alias.
            if unsafe { mem::decommit(cursor as *mut u8, at - cursor) }.is_err() {
                return false;
            }
            cursor = at;
        }
        let mut alias_end = at + PAGE;
        while aliases.next_if(|(next, _)| **next == alias_end).is_some() {
            alias_end += PAGE;
        }
        let alias_end = alias_end.min(end);
        // Keep the shared backing for other aliases, while this address becomes inaccessible.
        // SAFETY: the checked intersection with the caller's reservation.
        if unsafe { mem::protect(cursor as *mut u8, alias_end - cursor, Protect::NO_ACCESS) }
            .is_err()
        {
            return false;
        }
        cursor = alias_end;
    }
    // SAFETY: an owned, anonymously backed tail.
    cursor == end || unsafe { mem::decommit(cursor as *mut u8, end - cursor) }.is_ok()
}

#[derive(Default)]
#[repr(C)]
struct WorkingSet {
    title_limit: usize,
    title_used: usize,
    tools_limit: usize,
    tools_used: usize,
    stack_used: u32,
    physical_pages: u32,
    gpu_optimal_limit: usize,
    gpu_optimal_used: usize,
    tools_gpu_optimal_limit: usize,
    tools_gpu_optimal_used: usize,
    kernel_pool_used: u32,
    kernel_pool_limit: u32,
}

static TRANSFERRED: AtomicUsize = AtomicUsize::new(0);

extern "system" fn XMemGetWorkingSetStatistics(_which: u32, out: *mut WorkingSet) -> i32 {
    if out.is_null() {
        return 0;
    }
    let (gpu_optimal, standard) = victory_gpu::console::current().title_memory();
    let stats = WorkingSet {
        title_limit: gpu_optimal + standard.saturating_sub(TRANSFERRED.load(Ordering::Relaxed)),
        title_used: mem::footprint(),
        gpu_optimal_limit: gpu_optimal,
        ..WorkingSet::default()
    };
    // SAFETY: the title passes room for the working set statistics.
    unsafe { out.write(stats) };
    1
}

extern "system" fn XMemTransferMemory(kind: u32, size: usize) -> i32 {
    if size == 0 {
        return 1;
    }
    let Some(size) = size
        .checked_next_multiple_of(LARGE_PAGE)
        .filter(|_| kind == 0)
    else {
        return 0;
    };
    let standard = victory_gpu::console::current().title_memory().1;
    i32::from(
        TRANSFERRED
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |transferred| {
                transferred.checked_add(size).filter(|&sum| sum <= standard)
            })
            .is_ok(),
    )
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "xmem",
        dlls: &["xmem.dll"],
        exports: vec![
            hle_export!(XMemAlloc),
            hle_export!(XMemFree),
            hle_export!(XMemAllocDefault),
            hle_export!(XMemFreeDefault),
            hle_export!(XMemIsToolsMemAvailable),
            hle_export!(XMemAllocatePhysicalPages),
            hle_export!(XMemFreePhysicalPages),
            hle_export!(XMemMapPhysicalPages),
            hle_export!(XMemMapPhysicalPagesScatter),
            hle_export!(XMemVirtualAlloc),
            hle_export!(XMemVirtualQuery),
            hle_export!(XMemGetWorkingSetStatistics),
            hle_export!(XMemTransferMemory),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn query(address: *const c_void) -> BasicInformation {
        let mut info = BasicInformation::default();
        assert_eq!(XMemVirtualQuery(-1, address, &mut info), 1);
        info
    }

    struct Reservation(*mut c_void);

    impl Reservation {
        fn new(size: usize, kind: u32) -> Self {
            let at = XMemVirtualAlloc(null_mut(), size, kind, 0, 4);
            assert!(!at.is_null());
            Self(at)
        }

        fn at(&self, page: usize) -> *mut c_void {
            self.0.cast::<u8>().wrapping_add(page * PAGE).cast()
        }
    }

    impl Drop for Reservation {
        fn drop(&mut self) {
            assert_eq!(
                super::super::VirtualFree(self.0, 0, super::super::MEM_RELEASE),
                1
            );
        }
    }

    #[test]
    fn title_and_bvh_xmem_imports_resolve_to_hle() {
        for name in [
            "XMemAlloc",
            "XMemAllocDefault",
            "XMemAllocatePhysicalPages",
            "XMemFree",
            "XMemFreeDefault",
            "XMemFreePhysicalPages",
            "XMemGetWorkingSetStatistics",
            "XMemIsToolsMemAvailable",
            "XMemMapPhysicalPages",
            "XMemMapPhysicalPagesScatter",
            "XMemTransferMemory",
            "XMemVirtualAlloc",
            "XMemVirtualQuery",
        ] {
            assert!(
                crate::registry::lookup("XMEM.dll", name).is_some(),
                "{name}"
            );
        }
    }

    #[test]
    fn virtual_allocation_preserves_alignment_query_and_default_allocations() {
        assert_eq!(size_of::<BasicInformation>(), 0x40);
        assert_eq!(size_of::<WorkingSet>(), 0x50);
        let memory = Reservation::new(LARGE_PAGE, PAGES_2M | MEM_RESERVE);
        assert_eq!(memory.0 as usize & (LARGE_PAGE - 1), 0);
        assert_eq!(query(memory.0).flags, 0);
        assert_eq!(
            XMemVirtualAlloc(memory.at(1), PAGE, MEM_COMMIT, 0, 4),
            memory.at(1)
        );
        assert_eq!(query(memory.at(1)).flags, GRAPHICS);
        assert_eq!(query(memory.at(1)).host[1], memory.0 as u64);
        assert_eq!(query(memory.0).flags, 0);

        let attributes = 12 << 24;
        let block = XMemAllocDefault(64, attributes);
        assert!(!block.is_null());
        assert_eq!(block as usize % 4096, 0);
        // SAFETY: wrote within a newly allocated block.
        unsafe { block.cast::<u8>().write(0x81) };
        XMemFreeDefault(block, attributes);
    }

    #[test]
    fn physical_pages_share_storage_and_outlive_their_handles() {
        let a = Reservation::new(3 * PAGE, PAGES_64K | MEM_RESERVE);
        let b = Reservation::new(PAGE, PAGES_64K | MEM_RESERVE);
        let mut n = 2;
        let mut pages = [0; 2];
        assert_eq!(XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()), 1);
        assert_eq!(XMemMapPhysicalPages(a.0, n, pages.as_ptr()), a.0);
        assert_eq!(
            XMemMapPhysicalPagesScatter(&b.0, 1, pages.as_ptr().wrapping_add(1)),
            1
        );
        assert!(pages_known(&pages, PAGE - 1, 2));
        assert!(write_physical(&pages, PAGE - 1, &[0x52, 0x73]));
        // SAFETY: both reservations contain mapped, accessible aliases.
        unsafe {
            assert_eq!(a.at(1).cast::<u8>().sub(1).read(), 0x52);
            assert_eq!(a.at(1).cast::<u8>().read(), 0x73);
            assert_eq!(b.0.cast::<u8>().read(), 0x73);
        }

        let bogus = [pages[0], 1];
        assert_eq!(XMemMapPhysicalPages(a.0, n, bogus.as_ptr()), null_mut());
        assert!(!write_physical(&bogus, PAGE - 1, &[0x16, 0x19]));
        // SAFETY: the rejected requests leave both existing mappings accessible and unchanged.
        unsafe {
            assert_eq!(a.at(1).cast::<u8>().sub(1).read(), 0x52);
            assert_eq!(a.at(1).cast::<u8>().read(), 0x73);
        }
        assert_eq!(XMemMapPhysicalPages(a.at(2), 2, pages.as_ptr()), null_mut());

        assert_eq!(
            super::super::VirtualFree(a.at(1), PAGE, super::super::MEM_DECOMMIT),
            1
        );
        assert_eq!(query(a.at(1)).flags, 0);
        assert_eq!(XMemVirtualAlloc(a.at(1), PAGE, MEM_COMMIT, 0, 4), a.at(1));
        assert_eq!(XMemFreePhysicalPages(n, pages.as_ptr()), 1);
        assert!(!pages_known(&pages, 0, PAGE));
        assert_eq!(XMemMapPhysicalPagesScatter(&b.0, 1, ptr::null()), 1);
        assert_eq!(query(b.0).flags, 0);
        // SAFETY: this alias remains mapped independently of handles and other views.
        unsafe { assert_eq!(a.at(1).cast::<u8>().read(), 0x73) };
    }
}
