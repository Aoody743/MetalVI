use super::*;

fn alloc(bytes: usize) -> u64 {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
    // SAFETY: a fresh allocation of our own, never freed (test).
    let at = unsafe { VirtualAlloc(std::ptr::null(), bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
    assert_ne!(at, 0);
    at
}

/// Writes `count` 52-byte records whose first dwords are `first + z`.
fn records_at(at: u64, count: u64, first: u32) {
    for z in 0..count {
        // SAFETY: inside an allocation of ours.
        unsafe { ((at + z * 52) as *mut u32).write(first + z as u32) };
    }
}

fn read(va: u64) -> Option<u32> {
    // SAFETY: tests read only memory of their own.
    Some(unsafe { (va as *const u32).read_volatile() })
}

/// A fake GPU address range `[gpu, gpu + len)` that a wrapper shows at
/// host address `host`.
fn wrapper(gpu: u64, len: u64, host: u64, wrap: Wrap, stale: bool) -> impl Fn(u64) -> Option<Backing> {
    move |at| (at >= gpu && at - gpu < len).then_some(Backing { host: host + (at - gpu), wrap, stale, start: host, len })
}

const GPU: u64 = 0x1_0000_0000;

#[test]
fn the_switch_parses_with_and_without_a_recipe() {
    assert_eq!(parse(None), None);
    assert_eq!(parse(Some("")), None);
    assert_eq!(parse(Some("not-hex")), None);
    let r = parse(Some("6B82BC7D")).unwrap();
    assert_eq!((r.prefix.as_str(), r.user_word, r.descriptor_offset, r.stride, r.field), ("6b82bc7d", 5, 0x20, 52, 0));
    let r = parse(Some("abcd:4:0x10:12:8")).unwrap();
    assert_eq!((r.user_word, r.descriptor_offset, r.stride, r.field), (4, 0x10, 12, 8));
    assert_eq!(parse(Some("abcd:4:0x10")), None, "a recipe has all four numbers");
}

/// The user word is the table's byte offset in the view heap (as
/// `user_value` passes a table); the slot is the one binding picks for
/// t72 (`table + table_offset_dwords * 4`, dword 8 of the second table in
/// 6b82's resources) in 32-byte slots, as `heap_index` computes it.
#[test]
fn the_slot_is_the_one_the_translation_reads() {
    let (heap_start, table) = (0x5_0000_0000u64, 0x5_0000_0000u64 + 0xf5_f140);
    let word = (table - heap_start) as u32;
    let t72_offset_dwords = 8u64;
    assert_eq!(slot_index(word, t72_offset_dwords * 4), ((table + t72_offset_dwords * 4 - heap_start) / 32) as u32);
    // A logged dispatch of run3-m5R1-1129 (`table 0xf5f140`, read then as
    // a title address): slot 0x7af8b of the view heap.
    assert_eq!(slot_index(0xf5_f140, 0x20), 0x7_af8b);
}

/// Records in title memory behind a wrapper over the title addresses
/// themselves: the GPU's reads are the records, nothing is flagged, and a
/// group past the entry's size reads zero.
#[test]
fn the_record_the_entry_points_at_is_read() {
    let r = parse(Some("6b82")).unwrap();
    let title = alloc(1 << 16) + 0x100;
    records_at(title, 3, 100);
    let entry = DescriptorEntry::buffer(GPU, 3 * 52);
    let records = resolve(
        &r,
        0xf5_f140,
        4,
        |index| {
            assert_eq!(index, 0x7_af8b);
            Some((entry, Some((title, title + 3 * 52))))
        },
        wrapper(GPU, 1 << 16, title, Wrap::Span, false),
        read,
        read,
    );
    assert_eq!(records.entry, Some(entry));
    assert_eq!(records.counts.iter().map(|c| c.gpu).collect::<Vec<_>>(), vec![Some(100), Some(101), Some(102), Some(0)]);
    assert!(records.counts[3].outside);
    assert_eq!(records.counts[1].host, Some(title + 52));
    assert_eq!(records.counts[1].title_va, Some(title + 52));
    assert_eq!(judge(&records, Some(&records)), Flags::default());
}

/// The entry's wrapper is a mirror that still shows the pages the title
/// has since remapped: the GPU reads a garbage count from the mirror while
/// title memory holds the real one. Flagged as read elsewhere, as a
/// mismatch and as past the bound, and the line names the mirror.
#[test]
fn a_record_behind_a_stale_mirror_is_flagged() {
    let r = parse(Some("6b82")).unwrap();
    let title = alloc(1 << 16);
    let mirror = alloc(1 << 16);
    records_at(title, 2, 40);
    records_at(mirror, 2, 0xcb1a_020d);
    let entry = DescriptorEntry::buffer(GPU, 2 * 52);
    let records = resolve(
        &r,
        0,
        2,
        |_| Some((entry, Some((title, title + 2 * 52)))),
        wrapper(GPU, 1 << 16, mirror, Wrap::MirrorSpan, true),
        read,
        read,
    );
    assert_eq!(records.counts.iter().map(|c| (c.gpu, c.title)).collect::<Vec<_>>(), vec![
        (Some(0xcb1a_020d), Some(40)),
        (Some(0xcb1a_020e), Some(41))
    ]);
    let flags = judge(&records, None);
    assert!(flags.insane && flags.elsewhere && flags.mismatch && flags.stale, "{flags:?}");
    assert!(!flags.changed && !flags.rewritten);
    let w = Watched { name: "[compute 6b82bc7d22016cb5]".into(), groups: [1, 1, 2], at_encode: records.clone() };
    let text = line(&w, &records, None, 0);
    assert!(text.contains("mirror span") && text.contains("STALE") && text.contains("(title 40)"), "{text}");
}

/// A count that changes between planning and completion, and a slot
/// whose entry was written again in between, are flagged.
#[test]
fn changed_counts_and_rewritten_slots_are_flagged() {
    let r = parse(Some("6b82")).unwrap();
    let title = alloc(1 << 16);
    records_at(title, 1, 5);
    let entry = DescriptorEntry::buffer(GPU, 52);
    let at = |e: DescriptorEntry| resolve(&r, 0, 1, |_| Some((e, Some((title, title + 52)))), wrapper(GPU, 1 << 16, title, Wrap::Chunk, false), read, read);
    let a = at(entry);
    records_at(title, 1, 6);
    let b = at(entry);
    let flags = judge(&a, Some(&b));
    assert!(flags.changed && !flags.rewritten && !flags.insane, "{flags:?}");
    let moved = DescriptorEntry::buffer(GPU + 0x1000, 52);
    let c = resolve(&r, 0, 1, |_| Some((moved, Some((title, title + 52)))), wrapper(GPU, 1 << 16, title, Wrap::Chunk, false), read, read);
    assert!(judge(&a, Some(&c)).rewritten);
}

/// A slot that cannot be read now (a busy lock) or a GPU address outside
/// every wrapper leaves the GPU's values unknown, not zero.
#[test]
fn unknown_slots_and_wrappers_read_nothing() {
    let r = parse(Some("6b82")).unwrap();
    let records = resolve(&r, 0, 2, |_| None, |_| None, read, read);
    assert!(records.entry.is_none() && records.counts.iter().all(|c| c.gpu.is_none() && c.title.is_none()));
    let title = alloc(1 << 16);
    let entry = DescriptorEntry::buffer(GPU, 104);
    let records = resolve(&r, 0, 2, |_| Some((entry, Some((title, title + 104)))), |_| None, read, read);
    assert!(records.backing.is_none() && records.counts.iter().all(|c| c.gpu.is_none() && c.title == Some(0)));
}
