//! `VICTORY_METAL_COUNT_WATCH=<console hash prefix>[:<user word>:<descriptor offset>:<record stride>:<field offset>]`
//! (diagnostic, off by default): for each direct dispatch of the compute
//! pipelines whose name (`[compute <hash>]`) starts with the prefix, the
//! loop bound the program reads from title memory is read at encode time and
//! again when the command buffer completes, and logged.
//!
//! The default recipe is `CS_CollectTriangles_Meshlets` (6b82bc7d22016cb5),
//! whose outer loop runs `v2 += 1024` until `v2 >= s56` (0x0238..0x2d8c), with
//! `s56` the first dword of the 52-byte record `t72[gid.z]`: user data word 5
//! (s5) is the address of the program's second descriptor table (title
//! memory, high dword 0), the buffer descriptor (V#) of t72 is at byte 0x20
//! of it, and the record of group z is at `base + z * 52`. Three runs that
//! reached the arrest scene stopped with this dispatch running away
//! (CHAR3-HANDOFF section G): a count that is garbage, or that changes
//! between our encoding and the GPU's read, would do that.
//!
//! One line per watched dispatch: the program, its groups, the table and
//! records addresses, the descriptor's stride and record count, and per
//! group z (at most 64) the value at encode and at completion; flagged when
//! they differ or exceed `1 << 20`. Lines are rate-limited (the first 64,
//! then powers of two); flagged ones have their own count. Off: one
//! `OnceLock` read per command buffer, nothing else. Hooked into
//! `work::reservation` (encoding) and `work::observe` (completion), so both
//! the execution timeline and the synchronous path are covered without
//! touching the execution layer.

use std::sync::Arc;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::{MetalCmd, MetalOp};

/// What to read (see the module comment).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Recipe {
    pub(crate) prefix: String,
    pub(crate) user_word: u32,
    pub(crate) descriptor_offset: u64,
    pub(crate) stride: u64,
    pub(crate) field: u64,
}

/// A count past this is flagged.
pub(crate) const SANE: u32 = 1 << 20;
/// Groups in z read per dispatch, at most.
const MOST_Z: u64 = 64;

fn number(s: &str) -> Option<u64> {
    let s = s.trim();
    match s.strip_prefix("0x") {
        Some(h) => u64::from_str_radix(h, 16).ok(),
        None => s.parse().ok(),
    }
}

/// The switch's value, parsed: `None` when unset, empty or unreadable.
pub(crate) fn parse(v: Option<&str>) -> Option<Recipe> {
    let v = v?.trim();
    let mut parts = v.split(':');
    let prefix = parts.next()?.trim().to_ascii_lowercase();
    if prefix.is_empty() || !prefix.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let rest: Vec<&str> = parts.collect();
    let (user_word, descriptor_offset, stride, field) = match rest.as_slice() {
        [] => (5, 0x20, 52, 0),
        [w, d, s, f] => (u32::try_from(number(w)?).ok()?, number(d)?, number(s)?, number(f)?),
        _ => return None,
    };
    Some(Recipe { prefix, user_word, descriptor_offset, stride: stride.max(1), field })
}

fn recipe() -> Option<&'static Recipe> {
    static R: OnceLock<Option<Recipe>> = OnceLock::new();
    R.get_or_init(|| {
        let r = parse(std::env::var("VICTORY_METAL_COUNT_WATCH").ok().as_deref());
        if let Some(r) = &r {
            tracing::warn!(?r, "Metal: loop bounds of a program watched at encode and completion (VICTORY_METAL_COUNT_WATCH)");
        }
        r
    })
    .as_ref()
}

/// A dword of title memory, if committed.
fn read_u32(va: u64) -> Option<u32> {
    if va == 0 || !va.is_multiple_of(4) {
        return None;
    }
    let _reading = crate::watch::title_memory_reading_range(va as usize, 4);
    if victory_metal::chunks::committed_extent(va, 4) < 4 {
        return None;
    }
    // SAFETY: committed, guarded against remapping while read; a racing
    // write gives a torn value, which is what this watch is for.
    Some(unsafe { std::ptr::read_volatile(va as *const u32) })
}

/// The buffer descriptor (V#) words at `va`, decoded: base address, stride,
/// record count.
pub(crate) fn v_sharp(words: [u32; 4]) -> (u64, u32, u32) {
    let base = u64::from(words[0]) | u64::from(words[1] & 0xffff) << 32;
    let stride = (words[1] >> 16) & 0x3fff;
    (base, stride, words[2])
}

/// One watched dispatch.
pub(crate) struct Watched {
    name: String,
    groups: [u64; 3],
    table: u64,
    base: u64,
    v_stride: u32,
    v_records: u32,
    /// (z, address, value at encode).
    at_encode: Vec<(u64, u64, Option<u32>)>,
}

/// The program's user-data word `index` in `c`'s top level.
fn user_word(c: &MetalCmd, index: u32) -> Option<u32> {
    let at = c.pso.top_level.constants_offset(victory_shader::emit::USER_DATA_SPACE, 0)? as usize + index as usize * 4;
    c.top.get(at..at + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()))
}

fn watch(r: &Recipe, c: &MetalCmd) -> Option<Watched> {
    let name = c.pso.name.as_str();
    let hash = name.strip_prefix("[compute ")?;
    if !hash.to_ascii_lowercase().starts_with(&r.prefix) {
        return None;
    }
    let table = u64::from(user_word(c, r.user_word)?);
    let (base, v_stride, v_records, at_encode) = counts_at(r, table, c.groups[2]);
    Some(Watched { name: name.to_string(), groups: c.groups, table, base, v_stride, v_records, at_encode })
}

/// The descriptor at `table + descriptor_offset` decoded, and the counts of
/// groups z = 0..`z_count` (at most [`MOST_Z`]): (z, address, value).
#[allow(clippy::type_complexity)]
pub(crate) fn counts_at(r: &Recipe, table: u64, z_count: u64) -> (u64, u32, u32, Vec<(u64, u64, Option<u32>)>) {
    let d = table + r.descriptor_offset;
    let words = [read_u32(d), read_u32(d + 4), read_u32(d + 8), read_u32(d + 12)];
    let (base, v_stride, v_records) = match words {
        [Some(a), Some(b), Some(c), Some(e)] => v_sharp([a, b, c, e]),
        _ => (0, 0, 0),
    };
    let counts = (0..z_count.min(MOST_Z))
        .map(|z| {
            let va = base + z * r.stride + r.field;
            (z, va, if base == 0 { None } else { read_u32(va) })
        })
        .collect();
    (base, v_stride, v_records, counts)
}

/// Watched dispatches between their encoding and their completion, by
/// operation (`Arc` address): the hooks sit in `work::reservation` (when a
/// command buffer is planned) and `work::observe` (when it completed, or
/// failed with no time), so the execution layer is not touched.
static PENDING: std::sync::Mutex<Option<std::collections::HashMap<usize, Watched>>> = std::sync::Mutex::new(None);
/// Pending entries kept at most (dispatches that never complete are dropped
/// past this).
const MOST_PENDING: usize = 4096;

/// Hook (`work::reservation`): `ops` are being put into a command buffer.
pub(crate) fn note_encode(ops: &[Arc<MetalOp>]) {
    let Some(r) = recipe() else { return };
    for op in ops {
        let MetalOp::Dispatch(c) = &**op else { continue };
        let key = Arc::as_ptr(op) as usize;
        if PENDING.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|p| p.contains_key(&key)) {
            continue;
        }
        let Some(w) = watch(r, c) else { continue };
        // A count already past the bound: said now (the command buffer may never complete).
        if w.at_encode.iter().any(|(_, _, v)| v.is_some_and(|v| v > SANE)) {
            let n = FLAGGED.fetch_add(1, Relaxed);
            if due(n) {
                tracing::warn!(n, name = %w.name, groups = ?w.groups, table = format_args!("{:#x}", w.table), records = format_args!("{:#x}", w.base),
                    counts = ?w.at_encode.iter().map(|c| c.2).collect::<Vec<_>>(), "Metal count watch: a loop bound past 1<<20 at encode");
            }
        }
        let mut g = PENDING.lock().unwrap_or_else(|e| e.into_inner());
        let p = g.get_or_insert_with(std::collections::HashMap::new);
        if p.len() >= MOST_PENDING {
            p.clear();
        }
        p.insert(key, w);
    }
}

/// Hook (`work::observe`): the command buffer holding `ops` completed
/// (`gpu_ns` 0: it failed or measured nothing).
pub(crate) fn note_complete(ops: &[Arc<MetalOp>], gpu_ns: u64) {
    if recipe().is_none() {
        return;
    }
    let done: Vec<Watched> = {
        let mut g = PENDING.lock().unwrap_or_else(|e| e.into_inner());
        let Some(p) = g.as_mut() else { return };
        ops.iter().filter_map(|op| p.remove(&(Arc::as_ptr(op) as usize))).collect()
    };
    if !done.is_empty() {
        complete(done, gpu_ns);
    }
}

static LINES: AtomicU64 = AtomicU64::new(0);
static FLAGGED: AtomicU64 = AtomicU64::new(0);

fn due(n: u64) -> bool {
    n < 64 || n.is_power_of_two()
}

/// One dispatch's values: (z, at encode, at completion), and whether any
/// differs or is past [`SANE`].
pub(crate) fn judge(values: &[(u64, Option<u32>, Option<u32>)]) -> (bool, bool) {
    let differs = values.iter().any(|(_, a, b)| a != b);
    let insane = values.iter().any(|(_, a, b)| a.is_some_and(|v| v > SANE) || b.is_some_and(|v| v > SANE));
    (differs, insane)
}

/// When the command buffer completed (`gpu_ns` its GPU time): the same
/// addresses read again, and the lines logged.
pub(crate) fn complete(watched: Vec<Watched>, gpu_ns: u64) {
    for w in watched {
        let values: Vec<(u64, Option<u32>, Option<u32>)> =
            w.at_encode.iter().map(|&(z, va, at)| (z, at, if w.base == 0 { None } else { read_u32(va) })).collect();
        let (differs, insane) = judge(&values);
        let flagged = differs || insane;
        let n = if flagged { FLAGGED.fetch_add(1, Relaxed) } else { LINES.fetch_add(1, Relaxed) };
        if !due(n) {
            continue;
        }
        let shown: Vec<String> = values
            .iter()
            .map(|(z, a, b)| {
                let f = |v: &Option<u32>| v.map_or_else(|| "-".to_string(), |v| v.to_string());
                if a == b { format!("z{z}={}", f(a)) } else { format!("z{z}={}->{}", f(a), f(b)) }
            })
            .collect();
        let line = format!(
            "{} groups {:?} table {:#x} records {:#x} (V# stride {} records {}) gpu {:.3} ms: {}",
            w.name,
            w.groups,
            w.table,
            w.base,
            w.v_stride,
            w.v_records,
            gpu_ns as f64 / 1e6,
            shown.join(" ")
        );
        if flagged {
            tracing::warn!(n, differs, insane, "Metal count watch: {line}");
        } else {
            tracing::info!(n, "Metal count watch: {line}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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

    #[test]
    fn a_buffer_descriptor_decodes() {
        // base 0x1_2345_6780, stride 52, 1000 records
        let (base, stride, records) = v_sharp([0x2345_6780, 0x0001 | 52 << 16, 1000, 0]);
        assert_eq!((base, stride, records), (0x1_2345_6780, 52, 1000));
    }

    #[test]
    fn changed_and_insane_counts_are_flagged() {
        assert_eq!(judge(&[(0, Some(5), Some(5)), (1, Some(7), Some(7))]), (false, false));
        assert_eq!(judge(&[(0, Some(5), Some(6))]), (true, false));
        assert_eq!(judge(&[(0, Some(SANE + 1), Some(SANE + 1))]), (false, true));
        assert_eq!(judge(&[(0, None, Some(3))]), (true, false));
    }

    /// A descriptor table and its record list in memory of our own standing
    /// in for title memory: the counts read where the V# points; a table in
    /// memory that is not committed reads nothing (and does not fault).
    #[test]
    fn the_counts_are_read_where_the_descriptor_points() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        // SAFETY: a fresh reservation of our own (test): the first 64 KiB committed.
        let mem = unsafe { VirtualAlloc(std::ptr::null(), 1 << 20, MEM_RESERVE, PAGE_READWRITE) } as u64;
        assert_ne!(mem, 0);
        // SAFETY: inside the reservation.
        assert_eq!(unsafe { VirtualAlloc(mem as *const core::ffi::c_void, 1 << 16, MEM_COMMIT, PAGE_READWRITE) } as u64, mem);
        let (table, records) = (mem, mem + 0x1000);
        let r = parse(Some("6b82")).unwrap();
        // SAFETY: inside the committed part.
        unsafe {
            let d = (table + r.descriptor_offset) as *mut u32;
            d.write(records as u32);
            d.add(1).write((records >> 32) as u32 | 52 << 16);
            d.add(2).write(3);
            for z in 0..3u64 {
                ((records + z * 52) as *mut u32).write(100 + z as u32);
            }
        }
        let (base, stride, n, counts) = counts_at(&r, table, 3);
        assert_eq!((base, stride, n), (records, 52, 3));
        assert_eq!(counts.iter().map(|c| c.2).collect::<Vec<_>>(), vec![Some(100), Some(101), Some(102)]);
        // A table past the committed part: nothing read.
        let (base, _, _, counts) = counts_at(&r, mem + (1 << 17), 2);
        assert_eq!(base, 0);
        assert!(counts.iter().all(|c| c.2.is_none()));
    }
}
