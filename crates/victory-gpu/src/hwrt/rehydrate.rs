//! CPU expansion of packed structures named by rehydrate descriptions.
//!
//! Adapted from Ahmet-Dedeler/VIctory @ 434d4c394a5d14faa8d2f281b7231c310dbc5a24
//! (GPL-3.0). Import hooking and page readiness are not connected yet.

use super::{geometry, packed};

const DESC: usize = 48;
const MAX_DESCRIPTIONS: u32 = 4096;

fn word(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().expect("description word"))
}

fn address(bytes: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(bytes[at..at + 8].try_into().expect("description address"))
}

fn read(at: u64, len: usize) -> Option<Vec<u8>> {
    if at < 0x1_0000 || len == 0 || len > 1 << 20 {
        return None;
    }
    let mut bytes = vec![0; len];
    crate::host::read_into(at as *const u8, &mut bytes).then_some(bytes)
}

fn expand(desc: &[u8], alias: u64) -> Result<(Vec<u8>, Vec<u8>), &'static str> {
    if word(desc, 8) != 1 {
        return Err("inputs that are not bottom-level inputs");
    }
    let (dest, count, layout, descriptions, source) =
        (address(desc, 0), word(desc, 16), word(desc, 20), address(desc, 24), address(desc, 32));
    let original = [source, dest, alias]
        .into_iter()
        .find_map(geometry::structure_at)
        .ok_or("the structure cannot be read")?;
    let geometries = geometry::read(count, layout, descriptions)?;
    let expanded = packed::unpack(
        &original,
        &|index, primitive| geometry::corners(&geometries, index, primitive),
        &|index| geometry::transform(&geometries, index),
    )?;
    Ok((expanded, original))
}

fn put(at: u64, bytes: &[u8]) -> bool {
    if at < 0x1_0000 {
        return false;
    }
    crate::watch::writing(at as usize, bytes.len());
    crate::host::write_mapped(at as *mut u8, bytes.as_ptr(), bytes.len());
    let mut back = vec![0; bytes.len()];
    crate::host::read_into(at as *const u8, &mut back) && back == bytes
}

fn still_packed(at: u64) -> bool {
    read(at, 64).is_some_and(|header| word(&header, 0) & 0x0100_0000 != 0)
}

/// Expand descriptions that can be read and written. Return the original
/// descriptions and their alias addresses for structures still to be built.
pub(super) fn on_the_cpu(count: u32, descs: *const u8, extra: *const u64) -> Option<(Vec<u8>, Vec<u64>)> {
    if descs.is_null() || count == 0 || count > MAX_DESCRIPTIONS {
        return None;
    }
    let raw = read(descs as u64, DESC * count as usize)?;
    let extras = if extra.is_null() {
        None
    } else {
        Some(read(extra as u64, 8 * count as usize)?)
    };
    let (mut left, mut left_extra) = (Vec::new(), Vec::new());
    for (i, desc) in raw.chunks_exact(DESC).enumerate() {
        let alias = extras.as_ref().map_or(0, |bytes| address(bytes, 8 * i));
        let dest = address(desc, 0);
        let why = match expand(desc, alias) {
            Ok((expanded, original)) => {
                if put(dest, &expanded) {
                    if alias >= 0x1_0000 && alias != dest && still_packed(alias) && !put(alias, &expanded) {
                        tracing::warn!(at = %format_args!("{alias:#x}"), "a CPU-expanded structure could not be written at its second address");
                    }
                    continue;
                }
                // A failed write may have changed part of the destination.
                let _ = put(dest, &original);
                "title memory that cannot be written"
            }
            Err(why) => why,
        };
        tracing::debug!(at = %format_args!("{dest:#x}"), why, "a packed structure is left to the builder");
        left.extend_from_slice(desc);
        left_extra.push(alias);
    }
    Some((left, left_extra))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unreadable_alias_array_fails_before_writing_a_description() {
        let desc = [0u8; DESC];
        assert!(on_the_cpu(1, desc.as_ptr(), 8usize as *const u64).is_none());
        assert!(on_the_cpu(0, desc.as_ptr(), std::ptr::null()).is_none());
        assert!(on_the_cpu(1, std::ptr::null(), std::ptr::null()).is_none());
    }
}
