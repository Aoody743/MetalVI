//! Title views as Metal Shader Converter descriptor entries: what the Metal
//! backend writes into its view heap (bind point 0) for each slot of a
//! title heap. Buffers are title memory seen through [`Chunks`] (no copy);
//! textures and samplers come with the render path (P2) and give `None`
//! here for now, as do typed buffer views (they need a texture buffer view).

use victory_metal::chunks::Chunks;
use victory_metal::ir::DescriptorEntry;

use super::metal_views::{Window, placed_address, srv_window, uav_window};
use crate::descriptor::View;
use crate::object::This;

/// Why a view has no entry yet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Missing {
    /// Textures, samplers: the render path (P2).
    NotYet,
    /// A typed buffer view: needs a texture buffer view of this title
    /// range in this DXGI format ([`super::metal::MetalBackend`] makes it).
    Typed { va: u64, bytes: u64, format: u32 },
    /// The memory is not wrapped (not mapped, outside the chunk range).
    Unmapped,
    /// A description we cannot read.
    Unreadable,
}

/// The entry for `view`.
pub(crate) fn entry(view: &View, chunks: &mut Chunks) -> Result<DescriptorEntry, Missing> {
    match view {
        View::Constant(address, size) => buffer(chunks, *address, Window { offset: 0, bytes: u64::from(*size), typed_format: None }),
        View::Shader(resource, desc) => resource_buffer(chunks, *resource, desc.as_ref().map(|d| srv_window(d))),
        View::Unordered(resource, _counter, desc) => resource_buffer(chunks, *resource, desc.as_ref().map(|d| uav_window(d))),
        View::Placed(unordered, _resource, desc) => {
            let window = if *unordered { uav_window(&desc[..10]) } else { srv_window(&desc[..10]) };
            let window = window.ok_or(Missing::Unreadable)?;
            buffer(chunks, placed_address(desc), window)
        }
        View::Sampler(_) | View::ConsoleSampler(_) => Err(Missing::NotYet),
    }
}

/// A view of a buffer resource: its memory is the title's (the address
/// the title sees is the pointer victory gave it).
fn resource_buffer(chunks: &mut Chunks, resource: usize, window: Option<Option<Window>>) -> Result<DescriptorEntry, Missing> {
    let Some((data, width)) = crate::resource::buffer_bytes(resource as This) else {
        return Err(Missing::NotYet); // a texture
    };
    let window = match window {
        // No description: the whole buffer, raw.
        None => Window { offset: 0, bytes: width, typed_format: None },
        Some(w) => w.ok_or(Missing::Unreadable)?,
    };
    buffer(chunks, data as u64, window)
}

fn buffer(chunks: &mut Chunks, base: u64, window: Window) -> Result<DescriptorEntry, Missing> {
    if let Some(format) = window.typed_format {
        return Err(Missing::Typed { va: base + window.offset, bytes: window.bytes, format });
    }
    if window.bytes == 0 {
        return Ok(DescriptorEntry::NULL);
    }
    let gpu = chunks.window(base + window.offset, window.bytes);
    if gpu == 0 {
        return Err(Missing::Unmapped);
    }
    Ok(DescriptorEntry::buffer(gpu, window.bytes))
}

/// A field of a [`DescriptorEntry`], for [`entry_writes`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Field {
    GpuVa,
    TextureView,
    Metadata,
}

/// The stores that turn entry `old` into `new`, in an order a shader reading
/// the entry meanwhile cannot see as a range wider than either: the entry is
/// three separate words, and a reader between them sees a mix. Nothing when
/// they are equal; only the address words when the metadata (a buffer's
/// size) stays (a re-resolved view of the same descriptor: either address
/// shows the same bytes); otherwise the size goes to zero first and comes
/// back last, so a mix reads zeros (a slot going to or from empty no longer
/// shows address 0 with the old size).
pub(crate) fn entry_writes(old: DescriptorEntry, new: DescriptorEntry) -> impl Iterator<Item = (Field, u64)> {
    let mut out = [None; 4];
    if old != new {
        let addresses = [(old.gpu_va != new.gpu_va).then_some((Field::GpuVa, new.gpu_va)), (old.texture_view_id != new.texture_view_id).then_some((Field::TextureView, new.texture_view_id))];
        if old.metadata == new.metadata {
            out[..2].copy_from_slice(&addresses);
        } else {
            out[0] = (old.metadata != 0).then_some((Field::Metadata, 0));
            out[1..3].copy_from_slice(&addresses);
            out[3] = (new.metadata != 0).then_some((Field::Metadata, new.metadata));
        }
    }
    out.into_iter().flatten()
}

/// Writes `new` into the heap entry at `dst` in the order [`entry_writes`] gives.
///
/// # Safety
/// `dst` is a live, aligned entry of a heap buffer of ours.
pub(crate) unsafe fn store_entry(dst: *mut DescriptorEntry, new: DescriptorEntry) {
    // SAFETY: the caller's entry.
    let old = unsafe { dst.read_volatile() };
    for (field, value) in entry_writes(old, new) {
        // SAFETY: a field of the caller's entry; volatile stores are not
        // reordered among themselves, and x86 (and Rosetta) keeps stores in order.
        unsafe {
            match field {
                Field::GpuVa => (&raw mut (*dst).gpu_va).write_volatile(value),
                Field::TextureView => (&raw mut (*dst).texture_view_id).write_volatile(value),
                Field::Metadata => (&raw mut (*dst).metadata).write_volatile(value),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Applies the writes one by one, giving every state a reader can see.
    fn states(old: DescriptorEntry, new: DescriptorEntry) -> Vec<DescriptorEntry> {
        let mut e = old;
        let mut out = vec![e];
        for (f, v) in entry_writes(old, new) {
            match f {
                Field::GpuVa => e.gpu_va = v,
                Field::TextureView => e.texture_view_id = v,
                Field::Metadata => e.metadata = v,
            }
            out.push(e);
        }
        out
    }

    /// No state between two buffer entries pairs an address with a size
    /// that is not its own (unless the sizes are equal), and the last
    /// state is the new entry.
    #[test]
    fn a_reader_never_sees_an_address_with_another_size() {
        let a = DescriptorEntry::buffer(0x1_0000, 0x100);
        let b = DescriptorEntry::buffer(0x2_0000, 0x40);
        let same_size = DescriptorEntry::buffer(0x3_0000, 0x100);
        let null = DescriptorEntry::NULL;
        for (old, new) in [(a, b), (b, a), (null, a), (a, null), (a, same_size), (null, null), (a, a)] {
            let seen = states(old, new);
            assert_eq!(*seen.last().unwrap(), new);
            for s in &seen {
                let size = s.metadata & 0xffff_ffff;
                let fine = size == 0 || (s.gpu_va == old.gpu_va && s.metadata == old.metadata) || (s.gpu_va == new.gpu_va && s.metadata == new.metadata);
                assert!(fine, "{old:x?} -> {new:x?}: a reader could see {s:x?}");
            }
        }
        assert_eq!(entry_writes(a, a).count(), 0, "an unchanged entry is not written");
        assert_eq!(entry_writes(a, same_size).collect::<Vec<_>>(), vec![(Field::GpuVa, 0x3_0000)], "same size: the address alone");
    }

    #[test]
    fn stores_land_in_the_entry() {
        let mut e = DescriptorEntry::buffer(0x1_0000, 0x100);
        for new in [DescriptorEntry::NULL, DescriptorEntry::typed_buffer(0x5_0000, 0x80, 7, 3), DescriptorEntry::texture(9, 0.5, 2)] {
            // SAFETY: a local entry.
            unsafe { store_entry(&raw mut e, new) };
            assert_eq!(e, new);
        }
    }
}
