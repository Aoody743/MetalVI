//! Portable command-list record area (stage A, REPORT §3.3 / §3.9).
//!
//! A list's hot setting methods append a by-value record here instead of
//! touching the host list or Metal on the recording thread. The records are
//! replayed in order when the list is closed. This module holds only plain
//! bytes and a bump cursor: no Windows D3D12 type, no host list, no Metal
//! object, no pointer dereference. Handles and addresses are stored as raw
//! `u64` values; resolving them to host resources happens at decode time.
//!
//! The setter wiring and the Close decoder land in the next step; until then
//! the area has no consumer on either target, so dead-code lints are allowed
//! here by module.
#![allow(dead_code)]
//!
//! Wire format, one record after another in call order:
//!
//! ```text
//! tag: u16 LE   // list vtable slot the method is installed at (0..137)
//! len: u16 LE   // payload byte length
//! payload: [u8; len]
//! ```
//!
//! The area is a fixed bump buffer. When it fills, further records are
//! dropped and [`RecordArea::dropped`] counts them; recording never
//! allocates, locks, logs or faults, per the title-GS function rules
//! (REPORT §3.6).

/// Records the frozen stage-A hot setters (REPORT §3.4.1). Tag values are the
/// list vtable slot numbers, so a decoder maps a record straight back to the
/// setter it came from.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod tag {
    pub(crate) const TOPOLOGY: u16 = 20;
    pub(crate) const VIEWPORTS: u16 = 21;
    pub(crate) const SCISSORS: u16 = 22;
    pub(crate) const BLEND_FACTOR: u16 = 23;
    pub(crate) const STENCIL_REF: u16 = 24;
    pub(crate) const SET_PIPELINE: u16 = 25;
    pub(crate) const HEAPS: u16 = 32;
    pub(crate) const COMPUTE_TABLE: u16 = 35;
    pub(crate) const GRAPHICS_TABLE: u16 = 36;
    pub(crate) const GRAPHICS_CONSTANTS: u16 = 40;
    pub(crate) const GRAPHICS_VIEW: u16 = 42;
    pub(crate) const INDEX_BUFFER: u16 = 47;
    pub(crate) const VERTEX_BUFFERS: u16 = 48;
    pub(crate) const TARGETS: u16 = 50;
    pub(crate) const DEPTH_BOUNDS: u16 = 68;
}

/// Bump buffer capacity per list. Stage-A records are small scalars and short
/// arrays; a few hundred records fit here. Anything past the capacity is
/// dropped and counted, never reallocated on the recording path.
const CAPACITY: usize = 8 * 1024;

/// A list's recording area: a preallocated byte buffer, the put cursor, and
/// the overflow bookkeeping. One list owns one area; the recording thread has
/// sole access, and the decoder reads the whole block back when the list is
/// closed, so there is no lock here (REPORT §3.3 thread rule).
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) struct RecordArea {
    buf: Vec<u8>,
    put: usize,
    overflow: bool,
    /// Records dropped since the last [`reset`](Self::reset), for the frame
    /// diagnostics line.
    dropped: u32,
}

impl RecordArea {
    /// Preallocate the fixed buffer. Called when the list is made, like the
    /// uploads vector, not on the recording hot path.
    pub(crate) fn new() -> Self {
        Self {
            buf: vec![0u8; CAPACITY],
            put: 0,
            overflow: false,
            dropped: 0,
        }
    }

    /// Whether the buffer has filled and records are being dropped.
    pub(crate) fn overflowed(&self) -> bool {
        self.overflow
    }

    /// Records dropped since the last reset.
    pub(crate) fn dropped(&self) -> u32 {
        self.dropped
    }

    fn reject(&mut self) -> bool {
        self.overflow = true;
        self.dropped = self.dropped.saturating_add(1);
        false
    }

    pub(crate) fn push_writer(&mut self, tag: u16, writer: &Writer) -> bool {
        if writer.is_full() {
            return self.reject();
        }
        self.push(tag, writer.as_slice())
    }

    /// Append one record. Returns `false` when the buffer was already full or
    /// this record did not fit; the record is then counted as dropped, never
    /// partially written.
    pub(crate) fn push(&mut self, tag: u16, payload: &[u8]) -> bool {
        if self.overflow || payload.len() > u16::MAX as usize {
            return self.reject();
        }
        let header = (payload.len() as u16).to_le_bytes();
        let needed = 2 + 2 + payload.len();
        if self.put + needed > self.buf.len() {
            return self.reject();
        }
        self.buf[self.put..self.put + 2].copy_from_slice(&tag.to_le_bytes());
        self.put += 2;
        self.buf[self.put..self.put + 2].copy_from_slice(&header);
        self.put += 2;
        self.buf[self.put..self.put + payload.len()].copy_from_slice(payload);
        self.put += payload.len();
        true
    }

    /// Clear the cursor and overflow bookkeeping, aligned with the list
    /// reset that clears the uploads vector (REPORT §3.9 lifecycle). The
    /// backing buffer is kept for reuse.
    pub(crate) fn reset(&mut self) {
        self.put = 0;
        self.overflow = false;
        self.dropped = 0;
    }

    /// Records in call order, as `(tag, payload)`.
    pub(crate) fn records(&self) -> Records<'_> {
        Records {
            buf: &self.buf[..self.put],
            at: 0,
        }
    }
}

impl Default for RecordArea {
    fn default() -> Self {
        Self::new()
    }
}

/// Iterator over a [`RecordArea`]'s records.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) struct Records<'a> {
    buf: &'a [u8],
    at: usize,
}

impl<'a> Iterator for Records<'a> {
    type Item = (u16, &'a [u8]);

    fn next(&mut self) -> Option<Self::Item> {
        if self.at + 4 > self.buf.len() {
            return None;
        }
        let tag = u16::from_le_bytes([self.buf[self.at], self.buf[self.at + 1]]);
        let len = u16::from_le_bytes([self.buf[self.at + 2], self.buf[self.at + 3]]) as usize;
        self.at += 4;
        let payload = self.buf.get(self.at..self.at + len)?;
        self.at += len;
        Some((tag, payload))
    }
}

/// Per-record payload capacity on the stack. The recording path must not
/// allocate (REPORT §3.6): the builder writes into this fixed buffer, not a
/// heap `Vec`. A record past the capacity is marked [`Writer::is_full`] and
/// dropped by [`RecordArea::push`], never partially written.
use crate::state::{IndexView, PortableState, Rect, Root, VertexView, Viewport};

const WRITER_CAP: usize = 1024;

/// Builds one record's payload by appending plain values into a fixed stack
/// buffer. Scalars are stored little-endian; arrays are copied by value, not
/// by pointer.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) struct Writer {
    bytes: [u8; WRITER_CAP],
    len: usize,
    full: bool,
}

impl Writer {
    pub(crate) fn new() -> Self {
        Self {
            bytes: [0; WRITER_CAP],
            len: 0,
            full: false,
        }
    }

    fn append(&mut self, raw: &[u8]) {
        if self.full {
            return;
        }
        if self.len + raw.len() > WRITER_CAP {
            self.full = true;
            return;
        }
        self.bytes[self.len..self.len + raw.len()].copy_from_slice(raw);
        self.len += raw.len();
    }

    pub(crate) fn u32(&mut self, value: u32) {
        self.append(&value.to_le_bytes());
    }

    pub(crate) fn u64(&mut self, value: u64) {
        self.append(&value.to_le_bytes());
    }

    pub(crate) fn f32(&mut self, value: f32) {
        self.append(&value.to_le_bytes());
    }

    pub(crate) fn words(&mut self, values: &[u32]) {
        for &v in values {
            self.u32(v);
        }
    }

    pub(crate) fn i32(&mut self, value: i32) {
        self.append(&value.to_le_bytes());
    }

    pub(crate) fn viewport(&mut self, v: &Viewport) {
        self.f32(v.x);
        self.f32(v.y);
        self.f32(v.width);
        self.f32(v.height);
        self.f32(v.min_depth);
        self.f32(v.max_depth);
    }

    pub(crate) fn rect(&mut self, r: &Rect) {
        self.i32(r.left);
        self.i32(r.top);
        self.i32(r.right);
        self.i32(r.bottom);
    }

    pub(crate) fn vertex(&mut self, v: &VertexView) {
        self.u64(v.address);
        self.u32(v.size);
        self.u32(v.stride);
    }

    pub(crate) fn index(&mut self, v: &IndexView) {
        self.u64(v.address);
        self.u32(v.size);
        self.u32(v.format);
    }

    /// Whether the record outgrew the stack buffer; the caller drops it.
    pub(crate) fn is_full(&self) -> bool {
        self.full
    }

    /// The payload written so far (empty when full).
    pub(crate) fn as_slice(&self) -> &[u8] {
        &self.bytes[..self.len]
    }
}

/// Reads one record's payload back in the order it was written.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) struct Reader<'a> {
    payload: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    pub(crate) fn new(payload: &'a [u8]) -> Self {
        Self { payload, at: 0 }
    }

    pub(crate) fn u32(&mut self) -> Option<u32> {
        let raw = self.take(4)?;
        Some(u32::from_le_bytes(raw.try_into().ok()?))
    }

    pub(crate) fn u64(&mut self) -> Option<u64> {
        let raw = self.take(8)?;
        Some(u64::from_le_bytes(raw.try_into().ok()?))
    }

    pub(crate) fn f32(&mut self) -> Option<f32> {
        let raw = self.take(4)?;
        Some(f32::from_le_bytes(raw.try_into().ok()?))
    }

    pub(crate) fn words(&mut self, count: usize) -> Option<Vec<u32>> {
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            out.push(self.u32()?);
        }
        Some(out)
    }

    pub(crate) fn i32(&mut self) -> Option<i32> {
        let raw = self.take(4)?;
        Some(i32::from_le_bytes(raw.try_into().ok()?))
    }

    pub(crate) fn viewport(&mut self) -> Option<Viewport> {
        Some(Viewport {
            x: self.f32()?,
            y: self.f32()?,
            width: self.f32()?,
            height: self.f32()?,
            min_depth: self.f32()?,
            max_depth: self.f32()?,
        })
    }

    pub(crate) fn rect(&mut self) -> Option<Rect> {
        Some(Rect {
            left: self.i32()?,
            top: self.i32()?,
            right: self.i32()?,
            bottom: self.i32()?,
        })
    }

    pub(crate) fn vertex(&mut self) -> Option<VertexView> {
        Some(VertexView {
            address: self.u64()?,
            size: self.u32()?,
            stride: self.u32()?,
        })
    }

    pub(crate) fn index(&mut self) -> Option<IndexView> {
        Some(IndexView {
            address: self.u64()?,
            size: self.u32()?,
            format: self.u32()?,
        })
    }

    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let out = self.payload.get(self.at..self.at + n)?;
        self.at += n;
        Some(out)
    }
}

fn set_root(roots: &mut Vec<Root>, slot: usize, root: Root) {
    if roots.len() <= slot {
        roots.resize(slot + 1, Root::None);
    }
    roots[slot] = root;
}

/// Replay one record back into the portable shadow ([`PortableState`]), in
/// the order records were appended. Only the host/Metal-independent values
/// restore here; coupled resources (`targets`/`depth`/`depth_state`) are
/// resolved on the host side at decode time (REPORT §3.9). Returns `None`
/// when the payload is malformed or the tag is not in the stage-A set.
pub(crate) fn decode_into(state: &mut PortableState, tag: u16, payload: &[u8]) -> Option<()> {
    let mut r = Reader::new(payload);
    match tag {
        tag::SET_PIPELINE => {
            state.pipeline = r.u64()? as usize;
        }
        tag::HEAPS => {
            let n = r.u32()? as usize;
            let mut heaps = [0usize; 2];
            for slot in heaps.iter_mut().take(n) {
                *slot = r.u64()? as usize;
            }
            state.heaps = heaps;
        }
        tag::TOPOLOGY => {
            state.topology = r.u32()?;
            state.topology_set = true;
        }
        tag::STENCIL_REF => {
            state.stencil = Some(r.u32()?);
        }
        tag::DEPTH_BOUNDS => {
            let min = r.f32()?;
            let max = r.f32()?;
            state.depth_bounds = Some([min, max]);
        }
        tag::BLEND_FACTOR => {
            let present = r.u32()?;
            state.blend = if present != 0 {
                Some([r.f32()?, r.f32()?, r.f32()?, r.f32()?])
            } else {
                None
            };
        }
        tag::VIEWPORTS => {
            let n = r.u32()? as usize;
            let mut v = Vec::with_capacity(n);
            for _ in 0..n {
                v.push(r.viewport()?);
            }
            state.viewports = v;
        }
        tag::SCISSORS => {
            let n = r.u32()? as usize;
            let mut v = Vec::with_capacity(n);
            for _ in 0..n {
                v.push(r.rect()?);
            }
            state.scissors = v;
        }
        tag::INDEX_BUFFER => {
            let present = r.u32()?;
            state.index = if present != 0 { r.index()? } else { IndexView::default() };
        }
        tag::VERTEX_BUFFERS => {
            let clear = r.u32()?;
            let start = r.u32()? as usize;
            let count = r.u32()? as usize;
            if clear != 0 {
                for slot in state.vertex.iter_mut().skip(start).take(count) {
                    *slot = VertexView::default();
                }
            } else {
                for i in 0..count {
                    if let Some(slot) = state.vertex.get_mut(start + i) {
                        *slot = r.vertex()?;
                    }
                }
            }
        }
        tag::COMPUTE_TABLE | tag::GRAPHICS_TABLE => {
            let slot = r.u32()? as usize;
            let handle = r.u64()?;
            let roots = if tag == tag::COMPUTE_TABLE {
                &mut state.compute
            } else {
                &mut state.graphics
            };
            set_root(roots, slot, Root::Table(handle));
        }
        tag::GRAPHICS_VIEW => {
            let slot = r.u32()? as usize;
            let address = r.u64()?;
            set_root(&mut state.graphics, slot, Root::View(address));
        }
        tag::GRAPHICS_CONSTANTS => {
            let slot = r.u32()? as usize;
            let offset = r.u32()? as usize;
            let count = r.u32()? as usize;
            let values = r.words(count)?;
            let roots = &mut state.graphics;
            if !matches!(roots.get(slot), Some(Root::Constants(_))) {
                set_root(roots, slot, Root::Constants(Vec::new()));
            }
            if let Root::Constants(c) = &mut roots[slot] {
                let end = offset + values.len();
                if c.len() < end {
                    c.resize(end, 0);
                }
                c[offset..end].copy_from_slice(&values);
            }
        }
        tag::TARGETS => {
            let count = r.u32()? as usize;
            let depth = r.u64()?;
            let mut handles = Vec::with_capacity(count);
            for _ in 0..count {
                handles.push(r.u64()?);
            }
            state.target_handles = handles;
            state.depth_handle = depth;
            state.targets_set = true;
        }
        _ => return None,
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn records_round_trip_in_order() {
        let mut area = RecordArea::new();

        let mut a = Writer::new();
        a.u32(20);
        area.push(tag::TOPOLOGY, a.as_slice());

        let mut b = Writer::new();
        b.u32(3);
        b.u64(0x1122_3344_5566_7788);
        b.f32(1.5);
        area.push(tag::GRAPHICS_TABLE, b.as_slice());

        let mut c = Writer::new();
        c.words(&[1, 2, 3]);
        area.push(tag::GRAPHICS_CONSTANTS, c.as_slice());

        let records: Vec<_> = area.records().collect();
        assert_eq!(records.len(), 3);

        let (t, p) = records[0];
        assert_eq!(t, tag::TOPOLOGY);
        assert_eq!(Reader::new(p).u32(), Some(20));

        let (t, p) = records[1];
        assert_eq!(t, tag::GRAPHICS_TABLE);
        let mut r = Reader::new(p);
        assert_eq!(r.u32(), Some(3));
        assert_eq!(r.u64(), Some(0x1122_3344_5566_7788));
        assert_eq!(r.f32(), Some(1.5));

        let (t, p) = records[2];
        assert_eq!(t, tag::GRAPHICS_CONSTANTS);
        assert_eq!(Reader::new(p).words(3), Some(vec![1u32, 2, 3]));

        assert!(!area.overflowed());
        assert_eq!(area.dropped(), 0);
    }

    #[test]
    fn reset_clears_cursor_and_overflow() {
        let mut area = RecordArea::new();
        let mut w = Writer::new();
        w.u64(9);
        area.push(tag::SET_PIPELINE, w.as_slice());
        area.reset();
        assert_eq!(area.records().count(), 0);
        assert!(!area.overflowed());
        assert_eq!(area.dropped(), 0);
    }

    #[test]
    fn overflow_drops_and_counts_without_partial_writes() {
        let mut area = RecordArea::new();
        let big = vec![0u8; CAPACITY - 4];
        // First record fills the buffer, header included; every later one is dropped.
        assert!(area.push(1, &big));
        assert!(!area.push(2, &[1, 2, 3]));
        assert!(area.overflowed());
        assert_eq!(area.dropped(), 1);
        // The first record is still intact and alone.
        assert_eq!(area.records().count(), 1);
    }

    #[test]
    fn writer_marks_full_without_heap_allocation() {
        let mut w = Writer::new();
        for i in 0..(WRITER_CAP / 4 + 2) {
            w.u32(i as u32);
        }
        assert!(w.is_full());
        let mut area = RecordArea::new();
        assert!(!area.push_writer(tag::SET_PIPELINE, &w));
        assert_eq!(area.records().count(), 0);
        assert!(area.overflowed());
        assert_eq!(area.dropped(), 1);
    }

    #[test]
    fn decode_restores_portable_shadow() {
        let mut area = RecordArea::new();
        let mut put = |tag: u16, w: Writer| {
            if !w.is_full() {
                area.push(tag, w.as_slice());
            }
        };

        let mut w = Writer::new();
        w.u64(0x1111);
        put(tag::SET_PIPELINE, w);

        let mut w = Writer::new();
        w.u32(4);
        put(tag::TOPOLOGY, w);

        let mut w = Writer::new();
        w.u32(7);
        put(tag::STENCIL_REF, w);

        let mut w = Writer::new();
        w.f32(0.1);
        w.f32(0.9);
        put(tag::DEPTH_BOUNDS, w);

        let mut w = Writer::new();
        w.u32(1);
        w.f32(1.0);
        w.f32(2.0);
        w.f32(3.0);
        w.f32(4.0);
        put(tag::BLEND_FACTOR, w);

        let mut w = Writer::new();
        w.u32(2);
        w.u64(0x22);
        w.u64(0x33);
        put(tag::HEAPS, w);

        let mut w = Writer::new();
        w.u32(2);
        w.u64(0xAB);
        put(tag::COMPUTE_TABLE, w);

        let mut w = Writer::new();
        w.u32(3);
        w.u64(0xCD);
        put(tag::GRAPHICS_VIEW, w);

        let mut w = Writer::new();
        w.u32(1);
        w.u32(0);
        w.u32(2);
        w.words(&[5, 6]);
        put(tag::GRAPHICS_CONSTANTS, w);

        let vp = Viewport {
            x: 1.0,
            y: 2.0,
            width: 3.0,
            height: 4.0,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        let mut w = Writer::new();
        w.u32(1);
        w.viewport(&vp);
        put(tag::VIEWPORTS, w);

        let rect = Rect {
            left: 0,
            top: 0,
            right: 8,
            bottom: 8,
        };
        let mut w = Writer::new();
        w.u32(1);
        w.rect(&rect);
        put(tag::SCISSORS, w);

        let iv = IndexView {
            address: 0x50,
            size: 16,
            format: 1,
        };
        let mut w = Writer::new();
        w.u32(1);
        w.index(&iv);
        put(tag::INDEX_BUFFER, w);

        let vv = VertexView {
            address: 0x60,
            size: 32,
            stride: 4,
        };
        let mut w = Writer::new();
        w.u32(0);
        w.u32(0);
        w.u32(1);
        w.vertex(&vv);
        put(tag::VERTEX_BUFFERS, w);

        let mut w = Writer::new();
        w.u32(2);
        w.u64(0x9);
        w.u64(0x1);
        w.u64(0x2);
        put(tag::TARGETS, w);

        let mut state = PortableState::default();
        for (tag, payload) in area.records() {
            assert!(decode_into(&mut state, tag, payload).is_some(), "tag {tag}");
        }

        assert_eq!(state.pipeline, 0x1111);
        assert_eq!(state.topology, 4);
        assert!(state.topology_set);
        assert_eq!(state.stencil, Some(7));
        assert_eq!(state.depth_bounds, Some([0.1, 0.9]));
        assert_eq!(state.blend, Some([1.0, 2.0, 3.0, 4.0]));
        assert_eq!(state.heaps, [0x22, 0x33]);
        assert!(matches!(state.compute.get(2), Some(Root::Table(0xAB))));
        assert!(matches!(state.graphics.get(3), Some(Root::View(0xCD))));
        assert!(matches!(
            state.graphics.get(1),
            Some(Root::Constants(c)) if c == &[5, 6]
        ));
        assert_eq!(state.viewports, vec![vp]);
        assert_eq!(state.scissors, vec![rect]);
        assert_eq!(state.index, iv);
        assert_eq!(state.vertex[0], vv);
        assert_eq!(state.target_handles, vec![0x1, 0x2]);
        assert_eq!(state.depth_handle, 0x9);
        assert!(state.targets_set);
    }
}
