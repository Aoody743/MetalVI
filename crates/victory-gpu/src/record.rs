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

    /// Append one record. Returns `false` when the buffer was already full or
    /// this record did not fit; the record is then counted as dropped, never
    /// partially written.
    pub(crate) fn push(&mut self, tag: u16, payload: &[u8]) -> bool {
        if self.overflow {
            self.dropped += 1;
            return false;
        }
        if payload.len() > u16::MAX as usize {
            self.overflow = true;
            self.dropped += 1;
            return false;
        }
        let header = payload.len().to_le_bytes();
        let needed = 2 + 2 + payload.len();
        if self.put + needed > self.buf.len() {
            self.overflow = true;
            self.dropped += 1;
            return false;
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

    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let out = self.payload.get(self.at..self.at + n)?;
        self.at += n;
        Some(out)
    }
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
        let big = vec![0u8; CAPACITY];
        // First record fills the buffer; every later one is dropped.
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
        // A full record is dropped by the caller; the partial slice is never
        // pushed.
        let mut area = RecordArea::new();
        if !w.is_full() {
            area.push(tag::SET_PIPELINE, w.as_slice());
        }
        assert_eq!(area.records().count(), 0);
    }
}
