//! Pages a GPU read has to see current.
//!
//! A mark is one 4 KiB page. Marking a range that is already marked does
//! not add it again. A heap index loaded from title memory marks the dword
//! that held the index and, when that index names bytes, those bytes too.

use std::collections::BTreeSet;

const PAGE: u64 = 4096;

/// The pages marked so far, in address order.
#[derive(Debug, Default)]
pub(crate) struct ReadMarks {
    pages: BTreeSet<u64>,
}

impl ReadMarks {
    /// Marks every page `[address, address + bytes)` touches.
    /// `false` when every one of those pages was already marked, or when
    /// `bytes` is 0.
    pub(crate) fn mark(&mut self, address: u64, bytes: u64) -> bool {
        if bytes == 0 {
            return false;
        }
        let last = address.saturating_add(bytes - 1);
        let mut fresh = false;
        let mut page = address & !(PAGE - 1);
        let end = last & !(PAGE - 1);
        loop {
            fresh |= self.pages.insert(page);
            if page == end || page > u64::MAX - PAGE {
                break;
            }
            page += PAGE;
        }
        fresh
    }

    /// The index dword at `index_at` was read from title memory. `resolved`
    /// is the bytes that index names, when it names any.
    pub(crate) fn mark_heap_index(
        &mut self,
        index_at: u64,
        resolved: Option<(u64, u64)>,
    ) -> bool {
        let mut fresh = self.mark(index_at, 4);
        if let Some((address, bytes)) = resolved {
            fresh |= self.mark(address, bytes);
        }
        fresh
    }

    pub(crate) fn contains(&self, address: u64) -> bool {
        self.pages.contains(&(address & !(PAGE - 1)))
    }

    pub(crate) fn len(&self) -> usize {
        self.pages.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_range_marks_each_page_once() {
        let mut marks = ReadMarks::default();
        assert!(marks.mark(100, 5000));
        assert!(marks.contains(0));
        assert!(marks.contains(4096));
        assert!(!marks.contains(8192));
        assert_eq!(marks.len(), 2);
        assert!(!marks.mark(200, 10), "the same pages again add nothing");
        assert_eq!(marks.len(), 2);
    }

    #[test]
    fn an_empty_range_marks_nothing() {
        let mut marks = ReadMarks::default();
        assert!(!marks.mark(4096, 0));
        assert_eq!(marks.len(), 0);
    }

    #[test]
    fn a_heap_index_marks_its_dword_and_the_bytes_it_names() {
        let mut marks = ReadMarks::default();
        let element = 3 << 20;
        assert!(marks.mark_heap_index(100, Some((element, 256))));
        assert!(marks.contains(100));
        assert!(marks.contains(element));
        assert!(!marks.mark_heap_index(100, Some((element, 64))));
        assert_eq!(marks.len(), 2);
    }

    #[test]
    fn a_heap_index_with_no_target_still_marks_the_index_word() {
        let mut marks = ReadMarks::default();
        assert!(marks.mark_heap_index(8192, None));
        assert!(marks.contains(8192));
        assert_eq!(marks.len(), 1);
        assert!(!marks.mark_heap_index(8192 + 100, None));
    }
}
