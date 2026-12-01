//! Portable descriptor-heap core (N5a slice): heap description words,
//! per-kind descriptor step sizes and the plain heap kind constants.
//!
//! No Windows D3D12, Metal, host list or host heap dependency; the host
//! mirroring and registry machinery stays in [`crate::descriptor`].

/// Heap description: kind, count, flags, nodes. Four `u32`, `repr(C)`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapDesc {
    pub(crate) kind: u32,
    pub(crate) count: u32,
    pub(crate) flags: u32,
    pub(crate) nodes: u32,
}

/// Newer titles pass the description followed by memory of their own for
/// the descriptors: an address and its size in bytes, or a null address to
/// have the heap allocate.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct Placement {
    pub(crate) address: u64,
    pub(crate) size: u64,
}

pub(crate) const VIEWS_KIND: u32 = 0;
pub(crate) const SAMPLERS: u32 = 1;
pub(crate) const SHADER_VISIBLE: u32 = 1;

/// Bytes per descriptor, by heap type (views, samplers, render targets, depth).
pub(crate) fn increment(kind: u32) -> Option<u32> {
    [32, 16, 128, 128].get(kind as usize).copied()
}
