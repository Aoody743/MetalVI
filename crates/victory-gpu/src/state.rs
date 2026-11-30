//! Portable draw-state data (N5a slice): plain `repr(C)`/Rust values with no
//! Windows D3D12 or Metal dependency. The host-list / Metal-facing state lives
//! in [`crate::draw`]; this module holds only the by-value records the title
//! sets and the decoder can replay without a host GPU.

/// A root argument as the title set it.
#[derive(Debug, Clone, Default)]
pub(crate) enum Root {
    #[default]
    None,
    /// A descriptor table's first descriptor (an address in a heap).
    Table(u64),
    Constants(Vec<u32>),
    /// A root view's GPU address.
    View(u64),
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct VertexView {
    pub(crate) address: u64,
    pub(crate) size: u32,
    pub(crate) stride: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct IndexView {
    pub(crate) address: u64,
    pub(crate) size: u32,
    pub(crate) format: u32,
}
