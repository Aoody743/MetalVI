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

/// A viewport, in the same field order and width as the D3D12 one:
/// `x, y, width, height, min_depth, max_depth`, six `f32`. Plain copy, no
/// Windows type; the boundary converts to `D3D12_VIEWPORT` on the host list.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Viewport {
    pub(crate) x: f32,
    pub(crate) y: f32,
    pub(crate) width: f32,
    pub(crate) height: f32,
    pub(crate) min_depth: f32,
    pub(crate) max_depth: f32,
}

/// A scissor rectangle: `left, top, right, bottom`, four `i32`, same layout
/// as the D3D12 `RECT`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Rect {
    pub(crate) left: i32,
    pub(crate) top: i32,
    pub(crate) right: i32,
    pub(crate) bottom: i32,
}

/// The key of a draw's binding for the alone-textures pass: its pipeline,
/// kind and every descriptor table root (slot and handle); the tables'
/// handles are absolute, so the heaps need no part of their own. Pure hashing
/// over [`Root`] values, no host list, Metal or Windows dependency.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn alone_binding_key(pipeline: usize, compute: bool, roots: &[Root]) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::hash::DefaultHasher::new();
    (pipeline, compute).hash(&mut h);
    for (slot, root) in roots.iter().enumerate() {
        if let Root::Table(table) = root {
            (slot, *table).hash(&mut h);
        }
    }
    h.finish()
}
