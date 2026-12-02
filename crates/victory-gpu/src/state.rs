//! Portable draw-state data (N5a slice): plain `repr(C)`/Rust values with no
//! Windows D3D12 or Metal dependency. The host-list / Metal-facing state lives
//! in [`crate::draw`]; this module holds only the by-value records the title
//! sets and the decoder can replay without a host GPU.

/// Set root slot `slot` to `root`, growing the root vector with `None`.
/// Pure write over the roots vector: no host list, Metal or Windows type.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn set_root(roots: &mut Vec<Root>, slot: u32, root: Root) {
    let slot = slot as usize;
    if roots.len() <= slot {
        roots.resize(slot + 1, Root::None);
    }
    roots[slot] = root;
}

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
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct VertexView {
    pub(crate) address: u64,
    pub(crate) size: u32,
    pub(crate) stride: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct IndexView {
    pub(crate) address: u64,
    pub(crate) size: u32,
    pub(crate) format: u32,
}

/// A viewport, in the same field order and width as the D3D12 one:
/// `x, y, width, height, min_depth, max_depth`, six `f32`. Plain copy, no
/// Windows type; the boundary converts to `D3D12_VIEWPORT` on the host list.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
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
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct Rect {
    pub(crate) left: i32,
    pub(crate) top: i32,
    pub(crate) right: i32,
    pub(crate) bottom: i32,
}

/// The draw state that depends on neither the host list/HostPipeline nor Metal:
/// plain values the title sets and the next draw reads back. Kept so the
/// recording-side shadow can live in the portable layer; the host/Metal-coupled
/// parts stay in `crate::draw::State`.
#[derive(Debug, Clone, Default)]
pub(crate) struct PortableState {
    pub(crate) pipeline: usize,
    /// View heap, sampler heap.
    pub(crate) heaps: [usize; 2],
    pub(crate) graphics: Vec<Root>,
    pub(crate) compute: Vec<Root>,
    pub(crate) vertex: [VertexView; 32],
    pub(crate) index: IndexView,
    /// The title's primitive topology.
    pub(crate) topology: u32,
    /// Whether a topology was set (for the continued-list replay).
    pub(crate) topology_set: bool,
    pub(crate) target_handles: Vec<u64>,
    pub(crate) depth_handle: u64,
    pub(crate) targets_set: bool,
    pub(crate) viewports: Vec<Viewport>,
    pub(crate) scissors: Vec<Rect>,
    pub(crate) blend: Option<[f32; 4]>,
    pub(crate) stencil: Option<u32>,
    pub(crate) depth_bounds: Option<[f32; 2]>,
    /// Tables made afresh in this list: (table, slot count, contents) → first
    /// dynamic slot.
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) fresh_tables: std::collections::HashMap<(u64, u32, u64), u32>,
    /// The dynamic slots the list holds: title heap, first, count; given back
    /// when the list has run, is reset or released.
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) dynamic: Vec<(usize, u32, u32)>,
    /// The list ran and its dynamic slots were given back.
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) tables_gone: bool,
}

/// The key of a draw's binding for the alone-textures pass: its pipeline,
/// kind, descriptor tables and the handles selected by root-indexed views.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn alone_binding_key(pipeline: usize, compute: bool, roots: &[Root], indexed: &[u64]) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::hash::DefaultHasher::new();
    (pipeline, compute).hash(&mut h);
    for (slot, root) in roots.iter().enumerate() {
        if let Root::Table(table) = root {
            (slot, *table).hash(&mut h);
        }
    }
    indexed.hash(&mut h);
    h.finish()
}

/// The title descriptor selected by a root-indexed view, as in Metal prep.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn indexed_view_handle(roots: &[Root], index: &victory_shader::resource::RootIndexedView) -> Option<u64> {
    let Root::Table(table) = roots.get(usize::from(index.table_slot))? else { return None };
    let c = match roots.get(usize::from(index.constant_slot)) {
        Some(Root::Constants(values)) => values.get(index.constant_dword as usize).copied().unwrap_or(0),
        _ => 0,
    };
    let offset = index.byte_offset.wrapping_add(c.checked_shl(u32::from(index.shift))?) / 32;
    table.checked_add(u64::from(offset) * 32)
}

#[cfg(test)]
mod indexed_view_tests {
    use super::{Root, alone_binding_key, indexed_view_handle};
    use victory_shader::resource::RootIndexedView;

    #[test]
    fn changing_a_root_index_changes_the_selected_texture_and_binding() {
        let index = RootIndexedView { table_slot: 0, constant_slot: 1, constant_dword: 0, byte_offset: 32, shift: 5 };
        let mut roots = vec![Root::Table(0x1000), Root::Constants(vec![1])];
        let first = indexed_view_handle(&roots, &index).unwrap();
        assert_eq!(first, 0x1040);
        let key = alone_binding_key(7, false, &roots, &[first]);
        roots[1] = Root::Constants(vec![2]);
        let second = indexed_view_handle(&roots, &index).unwrap();
        assert_eq!(second, 0x1060);
        assert_ne!(key, alone_binding_key(7, false, &roots, &[second]));
        roots[0] = Root::None;
        assert_eq!(indexed_view_handle(&roots, &index), None);
    }
}
