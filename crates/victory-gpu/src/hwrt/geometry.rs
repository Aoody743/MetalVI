//! The triangles a bottom-level build names, read on the CPU.
//!
//! A packed console structure holds no positions: expanding it
//! ([`super::packed::unpack`]) takes triangle `p` of geometry `g`, counted
//! as the build's descriptions and each geometry's indices list them. This
//! reads those triangles from title memory the way the console's builder
//! does: indices of either standard width or in the meshlet coding
//! ([`super::meshlet`]), positions as three floats or as packed records
//! ([`super::positions`]), and the geometry's 3x4 transform when it names one.
//
// Adapted from brcly/TuxBox (Apache-2.0), pull request 596 at d78a98c4
// (`runtime/d3d12/src/commands/build_raytracing/title_geometry.rs`), for
// VIctory (GPL-3.0-or-later). Changes: a geometry description is read from
// its 56 bytes (as `rehydrate.rs` reads them) instead of the D3D12 structure,
// and title memory is read through `host::read_into`.

use super::packed::Triangle;
use super::{meshlet, positions};

/// Larger buffers are refused rather than read.
const LIMIT: usize = 64 << 20;

/// A geometry description's bytes (`D3D12_RAYTRACING_GEOMETRY_DESC`).
pub(crate) const DESCRIPTION: usize = 56;

// DXGI formats a description names.
const UNKNOWN: u32 = 0;
const R32G32B32A32_FLOAT: u32 = 2;
const R32G32B32_FLOAT: u32 = 6;
const R32G32_FLOAT: u32 = 16;
const R32_UINT: u32 = 42;
const R16_UINT: u32 = 57;

/// Reads title memory at `address` into `out`; false if a page of it is not
/// readable. In tests off Windows (none run there today) plain memory.
pub(crate) fn title_into(address: u64, out: &mut [u8]) -> bool {
    if address < 0x1_0000 {
        return false;
    }
    #[cfg(windows)]
    {
        crate::host::read_into(address as *const u8, out)
    }
    #[cfg(not(windows))]
    {
        // SAFETY: tests alone get here, with addresses of their own buffers.
        unsafe { std::ptr::copy_nonoverlapping(address as *const u8, out.as_mut_ptr(), out.len()) };
        true
    }
}

/// One geometry of a build.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Geometry {
    pub(crate) positions: Vec<[f32; 3]>,
    /// None when every three positions are a triangle.
    pub(crate) indices: Option<Vec<u32>>,
    /// Three rows of four, applied to each position.
    pub(crate) transform: Option<[f32; 12]>,
}

impl Geometry {
    /// The corners of triangle `primitive` in index order, as the buffers
    /// hold them: before the transform.
    pub(crate) fn corners(&self, primitive: u32) -> Option<Triangle> {
        let first = (primitive as usize).checked_mul(3)?;
        let mut corners = [[0f32; 3]; 3];
        for (corner, out) in corners.iter_mut().enumerate() {
            let vertex = match &self.indices {
                Some(indices) => *indices.get(first + corner)? as usize,
                None => first + corner,
            };
            *out = *self.positions.get(vertex)?;
        }
        Some(corners)
    }
}

/// Triangle `primitive` of geometry `index`, before that geometry's
/// transform: what [`super::packed::unpack`] takes, with [`transform`].
pub(crate) fn corners(geometry: &[Geometry], index: u32, primitive: u32) -> Option<Triangle> {
    geometry.get(index as usize)?.corners(primitive)
}

/// The transform geometry `index` names, if it names one.
pub(crate) fn transform(geometry: &[Geometry], index: u32) -> Option<[f32; 12]> {
    geometry.get(index as usize)?.transform
}

/// Little-endian indices of `width` bytes.
pub(crate) fn indices_from(bytes: &[u8], width: usize) -> Vec<u32> {
    bytes
        .chunks_exact(width)
        .map(|index| index.iter().rev().fold(0u32, |value, byte| value << 8 | u32::from(*byte)))
        .collect()
}

/// `count` positions of three floats, `stride` bytes apart.
pub(crate) fn positions_from(bytes: &[u8], stride: usize, count: usize) -> Option<Vec<[f32; 3]>> {
    (0..count)
        .map(|vertex| {
            let record = bytes.get(vertex.checked_mul(stride)?..)?.get(..12)?;
            Some(core::array::from_fn(|axis| f32::from_le_bytes(core::array::from_fn(|byte| record[4 * axis + byte]))))
        })
        .collect()
}

/// A transform's twelve floats.
pub(crate) fn transform_from(bytes: &[u8]) -> Option<[f32; 12]> {
    let bytes = bytes.get(..48)?;
    Some(core::array::from_fn(|at| f32::from_le_bytes(core::array::from_fn(|byte| bytes[4 * at + byte]))))
}

/// `bytes` of title memory at `address`, as its CPU sees them now.
pub(crate) fn title(address: u64, bytes: usize) -> Option<Vec<u8>> {
    if address == 0 || bytes > LIMIT {
        return None;
    }
    let mut out = vec![0u8; bytes];
    (bytes == 0 || title_into(address, &mut out)).then_some(out)
}

/// The console structure at `address`, whole: its header gives its size.
/// None when it cannot be read or is larger than a buffer is read for.
pub(crate) fn structure_at(address: u64) -> Option<Vec<u8>> {
    let header = title(address, 64)?;
    let nodes = u32::from_le_bytes(header[4..8].try_into().ok()?) as usize;
    title(address, nodes.checked_add(1)?.checked_mul(64)?)
}

/// What a triangle geometry's description names.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Triangles {
    pub(crate) transform: u64,
    pub(crate) index_format: u32,
    pub(crate) vertex_format: u32,
    pub(crate) index_count: u32,
    pub(crate) vertex_count: u32,
    pub(crate) index_buffer: u64,
    pub(crate) vertex_buffer: u64,
    pub(crate) stride: u64,
}

impl Triangles {
    /// From a description's 56 bytes; None for a geometry that is not
    /// triangles (its type word is not 0).
    pub(crate) fn of(description: &[u8]) -> Option<Triangles> {
        let d = description.get(..DESCRIPTION)?;
        let u32_at = |at: usize| u32::from_le_bytes(d[at..at + 4].try_into().expect("4"));
        let u64_at = |at: usize| u64::from_le_bytes(d[at..at + 8].try_into().expect("8"));
        (u32_at(0) == 0).then(|| Triangles {
            transform: u64_at(8),
            index_format: u32_at(16),
            vertex_format: u32_at(20),
            index_count: u32_at(24),
            vertex_count: u32_at(28),
            index_buffer: u64_at(32),
            vertex_buffer: u64_at(40),
            stride: u64_at(48),
        })
    }
}

/// One geometry's triangles.
pub(crate) fn triangles_of(triangles: &Triangles) -> Result<Geometry, &'static str> {
    let width = match triangles.index_format {
        R16_UINT => 2,
        R32_UINT => 4,
        _ => 0,
    };
    let indices = if triangles.index_format == UNKNOWN {
        None
    } else if triangles.index_format == meshlet::FORMAT {
        let indices =
            meshlet::at(triangles.index_buffer, triangles.index_count).ok_or("meshlet indices that do not decode")?;
        Some(indices)
    } else if width != 0 {
        let bytes = (triangles.index_count as usize).checked_mul(width).ok_or("too many indices")?;
        let bytes = title(triangles.index_buffer, bytes).ok_or("indices that cannot be read")?;
        Some(indices_from(&bytes, width))
    } else {
        return Err("an index format that is not read");
    };
    // The console's builder reads whichever vertex an index names, whatever
    // the title's count says.
    let vertices = match &indices {
        Some(indices) => indices.iter().max().map_or(0, |last| last.saturating_add(1)),
        None => triangles.vertex_count,
    };
    let start = triangles.vertex_buffer;
    let positions = if vertices == 0 {
        Vec::new()
    } else if triangles.vertex_format == R32G32_FLOAT {
        let stride = positions::stride(triangles.stride);
        positions::at(start, vertices, stride).ok_or("packed positions that do not decode")?
    } else if matches!(triangles.vertex_format, R32G32B32_FLOAT | R32G32B32A32_FLOAT) {
        let stride =
            usize::try_from(triangles.stride).ok().filter(|stride| *stride >= 12).ok_or("a vertex stride below a position")?;
        let span = (vertices as usize - 1)
            .checked_mul(stride)
            .and_then(|span| span.checked_add(12))
            .ok_or("too many vertices")?;
        let bytes = title(start, span).ok_or("positions that cannot be read")?;
        positions_from(&bytes, stride, vertices as usize).ok_or("positions that cannot be read")?
    } else {
        return Err("a vertex format that is not read");
    };
    let transform = match triangles.transform {
        0 => None,
        address => {
            Some(title(address, 48).as_deref().and_then(transform_from).ok_or("a transform that cannot be read")?)
        }
    };
    Ok(Geometry { positions, indices, transform })
}

/// Every geometry of a bottom-level build, as title memory holds it now:
/// `count` descriptions at `at`, an array of them (`layout` 0) or of
/// pointers to them.
pub(crate) fn read(count: u32, layout: u32, at: u64) -> Result<Vec<Geometry>, &'static str> {
    if count == 0 || count > 4096 {
        return Err("a count of geometries that is not read");
    }
    let count = count as usize;
    let descriptions: Vec<u8> = if layout == 0 {
        title(at, DESCRIPTION * count).ok_or("geometry descriptions that cannot be read")?
    } else {
        let pointers = title(at, 8 * count).ok_or("geometry descriptions that cannot be read")?;
        let mut all = Vec::with_capacity(DESCRIPTION * count);
        for pointer in pointers.chunks_exact(8) {
            let at = u64::from_le_bytes(pointer.try_into().expect("8"));
            all.extend(title(at, DESCRIPTION).ok_or("a missing geometry description")?);
        }
        all
    };
    descriptions
        .chunks_exact(DESCRIPTION)
        .map(|d| triangles_of(&Triangles::of(d).ok_or("a geometry that is not triangles")?))
        .collect()
}

#[cfg(test)]
#[path = "geometry_tests.rs"]
mod tests;
