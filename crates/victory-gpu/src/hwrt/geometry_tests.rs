use super::*;

fn positions() -> Vec<[f32; 3]> {
    vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0], [4.0, 4.0, 4.0], [5.0, 6.0, 7.0]]
}

#[test]
fn a_triangle_takes_the_positions_its_indices_name() {
    let geometry = Geometry { positions: positions(), indices: Some(vec![0, 1, 2, 5, 3, 4]), transform: None };
    assert_eq!(geometry.corners(1), Some([[5.0, 6.0, 7.0], [0.0, 0.0, 3.0], [4.0, 4.0, 4.0]]));
}

#[test]
fn without_indices_every_three_positions_are_a_triangle() {
    let geometry = Geometry { positions: positions(), indices: None, transform: None };
    assert_eq!(geometry.corners(1), Some([[0.0, 0.0, 3.0], [4.0, 4.0, 4.0], [5.0, 6.0, 7.0]]));
}

#[test]
fn a_triangle_or_a_vertex_the_geometry_lacks_is_none() {
    let geometry = Geometry { positions: positions(), indices: Some(vec![0, 1, 2, 0, 1, 6]), transform: None };
    assert_eq!(geometry.corners(1), None);
    assert_eq!(geometry.corners(2), None);
    assert_eq!(geometry.corners(u32::MAX), None);
    assert_eq!(corners(&[geometry], 1, 0), None);
}

#[test]
fn a_transform_is_given_beside_corners_that_stay_as_the_buffers_hold_them() {
    // Twice x plus one, y and z exchanged, z moved by ten.
    let transform = [2.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 10.0];
    let geometry = Geometry { positions: positions(), indices: None, transform: Some(transform) };
    assert_eq!(geometry.corners(1), Some([[0.0, 0.0, 3.0], [4.0, 4.0, 4.0], [5.0, 6.0, 7.0]]));
    assert_eq!(super::transform(&[geometry], 0), Some(transform));
}

#[test]
fn the_geometry_index_selects_the_geometry() {
    let first = Geometry { positions: positions(), indices: None, transform: None };
    let second = Geometry { positions: positions(), indices: Some(vec![3, 4, 5]), transform: None };
    assert_eq!(corners(&[first, second], 1, 0), Some([[0.0, 0.0, 3.0], [4.0, 4.0, 4.0], [5.0, 6.0, 7.0]]));
}

#[test]
fn indices_of_both_widths_are_little_endian() {
    assert_eq!(indices_from(&[1, 0, 0xff, 0xff, 2], 2), [1, 0xffff]);
    assert_eq!(indices_from(&[1, 0, 0, 0, 0x78, 0x56, 0x34, 0x12], 4), [1, 0x1234_5678]);
}

#[test]
fn positions_are_read_at_their_stride() {
    let mut bytes = Vec::new();
    for vertex in 0..3u32 {
        for axis in 0..3u32 {
            bytes.extend(((10 * vertex + axis) as f32).to_le_bytes());
        }
        bytes.extend([0xee; 8]);
    }
    assert_eq!(positions_from(&bytes, 20, 3), Some(vec![[0.0, 1.0, 2.0], [10.0, 11.0, 12.0], [20.0, 21.0, 22.0]]));
    // The last record need only hold its position.
    assert_eq!(positions_from(&bytes[..52], 20, 3).map(|positions| positions.len()), Some(3));
    assert_eq!(positions_from(&bytes[..51], 20, 3), None);
}

#[test]
fn a_transform_needs_its_twelve_floats() {
    let bytes: Vec<u8> = (0..12u32).flat_map(|value| (value as f32).to_le_bytes()).collect();
    assert_eq!(transform_from(&bytes).map(|transform| transform[11]), Some(11.0));
    assert_eq!(transform_from(&bytes[..47]), None);
}

fn described(index: (u32, u64, u32), vertex: (u32, u64, u64, u32), transform: u64) -> Triangles {
    Triangles {
        transform,
        index_format: index.0,
        vertex_format: vertex.0,
        index_count: index.2,
        vertex_count: vertex.3,
        index_buffer: index.1,
        vertex_buffer: vertex.1,
        stride: vertex.2,
    }
}

/// A description's 56 bytes, as a title lays them out.
fn bytes_of(t: &Triangles) -> [u8; DESCRIPTION] {
    let mut d = [0u8; DESCRIPTION];
    d[8..16].copy_from_slice(&t.transform.to_le_bytes());
    d[16..20].copy_from_slice(&t.index_format.to_le_bytes());
    d[20..24].copy_from_slice(&t.vertex_format.to_le_bytes());
    d[24..28].copy_from_slice(&t.index_count.to_le_bytes());
    d[28..32].copy_from_slice(&t.vertex_count.to_le_bytes());
    d[32..40].copy_from_slice(&t.index_buffer.to_le_bytes());
    d[40..48].copy_from_slice(&t.vertex_buffer.to_le_bytes());
    d[48..56].copy_from_slice(&t.stride.to_le_bytes());
    d
}

#[test]
fn a_description_is_read_from_its_bytes_in_either_layout() {
    let positions: Vec<f32> = (0..9).map(|value| value as f32).collect();
    let t = described((UNKNOWN, 0, 0), (R32G32B32_FLOAT, positions.as_ptr() as u64, 12, 3), 0);
    let d = bytes_of(&t);
    assert_eq!(Triangles::of(&d), Some(t));
    let mut other = d;
    other[0] = 1; // procedural boxes
    assert_eq!(Triangles::of(&other), None);
    let array = read(1, 0, d.as_ptr() as u64).unwrap();
    let pointers = [d.as_ptr() as u64];
    let by_pointer = read(1, 1, pointers.as_ptr() as u64).unwrap();
    assert_eq!(array, by_pointer);
    assert_eq!(array[0].corners(0), Some([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0]]));
    assert_eq!(read(1, 0, other.as_ptr() as u64).err(), Some("a geometry that is not triangles"));
    assert!(read(0, 0, d.as_ptr() as u64).is_err());
}

#[test]
#[cfg_attr(miri, ignore = "calls ReadProcessMemory, which Miri cannot emulate")]
fn a_geometry_is_read_through_the_addresses_its_description_gives() {
    let positions: Vec<f32> = (0..12).map(|value| value as f32).collect();
    let indices = [3u32, 0, 2];
    let transform = [1.0f32, 0.0, 0.0, 100.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let description = described(
        (R32_UINT, indices.as_ptr() as u64, 3),
        // The title's count is not what bounds the read: the largest index is.
        (R32G32B32_FLOAT, positions.as_ptr() as u64, 12, 1),
        transform.as_ptr() as u64,
    );
    let geometry = triangles_of(&description).unwrap();
    assert_eq!(geometry.corners(0), Some([[9.0, 10.0, 11.0], [0.0, 1.0, 2.0], [6.0, 7.0, 8.0]]));
    assert_eq!(geometry.transform, Some(transform));
}

#[test]
#[cfg_attr(miri, ignore = "calls ReadProcessMemory, which Miri cannot emulate")]
fn packed_positions_are_read_with_the_header_before_them() {
    // Origin 1, 2, 3; axis order 2 (as stored); scale 0.5 each; one record of 2, 4, 6.
    let mut bytes = Vec::new();
    for value in [1.0f32, 2.0, 3.0] {
        bytes.extend(value.to_le_bytes());
    }
    bytes.extend(2u32.to_le_bytes());
    for _ in 0..3 {
        bytes.extend(0.5f32.to_le_bytes());
    }
    bytes.extend(0u32.to_le_bytes());
    let (a, b, c) = (2u32, 4u32, 6u32);
    bytes.extend((a << 8 | (b & 0xff)).to_le_bytes());
    bytes.extend((c << 16 | b >> 8).to_le_bytes());
    let description =
        described((UNKNOWN, 0, 0), (R32G32_FLOAT, bytes.as_ptr() as u64 + 32, 0x8008, 1), 0);
    let geometry = triangles_of(&description).unwrap();
    assert_eq!(geometry.positions, [[2.0, 4.0, 6.0]]);
}

#[test]
#[cfg_attr(miri, ignore = "calls ReadProcessMemory, which Miri cannot emulate")]
fn a_geometry_that_cannot_be_read_says_why() {
    let positions = [0f32; 9];
    let unread =
        described((R16_UINT, 8, 3), (R32G32B32_FLOAT, positions.as_ptr() as u64, 12, 3), 0);
    assert_eq!(triangles_of(&unread).err(), Some("indices that cannot be read"));
    let format =
        described((UNKNOWN, 0, 0), (10, positions.as_ptr() as u64, 8, 3), 0);
    assert_eq!(triangles_of(&format).err(), Some("a vertex format that is not read"));
}
