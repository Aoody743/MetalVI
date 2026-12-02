//! Offline decoder for standard, little-endian 64-bit DirectX Raytracing
//! build records, as specified by `D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC`
//! and `D3D12_RAYTRACING_INSTANCE_DESC`.
//!
//! The Xbox builder's extended and batched entry points still need a captured
//! layout. This decoder treats every address as data and reads only its input
//! slice.

pub(crate) const STANDARD_DXR_BUILD_DESC_BYTES: usize = 48;
pub(crate) const STANDARD_DXR_INSTANCE_DESC_BYTES: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StandardDxrDecodeError {
    InvalidSize { expected: usize, actual: usize },
    UnsupportedStructureType(u32),
    UnsupportedDescriptorLayout(u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StandardDxrLayout {
    Array,
    ArrayOfPointers,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StandardDxrDescriptors {
    TopLevelInstances(u64),
    BottomLevelGeometries(u64),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StandardDxrBuildDesc {
    pub(crate) destination: u64,
    pub(crate) flags: u32,
    pub(crate) descriptor_count: u32,
    pub(crate) layout: StandardDxrLayout,
    pub(crate) descriptors: StandardDxrDescriptors,
    pub(crate) source: u64,
    pub(crate) scratch: u64,
}

impl StandardDxrBuildDesc {
    pub(crate) fn parse(bytes: &[u8]) -> Result<Self, StandardDxrDecodeError> {
        let record = record::<STANDARD_DXR_BUILD_DESC_BYTES>(bytes)?;
        let address = le_u64(record, 24);
        let descriptors = match le_u32(record, 8) {
            0 => StandardDxrDescriptors::TopLevelInstances(address),
            1 => StandardDxrDescriptors::BottomLevelGeometries(address),
            kind => return Err(StandardDxrDecodeError::UnsupportedStructureType(kind)),
        };
        let layout = match le_u32(record, 20) {
            0 => StandardDxrLayout::Array,
            1 => StandardDxrLayout::ArrayOfPointers,
            layout => return Err(StandardDxrDecodeError::UnsupportedDescriptorLayout(layout)),
        };
        Ok(Self {
            destination: le_u64(record, 0),
            flags: le_u32(record, 12),
            descriptor_count: le_u32(record, 16),
            layout,
            descriptors,
            source: le_u64(record, 32),
            scratch: le_u64(record, 40),
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct StandardDxrInstanceDesc {
    /// Object-to-world affine transform in row-major order.
    pub(crate) transform: [[f32; 4]; 3],
    pub(crate) instance_id: u32,
    pub(crate) mask: u8,
    pub(crate) hit_group_contribution: u32,
    pub(crate) flags: u8,
    pub(crate) blas_address: u64,
}

impl StandardDxrInstanceDesc {
    pub(crate) fn parse(bytes: &[u8]) -> Result<Self, StandardDxrDecodeError> {
        const LOW_24: u32 = 0x00ff_ffff;
        let record = record::<STANDARD_DXR_INSTANCE_DESC_BYTES>(bytes)?;
        let id_and_mask = le_u32(record, 48);
        let hit_group_and_flags = le_u32(record, 52);
        Ok(Self {
            transform: std::array::from_fn(|row| {
                std::array::from_fn(|col| f32::from_bits(le_u32(record, (row * 4 + col) * 4)))
            }),
            instance_id: id_and_mask & LOW_24,
            mask: (id_and_mask >> 24) as u8,
            hit_group_contribution: hit_group_and_flags & LOW_24,
            flags: (hit_group_and_flags >> 24) as u8,
            blas_address: le_u64(record, 56),
        })
    }
}

fn record<const N: usize>(bytes: &[u8]) -> Result<&[u8; N], StandardDxrDecodeError> {
    bytes
        .try_into()
        .map_err(|_| StandardDxrDecodeError::InvalidSize {
            expected: N,
            actual: bytes.len(),
        })
}

fn le_u32(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}

fn le_u64(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_decodes_tlas_and_blas_without_narrowing_addresses() {
        let mut bytes = [0u8; STANDARD_DXR_BUILD_DESC_BYTES];
        let destination = 0x0000_4321_0100_0200u64;
        let inputs = 0x0000_1234_7654_2000u64;
        let source = 0x0000_5678_0000_0100u64;
        let scratch = 0x0000_abcd_0000_0200u64;
        bytes[0..8].copy_from_slice(&destination.to_le_bytes());
        bytes[12..16].copy_from_slice(&0x8000_0021u32.to_le_bytes());
        bytes[16..20].copy_from_slice(&123u32.to_le_bytes());
        bytes[24..32].copy_from_slice(&inputs.to_le_bytes());
        bytes[32..40].copy_from_slice(&source.to_le_bytes());
        bytes[40..48].copy_from_slice(&scratch.to_le_bytes());
        assert_eq!(
            StandardDxrBuildDesc::parse(&bytes),
            Ok(StandardDxrBuildDesc {
                destination,
                flags: 0x8000_0021,
                descriptor_count: 123,
                layout: StandardDxrLayout::Array,
                descriptors: StandardDxrDescriptors::TopLevelInstances(inputs),
                source,
                scratch,
            })
        );
        bytes[8..12].copy_from_slice(&1u32.to_le_bytes());
        bytes[20..24].copy_from_slice(&1u32.to_le_bytes());
        let build = StandardDxrBuildDesc::parse(&bytes).unwrap();
        assert_eq!(build.layout, StandardDxrLayout::ArrayOfPointers);
        assert_eq!(
            build.descriptors,
            StandardDxrDescriptors::BottomLevelGeometries(inputs)
        );
    }

    #[test]
    fn instance_decodes_row_major_transform_and_packed_id_lanes() {
        let transform = [
            [0.0f32, -2.0, 0.0, 10.5],
            [1.5, 0.0, 0.0, -20.0],
            [0.0, 0.0, 0.5, 3.0],
        ];
        let mut bytes = [0u8; STANDARD_DXR_INSTANCE_DESC_BYTES];
        for (at, value) in transform.into_iter().flatten().enumerate() {
            bytes[at * 4..at * 4 + 4].copy_from_slice(&value.to_le_bytes());
        }
        bytes[48..52].copy_from_slice(&[0xef, 0xcd, 0xab, 0x91]);
        bytes[52..56].copy_from_slice(&[0x78, 0x56, 0x34, 0x09]);
        let blas_address = 0x0000_fedc_ba98_7600u64;
        bytes[56..64].copy_from_slice(&blas_address.to_le_bytes());
        assert_eq!(
            StandardDxrInstanceDesc::parse(&bytes),
            Ok(StandardDxrInstanceDesc {
                transform,
                instance_id: 0x00ab_cdef,
                mask: 0x91,
                hit_group_contribution: 0x0034_5678,
                flags: 0x09,
                blas_address,
            })
        );
    }

    #[test]
    fn nonstandard_or_incomplete_record_layouts_are_rejected() {
        use StandardDxrDecodeError::*;
        let mut bytes = [0u8; STANDARD_DXR_BUILD_DESC_BYTES + 1];
        for len in [0, 47, 49] {
            assert_eq!(
                StandardDxrBuildDesc::parse(&bytes[..len]),
                Err(InvalidSize {
                    expected: 48,
                    actual: len,
                })
            );
        }
        let standard = &mut bytes[..STANDARD_DXR_BUILD_DESC_BYTES];
        standard[8..12].copy_from_slice(&2u32.to_le_bytes());
        assert_eq!(
            StandardDxrBuildDesc::parse(standard),
            Err(UnsupportedStructureType(2))
        );
        standard[8..12].fill(0);
        standard[20..24].copy_from_slice(&3u32.to_le_bytes());
        assert_eq!(
            StandardDxrBuildDesc::parse(standard),
            Err(UnsupportedDescriptorLayout(3))
        );
        assert_eq!(
            StandardDxrInstanceDesc::parse(&[0; 63]),
            Err(InvalidSize {
                expected: 64,
                actual: 63,
            })
        );
    }
}
