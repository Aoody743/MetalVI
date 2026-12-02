//! The console's packed 16-bit colour formats on Metal: B5G5R5A1_UNORM (86)
//! and B4G4R4A4_UNORM (115). A texture the title fills keeps the title's
//! 2-byte texels (`pixel_format`); a shader must read each channel where
//! D3D names it: B5G5R5A1 has blue in bits 0-4, green 5-9, red 10-14, alpha
//! 15; B4G4R4A4 blue in bits 0-3, green 4-7, red 8-11, alpha 12-15.
//! Textures the title renders to or writes as unordered access are made
//! R8G8B8A8 (`resource::target_format`): Apple GPUs cannot write these
//! formats from shaders.

use super::*;
use crate::backend::metal_texture::{MetalTexture, make_texture_entry, pixel_format};
use victory_metal::Compute;
use victory_metal::sys::{self, WMTResourceOptions as Storage};
use victory_metal::texture::TextureDescriptor;

/// What a shader reads (R, G, B, A) from 2-byte texels `texels` of DXGI
/// format `dxgi` through the view the backend gives a title-filled texture
/// of that format (its Metal format, the view's swizzle).
fn read(backend: &MetalBackend, dxgi: u32, texels: &[u16]) -> Vec<[f32; 4]> {
    let n = texels.len() as u32;
    let texture = backend
        .device
        .new_texture(&TextureDescriptor {
            pixel_format: pixel_format(dxgi).expect("a Metal format"),
            width: n,
            height: 1,
            usage: sys::WMTTextureUsage(1 | 0x10), // shader read, pixel format view (as `make_texture`)
            options: Storage::WMTResourceStorageModePrivate,
            ..Default::default()
        })
        .unwrap();
    let mut bytes = vec![0u8; 256];
    for (i, t) in texels.iter().enumerate() {
        bytes[2 * i..2 * i + 2].copy_from_slice(&t.to_le_bytes());
    }
    let upload = backend.device.shared_buffer(&bytes).unwrap();
    let (out, cpu) = backend.device.shared_buffer_mapped(&vec![0u8; 16 * n as usize]).unwrap();
    let lib = backend
        .device
        .library_msl(
            "#include <metal_stdlib>\nusing namespace metal;\n\
             kernel void k(texture2d<float> t [[texture(0)]], device float4* o [[buffer(0)]], uint i [[thread_position_in_grid]]) { o[i] = t.read(uint2(i, 0)); }\n",
        )
        .unwrap();
    let pipeline = backend.device.compute_pipeline_from_library(&lib, "k").unwrap();
    // SAFETY: ResourceDesc is an integer-only C record.
    let mut desc: crate::resource::ResourceDesc = unsafe { std::mem::zeroed() };
    desc.dimension = 3; // TEXTURE2D
    desc.width = n.into();
    desc.height = 1;
    desc.depth_or_array_size = 1;
    desc.mip_levels = 1;
    desc.format = dxgi;
    desc.sample_count = 1;
    let t = MetalTexture { _parent: None, bytes: 0, texture: texture.clone(), pixel: pixel_format(dxgi).unwrap(), desc, mips: 1, slices: 1, companion: Default::default(), twin: None };
    let (view, _) = make_texture_entry(&t, None, false).expect("a view");
    let view = victory_metal::texture::Texture::from_object(view);
    let cb = backend.queue.command_buffer().unwrap();
    let mut blit = cb.blit_encoder().unwrap();
    blit.copy_from_buffer_to_texture(&upload, 0, 256, 256, [n.into(), 1, 1], &texture, 0, 0, [0; 3]);
    blit.finish();
    cb.compute(&[
        Compute::Pipeline { pipeline: &pipeline, threads_per_group: [1, 1, 1] },
        Compute::Texture { texture: &view, index: 0 },
        Compute::Buffer { buffer: &out, offset: 0, index: 0 },
        Compute::Dispatch { groups: [n.into(), 1, 1] },
    ])
    .unwrap();
    cb.commit();
    cb.wait().unwrap();
    // SAFETY: n float4s, after completion.
    (0..n as usize).map(|i| unsafe { cpu.add(16 * i).cast::<[f32; 4]>().read_unaligned() }).collect()
}

/// Each channel alone at its maximum, read where D3D names it.
#[test]
fn packed_16_bit_texels_read_their_channels_where_d3d_names_them() {
    victory_metal::require_metal!();
    let _pool = victory_metal::Pool::new();
    let backend = MetalBackend::new().unwrap();
    let rgba = |r: f32, g: f32, b: f32, a: f32| [r, g, b, a];
    // (format, texels, R G B A each texel holds in D3D)
    let cases: [(u32, [u16; 4]); 2] = [(86, [0x001f, 0x03e0, 0x7c00, 0x8000]), (115, [0x000f, 0x00f0, 0x0f00, 0xf000])];
    let want = [rgba(0.0, 0.0, 1.0, 0.0), rgba(0.0, 1.0, 0.0, 0.0), rgba(1.0, 0.0, 0.0, 0.0), rgba(0.0, 0.0, 0.0, 1.0)];
    let mut failed = Vec::new();
    for (dxgi, texels) in cases {
        let got = read(&backend, dxgi, &texels);
        eprintln!("PACKED16 {dxgi} as Metal {:?}: {got:?}", pixel_format(dxgi).map(|p| p.0));
        for ((t, g), w) in texels.iter().zip(&got).zip(&want) {
            if g != w {
                failed.push(format!("format {dxgi} texel {t:#06x}: read {g:?}, D3D {w:?}"));
            }
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}
