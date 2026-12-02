//! Under F85 Wine with Metal API validation: a texture placed over a
//! shader-written one is a view of it (`MetalTexture::alias_texture`,
//! `NEARLIGHT-C`), and a clear of an integer target to +inf writes all
//! ones (`victory_metal::clear_resolve::d3d_clear_color`).
use std::sync::Arc;

use crate::backend::metal::{MetalBackend, MetalOp};
use crate::backend::metal_ambient::{pack_rgb9e5, unpack_rgb9e5};
use crate::backend::metal_draw::{Attachment, MetalClear};
use crate::backend::metal_texture::alias_view;
use victory_metal::Compute;
use victory_metal::sys::{WMTPixelFormat, WMTResourceOptions, WMTTextureType, WMTTextureUsage};
use victory_metal::texture::{Texture, TextureDescriptor};

const W: u32 = 9;
const H: u32 = 5;

/// What the title's compute shaders write: R32_UINT with R9G9B9E5 words.
fn writer(b: &MetalBackend, mips: u32) -> Texture {
    let desc = TextureDescriptor {
        pixel_format: WMTPixelFormat::WMTPixelFormatR32Uint,
        width: W,
        height: H,
        type_: WMTTextureType::WMTTextureType2D,
        mipmap_level_count: mips,
        // shader read | write | pixel format view, as `make_texture` makes a UAV texture
        usage: WMTTextureUsage(1 | 2 | 0x10),
        options: WMTResourceOptions(0x20),
        ..Default::default()
    };
    let t = b.device.new_texture(&desc).unwrap();
    b.add_resident(&[t.handle()]);
    t
}

fn upload(b: &MetalBackend, t: &Texture, level: u32, words: &[u32]) {
    let (lw, lh) = ((W >> level).max(1), (H >> level).max(1));
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let src = b.device.shared_buffer(&bytes).unwrap();
    let cb = b.queue.command_buffer().unwrap();
    let mut blit = cb.blit_encoder().unwrap();
    blit.copy_from_buffer_to_texture(&src, 0, lw * 4, lw * lh * 4, [lw.into(), lh.into(), 1], t, 0, level, [0; 3]);
    blit.finish();
    crate::backend::metal::submit_checked(&cb, &[], true, "alias test upload").unwrap();
}

const SAMPLE: &str = r#"
#include <metal_stdlib>
using namespace metal;
kernel void read_view(texture2d<float, access::read> t [[texture(0)]],
                      device float4 *out [[buffer(0)]],
                      constant uint2 &size [[buffer(1)]],
                      uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= size.x || gid.y >= size.y) return;
    out[gid.y * size.x + gid.x] = t.read(gid, 1);
}
"#;

/// The view's level 1 as a shader reads it, as floats.
fn read_level1(b: &MetalBackend, view: &Texture) -> Vec<[f32; 4]> {
    let (lw, lh) = ((W >> 1).max(1), (H >> 1).max(1));
    let pso = b.device.compute_pipeline_msl(SAMPLE, "read_view").unwrap();
    let (out, ptr) = b.device.shared_buffer_mapped(&vec![0u8; (lw * lh * 16) as usize]).unwrap();
    let size: Vec<u8> = [lw, lh].iter().flat_map(|v| v.to_le_bytes()).collect();
    b.add_resident(&[view.handle()]);
    b.commit_residency();
    let cb = b.queue.command_buffer().unwrap();
    cb.compute(&[
        Compute::Pipeline { pipeline: &pso, threads_per_group: [8, 8, 1] },
        Compute::Texture { texture: view, index: 0 },
        Compute::Buffer { buffer: &out, offset: 0, index: 0 },
        Compute::Bytes { bytes: &size, index: 1 },
        Compute::Dispatch { groups: [1, 1, 1] },
    ])
    .unwrap();
    crate::backend::metal::submit_checked(&cb, &[], true, "alias test read").unwrap();
    // SAFETY: the dispatch completed; the buffer holds lw*lh float4.
    unsafe { std::slice::from_raw_parts(ptr.cast::<[f32; 4]>(), (lw * lh) as usize) }.to_vec()
}

/// An R9G9B9E5 view of an R32_UINT texture shows, in every level, the
/// light the shaders packed into it, and what they write afterwards: it
/// shares the writer's storage, nothing is copied.
#[test]
fn alias_view_shows_what_the_writer_holds() {
    victory_metal::require_metal!();
    let _pool = victory_metal::Pool::new();
    let b = MetalBackend::new().unwrap();
    let w = writer(&b, 2);
    let colours = |k: f32| -> Vec<[f32; 3]> { (0..(W / 2) * (H / 2)).map(|i| [0.25 * (i + 1) as f32 * k, 0.5 * k, 3.0 * k]).collect() };
    let words = |c: &[[f32; 3]]| -> Vec<u32> { c.iter().map(|&c| pack_rgb9e5(c)).collect() };
    upload(&b, &w, 0, &vec![pack_rgb9e5([1.0; 3]); (W * H) as usize]);
    let first = colours(1.0);
    upload(&b, &w, 1, &words(&first));
    let view = alias_view(&w, WMTPixelFormat::WMTPixelFormatRGB9E5Float, WMTTextureType::WMTTextureType2D, 2, 1).expect("a view");
    assert_eq!(view.pixel_format(), WMTPixelFormat::WMTPixelFormatRGB9E5Float);
    assert_eq!((view.width(), view.height(), view.mipmap_level_count()), (u64::from(W), u64::from(H), 2));
    let check = |want: &[[f32; 3]]| {
        let got = read_level1(&b, &view);
        for (n, (g, c)) in got.iter().zip(want).enumerate() {
            let c = unpack_rgb9e5(pack_rgb9e5(*c));
            assert_eq!([g[0], g[1], g[2]], c, "texel {n}");
        }
        assert!(got.iter().all(|g| g[0] > 0.0), "nothing read as zero");
    };
    check(&first);
    // Written again after the view was made: the view follows.
    let second = colours(4.0);
    upload(&b, &w, 1, &words(&second));
    check(&second);
    println!("level 1 of {W}x{H}: {} texels through the R9G9B9E5 view", second.len());
}

/// A whole-target and a rectangle clear of R32_UINT to +inf (the title's
/// shadow-mask table) write 0xffffffff, as D3D converts it; Metal's own
/// conversion wrote 0.
#[test]
fn integer_clear_to_infinity_writes_all_ones() {
    victory_metal::require_metal!();
    let _pool = victory_metal::Pool::new();
    let b = MetalBackend::new().unwrap();
    let desc = TextureDescriptor {
        pixel_format: WMTPixelFormat::WMTPixelFormatR32Uint,
        width: W,
        height: H,
        type_: WMTTextureType::WMTTextureType2D,
        mipmap_level_count: 1,
        usage: WMTTextureUsage(1 | 2 | 4 | 0x10),
        options: WMTResourceOptions(0x20),
        ..Default::default()
    };
    let t = b.device.new_texture(&desc).unwrap();
    b.add_resident(&[t.handle()]);
    b.commit_residency();
    let attachment = |t: &Texture| Attachment {
        _owner: None,
        resource: 0,
        texture: t.clone(),
        pixel: WMTPixelFormat::WMTPixelFormatR32Uint.0,
        level: 0,
        slice: 0,
        width: W,
        height: H,
        samples: 1,
        companion: None,
        twin: None,
    };
    let read = |t: &Texture| -> Vec<u32> {
        let (buffer, ptr) = b.device.shared_buffer_mapped(&vec![0u8; (W * H * 4) as usize]).unwrap();
        let cb = b.queue.command_buffer().unwrap();
        let mut blit = cb.blit_encoder().unwrap();
        blit.copy_from_texture_to_buffer(t, 0, 0, [0; 3], [W.into(), H.into(), 1], &buffer, 0, W * 4, W * H * 4);
        blit.finish();
        crate::backend::metal::submit_checked(&cb, &[], true, "clear test read").unwrap();
        // SAFETY: the copy completed; W*H words.
        unsafe { std::slice::from_raw_parts(ptr.cast::<u32>(), (W * H) as usize) }.to_vec()
    };
    let clear = |color: f64, rects: Vec<victory_metal::clear_resolve::ClearRect>| {
        let c = MetalClear { target: attachment(&t), color: Some([color; 4]), depth: None, stencil: None, has_stencil: false, rects };
        assert!(b.run(&[Arc::new(MetalOp::Clear(c))]));
    };
    clear(7.0, Vec::new());
    assert!(read(&t).iter().all(|&v| v == 7), "a finite clear as before");
    clear(f64::INFINITY, Vec::new());
    assert!(read(&t).iter().all(|&v| v == u32::MAX), "whole: {:x?}", read(&t));
    clear(3.0, Vec::new());
    clear(f64::INFINITY, vec![victory_metal::clear_resolve::ClearRect { left: 0, top: 0, right: 4, bottom: 2 }]);
    let got = read(&t);
    for (i, &v) in got.iter().enumerate() {
        let (x, y) = (i as u32 % W, i as u32 / W);
        assert_eq!(v, if x < 4 && y < 2 { u32::MAX } else { 3 }, "texel {x},{y}");
    }
}
