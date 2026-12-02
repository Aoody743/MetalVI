//! A pipeline that writes depth, drawn in a pass without a depth target
//! (op #2366 of framepkg-f000941-32): D3D12 runs it with the depth test off;
//! Metal validation stopped the process (`depthWriteEnabled but ... nil
//! depthAttachment texture`). The backend binds a depth-off state instead.

use super::*;
use crate::backend::metal_draw::{DrawKind, MetalDraw, MetalGraphics, Targets};
use crate::backend::metal_texture::MetalTexture;
use victory_metal::render::{ColorDesc, DepthStencilDesc, RenderPipelineDesc};
use victory_metal::sys::{self, WMTPixelFormat as P};
use victory_metal::texture::TextureDescriptor;

#[test]
fn depth_writing_pipeline_without_a_depth_target_draws_with_depth_off() {
    victory_metal::require_metal!();
    let _pool = victory_metal::Pool::new();
    let backend = MetalBackend::new().unwrap();
    let texture = backend
        .device
        .new_texture(&TextureDescriptor {
            pixel_format: P::WMTPixelFormatR32Float,
            width: 4,
            height: 4,
            usage: sys::WMTTextureUsage(1 | 2 | 4 | 0x10),
            options: sys::WMTResourceOptions(0x20),
            ..Default::default()
        })
        .unwrap();
    // SAFETY: ResourceDesc is an integer-only C record.
    let mut desc: crate::resource::ResourceDesc = unsafe { std::mem::zeroed() };
    desc.width = 4;
    desc.height = 4;
    desc.dimension = 3;
    desc.format = 41;
    desc.sample_count = 1;
    let key = 7usize;
    let t = Arc::new(MetalTexture { _parent: None, bytes: 0, companion: Default::default(), twin: None, texture, pixel: P::WMTPixelFormatR32Float, desc, mips: 1, slices: 1 });
    backend.textures.lock().unwrap().insert(key, Some(t.clone()));
    let colour = backend.attachment(key as crate::object::This, 41, 0, 0, false).unwrap();
    let lib = backend
        .device
        .library_msl("#include <metal_stdlib>\nusing namespace metal;\nvertex float4 vs(uint id [[vertex_id]]) { return float4(id == 1 ? 3 : -1, id == 2 ? 3 : -1, 0.5, 1); }\nfragment float ps() { return 2.5; }\n")
        .unwrap();
    let mut colors = [ColorDesc::default(); 8];
    colors[0].pixel_format = P::WMTPixelFormatR32Float.0;
    colors[0].write_mask = 0xf;
    let pdesc = RenderPipelineDesc { colors, sample_count: 1, ..Default::default() };
    let pso = backend.device.render_pipeline_desc((&lib, "vs"), Some((&lib, "ps")), &pdesc).unwrap();
    // Depth test "never" and depth write: with depth on nothing would be drawn.
    let dss = backend.device.depth_stencil_state(&DepthStencilDesc { depth_write: true, depth_compare: 0, ..Default::default() }).unwrap();
    let pso = Arc::new(MetalGraphics {
        cost_ns: 1.into(),
        name: "depth-writing pipeline, no depth target".into(),
        pso,
        dss,
        depth_write: true,
        stencil_write: false,
        raster: [0; 4],
        bias: [0.0; 3],
        stages: Vec::new(),
        vertex_slots: 0,
        mesh: false,
        mesh_threads: [0; 3],
        geometry: None,
        colors: pdesc.colors.map(|c| c.pixel_format),
        depth: 0,
        stencil: 0,
        samples: 1,
    });
    let mut targets = Targets { colors: [Some(colour), None, None, None, None, None, None, None], ..Default::default() };
    targets.finish();
    let draw = Arc::new(MetalOp::Draw(MetalDraw {
        trace_inputs: Vec::new(),
        pso,
        targets: Arc::new(targets),
        stages: Vec::new(),
        vertex: None,
        viewport: sys::WMTViewport { originX: 0.0, originY: 0.0, width: 4.0, height: 4.0, znear: 0.0, zfar: 1.0 },
        scissor: sys::WMTScissorRect { x: 0, y: 0, width: 4, height: 4 },
        blend: [0.0; 4],
        stencil_ref: 0,
        primitive: 3,
        kind: DrawKind::Vertices { count: 3, instances: 1, first: 0, first_instance: 0 },
        after_barrier: false,
    }));
    assert!(backend.run(&[draw]));
    let (out, cpu) = backend.device.shared_buffer_mapped(&[0u8; 256]).unwrap();
    let cb = backend.queue.command_buffer().unwrap();
    let mut blit = cb.blit_encoder().unwrap();
    blit.copy_from_texture_to_buffer(&t.texture, 0, 0, [0; 3], [4, 4, 1], &out, 0, 16, 64);
    blit.finish();
    cb.commit();
    cb.wait().unwrap();
    // SAFETY: the shared buffer holds 64 bytes the GPU is done writing.
    let v = unsafe { std::slice::from_raw_parts(cpu.cast::<f32>().cast_const(), 16) };
    assert!(v.iter().all(|&x| x == 2.5), "drawn with the depth test off: {v:?}");
}
