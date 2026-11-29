//! Geometry pipelines through shared libraries (`Device::library_shared`)
//! and victorymetal's specialized-function cache draw what fresh ones draw:
//! `rectangle_probe`'s case 1 (F37's fixtures), every texel checked, with a
//! pipeline from fresh libraries, from shared ones (the unix side
//! specializes), from the same shared ones again (it reuses the object and
//! mesh functions), and through an empty archive (a lookup, then a create
//! that reuses them).

use crate::msc::{self, Stage};
use crate::render::{ColorAttachment, ColorDesc, Render, RenderPipeline, RenderPipelineDesc};
use crate::sys::*;
use crate::texture::{Texture, TextureDescriptor};
use crate::{Device, Pool, ResidencySet};

const W: u32 = 64;
const H: u32 = 64;
const FORMAT: WMTPixelFormat = WMTPixelFormat::WMTPixelFormatBGRA8Unorm;

fn fixtures() -> Option<std::path::PathBuf> {
    let dir = std::path::PathBuf::from(r"Z:\Users\aoody743\Documents\GTA VI\metal-backend\flash\F37");
    dir.join("gs.dxil").exists().then_some(dir)
}

fn readback(tex: &Texture) -> Vec<u8> {
    let mut out = vec![0u8; (W * H * 4) as usize];
    // SAFETY: out covers the tightly packed 64x64 BGRA slice; the GPU is done.
    unsafe {
        MTLTexture_getBytes(
            tex.handle(),
            WMTOrigin { x: 0, y: 0, z: 0 },
            WMTSize { width: W.into(), height: H.into(), depth: 1 },
            0,
            0,
            WMTMemoryPointer { ptr: out.as_mut_ptr().cast() },
            u64::from(W * 4),
            out.len() as u64,
        );
    }
    out
}

#[test]
#[ignore = "GPU test under Wine; needs F37's rectangle fixtures"]
fn shared_libraries_and_reused_functions_draw_identically() {
    let Some(dir) = fixtures() else {
        println!("SKIP: no F37 fixtures");
        return;
    };
    let read = |n: &str| std::fs::read(dir.join(n)).unwrap();
    let _pool = Pool::new();
    let device = Device::first().unwrap();
    let queue = device.new_queue(8).unwrap();
    let residency = ResidencySet::new(&device, 64).unwrap();
    let tex = device
        .new_texture(&TextureDescriptor {
            pixel_format: FORMAT,
            width: W,
            height: H,
            depth: 1,
            array_length: 1,
            type_: WMTTextureType::WMTTextureType2D,
            mipmap_level_count: 1,
            sample_count: 1,
            usage: WMTTextureUsage::WMTTextureUsageRenderTarget,
            options: WMTResourceOptions::WMTResourceStorageModeShared,
        })
        .unwrap();
    residency.add(&[tex.handle()]);
    residency.commit();
    queue.add_residency_set(&residency);

    let v = msc::convert_geometry_vertex(&read("vs.dxil"), &[], &[], &[]).unwrap();
    let g = msc::convert_geometry(&read("gs.dxil"), &[], &[], v.vertex_output_size).unwrap();
    let f = msc::convert(&read("ps.dxil"), Stage::Fragment, &[], &[]).unwrap();
    let mut desc = RenderPipelineDesc { topology_class: 3, sample_count: 1, ..Default::default() };
    desc.colors[0] = ColorDesc { pixel_format: FORMAT.0, write_mask: 15, ..Default::default() };
    let draw = g.config.draw(6, 1, 0, 0, None).unwrap();
    let mut upload = [0u8; 1280];
    upload[256..276].copy_from_slice(&draw.args);
    upload[512..536].copy_from_slice(&draw.info);
    let buffer = device.shared_buffer(&upload).unwrap();
    residency.add(&[buffer.handle()]);
    residency.commit();

    let pipeline = |shared: bool| -> RenderPipeline {
        let lib = |b: &[u8]| if shared { device.library_shared(b) } else { device.library(b) }.unwrap();
        let (ol, sl, ml, fl) = (lib(&v.shader.shader.metallib), lib(&v.shader.stage_in), lib(&g.shader.metallib), lib(&f.metallib));
        device
            .geometry_render_pipeline_desc((&ol, &v.shader.shader.entry), (&ml, &g.shader.entry), &sl, Some((&fl, &f.entry)), &desc, g.config)
            .unwrap()
    };
    let image = |p: &RenderPipeline| -> Vec<u8> {
        let mut commands = vec![Render::Pipeline { pipeline: p }];
        for (idx, offset) in [(0, 0), (1, 0), (2, 0), (4, 256), (5, 512), (6, 768)] {
            commands.push(Render::ObjectBuffer { buffer: &buffer, offset, index: idx });
            if idx != 6 {
                commands.push(Render::MeshBuffer { buffer: &buffer, offset, index: idx });
            }
        }
        commands.push(Render::DrawMesh { groups: draw.groups, object_threads: draw.object_threads, mesh_threads: draw.mesh_threads });
        let cb = queue.command_buffer().unwrap();
        cb.render_pass(
            &[ColorAttachment {
                texture: &tex,
                load_action: WMTLoadAction::WMTLoadActionClear,
                store_action: WMTStoreAction::WMTStoreActionStore,
                clear: [1., 0., 0., 1.],
            }],
            W,
            H,
            &commands,
        )
        .unwrap();
        cb.commit();
        cb.wait().unwrap();
        readback(&tex)
    };
    let expected: Vec<u8> = (0..H)
        .flat_map(|y| (0..W).map(move |x| (x, y)))
        .flat_map(|(x, y)| {
            let green = (16..48).contains(&y) && ((8..24).contains(&x) || (40..56).contains(&x));
            if green { [0, 255, 0, 255] } else { [0, 0, 255, 255] }
        })
        .collect();

    let a = device.library_shared(&v.shader.shader.metallib).unwrap();
    let b = device.library_shared(&v.shader.shader.metallib).unwrap();
    assert_eq!(a.handle(), b.handle(), "the same bytes, the same library object");
    for (what, shared) in [("fresh", false), ("shared", true), ("shared again", true)] {
        assert!(image(&pipeline(shared)) == expected, "{what}: the image differs");
        println!("PASS {what}: 4096/4096 texels");
    }
    // An archive path on Wine's Z: drive (never saved: an empty one is enough).
    let path = std::path::PathBuf::from(format!(r"Z:\tmp\geometry-cache-{}.metalar", std::process::id()));
    let _ = std::fs::remove_file(&path);
    let (archive, why) = crate::archive::PipelineArchive::open(&device, &path).unwrap();
    assert!(why.is_none(), "{why:?}");
    crate::archive::install(Some(std::sync::Arc::new(archive)));
    let through_archive = pipeline(true);
    let stats = crate::archive::installed().unwrap().stats();
    crate::archive::install(None);
    assert_eq!((stats.hits, stats.misses, stats.failed), (0, 1, 0), "{stats:?}");
    assert!(image(&through_archive) == expected, "through the archive: the image differs");
    println!("PASS through an archive (lookup, then create): 4096/4096 texels");
}
