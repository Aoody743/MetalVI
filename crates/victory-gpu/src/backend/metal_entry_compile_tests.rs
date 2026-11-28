//! Entry compile (the ~16 s stall when the title enters 3D): the
//! rectangle-emulation pipelines of a frame package, made the way
//! `make_graphics` makes them after its MSC conversions, and timed.
//!
//! The package's `graphics.bin` holds each pipeline's converted libraries
//! (object + stage-in, `rect_list_gs` mesh, fragment), so this measures the
//! library loads and `VM_NewGeometryPipeline` (the unix side prints its own
//! breakdown to stderr: specialization of the object and mesh functions,
//! the stage-in helper, the pipeline).
//!
//! - `VICTORY_FRAMEPKG=<dir>` (default: f941 under `metal-backend/framepkg`).
//! - `VICTORY_ENTRY_LIBS=fresh`: a new library object per pipeline (what
//!   the backend did before `Device::library_shared`); default shared.
//! - `VICTORY_ENTRY_LIMIT=<n>`: only the first n rectangle pipelines.
//! - `VICTORY_ENTRY_ARCHIVE=<Z: path of a new file>`: through an empty
//!   pipeline archive (each miss is a lookup, then a create+add).

use super::package::{Reader, draw};
use super::*;

fn package_dir() -> Option<std::path::PathBuf> {
    let dir = std::env::var_os("VICTORY_FRAMEPKG").map(std::path::PathBuf::from).unwrap_or_else(|| {
        std::path::PathBuf::from(r"Z:\Users\aoody743\Documents\GTA VI\metal-backend\framepkg\framepkg-f000941-32")
    });
    dir.join("graphics.bin").exists().then_some(dir)
}

fn single_source(f: u8) -> u8 {
    match f {
        15 => 2,
        16 => 3,
        17 => 4,
        18 => 5,
        f => f,
    }
}

#[test]
#[ignore = "needs a frame package with rectangle pipelines (VICTORY_FRAMEPKG)"]
fn package_rect_pipelines_timed() {
    let Some(dir) = package_dir() else {
        println!("SKIP: no frame package");
        return;
    };
    let bytes = crate::read_file(&dir.join("graphics.bin")).unwrap();
    let mut r = Reader::new(&bytes);
    assert_eq!(r.bytes(8), Some(draw::GRAPHICS_MAGIC.as_slice()), "graphics.bin version 2 wanted");
    let n = r.u32().unwrap();
    let defs: Vec<draw::GraphicsDef> = (0..n).map(|_| draw::get_graphics(&mut r, 2).unwrap()).collect();
    let limit = std::env::var("VICTORY_ENTRY_LIMIT").ok().and_then(|v| v.parse().ok()).unwrap_or(usize::MAX);
    let rects: Vec<&draw::GraphicsDef> =
        defs.iter().filter(|d| d.geometry.is_some_and(|c| c.vertex_output_size > 0) && d.source.is_some()).take(limit).collect();
    let metallib = |l: &Option<draw::Lib>| match l {
        Some(draw::Lib::Metallib(b)) => Some(blake3::hash(b)),
        _ => None,
    };
    let distinct = |f: &dyn Fn(&draw::GraphicsSource) -> Option<blake3::Hash>| {
        rects.iter().filter_map(|d| f(d.source.as_ref().unwrap())).collect::<std::collections::HashSet<_>>().len()
    };
    println!(
        "ENTRY package {}: {} graphics pipelines, {} rectangle; distinct libraries: object {} stage-in {} mesh {} fragment {}",
        dir.display(),
        defs.len(),
        rects.len(),
        distinct(&|s| metallib(&s.vertex.as_ref().map(|v| v.0.clone()))),
        distinct(&|s| metallib(&s.stage_in)),
        distinct(&|s| metallib(&s.mesh.as_ref().map(|v| v.0.clone()))),
        distinct(&|s| metallib(&s.fragment.as_ref().map(|v| v.0.clone()))),
    );
    let fresh = std::env::var("VICTORY_ENTRY_LIBS").as_deref() == Ok("fresh");
    let _pool = victory_metal::Pool::new();
    let backend = MetalBackend::new().unwrap();
    if let Some(path) = std::env::var_os("VICTORY_ENTRY_ARCHIVE") {
        let (a, why) = victory_metal::archive::PipelineArchive::open(&backend.device, std::path::Path::new(&path)).unwrap();
        assert!(why.is_none(), "{why:?}");
        victory_metal::archive::install(Some(std::sync::Arc::new(a)));
    }
    let (mut lib_ns, mut pso_ns, mut failed) = (0u128, 0u128, Vec::new());
    let start = std::time::Instant::now();
    for d in &rects {
        let _pool = victory_metal::Pool::new();
        let s = d.source.as_ref().unwrap();
        let t = std::time::Instant::now();
        let lib = |l: &draw::Lib| match l {
            draw::Lib::Metallib(b) if fresh => backend.device.library(b),
            draw::Lib::Metallib(b) => backend.device.library_shared(b),
            draw::Lib::Msl(src) => backend.device.library_msl(src),
        };
        let (Some((vl, vn)), Some((ml, mn)), Some(sl)) = (&s.vertex, &s.mesh, &s.stage_in) else {
            failed.push(format!("{}: incomplete source", d.name));
            continue;
        };
        let (vl, ml, sl) = (lib(vl).unwrap(), lib(ml).unwrap(), lib(sl).unwrap());
        let fl = s.fragment.as_ref().map(|(l, n)| (lib(l).unwrap(), n.clone()));
        lib_ns += t.elapsed().as_nanos();
        let t = std::time::Instant::now();
        let frag = fl.as_ref().map(|(l, n)| (l, n.as_str()));
        let cfg = d.geometry.unwrap();
        let make = |desc: &victory_metal::render::RenderPipelineDesc| {
            backend.device.geometry_render_pipeline_desc((&vl, vn), (&ml, mn), &sl, frag, desc, cfg)
        };
        let made = match make(&s.desc) {
            Err(e) if e.to_string().contains("index(1)") => {
                let mut desc = s.desc;
                for c in &mut desc.colors {
                    (c.src_rgb, c.dst_rgb) = (single_source(c.src_rgb), single_source(c.dst_rgb));
                    (c.src_alpha, c.dst_alpha) = (single_source(c.src_alpha), single_source(c.dst_alpha));
                }
                make(&desc)
            }
            other => other,
        };
        pso_ns += t.elapsed().as_nanos();
        if let Err(e) = made {
            failed.push(format!("{}: {e}", d.name));
        }
    }
    let total = start.elapsed();
    println!(
        "ENTRY rect pipelines={} libs={} archive={} total_ms={} libraries_ms={} pipelines_ms={} per_pipeline_ms={:.1} failed={}",
        rects.len(),
        if fresh { "fresh" } else { "shared" },
        victory_metal::archive::installed().is_some(),
        total.as_millis(),
        lib_ns / 1_000_000,
        pso_ns / 1_000_000,
        total.as_secs_f64() * 1e3 / rects.len().max(1) as f64,
        failed.len()
    );
    if let Some(a) = victory_metal::archive::installed() {
        println!("ENTRY archive {:?}", a.stats());
        victory_metal::archive::install(None);
    }
    for f in failed.iter().take(8) {
        println!("  failed: {f}");
    }
    assert!(failed.is_empty());
}

/// The pixel shaders of the package's rectangle pipelines, translated as
/// `Shader::rect_translated` translates them (with
/// `set_rect_primitive_varying`), from console containers in
/// `VICTORY_ENTRY_SHADERS` (`<hash>.pixel.cdxil`, the names in the pipeline
/// names): what it costs, and how many come out different from the plain
/// translation.
#[test]
#[ignore = "needs a frame package and console shader containers (VICTORY_ENTRY_SHADERS)"]
fn package_rect_pixel_variants_timed() {
    let (Some(dir), Some(shaders)) = (package_dir(), std::env::var_os("VICTORY_ENTRY_SHADERS").map(std::path::PathBuf::from)) else {
        println!("SKIP: no frame package or shader folder");
        return;
    };
    let bytes = crate::read_file(&dir.join("graphics.bin")).unwrap();
    let mut r = Reader::new(&bytes);
    assert_eq!(r.bytes(8), Some(draw::GRAPHICS_MAGIC.as_slice()));
    let n = r.u32().unwrap();
    let defs: Vec<draw::GraphicsDef> = (0..n).map(|_| draw::get_graphics(&mut r, 2).unwrap()).collect();
    let mut pixels: Vec<String> = defs
        .iter()
        .filter(|d| d.geometry.is_some())
        .filter_map(|d| d.name.split("pixel ").nth(1).map(|h| h.trim_end_matches(']').chars().take(16).collect()))
        .collect();
    pixels.sort();
    pixels.dedup();
    let _pool = victory_metal::Pool::new();
    let _backend = MetalBackend::new().unwrap();
    let (mut plain_ns, mut rect_ns, mut differ, mut reads_id, mut missing, mut done) = (0u128, 0u128, 0, 0, 0, 0);
    for h in &pixels {
        let Ok(c) = crate::read_file(&shaders.join(format!("{h}.pixel.cdxil"))) else {
            missing += 1;
            continue;
        };
        let t = std::time::Instant::now();
        let plain = victory_shader::emit::translate(&c);
        plain_ns += t.elapsed().as_nanos();
        let t = std::time::Instant::now();
        let old = victory_shader::emit::set_rect_primitive_varying(true);
        let rect = victory_shader::emit::translate(&c);
        victory_shader::emit::set_rect_primitive_varying(old);
        rect_ns += t.elapsed().as_nanos();
        let (Ok(plain), Ok(rect)) = (plain, rect) else { continue };
        done += 1;
        let id = crate::pipeline::reads_primitive_id(&plain.dxil);
        reads_id += usize::from(id != Some(false));
        if plain.dxil != rect.dxil {
            differ += 1;
            assert_ne!(id, Some(false), "{h}: a variant that differs, from a shader said not to read its primitive id");
        }
    }
    println!(
        "ENTRY rect pixel shaders distinct={} translated={done} missing={missing} plain_ms={} rect_variant_ms={} variants_differ={differ} plain_reads_primitive_id={reads_id}",
        pixels.len(),
        plain_ns / 1_000_000,
        rect_ns / 1_000_000
    );
}
