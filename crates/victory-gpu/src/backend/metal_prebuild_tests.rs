//! Metal pipelines made ahead of their first use (`metal_prebuild`): the
//! once-per-key cache with its workers, and real pipelines (F37's
//! rectangle-emulation fixtures through Metal Shader Converter and Metal)
//! made on the workers, drawn and compared with one made on the test's thread.

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering::SeqCst};
use std::time::Duration;

use super::MetalBackend;
use crate::backend::metal_draw::{Attachment, DrawKind, MetalClear, MetalDraw, MetalGraphics, STAGE_FRAGMENT, STAGE_OBJECT, StageBind, Targets};
use crate::backend::metal_prebuild::{Cache, Found, TEST_OFF, drain};
use victory_metal::ir::TopLevel;

const LONG: Duration = Duration::from_secs(60);

/// A first use while a worker makes the same key waits for it: one build,
/// both get the same pipeline.
#[test]
fn first_use_while_prebuilding_builds_once() {
    victory_metal::require_metal!();
    let cache: &'static Cache<u32, u32> = Box::leak(Box::default());
    let builds = Arc::new(AtomicU32::new(0));
    let (started_tx, started_rx) = std::sync::mpsc::channel();
    let (go_tx, go_rx) = std::sync::mpsc::channel::<()>();
    let b = builds.clone();
    assert!(cache.offer(7, || true, move || {
        b.fetch_add(1, SeqCst);
        started_tx.send(()).unwrap();
        go_rx.recv().unwrap();
        Some(Arc::new(70))
    }));
    assert!(!cache.offer(7, || true, || panic!("offered twice")), "a key is offered once");
    started_rx.recv_timeout(LONG).expect("a worker began the build");
    // Let the worker finish a little after this thread starts waiting.
    let releaser = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(200));
        go_tx.send(()).unwrap();
    });
    let (made, found) = cache.get_or_build(7, || {
        builds.fetch_add(1, SeqCst);
        Some(Arc::new(71))
    });
    releaser.join().unwrap();
    assert_eq!(found, Found::Waited);
    assert_eq!(made.as_deref(), Some(&70), "the worker's pipeline");
    assert_eq!(builds.load(SeqCst), 1, "built once");
    let (again, found) = cache.get_or_build(7, || panic!("built again"));
    assert_eq!(found, Found::Ready);
    assert!(Arc::ptr_eq(made.as_ref().unwrap(), again.as_ref().unwrap()));
    assert!(drain(LONG));
}

/// Many threads asking for keys the workers are making: every key built
/// exactly once, everyone gets that build.
#[test]
fn concurrent_first_uses_build_each_key_once() {
    victory_metal::require_metal!();
    let cache: &'static Cache<u32, u32> = Box::leak(Box::default());
    let builds: &'static [AtomicU32; 64] = Box::leak(Box::new([const { AtomicU32::new(0) }; 64]));
    for k in (0..64u32).step_by(2) {
        cache.offer(k, || true, move || {
            builds[k as usize].fetch_add(1, SeqCst);
            std::thread::sleep(Duration::from_millis(3));
            Some(Arc::new(k * 10))
        });
    }
    std::thread::scope(|scope| {
        for t in 0..6u32 {
            scope.spawn(move || {
                for i in 0..64u32 {
                    let k = (i * 7 + t * 13) % 64;
                    let (made, _) = cache.get_or_build(k, || {
                        builds[k as usize].fetch_add(1, SeqCst);
                        Some(Arc::new(k * 10))
                    });
                    assert_eq!(made.as_deref(), Some(&(k * 10)));
                }
            });
        }
    });
    assert!(drain(LONG));
    for (k, n) in builds.iter().enumerate() {
        assert_eq!(n.load(SeqCst), 1, "key {k} built once");
    }
    assert_eq!(cache.len(), 64);
}

/// A pipeline that cannot be made: `None` is kept, its use is not tried again.
#[test]
fn prebuilt_failure_is_cached_as_none() {
    victory_metal::require_metal!();
    let cache: &'static Cache<u32, u32> = Box::leak(Box::default());
    assert!(cache.offer(3, || true, || None));
    assert!(drain(LONG));
    let (made, found) = cache.get_or_build(3, || panic!("a refused pipeline is not made again"));
    assert_eq!((made, found), (None, Found::Ready));
}

/// A queued key whose first use comes before a worker reaches it is made
/// at the use; the worker then skips it. A released owner is not offered.
#[test]
fn queued_key_used_before_ready_is_made_once() {
    victory_metal::require_metal!();
    let cache: &'static Cache<u32, u32> = Box::leak(Box::default());
    // Hold every worker so the next offer stays queued.
    let workers = crate::backend::metal_prebuild::threads();
    let (hold_tx, hold_rx) = std::sync::mpsc::channel::<()>();
    let hold_rx = Arc::new(std::sync::Mutex::new(hold_rx));
    let (held_tx, held_rx) = std::sync::mpsc::channel::<()>();
    for k in 0..workers as u32 {
        let (r, h) = (hold_rx.clone(), held_tx.clone());
        cache.offer(100 + k, || true, move || {
            h.send(()).unwrap();
            let _ = r.lock().unwrap().recv();
            Some(Arc::new(0))
        });
    }
    for _ in 0..workers {
        held_rx.recv_timeout(LONG).unwrap();
    }
    assert!(cache.offer(5, || true, || panic!("the worker must skip a key made at its use")));
    assert!(!cache.offer(6, || false, || panic!("a released owner is not offered")));
    let (made, found) = cache.get_or_build(5, || Some(Arc::new(50)));
    assert_eq!((made.as_deref(), found), (Some(&50), Found::BeforeReady));
    drop(hold_tx);
    assert!(drain(LONG));
    assert_eq!(cache.get_or_build(5, || panic!("made again")).0.as_deref(), Some(&50));
    cache.forget(&[5]);
    assert_eq!(cache.get_or_build(5, || Some(Arc::new(51))), (Some(Arc::new(51)), Found::Fresh), "forgotten: made anew");
}

/// `VICTORY_METAL_PREBUILD_THREADS=0`: nothing is offered; the first use
/// makes the pipeline, later uses find it (the old behaviour).
#[test]
fn prebuild_off_makes_at_first_use() {
    TEST_OFF.set(true);
    let cache: &'static Cache<u32, u32> = Box::leak(Box::default());
    assert!(!cache.offer(1, || true, || panic!("not prebuilt when off")));
    assert_eq!(cache.len(), 0);
    let builds = AtomicU32::new(0);
    let get = || cache.get_or_build(1, || {
        builds.fetch_add(1, SeqCst);
        Some(Arc::new(10))
    });
    assert_eq!(get().1, Found::Fresh);
    assert_eq!(get().1, Found::Ready);
    assert_eq!(builds.load(SeqCst), 1);
    TEST_OFF.set(false);
}

/// A build that panics on a worker gives its key back: the use makes it.
#[test]
fn panicking_prebuild_leaves_the_key_to_its_use() {
    victory_metal::require_metal!();
    let cache: &'static Cache<u32, u32> = Box::leak(Box::default());
    assert!(cache.offer(9, || true, || panic!("expected: a prebuild job panics")));
    assert!(drain(LONG));
    let (made, found) = cache.get_or_build(9, || Some(Arc::new(90)));
    assert_eq!((made.as_deref(), found), (Some(&90), Found::BeforeReady));
}

fn fixtures() -> Option<std::path::PathBuf> {
    if let Some(p) = std::env::var_os("F37_DXIL_DIR") {
        return Some(std::path::PathBuf::from(p));
    }
    let default = std::path::Path::new(r"Z:\Users\aoody743\Documents\GTA VI\metal-backend\flash\F37");
    default.join("rect_gs_a.dxil").exists().then(|| default.to_path_buf())
}

/// F37 case 1 as `make_graphics` makes a rectangle pipeline: MSC
/// conversions (object + stage-in, `rect_list_gs` mesh, fragment), shared
/// libraries, the geometry pipeline. `None` if any step is refused.
fn rect_pipeline(b: &MetalBackend, dir: &std::path::Path) -> Option<Arc<MetalGraphics>> {
    use victory_metal::msc::{self, Stage};
    use victory_metal::render::{ColorDesc, DepthStencilDesc, RenderPipelineDesc};
    use victory_metal::sys::WMTPixelFormat as P;
    let _pool = victory_metal::Pool::new();
    let read = |n: &str| std::fs::read(dir.join(n)).ok();
    let v = msc::convert_geometry_vertex(&read("vs_a.dxil")?, &[], &[], &[]).ok()?;
    let g = msc::convert_geometry(&read("rect_gs_a.dxil")?, &[], &[], v.vertex_output_size).ok()?;
    let f = msc::convert(&read("ps_a.dxil")?, Stage::Fragment, &[], &[]).ok()?;
    let mut desc = RenderPipelineDesc { topology_class: 3, sample_count: 1, ..Default::default() };
    desc.colors[0] = ColorDesc { pixel_format: P::WMTPixelFormatRGBA8Unorm.0, write_mask: 15, ..Default::default() };
    let (ol, sin, ml, fl) = (
        b.device.library_shared(&v.shader.shader.metallib).ok()?,
        b.device.library_shared(&v.shader.stage_in).ok()?,
        b.device.library_shared(&g.shader.metallib).ok()?,
        b.device.library_shared(&f.metallib).ok()?,
    );
    let pso = b.device.geometry_render_pipeline_desc((&ol, &v.shader.shader.entry), (&ml, &g.shader.entry), &sin, Some((&fl, &f.entry)), &desc, g.config).ok()?;
    let dss = b.depth_stencil(&DepthStencilDesc { depth_compare: 7, ..Default::default() })?;
    Some(Arc::new(MetalGraphics {
        cost_ns: Default::default(),
        name: "rectangles".into(),
        pso,
        dss,
        depth_write: false,
        stencil_write: false,
        raster: [0, 0, 0, 1],
        bias: [0.0; 3],
        stages: vec![(v.shader.shader.top_level.clone(), STAGE_OBJECT), (f.top_level.clone(), STAGE_FRAGMENT)],
        vertex_slots: 0,
        mesh: false,
        mesh_threads: [1; 3],
        geometry: Some(g.config),
        colors: [P::WMTPixelFormatRGBA8Unorm.0, 0, 0, 0, 0, 0, 0, 0],
        depth: 0,
        stencil: 0,
        samples: 1,
    }))
}

/// Three rectangles over a cleared 64x64 target with `g`; the target's pixels.
fn draw_rects(b: &MetalBackend, g: &Arc<MetalGraphics>) -> Vec<u32> {
    use victory_metal::sys::{self, WMTPixelFormat as P, WMTResourceOptions as Storage, WMTScissorRect, WMTViewport};
    use victory_metal::texture::TextureDescriptor;
    use super::MetalOp;
    let _pool = victory_metal::Pool::new();
    let texture = b
        .device
        .new_texture(&TextureDescriptor {
            pixel_format: P::WMTPixelFormatRGBA8Unorm,
            width: 64,
            height: 64,
            usage: sys::WMTTextureUsage(1 | 4),
            options: Storage::WMTResourceStorageModePrivate,
            ..Default::default()
        })
        .unwrap();
    let target = Attachment { resource: 0x7e57_3001, _owner: None, texture: texture.clone(), pixel: P::WMTPixelFormatRGBA8Unorm.0, level: 0, slice: 0, width: 64, height: 64, samples: 1, companion: None, twin: None };
    let mut targets = Targets::default();
    targets.colors[0] = Some(target.clone());
    targets.finish();
    let stage = |bind, top: &TopLevel| StageBind { bind, top: top.bytes.clone(), tables: Vec::new(), heap: None, sampler_heap: None };
    let config = g.geometry.unwrap();
    let ops = vec![
        Arc::new(MetalOp::Clear(MetalClear { target, color: Some([0.0, 0.0, 0.0, 1.0]), depth: None, stencil: None, has_stencil: false, rects: Vec::new() })),
        Arc::new(MetalOp::Draw(MetalDraw {
            trace_inputs: Vec::new(),
            pso: g.clone(),
            targets: Arc::new(targets),
            stages: g.stages.iter().map(|(top, bind)| stage(*bind, top)).collect(),
            vertex: None,
            viewport: WMTViewport { originX: 0.0, originY: 0.0, width: 64.0, height: 64.0, znear: 0.0, zfar: 1.0 },
            scissor: WMTScissorRect { x: 0, y: 0, width: 64, height: 64 },
            blend: [1.0; 4],
            stencil_ref: 0,
            primitive: 3,
            kind: DrawKind::Geometry { draw: config.draw(9, 1, 0, 0, None).unwrap(), _index: None },
            after_barrier: false,
        })),
    ];
    assert!(b.run(&ops));
    let (buffer, ptr) = b.device.shared_buffer_mapped(&vec![0u8; 64 * 64 * 4]).unwrap();
    let cb = b.queue.command_buffer().unwrap();
    let mut blit = cb.blit_encoder().unwrap();
    blit.copy_from_texture_to_buffer(&texture, 0, 0, [0; 3], [64, 64, 1], &buffer, 0, 64 * 4, 64 * 64 * 4);
    blit.finish();
    super::submit_checked(&cb, &[], true, "prebuild test read").unwrap();
    // SAFETY: the copy completed; the buffer holds 64x64 words.
    unsafe { std::slice::from_raw_parts(ptr.cast::<u32>(), 64 * 64) }.to_vec()
}

/// Rectangle pipelines made on the prebuild workers (MSC and Metal on
/// several threads at once) draw exactly what one made at its first use on
/// this thread draws; a first use racing the workers finds or waits for
/// theirs; each key is made once. A shader MSC refuses (a vertex shader as
/// compute) caches `None` from a worker too.
#[test]
fn prebuilt_rect_pipelines_draw_identically() {
    victory_metal::require_metal!();
    let Some(dir) = fixtures() else {
        eprintln!("skipped: F37 rectangle fixtures not found (set F37_DXIL_DIR)");
        return;
    };
    let _pool = victory_metal::Pool::new();
    let b: &'static MetalBackend = Box::leak(Box::new(MetalBackend::new().unwrap()));
    let dir: &'static std::path::Path = Box::leak(dir.into_boxed_path());
    let builds: &'static [AtomicU32; 17] = Box::leak(Box::new([const { AtomicU32::new(0) }; 17]));
    let (reference, found) = b.graphics.get_or_build((0, true), || {
        builds[0].fetch_add(1, SeqCst);
        rect_pipeline(b, dir)
    });
    assert_eq!(found, Found::Fresh);
    let reference = reference.expect("the reference pipeline is made");
    let want = draw_rects(b, &reference);
    let lit = want.iter().filter(|&&p| p & 0x00ff_ffff != 0).count();
    assert_eq!(lit, 3 * 16 * 16, "three 16x16 rectangles");
    for k in 1..17usize {
        assert!(b.graphics.offer((k, true), || true, move || {
            builds[k].fetch_add(1, SeqCst);
            rect_pipeline(b, dir)
        }));
    }
    // A use racing the workers: waits for, finds, or makes the pipeline, once.
    let mut founds = Vec::new();
    for k in [1usize, 2, 16] {
        let (made, found) = b.graphics.get_or_build((k, true), || {
            builds[k].fetch_add(1, SeqCst);
            rect_pipeline(b, dir)
        });
        assert!(made.is_some());
        founds.push(found);
    }
    println!("racing uses: {founds:?}");
    // A conversion MSC refuses, on a worker.
    let refused = AtomicU32::new(0);
    let vs = std::fs::read(dir.join("vs_a.dxil")).unwrap();
    assert!(b.compute.offer(1, || true, move || {
        let made = b.device.compute_pipeline_dxil(&vs, &[], &[]);
        println!("vertex shader as compute: {:?}", made.as_ref().err());
        made.ok().map(|(pso, c)| Arc::new(super::MetalCompute { cost_ns: Default::default(), name: "vs as cs".into(), pso, threadgroup: c.threadgroup.map(u64::from), top_level: c.top_level }))
    }));
    assert!(drain(LONG), "the workers finished");
    let (cs, found) = b.compute.get_or_build(1, || {
        refused.fetch_add(1, SeqCst);
        None
    });
    assert!(cs.is_none() && found == Found::Ready && refused.load(SeqCst) == 0, "a refused prebuild is kept as None");
    for k in 1..17usize {
        assert_eq!(builds[k].load(SeqCst), 1, "key {k} made once");
        let (g, _) = b.graphics.get_or_build((k, true), || panic!("made again"));
        let g = g.expect("prebuilt pipeline");
        assert!(g.stages.iter().zip(&reference.stages).all(|(a, r)| a.0.bytes == r.0.bytes && a.1 == r.1), "same top levels");
        assert_eq!(draw_rects(b, &g), want, "key {k}: prebuilt pipeline draws identically");
    }
    println!("prebuild: {}", crate::backend::metal_prebuild::summary());
}

/// A frame package's pipelines (default f941), made one after another on
/// this thread and then on the prebuild workers, timed: compute from their
/// DXIL through Metal Shader Converter (no cached conversion), graphics from
/// their converted libraries (`package::draw::build_graphics`). The two must
/// agree pipeline by pipeline (made or refused, top levels, thread groups).
/// `VICTORY_FRAMEPKG=<dir>` picks the package; `VICTORY_PREBUILD_LIMIT=<n>`
/// the first n of each kind.
#[test]
#[ignore = "needs a frame package (VICTORY_FRAMEPKG)"]
fn package_pipelines_prebuilt_in_parallel() {
    use super::package::replay::{DefSource, Package};
    use super::package::draw;
    use std::time::Instant;
    let dir = std::env::var_os("VICTORY_FRAMEPKG").map(std::path::PathBuf::from).unwrap_or_else(|| {
        std::path::PathBuf::from(r"Z:\Users\aoody743\Documents\GTA VI\metal-backend\framepkg\framepkg-f000941-32")
    });
    if !dir.join("graphics.bin").exists() {
        eprintln!("skipped: no frame package (set VICTORY_FRAMEPKG)");
        return;
    }
    let limit = std::env::var("VICTORY_PREBUILD_LIMIT").ok().and_then(|v| v.parse().ok()).unwrap_or(usize::MAX);
    let pkg: &'static Package = Box::leak(Box::new(Package::open(&dir).unwrap()));
    let _pool = victory_metal::Pool::new();
    let b: &'static MetalBackend = Box::leak(Box::new(MetalBackend::new().unwrap()));
    let compute = |i: usize| -> Option<Arc<super::MetalCompute>> {
        let def = &pkg.pipelines[i];
        let Some(DefSource::Dxil { dxil, params, samplers, .. }) = &def.source else { return None };
        let (pso, mut c) = b.device.compute_pipeline_dxil(dxil, params, samplers).ok()?;
        b.bind_static_samplers(&mut c.top_level, params.len(), samplers).ok()?;
        Some(Arc::new(super::MetalCompute { cost_ns: Default::default(), name: def.name.clone(), pso, threadgroup: c.threadgroup.map(u64::from), top_level: c.top_level }))
    };
    let graphics = |i: usize| draw::build_graphics(b, &pkg.graphics[i]).ok().map(Arc::new);
    let nc = pkg.pipelines.iter().filter(|d| matches!(d.source, Some(DefSource::Dxil { .. }))).count().min(limit);
    let cs: Vec<usize> = (0..pkg.pipelines.len()).filter(|&i| matches!(pkg.pipelines[i].source, Some(DefSource::Dxil { .. }))).take(nc).collect();
    let gs: Vec<usize> = (0..pkg.graphics.len()).filter(|&i| pkg.graphics[i].source.is_some()).take(limit).collect();
    let rects = gs.iter().filter(|&&i| pkg.graphics[i].geometry.is_some()).count();
    println!("PREBUILD package {}: compute {} graphics {} (rectangle {rects})", dir.display(), cs.len(), gs.len());

    // One after another, as first uses on the title thread made them.
    let serial: &'static (Cache<usize, super::MetalCompute>, Cache<usize, MetalGraphics>) = Box::leak(Box::default());
    let t = Instant::now();
    for &i in &cs {
        serial.0.get_or_build(i, || compute(i));
    }
    let serial_compute = t.elapsed();
    let t = Instant::now();
    for &i in &gs {
        serial.1.get_or_build(i, || graphics(i));
    }
    let serial_graphics = t.elapsed();

    // On the workers.
    let pre: &'static (Cache<usize, super::MetalCompute>, Cache<usize, MetalGraphics>) = Box::leak(Box::default());
    let t = Instant::now();
    for &i in &cs {
        pre.0.offer(i, || true, move || compute(i));
    }
    for &i in &gs {
        pre.1.offer(i, || true, move || graphics(i));
    }
    assert!(drain(Duration::from_secs(600)));
    let parallel = t.elapsed();
    println!(
        "PREBUILD threads={} serial compute_ms={} graphics_ms={} total_ms={}; prebuilt total_ms={} ({:.1}x)",
        crate::backend::metal_prebuild::threads(),
        serial_compute.as_millis(),
        serial_graphics.as_millis(),
        (serial_compute + serial_graphics).as_millis(),
        parallel.as_millis(),
        (serial_compute + serial_graphics).as_secs_f64() / parallel.as_secs_f64().max(1e-9),
    );
    let (mut cmade, mut gmade) = (0, 0);
    for &i in &cs {
        let a = serial.0.get_or_build(i, || panic!()).0;
        let p = pre.0.get_or_build(i, || panic!("compute {i} not prebuilt")).0;
        assert_eq!(a.is_some(), p.is_some(), "compute {i}: made in both or neither");
        if let (Some(a), Some(p)) = (a, p) {
            assert_eq!((&a.top_level.bytes, a.threadgroup), (&p.top_level.bytes, p.threadgroup), "compute {i}");
            assert_eq!(a.top_level.layout_bytes(), p.top_level.layout_bytes(), "compute {i}");
            cmade += 1;
        }
    }
    for &i in &gs {
        let a = serial.1.get_or_build(i, || panic!()).0;
        let p = pre.1.get_or_build(i, || panic!("graphics {i} not prebuilt")).0;
        assert_eq!(a.is_some(), p.is_some(), "graphics {i}: made in both or neither");
        if let (Some(a), Some(p)) = (a, p) {
            assert!(a.stages.iter().zip(&p.stages).all(|(x, y)| x.0.bytes == y.0.bytes && x.1 == y.1), "graphics {i}: top levels");
            assert_eq!((a.colors, a.depth, a.stencil, a.samples, a.vertex_slots), (p.colors, p.depth, p.stencil, p.samples, p.vertex_slots), "graphics {i}");
            gmade += 1;
        }
    }
    println!("PREBUILD agree: compute made {cmade}/{} graphics made {gmade}/{}; {}", cs.len(), gs.len(), crate::backend::metal_prebuild::summary());
}
