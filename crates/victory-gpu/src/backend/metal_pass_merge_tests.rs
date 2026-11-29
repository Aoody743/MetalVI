//! `pass_merge`: which ops form a merged run, and that a merged run draws
//! what separate passes draw (Metal; run one at a time: the pass and command
//! buffer counts are process-wide).

use super::*;
use crate::backend::metal::{MetalBackend, diag};
use crate::backend::metal_draw::{Attachment, DrawKind, MetalClear, MetalDraw, MetalGraphics, MetalTexCopy};
use crate::backend::metal_texture::MetalTexture;
use victory_metal::render::{ColorDesc, DepthStencilDesc, RenderPipelineDesc};
use victory_metal::sys::{self, WMTPixelFormat as P};
use victory_metal::texture::TextureDescriptor;

#[test]
fn switches_parse() {
    assert!(!parse_on(None));
    assert!(!parse_on(Some("0")) && !parse_on(Some("off")) && !parse_on(Some("")));
    assert!(parse_on(Some("1")) && parse_on(Some("on")) && parse_on(Some(" on ")));
    assert_eq!(parse_cap(None), DEFAULT_DRAWS);
    assert_eq!(parse_cap(Some("junk")), DEFAULT_DRAWS);
    assert_eq!(parse_cap(Some("1")), 2);
    assert_eq!(parse_cap(Some("100000")), 1024);
    assert_eq!(parse_cap(Some("16")), 16);
}

#[test]
fn cap_halves_when_slow_and_grows_back_only_with_recover() {
    const SLOW: u64 = 25_000_000;
    let fast = SLOW / 4;
    // Over the limit: halved, not below 2, the count cleared, either way.
    assert_eq!(adapt(64, 64, 64, SLOW + 1, SLOW, 3, true), Adapt { cap: 32, fast_runs: 0 });
    assert_eq!(adapt(2, 64, 2, SLOW + 1, SLOW, 0, false), Adapt { cap: 2, fast_runs: 0 });
    // Without recover the cap only goes down (the old rule).
    for n in 0..10 {
        assert_eq!(adapt(8, 64, 8, 1, SLOW, n, false), Adapt { cap: 8, fast_runs: 0 });
    }
    // With it: four full runs in a row under a quarter double the cap.
    let mut a = Adapt { cap: 8, fast_runs: 0 };
    for i in 1..RECOVER_AFTER {
        a = adapt(a.cap, 64, a.cap, fast, SLOW, a.fast_runs, true);
        assert_eq!(a, Adapt { cap: 8, fast_runs: i });
    }
    a = adapt(a.cap, 64, a.cap, fast, SLOW, a.fast_runs, true);
    assert_eq!(a, Adapt { cap: 16, fast_runs: 0 });
    // A short run (fewer draws than the cap) neither counts nor resets.
    assert_eq!(adapt(16, 64, 5, 1, SLOW, 2, true), Adapt { cap: 16, fast_runs: 2 });
    // Over a quarter (under the limit) starts the count again.
    assert_eq!(adapt(16, 64, 16, fast + 1, SLOW, 3, true), Adapt { cap: 16, fast_runs: 0 });
    // Not above the configured cap.
    assert_eq!(adapt(48, 64, 48, 1, SLOW, RECOVER_AFTER - 1, true), Adapt { cap: 64, fast_runs: 0 });
    assert_eq!(adapt(64, 64, 64, 1, SLOW, 0, true), Adapt { cap: 64, fast_runs: 0 });
    // Down, then back up: slow at 64, four fast full runs at 32.
    let mut a = adapt(64, 64, 64, SLOW * 2, SLOW, 0, true);
    for _ in 0..RECOVER_AFTER {
        a = adapt(a.cap, 64, a.cap, 1_000, SLOW, a.fast_runs, true);
    }
    assert_eq!(a.cap, 64);
    assert!(parse_on(Some("on")) && !parse_on(None));
}

/// Two 4x4 R32Float colour textures (keys 2 and 3, DXGI R32_FLOAT) and one
/// depth texture (key 1, a D32_FLOAT companion), as attachments; pipelines
/// that add 0.25 and multiply by 2 (blending), without depth and with
/// depth (compare `always`, writing it or not).
struct Fixture {
    backend: &'static MetalBackend,
    color: Arc<MetalTexture>,
    other: Arc<MetalTexture>,
    color_at: Attachment,
    other_at: Attachment,
    depth_at: Attachment,
    add: Arc<MetalGraphics>,
    mul: Arc<MetalGraphics>,
    /// `add` with a depth attachment: writing depth, read-only.
    add_dw: Arc<MetalGraphics>,
    add_ro: Arc<MetalGraphics>,
    records: victory_metal::Buffer,
}

impl Fixture {
    fn new() -> Self {
        let backend: &'static MetalBackend = Box::leak(Box::new(MetalBackend::new().unwrap()));
        let make = |key: usize, format: u32| {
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
            desc.format = format;
            desc.sample_count = 1;
            let t = Arc::new(MetalTexture { companion: Default::default(), twin: None, texture, pixel: P::WMTPixelFormatR32Float, desc, mips: 1, slices: 1 });
            backend.textures.lock().unwrap().insert(key, Some(t.clone()));
            t
        };
        let _depth = make(1, 39);
        let color = make(2, 41);
        let other = make(3, 41);
        let depth_at = backend.attachment(1 as crate::object::This, 40, 0, 0, true).unwrap();
        let color_at = backend.attachment(2 as crate::object::This, 41, 0, 0, false).unwrap();
        let other_at = backend.attachment(3 as crate::object::This, 41, 0, 0, false).unwrap();
        let lib = backend
            .device
            .library_msl(
                "#include <metal_stdlib>\nusing namespace metal;\n\
                 vertex float4 vs(uint id [[vertex_id]]) { return float4(id == 1 ? 3 : -1, id == 2 ? 3 : -1, 0.5, 1); }\n\
                 fragment float4 fs_add() { return float4(0.25); }\n\
                 fragment float4 fs_mul() { return float4(2.0); }\n",
            )
            .unwrap();
        // One + One (add); Zero + SourceColor (multiply). `depth`: with a
        // depth attachment, writing it or not.
        let pipeline = |fs: &str, src: u8, dst: u8, name: &str, depth: Option<bool>| {
            let depth_format = if depth.is_some() { P::WMTPixelFormatDepth32Float.0 } else { 0 };
            let mut desc = RenderPipelineDesc { sample_count: 1, depth_format, ..Default::default() };
            desc.colors[0] = ColorDesc { pixel_format: P::WMTPixelFormatR32Float.0, blending: true, src_rgb: src, dst_rgb: dst, op_rgb: 0, src_alpha: src, dst_alpha: dst, op_alpha: 0, write_mask: 0xf };
            let pso = backend.device.render_pipeline_desc((&lib, "vs"), Some((&lib, fs)), &desc).unwrap();
            let depth_write = depth == Some(true);
            let dss = backend.device.depth_stencil_state(&DepthStencilDesc { depth_write, depth_compare: 7, ..Default::default() }).unwrap();
            let mut colors = [0; 8];
            colors[0] = P::WMTPixelFormatR32Float.0;
            Arc::new(MetalGraphics {
                cost_ns: 1.into(),
                name: name.into(),
                pso,
                dss,
                depth_write,
                stencil_write: false,
                raster: [0; 4],
                bias: [0.0; 3],
                stages: Vec::new(),
                vertex_slots: 0,
                mesh: false,
                mesh_threads: [0; 3],
                geometry: None,
                colors,
                depth: depth_format,
                stencil: 0,
                samples: 1,
            })
        };
        let add = pipeline("fs_add", 1, 1, "pass merge add", None);
        let mul = pipeline("fs_mul", 0, 2, "pass merge multiply", None);
        let add_dw = pipeline("fs_add", 1, 1, "pass merge add, depth written", Some(true));
        let add_ro = pipeline("fs_add", 1, 1, "pass merge add, depth read-only", Some(false));
        let records: Vec<u8> = [3u32, 1, 0, 0].iter().flat_map(|v| v.to_le_bytes()).collect();
        let records = backend.device.shared_buffer(&records).unwrap();
        backend.chunks().residency().add(&[records.handle()]);
        backend.chunks().residency().commit();
        Self { backend, color, other, color_at, other_at, depth_at, add, mul, add_dw, add_ro, records }
    }

    fn targets(&self, depth: bool) -> Arc<Targets> {
        let mut t = Targets { depth: depth.then(|| self.depth_at.clone()), ..Default::default() };
        t.colors[0] = Some(self.color_at.clone());
        t.finish();
        Arc::new(t)
    }

    /// An indirect (one record: 3 vertices) draw with `pso` into `targets`.
    fn draw(&self, pso: &Arc<MetalGraphics>, targets: &Arc<Targets>, after_barrier: bool) -> Arc<MetalOp> {
        Arc::new(MetalOp::Draw(MetalDraw {
            trace_inputs: Vec::new(),
            pso: pso.clone(),
            targets: targets.clone(),
            stages: Vec::new(),
            vertex: None,
            viewport: sys::WMTViewport { originX: 0.0, originY: 0.0, width: 4.0, height: 4.0, znear: 0.0, zfar: 1.0 },
            scissor: sys::WMTScissorRect { x: 0, y: 0, width: 4, height: 4 },
            blend: [0.0; 4],
            stencil_ref: 0,
            primitive: 3,
            kind: DrawKind::Indirect { records: self.records.clone(), records_offset: 0, records_va: 0, stride: 16, max: 1, count: None, count_va: None, index: None },
            after_barrier,
        }))
    }

    fn clear(target: &Attachment, color: Option<f64>, depth: Option<f32>, rects: Vec<victory_metal::clear_resolve::ClearRect>) -> Arc<MetalOp> {
        Arc::new(MetalOp::Clear(MetalClear { target: target.clone(), color: color.map(|c| [c; 4]), depth, stencil: None, has_stencil: false, rects }))
    }

    fn copy(&self) -> Arc<MetalOp> {
        Arc::new(MetalOp::Copy(MetalTexCopy {
            src: self.color.clone(),
            dst: self.other.clone(),
            whole: true,
            src_slice: 0,
            src_level: 0,
            src_origin: [0; 3],
            size: [4, 4, 1],
            dst_slice: 0,
            dst_level: 0,
            dst_origin: [0; 3],
        }))
    }

    /// The 16 floats of `t`.
    fn read(&self, t: &MetalTexture) -> Vec<f32> {
        let (out, cpu) = self.backend.device.shared_buffer_mapped(&[0u8; 1024]).unwrap();
        let cb = self.backend.queue.command_buffer().unwrap();
        let mut blit = cb.blit_encoder().unwrap();
        blit.copy_from_texture_to_buffer(&t.texture, 0, 0, [0; 3], [4, 4, 1], &out, 0, 256, 1024);
        blit.finish();
        cb.commit();
        cb.wait().unwrap();
        // SAFETY: inside the 1 KiB buffer, after completion.
        (0..16).map(|i| unsafe { cpu.add((i / 4) * 256 + (i % 4) * 4).cast::<f32>().read_unaligned() }).collect()
    }

    /// Runs `ops` on the old path with the switch as given: the colour
    /// texture afterwards, command buffers and render passes it took.
    fn run(&self, ops: &[Arc<MetalOp>], merge: bool) -> (Vec<f32>, u64, u64) {
        ON_FOR_TEST.store(if merge { 1 } else { 2 }, Ordering::Relaxed);
        let (b, p) = (diag::GPU_BUFFERS.load(Ordering::Relaxed), diag::RENDER_PASSES.load(Ordering::Relaxed));
        assert!(self.backend.run(ops), "run failed");
        let counts = (diag::GPU_BUFFERS.load(Ordering::Relaxed) - b, diag::RENDER_PASSES.load(Ordering::Relaxed) - p);
        ON_FOR_TEST.store(0, Ordering::Relaxed);
        (self.read(&self.color), counts.0, counts.1)
    }
}

/// Clear to 0.5, three draws adding 0.25, one multiplying by 2: 2.5 only in
/// this order. Off: a pass per op; on: one command buffer, one pass, the
/// clear its load action; the same texels. On the timeline the run is one
/// chunk.
#[test]
#[ignore = "requires Metal"]
fn same_target_draws_merge_into_one_pass() {
    let _pool = victory_metal::Pool::new();
    let f = Fixture::new();
    let t = f.targets(false);
    let ops = vec![
        Fixture::clear(&f.color_at, Some(0.5), None, Vec::new()),
        f.draw(&f.add, &t, false),
        f.draw(&f.add, &t, false),
        f.draw(&f.add, &t, false),
        f.draw(&f.mul, &t, false),
    ];
    assert_eq!(group_capped(&ops, 64), Group { len: 5, clears: 1, stop: Stop::Other });
    let (off, off_buffers, off_passes) = f.run(&ops, false);
    let folded = FOLDED.load(Ordering::Relaxed);
    let (on, on_buffers, on_passes) = f.run(&ops, true);
    println!("off: {off_buffers} command buffers, {off_passes} passes; on: {on_buffers}, {on_passes}");
    assert_eq!(off, vec![2.5; 16], "separate passes draw in order");
    assert_eq!(on, off, "the merged pass draws the same texels");
    assert_eq!((off_passes, on_passes), (5, 1), "a pass per op, then one");
    assert!(off_buffers >= 4, "each indirect draw alone off ({off_buffers})");
    assert_eq!(on_buffers, 1);
    assert_eq!(FOLDED.load(Ordering::Relaxed) - folded, 1, "the clear is the load action");

    // The timeline plans the same run as one merged chunk.
    ON_FOR_TEST.store(1, Ordering::Relaxed);
    assert_eq!(crate::backend::metal::exec_compute::chunk_plan(&ops, 256), (5, true));
    ON_FOR_TEST.store(2, Ordering::Relaxed);
    assert!(!crate::backend::metal::exec_compute::chunk_plan(&ops, 256).1);
    // And runs it as one command buffer (the clear folded on the encoder
    // thread too), drawing the same.
    ON_FOR_TEST.store(1, Ordering::Relaxed);
    let t = victory_metal::exec::Timeline::new(f.backend.device.clone(), victory_metal::exec::Config { max_segments_per_cb: 1, ..Default::default() }, victory_metal::exec::Hooks::default()).unwrap();
    for q in 0..2 {
        t.queue(q).add_residency_set(f.backend.chunks().residency());
    }
    let rings: Vec<_> = t.ring_buffers().iter().map(|r| r.handle()).collect();
    f.backend.chunks().residency().add(&rings);
    f.backend.chunks().residency().commit();
    let segs = crate::backend::metal::exec_compute::general_segments(f.backend, &ops, None);
    assert_eq!(segs.len(), 1, "one chunk");
    let folded = FOLDED.load(Ordering::Relaxed);
    t.submit(0, segs).unwrap();
    assert!(t.drain(std::time::Duration::from_secs(5)).unwrap(), "everything ran");
    assert!(t.stopped().is_none(), "{:?}", t.stopped());
    assert_eq!(FOLDED.load(Ordering::Relaxed) - folded, 1);
    assert_eq!(f.read(&f.color), vec![2.5; 16], "the timeline's merged pass draws the same");
    ON_FOR_TEST.store(0, Ordering::Relaxed);
}

/// Nothing that reads or writes the attachments between draws joins a run:
/// a copy from the colour target ends it, and so does a draw that may
/// sample depth (no depth writes) after draws that wrote it. A draw after
/// a title barrier, other targets and the cap end it too. Off and on still
/// draw the same.
#[test]
#[ignore = "requires Metal"]
fn merge_stops_at_an_attachment_read() {
    let _pool = victory_metal::Pool::new();
    let f = Fixture::new();
    let t = f.targets(false);
    let td = f.targets(true);
    let (add, mul) = (&f.add, &f.mul);
    // A copy reads the colour target between two draws: no run of two.
    let ops = vec![Fixture::clear(&f.color_at, Some(0.0), None, Vec::new()), f.draw(add, &t, false), f.copy(), f.draw(add, &t, false)];
    assert_eq!(group_capped(&ops[1..], 64).len, 0);
    assert_eq!(group_capped(&ops[3..], 64).len, 0);
    let (off, ..) = f.run(&ops, false);
    let (on, on_buffers, on_passes) = f.run(&ops, true);
    assert_eq!(off, vec![0.5; 16]);
    assert_eq!(on, off);
    assert_eq!(on_passes, 2, "the clear folds into the first draw's pass; the copy keeps the draws apart ({on_buffers} buffers)");
    assert_eq!(f.read(&f.other), vec![0.25; 16], "the copy saw the first draw only");

    // Depth: written by two draws, then read-only (may be sampled).
    let (dw, ro) = (&f.add_dw, &f.add_ro);
    let ops = vec![f.draw(dw, &td, false), f.draw(dw, &td, false), f.draw(ro, &td, false), f.draw(ro, &td, false)];
    assert_eq!(group_capped(&ops, 64), Group { len: 2, clears: 0, stop: Stop::DepthRead });
    assert_eq!(group_capped(&ops[2..], 64), Group { len: 2, clears: 0, stop: Stop::Other }, "read-only draws merge with each other");
    // A rectangle clear first (never folded): each run starts from 0.
    let zero = Fixture::clear(&f.color_at, Some(0.0), None, vec![victory_metal::clear_resolve::ClearRect { left: 0, top: 0, right: 4, bottom: 4 }]);
    let ops: Vec<_> = std::iter::once(zero.clone()).chain(ops).collect();
    let (off, ..) = f.run(&ops, false);
    let (on, _, on_passes) = f.run(&ops, true);
    assert_eq!(off, vec![1.0; 16]);
    assert_eq!(on, off);
    assert_eq!(on_passes, 3, "the rectangle clear, then split where depth may be read");
    // Read-only first, then a writer: fine (nothing written before is read).
    let ops = vec![f.draw(ro, &td, false), f.draw(dw, &td, false)];
    assert_eq!(group_capped(&ops, 64).len, 2);
    // Stencil: the same rule, only with a stencil attachment.
    let sw = Arc::new(MetalGraphics {
        cost_ns: 1.into(),
        name: "stencil writer".into(),
        pso: ro.pso.clone(),
        dss: ro.dss.clone(),
        depth_write: false,
        stencil_write: true,
        raster: ro.raster,
        bias: ro.bias,
        stages: Vec::new(),
        vertex_slots: 0,
        mesh: false,
        mesh_threads: [0; 3],
        geometry: None,
        colors: ro.colors,
        depth: ro.depth,
        stencil: 0,
        samples: 1,
    });
    let mut ts = (*td).clone();
    ts.stencil = true;
    let ts = Arc::new(ts);
    let ops = vec![f.draw(&sw, &ts, false), f.draw(ro, &ts, false)];
    assert_eq!(group_capped(&ops, 64), Group { len: 0, clears: 0, stop: Stop::Other }, "stencil written, then may be sampled: one draw each");
    assert_eq!(group_capped(&[f.draw(&sw, &ts, false), f.draw(&sw, &ts, false), f.draw(ro, &ts, false)], 64), Group { len: 2, clears: 0, stop: Stop::DepthRead });
    let ops = vec![f.draw(&sw, &td, false), f.draw(ro, &td, false)];
    assert_eq!(group_capped(&ops, 64).len, 2, "no stencil attachment: nothing to read back");

    // A title barrier, other targets, the cap.
    let ops = vec![f.draw(add, &t, true), f.draw(add, &t, false), f.draw(mul, &t, true), f.draw(add, &t, false)];
    assert_eq!(group_capped(&ops, 64), Group { len: 2, clears: 0, stop: Stop::Barrier }, "a barrier before the first draw does not matter");
    let ops = vec![f.draw(add, &t, false), f.draw(ro, &td, false)];
    assert_eq!(group_capped(&ops, 64).len, 0, "other targets: another pass");
    let ops = vec![f.draw(add, &t, false), f.draw(add, &t, false), f.draw(add, &t, false), f.draw(mul, &t, false)];
    assert_eq!(group_capped(&ops, 2), Group { len: 2, clears: 0, stop: Stop::Cap });
    let ops: Vec<_> = std::iter::once(zero).chain(ops).collect();
    let (off, ..) = f.run(&ops, false);
    let (on, _, on_passes) = f.run(&ops, true);
    assert_eq!(off, vec![1.5; 16]);
    assert_eq!(on, off);
    assert_eq!(on_passes, 2, "the rectangle clear, then 4 draws in one pass at the default cap");
}

/// Which clears fold: whole-view, of an attachment of the run, one per
/// attachment; a depth clear into the depth attachment. A rectangle clear,
/// a clear of another texture or a second clear of the same attachment
/// does not (the run then starts at the draws).
#[test]
#[ignore = "requires Metal"]
fn clears_fold_into_the_load_action() {
    let _pool = victory_metal::Pool::new();
    let f = Fixture::new();
    let t = f.targets(false);
    let td = f.targets(true);
    let d = f.draw(&f.add, &t, false);
    let dd = f.draw(&f.add_ro, &td, false);
    let rect = vec![victory_metal::clear_resolve::ClearRect { left: 0, top: 0, right: 2, bottom: 2 }];
    let g = |ops: Vec<Arc<MetalOp>>| group_capped(&ops, 64);
    assert_eq!(g(vec![Fixture::clear(&f.color_at, Some(1.0), None, Vec::new()), d.clone()]), Group { len: 2, clears: 1, stop: Stop::Other });
    assert_eq!(g(vec![Fixture::clear(&f.color_at, Some(1.0), None, rect.clone()), d.clone(), d.clone()]).len, 0);
    assert_eq!(g(vec![Fixture::clear(&f.other_at, Some(1.0), None, Vec::new()), d.clone(), d.clone()]).len, 0);
    assert_eq!(g(vec![Fixture::clear(&f.color_at, Some(1.0), None, Vec::new()), Fixture::clear(&f.color_at, Some(0.0), None, Vec::new()), d.clone()]).len, 0);
    assert_eq!(g(vec![Fixture::clear(&f.depth_at, None, None, Vec::new()), dd.clone()]).len, 0, "a clear of nothing");
    assert_eq!(
        g(vec![Fixture::clear(&f.color_at, Some(1.0), None, Vec::new()), Fixture::clear(&f.depth_at, None, Some(0.0), Vec::new()), dd.clone()]),
        Group { len: 3, clears: 2, stop: Stop::Other }
    );
    assert_eq!(g(vec![Fixture::clear(&f.depth_at, None, Some(0.0), Vec::new()), d.clone()]).len, 0, "no depth attachment");

    // On the GPU: a colour clear and a depth clear folded, then two
    // read-only draws (compare `always`).
    // Merged first: the depth texture's colour side has not been cleared yet.
    let ops = vec![Fixture::clear(&f.color_at, Some(0.75), None, Vec::new()), Fixture::clear(&f.depth_at, None, Some(0.25), Vec::new()), dd.clone(), dd];
    let depth = f.backend.texture_for(1 as crate::object::This).unwrap();
    assert_eq!(f.read(&depth), vec![0.0; 16]);
    let folded = FOLDED.load(Ordering::Relaxed);
    let (on, on_buffers, on_passes) = f.run(&ops, true);
    assert_eq!(FOLDED.load(Ordering::Relaxed) - folded, 2);
    // The cleared depth reached the depth texture's colour side (companion store).
    assert_eq!(f.read(&depth), vec![0.25; 16], "the folded depth clear was stored back");
    let (off, ..) = f.run(&ops, false);
    assert_eq!(off, vec![1.25; 16]);
    assert_eq!(on, off);
    assert_eq!((on_buffers, on_passes), (1, 1));
}

/// `observe` on merged command buffers: a slow one halves the cap; with
/// `VICTORY_METAL_PASS_MERGE_RECOVER` fast full ones grow it back to the
/// configured cap, and without it they do not. Not merged (a copy among
/// the draws) changes nothing.
#[test]
#[ignore = "requires Metal"]
fn observed_merged_command_buffers_adapt_the_cap() {
    let _pool = victory_metal::Pool::new();
    let f = Fixture::new();
    let t = f.targets(false);
    let run = |n: usize| -> Vec<Arc<MetalOp>> { (0..n).map(|_| f.draw(&f.add, &t, false)).collect() };
    ON_FOR_TEST.store(1, Ordering::Relaxed);
    set_max_for_test(16);
    set_cap_for_test(16);
    RECOVER_FOR_TEST.store(2, Ordering::Relaxed);
    observe(&run(16), 30_000_000);
    assert_eq!(cap(), 8, "a slow merged command buffer halves the cap");
    for _ in 0..8 {
        observe(&run(8), 1_000_000);
    }
    assert_eq!(cap(), 8, "without recover the cap stays down");
    RECOVER_FOR_TEST.store(1, Ordering::Relaxed);
    let mut not_merged = run(8);
    not_merged.insert(4, f.copy());
    for _ in 0..8 {
        observe(&not_merged, 1_000_000);
    }
    assert_eq!(cap(), 8, "only merged command buffers count");
    for _ in 0..RECOVER_AFTER {
        observe(&run(8), 1_000_000);
    }
    assert_eq!(cap(), 16, "four fast full runs double it");
    for _ in 0..RECOVER_AFTER {
        observe(&run(16), 1_000_000);
    }
    assert_eq!(cap(), 16, "not above the configured cap");
    observe(&run(16), 30_000_000);
    assert_eq!(cap(), 8, "slow halves it again");
    RECOVER_FOR_TEST.store(0, Ordering::Relaxed);
    ON_FOR_TEST.store(0, Ordering::Relaxed);
    set_max_for_test(0);
    set_cap_for_test(DEFAULT_DRAWS);
}
