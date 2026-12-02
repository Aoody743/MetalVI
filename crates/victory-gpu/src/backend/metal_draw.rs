//! P2: the title's draws on Metal (`VICTORY_METAL_DRAW=1`, with
//! `VICTORY_METAL=compute`).
//!
//! For now the draws are recorded on Metal *as well as* on the D3D12 path
//! (which still shows the picture): what Metal draws goes into its own
//! copies of the title's render targets, and is read back now and then
//! (`VICTORY_METAL_CAPTURE_EVERY`) so it can be compared with the D3D12
//! picture. Presenting from Metal comes once the two agree.
//!
//! - Pipelines: each title graphics pipeline's stages through Metal Shader
//!   Converter (disk-cached), the fixed-function state from F7's map, made
//!   on first use and kept per pipeline (as compute pipelines are).
//! - Recording (`draw.rs` `metal_draw`): everything resolved at record
//!   time, as for dispatches: per stage its top-level argument buffer, its
//!   one-view tables and the heap slots it reads; the targets as Metal
//!   textures; viewport, scissor, blend factor, stencil reference; the
//!   index buffer as a window of title memory (zero copy).
//! - Replay (`metal.rs` `run`): in list order with the dispatches;
//!   consecutive draws to the same targets share one render pass. Targets
//!   load and store (D3D12 keeps their contents); a clear is a pass of its
//!   own that clears.

use std::sync::Arc;

use victory_metal::Buffer;
use victory_metal::ir::{DescriptorEntry, TopLevel};
use victory_metal::render::{DepthStencilDesc, DepthStencilState, RenderPipeline, StencilFace};
use victory_metal::sys;
use victory_metal::texture::Texture;

use super::metal::{MetalBackend, convert_cached, render_desc, root_params, static_samplers};
use super::metal_phase::{self, Phase};
use super::metal_render_map as map;
use crate::object::This;
use crate::pipeline::host::HostPipeline;
use crate::state::{Rect, Viewport};

/// Whether draws are recorded on Metal too: `VICTORY_METAL_DRAW=1`, or
/// unset where Metal is the default path ([`super::metal_defaults`]); never
/// without Metal compute.
pub(crate) fn draws_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        super::metal::mode() == super::metal::Mode::Compute
            && super::metal_defaults::flag(
                std::env::var("VICTORY_METAL_DRAW").ok().as_deref(),
                super::metal_defaults::metal_by_default(),
            )
    }) && !DRAWS_BROKEN.load(std::sync::atomic::Ordering::Relaxed)
}

/// `VICTORY_METAL_RECTS=triangles` (experiment): rectangles drawn as their
/// first triangle, without MSC's geometry emulation.
pub(crate) fn rects_as_triangles() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_METAL_RECTS").is_ok_and(|v| v == "triangles"))
}

/// The console's rectangle topology type (`pipeline::host`).
const RECTANGLE_TYPE: i32 = 19;

/// Whether the draws of host pipeline `p` will ask for its rectangle-emulation
/// variant (a prediction for the prebuild: the draw's own topology decides,
/// see `draw.rs` `metal_draw`): a pipeline made for the console's rectangles.
pub(crate) fn draws_rects(p: &HostPipeline) -> bool {
    !p.mesh && !rects_as_triangles() && p.metal_input.as_ref().is_some_and(|i| i.primitive_topology_type == RECTANGLE_TYPE)
}

/// Set when a submission with draws faulted on the GPU: Metal then ignores
/// the process's submissions for a while, compute too, so draws stop.
pub(crate) static DRAWS_BROKEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// A title graphics pipeline made on Metal.
pub(crate) struct MetalGraphics {
    pub(crate) cost_ns: std::sync::atomic::AtomicU64,
    /// The title pipeline's shaders, for reports.
    pub(crate) name: String,
    pub(crate) pso: RenderPipeline,
    pub(crate) dss: DepthStencilState,
    pub(crate) depth_write: bool,
    /// The stencil test is on and may change the stencil
    /// ([`stencil_writes`]): a draw that may sample the stencil after it
    /// does not share its render pass (`pass_merge`).
    pub(crate) stencil_write: bool,
    /// Fill, cull, depth clip, winding (Metal values).
    pub(crate) raster: [u8; 4],
    /// Depth bias, slope scale, clamp.
    pub(crate) bias: [f32; 3],
    /// Per stage (in the host pipeline's order): its empty top level and
    /// where it binds (0 vertex, 1 fragment, 2 mesh).
    pub(crate) stages: Vec<(TopLevel, u8)>,
    /// Resident vertex-buffer slots required by the synthesized stage-in.
    pub(crate) vertex_slots: u32,
    pub(crate) mesh: bool,
    pub(crate) mesh_threads: [u64; 3],
    /// Non-none when compiled as a triangle-list geometry-emulation pipeline (for RECTANGLES).
    pub(crate) geometry: Option<victory_metal::msc::GeometryConfig>,
    /// What its targets must be (Metal pixel formats; 0 none) and their
    /// sample count.
    pub(crate) colors: [u32; 8],
    pub(crate) depth: u32,
    pub(crate) stencil: u32,
    pub(crate) samples: u8,
}

/// Whether depth-stencil state `d` may change the stencil: the test is on,
/// some write-mask bit is set and some operation of a face is not Keep (0).
pub(crate) fn stencil_writes(d: &DepthStencilDesc) -> bool {
    let face = |f: &victory_metal::render::StencilFace| f.write_mask != 0 && (f.stencil_fail != 0 || f.depth_fail != 0 || f.pass != 0);
    d.stencil && (face(&d.front) || face(&d.back))
}

pub(crate) const STAGE_VERTEX: u8 = 0;
pub(crate) const STAGE_FRAGMENT: u8 = 1;
pub(crate) const STAGE_MESH: u8 = 2;
pub(crate) const STAGE_OBJECT: u8 = 3;

/// Dual-source blend factors (Metal 15..=18) as their first-source kind: a
/// pixel shader that does not write the second output (MSC gives it none)
/// cannot be made with them.
fn single_source(f: u8) -> u8 {
    match f {
        15 => 2,
        16 => 3,
        17 => 4,
        18 => 5,
        f => f,
    }
}

impl MetalBackend {
    /// The Metal pipeline of title graphics pipeline `key` (normal or rectangle-emulation), made on first use.
    pub(crate) fn graphics_pipeline(&self, key: usize, p: &HostPipeline, rects: bool) -> Option<Arc<MetalGraphics>> {
        let (made, found) = self.graphics.get_or_build((key, rects), || self.build_graphics(p, rects));
        if found == super::metal_prebuild::Found::Fresh && self.graphics.offered(&(key, !rects)) {
            super::metal_prebuild::note_mispredicted();
        }
        made
    }

    /// Makes the Metal pipeline of a graphics pipeline (at its first use or
    /// on a prebuild worker): timed, logged if refused, its source kept for
    /// frame packages.
    pub(crate) fn build_graphics(&self, p: &HostPipeline, rects: bool) -> Option<Arc<MetalGraphics>> {
        let started = std::time::Instant::now();
        let made = {
            let _split = super::metal_split::scope(super::metal_split::B::Compile);
            self.make_graphics(p, rects)
        };
        compile_timing::note(if rects { 2 } else if p.mesh { 1 } else { 0 }, started.elapsed(), &p.name);
        super::metal_archive::tick();
        if made.is_err() {
            dump_failed(p);
        }
        if let Err(e) = &made {
            static SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            if SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 32 {
                tracing::warn!(pipeline = %p.name, rects, error = %e, "no Metal pipeline for a graphics pipeline");
            }
        }
        let made = made.ok().map(Arc::new);
        super::metal::package::draw::note_graphics(&made, p, rects);
        super::metal_trace::note_pipeline(p);
        made
    }

    fn vertex_inputs<'a>(
        input: &'a map::PipelineStateInput,
        p: &HostPipeline,
        vertex_slots: &mut u32,
    ) -> Result<Vec<victory_metal::msc::VertexInput<'a>>, String> {
        use victory_metal::msc::{VERTEX_TABLE_SLOTS, VertexInput};
        if input.elements.is_empty() {
            return Ok(Vec::new());
        }
        if input.elements.len() != p.inputs.len() {
            return Err("Metal vertex layout disagrees with resolved host layout".into());
        }
        let mut elements = Vec::with_capacity(input.elements.len());
        for (source, resolved) in input.elements.iter().zip(&p.inputs) {
            if source.input_slot as usize >= VERTEX_TABLE_SLOTS
                || !matches!(source.slot_class, 0 | 1)
                || crate::resource::element(resolved.format).is_none()
            {
                return Err("unsupported Metal vertex input".into());
            }
            *vertex_slots |= 1u32 << source.input_slot;
            elements.push(VertexInput {
                semantic: &source.semantic_name,
                semantic_index: source.semantic_index,
                format: resolved.format,
                slot: source.input_slot,
                offset: resolved.offset,
                instance_step_rate: resolved.per_instance.then_some(source.instance_step_rate),
            });
        }
        Ok(elements)
    }

    fn make_graphics(&self, p: &HostPipeline, rects: bool) -> Result<MetalGraphics, String> {
        use victory_metal::msc::{Stage, convert_vertex_with_stage_in};
        let input = p.metal_input.as_ref().ok_or("no graphics state kept")?;
        let m = map::map_pipeline_state(input);
        map::check_integer_blending(&m.color)?;
        let _pool = victory_metal::Pool::new();
        let mut stages = Vec::new();
        let mut vertex = None;
        let mut fragment = None;
        let mut mesh = None;
        let mut stage_in = None;
        let mut geometry_config = None;
        let mut vertex_slots = 0;
        let mut mesh_threads = [1u64; 3];
        if rects {
            if p.mesh {
                return Err("mesh pipeline cannot draw rectangles".into());
            }
            let vs_stage = p.stages.iter().find(|s| s.shader.stage == "vertex").ok_or("no vertex stage for rectangles")?;
            let ps_stage = p.stages.iter().find(|s| s.shader.stage == "pixel");
            let vs_host = &vs_stage.translated().host;
            let t_pixel = std::time::Instant::now();
            let ps_host = match ps_stage {
                Some(s) => Some(&s.shader.rect_translated().ok_or("pixel shader does not translate")?.host),
                None => None,
            };
            compile_timing::part(2, t_pixel.elapsed());
            let t_conv = std::time::Instant::now();
            let gs_dxil = victory_shader::emit::rect_list_gs(&vs_host.dxil, ps_host.map(|h| &h.dxil[..]))
                .map_err(|e| format!("rect_list_gs: {e}"))?;
            let elements = Self::vertex_inputs(input, p, &mut vertex_slots)?;
            let vs_params = root_params(vs_host);
            let vs_samplers = static_samplers(vs_host);
            let v = rect_conv::vertex(&vs_host.dxil, &vs_params, &vs_samplers, &elements)?;
            let mut v_top = v.shader.shader.top_level.clone();
            self.bind_static_samplers(&mut v_top, vs_params.len(), &vs_samplers)?;
            let g = rect_conv::geometry(&gs_dxil, v.vertex_output_size)?;
            compile_timing::part(0, t_conv.elapsed());
            let t_lib = std::time::Instant::now();
            // Shared library objects: victorymetal then specializes a vertex
            // shader's object function once for all pixel shaders it meets.
            let olib = self.device.library_shared(&v.shader.shader.metallib).map_err(|e| e.to_string())?;
            let sin = self.device.library_shared(&v.shader.stage_in).map_err(|e| e.to_string())?;
            let mlib = self.device.library_shared(&g.shader.metallib).map_err(|e| e.to_string())?;
            compile_timing::part(1, t_lib.elapsed());
            let t_frag = std::time::Instant::now();
            let mut f = ps_host.map(|h| convert_cached(h, Stage::Fragment)).transpose()?;
            if let (Some(h), Some(c)) = (ps_host, &mut f) {
                self.bind_static_samplers(&mut c.top_level, root_params(h).len(), &static_samplers(h))?;
            }
            let flib = f.as_ref().map(|c| self.device.library_shared(&c.metallib).map_err(|e| e.to_string())).transpose()?;
            compile_timing::part(3, t_frag.elapsed());
            for s in &p.stages {
                match s.shader.stage {
                    "vertex" => stages.push((v_top.clone(), STAGE_OBJECT)),
                    "pixel" => {
                        if let Some(c) = &f {
                            stages.push((c.top_level.clone(), STAGE_FRAGMENT));
                        }
                    }
                    other => return Err(format!("{other} stage")),
                }
            }
            vertex = Some((olib, v.shader.shader.entry.clone()));
            mesh = Some((mlib, g.shader.entry.clone()));
            stage_in = Some(sin);
            if let (Some(lib), Some(c)) = (flib, f) {
                fragment = Some((lib, c.entry));
            }
            geometry_config = Some(g.config);
        } else {
            for s in &p.stages {
                let (stage, bind) = match s.shader.stage {
                    "vertex" => (Stage::Vertex, STAGE_VERTEX),
                    "pixel" => (Stage::Fragment, STAGE_FRAGMENT),
                    "mesh" => (Stage::Mesh, STAGE_MESH),
                    other => return Err(format!("{other} stage")),
                };
                let host = &s.translated().host;
                let params = root_params(host);
                let samplers = static_samplers(host);
                let mut c = if stage == Stage::Vertex && !input.elements.is_empty() {
                    let elements = Self::vertex_inputs(input, p, &mut vertex_slots)?;
                    // Kept with this graphics pipeline's layout, never in the
                    // cache for ordinary vertex shaders.
                    let compiled = convert_vertex_with_stage_in(&host.dxil, &params, &samplers, &elements)
                        .map_err(|e| e.to_string())?;
                    stage_in = Some(self.device.library(&compiled.stage_in).map_err(|e| e.to_string())?);
                    compiled.shader
                } else {
                    convert_cached(host, stage)?
                };
                self.bind_static_samplers(&mut c.top_level, params.len(), &samplers)?;
                let lib = self.device.library(&c.metallib).map_err(|e| e.to_string())?;
                stages.push((c.top_level.clone(), bind));
                match bind {
                    STAGE_VERTEX => vertex = Some((lib, c.entry)),
                    STAGE_FRAGMENT => fragment = Some((lib, c.entry)),
                    _ => {
                        if c.threadgroup.contains(&0) {
                            tracing::warn!(pipeline = %p.name, threadgroup = ?c.threadgroup, "Metal: mesh shader has zero threadgroup dimension");
                        }
                        mesh_threads = c.threadgroup.map(|t| u64::from(t.max(1)));
                        mesh = Some((lib, c.entry));
                    }
                }
            }
        }
        let mut desc = render_desc(&m);
        // `VICTORY_METAL_DEBUG_FRAGMENT=<text>` (diagnosis): pipelines whose
        // name contains <text> draw solid magenta instead of their pixel
        // shader, telling a draw that rasterises nothing from one whose
        // pixel shader writes zeros.
        if let Ok(want) = std::env::var("VICTORY_METAL_DEBUG_FRAGMENT")
            && !want.is_empty()
            && p.name.contains(&want)
            && fragment.is_some()
        {
            const DEBUG_MSL: &str = "#include <metal_stdlib>\nusing namespace metal;\nfragment float4 debug_fs() { return float4(1.0, 0.0, 1.0, 1.0); }\n";
            match self.device.library_msl(DEBUG_MSL) {
                Ok(lib) => {
                    tracing::warn!(pipeline = %p.name, "Metal: debug fragment (solid magenta) in place of the pixel shader");
                    // Its bindings stay: extra fragment buffers are harmless.
                    fragment = Some((lib, "debug_fs".to_string()));
                }
                Err(e) => tracing::warn!(error = %e, "Metal: the debug fragment did not compile"),
            }
        }
        // `VICTORY_METAL_LOG_PIPELINE=<text>`: the colour state of pipelines
        // whose name contains <text>.
        if let Ok(want) = std::env::var("VICTORY_METAL_LOG_PIPELINE")
            && !want.is_empty()
            && p.name.contains(&want)
        {
            tracing::info!(pipeline = %p.name, color0 = ?desc.colors[0], color1 = ?desc.colors[1], "Metal: pipeline colour state");
        }
        let frag = fragment.as_ref().map(|(l, n)| (l, n.as_str()));
        let make = |desc: &victory_metal::render::RenderPipelineDesc| match (geometry_config, &vertex, &mesh, &stage_in) {
            (Some(cfg), Some((vl, vn)), Some((ml, mn)), Some(sin)) => {
                self.device.geometry_render_pipeline_desc((vl, vn), (ml, mn), sin, frag, desc, cfg)
            }
            (None, Some((l, n)), _, Some(stage_in)) => self.device.render_pipeline_stage_in((l, n), frag, desc, stage_in),
            (None, Some((l, n)), _, None) => self.device.render_pipeline_desc((l, n), frag, desc),
            (None, None, Some((l, n)), None) => self.device.mesh_render_pipeline_desc((l, n), frag, desc),
            _ => Err(victory_metal::Error("no vertex or mesh stage".into())),
        };
        let t_pso = std::time::Instant::now();
        let made = make(&desc);
        if geometry_config.is_some() {
            compile_timing::part(4, t_pso.elapsed());
        }
        let pso = match made {
            Ok(pso) => pso,
            Err(e) if e.to_string().contains("index(1)") => {
                for c in &mut desc.colors {
                    c.src_rgb = single_source(c.src_rgb);
                    c.dst_rgb = single_source(c.dst_rgb);
                    c.src_alpha = single_source(c.src_alpha);
                    c.dst_alpha = single_source(c.dst_alpha);
                }
                make(&desc).map_err(|e| e.to_string())?
            }
            Err(e) => return Err(e.to_string()),
        };
        let face = |f: &map::StencilMap| StencilFace {
            compare: f.compare as u64 as u8,
            stencil_fail: f.stencil_fail as u64 as u8,
            depth_fail: f.depth_fail as u64 as u8,
            pass: f.depth_pass as u64 as u8,
            read_mask: f.read_mask,
            write_mask: f.write_mask,
        };
        let ds = &m.depth_stencil;
        let ds_desc = DepthStencilDesc {
                depth_compare: ds.depth_compare as u64 as u8,
                depth_write: ds.depth_write,
                stencil: input.depth_stencil.stencil_enable,
                front: face(&ds.front),
                back: face(&ds.back),
            };
        let stencil_write = stencil_writes(&ds_desc);
        let dss = self
            .depth_stencil(&ds_desc)
            .ok_or("no depth-stencil state")?;
        let r = &m.raster;
        Ok(MetalGraphics {
            cost_ns: Default::default(),
            name: p.name.clone(),
            pso,
            dss,
            depth_write: ds.depth_write,
            stencil_write,
            vertex_slots,
            raster: [
                r.fill.map_or(0, |v| v as u64 as u8),
                r.cull.map_or(0, |v| v as u64 as u8),
                r.depth_clip_mode as u64 as u8,
                r.winding as u64 as u8,
            ],
            bias: [r.depth_bias.depth_bias as f32, r.depth_bias.slope_scale, r.depth_bias.clamp],
            stages,
            mesh: mesh.is_some() && geometry_config.is_none(),
            mesh_threads,
            geometry: geometry_config,
            colors: desc.colors.map(|c| c.pixel_format),
            depth: desc.depth_format,
            stencil: desc.stencil_format,
            samples: desc.sample_count.max(1),
        })
    }

    /// A depth-stencil state, one per description.
    pub(crate) fn depth_stencil(&self, desc: &DepthStencilDesc) -> Option<DepthStencilState> {
        let mut known = self.depth_stencils.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(s) = known.get(desc) {
            return Some(s.clone());
        }
        let s = self.device.depth_stencil_state(desc).ok()?;
        known.insert(*desc, s.clone());
        Some(s)
    }

    /// The attachment for a render target or depth view of title texture
    /// `resource` in DXGI format `format` at `level`/`slice`: its Metal
    /// texture, or a view of it in that format when Metal allows one.
    pub(crate) fn attachment(&self, resource: This, format: u32, level: u32, slice: u32, depth: bool) -> Option<Attachment> {
        let t = self.texture_for(resource)?;
        if level >= t.mips || slice >= t.slices.max(1) {
            return None;
        }
        let pixel = super::metal_texture::view_format(&t, format);
        if depth && !super::metal_texture::is_depth_pixel(t.pixel.0)
            && let Some(companion) = t.depth_companion(&self.device, format)
        {
            return Some(Attachment {
                resource: resource as usize,
                _owner: Some(t.clone()),
                texture: companion.texture.clone(),
                pixel: companion.texture.pixel_format().0,
                level: level as u16,
                slice: slice as u16,
                width: (companion.texture.width() as u32 >> level).max(1),
                height: (companion.texture.height() as u32 >> level).max(1),
                samples: 1,
                companion: Some(companion),
                twin: None,
            });
        }
        // A depth view needs a depth format and a target view a colour one
        // (the other way round is a GPU fault, not an error).
        if super::metal_texture::is_depth_pixel(pixel.0) != depth {
            static SEEN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 8 {
                tracing::warn!(pixel = pixel.0, depth, format, "Metal: an attachment of the wrong kind of format, left out");
            }
            return None;
        }
        let texture = if pixel == t.pixel {
            t.texture.clone()
        } else {
            let key = (resource as usize, pixel.0);
            let mut views = self.target_views.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(v) = views.get(&key) {
                v.clone()
            } else {
                let _pool = victory_metal::Pool::new();
                let mut id = 0u64;
                // SAFETY: a live texture; every level and slice, its own type.
                let view = unsafe {
                    sys::MTLTexture_newTextureView(
                        t.texture.handle(),
                        pixel,
                        super::metal_texture::base_type(&t),
                        0,
                        t.mips as u16,
                        0,
                        t.slices.max(1) as u16,
                        super::metal_texture::identity(),
                        &mut id,
                    )
                };
                let view = Texture::from_object(victory_metal::Object::adopt(view)?);
                views.insert(key, view.clone());
                view
            }
        };
        let width = (t.desc.width as u32 >> level).max(1);
        let height = (t.desc.height.max(1) >> level).max(1);
        Some(Attachment { resource: resource as usize, _owner: Some(t.clone()), texture, pixel: pixel.0, level: level as u16, slice: slice as u16, width, height, samples: t.desc.sample_count.max(1) as u8, companion: None, twin: if depth { t.twin.clone() } else { None } })
    }
}

/// One render target or depth attachment.
#[derive(Clone)]
pub(crate) struct Attachment {
    pub(crate) _owner: Option<std::sync::Arc<super::metal_texture::MetalTexture>>,
    /// The title resource it is a view of (for captures).
    pub(crate) resource: usize,
    pub(crate) texture: Texture,
    /// Its Metal pixel format.
    pub(crate) pixel: u32,
    pub(crate) level: u16,
    pub(crate) slice: u16,
    /// Size of that level.
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) samples: u8,
    pub(crate) companion: Option<super::metal_depth::DepthCompanion>,
    /// The twins of a depth-stencil texture shaders write: given to the
    /// texture before the pass, given what the pass wrote after.
    pub(crate) twin: Option<std::sync::Arc<super::metal_depth::StencilTwin>>,
}

impl Attachment {
    pub(crate) fn same(&self, o: &Attachment) -> bool {
        self.texture.handle() == o.texture.handle() && self.level == o.level && self.slice == o.slice
    }
}

/// The targets of a run of draws.
#[derive(Clone, Default)]
pub(crate) struct Targets {
    pub(crate) colors: [Option<Attachment>; 8],
    pub(crate) depth: Option<Attachment>,
    /// The depth texture has a stencil plane (it is also the stencil
    /// attachment).
    pub(crate) stencil: bool,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) samples: u8,
}

impl Targets {
    /// Whether draws to `self` and `o` can share a render pass.
    pub(crate) fn same(&self, o: &Targets) -> bool {
        let eq = |a: &Option<Attachment>, b: &Option<Attachment>| match (a, b) {
            (None, None) => true,
            (Some(a), Some(b)) => a.same(b),
            _ => false,
        };
        self.colors.iter().zip(&o.colors).all(|(a, b)| eq(a, b)) && eq(&self.depth, &o.depth)
    }

    /// Whether pipeline `g` can draw into these targets (formats and sample
    /// counts as Metal requires them; a mismatch is a GPU fault, not an
    /// error).
    pub(crate) fn fit(&self, g: &MetalGraphics) -> bool {
        // Exactly what the pipeline was made for, as D3D12 also requires: a
        // pass attachment the pipeline has no format for (or the other way
        // round) is a Metal validation error, undefined without the layer.
        let colors = self.colors.iter().zip(&g.colors).all(|(t, &f)| t.as_ref().map_or(0, |t| t.pixel) == f);
        let depth = self.depth.as_ref().map_or(0, |d| d.pixel) == g.depth;
        let stencil = if self.stencil { self.depth.as_ref().map_or(0, |d| d.pixel) } else { 0 } == g.stencil;
        colors && depth && stencil && self.samples.max(1) == g.samples.max(1)
    }

    /// Fills in the size and sample count from the attachments (the
    /// smallest size: D3D12 draws into the intersection).
    pub(crate) fn finish(&mut self) {
        let all = self.colors.iter().flatten().chain(self.depth.iter());
        let (mut w, mut h, mut s) = (u32::MAX, u32::MAX, 1);
        for a in all {
            w = w.min(a.width);
            h = h.min(a.height);
            s = a.samples;
        }
        if w == u32::MAX {
            (w, h) = (0, 0);
        }
        (self.width, self.height, self.samples) = (w, h, s);
    }
}

/// One stage's bindings for a draw (as a dispatch's).
pub(crate) struct StageBind {
    /// 0 vertex, 1 fragment, 2 mesh.
    pub(crate) bind: u8,
    pub(crate) top: Vec<u8>,
    pub(crate) tables: Vec<(u32, DescriptorEntry)>,
    pub(crate) heap: Option<Buffer>,
    pub(crate) sampler_heap: Option<Buffer>,
}

/// A draw as the title asks for it (before the index buffer is found).
#[derive(Clone, Copy, Debug)]
pub(crate) enum DrawKindIn {
    Vertices { count: u32, instances: u32, first: u32, first_instance: u32 },
    Indexed { count: u32, instances: u32, first: u32, base: i32, first_instance: u32 },
    Mesh { groups: u32 },
    /// ExecuteIndirect draws: `max` records `stride` bytes apart at title
    /// address `records`, the count at `count` if given (F42).
    Indirect { indexed: bool, records: u64, stride: u32, max: u32, count: Option<u64> },
}

pub(crate) enum DrawKind {
    Vertices { count: u32, instances: u32, first: u32, first_instance: u32 },
    Indexed { count: u32, instances: u32, base: i32, first_instance: u32, buffer: Buffer, offset: u32, index_type: u8 },
    Mesh { groups: [u64; 3] },
    Geometry { draw: victory_metal::msc::GeometryDraw, _index: Option<Buffer> },
    /// A console topology Metal lacks (fan, quads, quad strip, line loop),
    /// drawn from 32-bit indices made at record time (relative to `base`,
    /// as a non-indexed draw's vertex ids are relative to its first vertex).
    Generated { indices: Vec<u32>, instances: u32, base: i32, first_instance: u32 },
    /// ExecuteIndirect: records translated on the GPU at replay (F42), one
    /// Metal indirect draw per record; `index`: the index buffer window,
    /// its type (0 16-bit, 1 32-bit) and capacity in indices.
    Indirect {
        records: Buffer,
        records_offset: u64,
        records_va: u64,
        stride: u32,
        max: u32,
        count: Option<(Buffer, u64)>,
        count_va: Option<u64>,
        index: Option<(Buffer, u64, u8, u32)>,
    },
}

/// One draw as recorded into a title list.
pub(crate) struct MetalDraw {
    pub(crate) trace_inputs: Vec<usize>,
    pub(crate) pso: Arc<MetalGraphics>,
    pub(crate) targets: Arc<Targets>,
    pub(crate) stages: Vec<StageBind>,
    pub(crate) vertex: Option<Box<VertexFetch>>,
    pub(crate) viewport: sys::WMTViewport,
    pub(crate) scissor: sys::WMTScissorRect,
    pub(crate) blend: [f32; 4],
    pub(crate) stencil_ref: u8,
    /// MTLPrimitiveType.
    pub(crate) primitive: u8,
    pub(crate) kind: DrawKind,
    /// A title barrier (or a command that orders like one, or the start of
    /// its list) comes between this draw and the draw recorded before it:
    /// a merged render pass ends before it (`pass_merge`). Replayed frame
    /// packages do not record it (false).
    pub(crate) after_barrier: bool,
}

pub(crate) struct VertexFetch {
    pub(crate) table: [u8; victory_metal::msc::VERTEX_TABLE_SLOTS * 16],
    /// Keep the addresses in `table` alive until replay completes.
    pub(crate) _buffers: Vec<Buffer>,
}

/// One clear as recorded into a title list.
pub(crate) struct MetalClear {
    pub(crate) target: Attachment,
    /// A color clear, or depth (and stencil when given) of a depth target.
    pub(crate) color: Option<[f64; 4]>,
    pub(crate) depth: Option<f32>,
    pub(crate) stencil: Option<u8>,
    /// The depth texture has a stencil plane.
    pub(crate) has_stencil: bool,
    /// Rectangles to clear (F49); empty: the whole view.
    pub(crate) rects: Vec<victory_metal::clear_resolve::ClearRect>,
}

/// Why draws did not go to Metal, counted for the log.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DrawDrop {
    Ran,
    NoPipeline,
    Topology,
    Targets,
    Bind,
    IndexBuffer,
    Scissor,
    VertexFetch,
}

static DRAW_COUNTS: [std::sync::atomic::AtomicU64; 8] = [const { std::sync::atomic::AtomicU64::new(0) }; 8];

pub(crate) fn count_draw(d: DrawDrop) {
    let n = DRAW_COUNTS[d as usize].fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    let total: u64 = DRAW_COUNTS.iter().map(|c| c.load(std::sync::atomic::Ordering::Relaxed)).sum();
    if total.is_power_of_two() && total >= 64 {
        let c: Vec<u64> = DRAW_COUNTS.iter().map(|c| c.load(std::sync::atomic::Ordering::Relaxed)).collect();
        tracing::info!(
            draws = total,
            ran = c[0],
            no_pipeline = c[1],
            topology = c[2],
            targets = c[3],
            bind = c[4],
            index_buffer = c[5],
            scissor = c[6],
            vertex_fetch = c[7],
            "Metal draws: outcomes"
        );
    }
    let _ = n;
}

/// D3D12 render target / depth view words → (level, slice) of the view.
/// RTV dimensions: 2 1D, 3 1D array, 4 2D, 5 2D array, 6 2DMS, 7 2DMS array,
/// 8 3D; DSV (flags before the fields): 1 1D, 2 1D array, 3 2D, 4 2D array,
/// 5 2DMS, 6 2DMS array.
pub(crate) fn level_slice(words: &[u32; 6], depth: bool) -> Option<(u32, u32)> {
    let dim = words[1];
    let (level, slice) = if depth {
        // D3D12_DEPTH_STENCIL_VIEW_DESC: format, dimension, flags, then the
        // dimension's fields.
        match dim {
            1 | 3 => (words[3], 0),
            2 | 4 => (words[3], words[4]),
            5 => (0, 0),
            6 => (0, words[3]),
            _ => return None,
        }
    } else {
        match dim {
            2 | 4 => (words[2], 0),
            3 | 5 => (words[2], words[3]),
            6 => (0, 0),
            7 => (0, words[2]),
            _ => return None, // 3D targets: by depth plane, not yet
        }
    };
    Some((level, slice))
}

/// A D3D12 viewport as Metal's.
pub(crate) fn viewport(v: &Viewport) -> sys::WMTViewport {
    sys::WMTViewport {
        originX: f64::from(v.x),
        originY: f64::from(v.y),
        width: f64::from(v.width),
        height: f64::from(v.height),
        znear: f64::from(v.min_depth),
        zfar: f64::from(v.max_depth),
    }
}

/// A scissor clamped into a `width`×`height` target (Metal requires it
/// inside); `None` if nothing is left.
pub(crate) fn scissor(r: &Rect, width: u32, height: u32) -> Option<sys::WMTScissorRect> {
    let l = r.left.clamp(0, width as i32) as u64;
    let t = r.top.clamp(0, height as i32) as u64;
    let rr = r.right.clamp(0, width as i32) as u64;
    let b = r.bottom.clamp(0, height as i32) as u64;
    (rr > l && b > t).then(|| sys::WMTScissorRect { x: l, y: t, width: rr - l, height: b - t })
}

/// The bytes MSC's vertex stages read at the draw-arguments bind point
/// (`IRRuntimeDrawParams`, 20 bytes) and the uniforms bind point (the index
/// type: 0 not indexed, 1 16-bit, 2 32-bit).
pub(crate) fn draw_params(kind: &DrawKind) -> ([u32; 5], u16) {
    match *kind {
        DrawKind::Vertices { count, instances, first, first_instance } => ([count, instances, first, first_instance, 0], 0),
        DrawKind::Indexed { count, instances, base, first_instance, offset, index_type, .. } => {
            // The direct Metal IR helper uses the buffer byte offset, not the D3D index number.
            ([count, instances, offset, base as u32, first_instance], u16::from(index_type) + 1)
        }
        DrawKind::Mesh { .. } | DrawKind::Geometry { .. } | DrawKind::Indirect { .. } => ([0; 5], 0),
        // the index offset is the ring's, filled in by `run`
        DrawKind::Generated { ref indices, instances, base, first_instance } => {
            ([indices.len() as u32, instances, 0, base as u32, first_instance], 2)
        }
    }
}

/// Every Metal render target this many presents is read back to
/// `VICTORY_METAL_CAPTURE_DIR` (`VICTORY_METAL_CAPTURE_EVERY`, 0: never).
pub(crate) fn capture_every() -> u64 {
    static N: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    static START: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let start = *START.get_or_init(|| std::env::var("VICTORY_METAL_CAPTURE_START").ok().and_then(|v| v.parse().ok()).unwrap_or(0));
    if start != 0 && crate::frame::current() < start {
        return 0;
    }
    *N.get_or_init(|| std::env::var("VICTORY_METAL_CAPTURE_EVERY").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}

pub(crate) fn trace_scene() -> bool {
    static FRAMES: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();
    FRAMES.get_or_init(|| std::env::var("VICTORY_METAL_TRACE_FRAMES").unwrap_or_default()
        .split(',').filter_map(|s| s.parse().ok()).collect()).contains(&crate::frame::current())
}

pub(crate) fn trace_pipeline(name: &str) -> bool {
    static FILTER: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    let filters = FILTER.get_or_init(|| std::env::var("VICTORY_METAL_TRACE_PSO").unwrap_or_default()
        .split(',').filter(|s| !s.is_empty()).map(str::to_owned).collect());
    filters.is_empty() || filters.iter().any(|s| name.contains(s))
}

pub(crate) fn filtered_trace() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("VICTORY_METAL_TRACE_PSO").is_ok_and(|s| !s.is_empty()))
}

/// The largest texture `capture` reads back.
const CAPTURE_MAX_BYTES: u64 = 256 << 20;

impl MetalBackend {
    /// Reads Metal texture `resource` back (level 0, slice 0) and writes it
    /// as a binary PPM (8-bit RGBA/BGRA formats only; others are skipped)
    /// to `<dir>/<name>.ppm`.
    pub(crate) fn capture(&self, resource: This, name: &str) {
        if self.stopped_endpoint("capture") { return; }
        let Some(dir) = std::env::var_os("VICTORY_METAL_CAPTURE_DIR") else { return };
        let Some(t) = self.texture_for(resource) else { return };
        // Bytes per pixel of the formats written (others are skipped):
        // RGBA8 70/71, BGRA8 80/81, RGB10A2 90, RG11B10F 92, RGBA16F 115,
        // RGBA32F 125.
        let bpp: u32 = match t.pixel.0 {
            10 => 1,      // R8Unorm (video planes, masks): grey
            25 | 30 => 2, // R16Float: grey; RG8Unorm: red, green
            70 | 71 | 80 | 81 | 90 | 92 => 4,
            115 => 8,
            125 => 16,
            _ => return,
        };
        let format = t.pixel.0;
        let (w, h) = (t.desc.width as u32, t.desc.height.max(1));
        let row = (u64::from(w) * u64::from(bpp)).next_multiple_of(256);
        let bytes64 = row * u64::from(h);
        // Captures stopped the game at frame 1080 of stage-r-stall1/stall3
        // (the frame's picture written, then no render target and no further
        // log line): name each target before it is read back, and leave out
        // the huge ones (a whole buffer of it is allocated and wrapped).
        tracing::info!(name, resource = resource as usize, w, h, format, bytes = bytes64, "Metal: capturing a texture");
        if bytes64 > CAPTURE_MAX_BYTES {
            tracing::warn!(name, w, h, format, bytes = bytes64, "Metal: capture left out (too large)");
            return;
        }
        let (row, bytes) = (row as u32, bytes64 as usize);
        metal_phase::here(Phase::CaptureAlloc);
        let _pool = victory_metal::Pool::new();
        // Metal's own shared memory, read after the wait: a no-copy wrap of
        // a fresh 33 MB allocation was wired for every readback (see
        // `victory_metal::chunks::Gate` for what wiring next to remaps did).
        let Ok((buffer, mem)) = self.device.shared_buffer_mapped(&vec![0u8; bytes]) else { return };
        if let Ok(cb) = self.queue.command_buffer()
            && let Ok(mut blit) = cb.blit_encoder()
        {
            blit.copy_from_texture_to_buffer(&t.texture, 0, 0, [0, 0, 0], [u64::from(w), u64::from(h), 1], &buffer, 0, row, row * h);
            blit.finish();
            metal_phase::here(Phase::CaptureSubmit);
            if super::metal::submit_checked(&cb, &[], true, "capture readback").is_ok() {
                metal_phase::here(Phase::CaptureWrite);
                // SAFETY: the GPU wrote `bytes` bytes there.
                let data = unsafe { std::slice::from_raw_parts(mem.cast_const(), bytes) };
                let mut out = format!("P6\n{w} {h}\n255\n").into_bytes();
                for y in 0..h as usize {
                    for x in 0..w as usize {
                        let p = &data[y * row as usize + x * bpp as usize..][..bpp as usize];
                        out.extend_from_slice(&rgb8(format, p));
                    }
                }
                // Alpha of 8-bit RGBA/BGRA (the PPM has none): its mean and how
                // many pixels have any.
                let alpha = matches!(format, 70 | 71 | 80 | 81).then(|| {
                    let (mut sum, mut any, mut n) = (0u64, 0u64, 0u64);
                    for y in (0..h as usize).step_by(7) {
                        for x in (0..w as usize).step_by(7) {
                            let a = data[y * row as usize + x * 4 + 3];
                            sum += u64::from(a);
                            any += u64::from(a != 0);
                            n += 1;
                        }
                    }
                    (sum / n.max(1), any * 100 / n.max(1))
                });
                let path = std::path::Path::new(&dir).join(format!("{name}.ppm"));
                let _ = crate::make_dir(std::path::Path::new(&dir));
                if std::fs::write(&path, out).is_ok() {
                    tracing::info!(path = %path.display(), alpha = ?alpha, "Metal: a render target captured");
                }
            }
        }
        drop(buffer);
        metal_phase::after_wait();
    }
}

/// A buffer bound to the stage `bind` binds to.
pub(crate) fn stage_buffer(bind: u8, buffer: &Buffer, offset: u64, index: u8) -> victory_metal::render::Render<'_> {
    use victory_metal::render::Render;
    match bind {
        STAGE_VERTEX => Render::VertexBuffer { buffer, offset, index },
        STAGE_FRAGMENT => Render::FragmentBuffer { buffer, offset, index },
        STAGE_OBJECT => Render::ObjectBuffer { buffer, offset, index },
        _ => Render::MeshBuffer { buffer, offset, index },
    }
}

#[cfg(test)]
#[path = "metal_draw_helper_tests.rs"]
mod helper_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn view_words_give_level_and_slice() {
        // RTV 2D mip 3; 2D array mip 1 slice 5; 2DMS array slice 2; 3D: not yet.
        assert_eq!(level_slice(&[28, 4, 3, 0, 0, 0], false), Some((3, 0)));
        assert_eq!(level_slice(&[28, 5, 1, 5, 1, 0], false), Some((1, 5)));
        assert_eq!(level_slice(&[28, 7, 2, 1, 0, 0], false), Some((0, 2)));
        assert_eq!(level_slice(&[28, 8, 0, 0, 1, 0], false), None);
        // DSV (flags read-only depth 1, then the fields): 2D mip 2; 2D array
        // mip 0 slice 4; 2DMS; 2DMS array slice 3.
        assert_eq!(level_slice(&[40, 3, 1, 2, 0, 0], true), Some((2, 0)));
        assert_eq!(level_slice(&[40, 4, 0, 0, 4, 1], true), Some((0, 4)));
        assert_eq!(level_slice(&[40, 5, 3, 0, 0, 0], true), Some((0, 0)));
        assert_eq!(level_slice(&[40, 6, 0, 3, 1, 0], true), Some((0, 3)));
    }

    #[test]
    fn scissors_are_clamped_into_the_target() {
        use crate::state::Rect;
        let s = scissor(&Rect { left: -10, top: 5, right: 5000, bottom: 300 }, 1920, 1080).unwrap();
        assert_eq!((s.x, s.y, s.width, s.height), (0, 5, 1920, 295));
        assert!(scissor(&Rect { left: 2000, top: 0, right: 2100, bottom: 10 }, 1920, 1080).is_none());
        assert!(scissor(&Rect { left: 10, top: 10, right: 10, bottom: 20 }, 1920, 1080).is_none());
    }

    #[test]
    fn draw_arguments_as_msc_reads_them() {
        let (a, u) = draw_params(&DrawKind::Vertices { count: 6, instances: 2, first: 3, first_instance: 1 });
        assert_eq!((a, u), ([6, 2, 3, 1, 0], 0));
        assert_eq!(draw_params(&DrawKind::Mesh { groups: [4, 1, 1] }).1, 0);
    }

    #[test]
    fn dual_source_factors_fall_back_to_the_first_source() {
        assert_eq!([15, 16, 17, 18, 1, 6].map(single_source), [2, 3, 4, 5, 1, 6]);
    }
}

/// The DXIL of a graphics pipeline Metal refused, kept for study in
/// `<VICTORY_METAL_CACHE>/refused/<pipeline>.<stage>.dxil` (once each).
fn dump_failed(p: &HostPipeline) {
    let Some(dir) = std::env::var_os("VICTORY_METAL_CACHE").map(std::path::PathBuf::from) else { return };
    let dir = dir.join("refused");
    if crate::make_dir(&dir).is_err() {
        return;
    }
    let stem: String = p.name.chars().filter(|c| c.is_ascii_alphanumeric()).take(80).collect();
    for s in &p.stages {
        let path = dir.join(format!("{stem}.{}.dxil", s.shader.stage));
        if crate::read_file(&path).is_err() {
            let _ = std::fs::write(&path, &s.translated().host.dxil);
        }
    }
}

/// Console topologies Metal has no primitive type for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ConsoleTopology {
    TriangleFan,
    LineLoop,
    Quads,
    QuadStrip,
}

impl ConsoleTopology {
    /// MTLPrimitiveType of the lists they become (triangle 3, line 1).
    pub(crate) fn primitive(self) -> u8 {
        if self == ConsoleTopology::LineLoop { 1 } else { 3 }
    }
}

/// The list indices drawing `src` (the draw's vertex indices, in order) as
/// `t`: quads as (0,1,2)(0,2,3), quad strips as (0,1,3)(0,3,2) per step of
/// two, fans as (0,i,i+1), a line loop as its lines and the closing one.
/// Leftover vertices that make no whole primitive are dropped, as the
/// hardware does.
pub(crate) fn console_indices(t: ConsoleTopology, src: &[u32]) -> Vec<u32> {
    let n = src.len();
    let mut out = Vec::new();
    match t {
        ConsoleTopology::Quads => {
            for q in src.chunks_exact(4) {
                out.extend_from_slice(&[q[0], q[1], q[2], q[0], q[2], q[3]]);
            }
        }
        ConsoleTopology::QuadStrip => {
            let mut i = 0;
            while i + 3 < n {
                out.extend_from_slice(&[src[i], src[i + 1], src[i + 3], src[i], src[i + 3], src[i + 2]]);
                i += 2;
            }
        }
        ConsoleTopology::TriangleFan => {
            for i in 1..n.saturating_sub(1) {
                out.extend_from_slice(&[src[0], src[i], src[i + 1]]);
            }
        }
        ConsoleTopology::LineLoop => {
            if n >= 2 {
                for i in 0..n {
                    out.extend_from_slice(&[src[i], src[(i + 1) % n]]);
                }
            }
        }
    }
    out
}

/// Logs a target/pipeline mismatch once per kind (first 16 kinds).
pub(crate) fn note_mismatch(t: &Targets, g: &MetalGraphics) {
    static SEEN: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
    let targets: Vec<u32> = t.colors.iter().map(|c| c.as_ref().map_or(0, |c| c.pixel)).collect();
    let key = format!(
        "targets {:?} depth {} stencil {} samples {} / pipeline {:?} depth {} stencil {} samples {}",
        targets,
        t.depth.as_ref().map_or(0, |d| d.pixel),
        t.stencil,
        t.samples,
        g.colors,
        g.depth,
        g.stencil,
        g.samples
    );
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if seen.len() < 16 && !seen.contains(&key) {
        tracing::info!(mismatch = %key, pipeline = %g.name, "Metal draws: targets do not fit the pipeline (first of its kind)");
        seen.push(key);
    }
}

#[cfg(test)]
mod console_topology_tests {
    use super::*;

    #[test]
    fn d3d_topology_numbers_are_the_real_ones() {
        use crate::backend::metal_map::{MtlPrimitiveType, map_topology};
        // d3dcommon.h: 1 point, 2 line list, 3 line strip, 4 triangle list,
        // 5 triangle strip, 10-13 adjacency (no Metal type).
        assert_eq!(map_topology(4).map(|t| t.primitive_type), Some(MtlPrimitiveType::Triangle));
        assert_eq!(map_topology(5).map(|t| t.primitive_type), Some(MtlPrimitiveType::TriangleStrip));
        assert_eq!(map_topology(3).map(|t| t.primitive_type), Some(MtlPrimitiveType::LineStrip));
        assert!(map_topology(12).is_none());
    }

    #[test]
    fn console_topologies_become_lists() {
        let v: Vec<u32> = (0..8).collect();
        assert_eq!(console_indices(ConsoleTopology::Quads, &v[..8]), [0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7]);
        assert_eq!(console_indices(ConsoleTopology::QuadStrip, &v[..6]), [0, 1, 3, 0, 3, 2, 2, 3, 5, 2, 5, 4]);
        assert_eq!(console_indices(ConsoleTopology::TriangleFan, &v[..5]), [0, 1, 2, 0, 2, 3, 0, 3, 4]);
        assert_eq!(console_indices(ConsoleTopology::LineLoop, &v[..3]), [0, 1, 1, 2, 2, 0]);
        // leftovers dropped; indexed sources map through
        assert_eq!(console_indices(ConsoleTopology::Quads, &[9, 8, 7, 6, 5]), [9, 8, 7, 9, 7, 6]);
        assert!(console_indices(ConsoleTopology::TriangleFan, &[1, 2]).is_empty());
    }
}

/// Logs `what` once per distinct text (first 32), for drop diagnostics.
pub(crate) fn note_once(what: String) {
    static SEEN: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if seen.len() < 32 && !seen.contains(&what) {
        tracing::info!(what = %what, "Metal draws: a drop reason (first of its kind)");
        seen.push(what);
    }
}

/// A texture-to-texture copy as recorded into a title list (F50's encoder
/// at replay): whole resources, or one subresource region.
pub(crate) struct MetalTexCopy {
    pub(crate) src: std::sync::Arc<super::metal_texture::MetalTexture>,
    pub(crate) dst: std::sync::Arc<super::metal_texture::MetalTexture>,
    pub(crate) whole: bool,
    pub(crate) src_slice: u32,
    pub(crate) src_level: u32,
    pub(crate) src_origin: [u64; 3],
    pub(crate) size: [u64; 3],
    pub(crate) dst_slice: u32,
    pub(crate) dst_level: u32,
    pub(crate) dst_origin: [u64; 3],
}

pub(crate) struct MetalResolve {
    pub(crate) _src_owner: Option<std::sync::Arc<super::metal_texture::MetalTexture>>,
    pub(crate) _dst_owner: Option<std::sync::Arc<super::metal_texture::MetalTexture>>,
    pub(crate) src: Texture,
    pub(crate) src_slice: u16,
    pub(crate) dst: Texture,
    pub(crate) dst_level: u16,
    pub(crate) dst_slice: u16,
    pub(crate) format: sys::WMTPixelFormat,
    pub(crate) region: Option<victory_metal::clear_resolve::ResolveRegion>,
}

/// One pixel of a captured format as 8-bit RGB (floats clamped to 0..1).
fn rgb8(format: u32, p: &[u8]) -> [u8; 3] {
    let u = |v: f32| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
    let word = || u32::from_le_bytes([p[0], p[1], p[2], p[3]]);
    match format {
        10 => [p[0], p[0], p[0]],
        25 => {
            let g = u(half_to_f32(u16::from_le_bytes([p[0], p[1]])));
            [g, g, g]
        }
        30 => [p[0], p[1], 0],
        80 | 81 => [p[2], p[1], p[0]],
        90 => {
            let w = word();
            [((w & 1023) >> 2) as u8, (((w >> 10) & 1023) >> 2) as u8, (((w >> 20) & 1023) >> 2) as u8]
        }
        92 => {
            // R11 G11 B10 floats: 5-bit exponent, 6/6/5-bit mantissas
            let w = word();
            let f = |bits: u32, mant: u32| -> f32 {
                let e = (bits >> mant) & 31;
                let m = bits & ((1 << mant) - 1);
                if e == 0 {
                    m as f32 / (1 << mant) as f32 * 2f32.powi(-14)
                } else {
                    (1.0 + m as f32 / (1 << mant) as f32) * 2f32.powi(e as i32 - 15)
                }
            };
            [u(f(w & 2047, 6)), u(f((w >> 11) & 2047, 6)), u(f((w >> 22) & 1023, 5))]
        }
        115 => {
            let h = |i: usize| half_to_f32(u16::from_le_bytes([p[i], p[i + 1]]));
            [u(h(0)), u(h(2)), u(h(4))]
        }
        125 => {
            let f = |i: usize| f32::from_le_bytes([p[i], p[i + 1], p[i + 2], p[i + 3]]);
            [u(f(0)), u(f(4)), u(f(8))]
        }
        _ => [p[0], p[1], p[2]],
    }
}

fn half_to_f32(h: u16) -> f32 {
    let s = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let e = i32::from((h >> 10) & 31);
    let m = f32::from(h & 1023);
    s * match e {
        0 => m / 1024.0 * 2f32.powi(-14),
        31 => f32::INFINITY,
        _ => (1.0 + m / 1024.0) * 2f32.powi(e - 15),
    }
}

/// The colour targets Metal drew into since the last capture: resource →
/// pixel area (for captures of intermediate targets).
pub(crate) static DRAWN_TARGETS: std::sync::Mutex<Vec<(usize, u64)>> = std::sync::Mutex::new(Vec::new());

/// Title textures handed to the window (`present`), for the final-draw
/// dossier below.
pub(crate) static PRESENTED: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());

/// Notes a presented texture.
pub(crate) fn note_presented(resource: usize) {
    let mut p = PRESENTED.lock().unwrap_or_else(|e| e.into_inner());
    if !p.contains(&resource) {
        p.push(resource);
    }
}

/// The final-draw dossier (when capturing): the presented texture a draw
/// recorded just now targets, if any; `run` captures it right after the
/// submission holding that draw finishes.
pub(crate) static CAPTURE_AFTER: std::sync::Mutex<Vec<(usize, String)>> = std::sync::Mutex::new(Vec::new());

/// Logs (the first times) and marks for a capture a draw into a presented
/// texture.
pub(crate) fn final_draw_dossier(d: &MetalDraw) -> bool {
    if capture_every() == 0 {
        return false;
    }
    // Followed: the presented textures, and every texture a followed draw
    // reads (added by the caller), so the dossier walks the chain back.
    static PER_TARGET: std::sync::Mutex<Vec<(usize, u32)>> = std::sync::Mutex::new(Vec::new());
    static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let presented = PRESENTED.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let Some(target) = d.targets.colors.iter().flatten().find(|a| presented.contains(&a.resource)) else { return false };
    let seen = {
        let mut per = PER_TARGET.lock().unwrap_or_else(|e| e.into_inner());
        match per.iter_mut().find(|(r, _)| *r == target.resource) {
            Some((_, k)) => {
                *k += 1;
                *k
            }
            None => {
                per.push((target.resource, 1));
                1
            }
        }
    };
    // The first three draws into each followed texture, then every 256th.
    if seen > 3 && seen % 256 != 0 {
        return false;
    }
    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let (args, index_type) = draw_params(&d.kind);
    let others: Vec<String> = d
        .targets
        .colors
        .iter()
        .flatten()
        .map(|a| format!("{}:{}x{} px{}", a.resource, a.width, a.height, a.pixel))
        .collect();
    let v = d.viewport;
    let s = d.scissor;
    tracing::info!(
        n,
        pipeline = %d.pso.name,
        colors = ?d.pso.colors,
        depth_format = d.pso.depth,
        depth_attached = d.targets.depth.is_some(),
        depth_write = d.pso.depth_write,
        raster = ?d.pso.raster,
        primitive = d.primitive,
        args = ?args,
        index_type,
        viewport = format_args!("{:.0},{:.0} {:.0}x{:.0} z{:.2}-{:.2}", v.originX, v.originY, v.width, v.height, v.znear, v.zfar),
        scissor = format_args!("{},{} {}x{}", s.x, s.y, s.width, s.height),
        targets = ?others,
        stages = d.stages.len(),
        tables = ?d.stages.iter().map(|b| (b.bind, b.tables.len(), b.heap.is_some(), b.sampler_heap.is_some())).collect::<Vec<_>>(),
        vertex_fetch = d.vertex.is_some(),
        followed = target.resource,
        "Metal final-draw dossier: a draw into a followed texture"
    );
    CAPTURE_AFTER.lock().unwrap_or_else(|e| e.into_inner()).push((target.resource, format!("final-draw{n:03}")));
    true
}

/// What wrote each title texture since the last capture (only when
/// capturing): draws, clears, copies on Metal; resolves left on D3D12
/// and D3D12-only buffer copies.
pub(crate) static WRITES: std::sync::Mutex<Vec<(usize, [u32; 9])>> = std::sync::Mutex::new(Vec::new());

pub(crate) const WRITE_NAMES: [&str; 9] = ["draw", "clear", "copy", "resolve_d3d_only", "buffer_copy_d3d_only", "uav_view", "draw_asked", "draw_no_host_pipeline", "draw_not_ready"];

/// Notes a write of kind `kind` (an index into [`WRITE_NAMES`]) to `resource`.
pub(crate) fn note_write(resource: usize, kind: usize) {
    if capture_every() == 0 {
        return;
    }
    let mut w = WRITES.lock().unwrap_or_else(|e| e.into_inner());
    match w.iter_mut().find(|(r, _)| *r == resource) {
        Some((_, n)) => n[kind] += 1,
        None => {
            let mut n = [0; 9];
            n[kind] = 1;
            w.push((resource, n));
        }
    }
}

/// Notes the colour targets of a recorded draw (only when capturing).
pub(crate) fn note_targets(t: &Targets) {
    if capture_every() == 0 {
        return;
    }
    let mut d = DRAWN_TARGETS.lock().unwrap_or_else(|e| e.into_inner());
    for a in t.colors.iter().flatten() {
        note_write(a.resource, 0);
        if !d.iter().any(|(r, _)| *r == a.resource) {
            d.push((a.resource, u64::from(a.width) * u64::from(a.height)));
        }
    }
}

/// Pipeline creation time by kind (11-29: ~15 s of compiling at 3D entry
/// that a pipeline archive did not shorten): kinds 0 render, 1 mesh,
/// 2 rectangle emulation (geometry: specialized object/mesh functions),
/// 3 compute. Logged every 64 pipelines with the slowest so far.
pub(crate) mod compile_timing {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    const KINDS: [&str; 4] = ["render", "mesh", "rect_emulation", "compute"];
    static N: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
    static NS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
    static SLOWEST: Mutex<Vec<(u64, usize, String)>> = Mutex::new(Vec::new());
    /// Parts of the rectangle-emulation path: MSC conversions (with the
    /// generated geometry shader), library loads, the pixel shader's
    /// rectangle variant, its fragment conversion and library, the
    /// pipeline (`VM_NewGeometryPipeline`, through the archive if any).
    static PART_NS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

    pub(crate) fn part(which: usize, took: std::time::Duration) {
        PART_NS[which].fetch_add(took.as_nanos() as u64, Relaxed);
    }

    pub(crate) fn note(kind: usize, took: std::time::Duration, name: &str) {
        let ns = took.as_nanos() as u64;
        let total = N[kind].fetch_add(1, Relaxed) + 1 + (0..4).filter(|&k| k != kind).map(|k| N[k].load(Relaxed)).sum::<u64>();
        NS[kind].fetch_add(ns, Relaxed);
        {
            let mut s = SLOWEST.lock().unwrap_or_else(|e| e.into_inner());
            s.push((ns, kind, name.chars().take(60).collect()));
            s.sort_by_key(|e| std::cmp::Reverse(e.0));
            s.truncate(6);
        }
        if total.is_multiple_of(64) {
            let by: Vec<String> = (0..4).map(|k| format!("{}={}/{}ms", KINDS[k], N[k].load(Relaxed), NS[k].load(Relaxed) / 1_000_000)).collect();
            let slow: Vec<String> = SLOWEST.lock().unwrap_or_else(|e| e.into_inner()).iter().map(|(ns, k, n)| format!("{}ms {} {n}", ns / 1_000_000, KINDS[*k])).collect();
            let ms = |i: usize| PART_NS[i].load(Relaxed) / 1_000_000;
            let parts = format!(
                "rect_convert={}ms rect_libraries={}ms rect_pixel_variant={}ms rect_fragment={}ms rect_pipeline={}ms",
                ms(0),
                ms(1),
                ms(2),
                ms(3),
                ms(4)
            );
            // With prebuilding on, these include the workers' builds; the
            // title thread's share is `title_builds` in `prebuild`.
            let prebuild = if super::super::metal_prebuild::enabled() { super::super::metal_prebuild::summary() } else { "off".into() };
            tracing::info!(total, by = %by.join(" "), parts, slowest = ?slow, prebuild, "Metal pipeline compile time by kind");
        }
    }
}


/// The rectangle path's two MSC conversions (the vertex shader as an
/// object stage with its stage-in, `rect_list_gs` as the mesh stage),
/// kept: in memory (one vertex shader meets many pixel shaders, and
/// `rect_list_gs` makes few distinct geometry shaders: f941's 253 rectangle
/// pipelines have 71 and 4) and on disk beside the other conversions
/// (`msc_cache_path`, which keys the MSC version and the bounds-check
/// choice), so a warm cache skips them. An entry is what MSC made for the
/// same input; one that does not read back is converted again.
pub(crate) mod rect_conv {
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex};

    use victory_metal::msc::{
        Converted, ConvertedGeometry, ConvertedGeometryVertex, ConvertedVertex, GeometryConfig, RootParam, StaticSampler, VertexInput,
    };

    type Kept<T> = Mutex<Option<HashMap<[u8; 32], Arc<T>>>>;
    static VERTEX: Kept<ConvertedGeometryVertex> = Mutex::new(None);
    static GEOMETRY: Kept<ConvertedGeometry> = Mutex::new(None);
    const KEEP: usize = 2048;

    fn get<T>(kept: &Kept<T>, key: &[u8; 32]) -> Option<Arc<T>> {
        kept.lock().unwrap_or_else(|e| e.into_inner()).as_ref()?.get(key).cloned()
    }

    fn put<T>(kept: &Kept<T>, key: [u8; 32], value: T) -> Arc<T> {
        let mut kept = kept.lock().unwrap_or_else(|e| e.into_inner());
        let kept = kept.get_or_insert_with(HashMap::new);
        if kept.len() >= KEEP {
            kept.clear();
        }
        kept.entry(key).or_insert_with(|| Arc::new(value)).clone()
    }

    fn write(path: &std::path::Path, bytes: &[u8]) {
        let tmp = crate::backend::metal::tmp_path(path);
        if std::fs::write(&tmp, bytes).is_ok() {
            let _ = std::fs::rename(&tmp, path);
        }
    }

    fn u32_at(b: &[u8], at: usize) -> Option<u32> {
        Some(u32::from_le_bytes(b.get(at..at + 4)?.try_into().ok()?))
    }

    fn vertex_bytes(v: &ConvertedGeometryVertex) -> Vec<u8> {
        let mut out = b"VRGV0001".to_vec();
        out.extend_from_slice(&v.vertex_output_size.to_le_bytes());
        out.extend_from_slice(&(v.shader.stage_in.len() as u64).to_le_bytes());
        out.extend_from_slice(&v.shader.stage_in);
        out.extend_from_slice(&v.shader.shader.to_bytes());
        out
    }

    fn vertex_from(b: &[u8]) -> Option<ConvertedGeometryVertex> {
        let b = b.strip_prefix(b"VRGV0001")?;
        let vertex_output_size = u32_at(b, 0)?;
        let n = usize::try_from(u64::from_le_bytes(b.get(4..12)?.try_into().ok()?)).ok()?;
        let stage_in = b.get(12..12usize.checked_add(n)?)?.to_vec();
        let shader = Converted::from_bytes(b.get(12 + n..)?)?;
        (vertex_output_size != 0 && !stage_in.is_empty())
            .then_some(ConvertedGeometryVertex { shader: ConvertedVertex { shader, stage_in }, vertex_output_size })
    }

    fn geometry_bytes(g: &ConvertedGeometry) -> Vec<u8> {
        let mut out = b"VRGG0001".to_vec();
        for v in [g.config.vertex_output_size, g.config.max_input_primitives, g.config.max_payload_size] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(&g.shader.to_bytes());
        out
    }

    fn geometry_from(b: &[u8]) -> Option<ConvertedGeometry> {
        let b = b.strip_prefix(b"VRGG0001")?;
        let config = GeometryConfig { vertex_output_size: u32_at(b, 0)?, max_input_primitives: u32_at(b, 4)?, max_payload_size: u32_at(b, 8)? };
        Some(ConvertedGeometry { shader: Converted::from_bytes(b.get(12..)?)?, config })
    }

    /// `convert_geometry_vertex`, kept.
    pub(crate) fn vertex(
        dxil: &[u8], params: &[RootParam], samplers: &[StaticSampler], elements: &[VertexInput<'_>],
    ) -> Result<Arc<ConvertedGeometryVertex>, String> {
        let base = super::super::metal::msc_cache_path(dxil, params, samplers);
        let mut h = blake3::Hasher::new();
        h.update(b"rect-vertex/v1\0");
        // `msc_cache_path`'s file name keys the MSC version and the
        // bounds-check choice (not its folder: each run has a copy).
        h.update(base.as_ref().and_then(|p| p.file_name()).map_or(b"-".as_slice(), |n| n.as_encoded_bytes()));
        h.update(dxil);
        h.update(format!("{params:?}{samplers:?}{elements:?}").as_bytes());
        let key = *h.finalize().as_bytes();
        if let Some(v) = get(&VERTEX, &key) {
            return Ok(v);
        }
        let path = base.map(|p| p.with_file_name(format!("{}.rectvs.vmsc", &blake3::hash(&key).to_hex()[..32])));
        if let Some(path) = &path
            && let Ok(bytes) = crate::read_file(path)
            && let Some(v) = vertex_from(&bytes)
        {
            return Ok(put(&VERTEX, key, v));
        }
        let v = victory_metal::msc::convert_geometry_vertex(dxil, params, samplers, elements).map_err(|e| e.to_string())?;
        if let Some(path) = &path {
            write(path, &vertex_bytes(&v));
        }
        Ok(put(&VERTEX, key, v))
    }

    /// `convert_geometry` of a generated geometry shader (no root
    /// parameters), kept.
    pub(crate) fn geometry(dxil: &[u8], vertex_output_size: u32) -> Result<Arc<ConvertedGeometry>, String> {
        let base = super::super::metal::msc_cache_path(dxil, &[], &[]);
        let mut h = blake3::Hasher::new();
        h.update(b"rect-geometry/v1\0");
        h.update(base.as_ref().and_then(|p| p.file_name()).map_or(b"-".as_slice(), |n| n.as_encoded_bytes()));
        h.update(dxil);
        h.update(&vertex_output_size.to_le_bytes());
        let key = *h.finalize().as_bytes();
        if let Some(g) = get(&GEOMETRY, &key) {
            return Ok(g);
        }
        let path = base.map(|p| p.with_file_name(format!("{}.rectgs.vmsc", &blake3::hash(&key).to_hex()[..32])));
        if let Some(path) = &path
            && let Ok(bytes) = crate::read_file(path)
            && let Some(g) = geometry_from(&bytes)
            && g.config.vertex_output_size == vertex_output_size
        {
            return Ok(put(&GEOMETRY, key, g));
        }
        let g = victory_metal::msc::convert_geometry(dxil, &[], &[], vertex_output_size).map_err(|e| e.to_string())?;
        if let Some(path) = &path {
            write(path, &geometry_bytes(&g));
        }
        Ok(put(&GEOMETRY, key, g))
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn entries_round_trip() {
            let top = victory_metal::ir::TopLevel::new(Vec::new(), 0);
            let shader = || Converted { metallib: vec![1, 2, 3, 4, 5], entry: "main".into(), threadgroup: [1, 2, 3], top_level: top.clone() };
            let v = ConvertedGeometryVertex { shader: ConvertedVertex { shader: shader(), stage_in: vec![9; 7] }, vertex_output_size: 48 };
            let back = vertex_from(&vertex_bytes(&v)).unwrap();
            assert_eq!((back.vertex_output_size, &back.shader.stage_in, &back.shader.shader.metallib), (48, &v.shader.stage_in, &v.shader.shader.metallib));
            assert_eq!(back.shader.shader.entry, "main");
            assert!(vertex_from(&vertex_bytes(&v)[..20]).is_none());
            let g = ConvertedGeometry { shader: shader(), config: GeometryConfig { vertex_output_size: 48, max_input_primitives: 1, max_payload_size: 4096 } };
            let back = geometry_from(&geometry_bytes(&g)).unwrap();
            assert_eq!((back.config.vertex_output_size, back.config.max_input_primitives, back.config.max_payload_size), (48, 1, 4096));
            assert_eq!(back.shader.metallib, g.shader.metallib);
        }
    }
}
