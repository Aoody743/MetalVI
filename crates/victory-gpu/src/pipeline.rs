//! Pipeline states. Both descriptions start as on PC: the root signature,
//! then the shader stages (five for graphics, one for compute); streams
//! carry the rest of the graphics state as subobjects of the standard
//! types.
//!
//! Host pipelines are made on a pipeline's first draw, not at creation:
//! The title creates some 60,000 pipelines in its first 20
//! seconds and draws with a few dozen (decision 0007, step 3). Shader
//! containers are shared by content hash and translated once, on first
//! use (decision 0003).
//!
//! shortcut: only vertex plus pixel pipelines from streams and compute
//! pipelines get host pipelines; mesh, tessellation and geometry stages,
//! and the plain graphics description, keep their containers only. The 32-byte
//! packet after the header stays zero: titles only copy it inline, which
//! our null command-list limits keep from running.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::HashMap;
use std::mem::offset_of;
use std::sync::{Arc, Mutex, OnceLock};

use crate::object::{
    self, E_INVALIDARG, E_NOTIMPL, HRESULT, Iid, Object, PIPELINE, Table, This, guid,
};
use crate::resource::PAGEABLE_IIDS;

const PIPELINE_IIDS: [Iid; 4] = [
    guid(
        0x765a30f3,
        0xf624,
        0x4c6f,
        [0xa8, 0x28, 0xac, 0xe9, 0x48, 0x62, 0x24, 0x45],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
pub(crate) struct Bytecode {
    code: *const u8,
    size: usize,
}

#[repr(C)]
pub(crate) struct GraphicsHead {
    root: This,
    /// Vertex, pixel, domain, hull, geometry.
    stages: [Bytecode; 5],
}

#[repr(C)]
pub(crate) struct ComputeHead {
    root: This,
    stage: Bytecode,
}

/// A shader container a title passed, shared by every pipeline with the
/// same bytes.
pub(crate) struct Shader {
    pub(crate) stage: &'static str,
    /// The first 8 bytes of its BLAKE3, as logged.
    pub(crate) hash: String,
    container: Vec<u8>,
    #[cfg(windows)]
    translated: OnceLock<Option<Translated>>,
    /// The pixel translation behind the Metal rectangle stage (primitive
    /// id as a flat varying); the plain one when it reads no primitive id.
    #[cfg(windows)]
    rect_translated: OnceLock<Option<Translated>>,
    /// A compute container of the screen probes' resolve, which the Metal
    /// ambient stand-in follows (`backend::metal_ambient`).
    #[cfg(windows)]
    pub(crate) probe_resolve: bool,
}

impl std::fmt::Debug for Shader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} {}", self.stage, self.hash)
    }
}

/// Every container seen, by full content hash.
static SHADERS: Mutex<Option<HashMap<[u8; 32], Arc<Shader>>>> = Mutex::new(None);

/// For the memory lines: containers kept and their bytes, translations
/// kept and the bytes of their host code. None of them is ever let go.
static KEPT: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// What the shader table and the pipeline library keep in memory:
/// containers and their bytes, translations and their bytes, the bytes of
/// the library's file (kept whole while the library lives) and what its
/// last save wrote.
#[cfg(windows)]
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn kept() -> [u64; 7] {
    use std::sync::atomic::Ordering::Relaxed;
    [
        KEPT[0].load(Relaxed),
        KEPT[1].load(Relaxed),
        KEPT[2].load(Relaxed),
        KEPT[3].load(Relaxed),
        library::BLOB.load(Relaxed),
        library::SAVED.load(Relaxed),
        library::TRIMMED_BYTES.load(Relaxed),
    ]
}

/// The shared container for `bytes`.
fn shader(stage: &'static str, bytes: &[u8]) -> Arc<Shader> {
    let full = blake3::hash(bytes);
    let mut shaders = SHADERS.lock().unwrap_or_else(|e| e.into_inner());
    shaders
        .get_or_insert_with(HashMap::new)
        .entry(*full.as_bytes())
        .or_insert_with(|| {
            KEPT[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            KEPT[1].fetch_add(bytes.len() as u64, std::sync::atomic::Ordering::Relaxed);
            Arc::new(Shader {
                stage,
                hash: full.to_hex()[..16].to_owned(),
                container: bytes.to_vec(),
                #[cfg(windows)]
                translated: OnceLock::new(),
                #[cfg(windows)]
                rect_translated: OnceLock::new(),
                #[cfg(windows)]
                probe_resolve: stage == "compute" && crate::backend::metal_ambient::is_probe_resolve(bytes),
            })
        })
        .clone()
}

/// Puts the translation of a container of the title's into the cache on
/// disk, and with `compute` its host pipeline into the driver's, before any
/// run wants them. Whether it translated, and whether it has a pipeline
/// (`None`: not asked for, or left out).
#[cfg(windows)]
pub fn warm(stage: &'static str, container: &[u8], compute: bool) -> (bool, Option<bool>) {
    let full = blake3::hash(container);
    // Not through the table, which lets nothing go.
    let shader = Arc::new(Shader {
        stage,
        hash: full.to_hex()[..16].to_owned(),
        container: container.to_vec(),
        translated: OnceLock::new(),
        #[cfg(windows)]
        rect_translated: OnceLock::new(),
        probe_resolve: false,
    });
    let translated = shader.translated().is_some();
    let made = (translated && compute).then(|| make::warm(vec![shader])).flatten();
    (translated, made)
}

/// A translated shader and the console resources its code reads.
#[cfg(windows)]
pub(crate) struct Translated {
    pub(crate) host: victory_shader::emit::HostShader,
    pub(crate) threads: Option<[u32; 3]>,
    pub(crate) used: Vec<victory_shader::UsedResource>,
    /// Whether the shader's code can store to buffer memory ([`stores`]);
    /// true when its code is not known.
    pub(crate) stores: bool,
}

#[cfg(windows)]
impl Shader {
    /// The translation, made on first use; a shader that does not
    /// translate is logged once.
    pub(crate) fn translated(&self) -> Option<&Translated> {
        self.translated
            .get_or_init(|| {
                let done = translate(&self.container);
                // `VICTORY_SHADER_SAVE=<dir>`: each shader as the title gave it (`.cdxil`) and as
                // translated (`.dxil`), by the hash crash reports name it with
                if let Some(dir) = std::env::var_os("VICTORY_SHADER_SAVE") {
                    let dir = std::path::PathBuf::from(dir);
                    let _ = std::fs::create_dir_all(&dir);
                    let stem = format!("{}.{}", self.hash, self.stage);
                    let _ = std::fs::write(dir.join(format!("{stem}.cdxil")), &self.container);
                    if let Ok(t) = &done {
                        let _ = std::fs::write(dir.join(format!("{stem}.dxil")), &t.host.dxil);
                    }
                }
                if let Ok(t) = &done {
                    KEPT[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    KEPT[3].fetch_add(t.host.dxil.len() as u64, std::sync::atomic::Ordering::Relaxed);
                }
                match &done {
                    Ok(t) => {
                        #[cfg(feature = "diagnostics")]
                        tracing::info!(stage = self.stage, hash = %self.hash, "shader translation accepted");
                        tracing::debug!(
                            stage = self.stage,
                            hash = %self.hash,
                            user_data = t.host.user_data.len(),
                            samplers = t.host.samplers.len(),
                            "shader translated"
                        );
                    }
                    Err(e) => tracing::warn!(
                        stage = self.stage,
                        hash = %self.hash,
                        error = %e,
                        "shader does not translate; its pipelines' draws are dropped"
                    ),
                }
                done.ok()
            })
            .as_ref()
    }
}

#[cfg(windows)]
impl Shader {
    /// [`Self::translated`] for a pixel shader behind the Metal rectangle
    /// stage, which reads its primitive id from a flat varying.
    pub(crate) fn rect_translated(&self) -> Option<&Translated> {
        let plain = self.translated()?;
        if self.stage != "pixel" {
            return Some(plain);
        }
        self.rect_translated
            .get_or_init(|| {
                // The variant differs only where the shader reads its
                // primitive id: skip the translation (it is never cached,
                // and ran once per pixel shader on entering 3D) otherwise.
                if reads_primitive_id(&plain.host.dxil) == Some(false) {
                    return None;
                }
                let old = victory_shader::emit::set_rect_primitive_varying(true);
                let done = translate(&self.container);
                victory_shader::emit::set_rect_primitive_varying(old);
                match done {
                    Ok(t) if t.host.dxil != plain.host.dxil => {
                        tracing::info!(hash = %self.hash, "rectangle pixel shader reads its primitive id as a varying");
                        Some(t)
                    }
                    Ok(_) => None,
                    Err(e) => {
                        tracing::warn!(hash = %self.hash, error = %e, "rectangle pixel variant does not translate");
                        None
                    }
                }
            })
            .as_ref()
            .or(Some(plain))
    }
}

/// Whether a host pixel shader reads its primitive id: an `SV_PrimitiveID`
/// element (system value 7) in its input signature. Only then does its
/// rectangle variant differ from it (`set_rect_primitive_varying` is read
/// where the translator reads the primitive id, which adds that element).
/// `None` when the container or the signature does not parse.
pub(crate) fn reads_primitive_id(dxil: &[u8]) -> Option<bool> {
    let c = victory_shader::Container::parse(dxil).ok()?;
    let Some(part) = c.part(victory_shader::FourCC::ISG1) else {
        return Some(false);
    };
    let p = part.data;
    let word = |at: usize| p.get(at..at + 4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
    let (count, base) = (word(0)? as usize, word(4)? as usize);
    for i in 0..count {
        let at = base.checked_add(i.checked_mul(32)?)?;
        let name = p.get(word(at + 4)? as usize..)?.split(|&b| b == 0).next()?;
        if word(at + 12)? == 7
            || name.eq_ignore_ascii_case(b"SV_PrimitiveID")
            || name == victory_shader::emit::RECT_PRIMITIVE_VARYING.as_bytes()
        {
            return Some(true);
        }
    }
    Some(false)
}

#[cfg(windows)]
impl Shader {
    /// This mesh shader with only the user outputs `keep` names (what the
    /// pixel shader behind reads), as a shader of its own: for a pipeline
    /// over Metal's mesh output limit. `None` if it does not translate so.
    /// `reads`: the leading components of each input the pixel shader reads
    /// (`victory_shader::emit::input_reads`), for outputs still over the limit once
    /// ordered.
    /// `drop_clip`: also without its clip distances (their values reach the pixel shader
    /// as an input, which a [`Shader::clip_discarding`] variant tests).
    /// The second value: the input (name, index, count) that carries the clip distances,
    /// if the translation found one (`victory_shader::emit::last_clip_alias`).
    pub(crate) fn pruned_mesh(
        &self,
        keep: Vec<(String, u32)>,
        reads: Option<Vec<(String, u32, u8)>>,
        drop_clip: bool,
    ) -> Option<(Arc<Shader>, Option<(String, u32, u8)>)> {
        let old = victory_shader::emit::set_mesh_outputs_keep(Some(keep));
        let old_reads = victory_shader::emit::set_mesh_output_reads(reads);
        let old_drop = victory_shader::emit::set_mesh_drop_clip(drop_clip);
        let done = translate(&self.container);
        let alias = victory_shader::emit::last_clip_alias();
        victory_shader::emit::set_mesh_drop_clip(old_drop);
        victory_shader::emit::set_mesh_output_reads(old_reads);
        victory_shader::emit::set_mesh_outputs_keep(old);
        let t = done.map_err(|e| tracing::warn!(hash = %self.hash, error = %e, "pruned mesh variant does not translate")).ok()?;
        let suffix = if drop_clip { "pc" } else { "p" };
        Some((self.variant(t, suffix), alias))
    }

    /// This pixel shader discarding where any of the first components of an input is
    /// below zero (the clip distances of a mesh shader that left them out), as a shader
    /// of its own. `None` if it does not translate so.
    pub(crate) fn clip_discarding(&self, inputs: Vec<(String, u32, u8)>) -> Option<Arc<Shader>> {
        let old = victory_shader::emit::set_pixel_clip_inputs(Some(inputs));
        let done = translate(&self.container);
        victory_shader::emit::set_pixel_clip_inputs(old);
        let t = done.map_err(|e| tracing::warn!(hash = %self.hash, error = %e, "clip-discarding pixel variant does not translate")).ok()?;
        Some(self.variant(t, "c"))
    }

    fn variant(&self, t: Translated, suffix: &str) -> Arc<Shader> {
        let translated = OnceLock::new();
        let _ = translated.set(Some(t));
        Arc::new(Shader {
            stage: self.stage,
            hash: format!("{}{suffix}", self.hash),
            container: self.container.clone(),
            translated,
            rect_translated: OnceLock::new(),
            probe_resolve: false,
        })
    }
}

#[cfg(windows)]
fn translate(container: &[u8]) -> Result<Translated, String> {
    use victory_shader::{Container, FourCC, HwStage};
    // The translation depends on it (a view index past a capped heap).
    crate::descriptor::host::probe_view_limit();
    let c = Container::parse(container).map_err(|e| e.to_string())?;
    let programs = match c.part(FourCC::DXIL) {
        Some(part) => victory_shader::native_programs(part.data).map_err(|e| e.to_string())?,
        None => Vec::new(),
    };
    let host = crate::shader_cache::host_shader(container)?;
    let stores = programs.is_empty() || programs.iter().any(stores);
    let threads = programs.iter().find_map(|p| match &p.io {
        victory_shader::native::StageIo::Cs(cs) if cs.threads.iter().all(|&n| n > 0) => Some(cs.threads),
        _ => None,
    });
    let used = programs
        .into_iter()
        .find(|p| {
            matches!(
                p.stage,
                HwStage::Vs | HwStage::Ps | HwStage::Ms | HwStage::Cs
            )
        })
        .map(|p| p.used)
        .unwrap_or_default();
    Ok(Translated { host, threads, used, stores })
}

/// The compute pipelines of the console's ray-tracing structure builder
/// (`XboxBvhBuilder.dll`; its programs are the ones with a spilled
/// user-data table) run **all or none**. Its stages feed each other
/// through memory: a stage that runs on what a dropped stage never wrote
/// computes its store offsets from garbage. The structures lie in plain
/// title memory, between the title's own objects, and a root view has no
/// size, so those stores land on the neighbours (run 98, with 14 of 35
/// stages translated: the title died within a second of the first builder
/// submission, on pointers that had become bounding-box bit patterns).
///
/// So a builder dispatch runs only while every builder pipeline the title
/// has created has a host pipeline; the first builder dispatch makes them
/// all on the spot instead of over the next frames (a stage "still being
/// made" would be a dropped stage). One that cannot be made turns the
/// builder off for the rest of the run.
///
/// On Metal (`VICTORY_METAL=compute`) "a host pipeline" means a Metal
/// pipeline too, and a builder dispatch the Metal path drops (no pipeline,
/// no binding, memory by address not ready) is a dropped stage.
///
/// shortcut: and only with `VICTORY_RT_BUILDER=on` (the older
/// `VICTORY_BVH_BUILDER=1` too; [`builder_switch`]), until a run has shown
/// the whole builder and the host side of title memory by address
/// (`memory.rs`, `backend/metal_memory.rs`) working on a card.
#[cfg(windows)]
struct Builder {
    pipelines: Vec<Arc<make::Pending>>,
    /// Every one of `pipelines` has a host pipeline.
    whole: bool,
    /// One could not be made.
    off: bool,
}

#[cfg(windows)]
static BUILDER: Mutex<Builder> = Mutex::new(Builder {
    pipelines: Vec::new(),
    whole: false,
    off: false,
});

/// Whether `shaders` are a pipeline of the structure builder.
#[cfg(windows)]
fn of_builder(shaders: &[Arc<Shader>]) -> bool {
    use victory_shader::{Container, FourCC};
    let [shader] = shaders else { return false };
    if shader.stage != "compute" {
        return false;
    }
    let Ok(c) = Container::parse(&shader.container) else {
        return false;
    };
    c.part(FourCC::DXIL)
        .and_then(|part| victory_shader::native_programs(part.data).ok())
        .is_some_and(|programs| programs.iter().any(victory_shader::spill::is_spilled))
}

/// `VICTORY_BVH_QUARANTINE=1`: what the structure builder's stages store
/// stays in the host's copies and is not copied back into title memory. A
/// check for a first run of the whole builder: a stage that stores where
/// it should not can then not reach the title's own objects (run 98), and
/// the programs that walk the structures read the host's copies anyway.
/// shortcut: not a way to run: the title also reads results back (sizes,
/// counters) and gets none, and a copy's pages are overwritten from title
/// memory when the title writes them.
#[cfg(windows)]
pub(crate) fn builder_quarantined(this: This) -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    is_builder(this) && *ON.get_or_init(|| std::env::var_os("VICTORY_BVH_QUARANTINE").is_some_and(|v| v == "1"))
}

/// Whether the title's pipeline `this` is one of the structure builder's.
#[cfg(windows)]
pub(crate) fn is_builder(this: This) -> bool {
    !this.is_null() && pipeline(this).builder
}

/// A stage of the builder was dropped after all: none runs from here on.
#[cfg(windows)]
pub(crate) fn builder_off(why: &'static str) {
    if !builder_asked() {
        return;
    }
    let mut b = BUILDER.lock().unwrap_or_else(|e| e.into_inner());
    if !b.off {
        b.off = true;
        tracing::warn!(why, "the ray-tracing structure builder is turned off for the rest of the run: its stages run all or none");
    }
}

/// `VICTORY_RT_BUILDER` (`rt`) and the older `VICTORY_BVH_BUILDER`
/// (`legacy`): whether the structure builder is asked for. `on`/`1` asks,
/// `off`/`0` does not (whatever the older switch says); unset (or empty)
/// leaves it to `VICTORY_BVH_BUILDER=1`. Anything else does not ask
/// (`Err` carries it, for a warning). Default: off.
pub(crate) fn builder_switch(rt: Option<&str>, legacy: Option<&str>) -> Result<bool, String> {
    match rt.map(str::trim) {
        Some("on" | "1") => Ok(true),
        Some("off" | "0") => Ok(false),
        None | Some("") => Ok(legacy.is_some_and(|v| v.trim() == "1")),
        Some(other) => Err(other.to_owned()),
    }
}

/// Whether the structure builder is asked for ([`builder_switch`] of the
/// environment), read once.
pub(crate) fn builder_asked() -> bool {
    static ASKED: OnceLock<bool> = OnceLock::new();
    *ASKED.get_or_init(|| {
        let rt = std::env::var("VICTORY_RT_BUILDER").ok();
        let legacy = std::env::var("VICTORY_BVH_BUILDER").ok();
        match builder_switch(rt.as_deref(), legacy.as_deref()) {
            Ok(on) => {
                if on {
                    tracing::warn!("VICTORY_RT_BUILDER=on: the title's ray-tracing structure builder may run (experimental)");
                }
                on
            }
            Err(value) => {
                tracing::warn!(%value, "VICTORY_RT_BUILDER: not on or off; the ray-tracing structure builder stays off");
                false
            }
        }
    })
}

/// Whether the builder is asked for and has not been turned off: the
/// title's rays may find structures (no pipelines made, unlike
/// [`builder_runs`]).
#[cfg(windows)]
pub(crate) fn builder_on() -> bool {
    builder_asked() && !BUILDER.lock().unwrap_or_else(|e| e.into_inner()).off
}

/// Builder dispatches recorded so far (logged at powers of two).
#[cfg(windows)]
static BUILDER_DISPATCHES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A builder dispatch was recorded for the host (`what`: its pipeline;
/// `kind`: how, logged the first time for each pipeline).
#[cfg(windows)]
pub(crate) fn builder_dispatched(what: &str, kind: BuilderDispatch) {
    let n = BUILDER_DISPATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if n.is_power_of_two() {
        tracing::info!(dispatches = n, frame = crate::frame::current(), pipeline = %what, "ray-tracing structure builder: dispatches recorded");
    }
    if kind != BuilderDispatch::Groups {
        static SEEN: Mutex<Vec<(String, BuilderDispatch)>> = Mutex::new(Vec::new());
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        // once per pipeline and kind (a tail's thread count is not a kind of its own)
        if !seen.iter().any(|(n, k)| n == what && std::mem::discriminant(k) == std::mem::discriminant(&kind)) {
            seen.push((what.to_owned(), kind));
            tracing::info!(pipeline = %what, ?kind, frame = crate::frame::current(), "ray-tracing structure builder: first dispatch of this kind for the pipeline");
        }
    }
}

/// How a builder dispatch was recorded ([`builder_dispatched`]).
#[cfg(windows)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BuilderDispatch {
    /// Whole groups.
    Groups,
    /// A `DispatchX` count of threads whose last group is partial: `threads`
    /// run (the translation's tail, `USER_DISPATCH_THREADS_X`).
    Tail { threads: u32 },
    /// Indirect: clamped at `VICTORY_RT_INDIRECT_GROUPS` groups a record
    /// (else `VICTORY_METAL_INDIRECT_GROUPS`); a clamp turns the builder off.
    Indirect,
}

/// `VICTORY_RT_INDIRECT_GROUPS=<n>`: the indirect clamp's work groups per
/// record for the structure builder's dispatches only (1..=2^20, as
/// `VICTORY_METAL_INDIRECT_GROUPS`, which applies otherwise). A clamped
/// builder dispatch ran in part, so the builder turns off; this lets its
/// stages through without raising the budget of every other indirect
/// dispatch. The clamp and the fuse stay on.
#[cfg(windows)]
pub(crate) fn builder_indirect_budget() -> Option<victory_metal::indirect::RecordBudget> {
    static BUDGET: std::sync::OnceLock<Option<victory_metal::indirect::RecordBudget>> = std::sync::OnceLock::new();
    *BUDGET.get_or_init(|| {
        let groups = std::env::var("VICTORY_RT_INDIRECT_GROUPS").ok()?.trim().parse::<u32>().ok()?;
        // Its own budget for every record (`VICTORY_METAL_INDIRECT_UNCUT` too).
        let groups = groups.clamp(1, 1 << 20);
        Some(victory_metal::indirect::RecordBudget { groups, uncut: groups, ..victory_metal::indirect::record_budget() })
    })
}

/// The host pipelines' names of the builder, once it runs (for logs that
/// only have a name, e.g. the frame package's runs).
#[cfg(windows)]
static BUILDER_NAMES: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// Whether `name` is a host pipeline name of the running builder.
#[cfg(windows)]
pub(crate) fn is_builder_name(name: &str) -> bool {
    let names = BUILDER_NAMES.lock().unwrap_or_else(|e| e.into_inner());
    !names.is_empty() && names.iter().any(|n| n == name)
}

/// At a dispatch of a builder pipeline: whether the builder runs (see
/// [`Builder`]).
#[cfg(windows)]
pub(crate) fn builder_runs() -> bool {
    if !builder_asked() {
        return false;
    }
    let mut b = BUILDER.lock().unwrap_or_else(|e| e.into_inner());
    if b.off {
        return false;
    }
    if b.whole {
        return true;
    }
    let metal = crate::backend::metal::mode() == crate::backend::metal::Mode::Compute;
    let missing = b.pipelines.iter().filter(|p| !make::now(p) || (metal && !make::metal_now(p))).count();
    if missing > 0 {
        b.off = true;
        tracing::warn!(
            missing,
            of = b.pipelines.len(),
            "the ray-tracing structure builder stays off: not all of its programs have a host pipeline, and its stages run all or none"
        );
        return false;
    }
    *BUILDER_NAMES.lock().unwrap_or_else(|e| e.into_inner()) =
        b.pipelines.iter().filter_map(|p| p.host().map(|h| h.name.clone())).collect();
    tracing::info!(
        pipelines = b.pipelines.len(),
        metal,
        "the ray-tracing structure builder runs: all of its programs have host pipelines"
    );
    b.whole = true;
    true
}

/// Whether a console program can store to buffer memory: it has a buffer,
/// typed-buffer, scalar-memory, flat or global store or atomic, or code
/// that is not all known (an instruction of those kinds outside our table,
/// an indirect jump, code that does not decode). Stores to textures
/// (image instructions) and to the program's own scratch memory do not
/// count: neither reaches a buffer's host copy. After upstream #413,
/// which leaves scalar-memory stores out and counts image stores.
#[cfg(windows)]
fn stores(program: &victory_shader::NativeProgram) -> bool {
    use victory_shader::gfx10::{Encoding, decode};
    let Ok(code) = decode(&program.code) else {
        return true;
    };
    code.iter().any(|i| {
        let name = i.name();
        match i.encoding {
            Encoding::Mubuf
            | Encoding::Mtbuf
            | Encoding::Smem
            | Encoding::Flat
            | Encoding::Global => name.is_none_or(|n| {
                (n.contains("store") || n.contains("atomic")) && !n.contains("scratch")
            }),
            Encoding::Sop1 => name.is_none_or(|n| matches!(n, "s_setpc_b64" | "s_swappc_b64")),
            _ => false,
        }
    })
}

#[repr(C)]
struct Pipeline {
    object: Object,
    packet: [u32; 8],
    /// Each used stage's container.
    shaders: Vec<Arc<Shader>>,
    /// Whether a list has bound it yet (its shaders are logged then).
    bound: std::sync::atomic::AtomicBool,
    /// What its host pipeline is made from, and the host pipeline once made
    /// (by a worker: the title may release the pipeline meanwhile).
    #[cfg(windows)]
    host: Arc<make::Pending>,
    /// One of the ray-tracing structure builder's ([`Builder`]).
    #[cfg(windows)]
    builder: bool,
}
const _: () = assert!(offset_of!(Pipeline, packet) == 0x10);

/// Stage names, in description order.
const GRAPHICS_STAGES: [&str; 5] = ["vertex", "pixel", "domain", "hull", "geometry"];

fn pipeline<'a>(this: This) -> &'a Pipeline {
    // SAFETY: the title passes one of our pipelines.
    unsafe { &*this.cast::<Pipeline>() }
}

/// List method: logs each pipeline's shaders the first time a list binds
/// it, so a run lists the shaders its frames need first.
pub(crate) fn bound(this: This) {
    if this.is_null() {
        return;
    }
    let p = pipeline(this);
    if p.bound.swap(true, std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    let frame = crate::frame::current();
    for shader in &p.shaders {
        tracing::debug!(pipeline = ?this, frame, stage = shader.stage, size = shader.container.len(), hash = %shader.hash, "first bind");
    }
}

/// The host pipeline of a title pipeline; `None` if one of its shaders does
/// not translate, the host refuses it, or it is still being made (its first
/// use starts that, see [`make`]).
#[cfg(windows)]
pub(crate) fn host_pipeline<'a>(this: This) -> Option<&'a host::HostPipeline> {
    if this.is_null() {
        return None;
    }
    make::ready(&pipeline(this).host)
}

/// Host pipelines queued and not made yet.
#[cfg(windows)]
pub(crate) fn making() -> u64 {
    make::waiting()
}

/// Draws and dispatches dropped since the last [`take_drops`], by reason
/// (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
static DROPS: Mutex<Option<HashMap<String, u64>>> = Mutex::new(None);

/// Shader hashes as printed in the pipeline diagnostics.
#[cfg(all(windows, feature = "diagnostics"))]
fn parse_skip_hashes(value: &str) -> Vec<String> {
    value
        .split(',')
        .map(str::trim)
        .filter(|hash| !hash.is_empty())
        .filter_map(|hash| {
            if hash.len() == 16 && hash.bytes().all(|byte| byte.is_ascii_hexdigit()) {
                Some(hash.to_ascii_lowercase())
            } else {
                tracing::warn!(
                    hash,
                    "VICTORY_SKIP_PIPELINES expects 16-digit shader hashes"
                );
                None
            }
        })
        .collect()
}

#[cfg(all(windows, feature = "diagnostics"))]
fn skipped_shader(p: &Pipeline) -> Option<&str> {
    static HASHES: OnceLock<Vec<String>> = OnceLock::new();
    let hashes = HASHES.get_or_init(|| {
        let value = std::env::var("VICTORY_SKIP_PIPELINES").unwrap_or_default();
        parse_skip_hashes(&value)
    });
    if hashes.is_empty() {
        return None;
    }
    p.shaders
        .iter()
        .find(|shader| hashes.contains(&shader.hash))
        .map(|shader| shader.hash.as_str())
}

#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn is_skipped(this: This) -> bool {
    !this.is_null() && skipped_shader(pipeline(this)).is_some()
}

/// Counts a draw or dispatch of `this` intentionally skipped or dropped
/// for want of a host pipeline (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn note_drop(this: This) {
    let why = if this.is_null() {
        Some("no pipeline set".to_owned())
    } else {
        let p = pipeline(this);
        skipped_shader(p)
            .map(|hash| format!("skipped shader {hash}"))
            .or_else(|| make::missing(&p.host))
    };
    if let Some(why) = why {
        note_why(why);
    }
}

/// Counts a draw or dispatch dropped for `why` (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn note_why(why: String) {
    crate::capture::op(0, || format!("DROPPED {why}"));
    let mut drops = DROPS.lock().unwrap_or_else(|e| e.into_inner());
    *drops.get_or_insert_with(HashMap::new).entry(why).or_default() += 1;
}

/// The drops counted since the last call, most first (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn take_drops() -> Vec<(String, u64)> {
    let drops = DROPS.lock().unwrap_or_else(|e| e.into_inner()).take();
    let mut drops: Vec<(String, u64)> = drops.into_iter().flatten().collect();
    // Frame reports only show the first 40 reasons. Keep ties ordered so
    // a HashMap iteration order change cannot change which reasons appear.
    drops.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    drops
}

/// The stage's container, if it has one.
fn copy(stage: &'static str, code: &Bytecode) -> Option<Arc<Shader>> {
    if code.code.is_null() || code.size == 0 {
        return None;
    }
    // SAFETY: the title passes `size` bytes of shader code.
    Some(shader(stage, unsafe {
        std::slice::from_raw_parts(code.code, code.size)
    }))
}

fn hand_out(
    shaders: Vec<Arc<Shader>>,
    #[cfg(windows)] graphics: Option<Box<host::GraphicsState>>,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    tracing::trace!(?shaders, "pipeline state");
    #[cfg(windows)]
    let host = Arc::new(make::Pending::new(shaders.clone(), graphics));
    #[cfg(windows)]
    make::early(&host);
    #[cfg(windows)]
    let builder = of_builder(&shaders);
    #[cfg(windows)]
    if builder {
        // Another stage: the group is looked at again at its next dispatch.
        let mut b = BUILDER.lock().unwrap_or_else(|e| e.into_inner());
        b.pipelines.push(host.clone());
        b.whole = false;
    }
    let pipeline = Box::new(Pipeline {
        object: Object::new(&FUNCTIONS),
        packet: [0; 8],
        #[cfg(windows)]
        host,
        #[cfg(windows)]
        builder,
        shaders,
        bound: std::sync::atomic::AtomicBool::new(false),
    });
    // Its address names it from here on (the box does not move); cleared
    // when it is dropped (`Drop for Pipeline`), also when not handed out.
    #[cfg(windows)]
    pipeline.host.set_title(std::ptr::from_ref::<Pipeline>(&pipeline) as usize);
    object::hand_out(PIPELINE, pipeline, iid, &PIPELINE_IIDS, out)
}

#[cfg(windows)]
impl Drop for Pipeline {
    fn drop(&mut self) {
        self.host.set_title(0);
    }
}

/// Device method.
pub(crate) extern "system" fn create_graphics(
    _: This,
    desc: *const GraphicsHead,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    let stages = GRAPHICS_STAGES.iter().zip(&desc.stages);
    let shaders = stages.filter_map(|(s, c)| copy(s, c)).collect();
    hand_out(
        shaders,
        #[cfg(windows)]
        None,
        iid,
        out,
    )
}

/// Device method.
pub(crate) extern "system" fn create_compute(
    _: This,
    desc: *const ComputeHead,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    hand_out(
        copy("compute", &desc.stage).into_iter().collect(),
        #[cfg(windows)]
        None,
        iid,
        out,
    )
}

/// Device method 0x1f0: the plain compute description plus console
/// extensions `(desc, extension count, extensions, iid, out)`.
/// shortcut: the extensions (console shader settings) are ignored, as is
/// the rest of the description.
pub(crate) mod deserialize_x;

pub(crate) extern "system" fn create_compute_x(
    this: This,
    desc: *const ComputeHead,
    _extensions: u32,
    _extended: *const u8,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    create_compute(this, desc, iid, out)
}

/// Safely copies a caller-supplied blob up to `MAX` bytes for diagnostics.
fn read_blob<const MAX: usize>(blob: deserialize_x::RawBlob) -> Option<Vec<u8>> {
    if blob.data.is_null() || blob.size == 0 || blob.size > MAX {
        return None;
    }
    let mut bytes = vec![0u8; blob.size];
    #[cfg(windows)]
    {
        crate::host::read_into(blob.data, &mut bytes).then_some(bytes)
    }
    #[cfg(not(windows))]
    {
        // SAFETY: non-null caller pointer of `blob.size` bytes.
        bytes.copy_from_slice(unsafe { std::slice::from_raw_parts(blob.data, blob.size) });
        Some(bytes)
    }
}

/// Device method `0x218` (`ID3D12Device::DeserializeComputePipelineStateX`).
///
/// Takes a 72-byte [`deserialize_x::DeserializedComputeDesc`] holding precompiled
/// console `FSPX` compute sections (hardware state, header, 256-byte-aligned
/// GFX10 ISA, and auxiliary binding metadata) rather than a DXBC container.
///
/// Intentionally returns `E_NOTIMPL` (with `*out = null`) so both the title
/// (`title+0x247fe25` -> `title+0x247fe66`) and `amd_fidelityfx_upscaler_xbox.dll`
/// immediately take their built-in fallback to slot `0x1f0`
/// (`CreateComputePipelineStateX`) with the full DXBC+FSSM container. That
/// keeps disk shader-cache keys, shader-name filters (`too_dear`,
/// `without_structures`), and `of_builder` intact.
pub(crate) extern "system" fn deserialize_compute_x(
    _: This,
    desc: *const deserialize_x::DeserializedComputeDesc,
    _iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    use std::sync::atomic::{AtomicU32, Ordering};
    // SAFETY: caller provides `desc` and `out` (either may be null).
    let Some(desc) = (unsafe { deserialize_x::prepare_call(desc, out.cast()) }) else {
        return E_INVALIDARG;
    };
    static CALLS: AtomicU32 = AtomicU32::new(0);
    let calls = CALLS.fetch_add(1, Ordering::Relaxed) + 1;
    if calls == 1 {
        let s = deserialize_x::summarize_deserialized_compute(desc);
        let state = read_blob::<{ deserialize_x::DESERIALIZED_STATE_SIZE }>(desc.state)
            .and_then(|b| deserialize_x::parse_compute_state(&b));
        let aux = read_blob::<0x4000>(desc.aux).and_then(|b| deserialize_x::parse_aux_summary(&b));
        tracing::info!(
            calls,
            has_root = s.has_root,
            state_size = s.state_size,
            state_ok = s.state_ok,
            header_size = s.header_size,
            header_ok = s.header_ok,
            code_size = s.code_size,
            code_aligned = s.code_aligned,
            aux_size = s.aux_size,
            aux_records = ?s.aux_record_count,
            state_tag = ?state.map(|st| st.words[0]),
            threads = ?state.map(|st| st.threads),
            vgprs = ?state.map(|st| st.vgprs()),
            user_sgprs = ?state.map(|st| st.user_sgprs()),
            lds_bytes = ?state.map(|st| st.lds_bytes()),
            aux_version = ?aux.map(|a| a.version),
            aux_payload = ?aux.map(|a| a.payload_size),
            aux_code_dwords = ?aux.map(|a| a.code_dwords),
            aux_total = ?aux.map(|a| a.record_count),
            aux_root = ?aux.map(|a| a.root_records),
            aux_res = ?aux.map(|a| a.resource_records),
            aux_hash = ?aux.map(|a| a.hash_records),
            aux_other = ?aux.map(|a| a.other_records),
            "DeserializeComputePipelineStateX (0x218): returning E_NOTIMPL so callers fall back to CreateComputePipelineStateX (0x1f0) with full DXBC"
        );
    } else if calls.is_power_of_two() {
        let s = deserialize_x::summarize_deserialized_compute(desc);
        tracing::debug!(
            calls,
            has_root = s.has_root,
            state_size = s.state_size,
            state_ok = s.state_ok,
            header_size = s.header_size,
            header_ok = s.header_ok,
            code_size = s.code_size,
            code_aligned = s.code_aligned,
            aux_size = s.aux_size,
            aux_records = ?s.aux_record_count,
            "DeserializeComputePipelineStateX (0x218) fallback count"
        );
    }
    E_NOTIMPL
}

/// A pipeline described as a stream: its size and the subobjects, each a
/// type then its data, padded to 8 bytes.
#[repr(C)]
pub(crate) struct StreamDesc {
    size: usize,
    stream: *const u8,
}

/// A subobject type's size (type included), and the stage it is if it is a
/// shader. The console numbers amplification and mesh shaders 23 and 24
/// (PC: 24 and 25); its own types from 25 on are not sized yet.
fn subobject(kind: u32) -> Option<(usize, Option<&'static str>)> {
    let stage = |name| Some((24, Some(name)));
    match kind {
        1 => stage("vertex"),
        2 => stage("pixel"),
        3 => stage("domain"),
        4 => stage("hull"),
        5 => stage("geometry"),
        6 => stage("compute"),
        23 => stage("amplification"),
        24 => stage("mesh"),
        0 => Some((16, None)),
        12 | 19 => Some((24, None)),
        7 | 15 => Some((40, None)),
        8 => Some((336, None)),
        10 => Some((48, None)),
        11 => Some((56, None)),
        17 => Some((16, None)),
        21 => Some((64, None)),
        22 => Some((32, None)),
        9 | 13 | 14 | 16 | 18 | 20 => Some((8, None)),
        _ => None,
    }
}

/// Device method: a pipeline from a stream; the shaders are kept, and the
/// graphics state for the host pipeline.
pub(crate) extern "system" fn create_stream(
    _: This,
    desc: *const StreamDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if desc.stream.is_null() {
        return E_INVALIDARG;
    }
    let mut shaders = Vec::new();
    #[cfg(windows)]
    let mut graphics = host::GraphicsState::default();
    let mut at = 0;
    while at + 8 <= desc.size {
        // SAFETY: inside the stream the title passes.
        let kind = unsafe { desc.stream.add(at).cast::<u32>().read_unaligned() };
        let Some((size, stage)) = subobject(kind) else {
            tracing::warn!(
                kind,
                at,
                "pipeline subobject of unknown size; the rest is ignored"
            );
            break;
        };
        if let Some(stage) = stage {
            // SAFETY: a shader subobject has its bytecode at +8.
            let code = unsafe { &*desc.stream.add(at + 8).cast::<Bytecode>() };
            shaders.extend(copy(stage, code));
        }
        #[cfg(windows)]
        // SAFETY: a whole subobject of this kind lies at `at`.
        unsafe {
            graphics.read(kind, desc.stream.add(at))
        };
        at += size;
    }
    hand_out(
        shaders,
        #[cfg(windows)]
        Some(Box::new(graphics)),
        iid,
        out,
    )
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &PIPELINE_IIDS).then_some(this);
    object::answer(PIPELINE, iid, found, out)
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Pipeline>(this)
}

/// IUnknown 3, object 4, device child 1, pipeline 3.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<PIPELINE, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    Table::new(f)
};

/// Architecture-neutral pipeline description (T2.3a); compiles on every
/// target, unlike the Windows-only D3D12 host module below.
pub(crate) mod desc;
/// Cross-platform host-pipeline handle: Windows re-exports the D3D12
/// implementation (`host_d3d12`); non-Windows exposes a description-only
/// handle (`host_macos`).
pub(crate) mod host;
#[cfg(windows)]
mod host_d3d12;
#[cfg(not(windows))]
mod host_macos;
#[cfg(windows)]
mod library;
#[cfg(windows)]
pub(crate) mod make;

/// Lets the pipeline library's mapped file go from memory when no pipeline
/// has loaded for a while (`library::trim`); called by the host's sweep.
#[cfg(windows)]
pub(crate) fn trim_library() {
    library::trim();
}

/// The pipeline library's part of the report when the host device is
/// removed (`library::removal_note`).
#[cfg(windows)]
pub(crate) fn library_removal_note() -> String {
    library::removal_note()
}

/// Keeps compiled host pipelines, and the list of title pipelines to start
/// early, in `dir` (a folder of the cache) across runs.
#[cfg(windows)]
pub fn use_pipeline_cache(dir: std::path::PathBuf) {
    library::use_pipeline_cache(dir);
}

/// Saves the pipeline cache now if anything was added (at the end of a run).
#[cfg(windows)]
pub fn save_pipeline_cache() {
    library::save(true);
}

#[cfg(test)]
mod tests {
    #[test]
    fn rt_builder_switch_is_off_by_default_and_parses() {
        use super::builder_switch as sw;
        // Default off.
        assert_eq!(sw(None, None), Ok(false));
        assert_eq!(sw(Some(""), None), Ok(false));
        // The new switch.
        assert_eq!(sw(Some("on"), None), Ok(true));
        assert_eq!(sw(Some(" 1 "), None), Ok(true));
        assert_eq!(sw(Some("off"), None), Ok(false));
        assert_eq!(sw(Some("0"), None), Ok(false));
        // The older one, only while the new one is unset; off wins.
        assert_eq!(sw(None, Some("1")), Ok(true));
        assert_eq!(sw(Some(""), Some("1")), Ok(true));
        assert_eq!(sw(None, Some("yes")), Ok(false));
        assert_eq!(sw(Some("off"), Some("1")), Ok(false));
        assert_eq!(sw(Some("on"), Some("0")), Ok(true));
        // Anything else stays off, reported.
        assert_eq!(sw(Some("true"), Some("1")), Err("true".to_owned()));
        assert_eq!(sw(Some("ON"), None), Err("ON".to_owned()));
    }

    #[cfg(windows)]
    #[test]
    fn hit_shading_follows_the_builder_unless_asked() {
        use super::make::resolve_made;
        assert!(!resolve_made(None, false));
        assert!(resolve_made(None, true));
        assert!(resolve_made(Some("1"), false));
        assert!(!resolve_made(Some("0"), true));
        assert!(resolve_made(Some("yes"), true));
        assert!(!resolve_made(Some("yes"), false));
    }

    #[cfg(all(windows, feature = "diagnostics"))]
    #[test]
    fn skip_hashes_accepts_full_hashes_only() {
        assert!(super::parse_skip_hashes(" , ").is_empty());
        assert_eq!(
            super::parse_skip_hashes(" 0123456789ABCDEF, 0123456789abcde, xyz, 0011223344556677,"),
            ["0123456789abcdef", "0011223344556677"]
        );
    }

    use super::*;
    use crate::object::{S_OK, slot};

    fn shaders(p: This) -> Vec<(&'static str, Vec<u8>)> {
        pipeline(p)
            .shaders
            .iter()
            .map(|s| (s.stage, s.container.clone()))
            .collect()
    }

    #[test]
    fn pipelines_keep_their_shaders() {
        let (vs, ps) = ([1u8, 2, 3], [4u8; 5]);
        let none = || Bytecode {
            code: std::ptr::null(),
            size: 0,
        };
        let desc = GraphicsHead {
            root: std::ptr::null(),
            stages: [
                Bytecode {
                    code: vs.as_ptr(),
                    size: vs.len(),
                },
                Bytecode {
                    code: ps.as_ptr(),
                    size: ps.len(),
                },
                none(),
                none(),
                none(),
            ],
        };
        let mut p = std::ptr::null();
        assert_eq!(
            create_graphics(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut p),
            S_OK
        );
        assert_eq!(
            shaders(p),
            [("vertex", vs.to_vec()), ("pixel", ps.to_vec())]
        );
        // A second pipeline with the same pixel shader shares its container.
        let mut q = std::ptr::null();
        create_graphics(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut q);
        assert!(Arc::ptr_eq(
            &pipeline(p).shaders[1],
            &pipeline(q).shaders[1]
        ));
        assert_eq!(slot::<extern "system" fn(This) -> u32>(p, 0x10)(p), 0);
    }

    /// The stream layout the title builds (title+0x86f090): root
    /// signature, five shader slots (the first a mesh shader), blend, sample
    /// mask, rasterizer, depth-stencil 1, sample description, input layout,
    /// topology, render target and depth formats: 0x2b0 bytes.
    #[test]
    fn streams_yield_their_shaders() {
        let (ms, ps) = ([9u8; 7], [4u8; 5]);
        let mut stream = vec![0u8; 0x2b0];
        let mut put = |at: usize, v: u64| stream[at..at + 8].copy_from_slice(&v.to_le_bytes());
        for (at, kind) in [
            (0x10, 24),
            (0x28, 2),
            (0x40, 3),
            (0x58, 4),
            (0x70, 5),
            (0x88, 8),
            (0x1d8, 9),
            (0x1e0, 10),
            (0x210, 21),
            (0x250, 17),
            (0x260, 12),
            (0x278, 14),
            (0x280, 15),
            (0x2a8, 16),
        ] {
            put(at, kind);
        }
        put(0x18, ms.as_ptr() as u64);
        put(0x20, ms.len() as u64);
        put(0x30, ps.as_ptr() as u64);
        put(0x38, ps.len() as u64);
        // Topology type 3 (triangles), one render target of format 28.
        put(0x278, 14 | 3 << 32);
        put(0x280, 15 | 28 << 32);
        put(0x2a0, 1 << 32);
        let desc = StreamDesc {
            size: stream.len(),
            stream: stream.as_ptr(),
        };
        let mut p = std::ptr::null();
        let hr = create_stream(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut p);
        assert_eq!(hr, S_OK);
        assert_eq!(shaders(p), [("mesh", ms.to_vec()), ("pixel", ps.to_vec())]);
        #[cfg(windows)]
        {
            let g = pipeline(p).host.graphics.as_deref().unwrap();
            assert_eq!(g.topology.0, 3);
            assert_eq!(
                (g.targets.NumRenderTargets, g.targets.RTFormats[0].0),
                (1, 28)
            );
        }
    }

    #[test]
    fn deserialize_compute_x_validates_zeroes_out_and_triggers_fallback() {
        use deserialize_x::{
            DESERIALIZED_HEADER_SIZE, DESERIALIZED_STATE_SIZE, DeserializedComputeDesc, RawBlob,
        };

        #[repr(align(256))]
        struct AlignedCode([u8; 0x180]);
        let code = AlignedCode([0u8; 0x180]);
        let state = [0u8; DESERIALIZED_STATE_SIZE];
        let header = [0u8; DESERIALIZED_HEADER_SIZE];
        let aux = [0u8; 0x118];
        let desc = DeserializedComputeDesc {
            root: std::ptr::dangling(),
            state: RawBlob {
                data: state.as_ptr(),
                size: state.len(),
            },
            header: RawBlob {
                data: header.as_ptr(),
                size: header.len(),
            },
            code: RawBlob {
                data: code.0.as_ptr(),
                size: code.0.len(),
            },
            aux: RawBlob {
                data: aux.as_ptr(),
                size: aux.len(),
            },
        };

        let mut out: This = std::ptr::dangling();
        assert_eq!(
            deserialize_compute_x(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut out),
            E_NOTIMPL
        );
        assert!(out.is_null());

        let mut out: This = std::ptr::dangling();
        assert_eq!(
            deserialize_compute_x(std::ptr::null(), std::ptr::null(), &PIPELINE_IIDS[0], &mut out),
            E_INVALIDARG
        );
        assert!(out.is_null());

        assert_eq!(
            deserialize_compute_x(std::ptr::null(), &desc, &PIPELINE_IIDS[0], std::ptr::null_mut()),
            E_NOTIMPL
        );
    }
}
