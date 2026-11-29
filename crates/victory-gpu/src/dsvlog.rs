//! Depth view diagnostics (builds with diagnostics only): where the title's
//! depth textures and depth views come from, and whether the view record a
//! draw resolves its depth target from is still the one the title bound.
//!
//! Asked by the cascade shadow question (f941: the 34 cascade shadow draws
//! went to a 16x8 depth texture while the 1024x4096 atlas was only
//! cleared): each line names the resource's size, format, flags, where its
//! memory is and the title code that asked, so a log shows whether the title
//! made and bound the small texture itself.
//!
//! Lines: `depth texture made` (one per depth texture, capped),
//! `depth view written` (one per slot and resource pair, capped, plus each
//! slot that is written again with another resource), and
//! `depth target record changed under a draw` (a draw whose bound depth
//! view slot names another view than when the title set the targets;
//! counted, the first ones logged). `VICTORY_DSV_LOG=0` turns them off.

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Lines of each kind logged at most (then only counted).
const LINES: u64 = 400;

fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_DSV_LOG").is_none_or(|v| v != "0"))
}

static MADE: AtomicU64 = AtomicU64::new(0);
static WRITTEN: AtomicU64 = AtomicU64::new(0);
static REUSED: AtomicU64 = AtomicU64::new(0);
static CHANGED: AtomicU64 = AtomicU64::new(0);

/// Slot → the resource its last depth view named, and the (slot, resource)
/// pairs already logged.
struct Slots {
    last: HashMap<u64, usize>,
    seen: std::collections::HashSet<(u64, usize)>,
}

static SLOTS: Mutex<Option<Slots>> = Mutex::new(None);
static VIEWS_PER: Mutex<Option<HashMap<usize, u32>>> = Mutex::new(None);

/// Metal draws since the last histogram line, by the bound depth target's
/// size (none: `(0, 0)`) and whether the draw is a cascade shadow draw.
struct Histogram {
    since: Option<std::time::Instant>,
    counts: std::collections::BTreeMap<(u64, u32, bool), u64>,
}

static HISTOGRAM: Mutex<Histogram> = Mutex::new(Histogram { since: None, counts: std::collections::BTreeMap::new() });

/// A Metal draw with a depth target of `size` (width, height): counted, and
/// every 10 s a line `depth targets of draws` with the counts since the
/// last (cascade shadow draws apart), to tell which shadow targets the
/// title draws into in which scene.
pub(crate) fn draw_depth(size: Option<(u64, u32)>, draw: &str) {
    if !on() {
        return;
    }
    let cascade = draw.contains("CascadeShadows");
    let (w, h) = size.unwrap_or((0, 0));
    let mut hist = HISTOGRAM.lock().unwrap_or_else(|e| e.into_inner());
    *hist.counts.entry((w, h, cascade)).or_insert(0) += 1;
    let now = std::time::Instant::now();
    let since = *hist.since.get_or_insert(now);
    if now.duration_since(since).as_secs() >= 10 {
        let counts: Vec<String> = hist
            .counts
            .iter()
            .map(|((w, h, c), n)| format!("{w}x{h}{}:{n}", if *c { "(cascade)" } else { "" }))
            .collect();
        hist.counts.clear();
        hist.since = Some(now);
        drop(hist);
        tracing::info!(counts = counts.join(" "), "depth targets of draws");
    }
}

/// The title code that called the device method now running: the return
/// addresses above it (module offset where one is known).
#[inline(never)]
pub(crate) fn callers() -> String {
    use windows_sys::Win32::System::Diagnostics::Debug::RtlCaptureStackBackTrace;
    use windows_sys::Win32::System::LibraryLoader::{
        GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, GetModuleHandleExW,
    };
    let mut frames = [std::ptr::null_mut(); 6];
    // SAFETY: room for six frames; skips this function.
    let n = unsafe { RtlCaptureStackBackTrace(1, frames.len() as u32, frames.as_mut_ptr(), std::ptr::null_mut()) };
    let mut out = Vec::new();
    for &f in &frames[..n as usize] {
        let mut module = std::ptr::null_mut();
        // SAFETY: looks up the module holding the address, no reference.
        let found = unsafe {
            GetModuleHandleExW(
                GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                f as *const u16,
                &mut module,
            )
        };
        out.push(if found != 0 { format!("{module:?}+{:#x}", f as usize - module as usize) } else { format!("{f:?}") });
    }
    out.join(" ")
}

/// A depth texture the title made (`what`: its memory).
pub(crate) fn texture_made(resource: usize, desc: &crate::resource::ResourceDesc, what: &str) {
    if !on() {
        return;
    }
    if MADE.fetch_add(1, Relaxed) < LINES {
        tracing::info!(
            resource = format_args!("{resource:#x}"),
            width = desc.width,
            height = desc.height,
            layers = desc.depth_or_array_size,
            mips = desc.mip_levels,
            format = desc.format,
            flags = format_args!("{:#x}", desc.flags),
            memory = what,
            callers = callers(),
            "depth texture made"
        );
    }
}

/// The title wrote a depth view of `resource` (`words`: its description,
/// none for the resource's own) at `handle`.
pub(crate) fn view_written(handle: u64, resource: usize, words: Option<&[u32; 6]>) {
    if !on() || handle == 0 {
        return;
    }
    WRITTEN.fetch_add(1, Relaxed);
    let (new_pair, before) = {
        let mut slots = SLOTS.lock().unwrap_or_else(|e| e.into_inner());
        let s = slots.get_or_insert_with(|| Slots { last: HashMap::new(), seen: Default::default() });
        let before = s.last.insert(handle, resource);
        (s.seen.insert((handle, resource)), before)
    };
    let reused = before.is_some_and(|b| b != resource);
    if reused {
        REUSED.fetch_add(1, Relaxed);
    }
    // Per resource its first two views, and every reuse (all capped): the
    // shadow cube slices alone filled a single cap before the small
    // targets were made (run char2A).
    let first_views = {
        let mut views = VIEWS_PER.lock().unwrap_or_else(|e| e.into_inner());
        let n = views.get_or_insert_with(HashMap::new).entry(resource).or_insert(0);
        *n += 1;
        *n <= 2
    };
    static LOGGED: AtomicU64 = AtomicU64::new(0);
    if ((new_pair && first_views) || reused) && LOGGED.fetch_add(1, Relaxed) < 4 * LINES {
        tracing::info!(
            slot = format_args!("{handle:#x}"),
            resource = format_args!("{resource:#x}"),
            texture = crate::resource::describe(resource as crate::object::This),
            view = ?words,
            before = ?before.map(|b| format!("{b:#x} {}", crate::resource::describe(b as crate::object::This))),
            writes = WRITTEN.load(Relaxed),
            slot_reuses = REUSED.load(Relaxed),
            callers = callers(),
            "depth view written"
        );
    }
}

/// A draw resolves its depth target from the record at the bound slot
/// (`now`); the title bound `then` (as it was when it set the targets).
pub(crate) fn target_record_at_draw(slot: u64, then: Option<usize>, now: Option<usize>, draw: &str) {
    if !on() || then == now {
        return;
    }
    let n = CHANGED.fetch_add(1, Relaxed) + 1;
    if n <= 40 || n.is_power_of_two() {
        let d = |r: Option<usize>| r.map(|r| format!("{r:#x} {}", crate::resource::describe(r as crate::object::This)));
        tracing::warn!(
            slot = format_args!("{slot:#x}"),
            bound = ?d(then),
            now = ?d(now),
            draw,
            count = n,
            "depth target record changed under a draw"
        );
    }
}
