//! F7: looking inside a replayed frame package (test harness only, every
//! switch off by default).
//!
//! - `VICTORY_FRAMEPKG_STOP_AFTER=<op>`: stop after that op. Ops are numbered
//!   over the whole package in run order (`#n` in the op list), skipped ops
//!   included.
//! - `VICTORY_FRAMEPKG_WATCH=<id,id,..>|written`: textures to watch (package
//!   ids; `written` = every texture of the reference, i.e. every texture the
//!   frame may write). After each step the watched textures whose contents
//!   changed are printed with their statistics (level 0, slice 0).
//! - `VICTORY_FRAMEPKG_WATCH_MEM=<va>:<bytes>,..`: memory to watch the same
//!   way (first words as floats and hex).
//! - `VICTORY_FRAMEPKG_STEP=a..b`: ops `a..b` run one per step (one
//!   `MetalBackend::run` each); other ops run a run at a time as before.
//!   Without it a step is a whole run.
//! - `VICTORY_FRAMEPKG_OUT=<dir>`: where the replayed textures (and the
//!   reference pages as replayed) are written, instead of `<package>/replay`.
//! - `VICTORY_FRAMEPKG_LOG=<error|warn|info|debug|trace>`: the backend's own
//!   log lines (clamp counts, traced indirect records) on stdout.
//! - `VICTORY_FRAMEPKG_TIMING=1`: every op runs on its own (as with `_STEP`
//!   over the whole package) and the GPU time of its command buffers
//!   (`GPUEndTime - GPUStartTime`) is summed by pipeline; the table is
//!   printed at the end (`timing:` lines). `=run`: by run, ops batched as
//!   without it (the frame's own batching, less per-op overhead).
//! - `VICTORY_FRAMEPKG_FILL=<op>:<texture>:<hex texel>,..`: an experiment:
//!   right before op `<op>` (run alone, as with `_STEP`) every texel of
//!   the texture (all levels and slices) is set to the given bytes
//!   (`ffffffff`: an R32 texel of all ones). Off by default.
//! - `VICTORY_FRAMEPKG_ALIAS=<view>:<source>,..`: texture `<view>` is made
//!   a view, in its own format, of texture `<source>` (what the game's
//!   `VICTORY_METAL_ALIAS_VIEW` does for a texture placed over a
//!   shader-written one; the package does not record which those are),
//!   and the package's contents of `<view>` are not uploaded.
//! - `VICTORY_FRAMEPKG_REPEAT=<pipeline name part>:<n>`: every op whose
//!   pipeline name contains the part runs on its own, and then `n` times
//!   more, each from the memory it started from (restored before each run:
//!   `VICTORY_FRAMEPKG_REPEAT_RESTORE=all`, the default, every placed page;
//!   `reference`, the pages the frame's GPU work wrote; `none`). Each run
//!   prints a `repeat:` line: GPU time, loop budget cuts with each loop's
//!   header offset and joined values, half-wave sync timeouts by site, and a
//!   hash of the frame's GPU-written pages (equal hashes: the same result).

use std::path::PathBuf;

/// What to look at during a replay ([`super::replay::replay`]).
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Inspect {
    pub(crate) stop_after: Option<u64>,
    pub(crate) watch: Watch,
    pub(crate) watch_mem: Vec<(u64, u64)>,
    /// Ops `a..b` (package numbering) run one per step.
    pub(crate) step: Option<(u64, u64)>,
    pub(crate) out: Option<PathBuf>,
    pub(crate) timing: Timing,
    /// `VICTORY_FRAMEPKG_FILL`: (before op, texture, texel bytes).
    pub(crate) fill: Vec<(u64, u32, Vec<u8>)>,
    /// `VICTORY_FRAMEPKG_ALIAS`: (view texture, source texture).
    pub(crate) alias: Vec<(u32, u32)>,
    /// `VICTORY_FRAMEPKG_REPEAT`: (pipeline name part, extra runs).
    pub(crate) repeat: Option<(String, u32)>,
    /// `VICTORY_FRAMEPKG_REPEAT_RESTORE`.
    pub(crate) restore: Restore,
    /// Ops that run alone besides those the switches name (the replay sets
    /// them per run: the ops `repeat` names).
    pub(crate) alone_ops: Vec<u64>,
}

/// What a repeated op's memory is restored from before each run.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Restore {
    /// Every placed page.
    #[default]
    All,
    /// The pages the frame's GPU work wrote (the package's reference).
    Reference,
    None,
}

/// `VICTORY_FRAMEPKG_TIMING`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Timing {
    #[default]
    Off,
    /// Every op alone, GPU time by pipeline.
    Ops,
    /// GPU time by run.
    Runs,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) enum Watch {
    #[default]
    None,
    Ids(Vec<u32>),
    /// Every texture of the package's reference.
    Written,
}

fn number(s: &str) -> Option<u64> {
    let s = s.trim();
    match s.strip_prefix("0x") {
        Some(h) => u64::from_str_radix(h, 16).ok(),
        None => s.parse().ok(),
    }
}

fn range(s: &str) -> Option<(u64, u64)> {
    let (a, b) = s.split_once("..")?;
    Some((number(a)?, number(b)?))
}

impl Inspect {
    /// From the switches named in the module comment (`get` reads one).
    pub(crate) fn parse(get: impl Fn(&str) -> Option<String>) -> Self {
        let watch = match get("VICTORY_FRAMEPKG_WATCH").as_deref().map(str::trim) {
            None | Some("") => Watch::None,
            Some("written") => Watch::Written,
            Some(list) => Watch::Ids(list.split(',').filter_map(|v| number(v).and_then(|v| u32::try_from(v).ok())).collect()),
        };
        let watch_mem = get("VICTORY_FRAMEPKG_WATCH_MEM").map_or_else(Vec::new, |v| {
            v.split(',').filter_map(|e| {
                let (va, n) = e.split_once(':')?;
                Some((number(va)?, number(n)?.clamp(4, 1 << 20)))
            }).collect()
        });
        Self {
            stop_after: get("VICTORY_FRAMEPKG_STOP_AFTER").and_then(|v| number(&v)),
            watch,
            watch_mem,
            step: get("VICTORY_FRAMEPKG_STEP").and_then(|v| range(&v)),
            out: get("VICTORY_FRAMEPKG_OUT").filter(|v| !v.is_empty()).map(PathBuf::from),
            timing: match get("VICTORY_FRAMEPKG_TIMING").as_deref().map(str::trim) {
                Some("1" | "ops") => Timing::Ops,
                Some("run" | "runs") => Timing::Runs,
                _ => Timing::Off,
            },
            fill: get("VICTORY_FRAMEPKG_FILL").map_or_else(Vec::new, |v| {
                v.split(',').filter_map(|e| {
                    let mut f = e.trim().split(':');
                    let (op, tex, hex) = (number(f.next()?)?, number(f.next()?)?, f.next()?.trim());
                    if hex.is_empty() || hex.len() % 2 != 0 || f.next().is_some() {
                        return None;
                    }
                    let texel = (0..hex.len()).step_by(2).map(|i| u8::from_str_radix(&hex[i..i + 2], 16).ok()).collect::<Option<Vec<u8>>>()?;
                    Some((op, u32::try_from(tex).ok()?, texel))
                }).collect()
            }),
            alias: get("VICTORY_FRAMEPKG_ALIAS").map_or_else(Vec::new, |v| {
                v.split(',').filter_map(|e| {
                    let (a, b) = e.split_once(':')?;
                    Some((u32::try_from(number(a)?).ok()?, u32::try_from(number(b)?).ok()?))
                }).collect()
            }),
            repeat: get("VICTORY_FRAMEPKG_REPEAT").and_then(|v| {
                let (name, n) = v.rsplit_once(':')?;
                let name = name.trim();
                if name.is_empty() {
                    return None;
                }
                Some((name.to_owned(), u32::try_from(number(n)?).ok()?))
            }),
            restore: match get("VICTORY_FRAMEPKG_REPEAT_RESTORE").as_deref().map(str::trim) {
                Some("reference") => Restore::Reference,
                Some("none") => Restore::None,
                _ => Restore::All,
            },
            alone_ops: Vec::new(),
        }
    }

    pub(crate) fn from_env() -> Self {
        Self::parse(|k| std::env::var(k).ok())
    }

    pub(crate) fn watching(&self) -> bool {
        self.watch != Watch::None || !self.watch_mem.is_empty()
    }

    /// Whether op `n` runs on its own.
    pub(crate) fn alone(&self, n: u64) -> bool {
        self.timing == Timing::Ops
            || self.step.is_some_and(|(a, b)| (a..b).contains(&n))
            || self.fill.iter().any(|f| f.0 == n)
            || self.alone_ops.contains(&n)
    }
}

/// Splits a run's ops (`(package number, op)`, in order) into steps: ops
/// [`Inspect::alone`] names run one per step, the others together, in
/// order; ops after [`Inspect::stop_after`] are dropped. Returns the steps
/// and whether the stop was reached.
pub(crate) fn steps<T>(ops: Vec<(u64, T)>, inspect: &Inspect) -> (Vec<Vec<(u64, T)>>, bool) {
    let mut out: Vec<Vec<(u64, T)>> = Vec::new();
    let mut stopped = false;
    let mut batch_open = false;
    for (n, op) in ops {
        if inspect.stop_after.is_some_and(|s| n > s) {
            stopped = true;
            break;
        }
        if inspect.alone(n) {
            out.push(vec![(n, op)]);
            batch_open = false;
        } else {
            if !batch_open {
                out.push(Vec::new());
                batch_open = true;
            }
            out.last_mut().unwrap().push((n, op));
        }
        if inspect.stop_after == Some(n) {
            stopped = true;
            break;
        }
    }
    out.retain(|s| !s.is_empty());
    (out, stopped)
}

/// GPU time summed by key (a pipeline's name, or a run), for
/// `VICTORY_FRAMEPKG_TIMING`.
#[derive(Clone, Default)]
pub(crate) struct GpuTimes {
    /// Key -> (GPU ns, ops, command buffers, render passes).
    by: std::collections::HashMap<String, (u64, u64, u64, u64)>,
    pub(crate) total_ns: u64,
    pub(crate) buffers: u64,
    pub(crate) passes: u64,
}

impl std::fmt::Debug for GpuTimes {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "GpuTimes {{ keys: {}, total_ns: {} }}", self.by.len(), self.total_ns)
    }
}

impl GpuTimes {
    pub(crate) fn add(&mut self, key: &str, ns: u64, ops: u64, buffers: u64, passes: u64) {
        let e = self.by.entry(key.to_owned()).or_default();
        e.0 += ns;
        e.1 += ops;
        e.2 += buffers;
        e.3 += passes;
        self.total_ns += ns;
        self.buffers += buffers;
        self.passes += passes;
    }

    /// The keys by GPU time, largest first: (key, ns, ops, buffers, render passes).
    pub(crate) fn table(&self) -> Vec<(String, u64, u64, u64, u64)> {
        let mut v: Vec<_> = self.by.iter().map(|(k, &(ns, ops, b, p))| (k.clone(), ns, ops, b, p)).collect();
        v.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        v
    }
}

/// Per-channel statistics of level 0, slice 0 of a texture's bytes as the
/// package lays them out (rows packed, level 0 first).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Stats {
    pub(crate) mean: Vec<f64>,
    pub(crate) min: Vec<f64>,
    pub(crate) max: Vec<f64>,
    /// Pixels with any channel non-zero, of all.
    pub(crate) nonzero: f64,
    pub(crate) nan: u64,
    pub(crate) inf: u64,
}

impl std::fmt::Display for Stats {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let list = |v: &[f64]| v.iter().map(|x| format!("{x:.4e}")).collect::<Vec<_>>().join(" ");
        write!(f, "mean [{}] min [{}] max [{}] nonzero {:.3} nan {} inf {}",
            list(&self.mean), list(&self.min), list(&self.max), self.nonzero, self.nan, self.inf)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Elem {
    Unorm8,
    Uint8,
    Unorm16,
    Uint16,
    Half,
    Float,
    Uint32,
    Rg11b10,
    Rgb10a2,
    Rgb9e5,
}

/// (element, channels) of a Metal pixel format, for the formats statistics
/// are taken of.
fn layout(pixel: u32) -> Option<(Elem, usize)> {
    use Elem::*;
    Some(match pixel {
        10 => (Unorm8, 1),
        13 => (Uint8, 1),
        30 => (Unorm8, 2),
        33 => (Uint8, 2),
        70 | 71 | 80 | 81 => (Unorm8, 4),
        73 => (Uint8, 4),
        20 | 250 => (Unorm16, 1),
        23 => (Uint16, 1),
        60 => (Unorm16, 2),
        63 => (Uint16, 2),
        110 => (Unorm16, 4),
        113 => (Uint16, 4),
        25 => (Half, 1),
        65 => (Half, 2),
        115 => (Half, 4),
        55 | 252 => (Float, 1),
        105 => (Float, 2),
        125 => (Float, 4),
        53 => (Uint32, 1),
        103 => (Uint32, 2),
        123 => (Uint32, 4),
        92 => (Rg11b10, 3),
        90 => (Rgb10a2, 4),
        93 => (Rgb9e5, 3),
        _ => return None,
    })
}

pub(crate) fn half(h: u16) -> f32 {
    let s = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let e = i32::from((h >> 10) & 31);
    let m = f32::from(h & 1023);
    s * match e {
        0 => m / 1024.0 * 2f32.powi(-14),
        31 if m == 0.0 => f32::INFINITY,
        31 => f32::NAN,
        _ => (1.0 + m / 1024.0) * 2f32.powi(e - 15),
    }
}

/// An unsigned small float of `mbits` mantissa bits and 5 exponent bits.
fn small_float(v: u32, mbits: u32) -> f32 {
    let m = (v & ((1 << mbits) - 1)) as f32;
    let e = ((v >> mbits) & 31) as i32;
    let one = (1u32 << mbits) as f32;
    match e {
        0 => m / one * 2f32.powi(-14),
        31 if m == 0.0 => f32::INFINITY,
        31 => f32::NAN,
        _ => (1.0 + m / one) * 2f32.powi(e - 15),
    }
}

fn pixel(elem: Elem, ch: usize, p: &[u8], out: &mut [f64; 4]) {
    let u16_at = |i: usize| u16::from_le_bytes([p[i * 2], p[i * 2 + 1]]);
    let u32_at = |i: usize| u32::from_le_bytes(p[i * 4..i * 4 + 4].try_into().unwrap());
    for c in 0..ch {
        out[c] = match elem {
            Elem::Unorm8 => f64::from(p[c]) / 255.0,
            Elem::Uint8 => f64::from(p[c]),
            Elem::Unorm16 => f64::from(u16_at(c)) / 65535.0,
            Elem::Uint16 => f64::from(u16_at(c)),
            Elem::Half => f64::from(half(u16_at(c))),
            Elem::Float => f64::from(f32::from_bits(u32_at(c))),
            Elem::Uint32 => f64::from(u32_at(c)),
            Elem::Rg11b10 => {
                let v = u32_at(0);
                f64::from(match c { 0 => small_float(v, 6), 1 => small_float(v >> 11, 6), _ => small_float(v >> 22, 5) })
            }
            Elem::Rgb10a2 => {
                let v = u32_at(0);
                if c == 3 { f64::from(v >> 30) / 3.0 } else { f64::from((v >> (10 * c)) & 1023) / 1023.0 }
            }
            Elem::Rgb9e5 => {
                let v = u32_at(0);
                let scale = 2f64.powi(((v >> 27) & 31) as i32 - 24);
                f64::from((v >> (9 * c)) & 511) * scale
            }
        };
    }
}

fn bytes_per_pixel(elem: Elem, ch: usize) -> usize {
    match elem {
        Elem::Unorm8 | Elem::Uint8 => ch,
        Elem::Unorm16 | Elem::Uint16 | Elem::Half => 2 * ch,
        Elem::Float | Elem::Uint32 => 4 * ch,
        Elem::Rg11b10 | Elem::Rgb10a2 | Elem::Rgb9e5 => 4,
    }
}

/// Statistics of the first `width * height` pixels of `bytes` (format
/// `pixel`); None for formats not decoded here (compressed, depth).
pub(crate) fn stats(pixel_format: u32, width: u32, height: u32, bytes: &[u8]) -> Option<Stats> {
    let (elem, ch) = layout(pixel_format)?;
    let bpp = bytes_per_pixel(elem, ch);
    let n = (width as usize * height as usize).min(bytes.len() / bpp);
    if n == 0 {
        return None;
    }
    let mut sum = [0f64; 4];
    let mut min = [f64::INFINITY; 4];
    let mut max = [f64::NEG_INFINITY; 4];
    let (mut nonzero, mut nan, mut inf) = (0u64, 0u64, 0u64);
    let mut v = [0f64; 4];
    for p in bytes[..n * bpp].chunks_exact(bpp) {
        pixel(elem, ch, p, &mut v);
        let mut any = false;
        for c in 0..ch {
            let x = v[c];
            if x.is_nan() {
                nan += 1;
                continue;
            }
            if x.is_infinite() {
                inf += 1;
                continue;
            }
            any |= x != 0.0;
            sum[c] += x;
            min[c] = min[c].min(x);
            max[c] = max[c].max(x);
        }
        nonzero += u64::from(any);
    }
    Some(Stats {
        mean: sum[..ch].iter().map(|s| s / n as f64).collect(),
        min: min[..ch].iter().map(|&m| if m.is_finite() { m } else { 0.0 }).collect(),
        max: max[..ch].iter().map(|&m| if m.is_finite() { m } else { 0.0 }).collect(),
        nonzero: nonzero as f64 / n as f64,
        nan,
        inf,
    })
}

/// The first words of watched memory, as floats and hex.
pub(crate) fn words(bytes: &[u8], at_most: usize) -> String {
    bytes.chunks_exact(4).take(at_most).map(|w| {
        let v = u32::from_le_bytes(w.try_into().unwrap());
        format!("{:.6e}({v:#x})", f32::from_bits(v))
    }).collect::<Vec<_>>().join(" ")
}

/// A minimal subscriber for `VICTORY_FRAMEPKG_LOG` (the test exe has no
/// `tracing-subscriber`): every event at or above the level, on stdout.
pub(crate) struct Print(pub(crate) tracing::Level);

struct Fields<'a>(&'a mut String);

impl tracing::field::Visit for Fields<'_> {
    fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
        use std::fmt::Write;
        if field.name() == "message" {
            let _ = write!(self.0, "{value:?} ");
        } else {
            let _ = write!(self.0, "{}={value:?} ", field.name());
        }
    }
}

impl tracing::Subscriber for Print {
    fn enabled(&self, m: &tracing::Metadata<'_>) -> bool {
        *m.level() <= self.0
    }
    fn max_level_hint(&self) -> Option<tracing::level_filters::LevelFilter> {
        Some(tracing::level_filters::LevelFilter::from_level(self.0))
    }
    fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        tracing::span::Id::from_u64(1)
    }
    fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
    fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
    fn event(&self, e: &tracing::Event<'_>) {
        let mut s = String::new();
        e.record(&mut Fields(&mut s));
        println!("log {} {}: {s}", e.metadata().level(), e.metadata().target());
    }
    fn enter(&self, _: &tracing::span::Id) {}
    fn exit(&self, _: &tracing::span::Id) {}
}

/// Installs [`Print`] when `VICTORY_FRAMEPKG_LOG` names a level.
pub(crate) fn install_log() {
    let level = match std::env::var("VICTORY_FRAMEPKG_LOG").as_deref().map(str::trim) {
        Ok("error") => tracing::Level::ERROR,
        Ok("warn") => tracing::Level::WARN,
        Ok("info") => tracing::Level::INFO,
        Ok("debug") => tracing::Level::DEBUG,
        Ok("trace") => tracing::Level::TRACE,
        _ => return,
    };
    let _ = tracing::subscriber::set_global_default(Print(level));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env<'a>(pairs: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
        move |k| pairs.iter().find(|(n, _)| *n == k).map(|(_, v)| (*v).to_owned())
    }

    #[test]
    fn switches_are_off_by_default_and_parse() {
        assert_eq!(Inspect::parse(env(&[])), Inspect::default());
        assert!(!Inspect::default().watching());
        let i = Inspect::parse(env(&[
            ("VICTORY_FRAMEPKG_STOP_AFTER", "1200"),
            ("VICTORY_FRAMEPKG_WATCH", "3, 0x10,x"),
            ("VICTORY_FRAMEPKG_WATCH_MEM", "0x1000:64,bad,0x2000:1"),
            ("VICTORY_FRAMEPKG_STEP", "10..0x14"),
            ("VICTORY_FRAMEPKG_OUT", "/tmp/o"),
        ]));
        assert_eq!(i.stop_after, Some(1200));
        assert_eq!(i.watch, Watch::Ids(vec![3, 16]));
        assert_eq!(i.watch_mem, vec![(0x1000, 64), (0x2000, 4)]);
        assert_eq!(i.step, Some((10, 20)));
        assert_eq!(i.out, Some(PathBuf::from("/tmp/o")));
        assert!(i.watching() && i.alone(10) && i.alone(19) && !i.alone(20) && !i.alone(9));
        assert_eq!(Inspect::parse(env(&[("VICTORY_FRAMEPKG_WATCH", "written")])).watch, Watch::Written);
        assert_eq!(i.timing, Timing::Off);
        let t = Inspect::parse(env(&[("VICTORY_FRAMEPKG_TIMING", "1")]));
        assert!(t.timing == Timing::Ops && t.alone(0) && t.alone(5000) && !t.watching());
        let t = Inspect::parse(env(&[("VICTORY_FRAMEPKG_TIMING", "run")]));
        assert!(t.timing == Timing::Runs && !t.alone(0));
        assert_eq!(Inspect::parse(env(&[("VICTORY_FRAMEPKG_TIMING", "0")])).timing, Timing::Off);
        let f = Inspect::parse(env(&[("VICTORY_FRAMEPKG_FILL", "365:424:ffffffff, 0x10:7:00ff,bad,1:2:abc,1:2")]));
        assert_eq!(f.fill, vec![(365, 424, vec![0xff; 4]), (16, 7, vec![0, 0xff])]);
        assert!(f.alone(365) && f.alone(16) && !f.alone(366));
        assert_eq!(Inspect::parse(env(&[("VICTORY_FRAMEPKG_ALIAS", "545:433, 574:0x24c,x:1")])).alias, vec![(545, 433), (574, 588)]);
    }

    #[test]
    fn gpu_times_sum_by_key_largest_first() {
        let mut t = GpuTimes::default();
        t.add("a", 10, 1, 1, 1);
        t.add("b", 30, 1, 2, 0);
        t.add("a", 25, 2, 1, 3);
        assert_eq!((t.total_ns, t.buffers, t.passes), (65, 4, 4));
        assert_eq!(t.table(), vec![("a".to_owned(), 35, 3, 2, 4), ("b".to_owned(), 30, 1, 2, 0)]);
    }

    #[test]
    fn steps_split_single_ops_and_stop() {
        let ops: Vec<(u64, char)> = "abcdef".chars().enumerate().map(|(i, c)| (100 + i as u64, c)).collect();
        // Default: one step, no stop.
        let (s, stopped) = steps(ops.clone(), &Inspect::default());
        assert_eq!((s.len(), s[0].len(), stopped), (1, 6, false));
        // 102..104 alone, stop after 104.
        let i = Inspect { step: Some((102, 104)), stop_after: Some(104), ..Inspect::default() };
        let (s, stopped) = steps(ops.clone(), &i);
        let names: Vec<String> = s.iter().map(|b| b.iter().map(|(_, c)| *c).collect()).collect();
        assert_eq!(names, ["ab", "c", "d", "e"]);
        assert!(stopped);
        // A stop before the run: nothing, stopped.
        let (s, stopped) = steps(ops, &Inspect { stop_after: Some(50), ..Inspect::default() });
        assert!(s.is_empty() && stopped);
    }

    /// `VICTORY_FRAMEPKG_REPEAT` and `_REPEAT_RESTORE` parse; the ops a run
    /// names alone (`alone_ops`) are steps of their own.
    #[test]
    fn repeat_parses_and_its_ops_run_alone() {
        let get = |pairs: &'static [(&'static str, &'static str)]| move |k: &str| pairs.iter().find(|p| p.0 == k).map(|p| p.1.to_owned());
        let i = Inspect::parse(get(&[("VICTORY_FRAMEPKG_REPEAT", "6b82bc7d:30")]));
        assert_eq!((i.repeat, i.restore), (Some(("6b82bc7d".to_owned(), 30)), Restore::All));
        let i = Inspect::parse(get(&[("VICTORY_FRAMEPKG_REPEAT", "[compute 6b82]:0x10"), ("VICTORY_FRAMEPKG_REPEAT_RESTORE", "reference")]));
        assert_eq!((i.repeat, i.restore), (Some(("[compute 6b82]".to_owned(), 16)), Restore::Reference));
        assert_eq!(Inspect::parse(get(&[("VICTORY_FRAMEPKG_REPEAT", ":5")])).repeat, None);
        assert_eq!(Inspect::parse(get(&[("VICTORY_FRAMEPKG_REPEAT", "6b82")])).repeat, None);
        let ops: Vec<(u64, char)> = "abcd".chars().enumerate().map(|(i, c)| (10 + i as u64, c)).collect();
        let (s, _) = steps(ops, &Inspect { alone_ops: vec![11], ..Inspect::default() });
        let names: Vec<String> = s.iter().map(|b| b.iter().map(|(_, c)| *c).collect()).collect();
        assert_eq!(names, ["a", "b", "cd"]);
    }

    /// A repeat line names each cut loop's header offset and the timeout sites.
    #[test]
    fn diag_lines_name_loops_and_sites() {
        use victory_shader::emit::{DIAG_HALF_SYNC_TIMEOUTS, DIAG_LOOP_BUDGET, DIAG_LOOP_DWORDS, DIAG_LOOPS, DIAG_SITES};
        let l1 = DIAG_LOOPS + DIAG_LOOP_DWORDS;
        let counts = [(DIAG_HALF_SYNC_TIMEOUTS, 3), (DIAG_LOOP_BUDGET, 64), (DIAG_SITES + 2, 3), (l1, 64), (l1 + 1, 0x238), (l1 + 2, 0x4000)];
        let line = super::super::replay::diag_line(&counts);
        assert!(line.starts_with("budget cuts 64 [loop1:64@0x238[0x4000"), "{line}");
        assert!(line.ends_with("half-sync timeouts 3 [2:3]"), "{line}");
        assert_eq!(super::super::replay::diag_line(&[]), "budget cuts 0 [], half-sync timeouts 0 []");
    }

    #[test]
    fn statistics_decode_the_common_formats() {
        // RGBA16F: (1, -2, NaN, inf) and zeros.
        let mut b = Vec::new();
        for h in [0x3c00u16, 0xc000, 0x7e00, 0x7c00, 0, 0, 0, 0] {
            b.extend_from_slice(&h.to_le_bytes());
        }
        let s = stats(115, 2, 1, &b).unwrap();
        assert_eq!((s.nan, s.inf), (1, 1));
        assert_eq!(s.mean[0], 0.5);
        assert_eq!(s.min[1], -2.0);
        assert_eq!(s.nonzero, 0.5);
        // R11G11B10F: r = 1.0 (exponent 15, mantissa 0), g = 2.0, b = 0.5.
        let v: u32 = (15 << 6) | ((16 << 6) << 11) | ((14 << 5) << 22);
        let s = stats(92, 1, 1, &v.to_le_bytes()).unwrap();
        assert_eq!(s.mean, vec![1.0, 2.0, 0.5]);
        // R32F and RGBA8.
        let s = stats(55, 2, 1, &[1.5f32.to_le_bytes(), 2.5f32.to_le_bytes()].concat()).unwrap();
        assert_eq!(s.mean, vec![2.0]);
        let s = stats(70, 1, 1, &[255, 0, 51, 255]).unwrap();
        assert_eq!(s.mean, vec![1.0, 0.0, 0.2, 1.0]);
        // Compressed and depth formats: not decoded.
        assert!(stats(130, 4, 4, &[0; 16]).is_none() && stats(260, 1, 1, &[0; 8]).is_none());
        assert_eq!(half(0x3555), 0.333_251_95);
        assert_eq!(words(&1.0f32.to_le_bytes(), 4), "1.000000e0(0x3f800000)");
    }
}
