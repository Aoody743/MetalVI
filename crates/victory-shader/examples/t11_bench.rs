//! T1.1 verification harness: translate a deterministic sample set of
//! `*.cdxil` containers sequentially, time each, and optionally write the
//! emitted DXIL for byte-for-byte before/after comparison.
//!
//! Usage:
//!   t11_bench <dir> [--n N] [--largest K] [--seed S]
//!                   [--out DIR] [--list FILE] [--timing FILE]
//!                   [--all] [--no-dxil]
//!
//! Selection (without `--list`): the `--largest K` biggest `.cdxil` files by
//! size, then a seeded deterministic fill up to `--n` total. With `--list`,
//! `FILE` names one basename per line and selection is exactly those. With
//! `--all`, every `*.cdxil` under `dir` (recursively) is processed in sorted,
//! de-duplicated order (full corpus).
//! `--no-dxil` (alias `--timing-only`) never writes emitted DXIL to disk even
//! if `--out` is given; use it for the full corpus to avoid tens of GB of output.
//!
//! stdout: one TSV line per shader: `name\tstatus\tms\tdxil_len\thash`.
//! stderr: summary (counts, total, slowest). `--timing FILE` also writes the
//! per-shader TSV there.

use std::collections::hash_map::DefaultHasher;
use std::fs;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut dir = None::<PathBuf>;
    let mut n = 320usize;
    let mut largest = 60usize;
    let mut seed = 0x2545_f491_4f6c_dd1d_u64;
    let mut out = None::<PathBuf>;
    let mut list = None::<PathBuf>;
    let mut timing = None::<PathBuf>;
    let mut all = false;
    let mut no_dxil = false;
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        let val = |i: &mut usize| -> String {
            *i += 1;
            args.get(*i).cloned().unwrap_or_else(|| panic!("{a} needs a value"))
        };
        match a.as_str() {
            "--n" => n = val(&mut i).parse().expect("--n number"),
            "--largest" => largest = val(&mut i).parse().expect("--largest number"),
            "--seed" => seed = val(&mut i).parse().expect("--seed u64"),
            "--out" => out = Some(PathBuf::from(val(&mut i))),
            "--list" => list = Some(PathBuf::from(val(&mut i))),
            "--timing" => timing = Some(PathBuf::from(val(&mut i))),
            "--all" => all = true,
            "--no-dxil" | "--timing-only" => no_dxil = true,
            _ if dir.is_none() => dir = Some(PathBuf::from(a)),
            _ => panic!("unknown argument {a}"),
        }
        i += 1;
    }
    let dir = dir.expect("usage: t11_bench <dir> [options]");

    victory_shader::emit::set_host_max_wave(32);
    victory_shader::emit::set_metal_host();

    let names: Vec<String> = if let Some(list_path) = &list {
        fs::read_to_string(list_path)
            .expect("read --list")
            .lines()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .collect()
    } else if all {
        all_cdxil(&dir)
    } else {
        select(&dir, n, largest, seed)
    };

    if let Some(o) = &out {
        if !no_dxil {
            fs::create_dir_all(o).expect("create --out");
        }
    }
    let mut timing_lines: Vec<String> = Vec::with_capacity(names.len());
    let mut ok = 0usize;
    let mut err = 0usize;
    let mut panic = 0usize;
    let mut total_ms = 0u128;
    let mut slowest = 0u128;
    let mut slowest_name = String::new();

    for name in &names {
        let path = dir.join(name);
        let bytes = match fs::read(&path) {
            Ok(b) => b,
            Err(e) => {
                let line = format!("{name}\tmissing\t0\t0\t-\t{e}");
                println!("{line}");
                timing_lines.push(line);
                err += 1;
                continue;
            }
        };
        let start = Instant::now();
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            victory_shader::emit::translate(&bytes)
        }));
        let ms = start.elapsed().as_millis();
        total_ms += ms;
        if ms > slowest {
            slowest = ms;
            slowest_name = name.clone();
        }
        let (status, len, hash, detail) = match result {
            Ok(Ok(h)) => {
                let mut hasher = DefaultHasher::new();
                h.dxil.hash(&mut hasher);
                if let Some(o) = &out {
                    if !no_dxil {
                        let stem = name.trim_end_matches(".cdxil");
                        fs::write(o.join(format!("{stem}.dxil")), &h.dxil).expect("write dxil");
                    }
                }
                ok += 1;
                ("ok", h.dxil.len(), format!("{:016x}", hasher.finish()), String::new())
            }
            Ok(Err(e)) => {
                err += 1;
                ("err", 0usize, "-".to_string(), e.to_string())
            }
            Err(_) => {
                panic += 1;
                ("panic", 0usize, "-".to_string(), "catch_unwind".to_string())
            }
        };
        let line = if detail.is_empty() {
            format!("{name}\t{status}\t{ms}\t{len}\t{hash}")
        } else {
            format!("{name}\t{status}\t{ms}\t{len}\t{hash}\t{detail}")
        };
        println!("{line}");
        timing_lines.push(line);
    }

    eprintln!(
        "T1.1 summary: n={} ok={} err={} panic={} total_ms={} slowest_ms={} ({slowest_name})",
        names.len(),
        ok,
        err,
        panic,
        total_ms,
        slowest
    );
    if let Some(t) = &timing {
        fs::write(t, timing_lines.join("\n") + "\n").expect("write --timing");
    }
}

/// Deterministic stratified selection: biggest `largest` by size, then a
/// seeded xorshift fill of the rest up to `n`.
fn select(dir: &Path, n: usize, largest: usize, seed: u64) -> Vec<String> {
    let mut entries: Vec<(String, u64)> = fs::read_dir(dir)
        .expect("read dir")
        .filter_map(|e| e.ok())
        .filter(|e| e.path().extension().is_some_and(|x| x == "cdxil"))
        .filter_map(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            let size = e.metadata().map(|m| m.len()).unwrap_or(0);
            Some((name, size))
        })
        .collect();
    entries.sort_by(|a, b| a.0.cmp(&b.0));
    let mut chosen: Vec<String> = Vec::new();
    let mut chosen_set = std::collections::HashSet::new();
    let mut by_size = entries.clone();
    by_size.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    for (name, _) in by_size.into_iter().take(largest.min(n)) {
        chosen_set.insert(name.clone());
        chosen.push(name);
    }
    let mut rest: Vec<String> = entries
        .iter()
        .map(|(name, _)| name.clone())
        .filter(|name| !chosen_set.contains(name))
        .collect();
    // xorshift64 shuffle of the remainder.
    let mut state = seed;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    for i in (1..rest.len()).rev() {
        let j = (next() as usize) % (i + 1);
        rest.swap(i, j);
    }
    for name in rest.into_iter().take(n.saturating_sub(chosen.len())) {
        chosen.push(name);
    }
    chosen.sort();
    chosen
}

/// Full-corpus selection: every `*.cdxil` under `dir` recursively, returned as
/// paths relative to `dir`, sorted and de-duplicated. The bench joins `dir` with
/// each returned name, so subdirectory entries are addressed by their relative
/// path.
fn all_cdxil(dir: &Path) -> Vec<String> {
    fn walk(dir: &Path, rel: &str, out: &mut Vec<String>) {
        let entries = match fs::read_dir(dir) {
            Ok(e) => e,
            Err(_) => return,
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let name = entry.file_name().to_string_lossy().into_owned();
            let rel_path = if rel.is_empty() {
                name.clone()
            } else {
                format!("{rel}/{name}")
            };
            if path.is_dir() {
                walk(&path, &rel_path, out);
            } else if path.extension().is_some_and(|x| x == "cdxil") {
                out.push(rel_path);
            }
        }
    }
    let mut names = Vec::new();
    walk(dir, "", &mut names);
    names.sort();
    names.dedup();
    names
}
