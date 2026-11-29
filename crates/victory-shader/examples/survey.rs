//! Translation survey: every `*.cdxil` in a directory, natively, on a host of
//! `SURVEY_HOST_WAVE` lanes (default 32). One line per container on stdout:
//! `<file>\tok\t<wave>\t<DXIL hash>\t<counted|->` or `<file>\terr\t<error>` (`counted`: the
//! translation asks for a `DispatchX` count of threads, `USER_DISPATCH_THREADS_X`).
//!
//! `cargo run --release -p victory-shader --example survey -- <dir> [filter]`
//! (`SURVEY_METAL=1`: the Metal backend's settings, `emit::set_metal_host`;
//! `SURVEY_SPILLED=1`: only the compute programs with a spilled user-data
//! table, i.e. the console's ray-tracing structure builder; `SURVEY_OUT=<dir>`:
//! also write each translation's DXIL there as `<file stem>.dxil`).
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let dir = args.first().expect("directory");
    let filter = args.get(1).cloned().unwrap_or_default();
    let wave: u32 = std::env::var("SURVEY_HOST_WAVE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(32);
    victory_shader::emit::set_host_max_wave(wave);
    // `SURVEY_METAL=1`: with the Metal backend's settings (what the game and
    // `warm --metal` translate with), instead of only the wave width.
    if std::env::var("SURVEY_METAL").is_ok_and(|v| v == "1") {
        victory_shader::emit::set_metal_host();
        // `SURVEY_F64=1`: and doubles on (what `warm --metal` cached before).
        if std::env::var("SURVEY_F64").is_ok_and(|v| v == "1") {
            victory_shader::emit::set_host_f64(true);
        }
    }
    let spilled_only = std::env::var("SURVEY_SPILLED").is_ok_and(|v| v == "1");
    let out_dir = std::env::var_os("SURVEY_OUT").map(std::path::PathBuf::from);
    let mut files: Vec<_> = std::fs::read_dir(dir)
        .expect("read dir")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "cdxil"))
        .filter(|p| p.file_name().unwrap().to_string_lossy().contains(&filter))
        .collect();
    files.sort();
    let files = Arc::new(files);
    let next = Arc::new(AtomicUsize::new(0));
    let out = Arc::new(Mutex::new(Vec::new()));
    let threads: usize = std::thread::available_parallelism().map_or(4, |n| n.get());
    let handles: Vec<_> = (0..threads)
        .map(|_| {
            let (files, next, out, out_dir) = (files.clone(), next.clone(), out.clone(), out_dir.clone());
            std::thread::Builder::new()
                .stack_size(256 << 20)
                .spawn(move || {
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some(path) = files.get(i) else { break };
                        let name = path.file_name().unwrap().to_string_lossy().into_owned();
                        let bytes = std::fs::read(path).expect("read");
                        if spilled_only && !spilled(&bytes) {
                            continue;
                        }
                        let line = match std::panic::catch_unwind(|| {
                            victory_shader::emit::translate(&bytes)
                        }) {
                            Ok(Ok(h)) => {
                                use std::hash::{Hash, Hasher};
                                if let Some(dir) = &out_dir {
                                    let stem = name.trim_end_matches(".cdxil");
                                    std::fs::write(dir.join(format!("{stem}.dxil")), &h.dxil).expect("write DXIL");
                                }
                                let mut d = std::collections::hash_map::DefaultHasher::new();
                                h.dxil.hash(&mut d);
                                // whether it asks for the dispatch's count of threads (a
                                // partial last group of a `DispatchX` is representable)
                                let counted = h.user_data.iter().any(|u| {
                                    u.root == victory_shader::native::RootType::Other(victory_shader::emit::USER_DISPATCH_THREADS_X)
                                });
                                format!(
                                    "{name}\tok\t{:?}\t{:016x}\t{}",
                                    victory_shader::emit::last_wave(),
                                    d.finish(),
                                    if counted { "counted" } else { "-" }
                                )
                            }
                            Ok(Err(e)) => format!("{name}\terr\t{e}"),
                            Err(_) => format!("{name}\terr\tPANIC"),
                        };
                        out.lock().unwrap().push(line);
                    }
                })
                .unwrap()
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
    let mut out = out.lock().unwrap();
    out.sort();
    for l in out.iter() {
        println!("{l}");
    }
}

/// Whether the container holds a compute program with a spilled user-data
/// table (`victory_shader::spill::is_spilled`).
fn spilled(bytes: &[u8]) -> bool {
    use victory_shader::{Container, FourCC};
    Container::parse(bytes)
        .ok()
        .and_then(|c| c.part(FourCC::DXIL).and_then(|part| victory_shader::native_programs(part.data).ok()))
        .is_some_and(|programs| programs.iter().any(victory_shader::spill::is_spilled))
}
