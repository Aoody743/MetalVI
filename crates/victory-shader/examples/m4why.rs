// Scratch only (m4-scratch worktree, never committed): translate .cdxil files and report the wave.
fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let wave: u32 = std::env::var("M4_HOST_WAVE").ok().and_then(|v| v.parse().ok()).unwrap_or(32);
    victory_shader::emit::set_host_max_wave(wave);
    for path in args {
        let bytes = std::fs::read(&path).expect("read");
        eprintln!("=== {path}");
        match victory_shader::emit::translate(&bytes) {
            Ok(h) => {
                eprintln!("RESULT ok dxil_bytes={} stage={:?}", h.dxil.len(), h.stage);
                if let Ok(out) = std::env::var("M4_OUT") { let _ = std::fs::write(format!("{out}.dxil"), &h.dxil); }
            }
            Err(e) => eprintln!("RESULT err {e}"),
        }
    }
}
