// Scratch only: dump the console program's facts (wave64, resources, opcode histogram, cross-lane sites).
fn main() {
    for path in std::env::args().skip(1) {
        let bytes = std::fs::read(&path).unwrap();
        let c = victory_shader::Container::parse(&bytes).unwrap();
        let d = c.part(victory_shader::FourCC::DXIL).unwrap();
        for p in victory_shader::native_programs(d.data).unwrap() {
            println!("=== {path} stage={:?} wave64={} vgprs={} code_bytes={}", p.stage, p.wave64, p.vgprs, p.code.len());
            println!("used={:?}", p.used);
            let insts = victory_shader::gfx10::decode(&p.code).unwrap();
            let mut h = std::collections::BTreeMap::new();
            for i in &insts { *h.entry(i.name().unwrap_or("?")).or_insert(0) += 1; }
            println!("hist={:?}", h);
            for i in &insts {
                let n = i.name().unwrap_or("?");
                if n.contains("readlane") || n.contains("writelane") || n.contains("permlane") || n.contains("mbcnt") || n.starts_with("ds_") || n.contains("barrier") || n.starts_with("image_") || n.starts_with("buffer_") || n.contains("atomic") {
                    println!("{:#06x} {n} {:08x?}", i.offset, i.words);
                }
            }
        }
    }
}
