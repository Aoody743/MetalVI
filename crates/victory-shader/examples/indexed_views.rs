//! Reports root-constant-indexed descriptor views in captured shader containers.
//! `cargo run -p victory-shader --example indexed_views -- <directory>`
use victory_shader::{Container, FourCC, resource, structure};

fn main() {
    let dir = std::env::args_os().nth(1).expect("container directory");
    let mut paths: Vec<_> = std::fs::read_dir(dir).expect("directory").filter_map(Result::ok)
        .map(|e| e.path()).filter(|p| p.extension().is_some_and(|e| e == "cdxil")).collect();
    paths.sort();
    let (mut scanned, mut indexed, mut failed) = (0u64, 0u64, 0u64);
    for path in paths {
        let result = (|| {
            let bytes = std::fs::read(&path).ok()?;
            let container = Container::parse(&bytes).ok()?;
            let dxil = container.part(FourCC::DXIL)?;
            let native = victory_shader::native_programs(dxil.data).ok()?;
            if !native.iter().any(|n| !n.code.is_empty()) {
                return None;
            }
            let mut views = Vec::new();
            for n in native.iter().filter(|n| !n.code.is_empty()) {
                let p = victory_shader::spill::build(n).ok()?;
                let st = structure::structure(&p).ok()?;
                let r = resource::track(&p, &n.layout, n.stage, Some(&st)).ok()?;
                views.extend(r.root_indexed_views);
            }
            Some(views)
        })();
        scanned += 1;
        match result {
            Some(views) if !views.is_empty() => {
                indexed += 1;
                println!("{}\t{:?}", path.file_name().unwrap().to_string_lossy(), views);
            }
            Some(_) => {}
            None => failed += 1,
        }
    }
    eprintln!("scanned={scanned} indexed={indexed} failed={failed}");
}
