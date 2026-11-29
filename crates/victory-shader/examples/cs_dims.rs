//! Which group ids a compute container's program reads, its thread-group size, user-data
//! words and whether it spills its user data: what decides whether the translator gives it a
//! group base (`lower.rs` `one_dimensional`, `USER_GROUP_BASE`).
//!
//! `cargo run -p victory-shader --example cs_dims -- <file.cdxil>...`
use victory_shader::native::StageIo;
use victory_shader::{Container, FourCC};

fn main() {
    for path in std::env::args().skip(1) {
        let bytes = std::fs::read(&path).expect("read");
        let c = Container::parse(&bytes).expect("container");
        let dxil = c.part(FourCC::DXIL).expect("DXIL part");
        let Some(native) = victory_shader::native_programs(dxil.data)
            .expect("native programs")
            .into_iter()
            .find(|p| !p.code.is_empty())
        else {
            println!("{path}: no program");
            continue;
        };
        let StageIo::Cs(cs) = &native.io else {
            println!("{path}: not compute");
            continue;
        };
        let words = native.layout.iter().map(|e| u32::from(e.user_data) + e.sgprs).max().unwrap_or(0);
        let spilled = victory_shader::spill::is_spilled(&native);
        let mut p = victory_shader::spill::build(&native).expect("ir");
        victory_shader::spill::user_data(&mut p, &native);
        let reads = match victory_shader::io::raise(&p, &native) {
            Ok(io) => {
                let mut r: Vec<String> = io
                    .inputs
                    .iter()
                    .filter_map(|(_, i)| match i {
                        victory_shader::io::Input::GroupId(c) => Some(format!("gid.{}", ["x", "y", "z"][usize::from(*c)])),
                        victory_shader::io::Input::GroupInfo => Some("group_info".into()),
                        _ => None,
                    })
                    .collect();
                r.sort();
                r.dedup();
                r.join(",")
            }
            Err(e) => format!("io error: {e}"),
        };
        println!(
            "{path}: threads={:?} wave64={} words={words} spilled={spilled} reads=[{reads}]",
            cs.threads, p.wave64
        );
    }
}
