//! A mesh/pixel pair as `victory-gpu` `pipeline::host` builds it for Metal's 32 KiB mesh
//! output limit: the pixel shader's inputs, then the mesh shader's outputs plain and with
//! only what the pixel shader reads (`set_mesh_outputs_keep`, `set_mesh_output_reads`),
//! each element as (name, index, register, start column, mask, component type,
//! interpolation). Shows whether every input finds an output of the same name, index,
//! mask and type.
//!
//! `cargo run -p victory-shader --example mesh_link -- <mesh.cdxil> <pixel.cdxil>`
use victory_shader::{Container, FourCC};

#[derive(Debug, Clone)]
struct El {
    name: String,
    index: u32,
    register: u32,
    mask: u8,
    ty: u32,
    sv: u32,
}

/// `ISG1` / `OSG1` / `PSG1` elements (32 bytes each after the 8-byte header).
fn elements(dxil: &[u8], fourcc: FourCC) -> Vec<El> {
    let Ok(c) = Container::parse(dxil) else { return Vec::new() };
    let Some(part) = c.part(fourcc) else { return Vec::new() };
    let d = part.data;
    let u = |at: usize| u32::from_le_bytes(d[at..at + 4].try_into().unwrap());
    let (count, base) = (u(0) as usize, u(4) as usize);
    (0..count)
        .map(|i| {
            let at = base + i * 32;
            let name_at = u(at + 4) as usize;
            let end = d[name_at..].iter().position(|&b| b == 0).map_or(d.len(), |e| name_at + e);
            El {
                name: String::from_utf8_lossy(&d[name_at..end]).into_owned(),
                index: u(at + 8),
                sv: u(at + 12),
                ty: u(at + 16),
                register: u(at + 20),
                mask: d[at + 24],
            }
        })
        .collect()
}

fn show(what: &str, els: &[El]) {
    println!("{what}: {} elements", els.len());
    for e in els {
        println!("  {}{} reg {} mask {:04b} type {} sv {}", e.name, e.index, e.register, e.mask, e.ty, e.sv);
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    victory_shader::emit::set_host_max_wave(32);
    let ms = std::fs::read(&args[0]).expect("mesh");
    let ps = std::fs::read(&args[1]).expect("pixel");
    let pt = victory_shader::emit::translate(&ps).expect("pixel translates");
    let inputs = elements(&pt.dxil, FourCC::ISG1);
    show("pixel inputs", &inputs);
    let plain = victory_shader::emit::translate(&ms).expect("mesh translates");
    let plain_out = elements(&plain.dxil, FourCC::OSG1);
    show("mesh outputs (plain)", &plain_out);
    let keep = victory_shader::emit::input_semantics(&pt.dxil).expect("keep");
    let reads = victory_shader::emit::input_reads(&pt.dxil);
    println!("reads: {reads:?}");
    victory_shader::emit::set_mesh_outputs_keep(Some(keep));
    victory_shader::emit::set_mesh_output_reads(reads);
    let pruned = victory_shader::emit::translate(&ms).expect("pruned mesh translates");
    victory_shader::emit::set_mesh_outputs_keep(None);
    victory_shader::emit::set_mesh_output_reads(None);
    let pruned_out = elements(&pruned.dxil, FourCC::OSG1);
    show("mesh outputs (pruned)", &pruned_out);
    for (label, outs) in [("plain", &plain_out), ("pruned", &pruned_out)] {
        for i in inputs.iter().filter(|i| i.sv == 0) {
            match outs.iter().find(|o| o.name == i.name && o.index == i.index) {
                None => println!("{label}: input {}{} has NO output", i.name, i.index),
                Some(o) if o.mask & i.mask != i.mask || o.ty != i.ty => println!(
                    "{label}: input {}{} mask {:04b} type {} vs output mask {:04b} type {}",
                    i.name, i.index, i.mask, i.ty, o.mask, o.ty
                ),
                Some(_) => {}
            }
        }
    }
    // The same mesh output in both, by name: did its data move?
    std::fs::write("/tmp/char-mesh-plain.dxil", &plain.dxil).ok();
    std::fs::write("/tmp/char-mesh-pruned.dxil", &pruned.dxil).ok();
    std::fs::write("/tmp/char-pixel.dxil", &pt.dxil).ok();
}
