//! The rectangle stage (`emit::rect_list_gs`) for a vertex shader and,
//! optionally, a pixel shader, as DXIL containers: `rect_gs <vs.dxil>
//! [<ps.dxil>] -o <gs.dxil>`. Makes the F37 test fixtures
//! (scripts/macos/build-fixtures.sh).
use std::process::ExitCode;

fn main() -> ExitCode {
    let mut inputs = Vec::new();
    let mut out = None;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        if a == "-o" {
            out = args.next();
        } else {
            inputs.push(a);
        }
    }
    let (Some(out), 1..=2) = (out, inputs.len()) else {
        eprintln!("usage: rect_gs <vs.dxil> [<ps.dxil>] -o <gs.dxil>");
        return ExitCode::from(2);
    };
    let read = |p: &str| std::fs::read(p).unwrap_or_else(|e| panic!("{p}: {e}"));
    let vs = read(&inputs[0]);
    let ps = inputs.get(1).map(|p| read(p));
    match victory_shader::emit::rect_list_gs(&vs, ps.as_deref()) {
        Ok(gs) => {
            std::fs::write(&out, gs).unwrap_or_else(|e| panic!("{out}: {e}"));
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("rect_list_gs: {e}");
            ExitCode::FAILURE
        }
    }
}
