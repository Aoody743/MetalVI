//! Host and process CPU accounting on macOS, used to tell external CPU contention apart from
//! victory's own threads (`victory_gpu::native::cpu_watch`).

#[path = "macos/cpu.rs"]
mod imp;

pub use imp::*;
