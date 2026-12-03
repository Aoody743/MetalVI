//! The native Metal backend (metal-backend/DESIGN.md), built beside the
//! D3D12 one. Pure translation tables and view parsing are portable; the
//! parts that touch Metal go through victory-metal (Windows/Wine only).

// Not wired into the frame path yet (P1-4): kept compiled and tested.
pub mod metal_map;
#[allow(dead_code)]
pub mod metal_views;
#[cfg(windows)]
#[allow(dead_code)]
pub mod metal_heap;
#[cfg(windows)]
#[allow(dead_code)]
pub mod metal;
#[cfg(any(windows, test))]
mod metal_budget;
// T1.5 slice A: real-allocation texture budget (Deya012@1a1903ca). Pure
// accounting + tests compile on macOS `cargo test`; the Metal wiring is
// windows-only (metal_texture.rs).
#[cfg(any(windows, test))]
mod metal_texture_budget;
// T4.1: rank command-buffer GPU time by the pipelines in the buffer.
// The accounting is pure and tested on macOS; the call sits in metal_work.
#[cfg(any(windows, test))]
mod metal_pass_timing;
pub(crate) mod metal_defaults;
#[cfg(any(windows, test))]
mod metal_phase;
#[cfg(windows)]
#[allow(dead_code)]
pub mod metal_texture;
#[cfg(windows)]
mod metal_depth;
#[cfg(any(windows, target_os = "macos"))]
#[allow(dead_code)]
pub mod metal_detile;
#[cfg(windows)]
pub mod metal_draw;
#[cfg(windows)]
pub mod metal_present;
// F44: texture write-back, not wired yet.
#[cfg(windows)]
#[allow(dead_code)]
pub mod metal_writeback;
// F50: copies on the Metal path, not wired yet.
#[cfg(windows)]
#[allow(dead_code)]
pub mod metal_copy;
// P2: graphics pipeline state → Metal descriptions (F7).
pub mod metal_render_map;
#[cfg(target_os = "macos")]
pub(crate) mod metal_native;
#[cfg(windows)]
pub mod metal_warm;
// Lead B: the probes' indirect light without rays (VICTORY_AMBIENT).
#[cfg(windows)]
pub mod metal_ambient;
// P8: pipeline binary archive (VICTORY_METAL_ARCHIVE).
#[cfg(any(windows, target_os = "macos"))]
pub(crate) mod metal_archive;
// Metal pipelines made ahead of their first use (VICTORY_METAL_PREBUILD_THREADS).
#[cfg(windows)]
pub(crate) mod metal_prebuild;
// Stage 3: the execution timeline behind the title's queues (opt-in).
#[cfg(windows)]
pub mod metal_exec;
#[cfg(windows)]
pub mod metal_slot_cache;
// mem-mirrors: mirror span eviction, batched wiring, slow-commit log.
#[cfg(windows)]
pub(crate) mod metal_mirrors;
#[cfg(any(windows, test))]
mod metal_heap_pins;
// P5: texture ownership, judge only (VICTORY_METAL_TEXOWN=shadow).
#[cfg(windows)]
pub(crate) mod metal_texown;
// Plan v3 S3 "D": the frame split (VICTORY_METAL_FRAME_SPLIT).
pub(crate) mod metal_split;
// T0.6: frames that stop coming dump every thread's stack
// (VICTORY_HANG_WATCH, ported from Ahmet-Dedeler/VIctory@0e6b145b).
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod watch;
// TVM: per-texture version records, dirty marking, lazy refresh, reuse guard.
// Record gate VICTORY_METAL_TVM=1; lazy-refill gate VICTORY_METAL_TVM_LAZY_REFILL=1;
// both default off (legacy recheck scan keeps refreshing copies).
pub(crate) mod texture_version;
#[cfg(any(windows, test))]
mod texture_recheck_state;
#[cfg(any(windows, test))]
mod texture_partial_state;
// m31 dispatch trace: env-gated ordered op dump / pipeline identity map.
#[cfg(windows)]
pub(crate) mod metal_trace;
