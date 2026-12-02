//! CPU-side hardware ray-tracing rehydration core (T3.1 phase 1).
//!
//! Upstream sources (both GPL-3.0):
//! - Ahmet-Dedeler/VIctory @ `434d4c394a5d14faa8d2f281b7231c310dbc5a24`:
//!   `packed` / `meshlet` / `positions` / `geometry` CPU expansion cores and
//!   their unit tests, plus the `synth` offline fixture.
//! - BareMetalVI/BareMetalVI @ `9b1ad561e2210dc02ea3d03625566a73cbfb24b8`:
//!   the `bvh_copy_trace` pure classifier core and its tests.
//!
//! Phase 1 scope (this card): pure-CPU, offline-compilable expansion and
//! classification cores with their unit tests. The live paths are deliberately
//! NOT wired here and belong to phase 2 after T2.4:
//!
//! - `hwrt::rehydrate` import hook, title-memory write-back and page readiness
//!   (upstream `rehydrate.rs`, `memory::want`, `apps/victory/src/run.rs` hook,
//!   `shadow.rs`);
//! - BM `bvh_copy_trace::after` / `present` GPU snapshot and present hooks;
//! - `hwrt::decode` / `build` / `capture` / `card_tests` (the D-group host DXR
//!   ray-query route, not part of the CPU rehydration core).
//!
//! The active modules are std-only and compile on both macOS and Windows. The
//! live title-memory readers in `geometry` / `meshlet` / `positions` keep the
//! upstream cross-platform seam (`geometry::title_into`: Windows uses
//! `crate::host::read_into`; non-Windows is a test-only plain-memory copy).
//! There is no production caller until phase 2, so the deferred seam surface
//! is allowed to be dead code until the T2.4 wiring lands.

// Phase 1 ships the CPU expansion/classification cores and their unit tests
// without the live callers (rehydrate hook, BM GPU trace hooks) that arrive in
// phase 2 after T2.4. In the non-test `cargo check --lib` build those items
// are therefore unused; allow dead_code for this module only. Remove this
// allow once the phase-2 wiring calls into the cores.
#![allow(dead_code)]

// CPU BVH expansion cores (Ahmet-Dedeler/VIctory@434d4c3). geometry owns the
// cross-platform title_into seam; meshlet/positions decode through it.
pub(crate) mod geometry;
pub(crate) mod meshlet;
pub(crate) mod packed;
pub(crate) mod positions;

// CPU expansion of rehydrate descriptions. The title import hook and page
// readiness still need to be connected before the game uses this path.
#[cfg(windows)]
pub(crate) mod rehydrate;

// BM BVH-copy trace pure classifier (BareMetalVI@9b1ad561). The live GPU
// snapshot/present hooks are deferred to phase 2 after T2.4.
pub(crate) mod bvh_copy_trace;

// Offline decoder for standard little-endian DXR build records. It does not
// rehydrate title memory or build a BVH.
mod build_inputs;

// synth.rs is the upstream synthetic-BVH test fixture (Ahmet@434d4c3). It
// depends on `hwrt::decode` (the D-group host ray-query route, deliberately
// not ported in phase 1) and on `victory_shader::bvh` walk helpers. The file
// is copied verbatim for the phase-2 / offline-harness work but is intentionally
// not compiled yet: `#[cfg(any())]` is always false. Its two `#[test]` cases
// (`half_bounds_are_conservative`, `the_walk_hits_what_it_is_aimed_at`) are
// skipped in phase 1. Unblock by porting decode.rs (D-group) or aligning with
// the T3.2 bvh traversal API, then register `mod synth;` (and drop this gate).
#[cfg(any())]
mod synth;
