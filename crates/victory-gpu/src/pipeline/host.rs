//! Host pipeline handle, platform dispatcher (DEV-PLAN v5.0 T2.3a).
//!
//! * **Windows**: the D3D12 PSO / root-signature construction lives in
//!   [`super::host_d3d12`] (`#[cfg(windows)]`). This module re-exports its
//!   public surface so existing callers (`draw`, `backend::metal*`,
//!   `pipeline::make`) keep using `crate::pipeline::host::HostPipeline`
//!   unchanged.
//! * **Non-Windows (macOS)**: no D3D12 PSO is built. The explicit
//!   description-only [`super::host_macos::HostPipeline`] retains a neutral
//!   [`super::desc::PipelineDesc`] for the native Metal backend
//!   (T2.3b/T2.3c); until that wiring lands, macOS pipelines are not hosted.
//!
//! The D3D12 construction was moved verbatim from this file into
//! `host_d3d12.rs`; the split follows the BareMetalVI descriptor/host-backend
//! separation (Refs below).
//!
//! Refs: BareMetalVI/BareMetalVI@9e4cce9a (GPL-3.0),
//! `crates/baremetal-gpu/src/pipeline/host.rs` vs
//! `crates/baremetal-gpu/src/native/host.rs`.

// `Input`/`Stage` are the host module's internal description types and
// `metal_mesh_bytes` is reached by the existing `metal_mesh32k_tests` through
// this path; they are part of the `pipeline::host` surface even where the
// non-test lib check does not reference them directly.
#[cfg(windows)]
#[allow(unused_imports)]
pub(crate) use super::host_d3d12::{
    bounded_root_srvs, metal_mesh_bytes, GraphicsState, HostPipeline, Input, Stage,
};

// The macOS description-only handle is the explicit non-Windows path; it is
// consumed by the native Metal backend from T2.3b/T2.3c, so the re-export is
// intentionally unused in the T2.3a macOS lib check.
#[cfg(not(windows))]
#[allow(unused_imports)]
pub(crate) use super::host_macos::HostPipeline;
