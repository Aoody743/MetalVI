//! Explicit non-Windows host path for T2.3a: **no D3D12 PSO**.
//!
//! On macOS the title's pipeline is represented by the architecture-neutral
//! [`super::desc::PipelineDesc`] rather than an `ID3D12PipelineState`. This
//! handle exists so the `crate::pipeline::host::HostPipeline` path stays present
//! on every target and callers do not need target-specific imports. It owns no
//! GPU object and never fakes a PSO; the native Metal backend consumes the
//! description from T2.3b/T2.3c on.
//!
//! The handle is the explicit non-Windows path for T2.3a and is consumed by
//! the native Metal backend from T2.3b/T2.3c; until then it is only exercised
//! by the unit tests below, hence `dead_code` is allowed.

#![allow(dead_code)]

use super::desc::PipelineDesc;

/// Description-only host pipeline on macOS (no host PSO).
#[derive(Debug)]
pub(crate) struct HostPipeline {
    /// The portable pipeline description the native backend will consume.
    pub(crate) desc: PipelineDesc,
}

impl HostPipeline {
    /// Builds a description-only host pipeline from a portable description.
    ///
    /// Returns `Some` for a well-formed description; there is no backend
    /// compilation step on macOS in T2.3a, so this never returns `None` for
    /// a present description.
    pub(crate) fn from_desc(desc: PipelineDesc) -> Option<Self> {
        Some(Self { desc })
    }

    /// The portable pipeline description.
    pub(crate) fn desc(&self) -> &PipelineDesc {
        &self.desc
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn macos_host_pipeline_is_description_only() {
        let desc = PipelineDesc::compute("cs", Vec::new(), Default::default());
        let p = HostPipeline::from_desc(desc.clone()).expect("description-only handle");
        assert_eq!(p.desc().name, "cs");
        assert!(p.desc().is_compute());
        assert!(p.desc().graphics.is_none());
    }

    #[test]
    fn macos_host_pipeline_keeps_graphics_description() {
        let g = super::super::desc::GraphicsStateDesc::default();
        let desc = PipelineDesc::graphics(
            "gfx",
            Vec::new(),
            Default::default(),
            g,
            false,
        );
        let p = HostPipeline::from_desc(desc).expect("description-only handle");
        assert!(p.desc().graphics.is_some());
        assert!(!p.desc().is_compute());
    }
}
