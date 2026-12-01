//! Architecture-neutral pipeline description (DEV-PLAN v5.0 T2.3a).
//!
//! This module is the portable half of `HostPipeline`: it describes a
//! title pipeline (shader stages, root-signature bindings, render-target /
//! depth-stencil / rasterizer / blend state, vertex input layout and static
//! samplers) as plain Rust data with **no `windows` crate dependency**, so
//! it compiles and is unit-tested on macOS as well as Windows.
//!
//! The Windows D3D12 host backend (`pipeline::host_d3d12`, `#[cfg(windows)]`)
//! turns this description into `ID3D12PipelineState` / `ID3D12RootSignature`;
//! the native Metal backend (T2.3b/T2.3c) consumes the same contract. The
//! numeric fields keep the D3D12/DXGI enum values verbatim (the same convention
//! as [`crate::backend::metal_render_map`]) so a lossless conversion is
//! possible; the Metal-side mapping itself lives in `backend::metal_render_map`.
//!
//! The description is intentionally data-only: it does not own a GPU object and
//! never calls a backend. Fields are populated by the Windows conversion and by
//! the native path as those land (T2.3b/T2.3c), hence `dead_code` is allowed
//! until then.
//!
//! Structure reference (descriptor/PSO-description vs host-backend
//! construction split): BareMetalVI/BareMetalVI@9e4cce9a (GPL-3.0),
//! `crates/baremetal-gpu/src/pipeline.rs` + `crates/baremetal-gpu/src/pipeline/host.rs`
//! and `crates/baremetal-gpu/src/native/host.rs`.

#![allow(dead_code)]

/// Which kind of pipeline a [`PipelineDesc`] describes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum PipelineKind {
    /// Vertex/pixel (or mesh) graphics pipeline.
    #[default]
    Graphics,
    /// One compute stage.
    Compute,
    /// Mesh-shader graphics pipeline (graphics without a vertex input).
    Mesh,
}

/// A shader stage's role, matching the title's stage names.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum StageKind {
    #[default]
    Vertex,
    Pixel,
    Compute,
    Mesh,
    Geometry,
    Hull,
    Domain,
    /// Unknown / not yet classified.
    Other,
}

/// The kind of a root-signature parameter (D3D12 `D3D12_ROOT_PARAMETER_TYPE`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum RootParameterKind {
    /// `D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS`.
    #[default]
    Constants32,
    /// `D3D12_ROOT_PARAMETER_TYPE_CBV`.
    Cbv,
    /// `D3D12_ROOT_PARAMETER_TYPE_SRV`.
    Srv,
    /// `D3D12_ROOT_PARAMETER_TYPE_UAV`.
    Uav,
    /// `D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE`.
    DescriptorTable,
}

/// One shader stage of a pipeline and where its bindings go.
#[derive(Debug, Clone, Default)]
pub(crate) struct StageDesc {
    /// The stage role.
    pub(crate) stage: StageKind,
    /// D3D12 `D3D12_SHADER_VISIBILITY` (e.g. `D3D12_SHADER_VISIBILITY_ALL`).
    pub(crate) visibility: u32,
    /// Size of the per-stage root-constants block, in dwords (0 when absent).
    pub(crate) user_data_dwords: u32,
    /// Root CBV register slots this stage reads.
    pub(crate) root_cbvs: Vec<u32>,
    /// Root SRV register slots this stage reads.
    pub(crate) root_srvs: Vec<u32>,
    /// Root UAV register slots this stage reads.
    pub(crate) root_uavs: Vec<u32>,
}

/// A descriptor range inside a descriptor-table root parameter.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct DescriptorRangeDesc {
    /// `D3D12_DESCRIPTOR_RANGE_TYPE` (SRV/CBV/UAV/SAMPLER).
    pub(crate) range_type: u32,
    pub(crate) num_descriptors: u32,
    pub(crate) base_register: u32,
    pub(crate) register_space: u32,
    /// `D3D12_DESCRIPTOR_RANGE_FLAGS`.
    pub(crate) flags: u32,
    pub(crate) offset_in_descriptors_from_table_start: u32,
}

/// One root-signature parameter.
#[derive(Debug, Clone, Default)]
pub(crate) struct RootParameterDesc {
    pub(crate) kind: RootParameterKind,
    /// Shader register (`ShaderRegister`).
    pub(crate) register: u32,
    /// Register space (`RegisterSpace`).
    pub(crate) space: u32,
    /// `D3D12_SHADER_VISIBILITY`.
    pub(crate) visibility: u32,
    /// Number of 32-bit constants for [`RootParameterKind::Constants32`].
    pub(crate) num32bit_values: u32,
    /// The descriptor range for [`RootParameterKind::DescriptorTable`].
    pub(crate) descriptor_range: Option<DescriptorRangeDesc>,
}

/// A static sampler bound in the root signature (`D3D12_STATIC_SAMPLER_DESC`).
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct StaticSamplerDesc {
    /// `D3D12_FILTER`.
    pub(crate) filter: u32,
    /// `D3D12_TEXTURE_ADDRESS_MODE` for U/V/W.
    pub(crate) address_u: u32,
    pub(crate) address_v: u32,
    pub(crate) address_w: u32,
    pub(crate) mip_lod_bias: f32,
    pub(crate) max_anisotropy: u32,
    /// `D3D12_COMPARISON_FUNC`.
    pub(crate) comparison_func: u32,
    /// `D3D12_STATIC_BORDER_COLOR`.
    pub(crate) border_color: u32,
    pub(crate) min_lod: f32,
    pub(crate) max_lod: f32,
    pub(crate) shader_register: u32,
    pub(crate) register_space: u32,
    pub(crate) shader_visibility: u32,
}

/// The root signature a pipeline's translated shaders define.
#[derive(Debug, Clone, Default)]
pub(crate) struct RootSignatureDesc {
    pub(crate) parameters: Vec<RootParameterDesc>,
    pub(crate) static_samplers: Vec<StaticSamplerDesc>,
}

/// One render-target blend state (`D3D12_RENDER_TARGET_BLEND_DESC`).
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct RtBlendDesc {
    pub(crate) blend_enable: bool,
    pub(crate) logic_op_enable: bool,
    pub(crate) src_blend: u32,
    pub(crate) dest_blend: u32,
    pub(crate) blend_op: u32,
    pub(crate) src_blend_alpha: u32,
    pub(crate) dest_blend_alpha: u32,
    pub(crate) blend_op_alpha: u32,
    pub(crate) logic_op: u32,
    /// `D3D12_COLOR_WRITE_ENABLE` bitmask.
    pub(crate) render_target_write_mask: u8,
}

/// Blend state (`D3D12_BLEND_DESC`).
#[derive(Debug, Clone, Default)]
pub(crate) struct BlendDesc {
    pub(crate) alpha_to_coverage_enable: bool,
    pub(crate) independent_blend_enable: bool,
    /// One entry per render target (8 in D3D12).
    pub(crate) render_targets: [RtBlendDesc; 8],
}

/// Rasterizer state (`D3D12_RASTERIZER_DESC`).
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct RasterizerDesc {
    pub(crate) fill_mode: u32,
    pub(crate) cull_mode: u32,
    pub(crate) front_counter_clockwise: bool,
    pub(crate) depth_bias: i32,
    pub(crate) depth_bias_clamp: f32,
    pub(crate) slope_scaled_depth_bias: f32,
    pub(crate) depth_clip_enable: bool,
    pub(crate) multisample_enable: bool,
    pub(crate) antialiased_line_enable: bool,
    pub(crate) forced_sample_count: u32,
    pub(crate) conservative_raster: bool,
}

/// One stencil face (`D3D12_DEPTH_STENCILOP_DESC`).
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct StencilFaceDesc {
    pub(crate) fail_op: u32,
    pub(crate) depth_fail_op: u32,
    pub(crate) pass_op: u32,
    pub(crate) func: u32,
}

/// Depth-stencil state (`D3D12_DEPTH_STENCIL_DESC`).
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct DepthStencilDesc {
    pub(crate) depth_enable: bool,
    /// `D3D12_DEPTH_WRITE_MASK`.
    pub(crate) depth_write_mask: u32,
    pub(crate) depth_func: u32,
    pub(crate) stencil_enable: bool,
    pub(crate) stencil_read_mask: u8,
    pub(crate) stencil_write_mask: u8,
    pub(crate) front_face: StencilFaceDesc,
    pub(crate) back_face: StencilFaceDesc,
}

/// A render-target format entry (`D3D12_RT_FORMAT_ARRAY` element).
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct RenderTargetDesc {
    /// `DXGI_FORMAT`.
    pub(crate) format: u32,
}

/// One vertex input element (`D3D12_INPUT_ELEMENT_DESC`).
#[derive(Debug, Clone, Default)]
pub(crate) struct VertexInputElement {
    pub(crate) semantic_name: String,
    pub(crate) semantic_index: u32,
    /// `DXGI_FORMAT`.
    pub(crate) format: u32,
    pub(crate) input_slot: u32,
    pub(crate) aligned_byte_offset: u32,
    /// `D3D12_INPUT_CLASSIFICATION`.
    pub(crate) slot_class: u32,
    pub(crate) instance_data_step_rate: u32,
}

/// The graphics-specific state of a pipeline (the title's stream subobjects).
#[derive(Debug, Clone, Default)]
pub(crate) struct GraphicsStateDesc {
    pub(crate) sample_mask: u32,
    pub(crate) blend: BlendDesc,
    pub(crate) rasterizer: RasterizerDesc,
    pub(crate) depth_stencil: DepthStencilDesc,
    /// Render-target formats, in order (`NumRenderTargets` valid).
    pub(crate) render_targets: Vec<RenderTargetDesc>,
    /// `DXGI_FORMAT` for the depth-stencil view.
    pub(crate) depth_format: u32,
    pub(crate) sample_count: u32,
    pub(crate) sample_quality: u32,
    /// `D3D12_PRIMITIVE_TOPOLOGY_TYPE`.
    pub(crate) primitive_topology_type: u32,
    /// `D3D12_INDEX_BUFFER_STRIP_CUT_VALUE`.
    pub(crate) strip_cut_value: u32,
    pub(crate) vertex_input: Vec<VertexInputElement>,
    /// Whether the pipeline enables depth-bounds test (`D3D12_DEPTH_STENCIL_DESC1`).
    pub(crate) depth_bounds_test: bool,
}

/// Architecture-neutral description of a host pipeline.
///
/// The Windows host backend builds a D3D12 PSO from this; the native Metal
/// backend will consume it from T2.3b/T2.3c on. It owns no GPU resource.
#[derive(Debug, Clone, Default)]
pub(crate) struct PipelineDesc {
    pub(crate) kind: PipelineKind,
    /// Human-readable name for logs / the pipeline library.
    pub(crate) name: String,
    /// Shader stages, in pipeline order (vertex then pixel, or compute).
    pub(crate) stages: Vec<StageDesc>,
    /// The root signature the translated shaders' bindings define.
    pub(crate) root: RootSignatureDesc,
    /// Graphics state; `None` for compute pipelines.
    pub(crate) graphics: Option<GraphicsStateDesc>,
}

impl PipelineDesc {
    /// A graphics (vertex/pixel or mesh) pipeline description.
    pub(crate) fn graphics(
        name: impl Into<String>,
        stages: Vec<StageDesc>,
        root: RootSignatureDesc,
        graphics: GraphicsStateDesc,
        mesh: bool,
    ) -> Self {
        Self {
            kind: if mesh { PipelineKind::Mesh } else { PipelineKind::Graphics },
            name: name.into(),
            stages,
            root,
            graphics: Some(graphics),
        }
    }

    /// A compute pipeline description.
    pub(crate) fn compute(
        name: impl Into<String>,
        stages: Vec<StageDesc>,
        root: RootSignatureDesc,
    ) -> Self {
        Self {
            kind: PipelineKind::Compute,
            name: name.into(),
            stages,
            root,
            graphics: None,
        }
    }

    pub(crate) fn is_compute(&self) -> bool {
        self.kind == PipelineKind::Compute
    }

    pub(crate) fn is_mesh(&self) -> bool {
        self.kind == PipelineKind::Mesh
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn graphics_desc_carries_default_blend_and_sample_state() {
        let g = GraphicsStateDesc::default();
        assert_eq!(g.blend.render_targets.len(), 8);
        assert_eq!(g.sample_count, 0); // caller fills from DXGI_SAMPLE_DESC
        let desc = PipelineDesc::graphics(
            "g",
            vec![StageDesc::default()],
            RootSignatureDesc::default(),
            g,
            false,
        );
        assert_eq!(desc.kind, PipelineKind::Graphics);
        assert!(desc.graphics.is_some());
        assert!(!desc.is_compute());
        assert!(!desc.is_mesh());
    }

    #[test]
    fn compute_desc_has_no_graphics_state() {
        let desc = PipelineDesc::compute("cs", vec![StageDesc::default()], RootSignatureDesc::default());
        assert_eq!(desc.kind, PipelineKind::Compute);
        assert!(desc.is_compute());
        assert!(desc.graphics.is_none());
    }

    #[test]
    fn mesh_kind_is_distinct_from_plain_graphics() {
        let desc = PipelineDesc::graphics(
            "mesh",
            vec![],
            RootSignatureDesc::default(),
            GraphicsStateDesc::default(),
            true,
        );
        assert!(desc.is_mesh());
        assert!(!desc.is_compute());
    }

    #[test]
    fn vertex_input_element_keeps_semantic_and_layout() {
        let e = VertexInputElement {
            semantic_name: "POSITION".to_owned(),
            semantic_index: 0,
            format: 28, // DXGI_FORMAT_R32G32B32_FLOAT
            input_slot: 0,
            aligned_byte_offset: 0,
            slot_class: 0,
            instance_data_step_rate: 0,
        };
        assert_eq!(e.semantic_name, "POSITION");
        assert_eq!(e.format, 28);
        assert_eq!(e.aligned_byte_offset, 0);
    }

    #[test]
    fn root_signature_holds_parameters_and_static_samplers() {
        let root = RootSignatureDesc {
            parameters: vec![RootParameterDesc {
                kind: RootParameterKind::Constants32,
                register: 0,
                space: 0,
                visibility: 0,
                num32bit_values: 4,
                descriptor_range: None,
            }],
            static_samplers: vec![StaticSamplerDesc {
                filter: 0,
                address_u: 1,
                address_v: 1,
                address_w: 1,
                ..Default::default()
            }],
        };
        assert_eq!(root.parameters.len(), 1);
        assert_eq!(root.parameters[0].num32bit_values, 4);
        assert_eq!(root.static_samplers.len(), 1);
        assert_eq!(root.static_samplers[0].address_u, 1);
    }

    #[test]
    fn graphics_state_round_trips_render_targets_and_depth() {
        let mut g = GraphicsStateDesc::default();
        g.render_targets.push(RenderTargetDesc { format: 28 });
        g.depth_format = 45; // DXGI_FORMAT_D32_FLOAT
        g.depth_stencil.depth_enable = true;
        g.depth_stencil.depth_func = 2; // D3D12_COMPARISON_FUNC_LESS
        assert_eq!(g.render_targets.len(), 1);
        assert_eq!(g.render_targets[0].format, 28);
        assert_eq!(g.depth_format, 45);
        assert!(g.depth_stencil.depth_enable);
        assert_eq!(g.depth_stencil.depth_func, 2);
    }
}
