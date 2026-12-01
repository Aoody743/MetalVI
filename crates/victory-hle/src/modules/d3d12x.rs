//! `d3d12_xs.dll`: virtual memory setup, device creation, root signature
//! serialization. The device and everything it creates live in
//! `victory-gpu`.

use std::ffi::c_void;

use victory_gpu::device;
use victory_gpu::object::{HRESULT, Iid, Object};

use crate::{HleExport, HleModule};

/// Device creation; first hands the device the title's general allocator
/// (`XMemAlloc`, which honours the title's hooks) for resource memory.
extern "system" fn create_device(
    adapter: *const c_void,
    parameters: *const u32,
    iid: *const Iid,
    out: *mut *const Object,
) -> HRESULT {
    // shortcut: no `xmem` on the native macOS host before its page pool (L3).
    #[cfg(windows)]
    victory_gpu::resource::use_allocator(super::xmem::XMemAlloc, super::xmem::XMemFree);
    #[cfg(windows)]
    victory_gpu::resource::use_page_mapper(super::xmem::map_alias);
    #[cfg(windows)]
    victory_gpu::on_failure(host_gpu_failed);
    // What the GPU side's watch for frames that stop coming prints every
    // thread's stack with (`VICTORY_HANG_WATCH`). This fork's loader exposes
    // `dump_stacks` in diagnostics builds only and returns `()`; the watcher
    // wants a walked-thread count, so wrap it.
    #[cfg(all(windows, feature = "diagnostics"))]
    victory_gpu::on_stall(|| {
        victory_loader::dump_stacks();
        0
    });
    device::create(adapter, parameters, iid, out)
}

/// A host GPU failure ends the run like a crash: reported to the crash log,
/// then the process ends as the console ends a title.
#[cfg(windows)]
fn host_gpu_failed(what: &str) -> ! {
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, TerminateProcess};
    victory_loader::log_crash(&format!("VIctory: host GPU failure: {what}"));
    const DXGI_ERROR_DEVICE_REMOVED: u32 = 0x887A_0005;
    // SAFETY: ends our own process.
    unsafe { TerminateProcess(GetCurrentProcess(), DXGI_ERROR_DEVICE_REMOVED) };
    unreachable!("the process has ended")
}

/// Keeps the host's translations of the title's shaders in `dir` (a
/// folder of the cache) across runs, and its compiled pipelines beside it
/// (`pipelines`).
pub fn use_shader_cache(dir: std::path::PathBuf) {
    #[cfg(windows)]
    {
        victory_gpu::pipeline::use_pipeline_cache(dir.with_file_name("pipelines"));
        victory_gpu::shader_cache::use_shader_cache(dir);
    }
    #[cfg(not(windows))]
    let _ = dir;
}

#[cfg(windows)]
pub use victory_gpu::pipeline::{save_pipeline_cache, warm};

/// Summary of an offline Metal Shader Converter warm-up pass.
#[cfg(windows)]
#[derive(Clone, Copy, Debug, Default)]
pub struct MetalWarmSummary {
    pub available: bool,
    pub converted: usize,
    pub already_cached: usize,
    pub failed: usize,
    pub output_files: usize,
}

/// Pre-populates `VICTORY_METAL_CACHE` (or `<VICTORY_CACHE_DIR>/metal`) with
/// `.vmsc` files from the translated `VSH1` entries in `shader_dir`.
#[cfg(windows)]
pub fn warm_metal(shader_dir: &std::path::Path, jobs: usize) -> Result<MetalWarmSummary, String> {
    if !victory_gpu::metal_warm::available() {
        return Ok(MetalWarmSummary::default());
    }
    let report = victory_gpu::metal_warm::warm_shader_cache(
        shader_dir,
        victory_gpu::metal_warm::WarmOptions {
            jobs,
            limit: None,
            verify_sample: 0,
            progress_every: 1000,
        },
    )
    .map_err(|e| format!("{e:#}"))?;
    Ok(MetalWarmSummary {
        available: true,
        converted: report.total_converted(),
        already_cached: report.total_already_cached(),
        failed: report.total_failed(),
        output_files: report.output_files,
    })
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "d3d12x",
        dlls: &["d3d12_xs.dll"],
        exports: vec![
            HleExport {
                name: "D3D12ConfigureVirtualMemoryX",
                address: device::configure_virtual_memory as *const () as usize,
            },
            HleExport {
                name: "D3D12XboxCreateDevice",
                address: create_device as *const () as usize,
            },
            HleExport {
                name: "D3D12SerializeRootSignature",
                address: victory_gpu::root::serialize as *const () as usize,
            },
            HleExport {
                name: "D3D12SerializeVersionedRootSignature",
                address: victory_gpu::root::serialize_versioned as *const () as usize,
            },
            // The AMD upscaler's (Series S).
            HleExport {
                name: "D3D12CreateRootSignatureDeserializer",
                address: victory_gpu::root::create_deserializer as *const () as usize,
            },
            // A data import: the title reads the id at this address.
            HleExport {
                name: "IID_ID3D12Device",
                address: (&raw const device::IID) as usize,
            },
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{HleResolver, HostPolicy};
    use victory_loader::ImportResolver;
    use victory_loader::Resolution;
    use victory_pe::ImportSymbol;

    #[test]
    fn the_interface_id_import_is_bound_to_data() {
        let symbol = ImportSymbol::Name {
            hint: 0,
            name: "IID_ID3D12Device".into(),
        };
        let r = HleResolver::new(HostPolicy::none());
        let Resolution::Found { address, .. } = r.resolve("d3d12_xs.dll", &symbol) else {
            panic!("not bound");
        };
        // SAFETY: the address is our static id.
        assert_eq!(unsafe { *(address as *const [u8; 16]) }, device::IID);
    }
}
