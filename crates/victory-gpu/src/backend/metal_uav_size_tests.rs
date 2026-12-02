//! Size queries on writable images on our path (console code -> DXIL -> MSC
//! -> Metal). The console compiler asks an image for its size two ways:
//! `image_get_resinfo`, and by reading the width and height bits of the
//! descriptor's dwords 1 and 2 as numbers. Both become DXIL's
//! `getDimensions`. For a writable image DXC writes an undefined level (a
//! writable view has one level); halfwave50/VIctory-macOS-halfwave50
//! measured that D3DMetal answers that undefined level with a size of 0
//! (their `uav_size_tests`, commits b9ac764, 5137261, 627fae6, 0f3ed38).
//!
//! Here the real translator, MSC and `MetalBackend::run` answer the same
//! queries over views of one-level and three-level textures (a writable view
//! of level 1 of 3 must read the size of that level, as D3D12 defines it).
//! The test program and its encodings follow halfwave50's
//! `uav_size_tests.rs` (GPL-3.0).

use super::*;
use crate::backend::metal_texture::{MetalTexture, make_texture_entry};
use victory_metal::ir::DescriptorEntry;
use victory_metal::sys::{self, WMTPixelFormat as P, WMTResourceOptions as Storage};
use victory_metal::texture::TextureDescriptor;
use victory_shader::native::{ComputeIo, HwStage, NativeProgram, ResourceType, RootParam as NativeRoot, RootType, StageIo, UsedResource};

const S_ENDPGM: u32 = 0xBF81_0000;
const S_WAITCNT_LGKM: u32 = 0xBF8C_C07F;

/// `v_mov_b32 v<dst>, <src>` (an SGPR's number; 128 + k: the constant k).
const fn v_mov(dst: u8, src: u32) -> u32 {
    0x7E00_0200 | (dst as u32) << 17 | src
}

/// MIMG `<op> v<vdata>.., v<vaddr>.., s[8:15] dmask:<dmask> dim:2D unorm`.
const fn image(op: u32, dmask: u32, vdata: u8, vaddr: u8) -> [u32; 2] {
    [0xF000_0000 | op << 18 | 1 << 12 | dmask << 8 | 1 << 3, vaddr as u32 | (vdata as u32) << 8 | 2 << 16]
}

/// `buffer_store_dword v<vdata>, v16, s[40:43], 0 offen offset:<offset>`.
const fn store(vdata: u8, offset: u32) -> [u32; 2] {
    [0xE070_1000 | offset, 0x800A_0010 | (vdata as u32) << 8]
}

/// Per thread, four dwords at 32 times its number: the width and height
/// `image_get_resinfo` gives for the writable image at table dword 0, then
/// dwords 1 and 2 of its descriptor read as numbers. The program also
/// stores to the image (texel 0, 0), so it is a writable view.
fn native() -> NativeProgram {
    let mut w = vec![
        0xBE84_0300, // s_mov_b32 s4, s0
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF40C_0202,
        0xFA00_0000, // s_load_dwordx8 s[8:15], s[4:5], 0
        0xF408_0A02,
        0xFA00_0020, // s_load_dwordx4 s[40:43], s[4:5], 0x20
        S_WAITCNT_LGKM,
        0x3420_0085, // v_lshlrev_b32 v16, 5, v0
        v_mov(1, 128),
        v_mov(2, 128),
    ];
    w.extend(image(0x0E, 3, 4, 1)); // image_get_resinfo v[4:5], v1
    w.extend((8..12).map(|r| v_mov(r, 128)));
    w.extend(image(0x08, 0xF, 8, 1)); // image_store v[8:11], v[1:2]
    w.extend([v_mov(6, 9), v_mov(7, 10)]); // descriptor dwords 1 and 2
    for (k, r) in (4..8).enumerate() {
        w.extend(store(r, 4 * k as u32));
    }
    w.push(S_ENDPGM);
    let range = |kind, table_offset_dwords, dwords| UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords,
        lower_bound: 0,
        stride: 0,
        dwords,
        user_data: 0,
        slot: 0,
    };
    NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 32,
        layout: vec![NativeRoot { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 0, slot: 0 }],
        used: vec![range(ResourceType::Uav, 0, 8), range(ResourceType::Uav, 8, 4)],
        io: StageIo::Cs(ComputeIo { rsrc2: 1 << 1, threads: [32, 1, 1] }),
        code: w.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// The width and height in a descriptor's dwords 1 and 2.
fn descriptor_size(d1: u32, d2: u32) -> (u32, u32) {
    ((d1 >> 30 | (d2 & 0x3FFF) << 2) + 1, (d2 >> 14 & 0xFFFF) + 1)
}

/// An R32_FLOAT 2D texture the shader may write.
fn texture(backend: &MetalBackend, (width, height): (u32, u32), mips: u32) -> MetalTexture {
    let texture = backend
        .device
        .new_texture(&TextureDescriptor {
            pixel_format: P::WMTPixelFormatR32Float,
            width,
            height,
            mipmap_level_count: mips,
            usage: sys::WMTTextureUsage(1 | 2 | 0x10), // read, write, pixel format view
            options: Storage::WMTResourceStorageModePrivate,
            ..Default::default()
        })
        .unwrap();
    // SAFETY: ResourceDesc is an integer-only C record.
    let mut desc: crate::resource::ResourceDesc = unsafe { std::mem::zeroed() };
    desc.dimension = 3; // TEXTURE2D
    desc.width = width.into();
    desc.height = height;
    desc.depth_or_array_size = 1;
    desc.mip_levels = mips as u16;
    desc.format = 41; // DXGI_FORMAT_R32_FLOAT
    desc.sample_count = 1;
    desc.flags = 4; // ALLOW_UNORDERED_ACCESS
    MetalTexture { _parent: None, bytes: 0, texture, pixel: P::WMTPixelFormatR32Float, desc, mips, slices: 1, companion: Default::default(), twin: None }
}

/// What thread 0 stored for a writable view of `level` of `tex`, and
/// whether all 32 threads stored the same.
fn run(backend: &MetalBackend, shader: &victory_shader::emit::HostShader, tex: &MetalTexture, level: u32) -> ([u32; 4], bool) {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
    const BYTES: usize = 4096;
    const SLOT: u32 = 4;
    // D3D12_UNORDERED_ACCESS_VIEW_DESC: R32_FLOAT, TEXTURE2D, MipSlice in word 2.
    let words = [41u32, 4, level, 0, 0, 0, 0, 0, 0, 0];
    let (view, entry) = make_texture_entry(tex, Some(&words), true).expect("view");
    // SAFETY: fresh allocations of our own, freed below.
    let mem = unsafe { VirtualAlloc(std::ptr::null(), BYTES, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
    assert!(!mem.is_null());
    // SAFETY: as above.
    unsafe { std::slice::from_raw_parts_mut(mem.cast::<u32>(), BYTES / 4) }.fill(0xDEAD_BEEF);
    // SAFETY: as above.
    let out = unsafe { backend.device.wrap(mem, BYTES as u64) }.unwrap();
    let mut heap_bytes = vec![0u8; 16 * size_of::<DescriptorEntry>()];
    let mut put = |slot: u32, e: DescriptorEntry| {
        let at = slot as usize * size_of::<DescriptorEntry>();
        // SAFETY: three plain u64s.
        let b = unsafe { std::slice::from_raw_parts(std::ptr::from_ref(&e).cast::<u8>(), size_of::<DescriptorEntry>()) };
        heap_bytes[at..at + b.len()].copy_from_slice(b);
    };
    // The table at SLOT * 32: the image at dword 0, the raw buffer at dword 8.
    put(SLOT, entry);
    put(SLOT + 1, DescriptorEntry::buffer(out.gpu_address, BYTES as u64));
    let heap = backend.device.shared_buffer(&heap_bytes).unwrap();
    backend.chunks().residency().add(&[out.handle(), heap.handle(), tex.texture.handle()]);
    backend.chunks().residency().commit();
    let (pso, conv) = backend.device.compute_pipeline_dxil(&shader.dxil, &root_params(shader), &static_samplers(shader)).unwrap();
    let mp = Arc::new(MetalCompute {
        cost_ns: Default::default(),
        name: "uav size".into(),
        pso,
        threadgroup: [conv.threadgroup[0].into(), 1, 1],
        top_level: conv.top_level.clone(),
    });
    let mut top = conv.top_level.clone();
    let mut tables = Vec::new();
    for (i, r) in root_layout(shader).into_iter().enumerate() {
        match r {
            RootSlot::Constants(n) => {
                let mut words = vec![0u32; n as usize];
                for u in &shader.user_data {
                    if let (RootType::Table, 0, 0) = (u.root, u.slot, u.dword) {
                        words[u.index as usize] = SLOT * 32;
                    }
                }
                assert!(top.set_constants(victory_shader::emit::USER_DATA_SPACE, 0, &words));
            }
            RootSlot::TableUav(_) => tables.push((top.offset_of(i).unwrap(), DescriptorEntry::buffer(out.gpu_address, BYTES as u64))),
            RootSlot::Uav(s) if s == victory_shader::emit::SLOT_DIAG => assert!(top.set_u64(i, diag::gpu(backend))),
            RootSlot::Uav(s) if s == victory_shader::emit::SLOT_WAVE_SCRATCH => assert!(top.set_u64(i, backend.wave_scratch_gpu())),
            other => panic!("unexpected root slot {other:?}"),
        }
    }
    let op = Arc::new(MetalOp::Dispatch(MetalCmd {
        pso: mp,
        heap: Some(heap.clone()),
        sampler_heap: Some(heap.clone()),
        top: top.bytes,
        groups: [1, 1, 1],
        tables,
        loop_counts: None,
        after_barrier: true,
    }));
    assert!(backend.run(&[op]), "submission failed");
    // SAFETY: the GPU is done; inside the allocation.
    let stored = unsafe { std::slice::from_raw_parts(mem.cast::<u32>(), 32 * 8) };
    let first: [u32; 4] = stored[..4].try_into().unwrap();
    let same = stored.chunks(8).all(|t| t[..4] == first);
    drop((view, out, heap));
    // SAFETY: ours, no longer used by the GPU.
    unsafe { VirtualFree(mem, 0, MEM_RELEASE) };
    (first, same)
}

/// A size query on a writable view, by both of the translator's paths,
/// reads the size of the view's level: 48 x 20 for a one-level texture,
/// 32 x 16 and 16 x 8 for views of levels 1 and 2 of a 64 x 32 texture.
#[test]
fn a_writable_images_size_is_its_views_size_on_metal() {
    victory_metal::require_metal!();
    let _pool = victory_metal::Pool::new();
    victory_shader::emit::set_metal_host();
    let shader = victory_shader::emit::translate_native(&native()).expect("translate");
    let backend = MetalBackend::new().unwrap();
    let one = texture(&backend, (48, 20), 1);
    let three = texture(&backend, (64, 32), 3);
    let cases = [("48x20, one level", &one, 0, (48, 20)), ("64x32, level 1 of 3", &three, 1, (32, 16)), ("64x32, level 2 of 3", &three, 2, (16, 8))];
    let mut failed = Vec::new();
    for (what, tex, level, want) in cases {
        let (got, same) = run(&backend, &shader, tex, level);
        let query = (got[0], got[1]);
        let descriptor = descriptor_size(got[2], got[3]);
        eprintln!("UAV SIZE {what}: query {query:?}, descriptor {descriptor:?} (dwords {:#x}, {:#x}); threads same: {same}", got[2], got[3]);
        if query != want || descriptor != want || !same {
            failed.push(format!("{what}: query {query:?}, descriptor {descriptor:?}, want {want:?}, threads same {same}"));
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}
