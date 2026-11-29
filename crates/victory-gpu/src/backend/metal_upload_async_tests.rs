//! `VICTORY_METAL_UPLOAD_ASYNC`: uploads committed without a CPU wait run
//! before a command buffer on another queue that starts with `upload_wait`,
//! and their staging arenas are reused only once their upload ran.
use super::*;
use victory_metal::sys::{WMTPixelFormat, WMTResourceOptions, WMTTextureType, WMTTextureUsage};
use victory_metal::texture::TextureDescriptor;

const SIDE: u32 = 2048;

#[test]
#[ignore = "requires Metal"]
fn async_uploads_run_before_a_waiting_command_buffer_and_reuse_arenas() {
    let b = crate::backend::metal::MetalBackend::new_for_test().unwrap();
    let desc = TextureDescriptor {
        pixel_format: WMTPixelFormat::WMTPixelFormatR32Uint,
        width: SIDE,
        height: SIDE,
        type_: WMTTextureType::WMTTextureType2D,
        mipmap_level_count: 1,
        usage: WMTTextureUsage(1 | 0x10),
        options: WMTResourceOptions(0x20),
        ..Default::default()
    };
    let bytes = u64::from(SIDE * SIDE * 4);
    let mut up = PendingUploads::default();
    let mut textures = Vec::new();
    // More flushes than arenas: the pool must take arenas back.
    for i in 0..(UPLOAD_ARENAS as u32 + 3) {
        let t = b.device.new_texture(&desc).unwrap();
        b.add_resident(&[t.handle()]);
        let arena = up.ensure_arena(&b.device).unwrap();
        let base = arena.cursor;
        // SAFETY: `bytes` fit in the fresh or reused arena at `base`.
        let words = unsafe { std::slice::from_raw_parts_mut(arena.mem.add(base as usize).cast::<u32>(), (SIDE * SIDE) as usize) };
        for (k, w) in words.iter_mut().enumerate() {
            *w = i * 1_000_000 + k as u32;
        }
        arena.cursor = base + bytes.next_multiple_of(256);
        up.copies.push(PendingCopy {
            texture: t.clone(),
            offset: base,
            row: SIDE * 4,
            image: SIDE * SIDE * 4,
            size: [u64::from(SIDE), u64::from(SIDE), 1],
            slice: 0,
            mip: 0,
        });
        assert!(up.flush_mode(&b.queue, &b.device, true), "flush {i}");
        assert!(up.retired.len() <= UPLOAD_ARENAS);
        textures.push(t);
    }
    // Taken right after the last flush, while it may still run.
    let waited = upload_wait(&b.device);
    b.commit_residency();
    // Another queue, ordered only by the upload event.
    let other = b.device.new_queue(4).unwrap();
    let (out, ptr) = b.device.shared_buffer_mapped(&vec![0u8; (bytes as usize) * textures.len()]).unwrap();
    let cb = other.command_buffer().unwrap();
    if let Some((event, value)) = &waited {
        cb.encode_wait_for_event(event, *value);
    }
    let mut blit = cb.blit_encoder().unwrap();
    for (i, t) in textures.iter().enumerate() {
        blit.copy_from_texture_to_buffer(t, 0, 0, [0; 3], [u64::from(SIDE), u64::from(SIDE), 1], &out, i as u64 * bytes, SIDE * 4, SIDE * SIDE * 4);
    }
    blit.finish();
    cb.commit();
    cb.wait().unwrap();
    // SAFETY: the shared buffer is mapped for its length and the GPU is done.
    let got = unsafe { std::slice::from_raw_parts(ptr.cast::<u32>(), (SIDE * SIDE) as usize * textures.len()) };
    for (i, chunk) in got.chunks((SIDE * SIDE) as usize).enumerate() {
        for (k, w) in chunk.iter().enumerate() {
            assert_eq!(*w, i as u32 * 1_000_000 + k as u32, "texture {i} texel {k}");
        }
    }
    let event = upload_event(&b.device).unwrap();
    assert!(event.signaled_value() >= UPLOAD_VALUE.load(std::sync::atomic::Ordering::Acquire));
    eprintln!("UPLOAD async: {} flushes, last value {}, waited on GPU: {}, arenas retired {}", textures.len(),
        UPLOAD_VALUE.load(std::sync::atomic::Ordering::Acquire), waited.is_some(), up.retired.len());
}
