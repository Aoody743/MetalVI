//! Run in a dedicated test process with Metal available: the backend and
//! retirement queue are process-wide.
use std::sync::Arc;
use std::time::{Duration, Instant};

use super::{BACKEND, FORGOTTEN_TEXTURE_BYTES, FORGOTTEN_TEXTURES, MetalBackend, RETIRED, forget_resource, retire_resource_textures, retired_texture_census, sweep_retired};
use crate::backend::metal_texture::MetalTexture;
use crate::backend::metal_draw::{Attachment, MetalResolve};
use crate::resource::ResourceDesc;
use victory_metal::texture::TextureDescriptor;

#[test]
#[ignore = "requires a dedicated process and a Metal device"]
fn retired_texture_bytes_are_released_once_after_retirement() {
    assert!(victory_metal::sys::available(), "victorymetal bridge is unavailable");
    let _pool = victory_metal::Pool::new();
    let backend = BACKEND.get_or_init(|| Some(MetalBackend::new().unwrap())).as_ref().unwrap();
    let initial = backend.texture_budget.lock().unwrap().live;
    let forgotten = FORGOTTEN_TEXTURES.load(std::sync::atomic::Ordering::Relaxed);
    let forgotten_bytes = FORGOTTEN_TEXTURE_BYTES.load(std::sync::atomic::Ordering::Relaxed);
    let bytes = 4096;

    let add = |key| {
        let texture = backend.device.new_texture(&TextureDescriptor {
            usage: victory_metal::sys::WMTTextureUsage(1 | 0x10),
            ..Default::default()
        }).unwrap();
        backend.add_resident(&[texture.handle()]);
        // SAFETY: ResourceDesc consists solely of integer fields.
        let desc: ResourceDesc = unsafe { std::mem::zeroed() };
        let texture = Arc::new(MetalTexture {
            _parent: None,
            pixel: texture.pixel_format(),
            texture,
            desc,
            mips: 1,
            slices: 1,
            bytes,
            companion: Default::default(),
            twin: None,
        });
        backend.note_texture_created(bytes);
        backend.textures.lock().unwrap().insert(key, Some(texture.clone()));
        texture
    };

    let ordinary = usize::MAX - 1;
    drop(add(ordinary));
    assert_eq!(backend.texture_budget.lock().unwrap().live, initial + bytes);
    forget_resource(ordinary);
    assert_eq!(backend.texture_budget.lock().unwrap().live, initial);
    assert_eq!(FORGOTTEN_TEXTURES.load(std::sync::atomic::Ordering::Relaxed), forgotten + 1);
    assert_eq!(FORGOTTEN_TEXTURE_BYTES.load(std::sync::atomic::Ordering::Relaxed), forgotten_bytes + bytes);

    let placed = usize::MAX - 2;
    let in_use = add(placed);
    let attachment = Attachment {
        resource: placed,
        _owner: Some(in_use.clone()),
        texture: in_use.texture.clone(),
        pixel: in_use.pixel.0,
        level: 0,
        slice: 0,
        width: 1,
        height: 1,
        samples: 1,
        companion: None,
        twin: None,
    };
    let resolve = MetalResolve {
        _src_owner: Some(in_use.clone()),
        _dst_owner: Some(in_use.clone()),
        src: in_use.texture.clone(),
        src_slice: 0,
        dst: in_use.texture.clone(),
        dst_level: 0,
        dst_slice: 0,
        format: in_use.pixel,
        region: None,
    };
    let readback = super::MetalOp::FloatRowReadback {
        src: in_use.texture.clone(),
        _owner: Some(in_use.clone()),
        dst: backend.device.shared_buffer(&[0; 16]).unwrap(),
        offset: 0,
        width: 1,
    };
    let alias = MetalTexture::alias_view_of(
        in_use.clone(),
        in_use.desc,
        in_use.pixel,
        victory_metal::sys::WMTTextureType::WMTTextureType2D,
    ).expect("alias view");
    drop(in_use);
    retire_resource_textures(placed);
    forget_resource(placed);
    assert_eq!(backend.texture_budget.lock().unwrap().live, initial + bytes);
    assert_eq!(FORGOTTEN_TEXTURES.load(std::sync::atomic::Ordering::Relaxed), forgotten + 1);
    assert_eq!(retired_texture_census(), (bytes, bytes, 0));

    {
        let mut retired = RETIRED.lock().unwrap();
        assert_eq!(retired.len(), 1);
        retired[0].0 = Instant::now() - Duration::from_secs(21);
    }
    sweep_retired();
    assert_eq!(backend.texture_budget.lock().unwrap().live, initial + bytes);
    {
        let mut retired = RETIRED.lock().unwrap();
        assert!(!retired[0].1, "a texture held by another user stays resident");
        retired[0].0 = Instant::now() - Duration::from_secs(31);
    }
    sweep_retired();
    assert_eq!(backend.texture_budget.lock().unwrap().live, initial + bytes);
    assert_eq!(RETIRED.lock().unwrap().len(), 1);
    RETIRED.lock().unwrap()[0].0 = Instant::now() - Duration::from_secs(21);
    drop(attachment);
    sweep_retired();
    assert_eq!(retired_texture_census(), (bytes, bytes, 0));
    drop(resolve);
    sweep_retired();
    assert_eq!(retired_texture_census(), (bytes, bytes, 0));
    drop(readback);
    sweep_retired();
    assert_eq!(retired_texture_census(), (bytes, bytes, 0));
    drop(alias);
    sweep_retired();
    assert_eq!(retired_texture_census(), (0, 0, bytes));
    {
        let mut retired = RETIRED.lock().unwrap();
        assert!(retired[0].1);
        retired[0].0 = Instant::now() - Duration::from_secs(31);
    }
    sweep_retired();
    assert!(RETIRED.lock().unwrap().is_empty());
    assert_eq!(retired_texture_census(), (0, 0, 0));
    assert_eq!(backend.texture_budget.lock().unwrap().live, initial);
    sweep_retired();
    assert_eq!(backend.texture_budget.lock().unwrap().live, initial);
    backend.commit_residency();
}
