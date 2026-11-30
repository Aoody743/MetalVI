//! Commands that use the shared Metal encoders directly on macOS.

use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use victory_metal::clear_resolve::{ClearRect, ClearResolve, ClearTarget, ClearValue};
use victory_metal::present::{MetalLayer, PresentConverter};
use victory_metal::render::{PassColor, RenderPass};
use victory_metal::sys::{
    WMTCommandBufferStatus, WMTLoadAction, WMTPixelFormat, WMTResourceOptions, WMTStoreAction,
    WMTTextureType, WMTTextureUsage,
};
use victory_metal::texture::{Texture, TextureDescriptor};
use victory_metal::{CommandBuffer, Device, Error, Pool, Queue, Result};

use crate::descriptor::RtvRecord;
use crate::object::This;

struct Presenter {
    layer: MetalLayer,
    converter: Option<Result<PresentConverter>>,
    presented: u64,
}

static PRESENTER: Mutex<Option<Presenter>> = Mutex::new(None);

pub fn set_native_present_layer(layer: Option<MetalLayer>) {
    *PRESENTER.lock().unwrap_or_else(|e| e.into_inner()) = layer.map(|layer| Presenter {
        layer,
        converter: None,
        presented: 0,
    });
}

pub(crate) struct Frame {
    scene: (Texture, u32),
    overlays: Vec<(Texture, u32)>,
    requested: usize,
}

impl Frame {
    pub(crate) fn from_planes(planes: &[This]) -> Option<Self> {
        let (&scene, overlays) = planes.split_first()?;
        Some(Self {
            scene: crate::resource::native_present_texture(scene)?,
            overlays: overlays
                .iter()
                .filter_map(|&resource| crate::resource::native_present_texture(resource))
                .collect(),
            requested: planes.len(),
        })
    }

    pub(crate) fn present(self) {
        if victory_metal::stop::raised() {
            return;
        }
        let _pool = Pool::new();
        let mut guard = PRESENTER.lock().unwrap_or_else(|e| e.into_inner());
        let (Some(presenter), Some(backend)) = (guard.as_mut(), backend()) else {
            return;
        };
        let Ok(drawable) = presenter.layer.next_drawable() else {
            return;
        };
        let result: Result<usize> = (|| {
            let converter = presenter
                .converter
                .get_or_insert_with(|| PresentConverter::new(&backend.device))
                .as_mut()
                .map_err(|error| error.clone())?;
            let target = Texture::from_object(drawable.texture()?);
            let cb = backend.queue.command_buffer()?;
            let (texture, format) = self.scene;
            converter.draw(&cb, &texture, format, &target, Default::default())?;
            let mut encoded = 1;
            for (texture, format) in self.overlays {
                match converter.overlay(&cb, &texture, format, &target, Default::default()) {
                    Ok(()) => encoded += 1,
                    Err(error) => warn_present(&error),
                }
            }
            cb.present(&drawable);
            if let Err(error) = commit(&cb) {
                victory_metal::stop::raise();
                return Err(error);
            }
            Ok(encoded)
        })();
        match result {
            Ok(encoded) => {
                presenter.presented += 1;
                if presenter.presented.is_power_of_two() {
                    tracing::info!(
                        presented = presenter.presented,
                        requested = self.requested,
                        encoded,
                        "native Metal drawable presented"
                    );
                }
            }
            Err(error) => warn_present(&error),
        }
    }
}

fn warn_present(error: &Error) {
    static REPORTED: OnceLock<()> = OnceLock::new();
    REPORTED.get_or_init(|| tracing::warn!(%error, "native Metal present failed"));
}

struct NativeMetal {
    device: Device,
    queue: Queue,
    clears: OnceLock<Result<ClearResolve>>,
}

fn backend() -> Option<&'static NativeMetal> {
    static BACKEND: OnceLock<Result<NativeMetal>> = OnceLock::new();
    if !victory_metal::sys::available() {
        return None;
    }
    BACKEND
        .get_or_init(|| {
            let device = Device::first()?;
            let queue = device.new_queue(4)?;
            Ok(NativeMetal {
                device,
                queue,
                clears: OnceLock::new(),
            })
        })
        .as_ref()
        .ok()
}

#[derive(Clone)]
pub(crate) enum Command {
    Clear(Clear),
    Copy { src: Texture, dst: Texture },
}

#[derive(Clone)]
pub(crate) struct Clear {
    texture: Texture,
    pixel: WMTPixelFormat,
    color: [f32; 4],
    rects: Vec<ClearRect>,
}

fn color_target(resource: This) -> Option<Texture> {
    let _pool = Pool::new();
    let backend = backend()?;
    crate::resource::native_texture(resource, |desc| {
        if desc.dimension != 3
            || desc.depth_or_array_size != 1
            || desc.mip_levels != 1
            || desc.sample_count != 1
            || desc.flags & 1 == 0
            || desc.flags & 2 != 0
        {
            return None;
        }
        let format = crate::resource::target_format(crate::resource::pc_format(desc.format));
        let pixel_format =
            WMTPixelFormat(super::metal_map::map_pixel_format(format as i32)? as u32);
        backend
            .device
            .new_texture(&TextureDescriptor {
                pixel_format,
                width: u32::try_from(desc.width).ok()?,
                height: desc.height,
                usage: WMTTextureUsage(1 | 4),
                type_: WMTTextureType::WMTTextureType2D,
                options: WMTResourceOptions::WMTResourceStorageModePrivate,
                ..Default::default()
            })
            .ok()
    })
}

pub(crate) fn linear_color_target(
    desc: crate::resource::ResourceDesc,
    len: u64,
    address_alignment: u64,
) -> Option<(victory_metal::Buffer, std::ptr::NonNull<u8>, Texture)> {
    if desc.dimension != 3
        || desc.depth_or_array_size != 1
        || desc.mip_levels != 1
        || desc.sample_count != 1
        || desc.flags & 7 != 1
    {
        return None;
    }
    let pixel_format = match crate::resource::target_format(crate::resource::pc_format(desc.format))
    {
        28 => WMTPixelFormat::WMTPixelFormatRGBA8Unorm,
        87 => WMTPixelFormat::WMTPixelFormatBGRA8Unorm,
        _ => return None,
    };
    let layout = crate::resource::texture_layout(&desc)?;
    let [plane] = layout.planes.as_slice() else {
        return None;
    };
    let [mip] = plane.layout.mips.as_slice() else {
        return None;
    };
    if plane.offset != 0
        || plane.layout.desc.swizzle != victory_formats::texture::Swizzle::LINEAR
        || plane.layout.desc.element_bytes != 4
        || mip.offset != 0
        || mip.tail.is_some()
        || u64::from(mip.width) != desc.width
        || mip.height != desc.height
        || mip.pitch < mip.width
    {
        return None;
    }
    let pitch = u64::from(mip.pitch) * 4;
    if pitch.checked_mul(mip.height.into())? > len {
        return None;
    }
    let metal = TextureDescriptor {
        pixel_format,
        width: mip.width,
        height: mip.height,
        usage: WMTTextureUsage(1 | 4),
        type_: WMTTextureType::WMTTextureType2D,
        options: WMTResourceOptions::WMTResourceStorageModeShared,
        ..Default::default()
    };
    metal.check_limits().ok()?;
    let _pool = Pool::new();
    let device = &backend()?.device;
    use victory_metal::sys::{self, WMTGPUFamily};
    // SAFETY: the device is live and the formats above support linear textures.
    let (apple, alignment) = unsafe {
        (
            sys::MTLDevice_supportsFamily(device.handle(), WMTGPUFamily::WMTGPUFamilyApple1),
            sys::MTLDevice_minimumLinearTextureAlignmentForPixelFormat(
                device.handle(),
                pixel_format,
            ),
        )
    };
    if !apple || alignment == 0 || !pitch.is_multiple_of(alignment) {
        return None;
    }
    let (buffer, ptr) = device.zeroed_shared_buffer(len).ok()?;
    let ptr = std::ptr::NonNull::new(ptr)?;
    if !(ptr.as_ptr() as u64).is_multiple_of(address_alignment) {
        return None;
    }
    // SAFETY: the pitch and row span fit the buffer. The resulting Metal
    // texture retains the Metal-owned backing, including during submission.
    let texture = unsafe { buffer.new_texture(&metal, 0, pitch) }.ok()?;
    Some((buffer, ptr, texture))
}

impl Command {
    pub(crate) fn clear(record: RtvRecord, color: [f32; 4], rects: Vec<ClearRect>) -> Option<Self> {
        let words = record.target_words()?;
        if words[1] != 4 || words[2] != 0 || words[3] != 0 {
            return None;
        }
        let pixel = WMTPixelFormat(super::metal_map::map_pixel_format(words[0] as i32)? as u32);
        let texture = color_target(record.resource)?;
        if texture.pixel_format() != pixel {
            return None;
        }
        Some(Self::Clear(Clear {
            texture,
            pixel,
            color,
            rects,
        }))
    }

    pub(crate) fn copy(dst: This, src: This) -> Option<Self> {
        if dst == src {
            return None;
        }
        let (src, _) = crate::resource::native_present_texture(src)?;
        let dst = color_target(dst)?;
        if src.pixel_format() != dst.pixel_format()
            || src.width() != dst.width()
            || src.height() != dst.height()
        {
            return None;
        }
        Some(Self::Copy { src, dst })
    }

    fn encode(&self, backend: &NativeMetal, cb: &CommandBuffer) -> Result<()> {
        match self {
            Self::Clear(clear) => clear.encode(backend, cb),
            Self::Copy { src, dst } => {
                let mut blit = cb.blit_encoder()?;
                blit.copy_from_texture_to_texture(
                    src,
                    0,
                    0,
                    [0; 3],
                    [src.width(), src.height(), 1],
                    dst,
                    0,
                    0,
                    [0; 3],
                );
                blit.finish();
                Ok(())
            }
        }
    }
}

impl Clear {
    fn encode(&self, backend: &NativeMetal, cb: &CommandBuffer) -> Result<()> {
        if self.rects.is_empty() {
            let mut pass = RenderPass {
                width: self.texture.width() as u32,
                height: self.texture.height() as u32,
                samples: 1,
                ..Default::default()
            };
            pass.colors[0] = Some(PassColor {
                texture: &self.texture,
                level: 0,
                slice: 0,
                load: WMTLoadAction::WMTLoadActionClear,
                store: WMTStoreAction::WMTStoreActionStore,
                clear: victory_metal::clear_resolve::d3d_clear_color(
                    self.pixel,
                    self.color.map(f64::from),
                ),
            });
            return cb.render_pass_with(&pass, &[]);
        }
        let clears = backend
            .clears
            .get_or_init(|| ClearResolve::new(&backend.device))
            .as_ref()
            .map_err(Clone::clone)?;
        clears.clear_rects(
            cb,
            &ClearTarget {
                texture: &self.texture,
                pixel_format: self.pixel,
                level: 0,
                slice: 0,
                samples: 1,
            },
            &self.rects,
            ClearValue::Color(self.color),
        )
    }
}

pub(crate) fn submit(commands: &[Command]) {
    if victory_metal::stop::raised() {
        return;
    }
    let _pool = Pool::new();
    let result = (|| {
        let backend = backend().ok_or_else(|| Error("no native Metal queue".into()))?;
        let cb = backend.queue.command_buffer()?;
        for command in commands {
            command.encode(backend, &cb)?;
        }
        commit(&cb)
    })();
    if let Err(error) = result {
        victory_metal::stop::raise();
        tracing::error!(%error, "Metal safety stop: native submission failed");
    }
}

fn commit(cb: &CommandBuffer) -> Result<()> {
    let limit_ms = std::env::var("VICTORY_METAL_FUSE_MS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(1500);
    let limit = Duration::from_millis(limit_ms);
    let started = Instant::now();
    cb.commit();
    loop {
        match cb.status() {
            WMTCommandBufferStatus::WMTCommandBufferStatusCompleted => return Ok(()),
            WMTCommandBufferStatus::WMTCommandBufferStatusError => return cb.wait(),
            _ if started.elapsed() >= limit => {
                return Err(Error(
                    "native command buffer exceeded the GPU wait limit".into(),
                ));
            }
            _ => std::thread::sleep(Duration::from_millis(1)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires native Metal"]
    fn native_clear_preserves_pixels_outside_the_clear_rect() {
        let _pool = Pool::new();
        let backend = backend().expect("native Metal backend");
        let pixel = WMTPixelFormat::WMTPixelFormatRGBA8Unorm;
        let make_texture = || {
            backend
                .device
                .new_texture(&TextureDescriptor {
                    pixel_format: pixel,
                    width: 4,
                    height: 4,
                    usage: WMTTextureUsage(1 | 4),
                    type_: WMTTextureType::WMTTextureType2D,
                    options: WMTResourceOptions::WMTResourceStorageModePrivate,
                    ..Default::default()
                })
                .unwrap()
        };
        let texture = make_texture();
        let copied = make_texture();
        let commands = [
            Command::Clear(Clear {
                texture: texture.clone(),
                pixel,
                color: [1., 0., 0., 1.],
                rects: vec![],
            }),
            Command::Clear(Clear {
                texture: texture.clone(),
                pixel,
                color: [0., 1., 0., 1.],
                rects: vec![ClearRect {
                    left: 1,
                    top: 1,
                    right: 3,
                    bottom: 3,
                }],
            }),
            Command::Copy {
                src: texture.clone(),
                dst: copied.clone(),
            },
        ];
        submit(&commands);
        assert!(!victory_metal::stop::raised());
        let (readback, ptr) = backend.device.shared_buffer_mapped(&[0; 4 * 256]).unwrap();
        let cb = backend.queue.command_buffer().unwrap();
        let mut blit = cb.blit_encoder().unwrap();
        blit.copy_from_texture_to_buffer(
            &copied,
            0,
            0,
            [0, 0, 0],
            [4, 4, 1],
            &readback,
            0,
            256,
            1024,
        );
        blit.finish();
        commit(&cb).unwrap();
        // SAFETY: the completed blit wrote to this still-live shared buffer.
        let bytes = unsafe { std::slice::from_raw_parts(ptr, 4 * 256) };
        for y in 0..4 {
            for x in 0..4 {
                let at = y * 256 + x * 4;
                let green = (1..3).contains(&x) && (1..3).contains(&y);
                let expected = if green {
                    [0, 255, 0, 255]
                } else {
                    [255, 0, 0, 255]
                };
                assert_eq!(&bytes[at..at + 4], &expected, "pixel {x},{y}");
            }
        }
    }
}
