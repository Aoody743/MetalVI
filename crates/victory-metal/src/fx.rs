use crate::texture::{Texture, TextureDescriptor};
use crate::{CommandBuffer, Device, Error, Object, Result, sys};
use sys::{WMTPixelFormat, WMTResourceOptions, WMTTextureUsage};

const SDR_FORMAT: WMTPixelFormat = WMTPixelFormat::WMTPixelFormatBGRA8Unorm;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct SpatialSize {
    pub input: [u32; 2],
    pub output: [u32; 2],
}

impl SpatialSize {
    pub(crate) fn fit([sw, sh]: [u64; 2], [dw, dh]: [u64; 2]) -> Option<Self> {
        let [Ok(sw), Ok(sh), Ok(dw), Ok(dh)] = [sw, sh, dw, dh].map(u32::try_from) else {
            return None;
        };
        if sw == 0 || sh == 0 || dw <= sw || dh <= sh {
            return None;
        }
        let wide = u64::from(dw) * u64::from(sh);
        let tall = u64::from(dh) * u64::from(sw);
        let output = if wide <= tall {
            [dw, (wide / u64::from(sw)) as u32]
        } else {
            [(tall / u64::from(sh)) as u32, dh]
        };
        Some(Self {
            input: [sw, sh],
            output,
        })
    }
}

#[derive(Default)]
pub(crate) struct SpatialPresent {
    current: Option<(SpatialSize, Option<SpatialScaler>)>,
}

impl SpatialPresent {
    pub(crate) fn scaler(
        &mut self,
        device: &Device,
        size: SpatialSize,
    ) -> Option<&mut SpatialScaler> {
        if self.current.as_ref().map(|(current, _)| *current) != Some(size) {
            let scaler = match SpatialScaler::new(device, size) {
                Ok(scaler) => {
                    let [sw, sh] = size.input;
                    let [dw, dh] = size.output;
                    eprintln!("MetalFX spatial: {sw}x{sh} -> {dw}x{dh}");
                    Some(scaler)
                }
                Err(err) => {
                    eprintln!("MetalFX spatial unavailable, using present converter: {err}");
                    None
                }
            };
            self.current = Some((size, scaler));
        }
        self.current
            .as_mut()
            .and_then(|(_, scaler)| scaler.as_mut())
    }

    #[cfg(test)]
    pub(crate) fn active_size(&self) -> Option<SpatialSize> {
        self.current
            .as_ref()
            .and_then(|(size, scaler)| scaler.as_ref().map(|_| *size))
    }
}

pub(crate) struct SpatialScaler {
    scaler: Object,
    pub input: Texture,
    pub output: Texture,
}

impl SpatialScaler {
    fn new(device: &Device, size: SpatialSize) -> Result<Self> {
        if [
            b"MTLDevice_newSpatialScaler\0".as_slice(),
            b"MTLDevice_supportsFXSpatialScaler\0".as_slice(),
            b"MTLCommandBuffer_encodeSpatialScale\0".as_slice(),
        ]
        .iter()
        .any(|name| sys::symbol(name).is_null())
        {
            return Err(Error(
                "victorymetal does not export the spatial scaler".into(),
            ));
        }
        // SAFETY: the export is present and the device is live.
        if !unsafe { sys::MTLDevice_supportsFXSpatialScaler(device.handle()) } {
            return Err(Error(
                "the Metal device does not support spatial scaling".into(),
            ));
        }
        let info = sys::WMTFXSpatialScalerInfo {
            color_format: SDR_FORMAT,
            output_format: SDR_FORMAT,
            input_width: size.input[0],
            input_height: size.input[1],
            output_width: size.output[0],
            output_height: size.output[1],
        };
        // SAFETY: the export is present, the device is live, and info describes an
        // aspect-fit enlargement with matching, perceptually encoded SDR formats.
        let scaler =
            Object::adopt(unsafe { sys::MTLDevice_newSpatialScaler(device.handle(), &info) })
                .ok_or_else(|| {
                    Error(format!(
                        "could not create a MetalFX spatial scaler for {size:?}"
                    ))
                })?;
        let scratch = |[width, height]: [u32; 2], usage| {
            device.new_texture(&TextureDescriptor {
                pixel_format: SDR_FORMAT,
                width,
                height,
                usage,
                options: WMTResourceOptions::WMTResourceStorageModePrivate,
                ..Default::default()
            })
        };
        let read_and_render = WMTTextureUsage::WMTTextureUsageShaderRead.0
            | WMTTextureUsage::WMTTextureUsageRenderTarget.0;
        Ok(Self {
            scaler,
            input: scratch(size.input, WMTTextureUsage(read_and_render))?,
            output: scratch(
                size.output,
                WMTTextureUsage(read_and_render | WMTTextureUsage::WMTTextureUsageShaderWrite.0),
            )?,
        })
    }

    pub(crate) fn encode(&mut self, cb: &CommandBuffer) {
        // SAFETY: the export is present and all objects are live on the same
        // device. The scratch textures match the descriptor and track hazards.
        unsafe {
            sys::MTLCommandBuffer_encodeSpatialScale(
                cb.handle(),
                self.scaler.handle(),
                self.input.handle(),
                self.output.handle(),
                0,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spatial_size_enlarges_the_scene_without_bars() {
        for (input, drawable, output) in [
            ([1280, 720], [1920, 1080], [1920, 1080]),
            ([1280, 720], [2560, 1600], [2560, 1440]),
            ([1600, 900], [3200, 1440], [2560, 1440]),
        ] {
            let size = SpatialSize::fit(input, drawable).unwrap();
            assert_eq!(size.input.map(u64::from), input);
            assert_eq!(size.output.map(u64::from), output);
        }
        assert!(SpatialSize::fit([1920, 1080], [1920, 1080]).is_none());
        assert!(SpatialSize::fit([1920, 1080], [2560, 720]).is_none());
        assert!(SpatialSize::fit([0, 720], [2560, 1440]).is_none());
    }
}
