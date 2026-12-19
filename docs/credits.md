# Credits and licences

[English README](../README.md) · [简体中文 README](../README.zh-CN.md)

MetalVI is **GPL-3.0-or-later** ([LICENSE](../LICENSE)). The code taken from dxmt and Wine for `native/victorymetal` remains **LGPL-2.1-or-later**; see the [component notice](../native/victorymetal/NOTICE.md) and [licence text](../native/victorymetal/LICENSE.dxmt). This page supplements the notices in source files and commit history; it does not relicense any upstream work.

## Inherited and imported work

| Source | Contribution |
| --- | --- |
| [Marvisak/VIctory](https://github.com/Marvisak/VIctory) | Original loader, console HLE, graphics runtime and RDNA2 shader recompiler. |
| [fxceless/victory-fork](https://github.com/fxceless/victory-fork) | The VIctory fork MetalVI branched from. |
| [3Shain/dxmt](https://github.com/3Shain/dxmt), [Wine](https://gitlab.winehq.org/wine/wine) | The `winemetal` layer and Wine 11.0 unixlib glue; see the [bridge notice](../native/victorymetal/NOTICE.md) for the exact sources. |
| [pragyaangaur/VIctory-macOS](https://github.com/pragyaangaur/VIctory-macOS) | Masked-store, hang-watchdog, Wine metadata and remap fixes. |
| `LakshanSivakumar/Native-Victory-macOS` | Historical source of the platform and native loader code; see MetalVI's [import record](https://github.com/Aoody743/MetalVI/commit/a7c87898ea2e2c1851c98430e0f1d356c1669380). |

Thanks to [MetalVI contributors](https://github.com/Aoody743/MetalVI/graphs/contributors), including RawCannedSushi (hang-watch phase publication) and Apokalypser (shader fixes and test isolation).

## Evaluated porting sources

These repositories were evaluated for specific work. Listing one does not mean its code has shipped in MetalVI or that every file in it is cleared for reuse.

| Repository | Work evaluated |
| --- | --- |
| [BareMetalVI/BareMetalVI](https://github.com/BareMetalVI/BareMetalVI) | Native host, loader, platform libraries, shader and rendering fixes, arm64 recompilation. |
| [Deya012/gta6-native-macos-metal-rust](https://github.com/Deya012/gta6-native-macos-metal-rust) | Formerly `gta6-macos-metal`; shader translation speed, pipeline archives, 720p boot and memory budgets. |
| [shitisix/native-victory-macos](https://github.com/shitisix/native-victory-macos) | GFX10 interpreter, arm64 work and descriptor handling. |
| [pragyaangaur/VIctory-macOS](https://github.com/pragyaangaur/VIctory-macOS) | MetalFX and additional resource-state and descriptor fixes. |
| [Ahmet-Dedeler/VIctory](https://github.com/Ahmet-Dedeler/VIctory) | CPU BVH rehydration, indirect lighting and hang diagnostics on `mac-newbase`. |
| [starsix55/rustory-vi](https://github.com/starsix55/rustory-vi) | Lock contention, pipeline archives and low-memory residency. |
| [halfwave50/VIctory-macOS-halfwave50](https://github.com/halfwave50/VIctory-macOS-halfwave50) | Synchronization, memory measurements and comparative runs. |
| [cloverfield11/MetVL](https://github.com/cloverfield11/MetVL) | Native input and thread wakeups. |
| [ProjectLeonida/Mandy-MacOS](https://github.com/ProjectLeonida/Mandy-MacOS) | Native host and GFX10-to-SPIR-V-to-Metal shader path. |
| [AeroUp/scarlettmac-native](https://github.com/AeroUp/scarlettmac-native) | Only `native-runtime/` and `runtime-preview/` were evaluated for reuse under their own GPLv3 notices. The root `patches/` is not a porting source. |
| [Mesa RADV](https://gitlab.freedesktop.org/mesa/mesa/-/tree/main/src/amd/vulkan/bvh) | The MIT-licensed BVH sources in `src/amd/vulkan/bvh/`, not a licence claim about the rest of Mesa. |
| [EleshVaishnav/VIne](https://github.com/EleshVaishnav/VIne) | Wine launch behaviour: keep the display awake, and hold an App Nap activity while Metal work runs. No VIne source was copied. |
| [sahib453/WinMac](https://github.com/sahib453/WinMac) | `caffeinate` around Metal launches, and the Apple7/8 rule that `RG32Uint` plus `ShaderAtomic` aborts texture creation. No WinMac source was copied. |
| [fugegate/troy](https://github.com/fugegate/troy) | M1 findings on compute-barrier cost, register spill, and Wine `msync` lost wakeups. Read as research; `WINEMSYNC` is left to the Wine build. |
| [Florida Driving Sim](https://codeberg.org/RobinWithoutBatman/florida-driving-sim) | Present-path note that non-finite texels can black out an upscaler. The sanitizer in `convert.metal` is MetalVI's own. |

Check the licence on the **exact revision and files** before porting. Preserve the original notices and authorship, and record the source repository and commit. A comparison, idea or benchmark is not permission to copy code.

## Research and comparisons

[MetalWatch VI](https://metalwatch-vi.github.io/) tracks public and private projects. In addition to the sources above, we credit the following projects from the comparison and research notes:

| Area | Projects |
| --- | --- |
| Related VIctory work | [JoshuuDev/victory-amd](https://github.com/JoshuuDev/victory-amd) and the historical `Zettrox/ztrx`, credited in earlier documentation for work on shaders, descriptors, textures, storage and pipelines. |
| Mac compatibility and tuning | [64bitmango/VIctory-macOS](https://github.com/64bitmango/VIctory-macOS), [Solarthis/victory-macos-m5](https://github.com/Solarthis/victory-macos-m5), [fabriziodee/3r1-Graphics-macOS](https://github.com/fabriziodee/3r1-Graphics-macOS), [aykhanium/MacBox](https://github.com/aykhanium/MacBox), [AeroUp/victory-mac](https://github.com/AeroUp/victory-mac). |
| Other compatibility layers | [MacosPorters/betterxen](https://github.com/MacosPorters/betterxen), [ranveersoni98/Xenora](https://github.com/ranveersoni98/Xenora), [daeken/XSXEmu](https://github.com/daeken/XSXEmu), and the historical `Belobug/VIctory-Belobug-AMD`. |
| Reference only | [fabriziodee/3r1-Native-Metal](https://github.com/fabriziodee/3r1-Native-Metal), [paveledits/ScarlettMac](https://github.com/paveledits/ScarlettMac), [utkarshxdev/xcl-mac](https://github.com/utkarshxdev/xcl-mac), [PigBun-AI/PigBun-Victory-Macos](https://github.com/PigBun-AI/PigBun-Victory-Macos), and public reports for Maré, Leonida Native, BareMetal (prex-xo), Mangrove and florida_boot. These are not code sources. |
| Design reading | [xcl](https://github.com/xcl-dev/xcl), [TomBox](https://github.com/drycheetah84/TomBox), [five-star-recomp](https://github.com/ThatRecompDev/five-star-recomp), [KosmicKrisp](https://docs.mesa3d.org/drivers/kosmickrisp.html), [MoltenVK](https://github.com/KhronosGroup/MoltenVK), [Mullion](https://github.com/dttdrv/mullion) and Mesa RADV. |

### External build and runtime tools

[Apple Metal Shader Converter](https://developer.apple.com/metal/shader-converter/) is separately installed under Apple's terms and is not redistributed. The Wine build requires a compatible Wine distribution, such as [GameHub's Wine-Proton](https://github.com/gamesir-labs/wine). Rust dependencies are tracked in [Cargo.lock](../Cargo.lock) and have their own licences.
