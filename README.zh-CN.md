<p align="center"><img src="docs/images/metalvi-icon.svg" alt="MetalVI" width="420"></p>

<h1 align="center">MetalVI</h1>

<p align="center">
<b>开源研究项目：在 Apple Silicon Mac 上运行 GTA VI（Grand Theft Auto VI）的 Xbox Series 版本。自带原生 Metal 渲染器，统一内存零拷贝，不使用 D3DMetal。</b><br>
M1 · M2 · M3 · M4 · M5 &nbsp;|&nbsp; macOS 15+ &nbsp;|&nbsp; Rust · Metal · Metal Shader Converter · Rosetta 2
</p>

<p align="center">
<img alt="Status: in active development" src="https://img.shields.io/badge/status-in%20active%20development-orange">
<img alt="Not playable yet" src="https://img.shields.io/badge/playable-not%20yet-red">
<img alt="Apple Silicon" src="https://img.shields.io/badge/Apple%20Silicon-M1%2B-555555">
<img alt="Metal backend" src="https://img.shields.io/badge/GPU-native%20Metal-blue">
<img alt="License GPL-3.0-or-later" src="https://img.shields.io/badge/license-GPL--3.0--or--later-lightgrey">
</p>

<p align="center"><a href="README.md">English</a> · <b>简体中文</b></p>

> **请自备游戏。** MetalVI 不包含、以后也不会包含任何游戏文件、资源、密钥或专有 DLL。它只能配合**你合法拥有、并由你自己 dump 出来**的游戏使用。本项目不下载、不解密、不解包任何内容，也不含任何绕过 DRM 的手段。见[法律声明](#法律声明)。

---

## 现在的状态

游戏能启动、进菜单、加载进 3D 世界，并播放开场过场。街道、人物、车辆都能画出来，也有光照。**还不能玩**：在 M1 Max 上（Series X 配置），3D 大约 **0.8–1.8 fps**，每帧 550–880 ms。

画面上还有这些问题：
- 少数镜头里，有些人物的头部整个没画出来；
- 一名警察的脸上有花斑（贴图副本过期）；
- 光追还关着，所以没有太阳阴影，夜景近处偏暗。

时间花在哪：GPU 自己的工作每帧约 260–430 ms，其余大部分是在约 1,500 个小命令缓冲之间空等。重做这一部分（执行层）就是现在在做的事。

作为参照，和我们同一型号的机器（M1 Max，24 核 GPU，64 GB）上，目前公开报告的最好结果是约 6–7 fps，而且光追开着。那是不用 Wine 的私有原生移植 Maré。这是本项目追赶的目标。

> ⚠️ **安全提示：** 实验性的 Metal 路径曾经让整台 Mac 卡死：GPU 工作一跑好几秒，有一次直接内核 panic。现在每局游戏都经过监督脚本运行，带 GPU 时间熔断、间接参数钳位、循环预算、GPU 停止字和卡死检测，最近的运行没有再卡死过机器。即便如此，**请不要在存着重要工作的 Mac 上跑完整游戏。**

## 工作原理

游戏的 x86-64 代码由 **Rosetta 2** 运行，目前 Windows 环境由 **Wine** 提供。MetalVI 自己实现主机的系统库，重编译主机 GPU 的 RDNA2 着色器，用自己的渲染器直接输出到 **Metal**，不经过 Apple 的 D3DMetal。

游戏内存**不经过拷贝**直接交给 GPU（`newBufferWithBytesNoCopy` + `MTLResidencySet`）：Mac 和主机一样是统一内存。

```mermaid
flowchart LR
    G["游戏<br/>（你的副本）"] --> R["Rosetta 2 + Wine<br/>加载器 · 主机系统库"]
    R --> L["命令列表<br/>victory-gpu"]
    S["着色器<br/>RDNA2 → DXIL → MSC"] --> L
    L --> X["执行层<br/>顺序 · 等待 · 提交"]
    X --> M["Metal"]
    MEM[("游戏内存")] == "零拷贝" ==> M
```

| 部分 | 状态 |
| --- | --- |
| 加载器、主机系统库、Rosetta 修复（掩码存储竞争） | ✅ |
| 着色器重编译 | ✅ 语料里 25,758 个程序全部能翻译 |
| 游戏内存零拷贝 | ✅ |
| 为 Metal 准备绘制和计算（不再依赖旧的 D3D12 路径） | ✅ |
| 执行层（顺序、等待、怎么切命令缓冲） | 🚧 正在重做 |
| 画面正确性 | 🚧 个别镜头缺头、贴图过期、光追关着 |
| 光追 | ⏳ 关着；结构构建现在会死锁 |
| 安全设施（熔断、钳位、循环预算、停止字、卡死检测） | ✅ |
| 每局游戏的自动人脸检查 | ✅ |
| 可玩 | ❌ |

**架构往哪走。** Wine 只是过渡。在同一台 Mac 上，Wine 加 Rosetta 每帧要占约 75 ms 的 CPU，原生宿主只要约 33 ms（Maré）。目标形态是：
- 游戏代码在**我们自己的 macOS 进程**里由 Rosetta 运行，Windows 和主机 API 直接用原生代码实现；
- 我们的着色器翻译、渲染器和执行层放进一个**独立的 arm64 原生 GPU 进程**：它们不再被 Rosetta 模拟，GPU 出问题也不会拖垮游戏。

原生宿主的打底工作已经开始，基于 [Native-Victory-macOS](https://github.com/LakshanSivakumar/Native-Victory-macOS) 开源的宿主层，并带上我们自己对 Rosetta 掩码存储竞争的修复，这是那个项目没有的。

## 计划

按阶段排列，每个阶段写清楚做完以后能得到什么。

1. **重做执行层**（正在做）
   - 等待条件没满足的 GPU 工作，一律不提前执行。
   - 游戏的每条队列各自排队，一条在等不会卡住别的。
   - 提交时不再卡住游戏线程。
   - 永远等不到的等待，报告原因并停下，而不是硬放行。
   - 由 GPU 写的值，直接在 GPU 上等。
   - 只在 CPU 必须看到结果的地方才切命令缓冲：每帧从约 1,500 个降到 150 个以下。

   *做完以后*：帧时间降到只剩 GPU 本身的工作（约 2.5–4 fps）；顺序被打乱导致的随机错画和卡死从根上消失。

2. **修画面**
   - 查出缺头是在哪一步被丢掉的。
   - 移植其他项目已经验证过的修复：黑脸、阳光缺失、半波掩码判断、头发 pass 跑到循环上限。
   - 记录每张贴图最后由谁写入，用到时按需刷新过期的副本。

   *做完以后*：人物完整，脸正常，阳光回来。

3. **光追**
   - 执行层不会再因它死锁以后，打开结构构建并实测。
   - 视数据决定是否把游戏的 BVH 构建库换成原生实现：它接收的是标准的几何描述，可以替换。
   - 修间接光、太阳阴影和天空光。

   *做完以后*：间接光、阴影、反射都回来，夜景有光照。

4. **原生宿主（去掉 Wine）**
   - 原生平台层和加载器，带上我们的 Rosetta 修复。
   - Metal 绑定库编成原生版本。
   - victory-gpu 去掉对 D3D12 的依赖。
   - 游戏内存改用 macOS 原生方式映射。
   - 窗口、输入、音频。

   *做完以后*：不再需要 Wine，CPU 每帧从约 75 ms 降到 33–50 ms。

5. **GPU 性能和画质配置**
   - 按开销排出最贵的着色器并优化；去掉边界检查的开销。
   - 选画质配置：Series X、Series S，或者降低内部分辨率再用 MetalFX 放大。

   *做完以后*：至少达到这台机器上已知的最好结果（6–7 fps）。

6. **彻底原生**
   - 渲染器放进独立的 arm64 进程。
   - 着色器直接编译成 Metal 的格式，不经过 Apple 的转换器。
   - 之后再考虑把游戏代码做成 arm64。
   - 在 M3 及更新的机器上使用硬件光追。

工作方式：
- 所有改动直接进默认代码路径，验证通过后删掉旧路径，不再新增可开可关的开关。
- 每局游戏都会自动和已知正确的截图比对原尺寸人脸。
- 游戏运行次数少、有上限（每局不超过 300 s），并且全程有监督。

## 在 macOS 上构建和运行

### 准备
- Apple Silicon Mac，macOS 15 或更新，已装 Rosetta 2。
- 带 `macdrv_functions` 的 macOS 版 Wine（GameHub/gamesir-labs 的 Wine-Proton 可以）。用 GameHub 的话：装好 App，在里面随便启动一次任意 Windows 程序或游戏，它就会把 Wine-Proton 下载到 `~/Library/Application Support/com.gamemac.www/wine-engine/`，`scripts/run-mac.sh` 会在那里找到它。GameHub 的 Wine 不带开发头文件，`scripts/macos/wine-headers.sh` 会从 WineHQ 的源码发布里取对应版本，给 `build.sh` 用。
- **Apple 的 Metal Shader Converter**，从 Apple 开发者网站安装（提供 `/usr/local/lib/libmetalirconverter.dylib`）。MetalVI 不分发它，`native/victorymetal/build.sh` 链接的是你自己安装的那一份。
- 你自己 dump 的游戏，外加约 30 GB 空闲空间给缓存。

```bash
brew install zig llvm@21 lld@21
rustup target add x86_64-pc-windows-gnullvm
cargo install cargo-zigbuild
```

### 构建
```bash
export PATH="/opt/homebrew/opt/llvm@21/bin:/opt/homebrew/opt/lld@21/bin:$PATH"
cargo zigbuild --release -p victory --target x86_64-pc-windows-gnullvm --locked
# Metal unixlib，装进你的 Wine（WINE_ROOT=/path/to/wine）。
# 如果这个 Wine 没有头文件（GameHub 的就没有），先取一次：
scripts/macos/wine-headers.sh
native/victorymetal/build.sh --install
```

### 配置（放在仓库外面）
在仓库之外建一个运行目录，比如 `~/metalvi-runtime`，放一个 `victory.toml`：
```toml
[paths]
game_dir = 'Z:\Users\<you>\path\to\your\game_dump'
cache_dir = 'Z:\Users\<you>\metalvi-runtime\cache'
data_dir = 'Z:\Users\<you>\metalvi-runtime\data'
test_titles = []
```

### 先预热着色器，再启动
```bash
cd ~/metalvi-runtime
/path/to/MetalVI/scripts/run-mac.sh /path/to/MetalVI/target/x86_64-pc-windows-gnullvm/release/victory.exe \
  warm --metal 'Z:\Users\<you>\path\to\your\game_dump' 2>&1 | tee warm.log
VICTORY_NO_HANG_WATCHDOG=1 \
/path/to/MetalVI/scripts/run-mac.sh /path/to/MetalVI/target/x86_64-pc-windows-gnullvm/release/victory.exe \
  run --execute --console series-x 'Z:\Users\<you>\path\to\your\game_dump\title.exe' 2>&1 | tee run.log
```
一定要用 `2>&1 | tee`：在 Wine 下用 `>` 重定向会丢掉控制台输出。更新代码以后要重新预热：着色器翻译器一改，着色器缓存就全部失效，冷缓存会导致长时间黑屏。

### 几个常用变量
| 变量 | 作用 |
| --- | --- |
| `VICTORY_METAL=0` | 走旧的 D3D12 路径，不用原生 Metal 渲染器 |
| `VICTORY_METAL_FUSE_MS=<毫秒>` | 单个命令缓冲超过这个时间就停止提交（安全） |
| `VICTORY_METAL_ARCHIVE=<目录>` | 从 Metal 二进制归档里读取已编译的管线 |
| `VICTORY_DISPLAY_MODE=1920x1080` | 输出分辨率 |
| `VICTORY_AUDIO_VOLUME=0` | 只把游戏静音 |
| `VICTORY_NO_HANG_WATCHDOG=1` | 关掉游戏自带的卡死看门狗 |
| `VICTORY_PATCH_MASKED=none` | 不修补掩码存储（在 Rosetta 下不建议） |

全部变量按诊断、安全、配置、行为四类列在 [docs/switches.md](docs/switches.md)。某条代码路径成为唯一路径以后，对应的行为开关就会删掉。

### 键盘操作
| 按键 | 作用 |
| :--- | :--- |
| `Enter` / `Space` | 确认（A） |
| `Backspace` | 返回（B） |
| `W` `A` `S` `D` | 左摇杆 |
| `I` `J` `K` `L` | 右摇杆（视角） |
| 方向键 | 十字键 |
| `Q` / `E` | LB / RB |
| `左 Shift` / `右 Shift` | LT / RT |
| `Esc` | 菜单 |

## 常见问题

**现在能在 Mac 上玩 GTA VI 了吗？**
不能。能加载世界、播放开场，但画面还不对，3D 只有约 1 fps。

**这是模拟器吗？**
我们没有自己的 CPU 模拟器。游戏的 x86-64 代码由 Rosetta 2 运行。MetalVI 实现主机的系统库（高层模拟），重编译主机 GPU 的着色器，并通过 Metal 渲染。

**和其他 Mac 移植有什么不同？**
- 走 Wine + D3DMetal 4.0 的项目（Halfwave 等）目前更领先：在 M1 Max 上约 2–3 fps，开场有光照、能操作。但它们依赖 Apple 闭源的 D3DMetal，离不开 Wine 和 Rosetta，D3DMetal 的 bug 外部也修不了。
- 原生移植（Maré、Leonida Native 等）完全不用 Wine，其中最好的那个是这台机器上最快的。
- MetalVI 有自己的渲染器、执行层和零拷贝内存，正在转向原生宿主。各项目的进展可以在 [MetalWatch VI](https://metalwatch-vi.github.io/) 上看到。

**为什么用 Series X 配置？**
Series S 和 Series X 差别很多（显示平面、FSR 放大、渲染目标尺寸），两个都支持会让调试量翻倍，所以目前只用一个配置。为了速度改用哪个配置，或者降低内部分辨率加 MetalFX，等执行层重做完以后再定。

**为什么这里没有截图？**
截图来自游戏本身，仓库的[资产政策](docs/asset-policy.md)规定不放任何来自游戏的东西。Rockstar 关于其素材发布的政策，也把宣传移植的画面列在会被下架的范围内；一旦本仓库被下架，所有内容都会受影响。所以现在的状态只用文字描述。

**游戏文件从哪里来？**
来自你自己拥有、自己 dump 的副本。我们不能帮忙获取游戏文件，分享或链接游戏文件的 issue 和 PR 会被关闭。

## 参与贡献

欢迎人和 **AI 编程代理**参与。工作被拆成可以客观验证的小任务（带测试的纯函数、GPU 与 CPU 逐字节对比、原生 Metal 探针、帧包回放），不需要游戏就能验证。
- 不要提交任何来自游戏的东西，包括截图。`cargo xtask policy` 和 pre-commit 钩子会检查（见 `docs/asset-policy.md`）。
- 直接改默认行为，不要新增可选开关。
- 在 PR 里写明你是怎么验证的（命令和输出）。
- 不用游戏的 GPU 测试（需要在装了 victorymetal 的 Mac 上）：`scripts/macos/build-fixtures.sh` 从 `tests/fixtures/shaders` 构建测试着色器（只需一次），`scripts/macos/gpu-tests.sh --ignored` 让每个 Metal 测试各自在独立进程里运行。

## 法律声明

- MetalVI 是独立的研究和互操作项目，**与** Rockstar Games、Take-Two Interactive、Microsoft、Apple **没有任何关联，也未获其认可或赞助**。*Grand Theft Auto*、*Xbox*、*Metal* 是各自所有者的商标，这里只用来说明兼容对象。
- 仓库里只有开源许可下的原创源代码，没有游戏二进制、资源、密钥、SDK 头文件或专有 DLL。Apple 的 Metal Shader Converter 由每位用户按 Apple 的条款自行从 Apple 获取，不包含在本仓库中。
- 只能用于你合法拥有的软件。我们不支持盗版或绕过 DRM。

## 致谢和许可

MetalVI 采用 **GPL-3.0-or-later**（见 [LICENSE](LICENSE)）。`native/victorymetal` 采用 **LGPL-2.1-or-later**（来自 dxmt 和 Wine，见 `native/victorymetal/NOTICE.md`）。

本项目建立在以下工作之上：
- **[Marvisak/VIctory](https://github.com/Marvisak/VIctory)**：最初的加载器、HLE 运行时、D3D12 翻译器和 RDNA2 着色器重编译器。
- **[3Shain/dxmt](https://github.com/3Shain/dxmt)**：`victorymetal` 所基于的 `winemetal` 层。
- **[pragyaangaur/VIctory-macOS](https://github.com/pragyaangaur/VIctory-macOS)**：掩码存储补丁、卡死看门狗补丁，以及 Wine 元数据和重映射修复（GPL-3.0）。
- **[LakshanSivakumar/Native-Victory-macOS](https://github.com/LakshanSivakumar/Native-Victory-macOS)**：我们正在采用的原生 macOS 宿主（GPL-3.0）。
- **[fxceless/victory-fork](https://github.com/fxceless/victory-fork)**、**[JoshuuDev/victory-amd](https://github.com/JoshuuDev/victory-amd)**、**[Zettrox/ztrx](https://github.com/Zettrox/ztrx)**：着色器、描述符、贴图、DirectStorage 和管线方面的工作。
- **halfwave50**、**64bitMango**、**Ahmet-Dedeler** 以及其他 Mac 分支：我们拿它们公开的测量结果做对比，也移植它们的修复。
- 本仓库的贡献者，包括 RawCannedSushi（卡死检测阶段发布）。
- 设计参考（只借鉴思路）：xcl、TomBox、five-star-recomp、KosmicKrisp、MoltenVK、Mullion、Mesa RADV。

开发中使用了 AI 辅助：Claude Code（Claude Opus 5.5、Claude Sonnet 5.5）负责规划和大部分移植工作；Codex（GPT-6.2 Sol）参与开发；Antigravity（Gemini 4 Neon、Gemini 4 Hydrogen）负责最初的搭建；Deepseek V4.1 Flash 负责调研和日常事务。

README 的旧版本：[2026-11-29](docs/archive/README-2026-11-29.zh-CN.md) · [2026-11-27](docs/archive/README-2026-11-27.zh-CN.md)。

---

<sub>关键词：GTA 6 Mac、GTA VI macOS、Grand Theft Auto VI Apple Silicon、M1 M2 M3 M4 M5、Metal 后端、Metal Shader Converter、Xbox Series X|S 兼容层、RDNA2 着色器重编译、Rosetta 2、统一内存零拷贝、原生 macOS 宿主、开源。</sub>
