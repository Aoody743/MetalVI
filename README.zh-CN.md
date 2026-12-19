<p align="center"><img src="docs/images/metalvi-icon.svg" alt="MetalVI" width="420"></p>

<h1 align="center">MetalVI</h1>

<p align="center">
<b>开源研究项目：在 Apple Silicon Mac 上运行 GTA VI（Grand Theft Auto VI）的 Xbox Series 版本。游戏对 GPU 使用 D3D12.X；MetalVI 把它直接翻译成自己的 Metal 渲染器，统一内存零拷贝。</b><br>
M1 · M2 · M3 · M4 · M5 &nbsp;|&nbsp; macOS 15+ &nbsp;|&nbsp; Rust · Metal · Metal Shader Converter · Rosetta 2
</p>

<p align="center">
<img alt="Status: in active development" src="https://img.shields.io/badge/status-in%20active%20development-orange">
<img alt="Not playable yet" src="https://img.shields.io/badge/playable-not%20yet-red">
<img alt="Apple Silicon" src="https://img.shields.io/badge/Apple%20Silicon-M1%2B-555555">
<img alt="Metal backend" src="https://img.shields.io/badge/GPU-D3D12.X%20%E2%86%92%20Metal-blue">
<img alt="Next: pure arm64" src="https://img.shields.io/badge/next-pure%20arm64-6e6e6e">
<img alt="Later: iPad and iPhone" src="https://img.shields.io/badge/later-iPad%20%C2%B7%20iPhone-6e6e6e">
<img alt="License GPL-3.0-or-later" src="https://img.shields.io/badge/license-GPL--3.0--or--later-lightgrey">
</p>

<p align="center"><a href="README.md">English</a> · <b>简体中文</b></p>

<table align="center">
<tr>
<td align="center" width="33%"><b>直连 Metal</b><br>主机说的是 D3D12.X，由我们自己的后端翻译。Apple 的 D3DMetal 不在这条路上。</td>
<td align="center" width="33%"><b>同一块内存</b><br>Mac 和主机都是统一内存。游戏的字节不经拷贝，直接交给 GPU。</td>
<td align="center" width="33%"><b>再往后</b><br>先是原生 Mac，然后是纯 arm64，再然后是同一套 Metal 渲染器跑上 iPad，更后面是 iPhone。</td>
</tr>
</table>

> **请自备游戏。** MetalVI 不包含、以后也不会包含任何游戏文件、资源、密钥或专有 DLL。它只能配合**你合法拥有、并由你自己 dump 出来**的游戏使用。本项目不下载、不解密、不解包任何内容，也不含任何绕过 DRM 的手段。见[法律声明](#法律声明)。

---

## 现在的状态

游戏能启动、进菜单、加载进 3D 世界，并播放开场过场。街道、人物、车辆都能画出来，也有光照。**还不能玩**：在 M1 Max 上（今天能启动的是 Series X 配置），3D 大约 **0.8–1.8 fps**，每帧 550–880 ms。

画面上还有这些问题：
- 少数镜头里，有些人物的头部整个没画出来；
- 一名警察的脸上有花斑（贴图副本过期）；
- 光追还关着，所以没有太阳阴影，夜景近处偏暗。

时间花在哪：GPU 自己的工作每帧约 260–430 ms，其余大部分是在约 1,500 个小命令缓冲之间空等。收口这一层是现在在做的事。收口之后，不再深调 Wine 里的时间线，而是带着**同一个渲染器**离开 Wine。

这台机器（M1 Max，24 核 GPU，64 GB）上的目标：**5–7 fps**，开着真实间接光和阴影，没有 Wine，16 GB 和 32 GB 的 Mac 也不会因显存被杀掉。同型号上公开报告的最好结果约 6–7 fps，而且光追开着，那是不用 Wine 的私有原生移植 Maré。这是要追的速度，不是现在的速度。

> ⚠️ **安全提示：** 实验性的 Metal 路径曾经让整台 Mac 卡死：GPU 工作一跑好几秒，有一次直接内核 panic。现在每局游戏都经过监督脚本运行，带 GPU 时间熔断、间接参数钳位、循环预算、GPU 停止字和卡死检测，最近的运行没有再卡死过机器。即便如此，**请不要在存着重要工作的 Mac 上跑完整游戏。**

## 项目沿革

| 时间 | 发生了什么 |
| --- | --- |
| 2026 年 11 月 24–25 日 | 第一版把 VIctory 搬进 Wine，CPU 走 Rosetta 2，图形走 Apple 的 D3DMetal。早期 3D 每帧约九秒：PC 图形路径还在反复复制主机和 Mac 本可与 GPU 共享的内存。 |
| 11 月 25–27 日 | 第一版 Metal 后端把游戏内存直接交给 GPU，但仍依赖 PC D3D12 准备绘制，所以描述符镜像、影子拷贝和提交停顿都还在。 |
| 11 月 27–29 日 | 长 GPU 批次让机器卡死后，先补安全机制，再把能独立测试的执行层和 Metal 绘制准备路径设为默认。绘制不再经过旧的 PC D3D12 宿主。 |
| 11 月 30 日至 12 月 1 日 | 开始收口队列排序、GPU 调度耗时和画面回归。下一步保留这套渲染器，拆掉让进程还留在 Wine 里的 Windows/D3D12 脚手架。 |

## 工作原理

Xbox Series 版对 GPU 说的是 **D3D12.X**。MetalVI 自己实现主机的系统库，重编译主机 GPU 的 RDNA2 着色器，再用自己的后端把这些 D3D12.X 调用变成 **Metal**（`victory-gpu` 的 Metal 后端、`victory-metal`、`native/victorymetal`）。这条路上没有 Apple 的 D3DMetal，也没有先译成 PC 版 D3D12。

游戏的 x86-64 代码由 **Rosetta 2** 运行。外面的进程目前仍是 **Wine**，原因只有一个：`victory-gpu` 里还留着一套 Windows/D3D12 宿主脚手架（`HostPipeline`、`HostList`，以及旁边的 Windows 专用代码），同一个 crate 才能在这个进程里编出来。脚手架不是渲染器。拆掉它、留下 Metal 后端，就是原生宿主要做的事。

游戏内存**不经过拷贝**直接交给 GPU（`newBufferWithBytesNoCopy` + `MTLResidencySet`）：Mac 和主机一样是统一内存。

```mermaid
flowchart LR
    G["游戏<br/>（你的副本）"] --> R["Rosetta 2<br/>今天：跑在 Wine 进程里"]
    R --> H["主机系统库<br/>victory-hle"]
    H --> L["D3D12.X 命令列表<br/>victory-gpu"]
    S["着色器<br/>RDNA2 → DXIL → MSC"] --> L
    L --> M["Metal<br/>victory-metal"]
    MEM[("游戏内存")] == "零拷贝" ==> M
```

| | 现在 | 已定目标 |
| --- | --- | --- |
| 图形 | D3D12.X，由我们自己的 Metal 后端翻译 | 同一个后端，拆掉 Windows/D3D12 脚手架 |
| 进程 | Wine + Rosetta | macOS 进程，没有 Wine。游戏代码改 arm64 要等它至少一样快、一样稳 |
| 实际在跑的配置 | **Series X**，因为只有它能启动 | **Series S，720p/900p，MetalFX**。Series S 能稳定进 3D、MetalFX 接进上屏之后，才改默认。Series X 留作对照 |
| 速度 | 0.8–1.8 fps，画面还不对 | M1 Max 上 5–7 fps，真实间接光，16/32 GB 的机器不被杀掉 |

| 部分 | 状态 |
| --- | --- |
| 加载器、主机系统库、Rosetta 修复（掩码存储竞争） | ✅ |
| 着色器重编译 | ✅ 语料里 25,758 个程序全部能翻译 |
| 游戏内存零拷贝 | ✅ |
| D3D12.X → Metal，我们自己的后端 | ✅ 这就是渲染器 |
| `victory-gpu` 里的 Windows/D3D12 脚手架 | 🚧 进程还在 Wine 里，就是因为它 |
| 执行层（顺序、等待、怎么切命令缓冲） | 🚧 正在收口 |
| 画面正确性 | 🚧 个别镜头缺头、贴图过期、光追关着 |
| Series S 启动，两个显示平面 | ⏳ 改默认配置之前必须先做到 |
| 光追 | ⏳ 放在原生宿主之后；结构构建现在会死锁 |
| 安全设施（熔断、钳位、循环预算、停止字、卡死检测） | ✅ |
| 每局游戏的自动人脸检查 | ✅ |
| 可玩 | ❌ |

crate 和调用路径见 [docs/architecture.md](docs/architecture.md)。执行层的设计、以及其中哪些仍只是设计，见 [docs/metal-architecture-v2.zh-CN.md](docs/metal-architecture-v2.zh-CN.md)。

## 计划

按阶段排列。每个阶段写清楚做完以后能得到什么。现有的 Metal 后端留下；只有这棵树里还没有的模块才从外面搬。

1. **收口执行层**（正在做）
   - 等待条件没满足的 GPU 工作，一律不提前执行。
   - 游戏的每条队列各自排队，一条在等不会卡住别的。
   - 提交时不再卡住游戏线程。
   - 永远等不到的等待，报告原因并停下，而不是硬放行。
   - 由 GPU 写的值，直接在 GPU 上等。
   - 只在 CPU 必须看到结果的地方才切命令缓冲：每帧从约 1,500 个降到 150 个以下。

   *做完以后：* 帧时间降到接近 GPU 自己的工作；顺序被打乱导致的随机错画和卡死从根上消失。Wine 时间线上的深调到此为止。

2. **画面、着色器、Series S 能启动、小内存机器**
   - 移植其他 GPL 项目已经验证过的画面和着色器修复（脸、小地图、上屏、远跳转）。
   - 着色器分析做缓存，冷翻译是几分钟，而不是半小时。
   - 编译好的管线放进 Metal 二进制归档，第二次启动不再重编译。
   - 让 `--console series-s` 进入 3D 世界，并画出两个显示平面（场景和 UI）。720p 放大器除零是已知的一个阻塞点。
   - 把 GPU 内存框住，16 GB 和 32 GB 的 Mac 不会被杀掉。

   *做完以后：* 人物完整，脸正常，着色器本来就会画的阳光回来；Series S 成为真能跑的配置；第二次启动不再卡在编译上。

3. **原生宿主，同一个渲染器**
   - 从 `victory-gpu` 里拆掉 Windows/D3D12 脚手架，把它编成 macOS 库。
   - 留下 `victory-metal`、Metal 后端和 `victorymetal`。原生构建加载 `libvictorymetal.dylib`，不再走 Wine unixlib。
   - 原生窗口、输入和音频，以及仍只有 Windows 实现的主机库（内存、存储、媒体）。
   - 带上我们自己的 Rosetta 掩码存储修复。

   *做完以后：* 不再需要 Wine。CPU 每帧从约 75 ms 降到 45 ms 或更低。画面仍来自今天这个渲染器。

4. **真实间接光**
   - 先在 CPU 上重水合游戏的 BVH，把真实反弹光点亮并计时，再决定要不要写新的构建器。
   - 如果在 M1 Max 上遍历本身太贵，就先做间接光探针和太阳阴影。
   - 然后做原生构建器，用离线光线行走对拍，让动态的人物和车辆能投下阴影。

   *做完以后：* 室内和夜景跟着场景里的光源变。常量环境光替身去掉。

5. **MetalFX，然后才把默认改成 Series S**
   - 用 MetalFX Spatial 把 720p/900p 放大。时间性放大要等游戏的运动矢量真正能拿到再用。
   - 这之后才把默认配置从 Series X 改成 Series S + MetalFX。`--console series-x` 留下，用来对照。
   - 只有确认过不会越界的着色器才去掉边界检查。

   *做完以后：* 在 64 GB 的 M1 Max 上，开着真实间接光 **5–7 fps**，跑满 30 分钟，不崩溃、不 OOM。16 GB 和 32 GB 的 Mac 也能撑住。

6. **彻底原生**
   - 把游戏代码提前编译成 arm64。在它至少一样快、不新增崩溃之前，Rosetta 路径留着。
   - 渲染器放进独立的 arm64 进程，GPU 出故障不会把游戏一起带走。
   - 再往后才评估着色器直接出 Metal、跳过 Apple 的转换器。这件事不挡住上面的帧率目标。

工作方式：
- 所有改动直接进默认代码路径，验证通过后删掉旧路径，不再新增可开可关的开关。主机配置是例外：在第 5 阶段之前，默认保持 Series X。
- 每局游戏都会自动和已知正确的截图比对原尺寸人脸。
- 游戏运行次数少、有上限（每局不超过 300 秒），并且全程有监督。

## 往后走

渲染器已经是 Metal，这些 Mac 本身也已经是 arm64。后面的设备之所以进得了范围，就是因为这一点：Wine 去掉、游戏自己也变成 arm64 之后，iPad 和 iPhone 要跑的就是同一套后端。这一节里没有今天能启动的构建。图是顺序，不是日程。

```mermaid
flowchart LR
    A["今天<br/>Mac · Wine · Rosetta<br/>Series X · 约 1 fps"] --> B["原生 Mac<br/>同一个 Metal 渲染器<br/>没有 Wine"]
    B --> C["可玩线<br/>Series S + MetalFX<br/>M1 Max 上 5–7 fps"]
    C --> D["纯 arm64<br/>含游戏代码"]
    D --> E["iPad"]
    E --> F["iPhone"]
```

| 机器 | 它在这条路上的位置 |
| --- | --- |
| M1 Max，64 GB | 项目在这台机器上开发。目标是 **5–7 fps**、真实间接光、没有 Wine、跑满 30 分钟 |
| 16 GB 和 32 GB 的 Apple Silicon Mac | 必须能撑住。对准它们的配置是 Series S、720p 或 900p，再用 MetalFX |
| M3 Max、M4 Pro、M4 Max、M5 | 同一条路，GPU 和内存带宽更多。还没测过。这条线上的目标在这些机器上应该最从容 |
| 任意 Apple Silicon Mac，纯 arm64 | 在原生宿主之后。游戏代码提前编译成 arm64。在它至少一样快、不新增崩溃之前，Rosetta 留着 |
| iPad | 在 Mac 上的纯 arm64 之后。iPadOS 有 Metal、有 arm64，没有 Rosetta，也没有 Wine，所以要等 Mac 这条路两者都不再需要。游戏 dump 大约 209 GB，一台 iPad 装不装得下，取决于内存和存储 |
| iPhone | 同一方向，排在 iPad 后面。内存更小，散热更紧，存储更少。这是目标，没有日期 |

这些行是目标，不是跑分。旧的 20–30 fps 表在 [docs/performance-outlook.zh-CN.md](docs/performance-outlook.zh-CN.md)，那是一份已经退役的预测。

## 在 macOS 上构建和运行

现在能跑的是 Wine 构建、Series X。原生宿主还不是启动方式。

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
用 `--console series-x`。Series S 还不是默认，也还不能稳定启动。一定要用 `2>&1 | tee`：在 Wine 下用 `>` 重定向会丢掉控制台输出。更新代码以后要重新预热：着色器翻译器一改，着色器缓存就全部失效，冷缓存会导致长时间黑屏。`scripts/run-mac.sh` 和着色器预热会用 `caffeinate` 保持显示器唤醒，Metal unix 库会让 Wine 进程不被 App Nap 降速。

### 几个常用变量
| 变量 | 作用 |
| --- | --- |
| `VICTORY_METAL=0` | 在残留的 D3D12 宿主脚手架上组帧，不用 Metal 后端 |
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
我们没有自己的 CPU 模拟器。游戏的 x86-64 代码由 Rosetta 2 运行。MetalVI 实现主机的系统库（高层模拟），重编译主机 GPU 的着色器，并用自己的 Metal 后端渲染 D3D12.X。

**和其他 Mac 移植有什么不同？**
- 走 Wine + D3DMetal 4.0 的项目（Halfwave 等）目前更领先：在 M1 Max 上约 2–3 fps，开场有光照、能操作。但它们依赖 Apple 闭源的 D3DMetal，离不开 Wine 和 Rosetta，D3DMetal 的 bug 外部也修不了。
- 原生移植（Maré、Leonida Native 等）完全不用 Wine，其中最好的那个是这台机器上最快的，也是我们要追的速度。
- MetalVI 已经有自己的 D3D12.X → Metal 渲染器和零拷贝内存。下一步是让这个渲染器跑在 macOS 进程里，而不是换成别人的后端。各项目的进展可以在 [MetalWatch VI](https://metalwatch-vi.github.io/) 上看到。

**目标是 Series S，为什么现在还用 Series X？**
因为今天能启动的是 Series X。Series S 和 Series X 在显示平面、放大器、渲染目标尺寸上都不一样，而 Series S 在这里还不能稳定留在 3D 世界里。选定的默认是 Series S、720p 或 900p，再用 MetalFX 放大，因为这才是 M1 这一档 GPU 有可能靠近的配置。Series S 带着两个平面启动、并且 MetalFX 接进上屏之后，才改默认。`--console series-x` 留下来做对照。在此之前不要改默认配置。

**为什么这里没有截图？**
截图来自游戏本身，仓库的[资产政策](docs/asset-policy.md)规定不放任何来自游戏的东西。Rockstar 关于其素材发布的政策，也把宣传移植的画面列在会被下架的范围内；一旦本仓库被下架，所有内容都会受影响。所以现在的状态只用文字描述。

**游戏文件从哪里来？**
来自你自己拥有、自己 dump 的副本。我们不能帮忙获取游戏文件，分享或链接游戏文件的 issue 和 PR 会被关闭。

**以后能在 iPad 或 iPhone 上跑吗？**
现在没有任何一个构建可以。路径写在[往后走](#往后走)：原生 Mac，然后 5–7 fps 那条线，然后纯 arm64，然后 iPad，然后 iPhone。iPadOS 和 iOS 没有 Rosetta，也没有 Wine，所以 Mac 这条路先把两者都去掉，它们才开始。

## 参与贡献

欢迎人和 **AI 编程代理**参与。工作被拆成可以客观验证的小任务（带测试的纯函数、GPU 与 CPU 逐字节对比、原生 Metal 探针、帧包回放），不需要游戏就能验证。
- 不要提交任何来自游戏的东西，包括截图。`cargo xtask policy` 和 pre-commit 钩子会检查（见 `docs/asset-policy.md`）。
- 直接改默认行为，不要新增可选开关。主机配置是例外：Series S 能启动、MetalFX 接上之前，保持 Series X。
- 在 PR 里写明你是怎么验证的（命令和输出）。
- 不用游戏的 GPU 测试（需要在装了 victorymetal 的 Mac 上）：`scripts/macos/build-fixtures.sh` 从 `tests/fixtures/shaders` 构建测试着色器（只需一次），`scripts/macos/gpu-tests.sh --ignored` 让每个 Metal 测试各自在独立进程里运行。
- 既不需要 Wine 也不需要游戏的宿主检查：`scripts/macos/host-guards-test.sh`。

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
- **[fxceless/victory-fork](https://github.com/fxceless/victory-fork)**：MetalVI 从这个分支开始。
- **`LakshanSivakumar/Native-Victory-macOS`**：平台与原生加载器代码（[移植记录](https://github.com/Aoody743/MetalVI/commit/a7c8789)）。
- **[MetalVI 贡献者](https://github.com/Aoody743/MetalVI/graphs/contributors)**，包括 RawCannedSushi 和 Apokalypser。

[完整致谢与来源清单](docs/credits.md)分别列出已经采用的工作、候选移植来源和调研参考。

README 的旧版本：[2026-12-01](docs/archive/README-2026-12-01.zh-CN.md) · [2026-11-29](docs/archive/README-2026-11-29.zh-CN.md) · [2026-11-27](docs/archive/README-2026-11-27.zh-CN.md)。

---

## AI 开发工作流

```mermaid
flowchart TB
    subgraph P["规划层"]
        direction LR
        A["GPT-6 Astra"]
        C["Claude Opus 5.5"]
        G["Gemini 4 Neon"]
    end
    A --> T["一张任务卡<br/>范围 · 来源 · 验收"]
    C --> T
    G --> T
    T --> E["执行层<br/>DeepSeek V4 Flash · 独立分支"]
    K["约束系统<br/>核对许可 · 不提交游戏衍生文件<br/>保留渲染器和 GPU 熔断<br/>不加长期行为开关，不提前切换默认配置<br/>跑局有监督，全局串行，每局 ≤300 秒"] --> E
    E --> V["验收<br/>检查 macOS 和 Windows 构建 · 先做离线测试"]
    V -->|通过| M["维护者复核<br/>改动 · 测试结果 · 合并决定"]
    V -->|未通过| F["带证据回报<br/>同一阻塞两轮仍不过就停"]
    F -.-> T
    classDef plan fill:#ffe7ec,stroke:#db647e,color:#341b2a
    classDef exec fill:#eadfff,stroke:#8953d1,color:#251838
    classDef gate fill:#e9edf4,stroke:#8793a8,color:#202834
    class A,C,G plan
    class E exec
    class T,K,V,M,F gate
```

这套流程只用于开发，不属于运行时。`deepseek-v4-flash` 是项目沿用的执行模型名，在 [DeepSeek 官方 API](https://api-docs.deepseek.com/zh-cn/) 上已是 V4.1 Flash 的兼容别名。

<sub>关键词：GTA 6 Mac、GTA VI macOS、Grand Theft Auto VI Apple Silicon、M1 M2 M3 M4 M5、Metal 后端、D3D12.X、Metal Shader Converter、Xbox Series X|S 兼容层、RDNA2 着色器重编译、Rosetta 2、纯 arm64、iPad、iPhone、统一内存零拷贝、原生 macOS 宿主、开源。</sub>
