<p align="center"><img src="docs/images/metalvi-icon.svg" alt="MetalVI" width="420"></p>

<h1 align="center">MetalVI</h1>

<p align="center">
<b>让 GTA VI（Xbox Series 版）在 Apple Silicon Mac 上运行的开源研究项目：原生 Metal 后端，统一内存零拷贝。</b><br>
M1 · M2 · M3 · M4 · M5 &nbsp;|&nbsp; macOS 15+ &nbsp;|&nbsp; Rust · Wine · Metal · Metal Shader Converter
</p>

<p align="center">
<img alt="积极开发中" src="https://img.shields.io/badge/状态-积极开发中-orange">
<img alt="暂不可玩" src="https://img.shields.io/badge/可玩-暂不可玩-red">
<img alt="Apple Silicon" src="https://img.shields.io/badge/Apple%20Silicon-M1%2B-555555">
<img alt="原生 Metal" src="https://img.shields.io/badge/GPU-原生%20Metal-blue">
<img alt="GPL-3.0-or-later" src="https://img.shields.io/badge/license-GPL--3.0--or--later-lightgrey">
</p>

<p align="center"><a href="README.md">English</a> · <b>简体中文</b></p>

> **请自备正版游戏。** 本仓库**不包含任何游戏文件、资源、密钥或专有 DLL**，以后也不会包含。它只能使用**你自己合法拥有、自行导出**的游戏副本运行，不提供下载、解密或解包，也不包含任何绕过 DRM 的内容。详见[法律声明](#法律声明)。

---

## 现状（2026-11-29）

游戏能启动、进菜单、加载进 3D 世界，并开始播放开场过场。**3D 场景现在能画出来，也有光照了**：G-buffer 完整（街道、行人、车辆都在）；2026-11-29 起光照体积能完整画出，人物、草地、树木和建筑都被照亮了。曝光和泛光还不对，夜晚的街道场景几乎全被泛光盖住。速度**非常慢：M1 Max 上 3D 约 0.8 fps**（Series X 配置，含停顿），大约 1.2 秒一帧，所以声音会跑在画面前面。**目前不可玩。**

为什么还这么慢：2026-11-29 起，画到同一目标的绘制合进同一个渲染 pass（pass 合并，默认开），帧时间从约 2.4 秒减半到约 1.2 秒。这 1.2 秒里 GPU 真正干活只有约 0.55 秒（主机目标是 33 毫秒），其余时间 GPU 在每帧约 2,000 个命令缓冲之间空等。现在的工作就是减少这段空等（命令缓冲之间换更便宜的排序方式、减少编码线程的停顿）。只走 Metal 的绘制 2026-11-29 起默认开启：省下了 CPU 和内存，帧时间不变。

> ⚠️ **安全提示：** 实验性的 Metal 路径以前让整台 Mac 卡死过（GPU 工作连续跑好几秒，有一次内核崩溃）。现在每次运行都经过一个监督程序：有 GPU 时间熔断、间接参数钳位、循环预算和卡死监视，最近的运行都没有再卡死机器。但仍然**不要在存有重要工作的 Mac 上运行完整游戏。**

## 状态一览

在 M1 Max（64 GB，macOS 15.7.9）上实测，Series X 配置。

| 方面 | 状态 |
| --- | --- |
| 启动、菜单、加载 | ✅ 约 20–25 秒出现第一帧画面 |
| 进入 3D 世界、开场过场 | ✅ 约 85–95 秒进入 |
| 3D 画面 | 🚧 G-buffer 完整；光照体积已修好（人物和场景有光照）；曝光、泛光不对 |
| 3D 真实帧率（含停顿） | ⚠️ 约 0.8 fps（每帧约 1.2 秒，pass 合并开）· `VICTORY_METAL_PASS_MERGE=0` 时约 0.4 fps |
| 稳定性 | ✅ 最近的运行：没有崩溃、没有 GPU 挂起、没有卡死机器 |
| 着色器翻译 | ✅ 样本库里 25,758 个程序全部能翻译；有 2 个会让苹果的转换器崩溃，现在改为拒绝，不再杀进程 |
| 超出 Metal 32 KiB 输出上限的网格管线 | ✅ 24 / 24 都放进了限制（重排输出、截掉未读分量，最后一条把裁剪交给像素着色器） |
| 执行时间线（异步队列、事件、完成线程） | ✅ 2026-11-29 起默认开启 |
| 独立准备路径（计算 + 绘制） | ✅ 已在游戏里验证，2026-11-29 起默认开启：shadow 模式在 5.7 万次绘制里只发现 5 处不同（时序竞争），画面一致，旧准备调用降到 0 |
| 关闭 D3D12 时代的旧机制 | ✅ 2026-11-29 起默认：绘制只走 Metal，跳过 D3D12 主机准备、主机拷贝、描述符镜像和写监视；进 3D 前的 2D 画面正确，帧时间和保留主机录制时一样（`VICTORY_METAL_HOST_DRAWS=1` 可恢复）。还保留每帧的纹理哈希（macOS 上没有能取代它的 CPU 写入来源） |
| 可玩 | ❌ 暂不可玩 |

## 架构

MetalVI 用 **Rosetta 2** 运行游戏的 x86-64 代码，用 **Wine** 提供 Windows 环境，自己实现主机的系统库，重新编译主机 GPU 的 RDNA2 着色器，直接用 **Metal** 渲染。游戏内存**不经复制**直接交给 GPU（`newBufferWithBytesNoCopy` + `MTLResidencySet`）：Mac 和主机一样是统一内存，没有什么需要模拟的。

```mermaid
flowchart LR
    G["游戏<br/>（你的副本）"] --> R["Rosetta 2 + Wine<br/>加载器 · HLE"]
    R --> L["命令列表<br/>victory-gpu"]
    S["着色器<br/>RDNA2 → DXIL → MSC"] --> L
    L --> P["准备<br/>旧 D3D12 路径 → <b>新准备层</b>"]
    P --> X["执行时间线<br/>多队列 · 事件"]
    X --> M["Metal<br/>经 victorymetal"]
    MEM[("游戏内存")] == "零拷贝" ==> M
```

<sub>Windows 侧（Wine + Rosetta 2）：加载器、HLE、victory-gpu、着色器重编译器、准备层和执行时间线。macOS 侧：`victorymetal` unixlib（源自 dxmt）、进程内的苹果 Metal Shader Converter、GPU。</sub>

| 组成部分 | 作用 | 状态 |
| --- | --- | --- |
| 零拷贝游戏内存 | 游戏内存包装成不复制的 `MTLBuffer` span；游戏乱序映射的页面按顺序做一份镜像，span 不会读到过期数据；按地址能访问到的都放进常驻集 | ✅ |
| 着色器路径 | RDNA2 → DXIL 重编译器，苹果的 Metal Shader Converter 在进程内转换，磁盘缓存，离线预热，可选二进制归档（`VICTORY_METAL_ARCHIVE`） | ✅ |
| 执行时间线 | 每个游戏队列对应一个 Metal 队列，栅栏和标签变成 `MTLSharedEvent`，完成线程，操作按上限切成多个命令缓冲 | ✅ 默认开启 |
| 独立准备 | 由游戏自己的描述符写入直接生成 Metal 描述符堆，按游戏地址跟踪根状态和缓冲区，不经 D3D12 路径构建绘制和分发；**shadow** 模式逐项和旧路径比对，画面仍用旧路径 | ✅ 默认开启（shadow 模式按需开） |
| 纹理归属 | 知道是谁写了纹理背后的内存，用来取代每帧哈希（目前只做判定） | 🚧 需手动开启 |
| 安全 | GPU 时间熔断、间接参数钳位、循环预算、卡死监视、外部监督程序 | ✅ |
| 工具 | 帧包（录下一帧，在测试里离线重放）、标准运行报告、逐 pass 截图对比 | 🚧 |

设计文档：[执行架构](docs/metal-architecture-v2.zh-CN.md) · [旧架构与历史](docs/archive/README-2026-11-27.zh-CN.md)。

## 开发进度

计划分阶段推进。每项功能先带开关合入，默认关闭，游戏实测确认后再打开。

```mermaid
flowchart LR
    A["0–1 安全<br/>✅"] --> B["R 查根因<br/>🟡 60%"] --> C["3 执行时间线<br/>✅ 默认开启"] --> D["P 独立准备<br/>✅ 游戏内通过"] --> E["O 关闭旧机制<br/>✅ 默认开启"] --> F["性能<br/>🟠"]
    B -.-> G["C 画面正确性<br/>🟡 70%"]
    classDef done fill:#2e7d32,color:#fff,stroke:#1b5e20
    classDef wip fill:#f9a825,color:#000,stroke:#f57f17
    classDef todo fill:#9e9e9e,color:#fff,stroke:#616161
    class A,C,D,E done
    class B,G wip
    class F todo
```

| 阶段 | 内容 | 进度 |
| --- | --- | --- |
| 0–1 | 基线、GPU 安全关卡 | ✅ 完成 |
| R | 受控的游戏运行，查清卡死和黑屏的根因 | 🟡 约 60%：span 膨胀、半波同步、循环跳过、一处主机死锁、深度/模板视图、过期 span 都已修好 |
| 3 | 执行时间线 | ✅ 默认开启；在途预算已调到 200 ms |
| P | 独立准备（计算、内存目录、绘制） | ✅ 游戏内验证通过，默认开启 |
| O | 逐项关闭：描述符镜像 → 写监视 → 哈希 → 影子复制 | ✅ 默认开启（哈希保留：macOS 上没有能取代它的 CPU 写入来源） |
| C | 画面正确性（光照、曝光、泛光） | 🟡 约 75%：着色器全部能翻译，网格管线全部放进上限，光照体积不再被间接参数钳位截断；正在用 3D 帧包查曝光和泛光 |
| 性能 | 边界检查白名单（内存密集循环实测可省 15.6%）、pass 合并、并行编码 | 🟠 约 15% |
| 以后 | 原生 ARM64 Wine + FEX，摆脱 Rosetta | ⏳ |

最近的里程碑：
- **2026-11-29（早上）**：
  - 执行时间线和独立准备路径改为默认开启（O 阶段一度也是，因片头和加载画面变绿，已改回手动开启）。
  - Metal 管线改为在工作线程上提前构建，进 3D 时游戏线程上不再有编译。
  - 进 3D 时的停顿从 16–17 秒降到约 5.5 秒，剩下的主要是第一个 3D 帧本身的 GPU 工作。原因有两个：矩形管线都会把像素着色器再翻译一个没人用的变体（共 9 秒），还会重复特化共用的函数。
  - 之前报的"residency commit 卡住"是误报，是卡死监视的阶段标签没有复位。
- **2026-11-29（夜间）**：
  - 独立准备路径在游戏里通过。shadow 模式找出的两个问题都已修好：游戏自己复制描述符的内存；每次重映射都遍历全部纹理槽，让帧时间变成 3 倍。
  - 录到并重放了第一个 3D 帧包。重放发现间接参数钳位把每个光照体积都截成了碎片；修好后场景有了光照。
  - 逐帧时间拆分显示了时间花在哪里。
- **2026-11-29**：计算和绘制的独立准备合入；镜像回收和批量常驻 wire（需手动开启）；卡死监视的阶段发布改为并发安全（社区 PR #1）；帧包录制器只录这一帧实际用到的描述符槽位，并检查磁盘空间。目前已离线重放了一帧加载画面，下一步录 3D 帧。
- **2026-11-28**：执行时间线合入；样本库里的着色器全部能翻译；所有超限网格管线都放进了上限；消除了过期的游戏内存 span；修好 Series S 的多平面上屏；改为只用一种主机配置（Series X）。
- **2026-11-27**：机器卡死后建立 GPU 安全关卡；计划 v3：验证优先。
- **2026-11-26**：原生 Metal 绘制和上屏；找到并修好 Rosetta 2 掩码存储的竞争问题。
- **2026-11-25**：实测基于复制的 D3DMetal 路线的上限（约 1–2 fps），决定直连 Metal。

路上查到的几个硬骨头（Rosetta 非原子地执行 AVX 掩码存储导致游戏堆损坏、Wine 元数据死锁、无界的不复制 span 卡死 WindowServer）写在[归档的旧 README](docs/archive/README-2026-11-27.zh-CN.md) 里。

性能预期和设备兼容性属于预测，放在 [docs/performance-outlook.zh-CN.md](docs/performance-outlook.zh-CN.md)。

## 在 macOS 上编译和运行

### 准备
- Apple Silicon Mac，macOS 15 或更新，已安装 Rosetta 2。
- 带 `macdrv_functions` 的 macOS Wine（GameHub/gamesir-labs 的 Wine-Proton 可以）。用 GameHub：安装应用后，在里面启动任意一个 Windows 程序或游戏一次，它就会把 Wine-Proton 和 Game Porting Toolkit 下载到 `~/Library/Application Support/com.gamemac.www/wine-engine/`，`scripts/run-mac.sh` 会在那里找到它们。GameHub 的 Wine 不带开发头文件；`scripts/macos/wine-headers.sh` 会从 WineHQ 的源码发布包取来对应版本的头文件，供 `build.sh` 使用。
- **苹果的 Metal Shader Converter**，从苹果开发者网站安装（提供 `/usr/local/lib/libmetalirconverter.dylib`）。MetalVI 不分发它，`native/victorymetal/build.sh` 链接你自己安装的那份。
- 你自己导出的游戏，另留约 30 GB 给缓存。

```bash
brew install zig llvm@21 lld@21
rustup target add x86_64-pc-windows-gnullvm
cargo install cargo-zigbuild
```

### 编译
```bash
export PATH="/opt/homebrew/opt/llvm@21/bin:/opt/homebrew/opt/lld@21/bin:$PATH"
cargo zigbuild --release -p victory --target x86_64-pc-windows-gnullvm --locked
# 编译 Metal unixlib 并安装到你的 Wine（WINE_ROOT=/path/to/wine）。
# 如果这个 Wine 没有头文件（GameHub 的就没有），先取一次：
scripts/macos/wine-headers.sh
native/victorymetal/build.sh --install
```

### 配置（放在仓库外面）
在仓库外建一个运行目录，比如 `~/metalvi-runtime`，放一个 `victory.toml`：
```toml
[paths]
game_dir = 'Z:\Users\<you>\path\to\your\game_dump'
cache_dir = 'Z:\Users\<you>\metalvi-runtime\cache'
data_dir = 'Z:\Users\<you>\metalvi-runtime\data'
test_titles = []
```

### 预热着色器，然后启动
```bash
cd ~/metalvi-runtime
VICTORY_METAL=compute /path/to/MetalVI/scripts/run-mac.sh /path/to/MetalVI/target/x86_64-pc-windows-gnullvm/release/victory.exe \
  warm --metal 'Z:\Users\<you>\path\to\your\game_dump' 2>&1 | tee warm.log
VICTORY_NO_HANG_WATCHDOG=1 \
/path/to/MetalVI/scripts/run-mac.sh /path/to/MetalVI/target/x86_64-pc-windows-gnullvm/release/victory.exe \
  run --execute --console series-x 'Z:\Users\<you>\path\to\your\game_dump\title.exe' 2>&1 | tee run.log
```
一定要用 `2>&1 | tee`：在 Wine 下用 `>` 重定向会丢掉控制台输出。更新代码后要重新预热：翻译器一改，着色器缓存就整体失效，缓存是冷的就会长时间黑屏卡住。

### 常用开关
| 变量 | 作用 |
| --- | --- |
| `VICTORY_METAL=0` | 改走 D3D12 路径（D3DMetal），不用原生 Metal 后端。装了 victorymetal、能拿到 Metal 设备时，默认就是 Metal；`VICTORY_GPU_NULL`、`VICTORY_METAL_DRAW`、`VICTORY_METAL_PRESENT` 没设时跟着它走（各自 `=0` 可关） |
| `VICTORY_METAL_EXEC=0` | 不用执行时间线，改用旧的同步路径（默认开） |
| `VICTORY_METAL_PREP=off` / `shadow` | 旧准备路径 / 新路径和旧路径比对（默认 `on`） |
| `VICTORY_METAL_ARCHIVE=1` | 把编译好的管线存进 Metal 二进制归档，下次直接用 |
| `VICTORY_METAL_FUSE_MS=<毫秒>` | 命令缓冲超过这个时间就停止提交（安全） |
| `VICTORY_DISPLAY_MODE=1920x1080` | 输出分辨率 |
| `VICTORY_PATCH_MASKED=none` | 保留原样的掩码存储（在 Rosetta 下不建议） |
| `VICTORY_NO_HANG_WATCHDOG=1` | 关掉游戏自己的卡死看门狗 |

全部约 300 个开关见 [docs/switches.md](docs/switches.md)。

### 键盘操作
| 按键 | 作用 |
| :--- | :--- |
| `Enter` / `Space` | 确认（A） |
| `Backspace` | 返回（B） |
| `W` `A` `S` `D` | 左摇杆 |
| `I` `J` `K` `L` | 右摇杆（视角） |
| 方向键 | 十字键 |
| `Q` / `E` | LB / RB |
| `Left Shift` / `Right Shift` | LT / RT |
| `Esc` | 菜单 |

## 常见问题

**现在能在 Mac 上玩 GTA VI 吗？**
不能。它能加载世界、开始剧情，但画面还不正确，3D 大约 1.2 秒一帧（约 0.8 fps，含停顿）。

**面向哪些 Mac？**
原则上是 macOS 15 及以上的所有 Apple Silicon Mac；现实一点说，要 M1 Pro 或更好、24 GB 以上内存。开发和测量都在 M1 Max 上进行。见[性能展望](docs/performance-outlook.zh-CN.md)（预测）。

**这是模拟器吗？**
我们没有自己的 CPU 模拟器。游戏的 x86-64 代码由 Rosetta 2 运行，Wine 提供 Windows。MetalVI 实现主机的系统库（高层模拟），重新编译主机 GPU 的着色器，并通过 Metal 渲染。

**和其他移植有什么不同？**
大多数做法让游戏经过 D3D12 → D3DMetal，为模拟统一内存，每帧要复制、哈希几个 GB（按我们的实测，这条路线最多 1–2 fps）。MetalVI 的渲染器直接对接 Metal、内存零拷贝：前期工作量更大，但在 Apple Silicon 上的上限高得多。

**为什么用 Series X 配置？**
Series S 和 Series X 有很多不同（显示平面数、FSR 超分、渲染目标尺寸）。同时支持两种会让排查工作翻倍，所以项目只用一种配置，以后通过分辨率和画质设置来降低 GPU 负担。

**为什么这里没有截图？**
截图属于游戏的派生内容，仓库的[资源政策](docs/asset-policy.md)不收录任何来自游戏的东西。Rockstar 关于发布其内容的政策里，也把"推广移植"的画面列为会被下架的内容；一旦本仓库收到下架通知，影响的是整个仓库。所以现状只用文字描述。

**游戏文件从哪里来？**
来自你自己拥有、自行导出的副本。我们无法提供任何获取游戏文件的帮助，分享或链接游戏文件的 issue 和 PR 会被关闭。

## 参与贡献

欢迎人类开发者和 **AI 编程 agent** 参与。工作被拆成可以客观检验的小任务（带测试的纯函数、GPU 与 CPU 结果逐字节比对、原生 Metal 探测、帧包重放），不需要游戏也能验证。
- 不要提交任何来自游戏的东西，包括截图。`cargo xtask policy` 和 pre-commit 钩子会检查（见 `docs/asset-policy.md`）。
- 请在 PR 里写明你是怎么验证的（命令和输出）。
- 不用游戏的 GPU 测试（需在装好 victorymetal 的 Mac 上）：`scripts/macos/build-fixtures.sh` 从 `tests/fixtures/shaders` 编译测试着色器（一次即可），`scripts/macos/gpu-tests.sh --ignored` 让每个 Metal 测试在各自的进程里运行。

## 法律声明

- MetalVI 是独立的研究与互操作项目，**与** Rockstar Games、Take-Two Interactive、Microsoft、Apple **没有任何关联，也未获其认可或赞助**。*Grand Theft Auto*、*Xbox*、*Metal* 是各自所有者的商标，这里只用于说明兼容性。
- 仓库只包含开源许可下的原创源代码，没有游戏二进制、资源、密钥、SDK 头文件或专有 DLL。苹果的 Metal Shader Converter 和 Game Porting Toolkit 由每位用户按苹果的条款自行获取，不包含在内。
- 只能用于你合法拥有的软件。我们不支持盗版或绕过 DRM。

## 鸣谢与许可

MetalVI 采用 **GPL-3.0-or-later** 许可（见 [LICENSE](LICENSE)）。`native/victorymetal` 采用 **LGPL-2.1-or-later**（源自 dxmt 和 Wine，见 `native/victorymetal/NOTICE.md`）。

建立在以下项目的基础上：
- **[Marvisak/VIctory](https://github.com/Marvisak/VIctory)**：最初的加载器、HLE 运行时、D3D12 翻译层和 RDNA2 着色器重编译器。
- **[3Shain/dxmt](https://github.com/3Shain/dxmt)**：`victorymetal` 所基于的 `winemetal` 层。
- **[pragyaangaur/VIctory-macOS](https://github.com/pragyaangaur/VIctory-macOS)**：掩码存储补丁、卡死看门狗补丁，以及 Wine 元数据和重映射修复（GPL-3.0）。
- **[fxceless/victory-fork](https://github.com/fxceless/victory-fork)**、**[JoshuuDev/victory-amd](https://github.com/JoshuuDev/victory-amd)**、**[Zettrox/ztrx](https://github.com/Zettrox/ztrx)**：着色器、描述符、纹理、DirectStorage 和管线方面的工作。
- 本仓库的贡献者，包括 RawCannedSushi（卡死监视的阶段发布）。
- 设计参考（仅借鉴思路）：xcl、TomBox、five-star-recomp、KosmicKrisp、MoltenVK、Mullion。

开发中使用了 AI 辅助：Claude Code（Claude Opus 5.5、Claude Sonnet 5.5）负责规划和大部分适配；Codex（GPT-6.2 Sol）参与开发；Antigravity（Gemini 4 Neon、Gemini 4 Hydrogen）用于初始搭建；Deepseek V4.1 Flash 用于调研和基础工作。
