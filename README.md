<p align="center"><img src="docs/images/metalvi-icon.svg" alt="MetalVI" width="420"></p>

<h1 align="center">MetalVI</h1>

<p align="center">
<b>An open-source research runtime for running the Xbox Series build of Grand Theft Auto VI on Apple Silicon Macs, with a native Metal backend and zero-copy unified memory.</b><br>
M1 · M2 · M3 · M4 · M5 &nbsp;|&nbsp; macOS 15+ &nbsp;|&nbsp; Rust · Wine · Metal · Metal Shader Converter
</p>

<p align="center">
<img alt="Status: in active development" src="https://img.shields.io/badge/status-in%20active%20development-orange">
<img alt="Not playable yet" src="https://img.shields.io/badge/playable-not%20yet-red">
<img alt="Apple Silicon" src="https://img.shields.io/badge/Apple%20Silicon-M1%2B-555555">
<img alt="Metal backend" src="https://img.shields.io/badge/GPU-native%20Metal-blue">
<img alt="License GPL-3.0-or-later" src="https://img.shields.io/badge/license-GPL--3.0--or--later-lightgrey">
</p>

<p align="center"><b>English</b> · <a href="README.zh-CN.md">简体中文</a></p>

> **Bring your own game.** MetalVI contains **no game files, assets, keys or proprietary DLLs**, and never will. It runs only from a copy of the game that **you legally own and dumped yourself**. It doesn't download, decrypt or unpack anything, and it contains nothing for getting around DRM. See [Legal](#legal).

---

## Where it stands (2026-11-29)

The game boots, runs its menus, loads into the 3D world and plays the opening cutscene. **The 3D scene now draws and is lit**: the G-buffer is complete (streets, people, cars), and since 2026-11-29 the light volumes draw in full, so characters, grass, trees and buildings are lit. Exposure and bloom are still wrong: night street scenes drown in glow. It is **very slow: about 0.8 fps in 3D on an M1 Max** (Series X profile, stalls included), one frame every ~1.2 seconds, so the audio runs ahead of the picture. **It is not playable.**

Why it is still slow: since 2026-11-29 same-target draws share one render pass (pass merging, on by default), which halved the frame time from ~2.4 s to ~1.2 s. Of those 1.2 s the GPU does only about 0.55 s of work (the console target is 33 ms); the rest is the GPU waiting between the ~2,000 command buffers a frame. Cutting that wait (cheaper ordering between command buffers, fewer encoder stalls) is the current step. Draws going to Metal alone (no D3D12 host recording) are on by default since 2026-11-29: they free CPU and memory at the same frame time.

> ⚠️ **Safety:** experimental Metal paths have frozen whole Macs before (GPU work that ran for seconds; once a kernel panic). Runs now go through a supervisor with a GPU-time fuse, clamped indirect arguments, loop budgets and a hang watch, and none of the recent runs froze the machine. Still, **don't run the full game on a Mac that holds work you care about.**

## Status at a glance

Measured on an M1 Max (64 GB, macOS 15.7.9), Series X profile.

| Area | State |
| --- | --- |
| Boot, menus, loading | ✅ first picture after ~20–25 s |
| Into the 3D world, opening cutscene | ✅ reached after ~85–95 s |
| 3D picture | 🚧 G-buffer complete; light volumes fixed (lit characters and scenery); exposure/bloom wrong |
| Real 3D frame rate, stalls included | ⚠️ ~0.8 fps (~1.2 s a frame, pass merging on) · ~0.4 fps without pass merging |
| Stability | ✅ recent runs: no crash, no GPU hang, no machine freeze |
| Shader translation | ✅ all 25,758 programs of our corpus translate; 2 that crash Apple's converter are refused instead of killing the process |
| Mesh pipelines over Metal's 32 KiB output limit | ✅ 24 / 24 fit (output reordering, unread components trimmed, clip distances done in the pixel shader for the last one) |
| Execution timeline (async queues, events, completion threads) | ✅ on by default since 2026-11-29 |
| Independent preparation path (compute + draws) | ✅ validated in game, on by default since 2026-11-29: shadow mode finds 5 differences in 57,000 draws (timing races), the picture matches, the old preparation calls drop to zero |
| Turning off the old D3D12-era machinery | ✅ default since 2026-11-29: draws go to Metal alone, skipping the D3D12 host prepare, host copies, descriptor mirroring and write watch; the 2D screens before 3D are right and frame time matches host recording. Per-frame texture hashing stays (macOS gives no CPU-write source to replace it) |
| Playable | ❌ not yet |

## Architecture

MetalVI runs the game's x86-64 code under **Rosetta 2** and Windows under **Wine**, implements the console's system libraries itself, recompiles the console GPU's RDNA2 shaders, and renders straight to **Metal**. The game's memory is handed to the GPU **without copying** (`newBufferWithBytesNoCopy` + `MTLResidencySet`) — the Mac has unified memory just like the console, so there is nothing to emulate.

```mermaid
flowchart LR
    G["Game<br/>(your copy)"] --> R["Rosetta 2 + Wine<br/>loader · HLE"]
    R --> L["Command lists<br/>victory-gpu"]
    S["Shaders<br/>RDNA2 → DXIL → MSC"] --> L
    L --> P["Preparation<br/>old D3D12 path → <b>new prep layer</b>"]
    P --> X["Execution timeline<br/>queues · events"]
    X --> M["Metal<br/>via victorymetal"]
    MEM[("Game memory")] == "zero-copy" ==> M
```

<sub>Windows side (Wine + Rosetta 2): loader, HLE, victory-gpu, the shader recompiler, preparation and timeline. macOS side: the `victorymetal` unixlib (from dxmt), Apple's Metal Shader Converter in process, the GPU.</sub>

| Piece | What it does | State |
| --- | --- | --- |
| Zero-copy title memory | Game memory wrapped as no-copy `MTLBuffer` spans; pages the title maps out of order are mirrored in order so a span never goes stale; everything reachable by address is resident | ✅ |
| Shader path | RDNA2 → DXIL recompiler, Apple's Metal Shader Converter in process, disk cache, offline warm, optional binary archive (`VICTORY_METAL_ARCHIVE`) | ✅ |
| Execution timeline | One Metal queue per title queue, fences and labels as `MTLSharedEvent`s, completion threads, ops split into bounded command buffers | ✅ default |
| Independent preparation | Metal descriptor heaps written from the title's own descriptor writes, root state and buffers tracked by title address, draws and dispatches built without the D3D12 path; a **shadow** mode compares every field with the old path while the picture still comes from it | ✅ default (shadow mode on request) |
| Texture ownership | Knows which writer touched a texture's bytes, to replace per-frame hashing (judge-only mode for now) | 🚧 opt-in |
| Safety | GPU-time fuse, clamped indirect arguments, loop budgets, hang watch, external supervisor | ✅ |
| Tooling | Frame packages (record one frame, replay it offline in a test), standard run reports, per-pass screenshot diffs | 🚧 |

Design documents: [execution architecture](docs/metal-architecture-v2.md) · [old architectures and history](docs/archive/README-2026-11-27.md).

## Development progress

The plan is staged; each stage is merged behind a switch first and turned on once game runs confirm it.

```mermaid
flowchart LR
    A["0–1 Safety<br/>✅"] --> B["R Root causes<br/>🟡 60%"] --> C["3 Timeline<br/>✅ default"] --> D["P Independent prep<br/>✅ in game"] --> E["O Old machinery off<br/>✅ default"] --> F["Perf<br/>🟠"]
    B -.-> G["C Picture<br/>🟡 70%"]
    classDef done fill:#2e7d32,color:#fff,stroke:#1b5e20
    classDef wip fill:#f9a825,color:#000,stroke:#f57f17
    classDef todo fill:#9e9e9e,color:#fff,stroke:#616161
    class A,C,D,E done
    class B,G wip
    class F todo
```

| Stage | What | Progress |
| --- | --- | --- |
| 0–1 | Baseline, GPU safety gate | ✅ done |
| R | Controlled game runs, root causes of hangs and black frames | 🟡 ~60% — span explosion, half-wave sync, loop skips, a host deadlock, depth/stencil views, stale spans fixed |
| 3 | Execution timeline | ✅ on by default; in-flight budget tuned (200 ms) |
| P | Independent preparation (compute, memory directory, draws) | ✅ validated in game, on by default |
| O | Switch off descriptor mirroring → write watch → hashing → shadow copies | ✅ default (hashing kept: macOS gives no CPU-write source to replace it) |
| C | Picture correctness (lighting, exposure, bloom) | 🟡 ~75% — all shaders translate, all mesh pipelines fit, light volumes no longer cut by the indirect clamp; exposure/bloom under investigation with 3D frame packages |
| Perf | Bounds-check allow-list (measured 15.6% on memory-heavy loops), pass merging, parallel encoding | 🟠 ~15% |
| Later | Native ARM64 Wine + FEX, off Rosetta | ⏳ |

Recent milestones:
- **2026-11-29 (morning)** — the execution timeline and the independent preparation path are on by default (stage O was too, until it turned the intro and loading screens green; it is opt-in again); Metal pipelines are now built ahead of first use on worker threads (no compiling left on the game's threads at 3D entry); the stall when the game enters 3D drops from 16–17 s to ~5.5 s (now the first 3D frame's own GPU work) (rectangle pipelines translated a pixel-shader variant nobody used — 9 s — and re-specialized shared functions); the "stuck residency commit" reports were a stale hang-watch label.
- **2026-11-29 (night)** — the independent preparation path passes in game (two of its bugs found by shadow mode and fixed: descriptors the title copies itself, and a per-remap walk that tripled frame time); first 3D frame package recorded and replayed; replaying it showed the indirect clamp cutting every light volume to a sliver — fixed, and scenes are now lit; a per-frame time split shows where the time goes.
- **2026-11-29** — independent preparation for compute and draws merged; mirror eviction and batched residency wiring (opt-in); the hang watch publishes its phases soundly (community PR #1); the frame-package recorder records only the descriptor slots a frame uses and guards disk space — a recorded loading-screen frame replays offline, a 3D frame is next.
- **2026-11-28** — execution timeline merged; every shader of the corpus translates; all over-limit mesh pipelines fit; stale title-memory spans eliminated; Series S multi-plane present fixed; switched to one console profile (Series X).
- **2026-11-27** — GPU safety gate after machine freezes; plan v3: validation-first.
- **2026-11-26** — native Metal draws and present; Rosetta 2 masked-store race found and fixed.
- **2026-11-25** — measured the ceiling of the copy-based D3DMetal route (~1–2 fps) and chose a direct Metal path.

The hard bugs found on the way (Rosetta's non-atomic AVX masked stores corrupting the game's heap, a Wine metadata deadlock, unbounded no-copy spans freezing WindowServer) are written up in the [archived README](docs/archive/README-2026-11-27.md#whats-new-in-this-architecture).

Performance expectations and device compatibility are predictions, kept in [docs/performance-outlook.md](docs/performance-outlook.md).

## Building and running on macOS

### Prerequisites
- Apple Silicon Mac, macOS 15 or newer, Rosetta 2 installed.
- A macOS Wine with `macdrv_functions` (a GameHub/gamesir-labs Wine-Proton build works). With GameHub: install the app and start any Windows program or game in it once. That makes it download its Wine-Proton and Game Porting Toolkit into `~/Library/Application Support/com.gamemac.www/wine-engine/`, where `scripts/run-mac.sh` finds them. GameHub's Wine ships without development headers; `scripts/macos/wine-headers.sh` fetches the matching ones from WineHQ's source release for `build.sh`.
- **Apple's Metal Shader Converter**, installed from Apple's developer site (it provides `/usr/local/lib/libmetalirconverter.dylib`). MetalVI does not redistribute it: `native/victorymetal/build.sh` links against your own installed copy.
- Your own dump of the game, plus about 30 GB free for caches.

```bash
brew install zig llvm@21 lld@21
rustup target add x86_64-pc-windows-gnullvm
cargo install cargo-zigbuild
```

### Build
```bash
export PATH="/opt/homebrew/opt/llvm@21/bin:/opt/homebrew/opt/lld@21/bin:$PATH"
cargo zigbuild --release -p victory --target x86_64-pc-windows-gnullvm --locked
# The Metal unixlib, installed into your Wine (WINE_ROOT=/path/to/wine).
# If that Wine has no headers (GameHub's has none), fetch them once first:
scripts/macos/wine-headers.sh
native/victorymetal/build.sh --install
```

### Configure (outside the repository)
Create a runtime folder outside this clone, for example `~/metalvi-runtime`, with a `victory.toml`:
```toml
[paths]
game_dir = 'Z:\Users\<you>\path\to\your\game_dump'
cache_dir = 'Z:\Users\<you>\metalvi-runtime\cache'
data_dir = 'Z:\Users\<you>\metalvi-runtime\data'
test_titles = []
```

### Pre-warm shaders, then launch
```bash
cd ~/metalvi-runtime
VICTORY_METAL=compute /path/to/MetalVI/scripts/run-mac.sh /path/to/MetalVI/target/x86_64-pc-windows-gnullvm/release/victory.exe \
  warm --metal 'Z:\Users\<you>\path\to\your\game_dump' 2>&1 | tee warm.log
VICTORY_NO_HANG_WATCHDOG=1 \
/path/to/MetalVI/scripts/run-mac.sh /path/to/MetalVI/target/x86_64-pc-windows-gnullvm/release/victory.exe \
  run --execute --console series-x 'Z:\Users\<you>\path\to\your\game_dump\title.exe' 2>&1 | tee run.log
```
Always pipe through `2>&1 | tee`: under Wine, redirecting with `>` drops the console output. Re-run the warm after updating: any translator change invalidates the shader cache, and a cold cache means long black stalls.

### Useful switches
| Variable | Effect |
| --- | --- |
| `VICTORY_METAL=0` | Run on the D3D12 path (D3DMetal) instead of the native Metal backend. Metal is the default where victorymetal gives a Metal device; `VICTORY_GPU_NULL`, `VICTORY_METAL_DRAW` and `VICTORY_METAL_PRESENT` follow it unless set (`=0` turns each off) |
| `VICTORY_METAL_ARCHIVE=1` | Keep compiled pipelines in a Metal binary archive between runs |
| `VICTORY_METAL_FUSE_MS=<ms>` | Stop GPU submission when a command buffer takes longer (safety) |
| `VICTORY_METAL_AUTO_BUDGET=1` | Opt in to device-aware caps for title-memory wrappers |
| `VICTORY_METAL_PREWIRE_CAP_MB=<MiB>` | Override the cap for whole persistent sections wired ahead of use |
| `VICTORY_METAL_SPAN_CAP_MB=<MiB>` | Override the cap for on-demand title-memory spans |
| `VICTORY_METAL_PREWIRE_SECTIONS=0` | Disable whole-section prewiring |
| `VICTORY_DISPLAY_MODE=1920x1080` | Output resolution |
| `VICTORY_PATCH_MASKED=none` | Keep the masked stores as they are (not recommended under Rosetta) |
| `VICTORY_NO_HANG_WATCHDOG=1` | Turn off the game's hang watchdog |

All ~300 switches: [docs/switches.md](docs/switches.md).

### Metal title-memory budgets

The default caps are 32 GiB for prewiring and 6 GiB for on-demand spans.
With `VICTORY_METAL_AUTO_BUDGET=1`, the backend uses half of Metal's reported
`recommendedMaxWorkingSetSize`, less the `currentAllocatedSize` sampled before
title-memory wrappers are created at startup, floored at zero. Half of the resulting
allowance goes to on-demand spans (up to 6 GiB). The rest goes to whole-section
prewiring (up to 32 GiB). If the allocation query is unavailable, the startup
deduction is zero. If the recommendation is unavailable or zero, the automatic
caps are 0 MiB for prewiring and up to 512 MiB for spans.

The overrides accept unsigned integers in MiB (1 MiB = 1,048,576 bytes) and are
read once at startup. Zero disables new wrappers of that kind. Unset, invalid
and overflowing values use the selected policy's default. With automatic sizing,
a valid override reserves its full amount before the other cap is calculated.
Two valid overrides can exceed the automatic allowance.
`VICTORY_METAL_PREWIRE_SECTIONS=0` takes precedence over the prewire override
and makes the full automatic allowance available to on-demand spans up to 6 GiB.

On-demand requests covered by a resident wrapper reuse it. The span cap covers
new on-demand wrappers, including those over mirrors. Distinct overlapping
wrappers are charged by their lengths, so the caps can overestimate unique
physical pages. The recommendation is a performance estimate with no allocation
guarantee. Other Metal resources and unified-memory use can grow after startup.
[Apple Metal device memory properties](https://developer.apple.com/documentation/metal/mtldevice/recommendedmaxworkingsetsize)

Sections skipped at the prewire cap can use on-demand spans. A new span that
exceeds its cap is refused, which can cause missing resources or dropped draws.

### Keyboard controls
| Input | Action |
| :--- | :--- |
| `Enter` / `Space` | Confirm (A) |
| `Backspace` | Back (B) |
| `W` `A` `S` `D` | Left stick |
| `I` `J` `K` `L` | Right stick (camera) |
| Arrow keys | D-pad |
| `Q` / `E` | LB / RB |
| `Left Shift` / `Right Shift` | LT / RT |
| `Esc` | Menu |

## FAQ

**Can I play GTA VI on my Mac with this today?**
No. It loads the world and starts the story, but the picture is not correct yet and 3D runs at about one frame every ~1.2 seconds (~0.8 fps, stalls included).

**Which Macs will it target?**
Any Apple Silicon Mac on macOS 15 or later in principle; realistically an M1 Pro or better with 24 GB or more. Development and measurements are done on an M1 Max. See the [performance outlook](docs/performance-outlook.md) (predictions).

**Is this an emulator?**
No CPU emulator of our own. The game's x86-64 code runs through Rosetta 2, and Wine provides Windows. MetalVI implements the console's system libraries (high-level emulation), recompiles the console GPU's shaders, and renders through Metal.

**How is this different from other ports?**
Most efforts run the game through D3D12 → D3DMetal and pay for emulating unified memory by copying and hashing gigabytes per frame (about 1–2 fps at best on that route, by our measurements). MetalVI's renderer goes straight to Metal with zero-copy memory: more work up front, a much higher ceiling on Apple Silicon.

**Why the Series X profile?**
Series S and Series X differ in many ways (display planes, the FSR upscaler, render-target sizes). Supporting both doubled the debugging, so the project uses one profile and will lower GPU load through resolution and quality settings instead.

**Why are there no screenshots here?**
Screenshots are derived from the game, and the repository's [asset policy](docs/asset-policy.md) keeps everything derived from the game out of it. Rockstar's policy on posting its material also lists footage that promotes ports among what it takes down, and a takedown against this repository would hit all of it. The current state is described in words instead.

**Where do I get the game files?**
From a copy you own, dumped by you. We can't help with obtaining game files, and issues or PRs that share or link them will be closed.

## Contributing

Contributions from people **and AI coding agents** are welcome. Work is split into small, objectively checkable tasks (pure functions with tests, byte-exact GPU-vs-CPU comparisons, native Metal probes, frame-package replays), so a contribution can be verified without the game.
- Never commit anything from the game — including screenshots. `cargo xtask policy` and the pre-commit hook enforce this (see `docs/asset-policy.md`).
- Please include how you verified a change (commands and output) in your PR.
- GPU tests without the game, on a Mac with victorymetal installed: `scripts/macos/build-fixtures.sh` builds the test shaders from `tests/fixtures/shaders` (once), and `scripts/macos/gpu-tests.sh --ignored` runs every Metal test in a process of its own.

## Legal

- MetalVI is an independent research and interoperability project. It is **not affiliated with, endorsed or sponsored by** Rockstar Games, Take-Two Interactive, Microsoft or Apple. *Grand Theft Auto*, *Xbox* and *Metal* are trademarks of their respective owners, used here only to describe compatibility.
- The repository holds only original source code under open-source licences. There are no game binaries, assets, keys, SDK headers or proprietary DLLs. Apple's Metal Shader Converter and Game Porting Toolkit are obtained by each user from Apple under Apple's terms, and are not included.
- Use it only with software you legally own. We do not support piracy or DRM circumvention.

## Credits and licences

MetalVI is licensed **GPL-3.0-or-later** (see [LICENSE](LICENSE)). `native/victorymetal` is **LGPL-2.1-or-later** (from dxmt and Wine, see `native/victorymetal/NOTICE.md`).

Built on the work of:
- **[Marvisak/VIctory](https://github.com/Marvisak/VIctory)**: the original loader, HLE runtime, D3D12 translator and RDNA2 shader recompiler.
- **[3Shain/dxmt](https://github.com/3Shain/dxmt)**: the `winemetal` layer that `victorymetal` is forked from.
- **[pragyaangaur/VIctory-macOS](https://github.com/pragyaangaur/VIctory-macOS)**: the masked-store patch, the hang-watchdog patch, and the Wine metadata and remap fixes (GPL-3.0).
- **[LakshanSivakumar/Native-Victory-macOS](https://github.com/LakshanSivakumar/Native-Victory-macOS)** (commit 2681728): the native macOS host layer: `crates/victory-platform`, `crates/victory-loader/src/native`, `victory-pe` `implib.rs`/`layout.rs` tests and the native probe (`tests/fixtures/native-probe`, `tools/macos/build-native-probe.sh`) (GPL-3.0).
- **[fxceless/victory-fork](https://github.com/fxceless/victory-fork)**, **[JoshuuDev/victory-amd](https://github.com/JoshuuDev/victory-amd)**, **[Zettrox/ztrx](https://github.com/Zettrox/ztrx)**: shader, descriptor, texture, DirectStorage and pipeline work.
- Contributors to this repository, including RawCannedSushi (hang-watch phase publication).
- Design references (ideas only): xcl, TomBox, five-star-recomp, KosmicKrisp, MoltenVK, Mullion.

Developed with AI assistance: Claude Code (Claude Opus 5.5, Claude Sonnet 5.5) for planning and most of the porting; Codex (GPT-6.2 Sol) for development; Antigravity (Gemini 4 Neon, Gemini 4 Hydrogen) for the initial setup; Deepseek V4.1 Flash for research and routine work.

---

<sub>Keywords: GTA 6 Mac, GTA VI macOS, Grand Theft Auto VI Apple Silicon, M1 M2 M3 M4 M5, Metal backend, Metal Shader Converter, Xbox Series X|S compatibility layer, RDNA2 shader recompiler, Rosetta 2, Wine, zero-copy unified memory, open source.</sub>
