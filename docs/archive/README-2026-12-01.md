# WARNING: I HAD USED MORE THAN 5 BILLION TOKENS (CLAUDE OPUS 5.5, WORTH MORE THAN 3000$) TO FOCUS ON THIS PROJECT, IT IS A TOTAL DISASTER, PLEASE CONSIDER THOSE PORTING PROJECTS CAREFULLY!!!



<p align="center"><img src="docs/images/metalvi-icon.svg" alt="MetalVI" width="420"></p>

<h1 align="center">MetalVI</h1>

<p align="center">
<b>An open-source research runtime for running the Xbox Series build of Grand Theft Auto VI on Apple Silicon Macs, with its own native Metal renderer and zero-copy unified memory — no D3DMetal.</b><br>
M1 · M2 · M3 · M4 · M5 &nbsp;|&nbsp; macOS 15+ &nbsp;|&nbsp; Rust · Metal · Metal Shader Converter · Rosetta 2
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

## Where it stands

The game boots, runs its menus, loads into the 3D world and plays the opening cutscene. Streets, people and cars draw and are lit. **It is not playable**: on an M1 Max (Series X profile) the 3D world runs at about **0.8–1.8 fps** (550–880 ms a frame).

What is still wrong in the picture:
- some characters' heads are not drawn at all in a few shots;
- a police officer's face is blotched (a stale texture copy);
- there are no sun shadows, and close-up night scenes are dark, because ray tracing is still off.

Where the time goes: the GPU's own work is about 260–430 ms a frame. Most of the rest is waiting between the ~1,500 small command buffers a frame is cut into. Rebuilding that part (the execution layer) is the current step.

For comparison, the best result reported on the same machine (M1 Max, 24-core GPU, 64 GB) is about 6–7 fps, with ray tracing on: Maré, a private native port that uses no Wine. That is the bar this project is working towards.

> ⚠️ **Safety:** experimental Metal paths have frozen whole Macs before (GPU work that ran for seconds; once a kernel panic). Game runs now go through a supervisor with a GPU-time fuse, clamped indirect arguments, loop budgets, a GPU stop word and a hang watch, and no recent run has frozen the machine. Still, **don't run the full game on a Mac that holds work you care about.**

## How it works

The game's x86-64 code runs under **Rosetta 2**; today Windows comes from **Wine**. MetalVI implements the console's system libraries itself, recompiles the console GPU's RDNA2 shaders, and renders straight to **Metal** with its own renderer. Apple's D3DMetal is not used.

The game's memory goes to the GPU **without copying** (`newBufferWithBytesNoCopy` + `MTLResidencySet`): the Mac has unified memory just like the console.

```mermaid
flowchart LR
    G["Game<br/>(your copy)"] --> R["Rosetta 2 + Wine<br/>loader · console libraries"]
    R --> L["Command lists<br/>victory-gpu"]
    S["Shaders<br/>RDNA2 → DXIL → MSC"] --> L
    L --> X["Execution layer<br/>ordering · waits · submission"]
    X --> M["Metal"]
    MEM[("Game memory")] == "zero-copy" ==> M
```

| Part | State |
| --- | --- |
| Loader, console libraries, Rosetta fixes (the masked-store race) | ✅ |
| Shader recompiler | ✅ all 25,758 programs of our corpus translate |
| Zero-copy game memory | ✅ |
| Preparation of draws and dispatches for Metal (independent of the old D3D12 path) | ✅ |
| Execution layer (ordering, waits, how work is cut into command buffers) | 🚧 being rebuilt |
| Picture correctness | 🚧 heads missing in some shots, stale textures, ray tracing off |
| Ray tracing | ⏳ off; the structure builder deadlocks today |
| Safety (fuse, clamps, loop budgets, stop word, hang watch) | ✅ |
| Automatic face check of every game run | ✅ |
| Playable | ❌ |

**Where the architecture is going.** Wine is a transition. On the same Mac, Wine and Rosetta take about 75 ms of CPU per frame; a native host takes about 33 ms (Maré). The target is:
- the game's code in **our own macOS process** under Rosetta, with Windows and console APIs implemented natively;
- our translator, renderer and execution layer in a **separate native arm64 GPU process**, so they no longer run under Rosetta and a GPU failure can't take the game down.

The native host's groundwork has started, building on the open-source host of [Native-Victory-macOS](https://github.com/LakshanSivakumar/Native-Victory-macOS). Our own fix for Rosetta's masked-store race comes along, which that project doesn't have.

## Plan

Stages in order. Each one says what it gives when it's done.

1. **Rebuild the execution layer** *(in progress)*
   - Never run GPU work before its wait is met.
   - Give every game queue its own line, so one waiting queue can't block the others.
   - Never block the game's thread at submission.
   - Report waits that can never be met, instead of forcing them through.
   - Wait for GPU-produced values on the GPU.
   - Cut command buffers only where the CPU must see a result: from ~1,500 to under 150 a frame.

   *When done*: the frame time comes down to the GPU's own work (about 2.5–4 fps), and the random wrong pictures and hangs that come from out-of-order work are gone at the root.

2. **Fix the picture**
   - Find out where the missing heads are dropped.
   - Port fixes other projects have verified: black faces, missing sunlight, a half-wave mask test, a hair pass that spins to its loop cap.
   - Track who last wrote each texture, so stale copies are refreshed when they're used.

   *When done*: characters whole, faces right, sunlight back.

3. **Ray tracing**
   - Turn the structure builder on, once the execution layer can no longer deadlock on it, and measure it.
   - Possibly replace the game's BVH builder library with a native one: it takes standard geometry descriptions, so it can be swapped.
   - Fix indirect light, sun shadows and sky light.

   *When done*: indirect light, shadows and reflections are back, and night scenes are lit.

4. **Native host (no Wine)**
   - Native platform layer and loader, with our Rosetta fixes.
   - A native build of the Metal binding.
   - Take victory-gpu off D3D12.
   - Game memory mapped the macOS way.
   - Window, input and audio.

   *When done*: Wine is gone, and CPU time per frame falls from ~75 ms towards 33–50 ms.

5. **GPU performance and quality profile**
   - Rank and cut the most expensive shaders; drop the bounds-checking overhead.
   - Choose the quality profile: Series X, Series S, or a lower internal resolution with MetalFX.

   *When done*: at least the best known result on this hardware (6–7 fps).

6. **Fully native**
   - Renderer in its own arm64 process.
   - Shaders compiled straight to Metal's format, skipping Apple's converter.
   - Later, arm64 game code.
   - Hardware ray tracing on M3 and newer.

How we work: every change goes into the default code path and the old path is deleted once verified; no new on/off switches. Every game run is checked automatically for faces at full size against known-good shots. Game runs are few, bounded (≤300 s) and supervised.

## Building and running on macOS

### Prerequisites
- Apple Silicon Mac, macOS 15 or newer, Rosetta 2 installed.
- A macOS Wine with `macdrv_functions` (a GameHub/gamesir-labs Wine-Proton build works). With GameHub: install the app and start any Windows program or game in it once. That makes it download its Wine-Proton into `~/Library/Application Support/com.gamemac.www/wine-engine/`, where `scripts/run-mac.sh` finds it. GameHub's Wine ships without development headers; `scripts/macos/wine-headers.sh` fetches the matching ones from WineHQ's source release for `build.sh`.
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
/path/to/MetalVI/scripts/run-mac.sh /path/to/MetalVI/target/x86_64-pc-windows-gnullvm/release/victory.exe \
  warm --metal 'Z:\Users\<you>\path\to\your\game_dump' 2>&1 | tee warm.log
VICTORY_NO_HANG_WATCHDOG=1 \
/path/to/MetalVI/scripts/run-mac.sh /path/to/MetalVI/target/x86_64-pc-windows-gnullvm/release/victory.exe \
  run --execute --console series-x 'Z:\Users\<you>\path\to\your\game_dump\title.exe' 2>&1 | tee run.log
```
Always pipe through `2>&1 | tee`: under Wine, redirecting with `>` drops the console output. Re-run the warm after updating: any translator change invalidates the shader cache, and a cold cache means long black stalls.

### A few useful variables
| Variable | Effect |
| --- | --- |
| `VICTORY_METAL=0` | Run on the old D3D12 path instead of the native Metal renderer |
| `VICTORY_METAL_FUSE_MS=<ms>` | Stop GPU submission when a command buffer takes longer (safety) |
| `VICTORY_METAL_ARCHIVE=<dir>` | Read compiled pipelines from Metal binary archives |
| `VICTORY_DISPLAY_MODE=1920x1080` | Output resolution |
| `VICTORY_AUDIO_VOLUME=0` | Silence the game only |
| `VICTORY_NO_HANG_WATCHDOG=1` | Turn off the game's hang watchdog |
| `VICTORY_PATCH_MASKED=none` | Keep the masked stores as they are (not recommended under Rosetta) |

Every variable, sorted into diagnostic, safety, configuration and behaviour: [docs/switches.md](docs/switches.md). Behaviour switches are being removed as their code paths become the only one.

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
No. It loads the world and plays the opening, but the picture is not right yet and 3D runs at about 1 fps.

**Is this an emulator?**
No CPU emulator of our own. The game's x86-64 code runs through Rosetta 2. MetalVI implements the console's system libraries (high-level emulation), recompiles the console GPU's shaders, and renders through Metal.

**How is it different from other Mac ports?**
- The Wine + D3DMetal 4.0 ports (Halfwave and others) are further along today: about 2–3 fps on an M1 Max with a lit, playable prologue. They stand on Apple's closed D3DMetal, which can't leave Wine or Rosetta and whose bugs can't be fixed from outside.
- Native ports (Maré, Leonida Native and others) drop Wine entirely, and the best of them is the fastest on this hardware.
- MetalVI has its own renderer, execution layer and zero-copy memory, and is moving to a native host. We track the others on [MetalWatch VI](https://metalwatch-vi.github.io/).

**Why the Series X profile?**
Series S and Series X differ in many ways (display planes, the FSR upscaler, render-target sizes). Supporting both doubled the debugging, so the project uses one profile for now. Which profile, or which internal resolution with MetalFX, to use for speed is decided once the execution layer is rebuilt.

**Why are there no screenshots here?**
Screenshots are derived from the game, and the repository's [asset policy](docs/asset-policy.md) keeps everything derived from the game out of it. Rockstar's policy on posting its material also lists footage that promotes ports among what it takes down, and a takedown against this repository would hit all of it. The current state is described in words instead.

**Where do I get the game files?**
From a copy you own, dumped by you. We can't help with obtaining game files, and issues or PRs that share or link them will be closed.

## Contributing

Contributions from people **and AI coding agents** are welcome. Work is split into small, objectively checkable tasks (pure functions with tests, byte-exact GPU-vs-CPU comparisons, native Metal probes, frame-package replays), so a contribution can be verified without the game.
- Never commit anything from the game, including screenshots. `cargo xtask policy` and the pre-commit hook enforce this (see `docs/asset-policy.md`).
- Change the default behaviour rather than adding an opt-in switch.
- Include how you verified a change (commands and output) in your PR.
- GPU tests without the game, on a Mac with victorymetal installed: `scripts/macos/build-fixtures.sh` builds the test shaders from `tests/fixtures/shaders` (once), and `scripts/macos/gpu-tests.sh --ignored` runs every Metal test in a process of its own.

## Legal

- MetalVI is an independent research and interoperability project. It is **not affiliated with, endorsed or sponsored by** Rockstar Games, Take-Two Interactive, Microsoft or Apple. *Grand Theft Auto*, *Xbox* and *Metal* are trademarks of their respective owners, used here only to describe compatibility.
- The repository holds only original source code under open-source licences. There are no game binaries, assets, keys, SDK headers or proprietary DLLs. Apple's Metal Shader Converter is obtained by each user from Apple under Apple's terms, and is not included.
- Use it only with software you legally own. We do not support piracy or DRM circumvention.

## Credits and licences

MetalVI is licensed **GPL-3.0-or-later** (see [LICENSE](LICENSE)). `native/victorymetal` is **LGPL-2.1-or-later** (from dxmt and Wine, see `native/victorymetal/NOTICE.md`).

Built on the work of:
- **[Marvisak/VIctory](https://github.com/Marvisak/VIctory)**: the original loader, HLE runtime, D3D12 translator and RDNA2 shader recompiler.
- **[3Shain/dxmt](https://github.com/3Shain/dxmt)**: the `winemetal` layer that `victorymetal` is forked from.
- **[pragyaangaur/VIctory-macOS](https://github.com/pragyaangaur/VIctory-macOS)**: the masked-store patch, the hang-watchdog patch, and the Wine metadata and remap fixes (GPL-3.0).
- **[LakshanSivakumar/Native-Victory-macOS](https://github.com/LakshanSivakumar/Native-Victory-macOS)**: the native macOS host we are building on (GPL-3.0).
- **[fxceless/victory-fork](https://github.com/fxceless/victory-fork)**, **[JoshuuDev/victory-amd](https://github.com/JoshuuDev/victory-amd)**, **[Zettrox/ztrx](https://github.com/Zettrox/ztrx)**: shader, descriptor, texture, DirectStorage and pipeline work.
- **halfwave50**, **64bitMango**, **Ahmet-Dedeler** and the other Mac forks, whose published measurements and fixes we compare against and port from.
- Contributors to this repository, including RawCannedSushi (hang-watch phase publication).
- Design references (ideas only): xcl, TomBox, five-star-recomp, KosmicKrisp, MoltenVK, Mullion, Mesa RADV.

Developed with AI assistance: Claude Code (Claude Opus 5.5, Claude Sonnet 5.5) for planning and most of the porting; Codex (GPT-6.2 Sol) for development; Antigravity (Gemini 4 Neon, Gemini 4 Hydrogen) for the initial setup; Deepseek V4.1 Flash for research and routine work.

Earlier versions of this README: [2026-11-29](docs/archive/README-2026-11-29.md) · [2026-11-27](docs/archive/README-2026-11-27.md).

---

<sub>Keywords: GTA 6 Mac, GTA VI macOS, Grand Theft Auto VI Apple Silicon, M1 M2 M3 M4 M5, Metal backend, Metal Shader Converter, Xbox Series X|S compatibility layer, RDNA2 shader recompiler, Rosetta 2, zero-copy unified memory, native macOS host, open source.</sub>
