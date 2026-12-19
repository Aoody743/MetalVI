<p align="center"><img src="docs/images/metalvi-icon.svg" alt="MetalVI" width="420"></p>

<h1 align="center">MetalVI</h1>

<p align="center">
<b>An open-source research runtime for running the Xbox Series build of Grand Theft Auto VI on Apple Silicon Macs. The game speaks D3D12.X; MetalVI translates that straight into its own Metal renderer, with zero-copy unified memory.</b><br>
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

<p align="center"><b>English</b> · <a href="README.zh-CN.md">简体中文</a></p>

<table align="center">
<tr>
<td align="center" width="33%"><b>Direct Metal</b><br>The console speaks D3D12.X. Our backend translates it. Apple's D3DMetal is not in the path.</td>
<td align="center" width="33%"><b>One memory</b><br>The Mac and the console are both unified-memory machines. The game's bytes go to the GPU without a copy.</td>
<td align="center" width="33%"><b>Further out</b><br>A native Mac, then pure arm64, then the same Metal renderer on iPad and, later, iPhone.</td>
</tr>
</table>

> **Bring your own game.** MetalVI contains **no game files, assets, keys or proprietary DLLs**, and never will. It runs only from a copy of the game that **you legally own and dumped yourself**. It doesn't download, decrypt or unpack anything, and it contains nothing for getting around DRM. See [Legal](#legal).

---

## Where it stands

The game boots, runs its menus, loads into the 3D world and plays the opening cutscene. Streets, people and cars draw and are lit. **It is not playable**: on an M1 Max (Series X profile, the one that boots today) the 3D world runs at about **0.8–1.8 fps** (550–880 ms a frame).

What is still wrong in the picture:
- some characters' heads are not drawn at all in a few shots;
- a police officer's face is blotched (a stale texture copy);
- there are no sun shadows, and close-up night scenes are dark, because ray tracing is still off.

Where the time goes: the GPU's own work is about 260–430 ms a frame. Most of the rest is waiting between the ~1,500 small command buffers a frame is cut into. Closing that out is the current step. After it lands, we stop tuning the Wine timeline and take this same renderer out of Wine.

The bar, on this machine (M1 Max, 24-core GPU, 64 GB): **5–7 fps** with real indirect light and shadows, no Wine, and no out-of-memory kill on a 16 GB or 32 GB Mac. The best result reported on the same hardware is about 6–7 fps with ray tracing on (Maré, a private native port). That is the pace this project is building toward. It is not the pace today.

> ⚠️ **Safety:** experimental Metal paths have frozen whole Macs before (GPU work that ran for seconds; once a kernel panic). Game runs now go through a supervisor with a GPU-time fuse, clamped indirect arguments, loop budgets, a GPU stop word and a hang watch, and no recent run has frozen the machine. Still, **don't run the full game on a Mac that holds work you care about.**

## How we got here

| When | What changed |
| --- | --- |
| Nov 24–25, 2026 | The first Mac port of VIctory used Wine, Rosetta 2 and Apple's D3DMetal. Early 3D frames took about nine seconds: the PC graphics path kept copying memory that the console and Mac could both share with the GPU. |
| Nov 25–27 | Our first Metal backend handed game memory directly to the GPU. It still relied on PC D3D12 to prepare draws, inheriting descriptor mirrors, shadow copies and submission stalls. |
| Nov 27–29 | Long GPU batches froze the machine, so GPU safety came first. The independently tested execution layer and Metal draw-preparation path became the default, taking the old D3D12 host out of the draw path. |
| Nov 30–Dec 1 | Work shifted to queue ordering, dispatch timing and picture regressions. The next step is to keep this renderer and remove the Windows/D3D12 scaffolding that keeps the process in Wine. |

## How it works

The Xbox Series build talks to the GPU in **D3D12.X**. MetalVI implements the console's system libraries itself, recompiles the console GPU's RDNA2 shaders, and turns those D3D12.X calls into **Metal** with its own backend (`victory-gpu`'s Metal backend, `victory-metal`, `native/victorymetal`). Apple's D3DMetal is not on this path, and neither is a translation into PC D3D12.

The game's x86-64 code runs under **Rosetta 2**. The process around it is still **Wine**, for one reason: `victory-gpu` still carries a Windows/D3D12 host scaffold (`HostPipeline`, `HostList`, and the Windows-only code beside them) so this same crate can be built inside that process. The scaffold is not the renderer. Removing it, and keeping the Metal backend, is the native-host work.

The game's memory goes to the GPU **without copying** (`newBufferWithBytesNoCopy` + `MTLResidencySet`): the Mac has unified memory just like the console.

```mermaid
flowchart LR
    G["Game<br/>(your copy)"] --> R["Rosetta 2<br/>today: a Wine process"]
    R --> H["Console libraries<br/>victory-hle"]
    H --> L["D3D12.X lists<br/>victory-gpu"]
    S["Shaders<br/>RDNA2 → DXIL → MSC"] --> L
    L --> M["Metal<br/>victory-metal"]
    MEM[("Game memory")] == "zero-copy" ==> M
```

| | Now | Locked target |
| --- | --- | --- |
| Graphics | D3D12.X, translated by our Metal backend | The same backend, Windows/D3D12 scaffold removed |
| Process | Wine + Rosetta | A macOS process, no Wine. arm64 game code comes after it is as fast and as stable |
| Profile that runs | **Series X**, because it is the one that boots | **Series S, 720p/900p, MetalFX**. The default flips only after Series S stays in the 3D world and MetalFX is in the present path. Series X stays as a flag |
| Pace | 0.8–1.8 fps, picture still wrong | 5–7 fps on an M1 Max, real indirect light, 16/32 GB Macs still up |

| Part | State |
| --- | --- |
| Loader, console libraries, Rosetta fixes (the masked-store race) | ✅ |
| Shader recompiler | ✅ all 25,758 programs of our corpus translate |
| Zero-copy game memory | ✅ |
| D3D12.X → Metal, our own backend | ✅ this is the renderer |
| Windows/D3D12 scaffold inside `victory-gpu` | 🚧 why the process is still Wine |
| Execution layer (ordering, waits, how work is cut into command buffers) | 🚧 being closed out |
| Picture correctness | 🚧 heads missing in some shots, stale textures, ray tracing off |
| Series S boot, both display planes | ⏳ required before the default profile changes |
| Ray tracing | ⏳ after the native host; the structure builder deadlocks today |
| Safety (fuse, clamps, loop budgets, stop word, hang watch) | ✅ |
| Automatic face check of every game run | ✅ |
| Playable | ❌ |

Crates and the call path: [docs/architecture.md](docs/architecture.md). The execution-layer design, with what is still only a design: [docs/metal-architecture-v2.md](docs/metal-architecture-v2.md).

## Plan

Stages in order. Each one says what it gives when it's done. The Metal backend we have stays; we port a module only when this tree does not have it yet.

1. **Close the execution layer** *(in progress)*
   - Never run GPU work before its wait is met.
   - Give every game queue its own line, so one waiting queue can't block the others.
   - Never block the game's thread at submission.
   - Report waits that can never be met, instead of forcing them through.
   - Wait for GPU-produced values on the GPU.
   - Cut command buffers only where the CPU must see a result: from ~1,500 to under 150 a frame.

   *When done:* the frame time comes down toward the GPU's own work, and the random wrong pictures and hangs that come from out-of-order work are gone at the root. Deep tuning of the Wine timeline stops here.

2. **Picture, shaders, a Series S boot, and smaller Macs**
   - Port picture and shader fixes that other GPL projects have already verified (faces, the minimap, present, far jumps).
   - Cache shader analysis, so a cold translate is minutes and not half an hour.
   - Keep compiled pipelines in a Metal binary archive, so the second launch does not compile them again.
   - Make `--console series-s` reach the 3D world and draw both display planes (scene and UI). A 720p upscaler divide-by-zero is one known blocker.
   - Bound GPU memory so a 16 GB or 32 GB Mac does not get killed.

   *When done:* characters whole, faces right, sunlight where the shaders already know how to draw it; Series S is a profile we can actually run; the second launch does not sit in the compiler.

3. **Native host, same renderer**
   - Take the Windows/D3D12 scaffold out of `victory-gpu` and build it as a macOS library.
   - Keep `victory-metal`, the Metal backend and `victorymetal`. The native build loads `libvictorymetal.dylib` instead of the Wine unixlib.
   - Native window, input and audio, and the console libraries that are still Windows-only (memory, storage, media).
   - Bring our Rosetta masked-store fix along.

   *When done:* Wine is gone. CPU time per frame falls from about 75 ms toward 45 ms or under. The picture comes from the same renderer as today.

4. **Real indirect light**
   - Turn real bounced light on by rehydrating the game's BVH on the CPU, and time it, before writing a new builder.
   - If traversal is too heavy on an M1 Max, ship indirect probes and sun shadows first.
   - Then a native builder, checked against an offline ray walker, so dynamic characters and cars cast shadows.

   *When done:* indoor scenes and nights respond to the lights in the scene. The constant ambient stand-in is gone.

5. **MetalFX, then the Series S default**
   - Upscale 720p/900p with MetalFX Spatial. Temporal waits until the game's motion vectors are actually available.
   - Only then change the default profile from Series X to Series S + MetalFX. `--console series-x` stays, for comparison.
   - Drop bounds-checking only on shaders that have been shown not to go out of range.

   *When done:* on an M1 Max with 64 GB, **5–7 fps** with real indirect light, a 30-minute run, no crash and no out-of-memory. A 16 GB or 32 GB Mac stays up.

6. **Fully native**
   - Recompile the game's code to arm64 ahead of time. Rosetta stays until that path is at least as fast and does not add crashes.
   - Move the renderer into its own arm64 process, so a GPU fault does not take the game down.
   - Later, look at compiling shaders straight to Metal and skipping Apple's converter. That does not gate the fps bar above.

How we work: every change goes into the default code path and the old path is deleted once verified; no new on/off switches. The default quality profile is the exception, and it stays Series X until stage 5. Every game run is checked automatically for faces at full size against known-good shots. Game runs are few, bounded (≤300 s) and supervised.

## Where it is headed

The renderer is already Metal, and every Mac this runs on is already arm64. That is why the later machines are in scope at all: once Wine is gone and the game itself is arm64, the same backend is what an iPad or an iPhone would run. Nothing in this section is a build you can launch today. The diagram is the order, not a calendar.

```mermaid
flowchart LR
    A["Today<br/>Mac · Wine · Rosetta<br/>Series X · ~1 fps"] --> B["Native Mac<br/>this Metal renderer<br/>no Wine"]
    B --> C["Playable bar<br/>Series S + MetalFX<br/>5–7 fps on M1 Max"]
    C --> D["Pure arm64<br/>game code included"]
    D --> E["iPad"]
    E --> F["iPhone"]
```

| Machine | What it is for |
| --- | --- |
| M1 Max, 64 GB | Where the project is developed. The bar is **5–7 fps**, real indirect light, no Wine, a 30-minute run |
| 16 GB and 32 GB Apple Silicon Macs | Must stay up. Series S at 720p or 900p, then MetalFX, is the profile aimed at them |
| M3 Max, M4 Pro, M4 Max, M5 | The same path, with more GPU and more memory bandwidth. Not measured yet. The bar should feel easiest here |
| Any Apple Silicon Mac, pure arm64 | After the native host. The game code is recompiled to arm64. Rosetta stays until that path is at least as fast and adds no new crashes |
| iPad | After pure arm64 on the Mac. iPadOS has Metal and arm64, and it has neither Rosetta nor Wine, so it waits until the Mac path needs neither. The dump is about 209 GB, so memory and storage decide whether a given iPad can hold it |
| iPhone | The same direction, after iPad. Less memory, less thermal room, less storage. A goal, not a dated milestone |

These rows are the aim. They are not a benchmark, and the old 20–30 fps table in [docs/performance-outlook.md](docs/performance-outlook.md) is a retired prediction.

## Building and running on macOS

Today's run is the Wine build, Series X. The native host is not the way you launch yet.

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
Use `--console series-x`. Series S is not the default, and it does not boot reliably yet. Always pipe through `2>&1 | tee`: under Wine, redirecting with `>` drops the console output. Re-run the warm after updating: any translator change invalidates the shader cache, and a cold cache means long black stalls. `scripts/run-mac.sh` and the shader warm-up hold the display awake with `caffeinate`, and the Metal unix library keeps the Wine process out of App Nap.

### A few useful variables
| Variable | Effect |
| --- | --- |
| `VICTORY_METAL=0` | Build the frame on the leftover D3D12 host scaffold instead of the Metal backend |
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
No CPU emulator of our own. The game's x86-64 code runs through Rosetta 2. MetalVI implements the console's system libraries (high-level emulation), recompiles the console GPU's shaders, and renders D3D12.X through its own Metal backend.

**How is it different from other Mac ports?**
- The Wine + D3DMetal 4.0 ports (Halfwave and others) are further along today: about 2–3 fps on an M1 Max with a lit, playable prologue. They stand on Apple's closed D3DMetal, which can't leave Wine or Rosetta and whose bugs can't be fixed from outside.
- Native ports (Maré, Leonida Native and others) drop Wine entirely. The best of them is the fastest on this hardware, and the pace we are building toward.
- MetalVI already has its own D3D12.X → Metal renderer and zero-copy memory. The next architectural step is to run that renderer in a macOS process, not to swap it for someone else's backend. We track the others on [MetalWatch VI](https://metalwatch-vi.github.io/).

**Why Series X, if the target is Series S?**
Series X is what boots today. Series S and Series X differ in display planes, the upscaler and render-target sizes, and Series S does not yet stay in the 3D world here. The chosen default is Series S at 720p or 900p, upscaled with MetalFX, because that is the profile an M1-class GPU can actually approach. The default switches only after Series S boots with both planes and MetalFX is in the present path. `--console series-x` remains for comparison. Until then, do not change the default.

**Why are there no screenshots here?**
Screenshots are derived from the game, and the repository's [asset policy](docs/asset-policy.md) keeps everything derived from the game out of it. Rockstar's policy on posting its material also lists footage that promotes ports among what it takes down, and a takedown against this repository would hit all of it. The current state is described in words instead.

**Where do I get the game files?**
From a copy you own, dumped by you. We can't help with obtaining game files, and issues or PRs that share or link them will be closed.

**Will it run on an iPad or an iPhone?**
Not in any build that exists. The road there is the one in [Where it is headed](#where-it-is-headed): native Mac, then the 5–7 fps bar, then pure arm64, then iPad, then iPhone. iPadOS and iOS have no Rosetta and no Wine, so they cannot start until the Mac path has already dropped both.

## Contributing

Contributions from people **and AI coding agents** are welcome. Work is split into small, objectively checkable tasks (pure functions with tests, byte-exact GPU-vs-CPU comparisons, native Metal probes, frame-package replays), so a contribution can be verified without the game.
- Never commit anything from the game, including screenshots. `cargo xtask policy` and the pre-commit hook enforce this (see `docs/asset-policy.md`).
- Change the default behaviour rather than adding an opt-in switch. The console profile is the exception: it stays Series X until Series S boots and MetalFX is connected.
- Include how you verified a change (commands and output) in your PR.
- GPU tests without the game, on a Mac with victorymetal installed: `scripts/macos/build-fixtures.sh` builds the test shaders from `tests/fixtures/shaders` (once), and `scripts/macos/gpu-tests.sh --ignored` runs every Metal test in a process of its own.
- Host checks that need neither Wine nor the game: `scripts/macos/host-guards-test.sh`.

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
- **[fxceless/victory-fork](https://github.com/fxceless/victory-fork)**: the fork MetalVI branched from.
- **`LakshanSivakumar/Native-Victory-macOS`**: platform and native loader code ([import record](https://github.com/Aoody743/MetalVI/commit/a7c8789)).
- **[MetalVI contributors](https://github.com/Aoody743/MetalVI/graphs/contributors)**, including RawCannedSushi and Apokalypser.

The [full credits and source list](docs/credits.md) separates work in this tree from prospective ports and research references.

Earlier versions of this README: [2026-12-01](docs/archive/README-2026-12-01.md) · [2026-11-29](docs/archive/README-2026-11-29.md) · [2026-11-27](docs/archive/README-2026-11-27.md).

---

## AI development workflow

```mermaid
flowchart TB
    subgraph P["Planning layer"]
        direction LR
        A["GPT-6 Astra"]
        C["Claude Opus 5.5"]
        G["Gemini 4 Neon"]
    end
    A --> T["One task card<br/>Scope · sources · acceptance"]
    C --> T
    G --> T
    T --> E["Execution layer<br/>DeepSeek V4 Flash · dedicated branch"]
    K["Project constraints<br/>Verify licences · no game-derived files<br/>Keep the renderer and GPU fuse<br/>No permanent switches or early profile change<br/>Supervised runs, one at a time, ≤300 s"] --> E
    E --> V["Verification<br/>macOS + Windows builds · offline checks first"]
    V -->|Pass| M["Maintainer review<br/>Diff · test results · merge decision"]
    V -->|Fail| F["Return evidence<br/>Stop after two attempts at the same blocker"]
    F -.-> T
    classDef plan fill:#ffe7ec,stroke:#db647e,color:#341b2a
    classDef exec fill:#eadfff,stroke:#8953d1,color:#251838
    classDef gate fill:#e9edf4,stroke:#8793a8,color:#202834
    class A,C,G plan
    class E exec
    class T,K,V,M,F gate
```

This is the development workflow, not part of the runtime. `deepseek-v4-flash` is the project's execution-model label; DeepSeek lists it as a legacy alias for V4.1 Flash on its [hosted API](https://api-docs.deepseek.com/).

<sub>Keywords: GTA 6 Mac, GTA VI macOS, Grand Theft Auto VI Apple Silicon, M1 M2 M3 M4 M5, Metal backend, D3D12.X, Metal Shader Converter, Xbox Series X|S compatibility layer, RDNA2 shader recompiler, Rosetta 2, pure arm64, iPad, iPhone, zero-copy unified memory, native macOS host, open source.</sub>
