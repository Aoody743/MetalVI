# Performance outlook and device compatibility (prediction)

> **Retired prediction.** Written 2026-11-27, moved out of the README on 2026-11-29. The numbers below assume the v2 execution design is finished, the picture is correct, and the Series S profile is used. They are not a measurement, and they are not the plan.
>
> As of 2026-12-01 the committed bar is in the [README](../README.md): **5–7 fps** on an M1 Max with real indirect light, no Wine, and no out-of-memory kill on a 16 GB or 32 GB Mac. Runs today still use Series X (about 0.8–1.8 fps). Series S at 720p/900p with MetalFX becomes the default only after Series S boots and MetalFX presents. Read the tables as the old estimate. They sit far above what has been measured.

> **Everything below is a prediction, not a measurement.** The only measured machine is an M1 Max. The 1.2–2.5 fps figure is the 2026-11-27 average; the README has the current one.

### Where the overhead comes from (compared with the console running natively)

| Source | Today | Predicted after v2 | Basis |
| --- | --- | --- | --- |
| Rosetta 2 running the title's x86-64 code | ~70–80% of native on scalar code, ~50% on AVX2-heavy code | Unchanged (only leaving Rosetta helps) | Public data and our CPU measurements |
| Wine sync and syscalls | ~15% kernel time with msync; workers wait 59–88% of the time | Further wait-path work, limited headroom | Thread-wait sampling |
| Console instructions and masked stores | Traps 21k/s → 1.1k/s | Near zero | Measured |
| Memory copies and hashing | Buffers zero-copy; 2.4 GB of old shadow copies and per-frame hashing remain | 0 for buffers; textures detiled on the GPU for dirty regions only, a few ms per frame | Old route measured 3–6 s per frame |
| CPU/GPU lockstep, single queue | Frame ≈ CPU + GPU | Overlapped: frame ≈ max(CPU, GPU) | Architecture |
| Backend encoding | Single thread, on the submit path | 3–6 ms CPU per frame, off the critical path | Estimate from ~2,300 draws plus mesh dispatches per frame |
| Shader translation (RDNA2 → DXIL → Metal) | Estimated 1.5–3× ALU, plus safety instrumentation | Estimated 1.3–2× for verified pipelines | **Not measured**; one of the biggest unknowns |
| Ray tracing (RDNA2 BVH instructions in software) | Just starting to run; correctness unknown | Unknown, possibly heavy | Not measured |
| Render-target bandwidth (TBDR) | Untuned, frequent pass breaks | On par with or better than immediate-mode rendering | Architecture |

### Ceiling prediction (M1 Max, Series S profile)

- Frame rate ≈ min(CPU rate, GPU rate), capped by the game's own 30 fps.
- **CPU:** a cutscene ran at 33 ms (30 fps) between stalls; a separate CPU-only measurement gave 46–52 ms (~20 fps). So the CPU ceiling is about **20–30 fps**, depending on the scene.
- **GPU:** 10.4 TFLOPS divided by 1.5–3× translation overhead leaves 3.5–7 effective TFLOPS, roughly a Series S (4 TFLOPS). So the GPU side is about **26–30 fps**.
- **Prediction:** **20–30 fps** in most scenes once finished, and **15–20 fps** in heavy scenes such as driving through the city. A locked 30 fps across the whole game is unlikely. Confidence is low to medium; it hinges on the measured costs of shader translation and ray tracing.

### Device compatibility prediction (after v2, Series S profile)

| Mac (base configuration) | CPU | GPU (approx. FP32) | Memory | Prediction | Verdict |
| --- | --- | --- | --- | --- | --- |
| M1 / M2 (8–10-core GPU) | 4P+4E | 2.6–3.6 TF | 8–24 GB | < 15 fps | ❌ not recommended |
| **Base M1 Pro MacBook Pro** (8-core CPU / 14-core GPU / 16 GB) | 6P+2E | ~4.6 TF, 200 GB/s | 16 GB, tight | 15–20 fps with lower resolution or MetalFX; possible stutter from memory pressure | ⚠️ runs, not smooth |
| M3 (10-core GPU) | 4P+4E | ~3.6 TF, 100 GB/s | 8 GB unsupported; 16/24 GB | 12–20 fps with MetalFX | ⚠️ marginal |
| M4 (10-core GPU) | 4P+6E | ~4.3 TF, 120 GB/s | 16 GB and up | 15–25 fps with MetalFX | ⚠️ lower edge of playable |
| M1 Max (24/32-core GPU) | 8P+2E | 7.8–10.4 TF, 400 GB/s | 32 GB and up | 20–30 fps | ✅ current dev machine |
| M3 Pro (14/18-core GPU) | 5–6P+6E | ~5–6.4 TF, 150 GB/s | 18 GB, tight | 20–28 fps | ✅ mostly playable |
| M4 Pro (16/20-core GPU) | 8–10P+4E | ~6.6–8.3 TF, 273 GB/s | 24 GB and up | 25–30 fps | ✅ recommended |
| M3 Max / M4 Max | 10–12P | ~14–18 TF, 300–546 GB/s | 36 GB and up | Hits the 30 fps cap in most scenes | ✅ best |

Notes:
- **Memory:** on the Series S profile the title itself uses about 7.6 GB. Add Metal texture copies, Wine, Rosetta and caches, and we expect 13–17 GB per process (about 30 GB today, because the old shadow path is still in place). So 8 GB Macs are unsupported, 16 GB Macs will swap, and **24 GB or more is the comfortable range**.
- **CPU:** the title runs about 7 heavy threads. Machines with fewer than 6 performance cores tend to be CPU-bound, even with faster cores (M3, M4). M3 and M4 single-core performance is about 30–50% above M1, which is why the M4 does much better at the same core count.
- **GPU:** dynamic caching on M3/M4 may ease register pressure in translated shaders, which would help, but this is not measured. Their hardware ray tracing cannot be used directly, because the game's BVHs are in AMD's format; rebuilding Metal acceleration structures is a long-term option.
- **MetalFX upscaling** is the main lever for lower-end Macs: render at a lower resolution, then upscale the output.
- **System and disk:** macOS 15 or later (`MTLResidencySet` requires it) and Rosetta 2. The game dump is about 209 GB, plus caches, so 256 GB machines can't hold it.

