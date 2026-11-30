# 环境开关参考（VICTORY_*）

> 由 `metal-backend/tools/switches.py` 自动生成；扫描基线：`65aac98 (65aac98c035ecb85954106b61c633780975c4b61)`。
> 本表只做静态源码扫描：未设置时的默认值依据代码模式推断，推断不出的条目标记为“未判定”，需人工核对。注释/语义取自开关所在位置上方的源码注释。
> 其中 44 行的默认值和说明由 `metal-backend/tools/switches_manual.py` 手工核对过（标“手工核对”或“手工补录”）。

开关总数：**312**；按分组统计见下。脚本自身变量见文末单独一节。

## 类别（S0，2026-11-30）

按 DEV-PLAN 3.1 分类，由 `metal-backend/tools/switches_class.py` 打标签：

- **诊断**：只记录（日志、转储、抓帧、帧包），或者只在测试/回放工具里读；设置它游戏做的工作不变。
- **安全**：限制出错的范围（熔断、钳位、预算、看门狗、停止上限、保护）。
- **行为**：选择另一条代码路径、另一种语义或调参。括号里是作用的路径：`metal`（默认的 Metal 路径）、`translator`（着色器翻译）、`runtime`（加载器、内存、音频、管线、帧）、`d3d12`（D3D12/D3DMetal 主机路径，Metal 为默认时不生效）、`debug`（为定位故障改变执行，不用于正式运行）。
- **配置**：输入输出的位置（目录、文件、按键）和启动器参数。

| 类别 | 数量 |
|---|---|
| 诊断 | 120 |
| 安全 | 37 |
| 配置 | 16 |
| 行为 | 139 |
| 　行为（metal） | 45 |
| 　行为（translator） | 15 |
| 　行为（runtime） | 14 |
| 　行为（d3d12） | 58 |
| 　行为（debug） | 7 |

默认路径上真正起作用的行为开关（metal + translator + runtime）：**74** 个，见下表。`d3d12` 的 58 个只在 D3D12 主机路径上起作用，那条路径整体退役时一起删除。

| 开关 | 路径 | S3 之后能不能删 |
|---|---|---|
| `VICTORY_AMBIENT` | metal | 默认关的画面替身；S5 光追有结果后删除。 |
| `VICTORY_BVH_BUILDER` | metal | 旧名，S5 时和 RT_BUILDER 合并删除。 |
| `VICTORY_CUT_WRITES` | metal | 默认关的实验；S3 后删除。 |
| `VICTORY_METAL_ARCHIVE_SAVE_EVERY` | metal | 调参；可固定。 |
| `VICTORY_METAL_ARCHIVE_SAVE_SECS` | metal | 调参；可固定。 |
| `VICTORY_METAL_BATCH_WIRING` | metal | 默认关的实验；S3 后删除。 |
| `VICTORY_METAL_CPU_CUTS` | metal | 跟随 Metal 默认；D3D12 路径删除时一起删。 |
| `VICTORY_METAL_CUT_EVERY_PASS` | metal | S3b 后删除。 |
| `VICTORY_METAL_DISPATCH_SEGMENTS` | metal | S3 后看 6b82 是否还需要分段；需要就固定。 |
| `VICTORY_METAL_ENCODER_FENCE` | metal | S3b：按语义排序后删除。 |
| `VICTORY_METAL_EVENT_CHAIN` | metal | S3b：按语义排序后删除。 |
| `VICTORY_METAL_EXEC_CHUNK_OPS` | metal | S3b 后删除（粒度由新结构决定）。 |
| `VICTORY_METAL_EXEC_COMPUTE` | metal | S3 后删除（时间线只有一种形式）。 |
| `VICTORY_METAL_EXEC_DRAW` | metal | S3 后删除。 |
| `VICTORY_METAL_EXEC_SEGMENTS` | metal | S3b 粒度重做后由新结构取代，删除。 |
| `VICTORY_METAL_FENCE_CHAIN` | metal | S3b：按语义排序后删除。 |
| `VICTORY_METAL_GPU_DETILE_MIN_KB` | metal | 调参；可固定。 |
| `VICTORY_METAL_INDIRECT_LEARN` | metal | S6 前定默认，之后删除开关。 |
| `VICTORY_METAL_INDIRECT_RECTS` | metal | 默认关的实验；可删除。 |
| `VICTORY_METAL_INDIRECT_UNCUT` | metal | 风险配置；S3 后决定转默认或删除。 |
| `VICTORY_METAL_INFLIGHT` | metal | S3 后保留为调参或固定，倾向固定。 |
| `VICTORY_METAL_MEMORY_VIEWS` | metal | 调参（视图数）；S4 后固定。 |
| `VICTORY_METAL_MIRROR_EVICT` | metal | 默认关；S4 前定。 |
| `VICTORY_METAL_MIRROR_IDLE_FRAMES` | metal | 调参；S4 后固定。 |
| `VICTORY_METAL_PACK_HEAVY_US` | metal | S6 调参；S3 后可固定。 |
| `VICTORY_METAL_PACK_MS` | metal | S6 调参；S3 后可固定。 |
| `VICTORY_METAL_PASS_DISPATCHES` | metal | S3b 后删除（命令缓冲粒度重做）。 |
| `VICTORY_METAL_PASS_MERGE_DRAWS` | metal | 调参；S3b 后固定。 |
| `VICTORY_METAL_PASS_MERGE_SLOW_MS` | metal | 调参；S3b 后固定。 |
| `VICTORY_METAL_PREBUILD_THREADS` | metal | 调参；可保留为性能参数。 |
| `VICTORY_METAL_PREBUILD_WAIT_MS` | metal | 调参；可固定。 |
| `VICTORY_METAL_PREP_EAGER` | metal | 默认关的旧实验；现在就可以删除。 |
| `VICTORY_METAL_PREWIRE_SECTIONS` | metal | 默认开；验证过可删（S0 未删：和驻留/卡死排查相关，留待 S3）。 |
| `VICTORY_METAL_RECTS` | metal | 实验（矩形画成三角形）；可删除。 |
| `VICTORY_METAL_SLOT_CACHE` | metal | 跟随时间线默认；S3 后删除。 |
| `VICTORY_METAL_TARGET_SNAPSHOT` | metal | 默认关；S1 判据可以验证后定。 |
| `VICTORY_METAL_TEXTURE_RECHECK_MB` | metal | 调参；S4 纹理版本模型后删除。 |
| `VICTORY_METAL_TEXTURE_RECHECK_MS` | metal | 调参；S4 纹理版本模型后删除。 |
| `VICTORY_RT_BUILDER` | metal | S5 门槛前保留（风险配置）。 |
| `VICTORY_RT_RESOLVE` | metal | 跟随 RT_BUILDER；S5。 |
| `VICTORY_TEXTURE_BACK` | metal | 写回开关（默认按格式白名单）；S4 后定。 |
| `VICTORY_WAIT_ASK` | metal | 默认关；S3 后删除。 |
| `VICTORY_ASK_ONCE` | runtime | 默认开；可删。 |
| `VICTORY_COMMITTED_QUERY` | runtime | 默认关；可删。 |
| `VICTORY_COPY_ASK` | runtime | 默认关；可删。 |
| `VICTORY_COPY_MODE` | runtime | 实验；可删。 |
| `VICTORY_DIRECT_WRITES` | runtime | 默认开；可删。 |
| `VICTORY_FAULT_TRACKING` | runtime | 跟随平台（Rosetta 下关）；保留为平台判断，去掉环境变量。 |
| `VICTORY_LATE_WAIT` | runtime | 默认关；运行时计时，和 S3 无关，可删。 |
| `VICTORY_LATE_WAITS` | runtime | 默认关；运行时计时，和 S3 无关，可删。 |
| `VICTORY_MAPPED_BY_PAGE` | runtime | 默认关；可删。 |
| `VICTORY_PIPELINE_GRAPHICS_GATE_MS` | runtime | 调参；可固定。 |
| `VICTORY_PIPELINE_WAIT_MS` | runtime | 调参；可固定。 |
| `VICTORY_RANGE_REMAP` | runtime | 默认关，启动脚本设 0；可删。 |
| `VICTORY_UNWATCHED_FRAMES` | runtime | 调参；D3D12 路径删除时一起删。 |
| `VICTORY_XMEM_PERSISTENT` | runtime | 默认开；启动脚本还设置它，先改脚本再删。 |
| `VICTORY_F16_NEAREST` | translator | 默认关（在缓存键里）；可删，需重新预热。 |
| `VICTORY_FIRSTLANE_OWN` | translator | 默认关的捷径；可删。 |
| `VICTORY_GROUP_BASE_2D` | translator | 默认关（在缓存键里）；确认后删除，需重新预热。 |
| `VICTORY_GROUP_SYNC` | translator | 屏障形式选择；默认值验证过，保留一个调试值或删除。 |
| `VICTORY_LDS_START` | translator | 默认开，翻译器测试用作对照；S1 判据后可删。 |
| `VICTORY_MESH_CLIP_DISCARD` | translator | 默认关的替代；可删。 |
| `VICTORY_MESH_OUTPUT_STRICT` | translator | 默认关（在缓存键里）；可删，需重新预热。 |
| `VICTORY_MESH_OUTPUT_TRIM` | translator | 检查模式；可删。 |
| `VICTORY_SHADER_OPT` | translator | 定位翻译/清理故障用；可保留为调试。 |
| `VICTORY_STRICT_JOINS` | translator | 默认关（在缓存键里）；可删，需重新预热。 |
| `VICTORY_WATER_TILE_SLOTS` | translator | 默认关；upstream-scan 的重写合入时删除。 |
| `VICTORY_WAVE_HALF_SYNC` | translator | 默认开（在缓存键里，测试用作对照）；S1 后可删，需重新预热。 |
| `VICTORY_WAVE_LOOP_EXITS` | translator | 默认开，GPU 复现测试用 =0 对照；S1 后可删。 |
| `VICTORY_WAVE_SKIP_LOOPS` | translator | 默认关；可删。 |
| `VICTORY_WAVE_WIDE` | translator | 默认开（在缓存键里）；可删，需重新预热。 |

## 分组计数

| 分组 | 数量 |
|---|---|
| Metal | 178 |
| shaders | 34 |
| audio | 5 |
| diagnostics | 46 |
| memory | 19 |
| loader | 7 |
| formats | 2 |
| config | 6 |
| host-gpu | 11 |
| other | 1 |

## Metal

| name | 类别 | 未设时默认值 | 作用 | file:line | 来源 |
|---|---|---|---|---|---|
| `VICTORY_VIEW_LIMIT` | 诊断 | 未设置：分支跳过（可选路径，不启用） [if let Ok/Some] | `VICTORY_VIEW_LIMIT=<null slot>`: translate as on a host whose view heap is capped | apps/victory/src/main.rs:174 | direct |
| `VICTORY_METAL` | 配置 | 未设置：None（可选） [.ok()] | `victory warm`: fills the caches a run reads (`Command::Warm`). | apps/victory/src/translate.rs:331 | direct |
| `VICTORY_METAL_PREWIRE_SECTIONS` | 行为（metal） | 未设置：None / 空（可选） [bare read] | Persistent views of physical-page sections the runtime made, to be wired whole at the next safe point. On by default (`VICTORY_METAL_PREWIRE_SECTIONS=0` turns it off): every stuck exit came from wiring during play, and this leaves one wi… | crates/victory-gpu/src/backend/metal.rs:136 | direct |
| `VICTORY_METAL_REWRAP` | 安全 | 未设置：关闭（=1 开启） [is_some/ok_and(v == "1")] | Counts mapping changes. Recorded Metal lists can still contain old GPU addresses, so the post-map notification cannot safely re-wrap memory. | crates/victory-gpu/src/backend/metal.rs:201 | direct |
| `VICTORY_METAL_TRACE_LOOP_COUNTS` | 诊断 | 未设置：None / 空（可选） [bare read] | A title barrier (or the start of its list, or a command that orders like one) comes between this dispatch and the one recorded before it. The execution timeline encodes dispatches without one concurrently; [`MetalBackend::run`] puts a ba… | crates/victory-gpu/src/backend/metal.rs:320 | direct |
| `VICTORY_METAL_AUTO_BUDGET` | 安全 | 未设置：关；`1`：开 | 按 Metal 建议的工作集大小自动设预接入和按需 span 的上限（#8）。默认上限不变。（手工核对） | crates/victory-gpu/src/backend/metal.rs:781 | direct |
| `VICTORY_METAL_PREWIRE_CAP_MB` | 安全 | 未设置：32768（自动预算时按设备算） | 整段预接入的上限（MiB）。（手工核对） | crates/victory-gpu/src/backend/metal.rs:789 | closure |
| `VICTORY_METAL_SPAN_CAP_MB` | 安全 | 未设置：6144（自动预算时按设备算） | 按需 span 的上限（MiB）；超出的新 span 被拒，可能丢 draw。（手工核对） | crates/victory-gpu/src/backend/metal.rs:796 | closure |
| `VICTORY_METAL_PASS_DISPATCHES` | 行为（metal） | 未设置：4 [unwrap_or] | Compute goes out a few dispatches per command buffer. Wait before submitting the next buffer so a failure or fuse trip cannot leave more of this batch queued. One command buffer of seconds of compute kept the window server from the GPU u… | crates/victory-gpu/src/backend/metal.rs:1291 | direct |
| `VICTORY_METAL_SPLIT` | 行为（debug） | 未判定：走 match 默认分支，需人工核对 [match/as_deref] | `VICTORY_METAL_SPLIT=1`: every pass in a command buffer of its own, waited for, so a GPU fault names the pass that made it. `VICTORY_METAL_SPLIT=rects`: split only batches that contain an indirect rectangle draw (`geometry.is_some()`). | crates/victory-gpu/src/backend/metal.rs:1322 | direct |
| `VICTORY_METAL_USED_VMSC` | 诊断 | 未设置：None / 空（可选） [bare read] | `VICTORY_METAL_USED_VMSC=<file>`: the cache file name of every compute pipeline the run made, one line each (appended). The offline archive build (`victory-warm-metal --archive <dir> --only <file>`) makes just those: about 0.5 MB of arch… | crates/victory-gpu/src/backend/metal.rs:2701 | direct |
| `VICTORY_MSC_TRY_KNOWN_CRASHES` | 行为（debug） | 未设置：关闭（=1 开启） [is_some/ok_and(v == "1")] | Compute shaders whose Metal translation Metal Shader Converter 4.0.3 crashes on (a bus error in its own optimizer, `InstCombinerImpl:: visitPHINode`, with or without bounds checks; `metal-shaderconverter` natively and under Wine alike). … | crates/victory-gpu/src/backend/metal.rs:2725 | direct |
| `VICTORY_METAL_CENSUS` | 诊断 | 未设置：关闭（=1 开启） [is_some/ok_and(v == "1")] | P2 census of vertex/pixel pipelines already accepted by the legacy host. Each stage gets standard MSC conversion on a background thread; only pipelines without a vertex input layout are tested for PSO creation. This does not exercise the… | crates/victory-gpu/src/backend/metal.rs:2847 | direct |
| `VICTORY_METAL_FUSE_MS` | 安全 | 未设置：250 | 安全熔断：一个命令缓冲的实测 GPU 时间超过它就停止提交（不要关）。（手工核对） | crates/victory-gpu/src/backend/metal.rs:3334 | direct |
| `VICTORY_AMBIENT` | 行为（metal） | 未设置：关；`constant:<强度>`：开 | RT 构建关着时 GI 为 0，这个替身在屏幕探针时间解析之后把常量光 `(1, 0.98, 0.94) × 强度` 写进 GI 纹理；RT 构建运行时自动关掉。离线回放里 0.3 让近处全黑从 85% 降到 29%，不会过曝（LIGHT2-HANDOFF.md）。（手工核对） | crates/victory-gpu/src/backend/metal_ambient.rs:57 | direct |
| `VICTORY_WATER_TILE_SLOTS` | 行为（translator） | 未设置：None（可选） [.ok()] | （注释缺失；语义需人工核对） | crates/victory-gpu/src/backend/metal_append_idiom_repro_tests.rs:275 | direct |
| `VICTORY_LDS_START` | 行为（translator） | 未设置：开启（=0 关闭） [is_none_or(v != "0")] | `lower::lds_start` on Metal: a group whose thread 0 is not live still starts its LDS as the program's own set-up leaves it. With `VICTORY_LDS_START=0` the group reads whatever the threadgroup memory held (the test then only prints what i… | crates/victory-gpu/src/backend/metal_append_idiom_repro_tests.rs:333 | direct |
| `VICTORY_METAL_ARCHIVE` | 配置 | 未设置：错误向上返回（测试/调试路径） [? propagation] | The archive file `VICTORY_METAL_ARCHIVE` asks for, if any. | crates/victory-gpu/src/backend/metal_archive.rs:30 | direct |
| `VICTORY_METAL_SYNC` | 行为（debug） | 未设置：不等于该值（默认非该分支） [== Ok("...")] | （注释缺失；语义需人工核对） | crates/victory-gpu/src/backend/metal_completion.rs:94 | direct |
| `VICTORY_METAL_DRAW` | 配置 | 未设置：None（可选） [.ok()] | Whether draws are recorded on Metal too: `VICTORY_METAL_DRAW=1`, or unset where Metal is the default path ([`super::metal_defaults`]); never without Metal compute. | crates/victory-gpu/src/backend/metal_draw.rs:45 | direct |
| `VICTORY_METAL_RECTS` | 行为（metal） | 未设置：None / 空（可选） [bare read] | `VICTORY_METAL_RECTS=triangles` (experiment): rectangles drawn as their first triangle, without MSC's geometry emulation. | crates/victory-gpu/src/backend/metal_draw.rs:55 | direct |
| `VICTORY_METAL_CAPTURE_START` | 诊断 | 未设置：0 [unwrap_or] | Every Metal render target this many presents is read back to `VICTORY_METAL_CAPTURE_DIR` (`VICTORY_METAL_CAPTURE_EVERY`, 0: never). | crates/victory-gpu/src/backend/metal_draw.rs:763 | direct |
| `VICTORY_METAL_CAPTURE_EVERY` | 诊断 | 未设置：0 [unwrap_or] | Every Metal render target this many presents is read back to `VICTORY_METAL_CAPTURE_DIR` (`VICTORY_METAL_CAPTURE_EVERY`, 0: never). | crates/victory-gpu/src/backend/metal_draw.rs:767 | direct |
| `VICTORY_METAL_TRACE_FRAMES` | 诊断 | 未设置：空字符串 / 零值 [unwrap_or_default] | Every Metal render target this many presents is read back to `VICTORY_METAL_CAPTURE_DIR` (`VICTORY_METAL_CAPTURE_EVERY`, 0: never). | crates/victory-gpu/src/backend/metal_draw.rs:772 | direct |
| `VICTORY_METAL_TRACE_PSO` | 诊断 | 未设置：None（可选路径，留空等同未设置） [filter/map optional path] | （注释缺失；语义需人工核对） | crates/victory-gpu/src/backend/metal_draw.rs:778 | direct |
| `VICTORY_METAL_CAPTURE_DIR` | 诊断 | 未设置：走 else 分支（提前返回，功能不启用） [let Ok/Some else] | Reads Metal texture `resource` back (level 0, slice 0) and writes it as a binary PPM (8-bit RGBA/BGRA formats only; others are skipped) to `<dir>/<name>.ppm`. | crates/victory-gpu/src/backend/metal_draw.rs:797 | direct |
| `VICTORY_FRAMEPKG` | 诊断 | 未设置：None（可选数值/路径，缺省走代码内默认分支） [.map optional] | ! library loads and `VM_NewGeometryPipeline` (the unix side prints its own ! breakdown to stderr: specialization of the object and mesh functions, ! the stage-in helper, the pipeline). ! ! - `VICTORY_FRAMEPKG=<dir>` (default: f941 under … | crates/victory-gpu/src/backend/metal_entry_compile_tests.rs:22 | direct |
| `VICTORY_ENTRY_LIMIT` | 诊断 | 未设置：usize::MAX [unwrap_or] | （注释缺失；语义需人工核对） | crates/victory-gpu/src/backend/metal_entry_compile_tests.rs:50 | direct |
| `VICTORY_ENTRY_LIBS` | 诊断 | 未设置：不等于该值（默认非该分支） [== Ok("...")] | （注释缺失；语义需人工核对） | crates/victory-gpu/src/backend/metal_entry_compile_tests.rs:70 | direct |
| `VICTORY_ENTRY_ARCHIVE` | 诊断 | 未设置：分支跳过（可选路径，不启用） [if let Ok/Some] | （注释缺失；语义需人工核对） | crates/victory-gpu/src/backend/metal_entry_compile_tests.rs:73 | direct |
| `VICTORY_ENTRY_SHADERS` | 诊断 | 未设置：走 else 分支（提前返回，功能不启用） [tuple else] | The pixel shaders of the package's rectangle pipelines, translated as `Shader::rect_translated` translates them (with `set_rect_primitive_varying`), from console containers in `VICTORY_ENTRY_SHADERS` (`<hash>.pixel.cdxil`, the names in t… | crates/victory-gpu/src/backend/metal_entry_compile_tests.rs:149 | direct |
| `VICTORY_METAL_EXEC_COMPUTE` | 行为（metal） | 未设置：None / 空（可选） [bare read] | Whether compute-only parts go straight into timeline command buffers (`VICTORY_METAL_EXEC_COMPUTE=0`: through `MetalBackend::run` as well). | crates/victory-gpu/src/backend/metal_exec.rs:209 | direct |
| `VICTORY_METAL_EXEC_DRAW` | 行为（metal） | 未设置：走 else 分支（提前返回，功能不启用） [tuple else] | Whether other encodable parts (draws, clears, copies) go into timeline command buffers too (`VICTORY_METAL_EXEC_DRAW=0`: through `MetalBackend::run`). | crates/victory-gpu/src/backend/metal_exec.rs:217 | direct |
| `VICTORY_METAL_EXEC_SEGMENTS` | 行为（metal） | 未设置：1；数字：上限（最大 256） | 一个时间线命令缓冲最多装几段。大于 1 时，同一队列上连续的 compute 段共用一个命令缓冲（每段一个编码器，用队列 fence 排序，约 25 µs），不再每段付一次约 300 µs 的提交/事件等待/完成往返。带信号或底端写入的段仍结束命令缓冲；draw 闭包和 host 工作仍各自独占；后面的段只有等待已满足才并入；GPU 时间估计和组数预算照旧切分。（E2 第一步，手工补录） | crates/victory-gpu/src/backend/metal_exec.rs:248 | direct |
| `VICTORY_METAL_EXEC_CHUNK_OPS` | 行为（metal） | 未设置：256 [unwrap_or] | Ops per command buffer through [`general_segments`] (`VICTORY_METAL_EXEC_CHUNK_OPS`, default 256; 0: no count limit). V0 R3 encoded one batch of 4,772 ops for 2.8 s as one unit: no GPU work could start before the whole batch was encoded.… | crates/victory-gpu/src/backend/metal_exec_compute.rs:519 | direct |
| `VICTORY_METAL_MEMORY_VIEWS` | 行为（metal） | 未设置：1024（1024..=16384，启动时读一次） | 按地址访问游戏内存时可编号的视图数（每个视图堆都按它分配槽位）。RT 构建在 1024 个时很快用完并被关掉；2048 时一局用了 1314 个。（手工核对） | crates/victory-gpu/src/backend/metal_memory.rs:41 | direct |
| `VICTORY_METAL_MIRROR_EVICT` | 行为（metal） | 未设置：不等于该值（默认非该分支） [== Ok("...")] | （注释缺失；语义需人工核对） | crates/victory-gpu/src/backend/metal_mirrors.rs:37 | direct |
| `VICTORY_METAL_BATCH_WIRING` | 行为（metal） | 未设置：不等于该值（默认非该分支） [== Ok("...")] | （注释缺失；语义需人工核对） | crates/victory-gpu/src/backend/metal_mirrors.rs:42 | direct |
| `VICTORY_MSC_CHECK_F64` | 诊断 | 未设置：关闭（=1 开启） [is_some/ok_and(v == "1")] | The settings a Metal run translates with (`victory_gpu::host`); with doubles left on (`VICTORY_MSC_CHECK_F64=1`) MSC aborts on the wave sums of doubles in 6871/926c/a101/5dc3/6f22. | crates/victory-gpu/src/backend/metal_msc_check_tests.rs:19 | direct |
| `VICTORY_MSC_CHECK` | 诊断 | 未设置：空字符串 / 零值 [unwrap_or_default] | The settings a Metal run translates with (`victory_gpu::host`); with doubles left on (`VICTORY_MSC_CHECK_F64=1`) MSC aborts on the wave sums of doubles in 6871/926c/a101/5dc3/6f22. | crates/victory-gpu/src/backend/metal_msc_check_tests.rs:22 | direct |
| `VICTORY_METAL_PACKAGE_SECONDS` | 诊断 | 未设置：None（可选） [.ok()] | `VICTORY_METAL_PACKAGE_FRAME` and friends, read once. | crates/victory-gpu/src/backend/metal_package.rs:861 | direct |
| `VICTORY_METAL_PACKAGE_FRAME` | 诊断 | 未设置：关闭（存在即开启） [is_some()] | `VICTORY_METAL_PACKAGE_FRAME` and friends, read once. | crates/victory-gpu/src/backend/metal_package.rs:862 | direct |
| `VICTORY_METAL_PACKAGE_DIR` | 诊断 | 未设置：None / 空（可选） [bare read] | `VICTORY_METAL_PACKAGE_FRAME` and friends, read once. | crates/victory-gpu/src/backend/metal_package.rs:871 | direct |
| `VICTORY_METAL_PACKAGE_CAP_MB` | 诊断 | 未设置：4096 [unwrap_or] | （注释缺失；语义需人工核对） | crates/victory-gpu/src/backend/metal_package.rs:872 | direct |
| `VICTORY_METAL_PACKAGE_FROM_RUN` | 诊断 | 未设置：None（可选） [.ok()] | （注释缺失；语义需人工核对） | crates/victory-gpu/src/backend/metal_package.rs:873 | direct |
| `VICTORY_METAL_PACKAGE_TRIGGER` | 诊断 | 未设置：关 | `<路径>`（同时要设 `VICTORY_METAL_PACKAGE_SECONDS`，任意值，被它取代）：该文件出现后第一次 present 之后的第 2 帧被录成帧包。序章镜头在各局里的时间差几十秒（char3Q 在 3D 后 77 s 是云，char3P 67 s 是对白），所以由看着游戏内截图的人在镜头出现时建文件。（手工补录，char-3） | crates/victory-gpu/src/backend/metal_package.rs:916 | direct |
| `VICTORY_METAL_PACKAGE_SECONDS_FROM` | 诊断 | 未设置：`VICTORY_METAL_PACKAGE_SECONDS` 从后端第一次提交算起 | `3d`：从第一个慢帧（第 300 帧以后、离上一帧 ≥500 ms 的 present，即 3D 开始）算起；序章对白跟着音频走，同一镜头在 3D 开始后的时间稳定（amb1/char2A/char2B：62–68 s）。（手工补录，char-2） | crates/victory-gpu/src/backend/metal_package.rs:928 | direct |
| `VICTORY_METAL_PACKAGE_HEAP_TEXTURES` | 诊断 | 未设置：开（`used` 关，回到旧行为） | 录帧包时，视图堆里没有被任何 op 在 CPU 上解析过的槽（着色器按索引取的贴图，比如角色材质）指向的纹理也录进包：每张只录一次（帧内后来的改动不跟），从小到大，最多 `VICTORY_METAL_PACKAGE_REACH_MB`（6144）MB，放不下的跳过（`heap_reach_skipped`），不让录制停下。以前这些全被堆过滤掉，重放 albedo 全黑（f989：35,456 个堆视图没有纹理）。磁盘检查改为 cap + reach cap + 5 GiB。（手工补录，char-3） | crates/victory-gpu/src/backend/metal_package.rs:1054 | direct |
| `VICTORY_METAL_PACKAGE_REACH_MB` | 诊断 | 未设置：6144 | `VICTORY_METAL_PACKAGE_HEAP_TEXTURES` 录的那部分纹理的字节上限（MB），在 `VICTORY_METAL_PACKAGE_CAP_MB` 之外。（手工补录，char-3） | crates/victory-gpu/src/backend/metal_package.rs:1056 | direct |
| `VICTORY_METAL_PACKAGE_TEXCHECK` | 诊断 | 未设置：关 | `1`：录帧包时把每张标题填充的纹理在 Metal 里的内容和当时的标题内存（按同样的方式去 tile）逐 mip/slice 比较，写到包旁边的 `textures.check`（same / diff:% / nomem）。（手工补录，char-2） | crates/victory-gpu/src/backend/metal_package_draw.rs:1341 | direct |
| `VICTORY_FRAMEPKG_STOP_AFTER` | 诊断 | 未判定：经本地 helper 读取，默认值见 helper 实现 [helper-arg] | From the switches named in the module comment (`get` reads one). | crates/victory-gpu/src/backend/metal_package_inspect.rs:127 | helper |
| `VICTORY_FRAMEPKG_STEP` | 诊断 | 未判定：经本地 helper 读取，默认值见 helper 实现 [helper-arg] | （注释缺失；语义需人工核对） | crates/victory-gpu/src/backend/metal_package_inspect.rs:130 | helper |
| `VICTORY_FRAMEPKG_OUT` | 诊断 | 未判定：经本地 helper 读取，默认值见 helper 实现 [helper-arg] | （注释缺失；语义需人工核对） | crates/victory-gpu/src/backend/metal_package_inspect.rs:131 | helper |
| `VICTORY_FRAMEPKG_FILL` | 诊断 | 未判定：经本地 helper 读取，默认值见 helper 实现 [helper-arg] | （注释缺失；语义需人工核对） | crates/victory-gpu/src/backend/metal_package_inspect.rs:137 | helper |
| `VICTORY_FRAMEPKG_ALIAS` | 诊断 | 未判定：经本地 helper 读取，默认值见 helper 实现 [helper-arg] | （注释缺失；语义需人工核对） | crates/victory-gpu/src/backend/metal_package_inspect.rs:148 | helper |
| `VICTORY_FRAMEPKG_REPEAT` | 诊断 | 未判定：经本地 helper 读取，默认值见 helper 实现 [helper-arg] | （注释缺失；语义需人工核对） | crates/victory-gpu/src/backend/metal_package_inspect.rs:154 | helper |
| `VICTORY_FRAMEPKG_REPEAT_RESTORE` | 诊断 | 未判定：经本地 helper 读取，默认值见 helper 实现 [helper-arg] | （注释缺失；语义需人工核对） | crates/victory-gpu/src/backend/metal_package_inspect.rs:162 | helper |
| `VICTORY_FRAMEPKG_RETRANSLATE` | 诊断 | 未设置：关（重放用包里录下的翻译） | 帧包重放（测试）：逗号分隔的控制台 shader 哈希；这些 compute 管线不用包里的翻译，而是用当前构建的翻译器（连同它的开关，比如 `VICTORY_GROUP_BASE_2D=1`）从 `VICTORY_FRAMEPKG_SHADERS`（默认 F85 的 shader dump，`<hash>.compute.cdxil`）重新翻译；录下的 top level 按位置（kind/space/slot）搬到新布局，新加的字保持 0，间接 dispatch 的 group base 位置用新翻译的。（手工补录，char-3） | crates/victory-gpu/src/backend/metal_package_replay.rs:425 | direct |
| `VICTORY_FRAMEPKG_SHADERS` | 诊断 | 未设置：`Z:\Users\aoody743\Documents\GTA VI\metal-backend\flash\F85\all-shaders` | `VICTORY_FRAMEPKG_RETRANSLATE` 读控制台容器的目录（Wine 路径）。（手工补录，char-3） | crates/victory-gpu/src/backend/metal_package_replay.rs:431 | direct |
| `VICTORY_FRAMEPKG_RUNS` | 诊断 | 未设置：None（可选） [.ok()] | A recorded package (`VICTORY_FRAMEPKG=<dir>`), replayed: compute only (F3). `VICTORY_FRAMEPKG_RUNS=a..b` sends only those runs to the GPU. | crates/victory-gpu/src/backend/metal_package_tests.rs:509 | direct |
| `VICTORY_METAL_ARCHIVE_TRACE` | 诊断 | 未设置：走 else 分支（提前返回，功能不启用） [let Ok/Some else] | `VICTORY_METAL_ARCHIVE` with `VICTORY_METAL_ARCHIVE_TRACE=1`: save the archive the replay's pipelines went into (a replay makes no `tick`). | crates/victory-gpu/src/backend/metal_package_tests.rs:562 | direct |
| `VICTORY_METAL_PASS_MERGE` | 诊断 | 游戏不再读（S0 起合并总是开）；只有帧包回放工具（单元测试）读：`1`/`on` 合并，其他不合并 | 回放时按游戏的方式合并同目标的 draw。游戏里合并总是开（3D 帧约 2.5 s → 1.2 s）。（手工核对） | crates/victory-gpu/src/backend/metal_pass_merge.rs:79 | direct |
| `VICTORY_METAL_PASS_MERGE_DRAWS` | 行为（metal） | 未设置：64（2..=1024） | 一个合并段最多几个 draw。（手工核对） | crates/victory-gpu/src/backend/metal_pass_merge.rs:98 | direct |
| `VICTORY_METAL_PASS_MERGE_SLOW_MS` | 行为（metal） | 未设置：25（1..=200） | 合并的命令缓冲超过这么多毫秒，合并上限减半（`a merged render pass ran long`）。（手工核对） | crates/victory-gpu/src/backend/metal_pass_merge.rs:113 | direct |
| `VICTORY_METAL_PREBUILD_THREADS` | 行为（metal） | 未设置：min(4, 核数/2)，最多 16 | 提前在后台线程构建 Metal 管线的工作线程数（3D 入口不再在游戏线程上编译）。（手工核对） | crates/victory-gpu/src/backend/metal_prebuild.rs:41 | direct |
| `VICTORY_METAL_PREBUILD_WAIT_MS` | 行为（metal） | 未设置：20_000 [unwrap_or] | What a first use waits for a pipeline being made before making its own. | crates/victory-gpu/src/backend/metal_prebuild.rs:66 | direct |
| `VICTORY_PREBUILD_LIMIT` | 诊断 | 未设置：usize::MAX [unwrap_or] | `VICTORY_FRAMEPKG=<dir>` picks the package; `VICTORY_PREBUILD_LIMIT=<n>` the first n of each kind. | crates/victory-gpu/src/backend/metal_prebuild_tests.rs:351 | direct |
| `VICTORY_METAL_PREP_EAGER` | 行为（metal） | 未设置：不等于该值（默认非该分支） [== Ok("...")] | Whether descriptor writes resolve buffer views over wrapped memory at once (`VICTORY_METAL_PREP_EAGER=1`; default: all at the next bind of the heap). Off by default since main's xmem mirrors (`8c63f49`): finding a range's home (`Chunks::… | crates/victory-gpu/src/backend/metal_prep.rs:96 | direct |
| `VICTORY_METAL_INDIRECT_RECTS` | 行为（metal） | 未设置：不等于该值（默认非该分支） [== Ok("...")] | SAFETY: inside the title's index buffer view (checked above). | crates/victory-gpu/src/backend/metal_prep_draw.rs:250 | direct |
| `VICTORY_METAL_PRESENT` | 配置 | 未设置：None（可选） [.ok()] | Whether presents go through Metal: `VICTORY_METAL_PRESENT=1`, or unset where Metal is the default path ([`super::metal_defaults`]); only with Metal draws. | crates/victory-gpu/src/backend/metal_present.rs:25 | direct |
| `VICTORY_RT_PREFIX_SUM` | 诊断 | 未设置：走 else 分支（提前返回，功能不启用） [let Ok/Some else] | （注释缺失；语义需人工核对） | crates/victory-gpu/src/backend/metal_rt_builder_tests.rs:122 | direct |
| `VICTORY_METAL_SLOT_CACHE` | 行为（metal） | 未设置：跟随执行时间线的默认（开；录帧包时和单元测试里关）；`1`：强制开；`0`：强制关 | 描述符槽已经解析、且标题没有改写它时，不再每个 dispatch 重新解析。（手工核对） | crates/victory-gpu/src/backend/metal_slot_cache.rs:43 | direct |
| `VICTORY_METAL_FRAME_SPLIT` | 诊断 | 未设置：关闭（`1`：超过阈值的帧各一行 + 每 64 帧汇总；`all`：每帧一行） [match/as_deref] | 帧时间拆分（plan v3 S3 "D"）：present 到 present 的墙钟拆成游戏 CPU、后端各桶（标题线程 `t_*`、时间线线程 `e_*`）、GPU 忙（含 EXEC=1 的时间线命令缓冲）、时间线阻塞原因（`b_*`）、residency commit 各步（`res_*`），以及按标题队列的提交计数。格式见文末“帧时间拆分日志格式”。（d-split 手工补录） | crates/victory-gpu/src/backend/metal_split.rs:75 | direct |
| `VICTORY_METAL_FRAME_SPLIT_MS` | 诊断 | 未设置：1000 [unwrap_or] | 帧时间拆分里算“停顿帧”的阈值（毫秒），超过就打 `frame split stall` 行。（d-split 手工补录） | crates/victory-gpu/src/backend/metal_split.rs:89 | direct |
| `VICTORY_METAL_TEXOWN` | 诊断 | 未设置：None / 空（可选） [bare read] | `VICTORY_METAL_TEXOWN=shadow`: the judge runs beside `refresh()`. | crates/victory-gpu/src/backend/metal_texown.rs:421 | direct |
| `VICTORY_METAL_GPU_DETILE_MIN_KB` | 行为（metal） | 未设置：4096 [unwrap_or] | （注释缺失；语义需人工核对） | crates/victory-gpu/src/backend/metal_texture.rs:612 | direct |
| `VICTORY_METAL_STALE_CHECK` | 诊断 | 未设置：关（只在 diagnostics 构建里有） | `<路径>`：每次填充标题纹理时记下所读标题内存每 64 KiB 的哈希；该文件出现时（每次 present 看一次，看完删掉）重新哈希所有已填充纹理的内存，记录哪些 Metal 副本在填充后内存又变了（`Metal stale texture copies`）。（手工补录，char-3） | crates/victory-gpu/src/backend/metal_texture.rs:1308 | direct |
| `VICTORY_METAL_STALE_REFILL` | 诊断 | 未设置：关（diagnostics） | `1`：`VICTORY_METAL_STALE_CHECK` 找到的过期副本立刻重新填充（实验：看画面是否跟着变）；触发文件内容以 `refill` 开头也会重填（同一局先看后填）。会改变画面，不是默认配置。（手工补录，char-3） | crates/victory-gpu/src/backend/metal_texture.rs:1349 | direct |
| `VICTORY_METAL_TEXTURE_RECHECK_MB` | 行为（metal） | 未设置：256（闭包形参默认值） [closure-default] | Found changed, not yet filled again. | crates/victory-gpu/src/backend/metal_texture.rs:1574 | closure |
| `VICTORY_METAL_TEXTURE_RECHECK_MS` | 行为（metal） | 未设置：4（闭包形参默认值） [closure-default] | Found changed, not yet filled again. | crates/victory-gpu/src/backend/metal_texture.rs:1574 | closure |
| `VICTORY_METAL_INDIRECT_LEARN` | 行为（metal） | 未设置：只学固定代价的类型（aeba568 起）；`1`：全部；`0`：不学 | 按实测的单独运行时间估计 op 的代价，用来决定打包。学全部时间接 op 也会被打包，并自动开编码器栅栏。（手工核对） | crates/victory-gpu/src/backend/metal_work.rs:134 | direct |
| `VICTORY_METAL_PACK_GUARD` | 安全 | 未设置：开；`0`：关 | 学到的间接 op 打包护栏：重 op 单独跑，打包的命令缓冲有预算，超出会降级。（手工核对） | crates/victory-gpu/src/backend/metal_work.rs:189 | helper |
| `VICTORY_METAL_PACK_MS` | 行为（metal） | 未设置：8（1..=50） | 打包命令缓冲的预算（毫秒）。（手工核对） | crates/victory-gpu/src/backend/metal_work.rs:190 | helper |
| `VICTORY_METAL_PACK_HEAVY_US` | 行为（metal） | 未设置：2000（100..=50000） | 单独运行时间达到这么多微秒的 op 不打包。（手工核对） | crates/victory-gpu/src/backend/metal_work.rs:191 | helper |
| `VICTORY_METAL_ENCODER_FENCE` | 行为（metal） | 未设置：跟随 `VICTORY_METAL_INDIRECT_LEARN=1`（学习全部时开，否则关）；`1`：开；`0`：关 | 打包的命令缓冲里各编码器之间加栅栏：Metal 在未跟踪内存上不保证同一命令缓冲里渲染、计算、拷贝编码器的顺序。（手工核对） | crates/victory-gpu/src/backend/metal_work.rs:229 | direct |
| `VICTORY_METAL_DISPATCH_SEGMENTS` | 行为（metal） | 未设置：None / 空（可选） [bare read] | Indirect dispatches of programs with a group base are cut in segments (`victory_metal::indirect::DispatchSegments`); `VICTORY_METAL_DISPATCH_SEGMENTS=0` clamps them to the group budget as before. | crates/victory-gpu/src/backend/metal_work.rs:459 | direct |
| `VICTORY_METAL_CUT_EVERY_PASS` | 行为（metal） | 未设置：None / 空（可选） [bare read] | Cut a bounded command buffer after every compute pass (as before 0056e07): the default again since 2026-11-28, for the reason given at `SOLO_MAX_NS`. `VICTORY_METAL_CUT_EVERY_PASS=0` cuts by dispatch count. | crates/victory-gpu/src/backend/metal_work.rs:467 | direct |
| `VICTORY_METAL_TRACE_INDIRECT` | 诊断 | 未设置：None（可选路径，留空等同未设置） [filter/map optional path] | packed operation is among them. | crates/victory-gpu/src/backend/metal_work.rs:544 | direct |
| `VICTORY_METAL_TRACE_INDIRECT_WRITER` | 诊断 | 未设置：None（可选） [.ok()] | （注释缺失；语义需人工核对） | crates/victory-gpu/src/backend/metal_work.rs:551 | direct |
| `VICTORY_TEXTURE_BACK` | 行为（metal） | 未设置：关闭（存在即开启） [is_some()] | （注释缺失；语义需人工核对） | crates/victory-gpu/src/backend/metal_writeback.rs:61 | direct |
| `VICTORY_CAPTURE` | 诊断 | 未设置：None（可选路径） [map(PathBuf::from)] | The folder frames go to, if capturing. | crates/victory-gpu/src/capture.rs:15 | direct |
| `VICTORY_CAPTURE_FRAMES` | 诊断 | 未设置：空字符串 / 零值 [unwrap_or_default] | Frames listed in `VICTORY_CAPTURE_FRAMES` (comma-separated): saved too, and their draws traced at debug level. | crates/victory-gpu/src/capture.rs:25 | direct |
| `VICTORY_CAPTURE_WORLD_ALSO` | 诊断 | 未设置：空字符串 / 零值 [unwrap_or_default] | `VICTORY_CAPTURE_WORLD`: also the 2nd and the 6th frame after the first one that ran 500 draws or more (a title's first 3D frames: their numbers depend on how long the menus were shown), and the 30th and the 80th (the title opens with a … | crates/victory-gpu/src/capture.rs:43 | direct |
| `VICTORY_CAPTURE_WORLD` | 诊断 | 未设置：关闭（存在即开启） [is_some()] | Whether `VICTORY_CAPTURE_WORLD` is set. | crates/victory-gpu/src/capture.rs:120 | direct |
| `VICTORY_CAPTURE_MENUS` | 诊断 | 未设置：关闭（=1 开启） [is_some/ok_and(v == "1")] | Two frames in a row each time: the title draws to two buffers in turn, and every 8th or 16th frame alone only ever showed one of them. Before the world, with `VICTORY_CAPTURE_WORLD` and `VICTORY_CAPTURE_MENUS=1`: every 16th frame too (sm… | crates/victory-gpu/src/capture.rs:154 | direct |
| `VICTORY_COPY_MODE` | 行为（runtime） | 未判定：走 match 默认分支，需人工核对 [match/as_deref] | How copies run: 0 guarded (as always), 1 plain, 2 not at all. | crates/victory-gpu/src/copystat.rs:141 | direct |
| `VICTORY_VIEW_INLINE` | 行为（d3d12） | 未设置：开启（=0 关闭） [is_none_or(v != "0")] | Whether constant buffer views and views of placed memory are named whole in their records ([`Views`]). On by default; `VICTORY_VIEW_INLINE=0` makes every view a table entry, as before. | crates/victory-gpu/src/descriptor.rs:423 | direct |
| `VICTORY_STALE_TEXTURES` | 行为（d3d12） | 未设置：开启（=0 关闭） [is_none_or(v != "0")] | Whether a view written over memory that older views describe otherwise makes those stale; `VICTORY_STALE_TEXTURES=0` leaves them as they are. | crates/victory-gpu/src/descriptor/host.rs:271 | direct |
| `VICTORY_TABLED_TEXTURES` | 行为（d3d12） | 未设置：开启（=1 关闭） [is_none_or(v != "1")] | Whether slots draws read through tables leave the queue of textures picked by index; `VICTORY_TABLED_TEXTURES=1` keeps them in it as before. | crates/victory-gpu/src/descriptor/host.rs:336 | direct |
| `VICTORY_TEXTURE_SWEEP` | 行为（d3d12） | 未判定：走 match 默认分支，需人工核对 [match/as_deref] | Slots looked at at a time, and the least time between. | crates/victory-gpu/src/descriptor/host.rs:1186 | direct |
| `VICTORY_VIEW_EXTENT` | 行为（d3d12） | 未设置：开启（=0 关闭） [is_none_or(v != "0")] | Whether a buffer view is brought up to date in the host copy its slot shows ([`buffer_copy`]). On by default; `VICTORY_VIEW_EXTENT=0` looks the copy up by the view's range alone, as before. | crates/victory-gpu/src/descriptor/host.rs:1927 | direct |
| `VICTORY_KEEP_VIEWS` | 行为（d3d12） | 未设置：开启（=0 关闭） [is_none_or(v != "0")] | Whether a slot written with another view of the placed texture it shows keeps showing the old one until the new is made; `VICTORY_KEEP_VIEWS=0` makes it null at once, as before. | crates/victory-gpu/src/descriptor/host.rs:2536 | direct |
| `VICTORY_BAKE_TEXTURES_MS` | 行为（d3d12） | 未设置：1500（闭包形参默认值） [closure-default] | bake (`VICTORY_BAKE_TEXTURES_MS`, 1500; 0: nothing special). The pass ran only from the first world frame on, where it met some 24,000 slots at once and needed 60-80 frames for them. The title bakes its characters' skin and decorations i… | crates/victory-gpu/src/draw.rs:94 | closure |
| `VICTORY_EARLY_TEXTURES_MS` | 行为（d3d12） | 未设置：12（闭包形参默认值） [closure-default] | bake (`VICTORY_BAKE_TEXTURES_MS`, 1500; 0: nothing special). The pass ran only from the first world frame on, where it met some 24,000 slots at once and needed 60-80 frames for them. The title bakes its characters' skin and decorations i… | crates/victory-gpu/src/draw.rs:94 | closure |
| `VICTORY_WRITE_SKIP` | 行为（d3d12） | 未设置：开启（=0 关闭） [is_none_or(v != "0")] | Whether a buffer range a shader names through an unordered access view is given to shaders as written (snapshot before the submission, compare and write back after) only if that shader's code can store to buffers. The title binds buffers… | crates/victory-gpu/src/draw.rs:119 | direct |
| `VICTORY_INDIRECT_WINDOW` | 行为（d3d12） | 未设置：关闭（=1 开启） [is_some/ok_and(v == "1")] | never opened: run 87, with the switch, still clamped 5,068 records a frame one at a time. What it costs the guard against garbage records: nothing against a hang (every record is bounded as before and charged to the list's budget as befo… | crates/victory-gpu/src/draw.rs:184 | direct |
| `VICTORY_METAL_TARGET_SNAPSHOT` | 行为（metal） | 未设置：关（Metal 目标在设目标后的第一个 draw 时才从标题的 RTV/DSV 槽重新读） | `1`/`on`：在 OMSetRenderTargets 时把 RTV/DSV 记录复制一份，之后的 draw 从副本解析目标（D3D12 语义：设目标时即拷贝描述符）。（手工补录，char-2） | crates/victory-gpu/src/draw.rs:422 | direct |
| `VICTORY_HEAP_RECHECK` | 行为（d3d12） | 未设置：开启（=0 关闭） [is_none_or(v != "0")] | Whether textures picked by index are looked at again after their upload (`VICTORY_HEAP_RECHECK=0`: no). | crates/victory-gpu/src/draw.rs:540 | direct |
| `VICTORY_HEAP_TEXTURES` | 行为（d3d12） | 未设置：开启（=0 关闭） [is_none_or(v != "0")] | draws read through tables are not in the queue. shortcut: uploaded once, and again only when the title rewrites the slot. A placed texture not all mapped yet is uploaded with what is there and looked at again (1, 2, 4, ... frames later, … | crates/victory-gpu/src/draw.rs:1815 | direct |
| `VICTORY_TEXTURE_STAGE_MB` | 行为（d3d12） | 未设置：192 [unwrap_or] | Bytes of texture memory staged per frame. `VICTORY_TEXTURE_STAGE_MB` raises it: a backlog of tens of thousands of textures (a scene's first minutes) then drains in fewer frames. | crates/victory-gpu/src/draw.rs:1823 | direct |
| `VICTORY_REUPLOAD_WHEN_FULL` | 行为（d3d12） | 未设置：开启（=0 关闭） [is_none_or(v != "0")] | No more of them are made while the card has no room (`resource::room`): by what is alive now, not by what was ever staged (4 GB in all, after which later textures stayed empty for the run). The ones nothing names any more are let go, whi… | crates/victory-gpu/src/draw.rs:1846 | direct |
| `VICTORY_TEXTURE_STAGE_MS` | 行为（d3d12） | 未设置：250 [unwrap_or] | Also within a time per pass: the pass runs on a thread that records the frame, and making and staging 192 MB of textures took 1.6-2.2 s of each of the world's first twenty frames (run 20). The rest waits for the next frames, as it does p… | crates/victory-gpu/src/draw.rs:1890 | direct |
| `VICTORY_TEXTURE_CATCHUP` | 行为（d3d12） | 未设置：开启（=0 关闭） [is_none_or(v != "0")] | A backlog (a scene's first minutes: 22,000 slots due, 2-3 minutes of black surfaces at 192 MB a frame) gets three times the bytes and the time until it drains; `VICTORY_TEXTURE_CATCHUP=0` keeps the plain budget. | crates/victory-gpu/src/draw.rs:1896 | direct |
| `VICTORY_LATE_WAITS` | 行为（runtime） | 未设置：关闭（=1 开启） [is_some/ok_and(v == "1")] | A blocking wait for an event that has happened since the last wait for it ended (a frame took longer than a tick) ends at once, on the tick that passed: sleeping on to the next one cost 17 ms of every 730 ms frame (run 58: "2.0 frame wai… | crates/victory-gpu/src/frame.rs:138 | direct |
| `VICTORY_LAZY_PRELUDE` | 行为（d3d12） | 未设置：开启（=0 关闭） [is_none_or(v != "0")] | Whether a host list's prelude is made when the list first needs one. A prelude runs the texture transitions and twin copies a list needs before it; lists that name no texture never have one, and every host list was made with one all the … | crates/victory-gpu/src/host.rs:927 | direct |
| `VICTORY_CARD_REHASH_RUNS` | 行为（d3d12） | 未判定：走 match 默认分支，需人工核对 [match/as_deref] | Whether the pieces hashed again after ranges were sent up to a copy in the card's memory are hashed in runs of pieces that touch, each piece once (`VICTORY_CARD_REHASH_RUNS=1`; off by default), and not in a pass per range sent up. These … | crates/victory-gpu/src/host.rs:1830 | direct |
| `VICTORY_WIDE_MERGE` | 行为（d3d12） | 未判定：走 match 默认分支，需人工核对 [match/as_deref] | Whether what shaders wrote to copies in the card's memory is merged into title memory on several threads (`VICTORY_WIDE_MERGE=1`; off by default). The pieces the card's compare found differing come down in one fetch and were then merged … | crates/victory-gpu/src/host.rs:1852 | direct |
| `VICTORY_LATE_WAIT` | 行为（runtime） | 未判定：走 match 默认分支，需人工核对 [match/as_deref] | `VICTORY_LATE_WAIT`: 0 (off), 1, or 2 ([`late_exact`]). | crates/victory-gpu/src/host.rs:2033 | direct |
| `VICTORY_RELAY` | 行为（d3d12） | 未设置：开启（=2 走特殊分支） [is_none_or(v == "2")] | Stage 2 unless `VICTORY_RELAY=1` asks for the first one (the default since the walls of the first room were found drawn in every run with this set and in fewer than half without it). | crates/victory-gpu/src/host.rs:2133 | direct |
| `VICTORY_LATE_WAIT_LISTS` | 行为（d3d12） | 未设置：256 [unwrap_or] | The most host lists in the air before the flights are settled (`VICTORY_LATE_WAIT_LISTS`, 256; `=128` is the value before: with the relay it stopped the submitting thread twice a frame for 92-103 ms in all while the card stood idle 64-11… | crates/victory-gpu/src/host.rs:2226 | direct |
| `VICTORY_LATE_WAIT_WRITES` | 行为（d3d12） | 未设置：开启（=0 关闭） [is_none_or(v != "0")] | Whether a submission with bottom-of-pipe writes may fly (`VICTORY_LATE_WAIT_WRITES=0`: it is settled as soon as it is sent, so the title is told at once, as before; for telling a title that polls such a value from one that does not). | crates/victory-gpu/src/host.rs:2236 | direct |
| `VICTORY_JOIN_COPIES` | 行为（d3d12） | 未判定：走 match 默认分支，需人工核对 [match/as_deref] | page that is not there instead of faulting (`copy_mapped`), tells the write watch and the guards, and ends the refreshes gathered so far: a call into the kernel for some 480 bytes, 14,042 times a frame in run 86 (6.8 MB; "moves 19 ms" wi… | crates/victory-gpu/src/host.rs:2943 | direct |
| `VICTORY_CARD_PARALLEL_HASH` | 行为（d3d12） | 未判定：走 match 默认分支，需人工核对 [match/as_deref] | （注释缺失；语义需人工核对） | crates/victory-gpu/src/host.rs:3285 | direct |
| `VICTORY_WIDE_REFRESH` | 行为（d3d12） | 未判定：走 match 默认分支，需人工核对 [match/as_deref] | Whether a submission's refreshes of host copies run on several threads, a copy to a thread (`VICTORY_WIDE_REFRESH=1`; off by default). A submission brings some sixty copies up to date, one after the other on the submitting thread: for ea… | crates/victory-gpu/src/host.rs:5563 | direct |
| `VICTORY_SPARSE_REFRESH` | 行为（d3d12） | 未设置：开启（=0 关闭） [is_none_or(v != "0")] | （注释缺失；语义需人工核对） | crates/victory-gpu/src/host.rs:5616 | direct |
| `VICTORY_DIRECT_WRITES` | 行为（runtime） | 未设置：开启（=0 关闭） [is_none_or(v != "0")] | Whether title memory is written with the kernel's own call (`NtWriteVirtualMemory`) and not `WriteProcessMemory`, which first asks what the pages are (as `VirtualQuery` does: about 2 ms a call in the title's big pools, see [`copy_mapped`… | crates/victory-gpu/src/host.rs:5955 | direct |
| `VICTORY_INDIRECT_SCOPED_BARRIERS` | 行为（d3d12） | 未判定：走 match 默认分支，需人工核对 [match/as_deref] | SAFETY: an open list and a live scratch buffer in INDIRECT_ARGUMENT. | crates/victory-gpu/src/indirect.rs:479 | direct |
| `VICTORY_LIST_POOL` | 行为（d3d12） | 未设置：开启（=0 关闭） [is_none_or(v != "0")] | Whether host lists that have run are used again (on by default; `VICTORY_LIST_POOL=0`: each is made new and thrown away, as before). | crates/victory-gpu/src/list.rs:309 | direct |
| `VICTORY_READ_BACK` | 行为（d3d12） | 未设置：开启（=0 关闭） [is_none_or(v != "0")] | the method's own arguments | crates/victory-gpu/src/list.rs:1293 | direct |
| `VICTORY_CUT_WRITES` | 行为（metal） | 未设置：关闭（=1 开启） [is_some/ok_and(v == "1")] | （注释缺失；语义需人工核对） | crates/victory-gpu/src/list.rs:2330 | direct |
| `VICTORY_BVH_QUARANTINE` | 安全 | 未设置：关闭（=1 开启） [is_some/ok_and(v == "1")] | `VICTORY_BVH_QUARANTINE=1`: what the structure builder's stages store stays in the host's copies and is not copied back into title memory. A check for a first run of the whole builder: a stage that stores where it should not can then not… | crates/victory-gpu/src/pipeline.rs:427 | direct |
| `VICTORY_BVH_BUILDER` | 行为（metal） | 未设置：None（可选） [.ok()] | Whether the structure builder is asked for ([`builder_switch`] of the environment), read once. | crates/victory-gpu/src/pipeline.rs:469 | direct |
| `VICTORY_RT_INDIRECT_GROUPS` | 安全 | 未设置：None（可选） [.ok()] | `VICTORY_RT_INDIRECT_GROUPS=<n>`: the indirect clamp's work groups per record for the structure builder's dispatches only (1..=2^20, as `VICTORY_METAL_INDIRECT_GROUPS`, which applies otherwise). A clamped builder dispatch ran in part, so… | crates/victory-gpu/src/pipeline.rs:540 | direct |
| `VICTORY_SKIP_PIPELINES` | 行为（debug） | 未设置：空字符串 / 零值 [unwrap_or_default] | （注释缺失；语义需人工核对） | crates/victory-gpu/src/pipeline.rs:713 | direct |
| `VICTORY_ROOT_SRV_DIRECT` | 行为（d3d12） | 未设置：为真（变量存在则为假） [is_none()] | Whether the title's root SRVs are bound as one-view tables of the buffer's host copy, whose reads past its end return zeros, rather than as root descriptors, which have no size: a mesh shader's vertex fetch has no record limit, and a rea… | crates/victory-gpu/src/pipeline/host.rs:358 | direct |
| `VICTORY_LIBRARY_MAP` | 行为（d3d12） | 未设置：开启（=0 关闭） [is_none_or(v != "0")] | Whether the library's file is mapped ([`Blob`]) and saved through a mapping. On by default; `VICTORY_LIBRARY_MAP=0` uses buffers, as before. | crates/victory-gpu/src/pipeline/library.rs:81 | direct |
| `VICTORY_LIBRARY_HANDLE` | 行为（d3d12） | 未设置：开启（=0 关闭） [is_none_or(v != "0")] | Whether the mapped library file's handle is kept open while it is mapped (see the module's notes: without it a save in the same run turns the mapping's pages into zeros as they leave memory). On by default; `VICTORY_LIBRARY_HANDLE=0` clo… | crates/victory-gpu/src/pipeline/library.rs:90 | direct |
| `VICTORY_LIBRARY_TRIM` | 行为（d3d12） | 未设置：开启（=0 关闭） [is_none_or(v != "0")] | Lets the mapped library file's pages go from the process's memory once no pipeline has been loaded for ten seconds. The host reads nearly the whole file while the early pipelines load (run 65: all 1,490 MB of it were in the process's mem… | crates/victory-gpu/src/pipeline/library.rs:374 | direct |
| `VICTORY_LIBRARY_LOCK` | 行为（d3d12） | 未设置：关闭（=1 开启） [is_some/ok_and(v == "1")] | With `VICTORY_LIBRARY_LOCK=1`: held by every library call, as before. | crates/victory-gpu/src/pipeline/library.rs:433 | direct |
| `VICTORY_GRAPHICS_LIBRARY` | 行为（d3d12） | 未判定：走 match 默认分支，需人工核对 [match/as_deref] | Whether graphics pipelines skip the library and are created directly. D3DMetal's `LoadPipeline` holds one library-wide lock while it compiles the stored pipeline (its blob keeps descriptions, not Metal binaries), so every worker queues b… | crates/victory-gpu/src/pipeline/library.rs:446 | direct |
| `VICTORY_RT_RESOLVE` | 行为（metal） | 未设置：跟随 RT 构建开关；`1`：建；`0`：不建 | 是否构建约 1,000 个 `CS_RaytracingResolve_*` 命中着色程序。第一次开 RT 构建时建议 `0`（它们的管线没有预热过）。（手工核对） | crates/victory-gpu/src/pipeline/make.rs:93 | direct |
| `VICTORY_PIPELINE_WAIT_MS` | 行为（runtime） | 未设置：default [unwrap_or] | Waiting allowed per title frame, over all threads. | crates/victory-gpu/src/pipeline/make.rs:224 | direct |
| `VICTORY_PIPELINE_GRAPHICS_GATE_MS` | 行为（runtime） | 未设置：default [unwrap_or] | What a frame may wait while a world loads: pipelines are asked for by the hundred then, and a pass the title runs once is lost if its pipeline is not there. All such waits of a run together are bounded; the title's GPU watchdog bounds on… | crates/victory-gpu/src/pipeline/make.rs:250 | direct |
| `VICTORY_PIPELINE_GATE_S` | 安全 | 未设置：120 [unwrap_or] | `VICTORY_PIPELINE_GATE_S`: the bound on all of them (0: none of them). | crates/victory-gpu/src/pipeline/make.rs:267 | direct |
| `VICTORY_SPLIT_COMPUTE` | 行为（d3d12） | 未判定：走 match 默认分支，需人工核对 [match/as_deref] | Long mesh compiles can occupy all of D3DMetal's graphics workers. | crates/victory-gpu/src/pipeline/make.rs:425 | direct |
| `VICTORY_METAL_SCENE_FRAME` | 诊断 | 未设置：None（可选） [.ok()] | In first-draw order before the sort: kept so `metal_pass_diff.py` can name the first pass that differs. | crates/victory-gpu/src/queue.rs:989 | direct |
| `VICTORY_DEPTH_TWINS` | 行为（d3d12） | 未设置：开启（=0 关闭） [is_none_or(v != "0")] | R32 and R16 typeless: the families of the depth formats of one plane. | crates/victory-gpu/src/resource.rs:447 | direct |
| `VICTORY_ALIAS_COPY` | 行为（d3d12） | 未设置：开启（=0 关闭） [is_none_or(v != "0")] | of them only: the other was filled from title memory, which nothing writes, so everything read through such a view was black. Textures of several levels or layers count too (the screen probes' light atlas has four levels, the camera's sk… | crates/victory-gpu/src/resource.rs:1230 | direct |
| `VICTORY_LAZY_TEXTURES` | 行为（d3d12） | 未设置：开启（=0 关闭） [is_none_or(v != "0")] | Whether host copies are made on first use. On by default; `VICTORY_LAZY_TEXTURES=0` makes each when the title creates its texture, as before. | crates/victory-gpu/src/resource.rs:1330 | direct |
| `VICTORY_TEXTURE_BUDGET_MB` | 安全 | 未设置：None（可选） [.ok()] | Whether more host copies of textures the title fills may be made for shaders that pick textures by index (`draw.rs` `heap_textures`): always up to `FLOOR` bytes of them, beyond that while the card's memory in use by this process is under… | crates/victory-gpu/src/resource.rs:1447 | direct |
| `VICTORY_TEXTURE_ROOM_PERCENT` | 行为（d3d12） | 未设置：90 [map_or] | The share of the card's budget, in percent, up to which host copies of textures picked by index are made ([`room`]): 90 unless `VICTORY_TEXTURE_ROOM_PERCENT` says another (50 to 97). At 90 about a tenth of the budget, 1,020 MB of 10,200,… | crates/victory-gpu/src/resource.rs:1484 | direct |
| `VICTORY_PLACED_FILLER` | 行为（d3d12） | 未设置：关闭（=1 开启） [is_some/ok_and(v == "1")] | Words 1 and 13 of the description are the filler of its layout (after the dimension, and at the end): the title leaves there what its stack held, and two views of one texture that differed only in them each got a resource and a host copy… | crates/victory-gpu/src/resource.rs:2259 | direct |
| `VICTORY_WIDE_BACK` | 行为（d3d12） | 未设置：开启（=0 关闭） [is_none_or(v != "0")] | On by default; `VICTORY_WIDE_BACK=0` turns it off. | crates/victory-gpu/src/shadow.rs:992 | direct |
| `VICTORY_TEXTURE_NO_WAIT` | 行为（d3d12） | 未设置：关闭（=1 开启） [is_some/ok_and(v == "1")] | have 4, 15 and 16 frame lines with over 300 ms of "textures", up to 3,708 ms, and on every one of them the wait for this lock is the whole of it (1,345 of 1,381 ms; 3,630 of 3,708; the write-watch askings 3-12 ms, the texture's own lock … | crates/victory-gpu/src/texture.rs:329 | direct |
| `VICTORY_TEXTURE_COPY` | 行为（d3d12） | 未设置：关闭（=1 开启） [is_some/ok_and(v == "1")] | Whether a texture all of whose memory is mapped is read through the kernel's copy instead of in place (`VICTORY_TEXTURE_COPY=1`; off by default). Round 3 of the memory work read every such texture that way to be safe from pages taken awa… | crates/victory-gpu/src/texture.rs:391 | direct |
| `VICTORY_TEXTURE_GUARD` | 安全 | 未设置：走 else 分支（提前返回，功能不启用） [let Ok/Some else] | A texture that changed without the guard seeing it is hashed at every check for a while (the intro's movie: three pictures in turn that only changed every eighth frame, one old picture after another on the screen). | crates/victory-gpu/src/texture.rs:793 | direct |
| `VICTORY_METAL_CPU_CUTS` | 行为（metal） | 未设置：None（可选） [closure: .ok()] | Whether D3D12-only host copies, descriptor mirroring, and write-watch tracking are skipped: `VICTORY_METAL_CPU_CUTS=1`, or unset while Metal no longer depends on the D3D12 path (see `should_skip_d3d12_host`). | crates/victory-gpu/src/watch.rs:154 | closure |
| `VICTORY_GUARD_HOLES` | 安全 | 未设置：开启（=0 关闭） [is_none_or(v != "0")] | range can begin in a block that is not mapped right now: the first pages of the range that are there decide. A range with nothing there counts as a view (its blocks are noted absent, and looked at again when the runtime maps them). Looki… | crates/victory-gpu/src/watch.rs:647 | direct |
| `VICTORY_VIEW_GUARD` | 安全 | 未判定：走 match 默认分支，需人工核对 [match/as_deref] | Whether all the views of a guarded page are guarded together (`VICTORY_VIEW_GUARD`; off by default when page-fault tracking is disabled). | crates/victory-gpu/src/watch.rs:716 | direct |
| `VICTORY_METAL_ARCHIVE_READONLY` | 配置 | 未设置：关；`1`：归档只查不加不存，`VICTORY_METAL_ARCHIVE` 可用 `;` 分隔多个文件 | 用于离线由帧包重放（单线程）建好的归档；`VICTORY_METAL_ARCHIVE_TRACE=1` 打印每次加入，并让 `replay_package` 在结束时保存归档。（手工补录） | crates/victory-metal/src/archive.rs:319 | direct |
| `VICTORY_METAL_SERIAL` | 行为（debug） | 未设置：走 else 分支（提前返回，功能不启用） [tuple else] | Before every dispatch but the first (`VICTORY_METAL_SERIAL=1`). | crates/victory-metal/src/exec/barrier.rs:49 | direct |
| `VICTORY_METAL_EVENT_CHAIN` | 行为（metal） | 未设置：None（可选） [.ok()] | `VICTORY_METAL_SYNC`, `VICTORY_METAL_SERIAL`, `VICTORY_METAL_FUSE_MS` (default 250), `VICTORY_METAL_INFLIGHT` (2), `VICTORY_METAL_INFLIGHT_MS` (200), `VICTORY_METAL_HANG_MS` (2000), `VICTORY_METAL_ENCODER_STALL_MS` (60000), `VICTORY_META… | crates/victory-metal/src/exec/mod.rs:231 | direct |
| `VICTORY_METAL_FENCE_CHAIN` | 行为（metal） | 未设置：关（只有全是直接分发的命令缓冲用队列 fence 排序）；`all`（或 `1`）：开 | LAT-1：时间线每个有编码器的命令缓冲（render、blit、闭包编码的也算）都用队列的 `MTLFence` 串起来（`serialize_encoders`），下一个命令缓冲等这个 fence，不再等 chain 事件；没有编码器的（只有 signal/wait）仍等 chain 事件，放在它的 signal 之前。游戏里 chain 事件让同队列两个已提交的命令缓冲之间 GPU 空闲 p50 200–300 µs，fence 约 25 µs。`VICTORY_METAL_EVENT_CHAIN=1` 优先（全部用事件）。建议配 `VICTORY_METAL_INFLIGHT=4` 做 A/B。（手工补录） | crates/victory-metal/src/exec/mod.rs:232 | direct |
| `VICTORY_METAL_INFLIGHT` | 行为（metal） | 未设置：2（1..=16） | 执行时间线每个队列在途的命令缓冲数。（手工核对） | crates/victory-metal/src/exec/mod.rs:234 | helper |
| `VICTORY_METAL_INFLIGHT_MS` | 安全 | 未设置：200（2026-11-29 前为 50） | 时间线每个队列在途的估计 GPU 时间上限（ms）；`VICTORY_METAL_INFLIGHT`（默认 2）是在途命令缓冲数。熔断仍按实测时间限制每个命令缓冲。（手工补录） | crates/victory-metal/src/exec/mod.rs:235 | helper |
| `VICTORY_METAL_CB_MAX_MS` | 安全 | 未设置：50 | 执行时间线收集一个命令缓冲时的估计时间上限（毫秒）。（手工核对） | crates/victory-metal/src/exec/mod.rs:236 | helper |
| `VICTORY_METAL_HANG_MS` | 安全 | 未设置：2000 | 执行时间线判定挂起的时间（毫秒）。（手工核对） | crates/victory-metal/src/exec/mod.rs:237 | helper |
| `VICTORY_METAL_ENCODER_STALL_MS` | 安全 | 未设置：60000 | 编码器停滞判定时间（毫秒）。（手工核对） | crates/victory-metal/src/exec/mod.rs:238 | helper |
| `VICTORY_METAL_CB_TRACE` | 诊断 | 未设置：不等于该值（默认非该分支） [== Ok("...")] | `VICTORY_METAL_CB_TRACE=1`: one stderr line per completed command buffer (queue, sequence, label, GPU start/end, host commit and completion times), to see where the GPU sits idle between them. | crates/victory-metal/src/exec/mod.rs:750 | direct |
| `VICTORY_METAL_INDIRECT_GROUPS` | 安全 | 未判定：经本地 helper 读取，默认值见 helper 实现 [helper-arg] | `DEFAULT` unless `VICTORY_METAL_INDIRECT_GROUPS` / `_MESH_GROUPS` / `_INPUTS` give other values: at least 1 and at most the ABI bounds the kernel applies anyway (2^20 groups, 65,535 mesh groups, 2^26 inputs). The clamp stays on either wa… | crates/victory-metal/src/indirect.rs:110 | helper |
| `VICTORY_METAL_INDIRECT_UNCUT` | 行为（metal） | 未设置：关（不分段的间接 dispatch 记录用旧的 32 组预算） | `on`/`1`：不分段的间接 dispatch 记录（程序没有 group base，或记录多于一行）整条保留，预算 131,072 组；数字：该组数（≤2^20，不低于 `VICTORY_METAL_INDIRECT_GROUPS`）。ABI 界和熔断不变。**禁止原样打开**：run3-char2B-1129 里打开后一个标题 compute 命令缓冲 2 s 未完成，安全停后 GPU 仍被占满、WindowServer 被杀（2026-11-29）。（手工补录，char-1/char-2） | crates/victory-metal/src/indirect.rs:111 | helper |
| `VICTORY_METAL_INDIRECT_MESH_GROUPS` | 安全 | 未判定：经本地 helper 读取，默认值见 helper 实现 [helper-arg] | larger number: that many (at most 2^20). Never below `groups`. | crates/victory-metal/src/indirect.rs:120 | helper |
| `VICTORY_METAL_INDIRECT_INPUTS` | 安全 | 未判定：经本地 helper 读取，默认值见 helper 实现 [helper-arg] | （注释缺失；语义需人工核对） | crates/victory-metal/src/indirect.rs:121 | helper |
| `VICTORY_METAL_BOUNDS_CHECK` | 安全 | 未设置：None / 空（可选） [bare read] | From `VICTORY_METAL_BOUNDS_CHECK` and `VICTORY_METAL_BOUNDS_ALLOW`. | crates/victory-metal/src/msc.rs:351 | direct |
| `VICTORY_METAL_BOUNDS_ALLOW` | 安全 | 未判定：走 match 默认分支，需人工核对 [match/as_deref] | From `VICTORY_METAL_BOUNDS_CHECK` and `VICTORY_METAL_BOUNDS_ALLOW`. | crates/victory-metal/src/msc.rs:354 | direct |
| `VICTORY_METAL_MIRROR_BUDGET_MB` | 安全 | 未设置：1024 | xmem 镜像映射的总字节上限；超过就淘汰空闲的镜像（降到四分之三）。（手工补录） | crates/victory-gpu/src/backend/metal_mirrors.rs:48 | helper |
| `VICTORY_METAL_MIRROR_IDLE_FRAMES` | 行为（metal） | 未设置：32 | 镜像空闲多少帧后可以被淘汰。（手工补录） | crates/victory-gpu/src/backend/metal_mirrors.rs:49 | helper |
| `VICTORY_METAL_SLOW_COMMIT_MS` | 诊断 | 未设置：100 | 提交或等待超过这么多毫秒时计入周期日志的慢提交计数。（手工补录） | crates/victory-gpu/src/backend/metal_mirrors.rs:91 | helper |

## shaders

| name | 类别 | 未设时默认值 | 作用 | file:line | 来源 |
|---|---|---|---|---|---|
| `VICTORY_HOST_WAVE` | 诊断 | 未设置：分支跳过（可选路径，不启用） [if let Ok/Some] | `VICTORY_HOST_WAVE=32`: translate as for a GPU whose waves are at most 32 lanes | apps/victory/src/main.rs:178 | direct |
| `VICTORY_HOST_MAX_WAVE` | 诊断 | 未设置：分支跳过（可选路径，不启用） [if let Ok/Some] | `VICTORY_HOST_MAX_WAVE=32`: translate as for a host whose waves have at most 32 lanes (as the runtime does on such a card). | apps/victory/src/translate.rs:165 | direct |
| `VICTORY_PAIRS` | 诊断 | 未设置：空字符串 / 零值 [unwrap_or_default] | （注释缺失；语义需人工核对） | apps/victory/src/translate.rs:180 | direct |
| `VICTORY_TRANSLATE_ONLY` | 诊断 | 未设置：None（可选路径，留空等同未设置） [filter/map optional path] | Diagnostics: `VICTORY_TRANSLATE_ONLY=<hash prefix>,...` translates those containers alone. | apps/victory/src/translate.rs:460 | direct |
| `VICTORY_SHADER_CENSUS` | 诊断 | 未设置：错误向上返回（测试/调试路径） [? propagation] | `VICTORY_SHADER_CENSUS=<file>`: one line per emitted program, appended: its label, the console program's instructions by encoding class (a static count of the whole program, not of one thread's path), and the host module's instructions b… | apps/victory/src/translate.rs:631 | direct |
| `VICTORY_EMIT_DUMP` | 诊断 | 未设置：走 else 分支（提前返回，功能不启用） [let Ok/Some else] | `VICTORY_EMIT_DUMP` with `--list`: every emitted shader as a file. | apps/victory/src/translate.rs:679 | direct |
| `VICTORY_MESH_PAIRS` | 诊断 | 未设置：空字符串 / 零值 [unwrap_or_default] | （注释缺失；语义需人工核对） | crates/victory-gpu/src/backend/metal_mesh32k_tests.rs:30 | direct |
| `VICTORY_MESH_TEST` | 诊断 | 未判定：走 match 默认分支，需人工核对 [match/as_deref] | An experiment on mesh draws (`VICTORY_MESH_TEST`): 1 for `skip` (none is issued), 2 for `scissor` (each runs its shaders but rasterises one pixel), 0 otherwise. It tells a card hung by a mesh shader from one hung by what the shader's tri… | crates/victory-gpu/src/draw.rs:377 | direct |
| `VICTORY_D3D12_WARP` | 行为（debug） | 未设置：关闭（存在即开启） [is_some()] | Diagnostics: the software adapter, on which a shader's wild access is an access violation in this process (a crash report with the address and instruction) instead of a GPU fault and driver reset. | crates/victory-gpu/src/host.rs:655 | direct |
| `VICTORY_SHADER_SAVE` | 诊断 | 未设置：分支跳过（可选路径，不启用） [if let Ok/Some] | `VICTORY_SHADER_SAVE=<dir>`: each shader as the title gave it (`.cdxil`) and as translated (`.dxil`), by the hash crash reports name it with | crates/victory-gpu/src/pipeline.rs:178 | direct |
| `VICTORY_MESH_OUTPUT_LIMIT` | 安全 | 未设置：关闭标志为假（默认常规路径；置 0 才生效） [is_some_and(v == "0")] | The most bytes of outputs a mesh pipeline may have on the host: Metal's 32,768 when Wine runs on macOS (D3DMetal), else no known limit. `VICTORY_MESH_OUTPUT_LIMIT=0` turns the check off. | crates/victory-gpu/src/pipeline/host.rs:984 | direct |
| `VICTORY_PC_DXC` | 配置 | 未判定：走 match 默认分支，需人工核对 [match/as_deref] | The PC `dxc.exe` (`VICTORY_PC_DXC`, else the newest Windows SDK's). | crates/victory-gpu/src/pipeline/host.rs:1204 | direct |
| `VICTORY_WAVE_WIDE` | 行为（translator） | 未判定：读取点在其他文件（见 direct/closure 条目） [cache-list] | So are the switches that pick the form of a wave64 program: without them here a run with `VICTORY_WAVE_WIDE=0` was served the translations an earlier run had cached with the switch unset. | crates/victory-gpu/src/shader_cache.rs:84 | cache-list |
| `VICTORY_WAVE_HALF_SYNC` | 行为（translator） | 未判定：读取点在其他文件（见 direct/closure 条目） [cache-list] | So are the switches that pick the form of a wave64 program: without them here a run with `VICTORY_WAVE_WIDE=0` was served the translations an earlier run had cached with the switch unset. | crates/victory-gpu/src/shader_cache.rs:85 | cache-list |
| `VICTORY_F16_NEAREST` | 行为（translator） | 未判定：读取点在其他文件（见 direct/closure 条目） [cache-list] | So are the switches that pick the form of a wave64 program: without them here a run with `VICTORY_WAVE_WIDE=0` was served the translations an earlier run had cached with the switch unset. | crates/victory-gpu/src/shader_cache.rs:86 | cache-list |
| `VICTORY_STRICT_JOINS` | 行为（translator） | 未判定：读取点在其他文件（见 direct/closure 条目） [cache-list] | So are the switches that pick the form of a wave64 program: without them here a run with `VICTORY_WAVE_WIDE=0` was served the translations an earlier run had cached with the switch unset. | crates/victory-gpu/src/shader_cache.rs:87 | cache-list |
| `VICTORY_MESH_OUTPUT_STRICT` | 行为（translator） | 未判定：读取点在其他文件（见 direct/closure 条目） [cache-list] | So are the switches that pick the form of a wave64 program: without them here a run with `VICTORY_WAVE_WIDE=0` was served the translations an earlier run had cached with the switch unset. | crates/victory-gpu/src/shader_cache.rs:88 | cache-list |
| `VICTORY_CONSOLE_DXC` | 诊断 | 未设置：错误向上返回（测试/调试路径） [? propagation] | （注释缺失；语义需人工核对） | crates/victory-shader/src/emit/diff_tests.rs:655 | direct |
| `VICTORY_DIFF_ONLY` | 诊断 | 未设置：None（可选） [.ok()] | （注释缺失；语义需人工核对） | crates/victory-shader/src/emit/diff_tests.rs:775 | direct |
| `VICTORY_WARP` | 诊断 | 未设置：关闭（=1 开启） [is_some/ok_and(v == "1")] | （注释缺失；语义需人工核对） | crates/victory-shader/src/emit/diff_tests.rs:1177 | direct |
| `VICTORY_WAVE_WHY` | 诊断 | 未设置：关闭（存在即开启） [is_some()] | `VICTORY_WAVE_WHY=1`: why a program keeps 64-lane waves (one line per reason) | crates/victory-shader/src/emit/lower.rs:1559 | direct |
| `VICTORY_DESC_WHY` | 诊断 | 未设置：关闭（存在即开启） [is_some()] | A scalar parked in a VGPR lane (`ir::unspill`), read where the paths only seem to allow it before any save: the lane of a VGPR nobody wrote, and VGPRs nobody set read as zero. | crates/victory-shader/src/emit/lower.rs:2619 | direct |
| `VICTORY_FIRSTLANE_OWN` | 行为（translator） | 未设置：关闭（=1 开启） [is_some/ok_and(v == "1")] | shortcut: `VICTORY_FIRSTLANE_OWN=1` takes the host wave's own first lane, exact when the value is the same in every lane of the console wave (the ray-tracing builder's scans read a sum of scalars this way, inside a loop whose exit is per… | crates/victory-shader/src/emit/lower.rs:8634 | direct |
| `VICTORY_WAVE_LOOP_EXITS` | 行为（translator） | 未设置：开启（=0 关闭） [is_none_or(v != "0")] | A loop's back edge on a lane mask (`s_cbranch_scc1` on "some lane left", `vccz`, ...) is the wave's decision on the console. Two host waves that meet inside the loop must take it together, or each half leaves after its own lanes and the … | crates/victory-shader/src/emit/lower.rs:11462 | direct |
| `VICTORY_LOOP_BUDGET_COMPUTE` | 安全 | 未设置：1 << 14 [unwrap_or] | A compute thread's back edges across all its loops before every loop is cut short: 16,384, or `VICTORY_LOOP_BUDGET_COMPUTE` (diagnostics, read at translation: a lower budget ends a runaway dispatch inside the hang check so its SLOT_DIAG … | crates/victory-shader/src/emit/lower.rs:11843 | direct |
| `VICTORY_MESH_OUTPUT_TRIM` | 行为（translator） | 未设置：空字符串 / 零值 [unwrap_or_default] | `VICTORY_MESH_OUTPUT_TRIM`: 0 never, `always` also for outputs that fit (a check). | crates/victory-shader/src/emit/mesh_order.rs:121 | direct |
| `VICTORY_SHADER_LOOP_LIMIT` | 安全 | 未设置：None（可选） [.ok()] | The iteration count after which a translated loop is left, per lane and per entry into the loop: [`DEFAULT_LOOP_LIMIT`]. With the `diagnostics` feature, `VICTORY_SHADER_LOOP_LIMIT` (decimal or `0x` hex, at least 1) sets it instead. A loo… | crates/victory-shader/src/emit/mod.rs:170 | direct |
| `VICTORY_GROUP_SYNC` | 行为（translator） | 未判定：走 match 默认分支，需人工核对 [match/as_deref] | barrier is the wave's, whatever lanes are live, and a wave that ended is not waited for.) `VICTORY_GROUP_SYNC`: - unset or `2`: every barrier waits, as before. - `1`: the title's `s_barrier` waits only in a block every lane runs, in a pr… | crates/victory-shader/src/emit/mod.rs:209 | direct |
| `VICTORY_SHADER_OPT` | 行为（translator） | 未设置：None（可选） [.ok()] | is exact, so the switch is for telling a translator fault from a clean-up fault, and for measuring what the clean-up is worth. `VICTORY_SHADER_OPT`: - unset: every pass. - `0`: none (the module as the lowering made it). - a number (decim… | crates/victory-shader/src/emit/mod.rs:233 | direct |
| `VICTORY_REF_PS` | 诊断 | 未设置：crate::HwStage::Ps（闭包形参默认值） [closure-default] | （注释缺失；语义需人工核对） | crates/victory-shader/src/emit/mod.rs:1249 | closure |
| `VICTORY_REF_VS` | 诊断 | 未设置：crate::HwStage::Vs（闭包形参默认值） [closure-default] | （注释缺失；语义需人工核对） | crates/victory-shader/src/emit/mod.rs:1250 | closure |
| `VICTORY_DXIL` | 配置 | 未设置：分支跳过（可选路径，不启用） [if let Ok/Some] | Where `dxil.dll` is looked for. | crates/victory-shader/src/emit/validator.rs:122 | direct |
| `VICTORY_WAVE_SKIP_LOOPS` | 行为（translator） | 未设置：关闭（=1 开启） [is_some/ok_and(v == "1")] | Whether a loop lies in the code reachable from `first` without passing `stop` (blocks `stop` excluded). A skip or early-out over a loop must stay: with no lane left the console never runs the loop, but a host wave walking it with EXEC cl… | crates/victory-shader/src/ir.rs:592 | direct |

## audio

| name | 类别 | 未设时默认值 | 作用 | file:line | 来源 |
|---|---|---|---|---|---|
| `VICTORY_XMA_STREAMS` | 诊断 | 未设置：报错退出（仅测试/调试路径） [unwrap/expect] | Walks and decodes saved input buffers (`VICTORY_XMA_STREAMS=<dir>` of `*.xma` files with their `*.ctx` context words, made outside the repository): the frames walked from the first packet must be the frames the packet headers count, and … | crates/victory-formats/src/xma.rs:1163 | direct |
| `VICTORY_XMA_REFERENCE` | 诊断 | 未设置：报错退出（仅测试/调试路径） [unwrap/expect] | Decodes a stream's packets and compares with a reference decode of the same file (16-bit PCM): `VICTORY_XMA_REFERENCE=<dir>` holding `mono.xmadata`/`mono.ref` and `stereo.xmadata`/`stereo.ref` (made outside the repository). | crates/victory-formats/src/xma.rs:1208 | direct |
| `VICTORY_XMA_DUMP` | 诊断 | 未设置：走 else 分支（提前返回，功能不启用） [let Ok/Some else] | `VICTORY_XMA_DUMP=<dir>`: saves the context words (`<n>-<index>.ctx`) and input buffer 0 (`.xma`) of the first 32 voices enabled, to test the decoder on a title's streams outside the title. | crates/victory-hle/src/modules/audio.rs:669 | direct |
| `VICTORY_AUDIO_CAPTURE` | 诊断 | 未设置：关闭（存在即开启） [is_some()] | SAFETY: plain wait. | crates/victory-hle/src/modules/audio/capture.rs:69 | direct |
| `VICTORY_AUDIO_VOLUME` | 配置 | 未设置：声音照常；`0`：只让游戏静音 | `0` 时，游戏经 WASAPI 交出的每段声音都带 `AUDCLNT_BUFFERFLAGS_SILENT`：只有游戏进程静音，音频设备照常存在（没有设备时游戏卡在第 128 帧），系统其他声音不受影响。测试脚本 run.sh 默认设 `0`，加 `SOUND=1` 恢复。（手工核对） | crates/victory-hle/src/modules/wasapi.rs:49 | direct |

## diagnostics

| name | 类别 | 未设时默认值 | 作用 | file:line | 来源 |
|---|---|---|---|---|---|
| `VICTORY_PATCH_MASKED` | 安全 | 未设置：分支跳过（可选路径，不启用） [if let Ok/Some] | Rosetta does AVX masked stores as read-modify-writes of all their lanes, undoing other threads' writes to the lanes masked off (the pool-header crashes): they are redone as plain per-lane stores (`victory_loader::masked`). `VICTORY_PATCH… | apps/victory/src/run.rs:45 | direct |
| `VICTORY_NO_HANG_WATCHDOG` | 安全 | 未设置：None（可选路径，留空等同未设置） [filter/map optional path] | The title's hang watchdog off, for slow loads and first world frames. | apps/victory/src/run.rs:52 | direct |
| `VICTORY_CRASH_SAVE` | 诊断 | 未设置：空字符串 / 零值 [unwrap_or_default] | Debugging aid: `VICTORY_CRASH_SAVE=<rva>:<len>,...` (hex) writes those title ranges to `crash-<rva>.bin` in the cache dir on a crash. | apps/victory/src/run.rs:177 | direct |
| `VICTORY_WATCH` | 诊断 | 未设置：走 else 分支（提前返回，功能不启用） [let Ok/Some else] | Debugging aid: `VICTORY_WATCH=<rva>,...` (hex) logs the u32 at each title+rva whenever it changes, polled every 5 ms (an engine's state, say). | apps/victory/src/run.rs:197 | direct |
| `VICTORY_DUMP_MATCH` | 诊断 | 未设置：分支跳过（可选路径，不启用） [if let Ok/Some] | `VICTORY_DUMP_MATCH=<dir>;<text>\|<text>...`: the containers whose line holds one of the texts (a name, `#hash`), as the title has them. | apps/victory/src/translate.rs:485 | direct |
| `VICTORY_FAIL_DUMP` | 诊断 | 未设置：None / 空（可选） [bare read] | `VICTORY_FAIL_DUMP=<dir>`: the first 3 containers of each failure reason, as the title has them (`.cdxil`), to work on a translator gap offline | apps/victory/src/translate.rs:518 | direct |
| `VICTORY_TEST_TITLES` | 诊断 | 未判定：经本地 helper 读取，默认值见 helper 实现 [helper-arg] | （注释缺失；语义需人工核对） | crates/victory-core/src/config.rs:82 | helper |
| `VICTORY_LOG` | 诊断 | 未设置：None（可选） [.ok()] | The most verbose level this build can log. | crates/victory-core/src/logging.rs:21 | direct |
| `VICTORY_METAL_RESIDENCY_LOG_MS` | 诊断 | 未设置：1000 [unwrap_or] | 一次 residency commit（映射闸 + IN_FLIGHT + 时间线空闲 + commit()）总时长超过它就打 `slow residency commit (by step)`，分步给出毫秒。常开。（d-split 手工补录） | crates/victory-gpu/src/backend/metal.rs:519 | direct |
| `VICTORY_METAL_COUNT_WATCH` | 诊断 | 未设置：关（每个命令缓冲只读一次 OnceLock） | `<控制台 shader 哈希前缀>[:<user data 字>:<描述符偏移>:<记录步长>:<字段偏移>]`：这个程序的每个直接 dispatch，在排进命令缓冲时和命令缓冲完成时各读一次它的循环上限（默认配方是 `CS_CollectTriangles_Meshlets` 6b82bc7d22016cb5：user data 字 5 = 描述符表地址，表 +0x20 是 t72 的 V#，`t72[gid.z]` 52 字节记录的第一个 dword），打一行：组数、表/记录地址、V# 的步长和记录数、每个 z（最多 64）编码时和完成时的值；两次不同或超过 1<<20 的单独标出。行数限流（前 64 行，之后 2 的幂）。编码时已经超过 1<<20 的立刻打（命令缓冲可能不会完成）。钩子在 `metal_work.rs` 的 `reservation`/`observe`，不碰执行层。（手工补录，char-3） | crates/victory-gpu/src/backend/metal_count_watch.rs:107 | direct |
| `VICTORY_METAL_DEBUG_FRAGMENT` | 行为（debug） | 未设置：分支跳过（可选路径，不启用） [if let Ok/Some] | `VICTORY_METAL_DEBUG_FRAGMENT=<text>` (diagnosis): pipelines whose name contains <text> draw solid magenta instead of their pixel shader, telling a draw that rasterises nothing from one whose pixel shader writes zeros. | crates/victory-gpu/src/backend/metal_draw.rs:311 | direct |
| `VICTORY_METAL_LOG_PIPELINE` | 诊断 | 未设置：分支跳过（可选路径，不启用） [if let Ok/Some] | `VICTORY_METAL_LOG_PIPELINE=<text>`: the colour state of pipelines whose name contains <text>. | crates/victory-gpu/src/backend/metal_draw.rs:328 | direct |
| `VICTORY_FRAMEPKG_WATCH` | 诊断 | 未判定：经本地 helper 读取，默认值见 helper 实现 [helper-arg] | From the switches named in the module comment (`get` reads one). | crates/victory-gpu/src/backend/metal_package_inspect.rs:115 | helper |
| `VICTORY_FRAMEPKG_WATCH_MEM` | 诊断 | 未判定：经本地 helper 读取，默认值见 helper 实现 [helper-arg] | From the switches named in the module comment (`get` reads one). | crates/victory-gpu/src/backend/metal_package_inspect.rs:120 | helper |
| `VICTORY_FRAMEPKG_TIMING` | 诊断 | 未判定：经本地 helper 读取，默认值见 helper 实现 [helper-arg] | （注释缺失；语义需人工核对） | crates/victory-gpu/src/backend/metal_package_inspect.rs:132 | helper |
| `VICTORY_FRAMEPKG_LOG` | 诊断 | 未判定：走 match 默认分支，需人工核对 [match/as_deref] | Installs [`Print`] when `VICTORY_FRAMEPKG_LOG` names a level. | crates/victory-gpu/src/backend/metal_package_inspect.rs:480 | direct |
| `VICTORY_FRAMEPKG_DUMP` | 诊断 | 未设置：空字符串 / 零值 [unwrap_or_default] | The replayed textures, laid out as the reference, for offline comparison (`VICTORY_FRAMEPKG_DUMP=0`: not written, the hashes above are enough to tell two replays apart; `=<id>,<id>..`: only those). | crates/victory-gpu/src/backend/metal_package_tests.rs:600 | direct |
| `VICTORY_METAL_TEXTURE_RECHECK_LOG` | 诊断 | 未设置：关 | `1`：recheck 每重填一张纹理打一行（地址、尺寸、格式、flags、帧）。（手工补录，char-3） | crates/victory-gpu/src/backend/metal_texture.rs:1551 | direct |
| `VICTORY_DUMP_TARGETS` | 诊断 | 未设置：关闭（存在即开启） [is_some()] | With `VICTORY_DUMP_TARGETS` set: title textures the frames listed in `VICTORY_CAPTURE_FRAMES` render to or write, in first-use order, saved at that frame's present as `frame-<n>-<i>-<resource>-<w>x<h>-f<format>.png` (what each holds at t… | crates/victory-gpu/src/capture.rs:350 | direct |
| `VICTORY_BARRIER_TEST` | 诊断 | 未判定：走 match 默认分支，需人工核对 [match/as_deref] | Whether an experiment on barriers is on (`VICTORY_BARRIER_TEST`): bit 0 for `groups` (the title's barrier groups record no wait for earlier shader writes), bit 1 for `indirect` (the pass that bounds an indirect command runs without its t… | crates/victory-gpu/src/copystat.rs:237 | direct |
| `VICTORY_NULL_MAGENTA` | 诊断 | 未设置：关闭（=1 开启） [is_some/ok_and(v == "1")] | With `VICTORY_NULL_MAGENTA=1`, a 2D colour texture view that shows nothing yet shows magenta: on the screen, a texture that is not there is told from one whose contents are black. False if it is to be null. | crates/victory-gpu/src/descriptor/host.rs:2572 | direct |
| `VICTORY_SCISSOR_TEST` | 诊断 | 未设置：不等于该值（默认非该分支） [== Ok("...")] | An experiment on the title's scissor rectangles (`VICTORY_SCISSOR_TEST=full`): they are all widened to the whole target. The title's room at the start of the prologue lost its walls in five runs of seven, and in those runs the player's b… | crates/victory-gpu/src/draw.rs:368 | direct |
| `VICTORY_UNWATCHED_FRAMES` | 行为（runtime） | 未设置：1 [unwrap_or] | `VICTORY_UNWATCHED_FRAMES` sets the interval (1: every frame). | crates/victory-gpu/src/draw.rs:1693 | direct |
| `VICTORY_DSV_LOG` | 诊断 | 未设置：开（仅 diagnostics 构建） | `0`：关掉深度视图诊断行（`depth texture made`、`depth view written`、`depth target record changed under a draw`，各有上限）。（手工补录，char-2） | crates/victory-gpu/src/dsvlog.rs:27 | direct |
| `VICTORY_TRAIL` | 诊断 | 未设置：开启（=0 关闭） [is_none_or(v != "0")] | The entries kept. | crates/victory-gpu/src/host.rs:313 | direct |
| `VICTORY_D3D12_DEBUG` | 诊断 | 未设置：关闭（存在即开启） [is_some()] | The debug layer only in builds with diagnostics. | crates/victory-gpu/src/host.rs:615 | direct |
| `VICTORY_D3D12_GBV` | 诊断 | 未设置：分支跳过（可选路径，不启用） [if let Ok/Some] | GPU-based validation (`VICTORY_D3D12_GBV`): out-of-range descriptor heap indices and the like become messages naming the command instead of page faults. Without state tracking (directly indexed textures are not transitioned). | crates/victory-gpu/src/host.rs:626 | direct |
| `VICTORY_D3D12_BACKGROUND` | 行为（d3d12） | 未设置：走 else 分支（提前返回，功能不启用） [let Ok/Some else] | `VICTORY_D3D12_BACKGROUND=0`: the runtime's background work (the driver compiling shaders again on the "D3D Background Thread"s, for minutes after pipelines were made or loaded) is switched off. An experiment: while those threads ran, th… | crates/victory-gpu/src/host.rs:671 | direct |
| `VICTORY_D3D12_DRED` | 诊断 | 未设置：关闭（存在即开启） [is_some()] | Whether device-removed data is on (`VICTORY_D3D12_DRED`, diagnostics builds). | crates/victory-gpu/src/host.rs:1470 | direct |
| `VICTORY_GPU_TIMING` | 诊断 | 未设置：关闭（存在即开启） [is_some()] | Whether each list of a submission runs and is timed on its own, slow ones logged with their commands (`VICTORY_GPU_TIMING`, diagnostics builds; the commands are noted with `VICTORY_D3D12_DRED` on). | crates/victory-gpu/src/host.rs:1485 | direct |
| `VICTORY_GPU_NULL` | 配置 | 未设置：None（可选） [.ok()] | its submissions, without waiting for the first, may be seen by the first's shaders (as on the console, where the card reads title memory when it runs, not when the list is submitted). `VICTORY_GPU_NULL=1` sends nothing to the host GPU (T… | crates/victory-gpu/src/host.rs:2014 | direct |
| `VICTORY_COPY_ASK` | 行为（runtime） | 未设置：关闭（=1 开启） [is_some/ok_and(v == "1")] | A title destination that is not all mapped is left alone. Asking Windows first (`VirtualQuery`) walks the page tables to the end of the destination's region: in the title's big blocks that is milliseconds a copy, and it was a seventh of … | crates/victory-gpu/src/host.rs:5796 | direct |
| `VICTORY_WAIT_ASK` | 行为（metal） | 未设置：关闭（=1 开启） [is_some/ok_and(v == "1")] | A timeline poll can run during a remap. Do not interpret a transient missing mapping as met, or block the encoder behind the remap lock. | crates/victory-gpu/src/list.rs:2162 | direct |
| `VICTORY_FAULT_TRACKING` | 行为（runtime） | 未判定：走 match 默认分支，需人工核对 [match/as_deref] | Whether dirty-page tracking (`MEM_WRITE_WATCH` and `PAGE_READONLY` guards) is active. Disabled by default under Wine on Darwin/Rosetta 2 where AVX masked stores across protected page boundaries abort translation (`VICTORY_FAULT_TRACKING=… | crates/victory-gpu/src/watch.rs:112 | direct |
| `VICTORY_ASK_ONCE` | 行为（runtime） | 未设置：开启（=0 关闭） [is_none_or(v != "0")] | On by default since run 81 (with card buffers: 375-450 ms a frame against 573-647, the picture unchanged over four minutes); `VICTORY_ASK_ONCE=0` asks per range, as before. | crates/victory-gpu/src/watch.rs:311 | direct |
| `VICTORY_GUARD_ASK` | 安全 | 未设置：关闭（=1 开启） [is_some/ok_and(v == "1")] | A range whose first block the guards hold already (read-only by our hand, or noted absent) is a view: no question to Windows. The question walks the page tables to the end of the pages that share the first one's state, and a guarded view… | crates/victory-gpu/src/watch.rs:571 | direct |
| `VICTORY_KEYS` | 配置 | 未设置：空字符串 / 零值 [unwrap_or_default] | Debugging aid: `VICTORY_KEYS=<seconds>:<key>,...` holds each key for 0.2 s that long after input starts, with or without focus. A key is a letter, a digit, or `Enter`, `Esc`, `Tab`, `Back`, `Up`, `Down`, `Left`, `Right` (the stand-in pad… | crates/victory-hle/src/modules/gameinput.rs:1208 | direct |
| `VICTORY_STALL_DUMP_S` | 诊断 | 未判定：走 match 默认分支，需人工核对 [match/as_deref] | Starts the diagnostics-only present watchdog. `0` disables it. On Wine, suspension is opt-in because the host can be stopped holding its VM lock. | crates/victory-loader/src/stacks.rs:31 | direct |
| `VICTORY_STACKS` | 诊断 | 未设置：走 else 分支（提前返回，功能不启用） [let Ok/Some else] | Reads `VICTORY_STACKS` and, if set, starts a thread that prints every thread's stack at each listed time (seconds from now). | crates/victory-loader/src/stacks.rs:109 | direct |
| `VICTORY_TRAP_LOG` | 诊断 | 未设置：走 else 分支（提前返回，功能不启用） [let Ok/Some else] | In a child process of the next test: calls an unimplemented import that traps, with the crash log where `VICTORY_TRAP_LOG` says. | crates/victory-loader/src/thunks.rs:160 | direct |
| `VICTORY_WRITE_LOG` | 诊断 | 未设置：开启（=0 关闭） [is_none_or(v != "0")] | Thread id (low 32 bits), milliseconds since the first note (high 32). | crates/victory-loader/src/writelog.rs:66 | direct |
| `VICTORY_DUMP_CODE` | 诊断 | 未设置：分支跳过（可选路径，不启用） [if let Ok/Some] | `VICTORY_DUMP_CODE=<dir>`: each program's GFX10 code, by its hash, for `llvm-mc --disassemble -triple=amdgcn -mcpu=gfx1030`. | crates/victory-shader/src/emit/mod.rs:397 | direct |
| `VICTORY_DUMP_IN` | 诊断 | 未设置：报错退出（仅测试/调试路径） [unwrap/expect] | `VICTORY_DUMP_IN=<container> VICTORY_DUMP_OUT=<file> cargo test -p victory-shader --lib dump_translated -- --ignored`: the DXIL a container translates to on a host of 32-lane waves (for `llvm-dis` after stripping the DXIL part header). | crates/victory-shader/src/emit/mod.rs:2521 | direct |
| `VICTORY_DUMP_OUT` | 诊断 | 未设置：报错退出（仅测试/调试路径） [unwrap/expect] | `VICTORY_DUMP_IN=<container> VICTORY_DUMP_OUT=<file> cargo test -p victory-shader --lib dump_translated -- --ignored`: the DXIL a container translates to on a host of 32-lane waves (for `llvm-dis` after stripping the DXIL part header). | crates/victory-shader/src/emit/mod.rs:2522 | direct |
| `VICTORY_DUMP_METAL` | 诊断 | 未设置：关闭（=1 开启） [is_some/ok_and(v == "1")] | `VICTORY_DUMP_METAL=1`: with the Metal backend's settings ([`set_metal_host`]). | crates/victory-shader/src/emit/mod.rs:2524 | direct |
| `VICTORY_DUMP_WORDS` | 诊断 | 未设置：报错退出（仅测试/调试路径） [unwrap/expect] | `VICTORY_DUMP_WORDS=<file of hex dwords> VICTORY_DUMP_OUT=<file> cargo test -p victory-shader --lib dump_native -- --ignored`: [`dump_translated`] for a wave64 compute program of 64 threads given as its body (4 root constants in s0..s3, … | crates/victory-shader/src/emit/mod.rs:2543 | direct |

## memory

| name | 类别 | 未设时默认值 | 作用 | file:line | 来源 |
|---|---|---|---|---|---|
| `VICTORY_MEMORY_MAP` | 诊断 | 未设置：开启（=0 关闭） [is_none_or(v != "0")] | Whether the address space is walked for the memory map line ([`log_memory_map`]). On by default (this module is in diagnostics builds only); `VICTORY_MEMORY_MAP=0` leaves the walk out. | crates/victory-gpu/src/copystat.rs:487 | direct |
| `VICTORY_ROOT_VIEW_MB` | 安全 | 未设置：无上限（u64::MAX） [map_or(u64::MAX, ...)] | The host address of a root view: its buffer's host copy, or for a constant buffer not 256-byte aligned there (the console needs 16) a copy in upload memory. shortcut: a root view has no size; constant buffers are taken as 64 KiB (cut at … | crates/victory-gpu/src/draw.rs:598 | direct |
| `VICTORY_ROOT_UAV_MB` | 安全 | 未设置：无上限（u64::MAX） [map_or(u64::MAX, ...)] | must be dropped. shortcut: a root view has no size: the view, the refresh and the copy back cover all that is left of the title's buffer (`VICTORY_ROOT_UAV_MB` sets a limit for all three). | crates/victory-gpu/src/draw.rs:1389 | direct |
| `VICTORY_MAC_RAM_BUDGET_MB` | 安全 | 未设置：32768 [unwrap_or] | Room for discretionary caches, not a limit on the title's own allocations. Don't rely on DXGI's local-memory budget on a unified-memory Mac. | crates/victory-gpu/src/host.rs:135 | direct |
| `VICTORY_SCRATCH_POOL` | 行为（d3d12） | 未设置：开启（=0 关闭） [is_none_or(v != "0")] | Whether lists share their scratch chunks: a list takes a chunk when it first needs one, a small one first, and gives all of them back when it is reset or dropped, for the next list. Before, a list kept every chunk it ever took (4 MiB eac… | crates/victory-gpu/src/host.rs:1578 | direct |
| `VICTORY_INPLACE_PROBE` | 行为（d3d12） | 未设置：0 [unwrap_or] | `VICTORY_INPLACE_PROBE`: 0 (unset) nothing; 1 the probe on memory of its own at the first sweep, and the census 30 and 150 seconds later; 2 also opens one part of the title's own memory for a moment at the first census. | crates/victory-gpu/src/inplace.rs:63 | direct |
| `VICTORY_INPLACE` | 行为（d3d12） | 未设置：0 [unwrap_or] | the title maps pages. What it assumes, for 2: nothing reads title memory that a submission not yet run writes through such a buffer. With every submission waited for (the default) that holds; with `VICTORY_LATE_WAIT` it does not, since t… | crates/victory-gpu/src/inplace.rs:90 | direct |
| `VICTORY_INPLACE_MB` | 行为（d3d12） | 未设置：4096 [unwrap_or] | The most title memory in place at once, in bytes (`VICTORY_INPLACE_MB`, 4096): opening locks the pages into the PC's memory, also those the title never touched. | crates/victory-gpu/src/inplace.rs:98 | direct |
| `VICTORY_INPLACE_PROBE_MB` | 行为（d3d12） | 未设置：64usize [unwrap_or] | （注释缺失；语义需人工核对） | crates/victory-gpu/src/inplace.rs:1080 | direct |
| `VICTORY_CARD_BUFFERS` | 行为（d3d12） | 未设置：开启（=0 关闭） [is_none_or(v != "0")] | before, and the ranges that changed in it are copied to the card's side before each submission (`Host::card_before`). What shaders wrote is found on the card: after the submission's lists a compute pass of ours compares each declared ran… | crates/victory-gpu/src/shadow.rs:156 | direct |
| `VICTORY_CARD_BUFFERS_MB` | 行为（d3d12） | 未设置：1024（闭包形参默认值） [closure-default] | From 1 MiB up and 1,024 MB in all by default (it was 16 and 512): the shader writes of the smaller buffers are then found by the card's hashes too, and with that the first room's walls were drawn in every run. | crates/victory-gpu/src/shadow.rs:175 | closure |
| `VICTORY_CARD_BUFFERS_MIN_MB` | 行为（d3d12） | 未设置：1（闭包形参默认值） [closure-default] | From 1 MiB up and 1,024 MB in all by default (it was 16 and 512): the shader writes of the smaller buffers are then found by the card's hashes too, and with that the first room's walls were drawn in every run. | crates/victory-gpu/src/shadow.rs:175 | closure |
| `VICTORY_CARD_WINDOWS_MB` | 行为（d3d12） | 未设置：0 [unwrap_or] | Shaders write none of them (run 91: "0.0 MB compared in 0 ranges of windows"), so a window on the card needs only what a card copy has already: the CPU's side takes title memory as before, and what changed in it goes up before each submi… | crates/victory-gpu/src/shadow.rs:269 | direct |
| `VICTORY_KEEP_SNAPSHOTS` | 诊断 | 未设置：关闭（=1 开启） [is_some/ok_and(v == "1")] | a frame (72-86 ms in gameplay, runs 61 and 62) for buffers of which 100 MB changed. Kept, a piece of it is taken again only after something changed the copy there: a refresh from title memory ([`Shadow::copy`]), shader writes found after… | crates/victory-gpu/src/shadow.rs:1898 | direct |
| `VICTORY_KEEP_SNAPSHOTS_MB` | 诊断 | 未设置：256 [unwrap_or] | `VICTORY_KEEP_SNAPSHOTS_MB`, 256 unless set (it was 768: run 80, with kept snapshots beside copies in the card's memory, ran the PC out of memory in 27 s; kept snapshots are the PC's memory, all of it resident). | crates/victory-gpu/src/shadow.rs:1909 | direct |
| `VICTORY_COMMITTED_QUERY` | 行为（runtime） | 未设置：关闭（=1 开启） [is_some/ok_and(v == "1")] | Whether the two questions above and below are put to `VirtualQuery`, as they were (`VICTORY_COMMITTED_QUERY=1`). `VirtualQuery` answers with the length of the run of pages in the same state, which it finds by walking the page tables to t… | crates/victory-gpu/src/texture.rs:1147 | direct |
| `VICTORY_MAPPED_BY_PAGE` | 行为（runtime） | 未设置：关闭（=1 开启） [is_some/ok_and(v == "1")] | one not there. With neither the first nor the last page committed the answer is none without a look at the pages between (two queries for the slots whose texture is away, which are asked again and again). | crates/victory-gpu/src/texture.rs:1232 | direct |
| `VICTORY_XMEM_PERSISTENT` | 行为（runtime） | 未设置：开启（=0 关闭） [!is_some_and(v == "0")] | SAFETY: our handle; title views keep the section alive on their own. | crates/victory-hle/src/modules/xmem.rs:384 | direct |
| `VICTORY_XMEM_MIRRORS` | 安全 | 未设置：8192 [unwrap_or] | Mirrors at most (`VICTORY_XMEM_MIRRORS`, default 8192; 0: none, ranges across discontiguous views then get spans at title addresses as before). | crates/victory-hle/src/modules/xmem.rs:687 | direct |

## loader

| name | 类别 | 未设时默认值 | 作用 | file:line | 来源 |
|---|---|---|---|---|---|
| `VICTORY_METAL_ARCHIVE_SAVE_EVERY` | 行为（metal） | 未判定：经本地 helper 读取，默认值见 helper 实现 [helper-arg] | After a pipeline was made: starts a save when enough is new. | crates/victory-gpu/src/backend/metal_archive.rs:129 | helper |
| `VICTORY_METAL_ARCHIVE_SAVE_SECS` | 行为（metal） | 未判定：经本地 helper 读取，默认值见 helper 实现 [helper-arg] | After a pipeline was made: starts a save when enough is new. | crates/victory-gpu/src/backend/metal_archive.rs:130 | helper |
| `VICTORY_SAVE_STOP` | 诊断 | 未设置：走 else 分支（提前返回，功能不启用） [let Ok/Some else] | In a child process of the crash test, stops for good at the step `VICTORY_SAVE_STOP` names and says so. | crates/victory-hle/src/modules/xgamesave.rs:960 | direct |
| `VICTORY_SAVE_CHILD` | 诊断 | 未设置：走 else 分支（提前返回，功能不启用） [tuple else] | Run by the crash test in a child process; does nothing otherwise. | crates/victory-hle/src/modules/xgamesave.rs:1012 | direct |
| `VICTORY_SAVE_OP` | 诊断 | 未设置：走 else 分支（提前返回，功能不启用） [tuple else] | Run by the crash test in a child process; does nothing otherwise. | crates/victory-hle/src/modules/xgamesave.rs:1012 | direct |
| `VICTORY_DUMP_THREADS` | 诊断 | 未设置：功能不启用（L3 手工补录） | `VICTORY_DUMP_THREADS=<seconds>`: after that long (0: at the first breakpoint or unhandled access violation), log what every title thread is doing (native macOS host, L3). | crates/victory-loader/src/native/dump.rs:19 | direct |
| `VICTORY_WATCH_MEM` | 诊断 | 未设置：功能不启用（L3 手工补录） | `VICTORY_WATCH_MEM=<hex address>`: every second, log the qwords of the 4 KiB around it that changed (data only; native host). | crates/victory-loader/src/native/dump.rs:30 | direct |
| `VICTORY_DUMP_MEM` | 诊断 | 未设置：功能不启用（L3 手工补录） | With `VICTORY_DUMP_THREADS`: `<hex address>,<qwords>` logged in the dump (native host). | crates/victory-loader/src/native/dump.rs:109 | direct |
| `VICTORY_FIND_QWORD` | 诊断 | 未设置：功能不启用（L3 手工补录） | With `VICTORY_DUMP_THREADS`: every resident qword equal to one of the values is logged (native host). | crates/victory-loader/src/native/dump.rs:118 | direct |
| `VICTORY_DUMP_REGS` | 诊断 | 未设置：关闭（变量存在则开启）（L3 手工补录） | With `VICTORY_DUMP_THREADS`: also each thread's registers (native host). | crates/victory-loader/src/native/dump.rs:343 | direct |
| `VICTORY_DUMP_STACK` | 诊断 | 未设置：关闭（变量存在则开启）（L3 手工补录） | With `VICTORY_DUMP_THREADS`: also raw stack words when the unwound chain is short (native host). | crates/victory-loader/src/native/dump.rs:362 | direct |
| `VICTORY_PEEK` | 诊断 | 未设置：功能不启用（L3 手工补录） | `VICTORY_PEEK=rva,rva,...`: at a first-chance exception, log those qwords of the faulting image (native host). | crates/victory-loader/src/native/seh/dispatch.rs:405 | direct |
| `VICTORY_PROFILE` | 诊断 | 未设置：功能不启用（L3 手工补录） | `VICTORY_PROFILE=<seconds>`: every title-to-host call is timed and the table logged that often (native host). | crates/victory-loader/src/native/bridge.rs:344 | direct |
| `VICTORY_TRACE_IMPORTS` | 诊断 | 未设置：关闭（变量存在且不为 0 则开启）（L3 手工补录） | Log every call of an import through the bridge (native host). | crates/victory-loader/src/native/bridge.rs:396 | direct |
| `VICTORY_TRACE_FAILS` | 诊断 | 未设置：关闭（0）（L3 手工补录） | 1: log host methods returning a failing HRESULT, 2: every call (native host). | crates/victory-loader/src/native/bridge.rs:439 | direct |
| `VICTORY_TRACE_CALLBACKS` | 诊断 | 未设置：关闭（变量存在则开启）（L3 手工补录） | Log host-to-title callbacks (native host). | crates/victory-loader/src/native/bridge.rs:812 | direct |
| `VICTORY_TRACE_FILES` | 诊断 | 未设置：关闭（变量存在则开启）（L3 手工补录） | Log every `CreateFile` of the native macOS host (path, access). | crates/victory-hle/src/host_posix/files.rs:196 | direct |
| `VICTORY_TRACE_HANDLES` | 诊断 | 未设置：关闭（变量存在则开启）（L3 手工补录） | Log handles made, waited on and released by the native macOS host. | crates/victory-hle/src/host_posix.rs:481 | direct |
| `VICTORY_WATCH_HANDLE` | 诊断 | 未设置：功能不启用（L3 手工补录） | `VICTORY_WATCH_HANDLE=<hex>` (with `VICTORY_TRACE_HANDLES`): every wait and release on that handle. | crates/victory-hle/src/host_posix.rs:691 | direct |
| `VICTORY_WASAPI_WAV` | 诊断 | 未设置：功能不启用（L3 手工补录） | `VICTORY_WASAPI_WAV=<file>`: what reaches the audio device on the native macOS host, as a float WAV. | crates/victory-hle/src/host_posix/wasapi.rs:284 | direct |
| `VICTORY_UCRT_IMPORTS` | 诊断 | 未设置：测试跳过（仅测试）（L3 手工补录） | Test only: a `--list-imports` dry-run output whose UCRT imports must all resolve. | crates/victory-hle/src/host_posix/ucrt.rs:308 | direct |
| `VICTORY_UCRT_MISSING` | 诊断 | 仅测试（L3 手工补录） | Test only: a name the CRT environment test expects unset. | crates/victory-hle/src/host_posix/ucrt/runtime.rs:1014 | direct |
| `VICTORY_UCRT_T` | 诊断 | 仅测试（L3 手工补录） | Test only: set and read by the CRT environment test. | crates/victory-hle/src/host_posix/ucrt/runtime.rs:1004 | direct |
| `VICTORY_CASE_TEST` | 诊断 | 仅测试（L3 手工补录） | Test only: set and read by the CRT environment test. | crates/victory-hle/src/host_posix/ucrt/runtime.rs:1072 | direct |
| `VICTORY_TEST_ENV_5E2B` | 诊断 | 仅测试（L3 手工补录） | Test only: set and read by the environment API test. | crates/victory-hle/src/host_posix/system.rs:2738 | direct |
| `VICTORY_INSN_PATCH` | 安全 | 未设置：开启（true） [map_or(true, ...)] | Padding runs taken (start, end). | crates/victory-loader/src/console_patch.rs:260 | direct |
| `VICTORY_EXIT_CHILD` | 诊断 | 未设置：为真（变量存在则为假） [is_none()] | In a child process of the next test: ends the other threads but one kept thread, and checks that a busy thread stopped and the kept one did not. | crates/victory-loader/src/threads.rs:407 | direct |

## formats

| name | 类别 | 未设时默认值 | 作用 | file:line | 来源 |
|---|---|---|---|---|---|
| `VICTORY_BCPACK_TABLES` | 诊断 | 未设置：报错退出（仅测试/调试路径） [unwrap/expect] | Compares with reference outputs made outside the repository: `VICTORY_BCPACK_TABLES` (the table file) and `VICTORY_BCPACK_CASES`, a directory of `<name>.bc<n>` packed chunks with `<name>.out` beside them. | crates/victory-formats/src/bcpack.rs:1576 | direct |
| `VICTORY_BCPACK_CASES` | 诊断 | 未设置：报错退出（仅测试/调试路径） [unwrap/expect] | Compares with reference outputs made outside the repository: `VICTORY_BCPACK_TABLES` (the table file) and `VICTORY_BCPACK_CASES`, a directory of `<name>.bc<n>` packed chunks with `<name>.out` beside them. | crates/victory-formats/src/bcpack.rs:1577 | direct |

## config

| name | 类别 | 未设时默认值 | 作用 | file:line | 来源 |
|---|---|---|---|---|---|
| `VICTORY_CONFIG` | 配置 | 未设置：None（可选路径） [map(PathBuf::from)] | Loads configuration from the environment and the config file. | crates/victory-core/src/config.rs:49 | direct |
| `VICTORY_CACHE_DIR` | 配置 | 未判定：经本地 helper 读取，默认值见 helper 实现 [helper-arg] | （注释缺失；语义需人工核对） | crates/victory-core/src/config.rs:88 | helper |
| `VICTORY_DATA_DIR` | 配置 | 未判定：经本地 helper 读取，默认值见 helper 实现 [helper-arg] | （注释缺失；语义需人工核对） | crates/victory-core/src/config.rs:91 | helper |
| `VICTORY_GAME_DIR` | 配置 | 未判定：经本地 helper 读取，默认值见 helper 实现 [helper-arg] | （注释缺失；语义需人工核对） | crates/victory-core/src/config.rs:95 | helper |
| `VICTORY_METAL_CACHE` | 配置 | 未设置：None（可选路径，留空等同未设置） [filter/map optional path] | Where Metal Shader Converter's output for a shader and root signature is kept between runs: `VICTORY_METAL_CACHE`, else `<VICTORY_CACHE_DIR>/metal`. The name is a hash of the DXIL, the signature and the converter version. | crates/victory-gpu/src/backend/metal.rs:2751 | direct |
| `VICTORY_DISPLAY_MODE` | 配置 | 未设置：None（可选） [.ok()] | The size of the display the console reports: `VICTORY_DISPLAY_MODE=WxH` if set (as a console reports the television it is plugged into: a Series X on a 1080p set lists a 1080p mode), else 3840x2160. shortcut: not yet the host display's o… | crates/victory-gpu/src/dxgi.rs:230 | direct |

## host-gpu

| name | 类别 | 未设时默认值 | 作用 | file:line | 来源 |
|---|---|---|---|---|---|
| `VICTORY_SKIP_TITLE_DLLS` | 诊断 | 未设置：None（可选路径，留空等同未设置） [filter/map optional path] | `VICTORY_SKIP_TITLE_DLLS=<name>[,<name>...]` (diagnosis, default none): title DLLs whose `LoadLibrary` by the title fails as if they were absent. For `amd_fidelityfx_upscaler_xbox.dll` (Series S): its FSR4 shaders are precompiled ISA wit… | apps/victory/src/run.rs:237 | direct |
| `VICTORY_SWEEP` | 行为（d3d12） | 未设置：开启（=0 关闭） [is_none_or(v != "0")] | The in-place probe and census, if asked for (`VICTORY_INPLACE_PROBE`). | crates/victory-gpu/src/host.rs:243 | direct |
| `VICTORY_RT_BUILDER` | 行为（metal） | 未设置：关（看旧的 `VICTORY_BVH_BUILDER=1`）；`on`/`1`：开；`off`/`0`：关 | 游戏的光追加速结构构建器（实验性）。所有阶段必须全部有 Metal 管线才运行（全有或全无）；任何一个阶段被丢弃、间接分发被钳位、按地址视图用完或线程尾无法表示时，本局余下时间关掉。（手工核对） | crates/victory-gpu/src/pipeline.rs:468 | direct |
| `VICTORY_MESH_CLIP_DISCARD` | 行为（translator） | 未设置：走 else 分支（提前返回，功能不启用） [let Ok/Some else] | Still over, with clip distances the pixel shader gets as an input: the mesh shader without them, the pixel shader discarding instead (`victory_shader` `clip_discard`; VICTORY_MESH_CLIP_DISCARD=0: not). | crates/victory-gpu/src/pipeline/host.rs:464 | direct |
| `VICTORY_ACTIVATE_RAYS` | 安全 | 未判定：走 match 默认分支，需人工核对 [match/as_deref] | Whether a shader is left out for what it costs the host's driver: `CS_ScreenProbes_ActivateRays` of the title (39f0e9aeb156a61c, 66,501 instructions, 9,948 branches). As translated before the clean-up passes (`emit::shader_opt`), AMD's t… | crates/victory-gpu/src/pipeline/make.rs:73 | direct |
| `VICTORY_GROUP_BASE_2D` | 行为（translator） | 未判定：读取点在其他文件（见 direct/closure 条目） [cache-list] | and whether 2D compute programs count x from a group base | crates/victory-gpu/src/shader_cache.rs:90 | cache-list |
| `VICTORY_WARM_WINDOWS` | 行为（d3d12） | 未设置：开启（=0 关闭） [is_none_or(v != "0")] | Held from the look to the removal: `loose` hands a copy out under the same lock, so none is handed out in between. | crates/victory-gpu/src/shadow.rs:2041 | direct |
| `VICTORY_WINDOW_KB` | 行为（d3d12） | 未设置：None（可选） [.ok()] | The grid the windows of asks with a length are cut on, in bytes: 4 MiB unless `VICTORY_WINDOW_KB` names a smaller power of two (64 at least). A window is the PC's memory, all of it, however little of it is read: 803 windows held 3.3 GB i… | crates/victory-gpu/src/shadow.rs:3745 | direct |
| `VICTORY_WINDOW_TAILS` | 行为（d3d12） | 未设置：关闭（=1 开启） [is_some/ok_and(v == "1")] | address ever asked for in the cell is memory the host zeroed and nothing reads (513 of run 65's 782 windows were asked for that way, 2,052 MB; of all windows' 3,236 MB, 1,988 MB were ever copied). With this on, the window is the cell's t… | crates/victory-gpu/src/shadow.rs:3784 | direct |
| `VICTORY_RANGE_REMAP` | 行为（runtime） | 未设置：关闭（=1 开启） [is_some/ok_and(v == "1")] | never gave up are "reserved, never committed", and a thread reading them in place takes an access violation: run 71 in `Layout::detile`, run 74 in the hash before it, both under `Staging::refresh_now`, which had asked whether the texture… | crates/victory-gpu/src/watch.rs:900 | direct |
| `VICTORY_DSTORAGE_RETRIES` | 安全 | 未设置：12 [unwrap_or] | A page the title has just made, or a view the host refuses for a moment (commit or address space short while a load maps many at once), can come right a little later: tried again before the request fails (`VICTORY_DSTORAGE_RETRIES`, defa… | crates/victory-hle/src/modules/dstorage.rs:1031 | direct |

## other

| name | 类别 | 未设时默认值 | 作用 | file:line | 来源 |
|---|---|---|---|---|---|
| `VICTORY_ARCHIVE_TEST` | 诊断 | 未设置：走 else 分支（提前返回，功能不启用） [let Ok/Some else] | Run twice (two processes) with `VICTORY_ARCHIVE_TEST` = a `Z:\` path of a file that does not exist yet: the first run compiles three pipelines (misses) and saves; the second loads the file and finds all three (hits, no compile). | crates/victory-metal/src/archive.rs:372 | direct |

## T8 测试脚本自身变量（不属于 victory-fork 运行时开关）

以下变量来自 `metal-backend/T8/run-t8.sh`：它们是测试脚本的内部变量、导出给 Wine/游戏进程的环境变量，或脚本引用的外部输入。**归属测试脚本**，与上表源码开关分开登记。

| name | 归属 | 取值 / 默认 | 备注 |
|---|---|---|---|

## 附录：扫描时跳过的非 VICTORY_ 项

以下调用未列入上表（非 `VICTORY_` 前缀或非常量字面量）：

| 字面量 | file:line | 原因 |
|---|---|---|
| `<non-literal>` | crates/victory-core/src/config.rs:73 | 非 VICTORY_ 前缀或非常量字面量 |
| `LOCALAPPDATA` | crates/victory-core/src/config.rs:131 | 非 VICTORY_ 前缀或非常量字面量 |
| `XDG_CACHE_HOME` | crates/victory-core/src/config.rs:132 | 非 VICTORY_ 前缀或非常量字面量 |
| `HOME` | crates/victory-core/src/config.rs:134 | 非 VICTORY_ 前缀或非常量字面量 |
| `RUST_LOG` | crates/victory-core/src/logging.rs:22 | 非 VICTORY_ 前缀或非常量字面量 |
| `<non-literal>` | crates/victory-gpu/src/backend/metal.rs:787 | 非 VICTORY_ 前缀或非常量字面量 |
| `<non-literal>` | crates/victory-gpu/src/backend/metal_archive.rs:25 | 非 VICTORY_ 前缀或非常量字面量 |
| `REPRO_DXIL` | crates/victory-gpu/src/backend/metal_half_sync_repro_tests.rs:172 | 非 VICTORY_ 前缀或非常量字面量 |
| `<non-literal>` | crates/victory-gpu/src/backend/metal_mirrors.rs:32 | 非 VICTORY_ 前缀或非常量字面量 |
| `<non-literal>` | crates/victory-gpu/src/backend/metal_package.rs:853 | 非 VICTORY_ 前缀或非常量字面量 |
| `<non-literal>` | crates/victory-gpu/src/backend/metal_package_inspect.rs:172 | 非 VICTORY_ 前缀或非常量字面量 |
| `F85_DXIL_DIR` | crates/victory-gpu/src/backend/metal_package_tests.rs:235 | 非 VICTORY_ 前缀或非常量字面量 |
| `F37_DXIL_DIR` | crates/victory-gpu/src/backend/metal_package_tests.rs:1162 | 非 VICTORY_ 前缀或非常量字面量 |
| `F37_DXIL_DIR` | crates/victory-gpu/src/backend/metal_prebuild_tests.rs:164 | 非 VICTORY_ 前缀或非常量字面量 |
| `F85_DXIL_DIR` | crates/victory-gpu/src/backend/metal_static_sampler_repro_tests.rs:12 | 非 VICTORY_ 前缀或非常量字面量 |
| `F85_DXIL_DIR` | crates/victory-gpu/src/backend/metal_submit_tests.rs:9 | 非 VICTORY_ 前缀或非常量字面量 |
| `F59_DXIL` | crates/victory-gpu/src/backend/metal_texture/descriptor_coverage.rs:200 | 非 VICTORY_ 前缀或非常量字面量 |
| `F59_CASE` | crates/victory-gpu/src/backend/metal_texture/descriptor_coverage.rs:204 | 非 VICTORY_ 前缀或非常量字面量 |
| `F59_STRICT` | crates/victory-gpu/src/backend/metal_texture/descriptor_coverage.rs:209 | 非 VICTORY_ 前缀或非常量字面量 |
| `<non-literal>` | crates/victory-gpu/src/backend/metal_texture.rs:1573 | 非 VICTORY_ 前缀或非常量字面量 |
| `<non-literal>` | crates/victory-gpu/src/backend/metal_work.rs:241 | 非 VICTORY_ 前缀或非常量字面量 |
| `<non-literal>` | crates/victory-gpu/src/draw.rs:92 | 非 VICTORY_ 前缀或非常量字面量 |
| `set {name} to the compiled DXIL` | crates/victory-gpu/src/primitive/d3d12_test.rs:14 | 非 VICTORY_ 前缀或非常量字面量 |
| `<non-literal>` | crates/victory-gpu/src/shader_cache.rs:94 | 非 VICTORY_ 前缀或非常量字面量 |
| `<non-literal>` | crates/victory-gpu/src/shadow.rs:169 | 非 VICTORY_ 前缀或非常量字面量 |
| `<non-literal>` | crates/victory-gpu/src/watch.rs:149 | 非 VICTORY_ 前缀或非常量字面量 |
| `<non-literal>` | crates/victory-hle/src/modules/audio/capture.rs:84 | 非 VICTORY_ 前缀或非常量字面量 |
| `<non-literal>` | crates/victory-hle/src/modules/lifecycle.rs:272 | 非 VICTORY_ 前缀或非常量字面量 |
| `<non-literal>` | crates/victory-metal/src/exec/mod.rs:113 | 非 VICTORY_ 前缀或非常量字面量 |
| `F42_SHADER_DIR` | crates/victory-metal/src/indirect/tests.rs:586 | 非 VICTORY_ 前缀或非常量字面量 |
| `<non-literal>` | crates/victory-metal/src/indirect.rs:137 | 非 VICTORY_ 前缀或非常量字面量 |
| `LOCK_TEST_STEPS` | crates/victory-metal/src/residency_lock_tests.rs:47 | 非 VICTORY_ 前缀或非常量字面量 |
| `LOCK_TEST_BUFFERS` | crates/victory-metal/src/residency_lock_tests.rs:48 | 非 VICTORY_ 前缀或非常量字面量 |
| `LOCK_TEST_MB` | crates/victory-metal/src/residency_lock_tests.rs:95 | 非 VICTORY_ 前缀或非常量字面量 |
| `LOCK_TEST_ARCHIVE` | crates/victory-metal/src/residency_lock_tests.rs:126 | 非 VICTORY_ 前缀或非常量字面量 |
| `LOCK_TEST_THREADS` | crates/victory-metal/src/residency_lock_tests.rs:133 | 非 VICTORY_ 前缀或非常量字面量 |
| `LOCK_TEST_EACH` | crates/victory-metal/src/residency_lock_tests.rs:134 | 非 VICTORY_ 前缀或非常量字面量 |
| `SURVEY_HOST_WAVE` | crates/victory-shader/examples/survey.rs:18 | 非 VICTORY_ 前缀或非常量字面量 |
| `SURVEY_METAL` | crates/victory-shader/examples/survey.rs:25 | 非 VICTORY_ 前缀或非常量字面量 |
| `SURVEY_F64` | crates/victory-shader/examples/survey.rs:28 | 非 VICTORY_ 前缀或非常量字面量 |
| `SURVEY_SPILLED` | crates/victory-shader/examples/survey.rs:32 | 非 VICTORY_ 前缀或非常量字面量 |
| `SURVEY_OUT` | crates/victory-shader/examples/survey.rs:33 | 非 VICTORY_ 前缀或非常量字面量 |
| `SURVEY_HOST_WAVE` | crates/victory-shader/examples/why.rs:3 | 非 VICTORY_ 前缀或非常量字面量 |
| `<non-literal>` | crates/victory-shader/src/emit/mod.rs:1237 | 非 VICTORY_ 前缀或非常量字面量 |
