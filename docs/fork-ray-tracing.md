# Ray tracing in this fork: what the title does and what has been built

Status, 2026-11-25: **nothing is lit by ray tracing yet.** Most of the
machinery translates and is unit-tested; it has not yet run end to end in the
game. Everything here is off by default.

## What the title does

The title's indirect light (probes, bounce, reflections) and the
shadows of its lamps and sun are ray traced. Without them, anything the sun
does not hit directly is black: interiors, the shadowed side of a face, rooms
lit only by lamps.

The title does not use a ray-tracing API:

- Traversal is ordinary compute-shader code: a per-thread stack in shared
  memory, and loads through raw 40-bit addresses of title memory.
- The static world's acceleration structures ship pre-built in the title's
  data, in the console GPU's native node format (64-byte nodes: box nodes with
  four children and 16-bit float bounds, 128-byte box nodes with 32-bit float
  bounds, triangle nodes, instance nodes). They are unpacked on the GPU.
- A set of builder programs (from the title's `XboxBvhBuilder.dll`, 52 compute
  programs) builds and refits the dynamic structures on the GPU every frame.
- Only the per-node test is hardware: the instructions
  `image_bvh64_intersect_ray` and `image_bvh_intersect_ray`. One call tests a
  ray against a box node's four children (returning the hit children, nearest
  first) or against a triangle node (returning the intersection's numerator,
  denominator and barycentric numerators).

So mapping this onto the host's own ray tracing (DXR) is not practical: the
layer would have to know the geometry behind structures the title never
describes to it, and the traversal loops live in 64 of the title's own
programs. This fork runs the title's builder and traversal as translated
shaders and emulates the one instruction.

## What this fork adds

1. **The builder programs translate** (49 of 52; all that the title creates in
   the scenes tested). They pass buffer addresses in a spilled parameter table
   rather than in descriptors. Added: the spilled user-data table, root
   unordered-access views (translator and host binding), byte and 16-bit buffer
   accesses, and several control-flow shapes.
2. **Title memory by raw address from shaders.** A directory with one entry per
   64 KiB of title address space leads a shader to the layer's host copy of
   that memory; loads, stores, atomic add/sub and float min/max go through it.
   Before a dispatch the host makes ready the memory its root views and root
   constants name.
3. **The ray test, emulated in DXIL.** Four slab tests and a sorting network
   for box nodes; a watertight ray/triangle test for triangle nodes; both forms
   of the instruction. A plain Rust reference lives in
   `crates/victory-shader/src/bvh.rs`; tests run the emitted DXIL on the GPU
   over 311 ray/node cases and compare with the reference bit for bit.
4. **The trace and shading programs translate** (59 of 64 trace programs, and
   the irradiance-cache shading program). This needed lane masks treated as
   plain numbers on some paths, and exact forms for programs written for
   64-lane waves running on a GPU with 32-lane waves.
5. **A safety rule on the host side.** The builder's stages run only while
   every builder pipeline the title has created has a host pipeline; otherwise
   none run (`VICTORY_BVH_BUILDER=1` asks for it; `VICTORY_BVH_QUARANTINE=1`
   also keeps the builder's stores out of title memory, for a first test). A
   partly working builder wrote garbage bounds into title memory and crashed
   the title.

## On the Metal path (2026-11-29)

- `VICTORY_RT_BUILDER=on|off` (default off; the older `VICTORY_BVH_BUILDER=1`
  still asks when the new switch is unset). `VICTORY_RT_RESOLVE=0` leaves the
  1,000 hit-shading programs (`CS_RaytracingResolve_*`) out even with the
  builder on; unset, they follow the builder.
- All 52 builder programs translate with the Metal settings and MSC 4.0.3
  converts them (`survey` with `SURVEY_METAL=1 SURVEY_SPILLED=1`).
- All or none on Metal too: the builder runs only when every builder pipeline
  also has a Metal pipeline, and it is turned off for the rest of the run
  when the Metal path drops one of its dispatches, when a command buffer with
  one of its indirect dispatches had records clamped (none of its programs
  has a group base, so an indirect dispatch is cut at
  `VICTORY_METAL_INDIRECT_GROUPS` groups, default 32), or when title memory
  by address runs out of view numbers. What is already recorded still runs.
- `VICTORY_BVH_QUARANTINE` has no effect there: Metal's title memory by
  address is zero copy, the stores land in title memory.
- The node test (`image_bvh(64)_intersect_ray`) is checked through MSC and
  Metal against `bvh.rs` (`backend/metal_rt_builder_tests.rs`), as is the
  builder's `PrefixSum256` against a CPU prefix sum.
- `DispatchX` tails: 14 of the builder's programs (wave64 ones, which Metal's
  32-lane waves run as two exchanging halves, and those with group barriers)
  had no tail, so a partial last group was refused and the builder turned
  off (run3-rtB-1129-1020: Box32Rehydration). Their lanes past the count now
  run on as lanes outside EXEC (`victory-shader` `emit/tail_lanes.rs`): their
  stores and atomics are guarded, and wave counts, prefixes and reductions
  leave them out. `VICTORY_TAIL_LANES=0` restores the refusal. Checked on
  Metal with a wave64 program and with `PrefixSum256` on partial groups.
- `VICTORY_RT_INDIRECT_GROUPS=<n>`: the indirect clamp's groups a record for
  the builder's dispatches only (default: `VICTORY_METAL_INDIRECT_GROUPS`).
  The log names each builder pipeline's first partial-group (`Tail`) and
  indirect dispatch.
- Not yet seen in a game run; no frame package holds builder dispatches yet.

## Known gaps

- On the D3D12 path, with `VICTORY_BVH_BUILDER=1` the builder may still stay
  off in a real run: a few of its pipelines were refused by the host (64-lane
  waves on a 32-lane GPU).
- Five shadow-mask trace programs do not translate yet.
- An access to a title page that has no host copy is lost (a read gives zero, a
  store is dropped).
- Not publicly documented, and assumed: the instruction's rounding, the order
  of two boxes entered at the same distance, and the result for a ray exactly
  through an edge.
- Cost on the GPU is unmeasured.

## Where to look

- `crates/victory-shader/src/bvh.rs`: the reference for the node test.
- `crates/victory-shader/src/emit/lower.rs`: the lowering of the two
  instructions and of memory by address (`Lower::memory`).
- `crates/victory-shader/src/resource.rs`: address tracking for descriptors
  and raw addresses.
- `crates/victory-gpu/src/pipeline.rs`, `draw.rs`: the builder rule and the
  host side of root views and title memory.
