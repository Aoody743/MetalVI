#include <metal_stdlib>
using namespace metal;

struct Options {
    // 15 words (60 bytes), in the order of `values` in indirect.rs.
    // `groups` (non-zero: bounded) is the dispatch budget, `mesh_groups`
    // the mesh draw and rectangle segment budget, `inputs` the draw budget,
    // `uncut` the budget of a dispatch record not cut in segments.
    uint kind, stride, max_count, has_count, index_capacity, object_stride, mesh_threads, groups, inputs, trace, segments, segment_groups, first, mesh_groups, uncut;
};

struct Record {
    uint words[5];
};

struct TraceRecord {
    uint raw_count, active;
    Record before, after;
};

kernel void translate_indirect(device const uint *src [[buffer(0)]],
                               device const uint *count [[buffer(1)]],
                               device Record *dst [[buffer(2)]],
                               constant Options &opts [[buffer(3)]],
                               device Record *draw_params [[buffer(4)]],
                               device atomic_uint *clamped [[buffer(5)]],
                               device uint *trace [[buffer(6)]],
                               device atomic_uint *stop [[buffer(7)]],
                               uint id [[thread_position_in_grid]]) {
    // The stop word (stop.rs): once a safety stop raises it, every record is
    // empty, also in command buffers committed before. An atomic load, so a
    // CPU store made while this command buffer runs is seen.
    bool stopped = atomic_load_explicit(stop, memory_order_relaxed) != 0u;
    // Rectangle records (kind 11) are cut into `segments` draws of at most
    // `groups` object groups each, in vertex order; `id` is the output
    // record, `rec` the source record. Other kinds: one output per record.
    // Dispatch records (kind 2) of a program with a group base are cut the
    // same way along x, `segment_groups` groups each (see `RECT_SEGMENTS`
    // and `DispatchSegments` on the host side).
    uint segs = (opts.kind == 11 || opts.kind == 2) && opts.groups ? max(opts.segments, 1u) : 1u;
    uint rec = id / segs, seg = id % segs;
    if (rec >= opts.max_count) return;
    Record result = {};
    Record original = {};
    // `first`: these records start at that record of the title's list (a
    // list of more than RECORD_LIMIT records encoded in parts); the count is
    // the whole list's.
    uint raw_count = stopped ? 0u : (opts.has_count ? *count : opts.first + opts.max_count);
    uint live = stopped ? 0u : min(opts.max_count, raw_count > opts.first ? raw_count - opts.first : 0u);
    if (rec < live) {
        device const uint *args = src + ulong(rec) * opts.stride;
        uint words = opts.kind == 0 || opts.kind == 11 ? 4 : (opts.kind == 1 ? 5 : 3);
        for (uint i = 0; i < words; ++i) result.words[i] = args[i];
        original = result;
        if (opts.kind == 1) {
            uint first = result.words[2];
            if (first >= opts.index_capacity) {
                result = {};
            } else {
                result.words[0] = min(result.words[0], opts.index_capacity - first);
            }
        }
        if (opts.groups) {
            if (opts.kind == 2 && segs > 1) {
                // x in segments of `segment_groups`: segment `seg` starts at
                // group seg * segment_groups (the program adds that base).
                // Only one-row dispatches (y = z = 1); others as before, in
                // the first segment.
                if (result.words[1] == 1 && result.words[2] == 1) {
                    ulong total = ulong(result.words[0]);
                    ulong covered = min(total, ulong(opts.segment_groups) * ulong(segs));
                    ulong first = ulong(seg) * ulong(opts.segment_groups);
                    result.words[0] = first < covered ? uint(min(ulong(opts.segment_groups), covered - first)) : 0u;
                    if (result.words[0] == 0) result = {};
                    if (seg == 0 && covered != total) atomic_fetch_add_explicit(clamped, 1u, memory_order_relaxed);
                } else if (seg == 0) {
                    uint remaining = opts.uncut;
                    for (uint axis = 0; axis < 3; ++axis) {
                        result.words[axis] = min(result.words[axis], remaining);
                        remaining /= max(1u, result.words[axis]);
                    }
                    bool changed = false;
                    for (uint i = 0; i < 3; ++i) changed |= original.words[i] != result.words[i];
                    if (changed) atomic_fetch_add_explicit(clamped, 1u, memory_order_relaxed);
                } else {
                    result = {};
                }
            } else if (opts.kind == 2 || opts.kind == 10 || opts.kind == 12) {
                if (opts.kind == 12 && (result.words[1] != 1 || result.words[2] != 1)) {
                    result = {};
                } else {
                    // A dispatch here is not cut in segments: the uncut budget.
                    uint remaining = opts.kind == 2 ? opts.uncut : opts.mesh_groups;
                    for (uint axis = 0; axis < 3; ++axis) {
                        result.words[axis] = min(result.words[axis], remaining);
                        remaining /= max(1u, result.words[axis]);
                    }
                }
            } else if (opts.kind == 11) {
                // This segment's whole rectangles: at most `groups` object
                // groups of `object_stride` vertices per draw.
                uint instances = min(result.words[1], opts.mesh_groups);
                uint chunk = (opts.mesh_groups / max(instances, 1u)) * opts.object_stride;
                chunk -= chunk % 3;
                ulong total = ulong(result.words[0] - result.words[0] % 3);
                ulong covered = min(total, ulong(chunk) * ulong(segs));
                ulong first = ulong(seg) * ulong(chunk);
                uint n = first < covered ? uint(min(ulong(chunk), covered - first)) : 0u;
                result.words[0] = n;
                result.words[1] = instances;
                result.words[2] = original.words[2] + uint(first);
                // Counted once per record: what no segment covers.
                if (seg == 0 && (instances != original.words[1] || covered != ulong(original.words[0])))
                    atomic_fetch_add_explicit(clamped, 1u, memory_order_relaxed);
            } else if (ulong(result.words[0]) * ulong(result.words[1]) > ulong(opts.inputs)) {
                // Whole instances first: a record over the budget keeps its
                // full vertex/index count and drops instances (cutting the
                // count drew a part of every instance: slivers of each
                // light volume). Only a count over the budget by itself is
                // cut, to one instance.
                if (result.words[0] >= opts.inputs) {
                    result.words[0] = opts.inputs;
                    result.words[1] = min(result.words[1], 1u);
                } else {
                    result.words[1] = opts.inputs / result.words[0];
                }
            }
            if (opts.kind != 11 && !(opts.kind == 2 && segs > 1)) {
                bool changed = false;
                for (uint i = 0; i < words; ++i) changed |= original.words[i] != result.words[i];
                if (changed) atomic_fetch_add_explicit(clamped, 1u, memory_order_relaxed);
            }
        }
    }
    if (opts.kind == 2) {
        result.words[0] = min(result.words[0], 65535u);
        result.words[1] = min(result.words[1], 65535u);
        result.words[2] = min(result.words[2], 65535u);
        if (result.words[2] != 0 && ulong(result.words[0]) * ulong(result.words[1]) > (1ul << 20) / ulong(result.words[2]))
            result = {};
    }
    if (opts.kind == 12 && (result.words[0] > 65535 || result.words[1] != 1 || result.words[2] != 1))
        result = {};
    if (opts.kind == 11) {
        // GeometryConfig::draw ABI: 20 bytes of args, then at +24 the
        // 24-byte IRRuntimeDrawInfo containing the live instance count.
        uint n = (result.words[0] / 3u) * 3u;
        uint instances = result.words[1];
        if (n == 0 || instances == 0 || n > (1u << 24) || instances > 65535u || ulong(n) * ulong(instances) > (1ul << 26)) {
            n = 0;
            instances = 0;
        }
        uint groups_x = n ? (n + opts.object_stride - 1u) / opts.object_stride : 0u;
        if (groups_x > 65535u || ulong(groups_x) * ulong(instances) > (1ul << 20)) {
            n = 0;
            instances = 0;
            groups_x = 0;
        }
        device uint *p = (device uint *)draw_params + ulong(id) * 12;
        p[0] = n; p[1] = instances; p[2] = result.words[2]; p[3] = result.words[3]; p[4] = 0; p[5] = 0;
        p[6] = 0x03030000; p[7] = opts.mesh_threads | (opts.object_stride << 16);
        p[8] = opts.mesh_threads | (1u << 16); p[9] = (opts.object_stride / 3u) | (3u << 16);
        p[10] = 0; p[11] = 0;
        result = {};
        if (groups_x != 0 && instances != 0) {
            result.words[0] = groups_x;
            result.words[1] = instances;
            result.words[2] = 1;
        }
    }
    if (opts.kind <= 1 && (result.words[0] > (1u << 24) || result.words[1] > 65535u || ulong(result.words[0]) * ulong(result.words[1]) > (1ul << 26)))
        result = {};
    dst[id] = result;
    if (opts.kind <= 1) draw_params[id] = result;
    if (opts.trace && seg == 0) {
        reinterpret_cast<device TraceRecord *>(trace)[rec] = {raw_count, uint(rec < live), original, result};
    }
}
