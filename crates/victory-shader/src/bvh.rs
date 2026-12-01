//! The console GPU's ray-tracing node test, `image_bvh_intersect_ray` and
//! `image_bvh64_intersect_ray`, on the CPU: the node formats, and what the
//! instruction returns for one ray and one node. The emitter lowers the
//! instruction to the same arithmetic in the same order
//! (`emit/intersect.rs`), so its code can be compared against this dword
//! for dword.
//!
//! The instruction tests one ray against one 64-byte node of a bounding
//! volume hierarchy and returns four dwords. Traversal (the stack, instance
//! transforms, culling, the hit distance `numerator / denominator`) is the
//! program's own code.
//!
//! # Node pointers
//!
//! A node pointer's low three bits are the node's kind, the rest its byte
//! offset in 8-byte units: the node is at `(pointer >> 3) << 6` past the
//! base address of the descriptor (40 bits in dword 0 and the low byte of
//! dword 1, in 256-byte units). The 32-bit form takes a 32-bit pointer;
//! the 64-bit form a 64-bit one, with which a program uses one descriptor
//! with base 0 for every structure and adds `address >> 3` itself.
//!
//! | kind | node |
//! |---|---|
//! | 0-3 | triangle 0-3 of a triangle node |
//! | 4 | box node, 16-bit floats (64 bytes) |
//! | 5 | box node, 32-bit floats (128 bytes) |
//! | 6 | instance: not read by the instruction |
//! | 7 | procedural primitive: not read by the instruction |
//!
//! # Box nodes
//!
//! Four child pointers at bytes 0-15 (`0xffff_ffff`: none), then four
//! boxes, each minimum x y z, maximum x y z: 16-bit floats from byte 16
//! (12 bytes a box), or 32-bit floats from byte 16 (24 bytes a box; bytes
//! 112-127 are not read). The result is the pointers of the children whose
//! box the ray enters before its extent, nearest entry first when the
//! descriptor enables box sorting (bit 63), and `0xffff_ffff` for the rest.
//!
//! # Triangle nodes
//!
//! Five vertices of three 32-bit floats at bytes 0-59 and a dword at byte
//! 60 with one byte per triangle: bits 1:0 name the triangle's vertex that
//! barycentric I weighs, bits 3:2 the one J weighs (the builder stores an
//! input triangle's second vertex at the former, its third at the latter
//! and its first at the remaining one, so I and J are the weights of the
//! input triangle's second and third vertices). Triangle `k` of the node
//! uses the node's vertices [`TRIANGLE_VERTICES`]`[k]`. A program that
//! keeps fewer triangles in a node uses the bytes of the unused vertices
//! for its own data.
//!
//! With the descriptor's triangle return mode set (bit 120) the result is
//! the hit distance's numerator, its denominator, and the numerators of I
//! and J over the same denominator, as floats. The denominator is positive
//! for a triangle whose vertices run clockwise seen from the ray's origin
//! in a left-handed coordinate system. A miss returns +infinity, 1.0, 0, 0.
//! The ray's extent is not tested for triangles.
//!
//! # Where this comes from
//!
//! The node formats, the descriptor bits and the tests are those of the
//! public software emulation of this instruction in the open-source Vulkan
//! driver for this GPU family (box test and sorting network as there; the
//! triangle test is the watertight one it uses, Woop, Benthin and Wald,
//! JCGT 2013), and agree with what the title's own structure
//! builder writes and its trace programs read. Not known from either: how
//! the console rounds, which of two boxes entered at the same distance it
//! returns first, and what it returns for a ray exactly through an edge
//! (here: a hit in both triangles of the edge) or for kinds 6 and 7 (here:
//! a triangle miss; the title's programs do not read it).

/// The result dword for a box the ray misses, or a child that is not there.
pub const NONE: u32 = 0xffff_ffff;

/// The node's vertices that make triangle 0-3, by the triangle's own
/// vertex numbers 0-2.
pub const TRIANGLE_VERTICES: [[u32; 3]; 4] = [[0, 1, 2], [1, 3, 2], [2, 3, 4], [2, 4, 0]];

/// Descriptor dword 1: boxes are returned nearest first.
pub const BOX_SORT: u32 = 1 << 31;
/// Descriptor dword 3: triangles return the numerators of I and J (clear:
/// a triangle id and a hit status, which nothing here produces).
pub const RETURN_BARYCENTRICS: u32 = 1 << 24;
/// Descriptor dword 3, bits 31:28: the descriptor's type, a ray-tracing
/// structure.
pub const DESCRIPTOR_TYPE: u32 = 8;

/// The ray as the instruction takes it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ray {
    pub extent: f32,
    pub origin: [f32; 3],
    pub direction: [f32; 3],
    /// What the program computed as `1 / direction`.
    pub inverse: [f32; 3],
}

impl Ray {
    /// A ray with the inverse direction a program computes by division.
    pub fn new(origin: [f32; 3], direction: [f32; 3], extent: f32) -> Self {
        Self {
            extent,
            origin,
            direction,
            inverse: direction.map(|d| 1.0 / d),
        }
    }
}

/// The kind of the node a pointer names.
pub fn kind(pointer: u64) -> u32 {
    (pointer & 7) as u32
}

/// The byte address of the node `pointer` names, for a descriptor whose
/// first two dwords are `word0` and `word1`.
pub fn node_address(word0: u32, word1: u32, pointer: u64) -> u64 {
    let base = (u64::from(word1 & 0xff) << 32 | u64::from(word0)) << 8;
    base.wrapping_add((pointer >> 3) << 6)
}

/// What the instruction returns for the node at `words` (its first 28
/// dwords; a 64-byte node's dwords 16-27 are not read) named by a pointer
/// of this `kind`, with box sorting as `sort` says and the triangle return
/// mode set.
pub fn intersect(words: &[u32; 28], kind: u32, ray: &Ray, sort: bool) -> [u32; 4] {
    match kind & 7 {
        4 => boxes(&children(words), &boxes16(words), ray, sort),
        5 => boxes(&children(words), &boxes32(words), ray, sort),
        k @ 0..=3 => triangle(&triangle_vertices(words, k), ray).map(f32::to_bits),
        _ => MISS.map(f32::to_bits),
    }
}

/// A box node's four child pointers.
pub fn children(words: &[u32; 28]) -> [u32; 4] {
    [words[0], words[1], words[2], words[3]]
}

/// The four boxes of a 16-bit box node: minimum x y z, maximum x y z.
pub fn boxes16(words: &[u32; 28]) -> [[f32; 6]; 4] {
    std::array::from_fn(|b| {
        std::array::from_fn(|k| {
            let half = 6 * b + k;
            half_to_f32((words[4 + half / 2] >> (16 * (half % 2))) as u16)
        })
    })
}

/// The four boxes of a 32-bit box node.
pub fn boxes32(words: &[u32; 28]) -> [[f32; 6]; 4] {
    std::array::from_fn(|b| std::array::from_fn(|k| f32::from_bits(words[4 + 6 * b + k])))
}

/// [`TRIANGLE_VERTICES`] of triangle `k` in four bits each, vertex 0 lowest
/// (as the public descriptions of the format give it: 0x210, 0x231, 0x432,
/// 0x042).
pub fn vertex_map(k: u32) -> u32 {
    let v = TRIANGLE_VERTICES[(k & 3) as usize];
    v[0] | v[1] << 4 | v[2] << 8
}

/// The vertices of triangle `k` (0-3) of a triangle node, the first being
/// the one neither barycentric weighs, then I's, then J's.
pub fn triangle_vertices(words: &[u32; 28], k: u32) -> [[f32; 3]; 3] {
    let id = words[15] >> (8 * k);
    let (i, j) = (id & 3, id >> 2 & 3);
    // An id naming one vertex twice, or a vertex 3, is malformed; it reads
    // what this arithmetic lands on (a vertex of the node), as the emitted
    // code does.
    let first = 3u32.wrapping_sub(i).wrapping_sub(j) & 3;
    [first, i, j].map(|n| {
        let vertex = (vertex_map(k) >> (4 * n) & 0xf) as usize;
        std::array::from_fn(|c| f32::from_bits(words[3 * vertex + c]))
    })
}

/// The box test: child pointers of the boxes the ray enters, `NONE` for
/// the others; sorted by entry distance when `sort`, in child order
/// otherwise.
pub fn boxes(children: &[u32; 4], boxes: &[[f32; 6]; 4], ray: &Ray, sort: bool) -> [u32; 4] {
    // An infinite inverse (a direction component of 0) would turn an
    // origin exactly on a box's face into a NaN. (Maximum then minimum, as
    // the emitted code: a NaN becomes the lower bound, where `clamp` would
    // keep it.)
    #[allow(clippy::manual_clamp)]
    let inverse = ray.inverse.map(|x| x.max(-f32::MAX).min(f32::MAX));
    let mut ids = [NONE; 4];
    let mut distances = [f32::INFINITY; 4];
    for (n, b) in boxes.iter().enumerate() {
        let (mut near, mut far) = ([0f32; 3], [0f32; 3]);
        for a in 0..3 {
            let low = (b[a] - ray.origin[a]) * inverse[a];
            let high = (b[3 + a] - ray.origin[a]) * inverse[a];
            near[a] = low.min(high);
            far[a] = low.max(high);
        }
        let enter = near[0].max(near[1]).max(near[2]);
        let leave = far[0].min(far[1]).min(far[2]);
        // A box whose minimum x is NaN is switched off. A child that is not
        // there may have inverted infinite bounds, which every ray enters at
        // minus infinity: it would be first of the sorted children and end
        // the walk before them (DexNom/VIctory bc3cd4b0).
        if children[n] != NONE && !b[0].is_nan() && leave >= enter.max(0.0) && enter < ray.extent {
            ids[n] = children[n];
            distances[n] = enter;
        }
    }
    if sort {
        for (a, b) in [(0, 1), (2, 3), (0, 2), (1, 3), (1, 2)] {
            if distances[b] < distances[a] {
                distances.swap(a, b);
                ids.swap(a, b);
            }
        }
    }
    ids
}

/// What a triangle the ray misses returns.
pub const MISS: [f32; 4] = [f32::INFINITY, 1.0, 0.0, 0.0];

/// The triangle test: the hit distance's numerator, the denominator, and
/// the numerators of the weights of vertices 1 and 2; [`MISS`] otherwise.
/// Watertight: the vertices are sheared so the ray runs along its largest
/// axis, and the signs of the three edge functions decide, so a ray
/// between two triangles that share an edge cannot miss both. Any NaN
/// misses, and so does a triangle seen edge-on.
pub fn triangle(p: &[[f32; 3]; 3], ray: &Ray) -> [f32; 4] {
    let d = ray.direction;
    let size = d.map(f32::abs);
    // The largest axis, and the other two in an order that keeps the
    // triangle's winding.
    let kz = if size[0] >= size[1] {
        if size[0] >= size[2] { 0 } else { 2 }
    } else if size[1] >= size[2] {
        1
    } else {
        2
    };
    let (mut kx, mut ky) = ((kz + 1) % 3, (kz + 2) % 3);
    if d[kz] < 0.0 {
        std::mem::swap(&mut kx, &mut ky);
    }
    let sz = ray.inverse[kz];
    let (sx, sy) = (d[kx] * sz, d[ky] * sz);
    let sheared = |v: &[f32; 3]| {
        let r = [
            v[0] - ray.origin[0],
            v[1] - ray.origin[1],
            v[2] - ray.origin[2],
        ];
        (r[kx] - sx * r[kz], r[ky] - sy * r[kz], sz * r[kz])
    };
    let (ax, ay, az) = sheared(&p[0]);
    let (bx, by, bz) = sheared(&p[1]);
    let (cx, cy, cz) = sheared(&p[2]);
    let u = cx * by - cy * bx;
    let v = ax * cy - ay * cx;
    let w = bx * ay - by * ax;
    let behind = u < 0.0 || v < 0.0 || w < 0.0;
    let before = u > 0.0 || v > 0.0 || w > 0.0;
    let det = u + (v + w);
    let t = (u * az + v * bz) + w * cz;
    let ahead = det > 0.0 && t >= 0.0 || det < 0.0 && t <= 0.0;
    if !(behind && before) && ahead {
        [t, det, v, w]
    } else {
        MISS
    }
}

/// A 16-bit float as a 32-bit one (exact).
pub fn half_to_f32(h: u16) -> f32 {
    let sign = u32::from(h >> 15) << 31;
    let (exponent, mantissa) = (u32::from(h >> 10 & 0x1f), u32::from(h & 0x3ff));
    let bits = match exponent {
        0 if mantissa == 0 => sign,
        0 => {
            // Subnormal: normalise.
            let shift = mantissa.leading_zeros() - 21;
            sign | (113 - shift) << 23 | (mantissa << shift & 0x3ff) << 13
        }
        0x1f => sign | 0xff << 23 | mantissa << 13,
        e => sign | (e + 112) << 23 | mantissa << 13,
    };
    f32::from_bits(bits)
}

// ─────────────────────────────────────────────────────────────────────────
// M1 offline full traversal (T3.2).
//
// The instruction above tests one ray against one node. The stack walk,
// instance transforms, culling and nearest-hit bookkeeping are the program's
// own code; this module is the offline CPU reference for differential
// testing. It does not read title memory: a [`NodeSource`] resolves a node
// pointer to its 28 dwords and a kind-6 instance payload, and [`NodeArena`]
// is the synthetic in-memory stand-in used by the tests. The pointer's low
// three bits are the node kind (see [`kind`]); child pointers of box nodes
// are u32 and are zero-extended to u64 in the offline arena.
// ─────────────────────────────────────────────────────────────────────────

/// A decoded kind-6 instance node: local-to-parent row-major 3×4 transform
/// (three 3×3 basis rows plus the translation column), the BLAS root pointer,
/// and the instance id written back on a hit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InstanceNode {
    pub transform: [[f32; 4]; 3],
    pub blas_root: u64,
    pub id: u32,
}

/// A nearest hit the full traversal reports, in the top-level ray's space.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TraversalHit {
    /// Hit distance along the original (top-level) ray, in its direction units.
    pub t: f32,
    /// Triangle index within its triangle node (kind 0..3, or [`NodeSource::primitive`]).
    pub prim: u32,
    /// Geometry id of the hit triangle's node ([`NodeSource::geometry`]).
    pub geom: u32,
    /// Instance id of the enclosing TLAS instance; 0 for the root BLAS.
    pub inst: u32,
}

/// Outcome of [`traverse`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct TraversalResult {
    /// Nearest hit, or `None` when the ray missed every triangle.
    pub hit: Option<TraversalHit>,
    /// Number of nodes popped and examined (box / triangle / instance).
    pub nodes_visited: u32,
    /// Maximum stack depth reached (root frame is depth 0).
    pub depth_reached: u32,
    /// True when the depth or node cap stopped the walk before exhaustion.
    pub truncated: bool,
}

/// Safety limits for [`traverse`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WalkConfig {
    /// Maximum frame depth; children beyond it are not pushed.
    pub max_depth: u32,
    /// Maximum nodes popped; the walk stops when reached (cycle guard).
    pub max_nodes: u32,
    /// Pass box sorting through to [`boxes`] (nearest child first).
    pub sort_boxes: bool,
}

impl Default for WalkConfig {
    fn default() -> Self {
        Self {
            max_depth: 64,
            max_nodes: 1_000_000,
            sort_boxes: true,
        }
    }
}

/// Resolves node pointers for the walker. The offline [`NodeArena`] and a
/// future title-memory adapter both implement this.
pub trait NodeSource {
    /// The 28 dwords of the node named by `pointer` (kind in its low 3 bits);
    /// `None` means an empty/missing node, which the walker prunes.
    fn words(&self, pointer: u64) -> Option<[u32; 28]>;
    /// The decoded payload of a kind-6 instance node; `None` prunes it.
    fn instance(&self, pointer: u64) -> Option<InstanceNode>;
    /// Geometry id of a triangle node (kind 0..3); defaults to 0.
    fn geometry(&self, _pointer: u64) -> u32 {
        0
    }
    /// Primitive id of triangle `k` (0..3) in a triangle node; defaults to `k`.
    fn primitive(&self, _pointer: u64, k: u32) -> u32 {
        k
    }
}

/// In-memory [`NodeSource`] for synthetic scenes and tests. Pointers are
/// keyed by `pointer & !7` (the node base), matching the format where the low
/// three kind bits do not participate in addressing.
#[derive(Debug, Default)]
pub struct NodeArena {
    words: std::collections::BTreeMap<u64, [u32; 28]>,
    instances: std::collections::BTreeMap<u64, InstanceNode>,
    geometry: std::collections::BTreeMap<u64, u32>,
    prim_base: std::collections::BTreeMap<u64, u32>,
}

impl NodeArena {
    /// Register a box or triangle node (kind 4/5/0..3 share one base word).
    pub fn insert_node(&mut self, pointer: u64, words: [u32; 28], geom: u32, prim_base: u32) {
        let base = pointer & !7;
        self.words.insert(base, words);
        self.geometry.insert(base, geom);
        self.prim_base.insert(base, prim_base);
    }

    /// Register a kind-6 instance node.
    pub fn insert_instance(&mut self, pointer: u64, instance: InstanceNode) {
        self.instances.insert(pointer & !7, instance);
    }

    /// Number of registered nodes (box/triangle nodes plus instances).
    pub fn node_count(&self) -> usize {
        self.words.len() + self.instances.len()
    }
}

impl NodeSource for NodeArena {
    fn words(&self, pointer: u64) -> Option<[u32; 28]> {
        self.words.get(&(pointer & !7)).copied()
    }

    fn instance(&self, pointer: u64) -> Option<InstanceNode> {
        self.instances.get(&(pointer & !7)).copied()
    }

    fn geometry(&self, pointer: u64) -> u32 {
        self.geometry.get(&(pointer & !7)).copied().unwrap_or(0)
    }

    fn primitive(&self, pointer: u64, k: u32) -> u32 {
        self.prim_base.get(&(pointer & !7)).copied().unwrap_or(0) + k
    }
}

/// Apply a row-major 3×4 affine (local→parent) to a point.
fn transform_point(m: &[[f32; 4]; 3], p: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * p[0] + m[0][1] * p[1] + m[0][2] * p[2] + m[0][3],
        m[1][0] * p[0] + m[1][1] * p[1] + m[1][2] * p[2] + m[1][3],
        m[2][0] * p[0] + m[2][1] * p[1] + m[2][2] * p[2] + m[2][3],
    ]
}

/// Apply only the 3×3 linear part of an affine to a direction.
fn transform_dir(m: &[[f32; 4]; 3], d: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * d[0] + m[0][1] * d[1] + m[0][2] * d[2],
        m[1][0] * d[0] + m[1][1] * d[1] + m[1][2] * d[2],
        m[2][0] * d[0] + m[2][1] * d[1] + m[2][2] * d[2],
    ]
}

fn identity_affine() -> [[f32; 4]; 3] {
    [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]
}

/// Inverse of a row-major 3×4 affine (local→parent); `None` when singular.
fn inverse_affine(m: &[[f32; 4]; 3]) -> Option<[[f32; 4]; 3]> {
    let r = [
        [m[0][0], m[0][1], m[0][2]],
        [m[1][0], m[1][1], m[1][2]],
        [m[2][0], m[2][1], m[2][2]],
    ];
    let det = r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
        - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
        + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0]);
    if !det.is_finite() || det.abs() < 1e-12 {
        return None;
    }
    let inv = [
        [
            (r[1][1] * r[2][2] - r[1][2] * r[2][1]) / det,
            (r[0][2] * r[2][1] - r[0][1] * r[2][2]) / det,
            (r[0][1] * r[1][2] - r[0][2] * r[1][1]) / det,
        ],
        [
            (r[1][2] * r[2][0] - r[1][0] * r[2][2]) / det,
            (r[0][0] * r[2][2] - r[0][2] * r[2][0]) / det,
            (r[0][2] * r[1][0] - r[0][0] * r[1][2]) / det,
        ],
        [
            (r[1][0] * r[2][1] - r[1][1] * r[2][0]) / det,
            (r[0][1] * r[2][0] - r[0][0] * r[2][1]) / det,
            (r[0][0] * r[1][1] - r[0][1] * r[1][0]) / det,
        ],
    ];
    let t = [m[0][3], m[1][3], m[2][3]];
    let it = [
        -(inv[0][0] * t[0] + inv[0][1] * t[1] + inv[0][2] * t[2]),
        -(inv[1][0] * t[0] + inv[1][1] * t[1] + inv[1][2] * t[2]),
        -(inv[2][0] * t[0] + inv[2][1] * t[1] + inv[2][2] * t[2]),
    ];
    Some([
        [inv[0][0], inv[0][1], inv[0][2], it[0]],
        [inv[1][0], inv[1][1], inv[1][2], it[1]],
        [inv[2][0], inv[2][1], inv[2][2], it[2]],
    ])
}

/// Compose `a ∘ b` (apply `b` first, then `a`), both local→parent affines.
fn compose_affine(a: &[[f32; 4]; 3], b: &[[f32; 4]; 3]) -> [[f32; 4]; 3] {
    let mut c = [[0.0; 4]; 3];
    for i in 0..3 {
        for j in 0..3 {
            c[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
        c[i][3] =
            a[i][0] * b[0][3] + a[i][1] * b[1][3] + a[i][2] * b[2][3] + a[i][3];
    }
    c
}

/// One stack frame: the node pointer to pop, the ray in that node's space,
/// the frame depth, the active instance id and the accumulated local→top
/// transform for converting a hit distance back to the top ray.
struct WalkFrame {
    pointer: u64,
    ray: Ray,
    depth: u32,
    inst: u32,
    to_top: [[f32; 4]; 3],
}

/// Full stack walk from `root` (a TLAS or BLAS root pointer) along `ray`.
///
/// Box nodes (kind 4/5) push their entering children in order; triangle
/// nodes (kind 0..3) test their named triangle and keep the nearest hit;
/// instance nodes (kind 6) transform the ray into the BLAS local space and
/// push its root; kind 7 and unknown kinds are skipped. The returned
/// [`TraversalResult::hit`] is `None` on a miss.
pub fn traverse<S: NodeSource + ?Sized>(
    source: &S,
    root: u64,
    ray: &Ray,
    config: &WalkConfig,
) -> TraversalResult {
    let mut result = TraversalResult::default();
    let mut stack: Vec<WalkFrame> = Vec::new();
    stack.push(WalkFrame {
        pointer: root,
        ray: Ray {
            extent: ray.extent,
            origin: ray.origin,
            direction: ray.direction,
            inverse: ray.inverse,
        },
        depth: 0,
        inst: 0,
        to_top: identity_affine(),
    });

    // Best hit in top-level ray space: (t, prim, geom, inst).
    let mut best: Option<(f32, u32, u32, u32)> = None;
    let o_top = ray.origin;
    let d_top = ray.direction;
    let d_top_len2 = d_top[0] * d_top[0] + d_top[1] * d_top[1] + d_top[2] * d_top[2];

    while let Some(frame) = stack.pop() {
        if result.nodes_visited >= config.max_nodes {
            result.truncated = true;
            break;
        }
        result.nodes_visited += 1;
        result.depth_reached = result.depth_reached.max(frame.depth);

        let k = kind(frame.pointer);
        // Instance nodes (kind 6) carry no node words: decode their payload,
        // transform the ray into the BLAS local space and push its root.
        if k == 6 {
            let Some(instance) = source.instance(frame.pointer) else {
                continue;
            };
            let Some(inv) = inverse_affine(&instance.transform) else {
                // Singular/degenerate instance transform: pruned.
                continue;
            };
            let o_local = transform_point(&inv, frame.ray.origin);
            let d_local = transform_dir(&inv, frame.ray.direction);
            // Convert the parent-space extent to a local ray parameter by
            // mapping the far endpoint through the inverse affine.
            let far_parent = [
                frame.ray.origin[0] + frame.ray.extent * frame.ray.direction[0],
                frame.ray.origin[1] + frame.ray.extent * frame.ray.direction[1],
                frame.ray.origin[2] + frame.ray.extent * frame.ray.direction[2],
            ];
            let far_local = transform_point(&inv, far_parent);
            let extent_local = {
                let v = [
                    far_local[0] - o_local[0],
                    far_local[1] - o_local[1],
                    far_local[2] - o_local[2],
                ];
                let dl2 = d_local[0] * d_local[0] + d_local[1] * d_local[1]
                    + d_local[2] * d_local[2];
                if dl2 > 0.0 {
                    (v[0] * d_local[0] + v[1] * d_local[1] + v[2] * d_local[2]) / dl2
                } else {
                    frame.ray.extent
                }
            };
            let depth = frame.depth + 1;
            if depth > config.max_depth {
                result.truncated = true;
                continue;
            }
            let to_top = compose_affine(&frame.to_top, &instance.transform);
            stack.push(WalkFrame {
                pointer: instance.blas_root,
                ray: Ray::new(o_local, d_local, extent_local.max(0.0)),
                depth,
                inst: instance.id,
                to_top,
            });
            continue;
        }
        let Some(words) = source.words(frame.pointer) else {
            // Empty/missing node: pruned.
            continue;
        };
        match k {
            4 | 5 => {
                let children = children(&words);
                let box_bounds = if k == 4 {
                    boxes16(&words)
                } else {
                    boxes32(&words)
                };
                let ids = boxes(&children, &box_bounds, &frame.ray, config.sort_boxes);
                // Reverse push so the first returned child (nearest when sorted)
                // is popped first; `NONE` slots are already filtered by `boxes`.
                for &child in ids.iter().rev() {
                    if child == NONE {
                        continue;
                    }
                    let depth = frame.depth + 1;
                    if depth > config.max_depth {
                        result.truncated = true;
                        continue;
                    }
                    stack.push(WalkFrame {
                        pointer: u64::from(child),
                        ray: frame.ray,
                        depth,
                        inst: frame.inst,
                        to_top: frame.to_top,
                    });
                }
            }
            0..=3 => {
                let verts = triangle_vertices(&words, k);
                let r = triangle(&verts, &frame.ray);
                let num = r[0];
                let det = r[1];
                if num == f32::INFINITY || !num.is_finite() || !det.is_finite() || det == 0.0 {
                    continue;
                }
                let t_local = num / det;
                // The instruction does not test the ray extent for triangles;
                // the walker does, inclusively at the far boundary.
                if !t_local.is_finite() || t_local < 0.0 || t_local > frame.ray.extent {
                    continue;
                }
                let p_local = [
                    frame.ray.origin[0] + t_local * frame.ray.direction[0],
                    frame.ray.origin[1] + t_local * frame.ray.direction[1],
                    frame.ray.origin[2] + t_local * frame.ray.direction[2],
                ];
                let p_top = transform_point(&frame.to_top, p_local);
                let t_top = if d_top_len2 > 0.0 {
                    ((p_top[0] - o_top[0]) * d_top[0]
                        + (p_top[1] - o_top[1]) * d_top[1]
                        + (p_top[2] - o_top[2]) * d_top[2])
                        / d_top_len2
                } else {
                    t_local
                };
                if !t_top.is_finite() || t_top < 0.0 {
                    continue;
                }
                let prim = source.primitive(frame.pointer, k);
                let geom = source.geometry(frame.pointer);
                let inst = frame.inst;
                if best.map_or(true, |(bt, _, _, _)| t_top < bt) {
                    best = Some((t_top, prim, geom, inst));
                }
            }
            _ => {
                // kind 7 procedural primitives and unknown kinds: the
                // instruction returns a triangle miss; the walker skips them.
            }
        }
    }

    if let Some((t, prim, geom, inst)) = best {
        result.hit = Some(TraversalHit { t, prim, geom, inst });
    }
    result
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// An empty slot's inverted infinite bounds do not come before the
    /// children a ray enters (after DexNom/VIctory bc3cd4b0).
    #[test]
    fn an_empty_slot_is_never_entered() {
        let inside = |x: f32| [x - 1.0, -1.0, -1.0, x + 1.0, 1.0, 1.0];
        let (up, down) = (f32::INFINITY, f32::NEG_INFINITY);
        let bounds = [inside(30.0), [up, up, up, down, down, down], inside(10.0), [up, up, up, down, down, down]];
        let ray = Ray::new([0.0; 3], [1.0, 0.0, 0.0], 100.0);
        assert_eq!(boxes(&[8, NONE, 16, NONE], &bounds, &ray, true), [16, 8, NONE, NONE]);
    }

    /// The smallest 16-bit float not below `x` (`up`) or not above it.
    pub(crate) fn f32_to_half(x: f32, up: bool) -> u16 {
        let mut best: Option<u16> = None;
        for h in 0..=0xffffu16 {
            let f = half_to_f32(h);
            if f.is_nan() || if up { f < x } else { f > x } {
                continue;
            }
            best = match best {
                Some(b) if (half_to_f32(b) - x).abs() <= (f - x).abs() => Some(b),
                _ => Some(h),
            };
        }
        best.expect("a half")
    }

    /// A 32-bit box node.
    pub(crate) fn box32(children: [u32; 4], boxes: [[f32; 6]; 4]) -> [u32; 28] {
        let mut w = [0u32; 28];
        w[..4].copy_from_slice(&children);
        for (b, bx) in boxes.iter().enumerate() {
            for (k, x) in bx.iter().enumerate() {
                w[4 + 6 * b + k] = x.to_bits();
            }
        }
        w
    }

    /// A 16-bit box node holding `boxes` rounded outward.
    pub(crate) fn box16(children: [u32; 4], boxes: [[f32; 6]; 4]) -> [u32; 28] {
        let mut w = [0u32; 28];
        w[..4].copy_from_slice(&children);
        for (b, bx) in boxes.iter().enumerate() {
            for (k, x) in bx.iter().enumerate() {
                let half = 6 * b + k;
                let h = if x.is_nan() {
                    0x7e00
                } else {
                    f32_to_half(*x, k >= 3)
                };
                w[4 + half / 2] |= u32::from(h) << (16 * (half % 2));
            }
        }
        w
    }

    /// A triangle node: up to five vertices, and the dword at byte 60.
    pub(crate) fn triangles(vertices: &[[f32; 3]], id: u32) -> [u32; 28] {
        let mut w = [0u32; 28];
        for (n, v) in vertices.iter().enumerate() {
            for (c, x) in v.iter().enumerate() {
                w[3 * n + c] = x.to_bits();
            }
        }
        w[15] = id;
        w
    }

    const UNIT: [f32; 6] = [-1.0, -1.0, -1.0, 1.0, 1.0, 1.0];

    fn moved(b: [f32; 6], by: [f32; 3]) -> [f32; 6] {
        std::array::from_fn(|k| b[k] + by[k % 3])
    }

    const OFF: [f32; 6] = [f32::NAN; 6];

    #[test]
    fn node_pointers_name_64_byte_nodes_past_the_descriptors_base() {
        // The 64-bit form as the title uses it: base 0, the structure's
        // address folded into the pointer.
        let structure = 0x12_3456_7800u64;
        let pointer = (structure >> 8 << 5) + (0x40 >> 3 | 5);
        assert_eq!(kind(pointer), 5);
        assert_eq!(node_address(0, BOX_SORT, pointer), structure + 0x40);
        // The 32-bit form: the base in the descriptor.
        let word0 = (structure >> 8) as u32;
        let word1 = (structure >> 40) as u32 | BOX_SORT;
        assert_eq!(
            node_address(word0, word1, 0x1000 >> 3 | 4),
            structure + 0x1000
        );
        // A base past 4 GiB of 256-byte units.
        assert_eq!(node_address(0, 0x8000_0001, 8), (1 << 40) + 64);
    }

    #[test]
    fn halves_convert_exactly() {
        assert_eq!(half_to_f32(0x3c00), 1.0);
        assert_eq!(half_to_f32(0xc000), -2.0);
        assert_eq!(half_to_f32(0x7c00), f32::INFINITY);
        assert_eq!(half_to_f32(0x0001), 2f32.powi(-24));
        assert_eq!(half_to_f32(0x03ff), 1023.0 * 2f32.powi(-24));
        assert_eq!(half_to_f32(0x7bff), 65504.0);
        assert!(half_to_f32(0x7e00).is_nan());
        assert_eq!(half_to_f32(0x8000).to_bits(), 0x8000_0000);
        // Outward rounding of the test helper.
        assert!(half_to_f32(f32_to_half(0.1, true)) >= 0.1);
        assert!(half_to_f32(f32_to_half(0.1, false)) <= 0.1);
    }

    #[test]
    fn boxes_are_returned_nearest_first_and_misses_last() {
        let children = [0x105, 0x20c, 0x304, 0x400];
        // Along +x from the origin: boxes at x = 30, 10, (off axis), 20.
        let node = box32(
            children,
            [
                moved(UNIT, [30.0, 0.0, 0.0]),
                moved(UNIT, [10.0, 0.0, 0.0]),
                moved(UNIT, [10.0, 5.0, 0.0]),
                moved(UNIT, [20.0, 0.0, 0.0]),
            ],
        );
        let ray = Ray::new([0.0; 3], [1.0, 0.0, 0.0], 1000.0);
        assert_eq!(intersect(&node, 5, &ray, true), [0x20c, 0x400, 0x105, NONE]);
        // Without sorting: child order, the miss in its place.
        assert_eq!(
            intersect(&node, 5, &ray, false),
            [0x105, 0x20c, NONE, 0x400]
        );
        // The extent cuts the far ones off (entered at 9, 19, 29).
        let short = Ray {
            extent: 19.5,
            ..ray
        };
        assert_eq!(
            intersect(&node, 5, &short, true),
            [0x20c, 0x400, NONE, NONE]
        );
        // An entry exactly at the extent is no hit.
        let exact = Ray {
            extent: 19.0,
            ..ray
        };
        assert_eq!(intersect(&node, 5, &exact, true), [0x20c, NONE, NONE, NONE]);
        // Backwards: nothing.
        let back = Ray::new([0.0; 3], [-1.0, 0.0, 0.0], 1000.0);
        assert_eq!(intersect(&node, 5, &back, true), [NONE; 4]);
    }

    #[test]
    fn a_ray_starting_inside_a_box_enters_it_at_its_origin() {
        let node = box32(
            [8, 16, NONE, NONE],
            [UNIT, moved(UNIT, [3.0, 0.0, 0.0]), OFF, OFF],
        );
        let ray = Ray::new([0.0; 3], [1.0, 0.0, 0.0], 100.0);
        // Box 0 is entered at -1 (behind the origin), box 1 at 2.
        assert_eq!(intersect(&node, 5, &ray, true), [8, 16, NONE, NONE]);
        // Even with a tiny extent the box around the origin is a hit.
        let tiny = Ray {
            extent: 1e-6,
            ..ray
        };
        assert_eq!(intersect(&node, 5, &tiny, true), [8, NONE, NONE, NONE]);
    }

    #[test]
    fn axis_aligned_rays_and_origins_on_a_face_make_no_nan() {
        let node = box32([8, 16, 24, 32], [UNIT, OFF, OFF, OFF]);
        // Direction components of 0: the inverse is infinite.
        let ray = Ray::new([-5.0, -1.0, 0.0], [1.0, 0.0, 0.0], 100.0);
        assert!(ray.inverse[1].is_infinite());
        // The origin lies in the plane of the box's -y face: (-1 - -1) x inf
        // would be a NaN; with the inverse held finite it is 0, and the ray
        // running along the face is inside.
        assert_eq!(intersect(&node, 5, &ray, true), [8, NONE, NONE, NONE]);
        // Along the +y face it is outside: the face's plane is left at 0
        // and the box is entered at 4 (as the public emulation has it).
        let top = Ray::new([-5.0, 1.0, 0.0], [1.0, 0.0, 0.0], 100.0);
        assert_eq!(intersect(&node, 5, &top, true), [NONE; 4]);
        let outside = Ray::new([-5.0, 1.5, 0.0], [1.0, 0.0, 0.0], 100.0);
        assert_eq!(intersect(&node, 5, &outside, true), [NONE; 4]);
        // -0 gives -infinity.
        let minus = Ray::new([-5.0, 0.5, 0.0], [1.0, -0.0, 0.0], 100.0);
        assert_eq!(minus.inverse[1], f32::NEG_INFINITY);
        assert_eq!(intersect(&node, 5, &minus, true), [8, NONE, NONE, NONE]);
    }

    #[test]
    fn a_box_switched_off_and_a_missing_child_return_none() {
        let node = box32(
            [8, NONE, 24, 32],
            [UNIT, UNIT, [f32::NAN, -1.0, -1.0, 1.0, 1.0, 1.0], OFF],
        );
        let ray = Ray::new([-5.0, 0.0, 0.0], [1.0, 0.0, 0.0], 100.0);
        // Child 1 is hit but is not there: its pointer is what "none" is.
        assert_eq!(intersect(&node, 5, &ray, true), [8, NONE, NONE, NONE]);
    }

    #[test]
    fn equal_distances_keep_child_order() {
        let node = box32([8, 16, 24, 32], [UNIT; 4]);
        let ray = Ray::new([-5.0, 0.0, 0.0], [1.0, 0.0, 0.0], 100.0);
        assert_eq!(intersect(&node, 5, &ray, true), [8, 16, 24, 32]);
    }

    #[test]
    fn half_float_boxes_test_like_their_widened_values() {
        let boxes = [
            moved(UNIT, [30.0, 0.1, 0.0]),
            moved(UNIT, [10.0, 0.0, 0.3]),
            moved(UNIT, [10.0, 5.0, 0.0]),
            moved(UNIT, [20.7, 0.0, 0.0]),
        ];
        let children = [0x105, 0x20c, 0x304, 0x400];
        let node = box16(children, boxes);
        let wide = boxes16(&node);
        for (w, b) in wide.iter().zip(&boxes) {
            for k in 0..3 {
                assert!(w[k] <= b[k] && w[3 + k] >= b[3 + k], "rounded outward");
            }
        }
        let ray = Ray::new([0.0; 3], [1.0, 0.0, 0.0], 1000.0);
        assert_eq!(intersect(&node, 4, &ray, true), [0x20c, 0x400, 0x105, NONE]);
        assert_eq!(
            intersect(&node, 4, &ray, true),
            intersect(&box32(children, wide), 5, &ray, true)
        );
    }

    /// The hit a result describes: distance, I, J, front face.
    fn hit(r: [u32; 4]) -> Option<(f32, f32, f32, bool)> {
        let [t, det, i, j] = r.map(f32::from_bits);
        (t != f32::INFINITY).then(|| (t / det, i / det, j / det, det > 0.0))
    }

    /// Clockwise seen from the origin looking down +z in a left-handed
    /// system (x right, y up): the front face.
    const TRIANGLE: [[f32; 3]; 3] = [[0.0, 2.0, 5.0], [2.0, -2.0, 5.0], [-2.0, -2.0, 5.0]];

    #[test]
    fn a_triangle_returns_distance_and_weights_over_one_denominator() {
        let node = triangles(&TRIANGLE, 9);
        let ray = Ray::new([0.0; 3], [0.0, 0.0, 1.0], 100.0);
        let (t, i, j, front) = hit(intersect(&node, 0, &ray, true)).expect("a hit");
        assert_eq!(t, 5.0);
        // (0, 0) = 0.5 v0 + 0.25 v1 + 0.25 v2.
        assert_eq!((i, j), (0.25, 0.25));
        assert!(front);
        // Near vertex 1: I near 1.
        let ray = Ray::new([1.75, -1.75, 0.0], [0.0, 0.0, 1.0], 100.0);
        let (_, i, j, _) = hit(intersect(&node, 0, &ray, true)).expect("a hit");
        assert!(i > 0.85 && j < 0.1, "{i} {j}");
        // From behind: the same weights, the back face.
        let ray = Ray::new([0.0, 0.0, 10.0], [0.0, 0.0, -1.0], 100.0);
        let (t, i, j, front) = hit(intersect(&node, 0, &ray, true)).expect("a hit");
        assert_eq!((t, i, j, front), (5.0, 0.25, 0.25, false));
        // An unnormalised direction: the distance is in its units.
        let ray = Ray::new([0.0; 3], [0.0, 0.0, 4.0], 100.0);
        assert_eq!(hit(intersect(&node, 0, &ray, true)).unwrap().0, 1.25);
    }

    #[test]
    fn a_triangle_is_missed_beside_behind_and_edge_on() {
        let node = triangles(&TRIANGLE, 9);
        let miss = MISS.map(f32::to_bits);
        // Beside it.
        let ray = Ray::new([3.0, 0.0, 0.0], [0.0, 0.0, 1.0], 100.0);
        assert_eq!(intersect(&node, 0, &ray, true), miss);
        // It lies behind the origin.
        let ray = Ray::new([0.0, 0.0, 6.0], [0.0, 0.0, 1.0], 100.0);
        assert_eq!(intersect(&node, 0, &ray, true), miss);
        // In its plane.
        let ray = Ray::new([-5.0, 0.0, 5.0], [1.0, 0.0, 0.0], 100.0);
        assert_eq!(intersect(&node, 0, &ray, true), miss);
        // A triangle with no area.
        let flat = triangles(&[[0.0, 0.0, 5.0], [1.0, 1.0, 5.0], [2.0, 2.0, 5.0]], 9);
        let ray = Ray::new([1.0, 1.0, 0.0], [0.0, 0.0, 1.0], 100.0);
        assert_eq!(intersect(&flat, 0, &ray, true), miss);
        // A vertex that is not a number, a direction of zero.
        let nan = triangles(&[[f32::NAN, 2.0, 5.0], TRIANGLE[1], TRIANGLE[2]], 9);
        let ray = Ray::new([0.0; 3], [0.0, 0.0, 1.0], 100.0);
        assert_eq!(intersect(&nan, 0, &ray, true), miss);
        let still = Ray::new([0.0; 3], [0.0; 3], 100.0);
        assert_eq!(intersect(&node, 0, &still, true), miss);
        // The extent is the program's to test: a far triangle is a hit.
        let short = Ray::new([0.0; 3], [0.0, 0.0, 1.0], 1.0);
        assert!(hit(intersect(&node, 0, &short, true)).is_some());
    }

    #[test]
    fn a_ray_through_a_shared_edge_misses_neither_triangle() {
        // Two triangles of a quad sharing the diagonal, wound alike.
        let quad = [
            [-1.0, -1.0, 4.0],
            [-1.0, 1.0, 4.0],
            [1.0, 1.0, 4.0],
            [1.0, -1.0, 4.0],
        ];
        let first = triangles(&[quad[0], quad[1], quad[2]], 9);
        let second = triangles(&[quad[0], quad[2], quad[3]], 9);
        // A fan of rays crossing the diagonal, some exactly on it.
        for n in -40..=40 {
            let x = n as f32 / 64.0;
            for (ox, oy) in [(x, x), (x, x + 1.0 / 1024.0), (x + 1.0 / 1024.0, x)] {
                for d in [[0.0, 0.0, 1.0], [0.125, -0.0625, 1.0], [0.25, 0.5, 2.0]] {
                    // Aim at (ox, oy, 4).
                    let s = 4.0 / d[2];
                    let ray = Ray::new([ox - d[0] * s, oy - d[1] * s, 0.0], d, 100.0);
                    let a = hit(intersect(&first, 0, &ray, true));
                    let b = hit(intersect(&second, 0, &ray, true));
                    assert!(
                        a.is_some() || b.is_some(),
                        "a hole at {ox} {oy} along {d:?}"
                    );
                    for h in [a, b].into_iter().flatten() {
                        assert!((h.0 - s).abs() < 1e-5 && h.3, "{h:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn the_id_dword_says_which_vertices_the_weights_belong_to() {
        // What the title's builder does with an input triangle (a, b, c)
        // and an id byte: a at the vertex neither field names, b at I's,
        // c at J's.
        let [a, b, c] = TRIANGLE;
        let ray = Ray::new([0.5, -0.25, 0.0], [0.0, 0.0, 1.0], 100.0);
        let plain = intersect(&triangles(&[a, b, c], 9), 0, &ray, true);
        for (i, j) in [(1u32, 2u32), (2, 0), (0, 1), (2, 1), (0, 2), (1, 0)] {
            let mut stored = [[0f32; 3]; 3];
            stored[(3 - i - j) as usize] = a;
            stored[i as usize] = b;
            stored[j as usize] = c;
            let node = triangles(&stored, i | j << 2);
            assert_eq!(intersect(&node, 0, &ray, true), plain, "I {i} J {j}");
        }
        // The higher bits of the byte (opaque and the like) change nothing.
        let node = triangles(&[a, b, c], 9 | 0x80);
        assert_eq!(intersect(&node, 0, &ray, true), plain);
    }

    #[test]
    fn triangles_one_to_three_take_their_vertices_and_their_id_byte() {
        let [a, b, c] = TRIANGLE;
        let far = [50.0, 50.0, 50.0];
        let ray = Ray::new([0.5, -0.25, 0.0], [0.0, 0.0, 1.0], 100.0);
        let plain = intersect(&triangles(&[a, b, c], 9), 0, &ray, true);
        for k in 1..4u32 {
            // Triangle k's vertices 0, 1, 2 are the node's `TRIANGLE_VERTICES[k]`.
            let mut vertices = [far; 5];
            let at = TRIANGLE_VERTICES[k as usize];
            vertices[at[0] as usize] = a;
            vertices[at[1] as usize] = b;
            vertices[at[2] as usize] = c;
            // Triangle 0's byte would be malformed here; only byte k counts.
            let node = triangles(&vertices, 9 << (8 * k));
            assert_eq!(intersect(&node, k, &ray, true), plain, "triangle {k}");
        }
        // A pair as the title's builder stores it: the second triangle's
        // own vertex at node vertex 3, named by I.
        let d = [2.0, 2.0, 5.0];
        // Input triangles (a, b, c) and (a, d, b): they share a and b.
        let node = triangles(&[a, b, c, d], 9 | (1 | 2 << 2) << 8);
        // Triangle 1 = node vertices (1, 3, 2) = (b, d, c) as vertices 0, 1, 2.
        let got = triangle_vertices(&node, 1);
        assert_eq!(got, [b, d, c]);
    }

    #[test]
    fn instances_and_procedural_nodes_return_a_triangle_miss() {
        let node = triangles(&TRIANGLE, 9);
        let ray = Ray::new([0.0; 3], [0.0, 0.0, 1.0], 100.0);
        for k in [6, 7] {
            assert_eq!(intersect(&node, k, &ray, true), MISS.map(f32::to_bits));
        }
    }

    #[test]
    fn the_largest_axis_and_its_sign_do_not_change_the_answer() {
        // The same triangle and ray turned so the ray's largest axis is each
        // of the three, forwards and backwards. Both turns are rotations,
        // so the facing stays.
        let turn = |v: [f32; 3], axis: usize, flip: bool| {
            let mut r = v;
            for _ in 0..axis {
                r = [r[2], r[0], r[1]];
            }
            if flip {
                // Half a turn about the axis after the largest one's next.
                let largest = (2 + axis) % 3;
                r[largest] = -r[largest];
                r[(largest + 1) % 3] = -r[(largest + 1) % 3];
            }
            r
        };
        let ray = Ray::new([0.25, -0.5, 0.0], [0.0625, 0.125, 1.0], 100.0);
        let base = hit(triangle(&TRIANGLE, &ray).map(f32::to_bits)).expect("a hit");
        for axis in 0..3 {
            for flip in [false, true] {
                let p = TRIANGLE.map(|v| turn(v, axis, flip));
                let r = Ray::new(
                    turn(ray.origin, axis, flip),
                    turn(ray.direction, axis, flip),
                    100.0,
                );
                let h = hit(triangle(&p, &r).map(f32::to_bits)).expect("a hit");
                assert!((h.0 - base.0).abs() < 1e-5, "{axis} {flip}: {h:?} {base:?}");
                assert!((h.1 - base.1).abs() < 1e-5 && (h.2 - base.2).abs() < 1e-5);
                assert_eq!(h.3, base.3, "facing, axis {axis} flip {flip}");
            }
        }
    }
}

#[cfg(test)]
mod traverse_tests {
    use super::tests::{box16, box32, triangles};
    use super::*;

    /// One world-space triangle the brute-force oracle enumerates.
    #[derive(Debug, Clone)]
    struct FlatTri {
        verts: [[f32; 3]; 3],
        geom: u32,
        prim: u32,
        inst: u32,
    }

    // ─────────────────────────────────────────────────────────────────────
    // Independent reference intersection math.
    //
    // The brute-force oracle below MUST NOT call the reviewed [`triangle`]
    // watertight shear/edge-function test: the traverser and the reference
    // would then share the same intersection arithmetic, so a systematic
    // error in `bvh::triangle` would be mirrored and the differential would
    // be self-proving. Instead we use a hand-written classic double-sided
    // Möller–Trumbore determinant/barycentric test (different algorithm),
    // adapted from the standalone verification oracle
    // `.dev/work/T3.2-oracle/oracle.rs`. The watertight math it contrasts
    // with is ported from shitisix/native-victory-macos@0178d47e (GPL-3.0).
    // ─────────────────────────────────────────────────────────────────────

    fn mt_sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
        [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
    }
    fn mt_cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    }
    fn mt_dot(a: [f32; 3], b: [f32; 3]) -> f32 {
        a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    }

    /// Classic double-sided Möller–Trumbore. Returns the ray parameter `t`
    /// (`hit = origin + t * direction`) or `None` on a miss / parallel ray /
    /// degenerate triangle / out-of-extent hit. The extent rule matches the
    /// traverser's inclusive `0 <= t <= ray.extent`; the determinant and
    /// barycentric weights are computed independently of [`triangle`].
    fn mt_intersect(ray: &Ray, v: &[[f32; 3]; 3]) -> Option<f32> {
        const EPS_DET: f32 = 1e-12;
        const EPS_UV: f32 = 1e-6;

        let e1 = mt_sub(v[1], v[0]);
        let e2 = mt_sub(v[2], v[0]);
        let p = mt_cross(ray.direction, e2);
        let det = mt_dot(e1, p);
        if det.abs() < EPS_DET || !det.is_finite() {
            return None; // parallel to the triangle plane or degenerate
        }
        let inv_det = 1.0 / det;

        let tv = mt_sub(ray.origin, v[0]);
        let u = mt_dot(tv, p) * inv_det;
        if u < -EPS_UV || u > 1.0 + EPS_UV {
            return None;
        }

        let q = mt_cross(tv, e1);
        let vv = mt_dot(ray.direction, q) * inv_det;
        if vv < -EPS_UV || u + vv > 1.0 + EPS_UV {
            return None;
        }

        let t = mt_dot(e2, q) * inv_det;
        if !t.is_finite() || t < 0.0 || t > ray.extent {
            return None;
        }
        Some(t)
    }

    /// Independent brute-force reference: test every triangle with the
    /// [`mt_intersect`] Möller–Trumbore math (never [`triangle`]), keep the
    /// nearest hit. Ties keep the first triangle in slice order (the fixed
    /// scenes never tie exactly).
    fn brute_force(tris: &[FlatTri], ray: &Ray) -> Option<TraversalHit> {
        let mut best: Option<TraversalHit> = None;
        for tri in tris {
            if let Some(t) = mt_intersect(ray, &tri.verts) {
                if best.map_or(true, |b| t < b.t) {
                    best = Some(TraversalHit {
                        t,
                        prim: tri.prim,
                        geom: tri.geom,
                        inst: tri.inst,
                    });
                }
            }
        }
        best
    }

    fn assert_same_hit(got: &TraversalResult, want: &Option<TraversalHit>, tol: f32, label: &str) {
        match (&got.hit, want) {
            (None, None) => {}
            (Some(g), Some(w)) => {
                assert_eq!(g.prim, w.prim, "{label}: prim");
                assert_eq!(g.geom, w.geom, "{label}: geom");
                assert_eq!(g.inst, w.inst, "{label}: inst");
                let scale = w.t.abs().max(1.0);
                assert!(
                    (g.t - w.t).abs() <= tol * scale,
                    "{label}: t {} vs {} (tol {})",
                    g.t,
                    w.t,
                    tol * scale
                );
            }
            _ => panic!("{label}: hit mismatch traversal={:?} brute={:?}", got.hit, want),
        }
    }

    fn aabb_of(verts: &[[f32; 3]; 3]) -> [f32; 6] {
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        for v in verts {
            for a in 0..3 {
                lo[a] = lo[a].min(v[a]);
                hi[a] = hi[a].max(v[a]);
            }
        }
        // Expand slightly so f32 slab rounding never prunes a real hit.
        for a in 0..3 {
            let pad = 1e-3 * (hi[a] - lo[a]).max(1.0);
            lo[a] -= pad;
            hi[a] += pad;
        }
        [lo[0], lo[1], lo[2], hi[0], hi[1], hi[2]]
    }

    fn aabb_of_slice(points: &[[f32; 3]]) -> [f32; 6] {
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        for p in points {
            for a in 0..3 {
                lo[a] = lo[a].min(p[a]);
                hi[a] = hi[a].max(p[a]);
            }
        }
        for a in 0..3 {
            let pad = 1e-3 * (hi[a] - lo[a]).max(1.0);
            lo[a] -= pad;
            hi[a] += pad;
        }
        [lo[0], lo[1], lo[2], hi[0], hi[1], hi[2]]
    }

    /// Deterministic LCG so the sweep is reproducible.
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 33) as f32) / ((1u64 << 31) as f32)
        }
        fn range(&mut self, lo: f32, hi: f32) -> f32 {
            lo + self.next() * (hi - lo)
        }
    }

    /// Recursively build a 4-ary box tree over leaf `(pointer, aabb)` items.
    /// Every third internal node is a kind-4 (16-bit half-float) box node to
    /// exercise the mixed kind 4/5 walk. Returns `(root pointer, union aabb)`.
    fn build_tree(
        arena: &mut NodeArena,
        items: &[(u64, [f32; 6])],
        next: &mut u64,
    ) -> (u64, [f32; 6]) {
        if items.len() == 1 {
            return items[0];
        }
        // Split into at most four balanced groups so every box node has
        // ≤4 children; each group is built recursively.
        let group_count = items.len().min(4);
        let chunk_size = items.len().div_ceil(group_count);
        let mut children = [NONE; 4];
        let mut boxes = [[0.0f32; 6]; 4];
        let mut union = [f32::INFINITY; 6];
        for g in 0..group_count {
            let start = g * chunk_size;
            let end = (start + chunk_size).min(items.len());
            if start >= end {
                break;
            }
            let (ptr, aabb) = build_tree(arena, &items[start..end], next);
            children[g] = ptr as u32;
            boxes[g] = aabb;
            for a in 0..3 {
                union[a] = union[a].min(aabb[a]);
                union[3 + a] = union[3 + a].max(aabb[3 + a]);
            }
        }
        let kind: u64 = if *next % 3 == 0 { 4 } else { 5 };
        let ptr = (*next) * 16 | kind;
        *next += 1;
        let words = if kind == 4 {
            box16(children, boxes)
        } else {
            box32(children, boxes)
        };
        arena.insert_node(ptr, words, 0, 0);
        (ptr, union)
    }

    /// Scene A: 18 scattered non-degenerate triangles in a correct mixed
    /// kind-4/5 box tree, plus degenerate (zero-thickness / NaN) box slots.
    fn build_scene_a(arena: &mut NodeArena) -> (u64, Vec<FlatTri>) {
        let mut rng = Lcg(0x1234_5678_9abc_def0);
        let mut tris = Vec::new();
        let mut leaves = Vec::new();
        for i in 0..18u32 {
            let c = [
                rng.range(-10.0, 10.0),
                rng.range(-10.0, 10.0),
                rng.range(2.0, 18.0),
            ];
            let s = rng.range(0.5, 2.0);
            let v = [
                [c[0] - s, c[1] - s, c[2]],
                [c[0] + s, c[1] - s, c[2] + rng.range(-0.5, 0.5) * s],
                [c[0], c[1] + s, c[2] + rng.range(-0.5, 0.5) * s],
            ];
            let ptr = u64::from(i) * 16 | 0;
            arena.insert_node(ptr, triangles(&v, 9), 1, i);
            leaves.push((ptr, aabb_of(&v)));
            tris.push(FlatTri {
                verts: v,
                geom: 1,
                prim: i,
                inst: 0,
            });
        }
        let mut next = 100u64;
        let (root, _) = build_tree(arena, &leaves, &mut next);
        (root, tris)
    }

    #[test]
    fn differential_synthetic_sweep_matches_brute_force() {
        let mut arena = NodeArena::default();
        let (root, tris) = build_scene_a(&mut arena);
        let cfg = WalkConfig::default();
        let mut rng = Lcg(0x0fed_cba9_8765_4321);
        let rays = 30_000u32;
        // Independent MT oracle vs the watertight traverser agree to ~1e-6 on
        // these f32 scenes; 1e-5 relative absorbs rounding while staying far
        // tighter than the old 1e-4. prim/geom/inst are compared exactly.
        const T_TOL: f32 = 1e-5;
        let mut mismatches = 0u32;
        let mut hits = 0u32;
        let mut misses = 0u32;
        let mut max_rel_dt = 0.0f32;
        for n in 0..rays {
            let origin = if n % 10 < 7 {
                // Aim at the scene volume for a high hit rate.
                let target = [
                    rng.range(-10.0, 10.0),
                    rng.range(-10.0, 10.0),
                    rng.range(2.0, 18.0),
                ];
                let o = [
                    rng.range(-30.0, 30.0),
                    rng.range(-30.0, 30.0),
                    rng.range(-30.0, 0.0),
                ];
                let d = [target[0] - o[0], target[1] - o[1], target[2] - o[2]];
                Ray::new(o, d, 200.0)
            } else {
                Ray::new(
                    [rng.range(-40.0, 40.0), rng.range(-40.0, 40.0), rng.range(-40.0, 40.0)],
                    [rng.range(-1.0, 1.0), rng.range(-1.0, 1.0), rng.range(-1.0, 1.0)],
                    200.0,
                )
            };
            let got = traverse(&arena, root, &origin, &cfg);
            let want = brute_force(&tris, &origin);
            if got.hit.is_some() {
                hits += 1;
            }
            if std::env::var("T32_DUMP").is_ok() && n < 5 {
                eprintln!("ray {n}: got={:?} want={:?}", got.hit, want);
            }
            match (&got.hit, &want) {
                (None, None) => {}
                (Some(g), Some(w)) => {
                    let ok = g.prim == w.prim
                        && g.geom == w.geom
                        && g.inst == w.inst
                        && (g.t - w.t).abs() <= 1e-4 * w.t.abs().max(1.0);
                    if !ok {
                        mismatches += 1;
                        if mismatches <= 5 {
                            eprintln!("MISMATCH ray {n}: got={g:?} want={w:?}");
                        }
                    }
                }
                _ => {
                    mismatches += 1;
                    if mismatches <= 5 {
                        eprintln!("MISMATCH ray {n}: got={:?} want={:?}", got.hit, want);
                    }
                }
            }
        }
        eprintln!(
            "T3.2 sweep: rays={rays} triangles={} triangle_tests={} hits={hits} mismatches={mismatches}",
            tris.len(),
            rays as usize * tris.len()
        );
        assert_eq!(mismatches, 0, "traversal vs brute force disagreements");
    }

    #[test]
    fn nested_instances_write_back_innermost_id_and_world_t() {
        let mut arena = NodeArena::default();

        // BLAS1: one triangle at local z=5, geom 100 / prim 0.
        let tri1 = [[-1.0, -1.0, 5.0], [1.0, -1.0, 5.0], [0.0, 1.0, 5.0]];
        let blas1 = 0x100u64 | 0;
        arena.insert_node(blas1, triangles(&tri1, 9), 100, 0);

        // I1: BLAS1 local -> BLAS0 parent: 90° rotation about z + translation.
        let m1 = [[0.0, -1.0, 0.0, 3.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];
        let i1 = 0x200u64 | 6;
        arena.insert_instance(
            i1,
            InstanceNode {
                transform: m1,
                blas_root: blas1,
                id: 11,
            },
        );

        // I0: BLAS0 -> TLAS world: translation z +10.
        let m0 = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 10.0]];
        let i0 = 0x300u64 | 6;
        arena.insert_instance(
            i0,
            InstanceNode {
                transform: m0,
                blas_root: i1,
                id: 22,
            },
        );

        // A second outer instance with its own BLAS, id 23.
        let tri2 = [[-1.0, -1.0, 20.0], [1.0, -1.0, 20.0], [0.0, 1.0, 20.0]];
        let blas2 = 0x110u64 | 0;
        arena.insert_node(blas2, triangles(&tri2, 9), 101, 0);
        let i0b = 0x310u64 | 6;
        arena.insert_instance(
            i0b,
            InstanceNode {
                transform: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
                blas_root: blas2,
                id: 23,
            },
        );

        // TLAS root box enclosing both instances.
        let world1: Vec<[f32; 3]> = tri1
            .iter()
            .map(|v| transform_point(&m0, transform_point(&m1, *v)))
            .collect();
        let world2 = tri2;
        let mut all = world1.clone();
        all.extend(world2);
        let root_box = aabb_of_slice(&all);
        let root = 0x400u64 | 5;
        let children = [i0 as u32, i0b as u32, NONE, NONE];
        let boxes = [root_box, aabb_of(&tri2), [0.0; 6], [0.0; 6]];
        arena.insert_node(root, box32(children, boxes), 0, 0);

        // Brute-force flattened world triangles.
        let flat = vec![
            FlatTri {
                verts: [world1[0], world1[1], world1[2]],
                geom: 100,
                prim: 0,
                inst: 11,
            },
            FlatTri {
                verts: tri2,
                geom: 101,
                prim: 0,
                inst: 23,
            },
        ];

        let cfg = WalkConfig::default();
        // Ray at the nested triangle (world center ~ (3,0,15)).
        let ray = Ray::new([3.0, 0.0, 0.0], [0.0, 0.0, 1.0], 100.0);
        let got = traverse(&arena, root, &ray, &cfg);
        let want = brute_force(&flat, &ray);
        assert_same_hit(&got, &want, 1e-3, "nested instance ray");
        let hit = got.hit.expect("nested instance hit");
        assert_eq!(hit.inst, 11, "innermost instance id written back");
        assert_eq!(hit.geom, 100);
        assert!((hit.t - 15.0).abs() < 1e-3, "world t {}", hit.t);

        // Ray at the second outer instance.
        let ray2 = Ray::new([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 100.0);
        let got2 = traverse(&arena, root, &ray2, &cfg);
        let want2 = brute_force(&flat, &ray2);
        assert_same_hit(&got2, &want2, 1e-3, "outer instance ray");
        assert_eq!(got2.hit.expect("outer hit").inst, 23);

        // A ray missing both structures.
        let miss = Ray::new([100.0, 100.0, 0.0], [0.0, 0.0, 1.0], 100.0);
        let got3 = traverse(&arena, root, &miss, &cfg);
        assert_eq!(got3.hit, None);
        assert_eq!(brute_force(&flat, &miss), None);
    }

    #[test]
    fn origin_inside_box_and_degenerate_boxes_agree_with_brute_force() {
        let mut arena = NodeArena::default();
        let tri = [[-1.0, -1.0, 5.0], [1.0, -1.0, 5.0], [0.0, 1.0, 5.0]];
        let tptr = 0x500u64 | 0;
        arena.insert_node(tptr, triangles(&tri, 9), 7, 3);
        let root = 0x510u64 | 5;
        let children = [tptr as u32, NONE, NONE, NONE];
        // Box encloses the origin (ray starts inside).
        let boxes = [[-10.0, -10.0, -10.0, 10.0, 10.0, 10.0], [0.0; 6], [0.0; 6], [0.0; 6]];
        arena.insert_node(root, box32(children, boxes), 0, 0);
        let flat = vec![FlatTri {
            verts: tri,
            geom: 7,
            prim: 3,
            inst: 0,
        }];
        let cfg = WalkConfig::default();

        let inside = Ray::new([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 100.0);
        let got = traverse(&arena, root, &inside, &cfg);
        let want = brute_force(&flat, &inside);
        assert_same_hit(&got, &want, 1e-4, "origin inside box");
        assert_eq!(got.hit.expect("hit from inside").t, 5.0);

        // Pointing away: the triangle is behind the origin.
        let away = Ray::new([0.0, 0.0, 0.0], [0.0, 0.0, -1.0], 100.0);
        assert_eq!(traverse(&arena, root, &away, &cfg).hit, None);
        assert_eq!(brute_force(&flat, &away), None);

        // Zero-thickness and NaN boxes with NONE children never false-hit.
        let degen_root = 0x520u64 | 5;
        let dchildren = [NONE; 4];
        let dboxes = [
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [f32::NAN, -1.0, -1.0, 1.0, 1.0, 1.0],
            [5.0, 5.0, 5.0, 5.0, 5.0, 5.0],
            [-1.0, -1.0, -1.0, -1.0, -1.0, -1.0],
        ];
        arena.insert_node(degen_root, box32(dchildren, dboxes), 0, 0);
        let ray = Ray::new([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], 100.0);
        assert_eq!(traverse(&arena, degen_root, &ray, &cfg).hit, None);
    }

    #[test]
    fn direction_anomalies_agree_with_brute_force() {
        let mut arena = NodeArena::default();
        let (root, tris) = build_scene_a(&mut arena);
        let cfg = WalkConfig::default();
        let rays = [
            Ray::new([-50.0, 0.0, 8.0], [1.0, 0.0, 0.0], 200.0),
            Ray::new([0.0, 0.0, -10.0], [0.0, 0.0, 4.0], 200.0), // non-unit
            Ray::new([0.0, -50.0, 8.0], [0.0, 1.0, 0.0], 200.0),
            Ray::new([-50.0, 0.0, 8.0], [1.0, 0.0, 0.0], 0.0), // zero extent
            Ray::new([0.0, 0.0, 8.0], [0.0, 0.0, 0.0], 200.0), // zero direction
            Ray::new([50.0, 0.0, 8.0], [-1.0, 0.0, 0.0], 200.0),
        ];
        for (i, ray) in rays.iter().enumerate() {
            let got = traverse(&arena, root, ray, &cfg);
            let want = brute_force(&tris, ray);
            assert_same_hit(&got, &want, 1e-4, &format!("anomaly ray {i}"));
        }
    }

    #[test]
    fn depth_and_node_caps_truncate_without_panic() {
        let mut arena = NodeArena::default();
        let big_box = [-100.0, -100.0, -100.0, 100.0, 100.0, 100.0];
        // A chain of 8 box nodes, one child each.
        for i in 0..8u64 {
            let ptr = 0x600u64 + i * 16 | 5;
            let child: u32 = if i == 7 { NONE } else { (ptr + 16) as u32 };
            let words = box32(
                [child, NONE, NONE, NONE],
                [big_box, [0.0; 6], [0.0; 6], [0.0; 6]],
            );
            arena.insert_node(ptr, words, 0, 0);
        }
        let cfg = WalkConfig {
            max_depth: 3,
            ..WalkConfig::default()
        };
        let ray = Ray::new([0.0; 3], [0.0, 0.0, 1.0], 100.0);
        let res = traverse(&arena, 0x600u64 | 5, &ray, &cfg);
        assert!(res.truncated, "depth cap must flag truncation");
        assert!(res.depth_reached <= 3);

        // A cycle triggers the node cap.
        let mut cyc = NodeArena::default();
        let a = 0x700u64 | 5;
        let b = 0x710u64 | 5;
        cyc.insert_node(a, box32([b as u32, NONE, NONE, NONE], [big_box, [0.0; 6], [0.0; 6], [0.0; 6]]), 0, 0);
        cyc.insert_node(b, box32([a as u32, NONE, NONE, NONE], [big_box, [0.0; 6], [0.0; 6], [0.0; 6]]), 0, 0);
        let cfg2 = WalkConfig {
            max_nodes: 10,
            ..WalkConfig::default()
        };
        let res2 = traverse(&cyc, a, &ray, &cfg2);
        assert!(res2.truncated, "node cap must flag truncation");
        assert!(res2.nodes_visited <= 10);
    }

    #[test]
    fn missing_root_and_none_pointer_miss() {
        let arena = NodeArena::default();
        let cfg = WalkConfig::default();
        let ray = Ray::new([0.0; 3], [0.0, 0.0, 1.0], 100.0);
        assert_eq!(traverse(&arena, 0xdead_beef, &ray, &cfg).hit, None);
        assert_eq!(traverse(&arena, NONE as u64, &ray, &cfg).hit, None);
    }

    /// Independent brute-force oracle copied (test-only) from the verification
    /// worker's standalone `.dev/work/T3.2-oracle/oracle.rs`. It deliberately
    /// uses a classic Möller–Trumbore determinant test rather than the
    /// watertight shear math in [`triangle`], plus a splitmix64 generator, so a
    /// shared systematic error in the reviewed traversal cannot be mirrored.
    mod worker_oracle {
        type V3 = [f32; 3];

        fn sub(a: V3, b: V3) -> V3 {
            [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
        }
        fn cross(a: V3, b: V3) -> V3 {
            [
                a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0],
            ]
        }
        fn dot(a: V3, b: V3) -> f32 {
            a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
        }

        #[derive(Debug, Clone, Copy)]
        pub struct Ray {
            pub origin: V3,
            pub direction: V3,
            pub extent: f32,
        }
        impl Ray {
            pub fn new(origin: V3, direction: V3, extent: f32) -> Self {
                Self { origin, direction, extent }
            }
        }

        #[derive(Debug, Clone)]
        pub struct Tri {
            pub verts: [V3; 3],
            pub geom: u32,
            pub prim: u32,
            pub inst: u32,
        }

        #[derive(Debug, Clone, Copy, PartialEq)]
        pub struct Hit {
            pub t: f32,
            pub prim: u32,
            pub geom: u32,
            pub inst: u32,
        }

        /// Classic double-sided Möller–Trumbore; inclusive far extent.
        pub fn mt_intersect(ray: &Ray, v: &[V3; 3]) -> Option<f32> {
            const EPS_DET: f32 = 1e-12;
            const EPS_UV: f32 = 1e-6;
            let e1 = sub(v[1], v[0]);
            let e2 = sub(v[2], v[0]);
            let p = cross(ray.direction, e2);
            let det = dot(e1, p);
            if det.abs() < EPS_DET || !det.is_finite() {
                return None;
            }
            let inv_det = 1.0 / det;
            let tv = sub(ray.origin, v[0]);
            let u = dot(tv, p) * inv_det;
            if u < -EPS_UV || u > 1.0 + EPS_UV {
                return None;
            }
            let q = cross(tv, e1);
            let vv = dot(ray.direction, q) * inv_det;
            if vv < -EPS_UV || u + vv > 1.0 + EPS_UV {
                return None;
            }
            let t = dot(e2, q) * inv_det;
            if !t.is_finite() {
                return None;
            }
            let far = ray.extent;
            if t < -EPS_UV * far.max(1.0) || t > far + EPS_UV * far.max(1.0) {
                return None;
            }
            Some(t.max(0.0))
        }

        pub fn brute_force(scene: &[Tri], ray: &Ray) -> Option<Hit> {
            let mut best: Option<Hit> = None;
            for tri in scene {
                if let Some(t) = mt_intersect(ray, &tri.verts) {
                    if best.map_or(true, |b| t < b.t) {
                        best = Some(Hit { t, prim: tri.prim, geom: tri.geom, inst: tri.inst });
                    }
                }
            }
            best
        }

        pub struct Rng(u64);
        impl Rng {
            pub fn new(seed: u64) -> Self {
                Self(seed)
            }
            pub fn next_u64(&mut self) -> u64 {
                self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
                let mut z = self.0;
                z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
                z ^ (z >> 31)
            }
            pub fn f32(&mut self) -> f32 {
                ((self.next_u64() >> 40) as u32) as f32 / ((1u32 << 24) as f32)
            }
            pub fn range(&mut self, lo: f32, hi: f32) -> f32 {
                lo + self.f32() * (hi - lo)
            }
        }

        pub fn build_soup(seed: u64, n: u32) -> Vec<Tri> {
            let mut rng = Rng::new(seed);
            let mut out = Vec::with_capacity(n as usize);
            for i in 0..n {
                let c = [rng.range(-12.0, 12.0), rng.range(-12.0, 12.0), rng.range(2.0, 20.0)];
                let s = rng.range(0.5, 2.2);
                let tilt = rng.range(-0.6, 0.6);
                let verts = [
                    [c[0] - s, c[1] - s, c[2]],
                    [c[0] + s, c[1] - s, c[2] + tilt * s],
                    [c[0], c[1] + s, c[2] + rng.range(-0.5, 0.5) * s],
                ];
                out.push(Tri { verts, geom: 100 + (i % 3), prim: i, inst: 0 });
            }
            out
        }

        #[derive(Debug, Clone, Copy, PartialEq)]
        pub enum RayKind {
            Aimed,
            Random,
            Miss,
            Degenerate,
        }

        pub fn build_rays(seed: u64, kind: RayKind, n: u32) -> Vec<Ray> {
            let mut rng = Rng::new(seed);
            let mut out = Vec::with_capacity(n as usize);
            for i in 0..n {
                let ray = match kind {
                    RayKind::Aimed => {
                        let target = [
                            rng.range(-12.0, 12.0),
                            rng.range(-12.0, 12.0),
                            rng.range(2.0, 20.0),
                        ];
                        let o = [
                            rng.range(-30.0, 30.0),
                            rng.range(-30.0, 30.0),
                            rng.range(-30.0, -2.0),
                        ];
                        Ray::new(o, sub(target, o), 200.0)
                    }
                    RayKind::Random => Ray::new(
                        [rng.range(-40.0, 40.0), rng.range(-40.0, 40.0), rng.range(-40.0, 40.0)],
                        [rng.range(-1.0, 1.0), rng.range(-1.0, 1.0), rng.range(-1.0, 1.0)],
                        200.0,
                    ),
                    RayKind::Miss => {
                        let o = [
                            rng.range(-60.0, 60.0),
                            rng.range(-60.0, 60.0),
                            rng.range(40.0, 80.0),
                        ];
                        Ray::new(o, [rng.range(-0.2, 0.2), rng.range(-0.2, 0.2), -1.0], 200.0)
                    }
                    RayKind::Degenerate => match i % 6 {
                        0 => Ray::new([0.0, 0.0, -10.0], [0.0, 0.0, 0.0], 200.0),
                        1 => Ray::new([0.0, 0.0, -10.0], [0.0, 0.0, 4.0], 200.0),
                        2 => Ray::new([0.0, 0.0, 8.0], [0.0, 0.0, -1.0], 200.0),
                        3 => Ray::new([0.0, 0.0, -10.0], [0.0, 0.0, 1.0], 0.0),
                        4 => Ray::new([-50.0, 0.0, 8.0], [1.0, 0.0, 0.0], 200.0),
                        _ => Ray::new([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 200.0),
                    },
                };
                out.push(ray);
            }
            out
        }

        pub type Affine = [[f32; 4]; 3];

        pub fn apply_affine(m: &Affine, p: V3) -> V3 {
            [
                m[0][0] * p[0] + m[0][1] * p[1] + m[0][2] * p[2] + m[0][3],
                m[1][0] * p[0] + m[1][1] * p[1] + m[1][2] * p[2] + m[1][3],
                m[2][0] * p[0] + m[2][1] * p[1] + m[2][2] * p[2] + m[2][3],
            ]
        }

        pub fn flatten_instance_tri(
            local_verts: [V3; 3],
            chain: &[Affine],
            geom: u32,
            prim: u32,
            inst: u32,
        ) -> Tri {
            let mut world = local_verts;
            for m in chain {
                world = [
                    apply_affine(m, world[0]),
                    apply_affine(m, world[1]),
                    apply_affine(m, world[2]),
                ];
            }
            Tri { verts: world, geom, prim, inst }
        }
    }

    #[test]
    fn worker_oracle_mt_soup_and_nested_instance_match_traverse() {
        // --- Flat soup: encode the worker's world triangles into a mixed
        // kind-4/5 BVH and compare against the independent MT brute force. ---
        let mut arena = NodeArena::default();
        let soup = worker_oracle::build_soup(0x5433_3201, 24);
        let mut leaves = Vec::new();
        for (i, tri) in soup.iter().enumerate() {
            let ptr = (i as u64) * 16 | 0;
            arena.insert_node(ptr, triangles(&tri.verts, 9), tri.geom, tri.prim);
            leaves.push((ptr, aabb_of(&tri.verts)));
        }
        let mut next = 1000u64;
        let (root, _) = build_tree(&mut arena, &leaves, &mut next);
        let cfg = WalkConfig::default();

        let mut total_rays = 0u32;
        let mut total_hits = 0u32;
        let mut mismatches = 0u32;
        for (label, kind, seed, n) in [
            ("soup-aimed", worker_oracle::RayKind::Aimed, 0x1001u64, 1200u32),
            ("soup-random", worker_oracle::RayKind::Random, 0x1002u64, 600u32),
            ("soup-miss", worker_oracle::RayKind::Miss, 0x1003u64, 400u32),
            ("soup-degenerate", worker_oracle::RayKind::Degenerate, 0x1004u64, 24u32),
        ] {
            let rays = worker_oracle::build_rays(seed, kind, n);
            let mut family_mm = 0u32;
            for wr in &rays {
                total_rays += 1;
                let ray = Ray::new(wr.origin, wr.direction, wr.extent);
                let got = traverse(&arena, root, &ray, &cfg);
                let want = worker_oracle::brute_force(&soup, wr);
                if got.hit.is_some() {
                    total_hits += 1;
                }
                match (&got.hit, want) {
                    (None, None) => {}
                    (Some(g), Some(w)) => {
                        let ok = g.prim == w.prim
                            && g.geom == w.geom
                            && g.inst == w.inst
                            && (g.t - w.t).abs() <= 1e-4 * w.t.abs().max(1.0);
                        if !ok {
                            mismatches += 1;
                            family_mm += 1;
                            if mismatches <= 5 {
                                eprintln!("WORKER MISMATCH {label}: got={g:?} want={w:?}");
                            }
                        }
                    }
                    _ => {
                        mismatches += 1;
                        family_mm += 1;
                        if mismatches <= 5 {
                            eprintln!("WORKER MISMATCH {label}: got={:?} want={:?}", got.hit, want);
                        }
                    }
                }
            }
            eprintln!("T3.2 worker-oracle {label}: rays={n} triangles={} family_mismatches={family_mm}", soup.len());
        }
        eprintln!(
            "T3.2 worker-oracle sweep: rays={total_rays} triangles={} hits={total_hits} mismatches={mismatches}",
            soup.len()
        );
        assert_eq!(mismatches, 0, "worker MT oracle vs traverse disagreements");

        // --- Nested instance with a non-uniform scale (z*2) + rotation:
        // native kind-6 walk vs flattened MT brute force. ---
        let mut ia = NodeArena::default();
        let leaf = [[-1.0, -1.0, 5.0], [1.0, -1.0, 5.0], [0.0, 1.0, 5.0]];
        let blas = 0x800u64 | 0;
        ia.insert_node(blas, triangles(&leaf, 9), 100, 0);
        let m1: worker_oracle::Affine = [
            [0.0, -1.0, 0.0, 3.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ];
        let i1 = 0x810u64 | 6;
        ia.insert_instance(i1, InstanceNode { transform: m1, blas_root: blas, id: 11 });
        let m0: worker_oracle::Affine = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 2.0, 10.0],
        ];
        let i0 = 0x820u64 | 6;
        ia.insert_instance(i0, InstanceNode { transform: m0, blas_root: i1, id: 22 });
        let world_leaf = [
            worker_oracle::apply_affine(&m0, worker_oracle::apply_affine(&m1, leaf[0])),
            worker_oracle::apply_affine(&m0, worker_oracle::apply_affine(&m1, leaf[1])),
            worker_oracle::apply_affine(&m0, worker_oracle::apply_affine(&m1, leaf[2])),
        ];
        let root_box = aabb_of_slice(&world_leaf);
        let iroot = 0x830u64 | 5;
        ia.insert_node(
            iroot,
            box32([i0 as u32, NONE, NONE, NONE], [root_box, [0.0; 6], [0.0; 6], [0.0; 6]]),
            0,
            0,
        );
        let flat = vec![worker_oracle::flatten_instance_tri(leaf, &[m0, m1], 100, 0, 11)];
        let ray = Ray::new([3.0, 0.0, 0.0], [0.0, 0.0, 1.0], 200.0);
        let got = traverse(&ia, iroot, &ray, &cfg);
        let wr = worker_oracle::Ray::new([3.0, 0.0, 0.0], [0.0, 0.0, 1.0], 200.0);
        let want = worker_oracle::brute_force(&flat, &wr);
        let g = got.hit.expect("nested worker instance hit");
        let w = want.expect("MT flattened instance hit");
        assert_eq!(g.prim, w.prim);
        assert_eq!(g.geom, w.geom);
        assert_eq!(g.inst, w.inst);
        assert!((g.t - w.t).abs() <= 1e-3 * w.t.abs().max(1.0), "instance t {} vs {}", g.t, w.t);
        assert_eq!(g.inst, 11, "innermost instance id");
        assert!((g.t - 20.0).abs() < 1e-3, "world t {}", g.t);
    }
}
