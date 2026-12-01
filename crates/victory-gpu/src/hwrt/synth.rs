//! Test helpers: synthetic console structures (what the title's builder
//! makes, in the layout `decode` reads) and a CPU walk of their nodes with
//! the console instruction's model (`victory_shader::bvh::intersect`), the
//! reference a host build must agree with.

use super::decode::{BLOCK, Compression, centre, flags, invert, leaf, mul, rotation};
use victory_shader::bvh;

/// A small deterministic generator.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1)
    }
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    /// In [0, 1).
    pub fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
    pub fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.unit()
    }
    pub fn below(&mut self, n: u32) -> u32 {
        (self.next() % u64::from(n)) as u32
    }
    pub fn point(&mut self, lo: f32, hi: f32) -> [f32; 3] {
        [self.range(lo, hi), self.range(lo, hi), self.range(lo, hi)]
    }
}

/// A leaf as the builder writes it: four node vertices (object space), one
/// or two triangles, each with a primitive index and the rotation (0-2)
/// that turns its node order into the input triangle's.
#[derive(Debug, Clone, Copy)]
pub struct Leaf {
    pub geometry: u32,
    pub primitives: [u32; 2],
    pub node: [[f32; 3]; 4],
    pub quad: bool,
    pub rotations: [u32; 2],
}

/// The id byte of a rotation: I's vertex at (1 + r) % 3, J's at (2 + r) % 3.
pub const ID_BYTES: [u32; 3] = [9, 2, 4];

impl Leaf {
    /// The input triangles (geometry, primitive, vertices).
    pub fn triangles(&self) -> Vec<Input> {
        (0..=usize::from(self.quad))
            .map(|k| {
                let mut c = bvh::TRIANGLE_VERTICES[k];
                c.rotate_left(self.rotations[k] as usize);
                Input {
                    geometry: self.geometry,
                    primitive: self.primitives[k],
                    vertices: c.map(|v| self.node[v as usize]),
                }
            })
            .collect()
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Input {
    pub geometry: u32,
    pub primitive: u32,
    pub vertices: [[f32; 3]; 3],
}

/// A synthetic bottom-level structure.
#[derive(Debug, Clone)]
pub struct Scene {
    pub name: &'static str,
    pub leaves: Vec<Leaf>,
    pub triangles: Vec<Input>,
    pub quads: bool,
    /// Box nodes of 16-bit floats (else 32-bit).
    pub box16: bool,
    /// Compressed: (rotation 0-63, scale to local space per axis).
    pub compressed: Option<(u32, [f32; 3])>,
}

impl Scene {
    fn new(name: &'static str, leaves: Vec<Leaf>, box16: bool, compressed: Option<(u32, [f32; 3])>) -> Self {
        let triangles = leaves.iter().flat_map(Leaf::triangles).collect();
        let quads = leaves.iter().any(|l| l.quad);
        Self { name, leaves, triangles, quads, box16, compressed }
    }

    /// The input triangles by geometry and primitive.
    pub fn sorted(&self) -> Vec<Input> {
        let mut t = self.triangles.clone();
        t.sort_by_key(|t| (t.geometry, t.primitive));
        t
    }

    /// The compression parameters and what takes an object-space point to
    /// local space.
    pub fn compression(&self) -> (Compression, [f32; 3], [f32; 3]) {
        let (min, max) = self.rotated_bounds();
        match self.compressed {
            None => (Compression::NONE, min, max),
            Some((r, scale)) => {
                let c = centre(min, max);
                let mut bits = Compression::scaled_by(scale).0 | r << 24;
                if c != [0.0; 3] {
                    bits |= 1 << 30;
                }
                (Compression(bits), min, max)
            }
        }
    }

    /// The header bounds: object-space vertices after the rotation.
    fn rotated_bounds(&self) -> ([f32; 3], [f32; 3]) {
        let r = self.compressed.map_or(0, |c| c.0);
        let m = rotation(r);
        let mut min = [f32::INFINITY; 3];
        let mut max = [f32::NEG_INFINITY; 3];
        for l in &self.leaves {
            for v in &l.node[..if l.quad { 4 } else { 3 }] {
                let p = mul(&m, *v);
                for a in 0..3 {
                    min[a] = min[a].min(p[a]);
                    max[a] = max[a].max(p[a]);
                }
            }
        }
        (min, max)
    }

    /// An object-space point in local space.
    pub fn to_local(&self, p: [f32; 3]) -> [f32; 3] {
        let Some((r, scale)) = self.compressed else { return p };
        let (c, min, max) = self.compression();
        let o = c.centre(min, max);
        let q = mul(&rotation(r), p);
        std::array::from_fn(|a| (q[a] - o[a]) * scale[a])
    }

    /// An object-space direction in local space.
    pub fn to_local_direction(&self, d: [f32; 3]) -> [f32; 3] {
        let Some((r, scale)) = self.compressed else { return d };
        let q = mul(&rotation(r), d);
        std::array::from_fn(|a| q[a] * scale[a])
    }
}

/// A random triangle leaf (or a quad: two triangles sharing node vertices
/// 1 and 2) near `at`.
fn random_leaf(rng: &mut Rng, at: [f32; 3], size: f32, quad: bool, geometry: u32, primitives: [u32; 2]) -> Leaf {
    let p = |rng: &mut Rng| std::array::from_fn(|a| at[a] + rng.range(-size, size));
    let node = if quad {
        // A planar-ish quad: corners 0 and 3 opposite, 1 and 2 shared.
        let (o, u, v) = (p(rng), p(rng), p(rng));
        let e = |w: [f32; 3]| std::array::from_fn::<f32, 3, _>(|a| w[a] - at[a]);
        let (u, v) = (e(u), e(v));
        let bend = rng.range(-0.1, 0.1) * size;
        [o, add(o, u), add(o, v), [o[0] + u[0] + v[0] + bend, o[1] + u[1] + v[1], o[2] + u[2] + v[2]]]
    } else {
        [p(rng), p(rng), p(rng), [0.0; 3]]
    };
    Leaf { geometry, primitives, node, quad, rotations: [rng.below(3), rng.below(3)], }
}

fn add(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

/// The scenes every test runs: each node layout the decoder has to read.
pub fn scenes() -> Vec<Scene> {
    let mut rng = Rng::new(0x5ca1_ab1e);
    let mut out = Vec::new();
    // Single triangles, 32-bit boxes, one geometry.
    let leaves = (0..300u32).map(|n| random_leaf(&mut rng, rng_point(n, 20.0), 1.5, false, 0, [n, u32::MAX])).collect();
    out.push(Scene::new("box32 triangles", leaves, false, None));
    // Quads in 16-bit boxes.
    let leaves = (0..200u32).map(|n| random_leaf(&mut rng, rng_point(n + 999, 20.0), 1.5, true, 0, [2 * n, 2 * n + 1])).collect();
    out.push(Scene::new("box16 quads", leaves, true, None));
    // Three geometries, quads and triangles mixed, primitive indices
    // counting per geometry.
    let mut next = [0u32; 3];
    let leaves = (0..240u32)
        .map(|n| {
            let g = rng.below(3);
            let quad = rng.below(2) == 0;
            let p = [next[g as usize], next[g as usize] + 1];
            next[g as usize] += 1 + u32::from(quad);
            random_leaf(&mut rng, rng_point(n + 77, 25.0), 2.0, quad, g, p)
        })
        .collect();
    out.push(Scene::new("geometries", leaves, false, None));
    // Gaps: geometry 1 missing, every third primitive missing.
    let leaves = (0..150u32)
        .map(|n| {
            let g = if n % 2 == 0 { 0 } else { 2 };
            random_leaf(&mut rng, rng_point(n + 5000, 20.0), 1.5, false, g, [3 * (n / 2) + n % 3 % 2, u32::MAX])
        })
        .collect();
    out.push(Scene::new("gaps", leaves, false, None));
    // Compressed: rotated, moved away from 0 (translated) and scaled.
    for (name, r, scale, box16) in [
        ("compressed box32", 0x15, [0.5, 2.0, 0.25], false),
        ("compressed box16 quads", 0x2e, [4.0, 1.0, 0.5], true),
    ] {
        let at = [300.0, -120.0, 40.0];
        let leaves = (0..200u32)
            .map(|n| {
                let quad = box16;
                let c = add(at, rng_point(n + 31, 15.0));
                random_leaf(&mut rng, c, 1.5, quad, 0, [2 * n, 2 * n + 1])
            })
            .collect();
        out.push(Scene::new(name, leaves, box16, Some((r, scale))));
    }
    out
}

/// A point in a box of half-size `spread`, from a number.
fn rng_point(n: u32, spread: f32) -> [f32; 3] {
    let mut r = Rng::new(u64::from(n) + 17);
    r.point(-spread, spread)
}

/// A 32-bit float as the 16-bit float nearest it (ties to even).
pub fn f16_nearest(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = (bits >> 16 & 0x8000) as u16;
    let a = x.abs();
    if a.is_nan() {
        return sign | 0x7e00;
    }
    if a >= 65520.0 {
        return sign | 0x7c00;
    }
    if a < 6.103_515_6e-5 {
        return sign | (a * 16_777_216.0).round_ties_even() as u16;
    }
    let e = (a.to_bits() >> 23) as i32 - 127 + 15;
    let mantissa = a.to_bits() & 0x7f_ffff;
    let mut h = (e as u32) << 10 | mantissa >> 13;
    let rest = mantissa & 0x1fff;
    if rest > 0x1000 || (rest == 0x1000 && h & 1 == 1) {
        h += 1;
    }
    sign | h as u16
}

/// The 16-bit float next below (`down`) or above `h`.
fn f16_step(h: u16, down: bool) -> u16 {
    let negative = h & 0x8000 != 0;
    let magnitude = h & 0x7fff;
    match (down, negative, magnitude) {
        (true, false, 0) => 0x8001,
        (false, true, 0) => 0x0001,
        (true, false, _) | (false, true, _) => h - 1,
        _ => h + 1,
    }
}

/// The largest 16-bit float at most `x` (`down`), or the smallest at least.
pub fn f16_bound(x: f32, down: bool) -> u16 {
    let mut h = f16_nearest(x);
    let v = bvh::half_to_f32(h);
    if (down && v > x) || (!down && v < x) {
        h = f16_step(h, down);
    }
    h
}

/// A structure being laid out: block 0 is the header.
struct Layout {
    blocks: Vec<[u8; BLOCK]>,
}

impl Layout {
    fn take(&mut self, n: usize) -> usize {
        let at = self.blocks.len();
        self.blocks.resize(at + n, [0; BLOCK]);
        at
    }
    fn put(&mut self, block: usize, word: usize, value: u32) {
        let (b, w) = (block + word / 16, word % 16);
        self.blocks[b][4 * w..4 * w + 4].copy_from_slice(&value.to_le_bytes());
    }
    fn bytes(&self) -> Vec<u8> {
        self.blocks.concat()
    }
}

/// An item of a tree: its node pointer and its box (min xyz, max xyz).
type Item = (u32, [f32; 6]);

fn bounds_of(items: &[Item]) -> [f32; 6] {
    let mut b = [f32::INFINITY, f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY];
    for (_, i) in items {
        for a in 0..3 {
            b[a] = b[a].min(i[a]);
            b[3 + a] = b[3 + a].max(i[3 + a]);
        }
    }
    b
}

/// Box nodes over `items` (four children a node, split along the longest
/// axis), returning the root's pointer.
fn tree(layout: &mut Layout, mut items: Vec<Item>, box16: bool) -> u32 {
    if items.len() == 1 {
        return items[0].0;
    }
    let b = bounds_of(&items);
    let axis = (0..3).max_by(|&x, &y| (b[3 + x] - b[x]).total_cmp(&(b[3 + y] - b[y]))).unwrap_or(0);
    items.sort_by(|p, q| (p.1[axis] + p.1[3 + axis]).total_cmp(&(q.1[axis] + q.1[3 + axis])));
    let groups = items.len().min(4);
    let per = items.len().div_ceil(groups);
    let children: Vec<Item> = items
        .chunks(per)
        .map(|c| {
            let child = c.to_vec();
            let bounds = bounds_of(&child);
            (tree(layout, child, box16), bounds)
        })
        .collect();
    let at = layout.take(if box16 { 1 } else { 2 });
    for slot in 0..4 {
        layout.put(at, slot, children.get(slot).map_or(bvh::NONE, |c| c.0));
    }
    for (slot, (_, c)) in children.iter().enumerate() {
        if box16 {
            for k in 0..6 {
                let half = 6 * slot + k;
                let h = u32::from(f16_bound(c[k], k < 3));
                let w = 4 + half / 2;
                let mut v = u32::from_le_bytes(layout.blocks[at][4 * w..4 * w + 4].try_into().expect("4"));
                v |= h << (16 * (half % 2));
                layout.put(at, w, v);
            }
        } else {
            for k in 0..6 {
                layout.put(at, 4 + 6 * slot + k, c[k].to_bits());
            }
        }
    }
    // Empty slots: a box no ray enters.
    for slot in children.len()..4 {
        for k in 0..6 {
            let v = if k < 3 { f32::INFINITY } else { f32::NEG_INFINITY };
            if box16 {
                let half = 6 * slot + k;
                let w = 4 + half / 2;
                let mut x = u32::from_le_bytes(layout.blocks[at][4 * w..4 * w + 4].try_into().expect("4"));
                x |= u32::from(f16_nearest(v)) << (16 * (half % 2));
                layout.put(at, w, x);
            } else {
                layout.put(at, 4 + 6 * slot + k, v.to_bits());
            }
        }
    }
    (at as u32) << 3 | if box16 { 4 } else { 5 }
}

#[allow(clippy::too_many_arguments)]
fn header(layout: &mut Layout, f: u32, elements: u32, min: [f32; 3], max: [f32; 3], root: u32, leaves: u32, c: u32) {
    let blocks = layout.blocks.len() as u32 - 1;
    layout.put(0, 0, f);
    layout.put(0, 1, blocks);
    layout.put(0, 3, elements);
    for a in 0..3 {
        layout.put(0, 4 + a, min[a].to_bits());
        layout.put(0, 7 + a, max[a].to_bits());
    }
    layout.put(0, 10, BLOCK as u32);
    layout.put(0, 12, root);
    layout.put(0, 13, leaves * BLOCK as u32);
    layout.put(0, 15, c);
}

/// The scene as the title's builder would leave it (rehydrated).
pub fn build(scene: &Scene) -> Vec<u8> {
    let mut layout = Layout { blocks: vec![[0; BLOCK]] };
    let (c, min, max) = scene.compression();
    let first = layout.take(scene.leaves.len());
    let mut items = Vec::new();
    for (n, l) in scene.leaves.iter().enumerate() {
        let at = first + n;
        let used = if l.quad { 4 } else { 3 };
        let mut b = [f32::INFINITY, f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY];
        for (v, p) in l.node.iter().enumerate() {
            let q = scene.to_local(*p);
            for a in 0..3 {
                layout.put(at, 3 * v + a, q[a].to_bits());
                if v < used {
                    b[a] = b[a].min(q[a]);
                    b[3 + a] = b[3 + a].max(q[a]);
                }
            }
        }
        let quad = if l.quad { leaf::QUAD } else { 0 };
        layout.put(at, 12, l.geometry << 8 | quad);
        layout.put(at, 13, l.primitives[0]);
        layout.put(at, 14, if l.quad { l.primitives[1] } else { u32::MAX });
        let ids = ID_BYTES[l.rotations[0] as usize] | if l.quad { ID_BYTES[l.rotations[1] as usize] << 8 } else { 0 };
        layout.put(at, 15, ids);
        items.push(((at as u32) << 3, b));
    }
    let root = tree(&mut layout, items, scene.box16);
    header(&mut layout, 6 | flags::BOTTOM, scene.leaves.len() as u32, min, max, root, first as u32, c.0);
    layout.bytes()
}

/// A top-level structure of one instance node per `(BLAS address, object
/// to world)`, `InstanceIndex` in order.
pub fn build_tlas(instances: &[(u64, [f32; 12])]) -> Vec<u8> {
    let mut layout = Layout { blocks: vec![[0; BLOCK]] };
    let mut items = Vec::new();
    for (n, (blas, m)) in instances.iter().enumerate() {
        let at = layout.take(2);
        for (i, v) in m.iter().enumerate() {
            layout.put(at, i, v.to_bits());
        }
        layout.put(at, 12, 0xff << 24 | n as u32);
        layout.put(at, 13, 0);
        layout.put(at, 14, 1 << 3 | 4);
        layout.put(at, 15, (blas >> 8) as u32);
        let w = invert(m).expect("invertible");
        let packed = [w[3], w[7], w[11], w[0], w[1], w[2], w[4], w[5], w[6], w[8], w[9], w[10]];
        for (i, v) in packed.iter().enumerate() {
            layout.put(at, 16 + i, v.to_bits());
        }
        layout.put(at, 28, n as u32);
        layout.put(at, 30, Compression::NONE.0);
        items.push(((at as u32) << 3 | 6, [-1.0, -1.0, -1.0, 1.0, 1.0, 1.0]));
    }
    let root = tree(&mut layout, items, false);
    header(&mut layout, 6, instances.len() as u32, [-1.0; 3], [1.0; 3], root, 1, Compression::NONE.0);
    layout.bytes()
}

/// A hit of the console walk.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hit {
    pub t: f32,
    /// I and J over the denominator.
    pub barycentrics: [f32; 2],
    pub geometry: u32,
    pub primitive: u32,
    /// The denominator is positive (the console's front face).
    pub front: bool,
}

/// The closest hit of a ray (in the structure's local space) by walking the
/// console nodes with the instruction's model, accepting `0 < t < extent`
/// as the title's first-hit walks do (no culling).
pub fn walk(bytes: &[u8], origin: [f32; 3], direction: [f32; 3], extent: f32) -> Option<Hit> {
    let word = |b: usize, i: usize| u32::from_le_bytes(bytes[b * BLOCK + 4 * i..b * BLOCK + 4 * i + 4].try_into().expect("4"));
    let root = word(0, 12);
    let mut best: Option<Hit> = None;
    let mut stack = vec![root];
    while let Some(pointer) = stack.pop() {
        // (The walks' own bits above the 29 of kind and offset.)
        let pointer = pointer & super::decode::POINTER_BITS;
        let at = (pointer >> 3) as usize;
        let kind = pointer & 7;
        let mut w = [0u32; 28];
        let n = if kind == 5 { 28 } else { 16 };
        if at == 0 || (at * BLOCK + 4 * n) > bytes.len() {
            continue;
        }
        for (i, v) in w.iter_mut().enumerate().take(n) {
            *v = word(at, i);
        }
        let limit = best.map_or(extent, |h| h.t);
        let ray = bvh::Ray::new(origin, direction, limit);
        match kind {
            4 | 5 => {
                let r = bvh::intersect(&w, kind, &ray, true);
                // Nearest first: pushed last.
                for &c in r.iter().rev() {
                    if c != bvh::NONE {
                        stack.push(c);
                    }
                }
            }
            0..=3 => {
                let quad = w[12] & leaf::QUAD != 0;
                for k in 0..=u32::from(quad) {
                    let r = bvh::intersect(&w, k, &ray, true).map(f32::from_bits);
                    let t = r[0] / r[1];
                    if t.is_finite() && t > 0.0 && t < limit.min(best.map_or(f32::INFINITY, |h| h.t)) {
                        best = Some(Hit {
                            t,
                            barycentrics: [r[2] / r[1], r[3] / r[1]],
                            geometry: w[12] >> 8,
                            primitive: w[13 + k as usize],
                            front: r[1] > 0.0,
                        });
                    }
                }
            }
            _ => {}
        }
    }
    best
}

/// A ray from outside at a point well inside triangle `t` (barycentrics at
/// least 0.05 from every edge): origin and direction in object space.
pub fn aim(rng: &mut Rng, t: &Input) -> ([f32; 3], [f32; 3]) {
    let (mut b1, mut b2) = (rng.range(0.05, 0.9), rng.range(0.05, 0.9));
    if b1 + b2 > 0.95 {
        (b1, b2) = (0.95 - b2.min(0.9), 0.95 - b1.min(0.9));
        b1 = b1.max(0.05);
        b2 = b2.max(0.05);
    }
    let v = t.vertices;
    let target: [f32; 3] = std::array::from_fn(|a| v[0][a] + b1 * (v[1][a] - v[0][a]) + b2 * (v[2][a] - v[0][a]));
    let dir = loop {
        let d = rng.point(-1.0, 1.0);
        let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        if l > 0.2 && l <= 1.0 {
            break d.map(|x| x / l);
        }
    };
    let far = rng.range(30.0, 80.0);
    let origin = std::array::from_fn(|a| target[a] - dir[a] * far);
    (origin, dir)
}

/// The closest hit by testing every leaf of the leaf table with the
/// instruction's model (no tree: for structures whose inner nodes are not
/// right), in the structure's local space; leaves with no vertices are
/// skipped.
pub fn walk_table(bytes: &[u8], origin: [f32; 3], direction: [f32; 3]) -> Option<Hit> {
    let word = |b: usize, i: usize| u32::from_le_bytes(bytes[b * BLOCK + 4 * i..b * BLOCK + 4 * i + 4].try_into().expect("4"));
    let (first, count) = (word(0, 13) as usize / BLOCK, word(0, 3) as usize);
    let ray = bvh::Ray::new(origin, direction, f32::INFINITY);
    let mut best: Option<Hit> = None;
    for at in first..(first + count).min(bytes.len() / BLOCK) {
        let mut w = [0u32; 28];
        for (i, v) in w.iter_mut().enumerate().take(16) {
            *v = word(at, i);
        }
        if w[..9].iter().all(|&x| x == 0) {
            continue;
        }
        for k in 0..=u32::from(w[12] & leaf::QUAD != 0) {
            let r = bvh::intersect(&w, k, &ray, true).map(f32::from_bits);
            let t = r[0] / r[1];
            if t.is_finite() && t > 0.0 && t < best.map_or(f32::INFINITY, |h| h.t) {
                best = Some(Hit {
                    t,
                    barycentrics: [r[2] / r[1], r[3] / r[1]],
                    geometry: w[12] >> 8,
                    primitive: w[13 + k as usize],
                    front: r[1] > 0.0,
                });
            }
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_bounds_are_conservative() {
        let mut rng = Rng::new(3);
        for _ in 0..10_000 {
            let x = rng.range(-300.0, 300.0);
            assert!(bvh::half_to_f32(f16_bound(x, true)) <= x);
            assert!(bvh::half_to_f32(f16_bound(x, false)) >= x);
        }
        assert_eq!(f16_nearest(1.0), 0x3c00);
        assert_eq!(f16_nearest(-2.0), 0xc000);
        assert_eq!(f16_nearest(f32::INFINITY), 0x7c00);
    }

    /// The walk finds the triangle a ray is aimed at (the reference itself
    /// works before anything is compared with it).
    #[test]
    fn the_walk_hits_what_it_is_aimed_at() {
        for scene in scenes() {
            let built = build(&scene);
            let mut rng = Rng::new(9);
            let mut hits = 0;
            for t in scene.triangles.iter().take(100) {
                let (o, d) = aim(&mut rng, t);
                if let Some(h) = walk(&built, scene.to_local(o), scene.to_local_direction(d), f32::INFINITY) {
                    hits += 1;
                    assert!(h.t > 0.0);
                }
            }
            assert!(hits >= 95, "{}: {hits} of 100 aimed rays hit", scene.name);
        }
    }
}
