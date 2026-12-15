//! Turns a [`World`] into renderable triangles, split into chunks for culling, and makes
//! the coarse patches that show the rest of the globe.
//!
//! Finished geometry is curved around the planet but stays relative to a [`Frame`], because
//! `f32` cannot hold positions on a whole planet.

use crate::geom::{flat, in_polygon, lerp, lift, right, smoothstep, Obb};
use crate::lots::{Building, BuildingKind, PathKind};
use crate::network::{
    corner_outline, Arm, Control, Node, Path3, RoadClass, RoadNetwork, SIGNAL_CYCLE,
};
use crate::noise::{cell_hash, noise};
use crate::planet::{face_dir, Frame, Planet};
use crate::settlement::SettlementKind;
use crate::terrain::par_rows;
use crate::world::World;
use glam::{vec2, vec3, Vec2, Vec3};
use std::collections::BTreeMap;

/// Surface types understood by the shader, stored in the colour's alpha byte.
pub mod mat {
    pub const PLAIN: u8 = 0;
    pub const TERRAIN: u8 = 1;
    /// Walls with windows; `uv` counts window bays and floors.
    pub const HOMES: u8 = 2;
    pub const GLASS: u8 = 3;
    pub const SHOPFRONT: u8 = 4;
    /// Asphalt; `uv` is metres across and along the road. Add the `RoadClass` index.
    pub const ROAD: u8 = 10;
    pub const ASPHALT: u8 = 20;
    pub const PAVING: u8 = 21;
    pub const WATER: u8 = 22;
    /// Signal lamp; `uv` is the start and duration of its lit window in the cycle.
    pub const LAMP: u8 = 23;
    /// Tree crown. Takes the instance's colour when drawn as an instance.
    pub const LEAVES: u8 = 24;
    /// Car body in the instance's colour.
    pub const BODYWORK: u8 = 25;
    /// Tail light, bright when the instance's colour has a non-zero alpha.
    pub const BRAKE: u8 = 26;
}

type Rgb = [u8; 3];

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Vertex {
    pub pos: [f32; 3],
    /// Unit normal mapped from `[-1, 1]` to `0..=254`.
    pub normal: [u8; 4],
    /// RGB plus material id.
    pub color: [u8; 4],
    pub uv: [f32; 2],
}

/// One tree: position of its foot, crown colour, and size in the alpha byte (100 = 1).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct TreeInstance {
    pub pos: [f32; 3],
    pub color: [u8; 4],
}

/// One vehicle: middle of its underside, paint (alpha = braking) and heading.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CarInstance {
    pub pos: [f32; 3],
    pub color: [u8; 4],
    pub heading: [f32; 3],
}

/// Trees of one square, in random order so that drawing the first few thins them evenly.
pub struct Grove {
    pub lo: Vec3,
    pub hi: Vec3,
    pub conifers: Vec<TreeInstance>,
    pub broadleaf: Vec<TreeInstance>,
}

#[derive(Default)]
pub struct Mesh {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
}

pub struct Chunk {
    pub lo: Vec3,
    pub hi: Vec3,
    pub mesh: Mesh,
}

pub struct WorldMesh {
    pub ground: Vec<Patch>,
    pub solid: Vec<Chunk>,
    /// Thin surfaces drawn on top of others (paint, footpaths).
    pub decal: Vec<Chunk>,
    /// Street furniture, hidden in the distance.
    pub detail: Vec<Chunk>,
    pub groves: Vec<Grove>,
    /// Cars standing in car parks, by vehicle kind.
    pub parked: Vec<Vec<CarInstance>>,
}

fn pack(n: Vec3) -> [u8; 4] {
    let f = |v: f32| (v * 127.0 + 127.0).round() as u8;
    [f(n.x), f(n.y), f(n.z), 0]
}

impl Mesh {
    fn vertex(&mut self, p: Vec3, n: Vec3, c: Rgb, m: u8, uv: Vec2) -> u32 {
        self.vertices.push(Vertex {
            pos: p.to_array(),
            normal: pack(n),
            color: [c[0], c[1], c[2], m],
            uv: uv.to_array(),
        });
        self.vertices.len() as u32 - 1
    }

    /// Quad with corners in order around its edge.
    fn quad_uv(&mut self, p: [Vec3; 4], n: Vec3, c: Rgb, m: u8, uv: [Vec2; 4]) {
        let k = self.vertices.len() as u32;
        for i in 0..4 {
            self.vertex(p[i], n, c, m, uv[i]);
        }
        self.indices.extend([k, k + 1, k + 2, k, k + 2, k + 3]);
    }

    fn quad(&mut self, p: [Vec3; 4], n: Vec3, c: Rgb, m: u8) {
        self.quad_uv(p, n, c, m, [Vec2::ZERO; 4]);
    }

    fn tri(&mut self, p: [Vec3; 3], n: Vec3, c: Rgb, m: u8) {
        let k = self.vertices.len() as u32;
        for q in p {
            self.vertex(q, n, c, m, Vec2::ZERO);
        }
        self.indices.extend([k, k + 1, k + 2]);
    }

    /// Four walls. Windows are spread evenly: one bay per `bay` metres, one row per `floor`.
    fn walls(&mut self, o: &Obb, y0: f32, y1: f32, c: Rgb, m: u8, bay: f32, floor: f32) {
        let k = o.corners();
        for i in 0..4 {
            let (a, b) = (k[i], k[(i + 1) % 4]);
            let len = a.distance(b);
            let n = lift(-right((b - a) / len), 0.0);
            let u = (len / bay).round().max(1.0);
            let v = ((y1 - y0) / floor).round().max(1.0);
            self.quad_uv(
                [lift(a, y0), lift(b, y0), lift(b, y1), lift(a, y1)],
                n,
                c,
                m,
                [vec2(0.0, 0.0), vec2(u, 0.0), vec2(u, v), vec2(0.0, v)],
            );
        }
    }

    fn top(&mut self, o: &Obb, y: f32, c: Rgb, m: u8) {
        self.quad(o.corners().map(|p| lift(p, y)), Vec3::Y, c, m);
    }

    fn boxed(&mut self, o: &Obb, y0: f32, y1: f32, c: Rgb) {
        self.walls(o, y0, y1, c, mat::PLAIN, 3.0, 3.0);
        self.top(o, y1, c, mat::PLAIN);
    }

    fn post(&mut self, p: Vec3, half: f32, height: f32, c: Rgb) {
        let o = Obb { center: flat(p), half: Vec2::splat(half), u: Vec2::X };
        self.boxed(&o, p.y, p.y + height, c);
    }

    /// Gable roof with its ridge along the footprint's x axis.
    fn gable(&mut self, o: &Obb, y: f32, rise: f32, over: f32, roof: Rgb, wall: Rgb) {
        let (hx, hy) = (o.half.x, o.half.y);
        let at = |x: f32, z: f32, y: f32| lift(o.at(x, z), y);
        for s in [-1.0, 1.0] {
            self.tri(
                [at(s * hx, -hy, y), at(s * hx, hy, y), at(s * hx, 0.0, y + rise)],
                lift(o.u * s, 0.0),
                wall,
                mat::PLAIN,
            );
            let (ex, drop) = (hx + over, rise * over / hy);
            let n = (lift(o.v() * s, 0.0) * rise + Vec3::Y * hy).normalize();
            self.quad(
                [
                    at(-ex, s * (hy + over), y - drop),
                    at(ex, s * (hy + over), y - drop),
                    at(ex, 0.0, y + rise),
                    at(-ex, 0.0, y + rise),
                ],
                n,
                roof,
                mat::PLAIN,
            );
        }
    }

    /// Upright cylinder or cone.
    #[allow(clippy::too_many_arguments)]
    fn cone(&mut self, p: Vec3, r0: f32, r1: f32, h: f32, sides: u32, c: Rgb, m: u8) {
        let base = self.vertices.len() as u32;
        let tilt = (r0 - r1) / h.max(0.01);
        for i in 0..=sides {
            let a = i as f32 * std::f32::consts::TAU / sides as f32;
            let d = vec3(a.cos(), 0.0, a.sin());
            let n = (d + Vec3::Y * tilt).normalize();
            self.vertex(p + d * r0, n, c, m, Vec2::ZERO);
            self.vertex(p + d * r1 + Vec3::Y * h, n, c, m, Vec2::ZERO);
        }
        for i in 0..sides {
            let k = base + i * 2;
            self.indices.extend([k, k + 2, k + 3, k, k + 3, k + 1]);
        }
        if r1 > 0.05 {
            let k = self.vertex(p + Vec3::Y * h, Vec3::Y, c, m, Vec2::ZERO);
            for i in 0..=sides {
                let a = i as f32 * std::f32::consts::TAU / sides as f32;
                let d = vec3(a.cos(), 0.0, a.sin());
                self.vertex(p + d * r1 + Vec3::Y * h, Vec3::Y, c, m, Vec2::ZERO);
                if i > 0 {
                    self.indices.extend([k, k + i, k + i + 1]);
                }
            }
        }
    }

    /// Low-poly rounded blob for tree crowns.
    fn blob(&mut self, c: Vec3, r: Vec3, color: Rgb) {
        let base = self.vertices.len() as u32;
        const SIDES: u32 = 7;
        for (y, w) in [(-0.75f32, 0.6f32), (0.0, 1.0), (0.7, 0.68)] {
            for i in 0..SIDES {
                let a = (i as f32 + y) * std::f32::consts::TAU / SIDES as f32;
                let d = vec3(a.cos() * w, y, a.sin() * w);
                self.vertex(c + d * r, d.normalize(), color, mat::LEAVES, Vec2::ZERO);
            }
        }
        let top = self.vertex(c + Vec3::Y * r.y, Vec3::Y, color, mat::LEAVES, Vec2::ZERO);
        for i in 0..SIDES {
            let j = (i + 1) % SIDES;
            for ring in 0..2 {
                let (a, b) = (base + ring * SIDES + i, base + ring * SIDES + j);
                self.indices.extend([a, b, b + SIDES, a, b + SIDES, a + SIDES]);
            }
            self.indices.extend([base + 2 * SIDES + i, base + 2 * SIDES + j, top]);
        }
    }
}

/// A set of meshes bucketed by position.
struct Layer {
    size: f32,
    map: BTreeMap<(i32, i32), Mesh>,
}

impl Layer {
    fn new(size: f32) -> Self {
        Layer { size, map: BTreeMap::new() }
    }

    fn at(&mut self, p: Vec2) -> &mut Mesh {
        let k = (p / self.size).floor();
        self.map.entry((k.x as i32, k.y as i32)).or_default()
    }

    /// Curves everything around the planet.
    fn finish(self, frame: &Frame) -> Vec<Chunk> {
        let turn = frame.radius < 1e6;
        let bend = |mut m: Mesh| {
            for v in &mut m.vertices {
                let p = Vec3::from(v.pos);
                v.pos = frame.bend(p).to_array();
                if turn {
                    let n = [v.normal[0], v.normal[1], v.normal[2]];
                    let n = Vec3::from(n.map(|b| b as f32 / 127.0 - 1.0));
                    v.normal = pack(frame.bend_dir(flat(p), n).clamp(Vec3::NEG_ONE, Vec3::ONE));
                }
            }
            chunk(m)
        };
        self.map.into_values().filter(|m| !m.indices.is_empty()).map(bend).collect()
    }
}

fn chunk(mesh: Mesh) -> Chunk {
    let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
    for v in &mesh.vertices {
        lo = lo.min(v.pos.into());
        hi = hi.max(v.pos.into());
    }
    Chunk { lo, hi, mesh }
}

const CONCRETE: Rgb = [168, 165, 158];
const KERB: Rgb = [190, 188, 182];
const WALK: Rgb = [176, 172, 164];
const TAR: Rgb = [62, 63, 67];
const GRAVEL: Rgb = [136, 126, 108];
const PAINT: Rgb = [226, 226, 220];
const METAL: Rgb = [78, 82, 86];
const KERB_HEIGHT: f32 = 0.15;

pub fn build(world: &World) -> WorldMesh {
    let size = 640.0;
    let (mut solid, mut decal, mut detail) =
        (Layer::new(size), Layer::new(size), Layer::new(size));
    let net = &world.roads;
    for e in 0..net.edges.len() {
        road(net, e, &mut solid, &mut detail);
    }
    for n in &net.nodes {
        junction(net, n, &mut solid, &mut decal, &mut detail);
    }
    for p in &world.parking {
        car_park(net, p, &mut solid, &mut decal);
    }
    for b in &world.buildings {
        building(b, solid.at(b.footprint.center));
    }
    paths(world, &mut decal, &mut detail);
    let f = &world.frame;
    WorldMesh {
        ground: ground(world),
        solid: solid.finish(f),
        decal: decal.finish(f),
        detail: detail.finish(f),
        groves: groves(world),
        parked: parked(world),
    }
}

fn groves(world: &World) -> Vec<Grove> {
    const SIZE: f32 = 420.0;
    let mut map: BTreeMap<(i32, i32), Vec<&crate::world::Tree>> = BTreeMap::new();
    for t in &world.trees {
        let k = (flat(t.pos) / SIZE).floor();
        map.entry((k.x as i32, k.y as i32)).or_default().push(t);
    }
    map.into_values()
        .map(|mut list| {
            list.sort_by_key(|t| t.pos.x.to_bits().wrapping_mul(0x9E37_79B9) ^ t.pos.z.to_bits());
            let mut g = Grove {
                lo: Vec3::splat(f32::MAX),
                hi: Vec3::splat(f32::MIN),
                conifers: Vec::new(),
                broadleaf: Vec::new(),
            };
            for t in list {
                let pos = world.frame.bend(t.pos - Vec3::Y * 0.2);
                g.lo = g.lo.min(pos - vec3(5.0, 1.0, 5.0));
                g.hi = g.hi.max(pos + vec3(5.0, 16.0, 5.0));
                let [r, green, b] = crown(t.conifer, t.tint);
                let color = [r, green, b, (t.scale * 100.0) as u8];
                let into = if t.conifer { &mut g.conifers } else { &mut g.broadleaf };
                into.push(TreeInstance { pos: pos.to_array(), color });
            }
            g
        })
        .collect()
}

fn parked(world: &World) -> Vec<Vec<CarInstance>> {
    let mut out: Vec<Vec<CarInstance>> = VEHICLES.iter().map(|_| Vec::new()).collect();
    for p in &world.parking {
        for (k, s) in p.stalls.iter().enumerate() {
            let roll = |n: u32| cell_hash(n ^ p.id as u32, k as i32, world.tile as i32);
            if roll(1) > 0.62 {
                continue;
            }
            // Some people reverse in.
            let d = if roll(2) < 0.2 { -s.heading } else { s.heading };
            let at = flat(s.pos);
            let pad = p.pad.height(at + d) - p.pad.height(at - d);
            let heading = lift(d, pad * 0.5).normalize();
            let [r, g, b] = paint_color(roll(3));
            out[(roll(4) < 0.15) as usize].push(CarInstance {
                pos: world.frame.bend(s.pos + Vec3::Y * 0.02).to_array(),
                color: [r, g, b, 0],
                heading: world.frame.bend_dir(at, heading).to_array(),
            });
        }
    }
    out
}

/// Length, width and height of each vehicle kind: car, van, lorry, bus.
pub const VEHICLES: [[f32; 3]; 4] =
    [[4.4, 1.8, 1.45], [5.3, 2.0, 2.2], [8.6, 2.4, 3.3], [11.0, 2.5, 3.1]];

/// Car colours in roughly the mix seen on real roads.
pub fn paint_color(roll: f32) -> Rgb {
    const PAINTS: [Rgb; 12] = [
        [224, 226, 228], [214, 216, 218], [38, 40, 44], [52, 54, 58], [128, 132, 138],
        [158, 162, 166], [34, 62, 112], [58, 96, 148], [160, 32, 34], [120, 28, 32],
        [44, 84, 62], [206, 150, 52],
    ];
    PAINTS[(roll * PAINTS.len() as f32) as usize % PAINTS.len()]
}

/// Vehicle model facing +x with its underside at the origin.
pub fn vehicle(kind: usize) -> Mesh {
    let [l, w, h] = VEHICLES[kind];
    let mut m = Mesh::default();
    let part = |m: &mut Mesh, x0: f32, x1: f32, half: f32, y0: f32, y1: f32, c: Rgb, k: u8| {
        let o = Obb { center: vec2((x0 + x1) * 0.5, 0.0), half: vec2((x1 - x0) * 0.5, half), u: Vec2::X };
        m.walls(&o, y0, y1, c, k, 99.0, 99.0);
        m.top(&o, y1, c, k);
    };
    let (f, r, s) = (l * 0.5, -l * 0.5, w * 0.5);
    let white = [255, 255, 255];
    let glass = [30, 36, 44];
    let body = mat::BODYWORK;
    match kind {
        0 | 1 => {
            let waist = if kind == 0 { 0.86 } else { 1.15 };
            part(&mut m, r, f, s, 0.28, waist, white, body);
            // Cabin: glass sides that lean in, under a painted roof.
            let (a0, a1) = if kind == 0 { (r + 0.35, f - 1.15) } else { (r + 0.05, f - 0.85) };
            let (b0, b1) = if kind == 0 { (a0 + 0.55, a1 - 0.75) } else { (a0 + 0.1, a1 - 0.6) };
            let (lo, hi) = (s - 0.05, s - 0.22);
            let at = |x: f32, z: f32, y: f32| vec3(x, y, z);
            let low = [at(a0, -lo, waist), at(a1, -lo, waist), at(a1, lo, waist), at(a0, lo, waist)];
            let top = [at(b0, -hi, h), at(b1, -hi, h), at(b1, hi, h), at(b0, hi, h)];
            for i in 0..4 {
                let j = (i + 1) % 4;
                let n = (top[i] - low[i]).cross(low[j] - low[i]).normalize();
                m.quad([low[i], low[j], top[j], top[i]], n, glass, mat::PLAIN);
            }
            m.quad(top, Vec3::Y, white, body);
        }
        2 => {
            part(&mut m, f - 2.1, f, s, 0.5, 2.5, white, body);
            part(&mut m, f - 0.7, f + 0.02, s - 0.12, 1.5, 2.25, glass, mat::PLAIN);
            part(&mut m, r, f - 2.3, s, 0.9, h, [214, 214, 210], mat::PLAIN);
            part(&mut m, r, f - 0.2, s - 0.5, 0.5, 0.9, [44, 46, 48], mat::PLAIN);
        }
        _ => {
            part(&mut m, r, f, s, 0.35, h, white, body);
            part(&mut m, r + 0.5, f + 0.02, s + 0.02, 1.3, 2.4, glass, mat::PLAIN);
        }
    }
    let wheel = if kind < 2 { 0.33 } else { 0.48 };
    for x in [r + l * 0.18, f - l * 0.18] {
        for z in [-s + 0.08, s - 0.08] {
            // Eight-sided wheel standing across the car.
            for i in 0..8 {
                let a = |k: i32| k as f32 * std::f32::consts::FRAC_PI_4;
                let rim = |k: i32, side: f32| {
                    vec3(x + a(k).cos() * wheel, wheel + a(k).sin() * wheel, z + side * 0.11)
                };
                let n = vec3((a(i) + 0.39).cos(), (a(i) + 0.39).sin(), 0.0);
                m.quad([rim(i, -1.0), rim(i + 1, -1.0), rim(i + 1, 1.0), rim(i, 1.0)],
                    n, [26, 26, 28], mat::PLAIN);
                let out = z.signum();
                m.tri([vec3(x, wheel, z + out * 0.11), rim(i, out), rim(i + 1, out)],
                    vec3(0.0, 0.0, out), [70, 72, 76], mat::PLAIN);
            }
        }
    }
    let lamp = if kind < 2 { 0.66 } else { 0.95 };
    for z in [-s + 0.28, s - 0.28] {
        for (x, n, c, k) in [
            (f + 0.015, Vec3::X, [250, 246, 226], mat::PLAIN),
            (r - 0.015, Vec3::NEG_X, [210, 24, 20], mat::BRAKE),
        ] {
            let at = |dz: f32, dy: f32| vec3(x, lamp + dy, z + dz);
            m.quad([at(-0.2, -0.08), at(0.2, -0.08), at(0.2, 0.08), at(-0.2, 0.08)], n, c, k);
        }
    }
    m
}

/// Tree model of size 1 at the origin, in full or as a few triangles for the distance.
pub fn tree_model(conifer: bool, simple: bool) -> Mesh {
    let mut m = Mesh::default();
    if !simple {
        tree(&mut m, Vec3::ZERO, 1.0, conifer, 0.5);
    } else if conifer {
        m.cone(Vec3::Y * 0.9, 2.1, 0.0, 8.6, 4, [255; 3], mat::LEAVES);
    } else {
        // Two stacked pyramids read as a round crown from afar.
        m.cone(Vec3::Y * 4.4, 2.5, 0.0, 3.1, 4, [255; 3], mat::LEAVES);
        m.cone(Vec3::Y * 1.9, 0.5, 2.5, 2.5, 4, [255; 3], mat::LEAVES);
    }
    m
}

/// Raised pavement between a kerb line and its outer edge.
fn pavement(m: &mut Mesh, kerb: &[Vec3], outer: &[Vec3]) {
    let up = Vec3::Y * KERB_HEIGHT;
    let mut s = 0.0;
    for i in 0..kerb.len() - 1 {
        let (a, b, c, d) = (kerb[i], kerb[i + 1], outer[i + 1], outer[i]);
        let out = (d + c - a - b).normalize_or_zero();
        let w = (a.distance(d), b.distance(c));
        let l = a.distance(b);
        m.quad_uv(
            [a + up, b + up, c + up, d + up],
            Vec3::Y,
            WALK,
            mat::PAVING,
            [vec2(0.0, s), vec2(0.0, s + l), vec2(w.1, s + l), vec2(w.0, s)],
        );
        m.quad([a, b, b + up, a + up], -out, KERB, mat::PLAIN);
        let down = Vec3::Y * 1.2;
        m.quad([d + up, c + up, c - down, d - down], out, CONCRETE, mat::PLAIN);
        s += l;
    }
}

/// Gravel shoulder falling away from a rural road.
fn shoulder(m: &mut Mesh, edge: &[Vec3], outer: &[Vec3]) {
    let drop = Vec3::Y * 0.25;
    for i in 0..edge.len() - 1 {
        let (a, b, c, d) = (edge[i], edge[i + 1], outer[i + 1] - drop, outer[i] - drop);
        let out = (d + c - a - b).normalize_or_zero();
        m.quad([a, b, c, d], Vec3::Y, GRAVEL, mat::PLAIN);
        let down = Vec3::Y;
        m.quad([d, c, c - down, d - down], vec3(out.x, 0.3, out.z), GRAVEL, mat::PLAIN);
    }
}

fn road(net: &RoadNetwork, e: usize, solid: &mut Layer, detail: &mut Layer) {
    let edge = &net.edges[e];
    let pts = net.open_road(e);
    let last = pts.len() - 1;
    let find = |node: usize, at_start: bool| {
        net.nodes[node].arms.iter().find(|a| a.edge == e && a.at_start == at_start).unwrap()
    };
    let (a0, a1) = (find(edge.from, true), find(edge.to, false));
    let (d0, d1) = (a0.dir, -a1.dir);
    let crossed = (
        net.has_crossing(&net.nodes[edge.from], a0),
        net.has_crossing(&net.nodes[edge.to], a1),
    );
    let sides: Vec<Vec2> = (0..=last)
        .map(|i| match i {
            0 => right(d0),
            _ if i == last => right(d1),
            _ => right(flat(pts[i + 1] - pts[i - 1]).normalize_or_zero()),
        })
        .collect();
    let line = |x: f32| -> Vec<Vec3> {
        pts.iter().zip(&sides).map(|(p, r)| *p + lift(*r * x, 0.0)).collect()
    };
    let w = edge.class.half_width();
    let walk = edge.class.sidewalk();
    let (l, r) = (line(-w), line(w));
    let material = mat::ROAD + edge.class as u8;
    let mut s = edge.trim_from;
    for i in 0..last {
        let m = solid.at(flat(pts[i]));
        let step = flat(pts[i]).distance(flat(pts[i + 1]));
        // Leave lane markings off the zebra crossings.
        let mut cuts = vec![(0.0, 1.0, material)];
        if i == 0 && crossed.0 {
            let t = (4.4 / step).min(0.95);
            cuts = vec![(0.0, t, mat::ASPHALT), (t, 1.0, material)];
        } else if i + 1 == last && crossed.1 {
            let t = 1.0 - (4.4 / step).min(0.95);
            cuts = vec![(0.0, t, material), (t, 1.0, mat::ASPHALT)];
        }
        for (t0, t1, material) in cuts {
            let (s0, s1) = (s + step * t0, s + step * t1);
            let on = |line: &[Vec3], t: f32| line[i].lerp(line[i + 1], t);
            m.quad_uv(
                [on(&l, t0), on(&l, t1), on(&r, t1), on(&r, t0)],
                Vec3::Y,
                TAR,
                material,
                [vec2(-w, s0), vec2(-w, s1), vec2(w, s1), vec2(w, s0)],
            );
        }
        s += step;
    }
    for side in [-1.0, 1.0] {
        let (kerb, outer) = (line(side * w), line(side * (w + walk.max(1.2))));
        for i in 0..last {
            let m = solid.at(flat(pts[i]));
            if walk > 0.0 {
                pavement(m, &kerb[i..i + 2], &outer[i..i + 2]);
            } else {
                shoulder(m, &kerb[i..i + 2], &outer[i..i + 2]);
            }
        }
    }
    if walk <= 0.0 {
        return;
    }
    // Street lights on alternating sides.
    let path = Path3::new(&edge.points);
    let (mut s, end) = (edge.trim_from + 9.0, path.len() - edge.trim_to - 6.0);
    let mut side = if e % 2 == 0 { 1.0 } else { -1.0 };
    let tall = if edge.class == RoadClass::Avenue { 8.5 } else { 6.0 };
    while s < end {
        let (p, d) = path.at(s);
        let out = right(d) * side;
        let foot = p + lift(out * (w + 0.5), KERB_HEIGHT);
        let m = detail.at(flat(p));
        m.post(foot, 0.07, tall, METAL);
        let arm = Obb { center: flat(foot) - out * 0.9, half: vec2(1.0, 0.12), u: out };
        m.boxed(&arm, foot.y + tall - 0.1, foot.y + tall + 0.05, METAL);
        s += 30.0;
        side = -side;
    }
}

/// Rectangle painted on a road: `s` is metres along it, `x` metres to the right of centre.
fn paint(m: &mut Mesh, path: &Path3, s: (f32, f32), x: (f32, f32)) {
    let at = |s: f32, x: f32| {
        let (p, d) = path.at(s);
        p + lift(right(d) * x, 0.025)
    };
    m.quad(
        [at(s.0, x.0), at(s.1, x.0), at(s.1, x.1), at(s.0, x.1)],
        Vec3::Y,
        PAINT,
        mat::PLAIN,
    );
}

fn junction(
    net: &RoadNetwork,
    n: &Node,
    solid: &mut Layer,
    decal: &mut Layer,
    detail: &mut Layer,
) {
    if n.is_border() {
        return;
    }
    let c = flat(n.pos);
    let y = n.pos.y;
    let k = n.arms.len();
    let m = solid.at(c);
    let mut ring: Vec<Vec2> = Vec::new();
    for i in 0..k {
        let line = corner_outline(net, n, i);
        let (a, b) = (&n.arms[i], &n.arms[(i + 1) % k]);
        let (wa, wb) = (net.arm_class(a).sidewalk(), net.arm_class(b).sidewalk());
        let total = (line.len() - 1) as f32;
        let edge: Vec<Vec3> = line.iter().map(|(p, _)| lift(*p, y)).collect();
        let offset = |from: f32, to: f32| -> Vec<Vec3> {
            line.iter()
                .enumerate()
                .map(|(j, (p, d))| lift(*p + *d * lerp(from, to, j as f32 / total), y))
                .collect()
        };
        if wa + wb > 0.0 {
            pavement(m, &edge, &offset(wa, wb));
        } else {
            shoulder(m, &edge, &offset(1.2, 1.2));
        }
        ring.extend(line.iter().map(|(p, _)| *p));
    }
    // The outline surrounds the centre, so a fan covers the junction.
    let hub = m.vertex(n.pos, Vec3::Y, TAR, mat::ASPHALT, c);
    let first = m.vertices.len() as u32;
    for p in &ring {
        m.vertex(lift(*p, y), Vec3::Y, TAR, mat::ASPHALT, *p);
    }
    let count = ring.len() as u32;
    for i in 0..count {
        m.indices.extend([hub, first + i, first + (i + 1) % count]);
    }

    if let Control::Roundabout { inner_radius: r, .. } = n.control {
        m.cone(n.pos, r, r, 0.2, 40, KERB, mat::PLAIN);
        m.cone(n.pos + Vec3::Y * 0.2, r - 0.4, r * 0.5, 0.5, 40, [96, 138, 66], mat::PLAIN);
        let in_town = n.settlement.is_some();
        let d = detail.at(c);
        if in_town && r > 9.0 {
            m.cone(n.pos, 3.2, 3.0, 1.5, 16, KERB, mat::PLAIN);
            m.cone(n.pos + Vec3::Y * 1.5, 0.8, 0.5, 7.0, 10, CONCRETE, mat::PLAIN);
            m.cone(n.pos + Vec3::Y * 8.5, 1.1, 0.0, 1.8, 10, [176, 148, 74], mat::PLAIN);
        }
        for j in 0..6 {
            let a = j as f32 * 1.047 + y;
            let p = c + Vec2::from_angle(a) * r * 0.66;
            tree(d, lift(p, y + 0.4), 0.45, false, j as f32 / 6.0);
        }
    }
    for arm in &n.arms {
        furnish_arm(net, n, arm, decal, detail);
    }
}

fn furnish_arm(net: &RoadNetwork, n: &Node, arm: &Arm, decal: &mut Layer, detail: &mut Layer) {
    if n.arms.len() < 3 {
        return;
    }
    let edge = &net.edges[arm.edge];
    let class = edge.class;
    let w = class.half_width();
    let path = Path3::new(&edge.points);
    // Distance from the mouth, outward, as a distance along the road.
    let along = |d: f32| if arm.at_start { arm.trim + d } else { path.len() - arm.trim - d };
    let m = decal.at(flat(arm.mouth));
    if net.has_crossing(n, arm) {
        let (a, b) = (along(0.8), along(3.8));
        let mut x = -w + 0.4;
        while x < w - 0.5 {
            paint(m, &path, (a, b), (x, x + 0.5));
            x += 1.0;
        }
    }
    let major = matches!(&n.control, Control::Priority { major, .. } if major.contains(&arm.edge));
    // Arriving traffic is right of centre when heading to this junction.
    let side = if arm.at_start { -1.0 } else { 1.0 };
    let solid_line = !matches!(
        n.control,
        Control::Roundabout { .. } | Control::Priority { stop: false, .. }
    );
    if !major {
        let d = net.stop_line(n, arm);
        let (a, b) = (class.median() * 0.5 + 0.1, w - 0.3);
        if solid_line {
            paint(m, &path, (along(d), along(d + 0.45)), (side * a, side * b));
        } else {
            let mut x = a;
            while x < b {
                paint(m, &path, (along(d), along(d + 0.4)), (side * x, side * (x + 0.5).min(b)));
                x += 0.9;
            }
        }
    }

    let out = -right(arm.dir);
    let verge = if class.sidewalk() > 0.0 { w + 0.6 } else { w + 1.6 };
    let (p, d) = path.at(along(5.2));
    let d = if arm.at_start { d } else { -d };
    let foot = p + lift(-right(d) * verge, 0.1);
    let g = detail.at(flat(foot));
    match &n.control {
        Control::Signals { offset, phases } => {
            let phase = phases.iter().find(|p| p.edges.contains(&arm.edge)).unwrap();
            let start = (phase.start - offset).rem_euclid(SIGNAL_CYCLE);
            g.post(foot, 0.09, 5.6, METAL);
            let mut heads = vec![(foot - lift(out * 0.1, 0.0), 2.5)];
            if class >= RoadClass::Avenue {
                // Mast arm holding a second head over the road.
                let reach = class.lane_width() * 1.5;
                let mast = Obb {
                    center: flat(foot) - out * reach * 0.5,
                    half: vec2(reach * 0.5, 0.07),
                    u: out,
                };
                g.boxed(&mast, foot.y + 5.5, foot.y + 5.65, METAL);
                heads.push((foot - lift(out * reach, 0.0), 4.9));
            }
            for (at, up) in heads {
                signal_head(g, at + Vec3::Y * up, d, start, phase.green, phase.yellow);
            }
        }
        Control::AllWayStop | Control::Priority { .. } if !major => {
            let stop = !matches!(n.control, Control::Priority { stop: false, .. });
            g.post(foot, 0.04, 2.3, METAL);
            sign(g, foot + Vec3::Y * 2.5 + lift(d * 0.06, 0.0), d, stop);
        }
        Control::Roundabout { .. } => {
            g.post(foot, 0.04, 2.3, METAL);
            sign(g, foot + Vec3::Y * 2.5 + lift(d * 0.06, 0.0), d, false);
        }
        _ => {}
    }
}

fn signal_head(m: &mut Mesh, p: Vec3, facing: Vec2, start: f32, green: f32, yellow: f32) {
    let o = Obb { center: flat(p), half: vec2(0.19, 0.16), u: right(facing) };
    m.boxed(&o, p.y - 0.05, p.y + 1.15, [34, 36, 38]);
    let side = lift(right(facing), 0.0);
    let front = p + lift(facing * 0.18, 0.0);
    let red = (start + green + yellow, SIGNAL_CYCLE - green - yellow);
    for (y, color, (on, time)) in [
        (0.95, [255, 48, 36], red),
        (0.55, [255, 186, 40], (start + green, yellow)),
        (0.15, [60, 240, 120], (start, green)),
    ] {
        let c = front + Vec3::Y * y;
        let (s, u) = (side * 0.13, Vec3::Y * 0.14);
        m.quad_uv(
            [c - s - u, c + s - u, c + s + u, c - s + u],
            lift(facing, 0.0),
            color,
            mat::LAMP,
            [vec2(on % SIGNAL_CYCLE, time); 4],
        );
    }
}

fn sign(m: &mut Mesh, c: Vec3, facing: Vec2, stop: bool) {
    let side = lift(right(facing), 0.0);
    let face = lift(facing, 0.0);
    let (sides, turn) = if stop { (8, 0.3927) } else { (3, -std::f32::consts::FRAC_PI_2) };
    for (r, color, push) in [(0.42, [196, 32, 34], 0.0), (0.27, [240, 240, 236], 0.015)] {
        if stop && push > 0.0 {
            let b = side * 0.26;
            let h = Vec3::Y * 0.06;
            let c = c + face * push;
            m.quad([c - b - h, c + b - h, c + b + h, c - b + h], face, color, mat::PLAIN);
            continue;
        }
        let at = |i: i32| {
            let a = turn + i as f32 * std::f32::consts::TAU / sides as f32;
            c + (side * a.cos() + Vec3::Y * a.sin()) * r + face * push
        };
        for i in 0..sides {
            m.tri([c + face * push, at(i), at(i + 1)], face, color, mat::PLAIN);
        }
    }
}

fn car_park(
    net: &RoadNetwork,
    p: &crate::lots::ParkingLot,
    solid: &mut Layer,
    decal: &mut Layer,
) {
    let o = p.pad.rect;
    let h = |q: Vec2| lift(q, p.pad.height(q));
    let m = solid.at(o.center);
    let k = o.corners();
    m.quad_uv(k.map(h), Vec3::Y, [74, 75, 78], mat::ASPHALT, k);
    for i in 0..4 {
        let (a, b) = (k[i], k[(i + 1) % 4]);
        let n = lift(-right((b - a).normalize()), 0.0);
        let down = Vec3::Y * 1.6;
        m.quad([h(a), h(b), h(b) - down, h(a) - down], n, CONCRETE, mat::PLAIN);
    }
    // Ramp over the pavement, following the kerb so it also fits curved roads.
    let class = net.edges[p.edge].class;
    let path = Path3::new(&net.edges[p.edge].points);
    let dir = path.at(p.edge_distance).1;
    let side = right(dir).dot(o.v()).signum();
    let (w, walk) = (class.half_width(), class.sidewalk());
    let row = |x: f32| -> [Vec3; 4] {
        let (c, d) = path.at(p.edge_distance + x * side);
        let out = lift(right(d) * side, 0.0);
        let up = Vec3::Y * (KERB_HEIGHT + 0.03);
        [
            h(o.at(x, -o.half.y + 0.3)) + Vec3::Y * 0.03,
            c + out * (w + walk) + up,
            c + out * (w + 0.1) + up,
            c + out * (w - 0.7) + Vec3::Y * 0.03,
        ]
    };
    let ramp = decal.at(o.center);
    for i in 0..4 {
        let (a, b) = (row(-3.4 + i as f32 * 1.7), row(-1.7 + i as f32 * 1.7));
        for k in 0..3 {
            let q = [a[k], b[k], b[k + 1], a[k + 1]];
            ramp.quad_uv(q, Vec3::Y, [84, 85, 88], mat::ASPHALT, [Vec2::ZERO; 4]);
        }
    }
    let d = decal.at(o.center);
    let mut line = |a: Vec2, b: Vec2| {
        let s = right((b - a).normalize()) * 0.06;
        let up = Vec3::Y * 0.02;
        d.quad([h(a - s) + up, h(b - s) + up, h(b + s) + up, h(a + s) + up],
            Vec3::Y, PAINT, mat::PLAIN);
    };
    for s in &p.stalls {
        let (c, along) = (flat(s.pos), s.heading);
        let v = o.v() * 1.3;
        line(c - along * 2.4 + v, c + along * 2.4 + v);
        if o.local(c).y < -o.half.y + 9.0 {
            line(c - along * 2.4 - v, c + along * 2.4 - v);
        }
    }
}

fn paths(world: &World, decal: &mut Layer, detail: &mut Layer) {
    let t = &world.terrain;
    for p in &world.paths {
        let color = match p.kind {
            PathKind::Park => [196, 178, 144],
            PathKind::Walk => [178, 174, 166],
            PathKind::Driveway => [140, 138, 134],
            PathKind::Trail => [146, 122, 88],
        };
        let plan = crate::geom::Path2::new(p.points.iter().map(|p| flat(*p)).collect());
        if plan.is_empty() {
            continue;
        }
        // Short steps so the ribbon hugs the ground.
        let n = (plan.len() / 1.5).ceil() as usize;
        let row = |i: usize| {
            let (c, d) = plan.at(plan.len() * i as f32 / n as f32);
            [-0.5, 0.0, 0.5].map(|x| {
                let q = c + right(d) * x * p.width;
                lift(q, t.height(q) + 0.07)
            })
        };
        let mut a = row(0);
        for i in 1..=n {
            let b = row(i);
            let m = decal.at(flat(a[1]));
            m.quad([a[0], b[0], b[1], a[1]], Vec3::Y, color, mat::PLAIN);
            m.quad([a[1], b[1], b[2], a[2]], Vec3::Y, color, mat::PLAIN);
            a = b;
        }
    }
    for k in &world.parks {
        let m = decal.at(k.center);
        let at = |r: f32, i: u32| {
            let q = k.center + Vec2::from_angle(i as f32 * std::f32::consts::TAU / 24.0) * r;
            lift(q, t.height(q) + 0.08)
        };
        for ring in 0..4 {
            let (r0, r1) = (ring as f32 * 1.6, ring as f32 * 1.6 + 1.6);
            for i in 0..24 {
                m.quad([at(r0, i), at(r0, i + 1), at(r1, i + 1), at(r1, i)],
                    Vec3::Y, [200, 186, 158], mat::PLAIN);
            }
        }
        let d = detail.at(k.center);
        let c = lift(k.center, t.height(k.center) - 0.4);
        d.cone(c, 2.4, 2.3, 1.1, 18, CONCRETE, mat::PLAIN);
        d.cone(c + Vec3::Y * 1.1, 1.9, 1.9, 0.05, 18, [70, 130, 160], mat::WATER);
        d.cone(c + Vec3::Y, 0.35, 0.2, 1.8, 8, CONCRETE, mat::PLAIN);
        for i in 0..5 {
            let u = Vec2::from_angle(i as f32 * 1.2566 + 0.6);
            let o = Obb { center: k.center + u * 5.4, half: vec2(0.9, 0.22), u: right(u) };
            let y = t.height(o.center);
            d.boxed(&o, y, y + 0.5, [124, 88, 56]);
        }
    }
}

fn crown(conifer: bool, tint: f32) -> Rgb {
    let c: Rgb = match (conifer, tint > 0.9) {
        (true, _) => [46, 84, 52],
        (_, true) => [142, 138, 58],
        _ => [78, 118, 52],
    };
    c.map(|v| (v as f32 * (0.82 + tint * 0.36)).min(255.0) as u8)
}

fn tree(m: &mut Mesh, p: Vec3, scale: f32, conifer: bool, tint: f32) {
    let color = crown(conifer, tint);
    if conifer {
        let h = 9.5 * scale;
        m.cone(p, 0.22 * scale, 0.15 * scale, h * 0.25, 5, [92, 70, 50], mat::PLAIN);
        for (y, r, l) in [(0.14, 2.3, 0.5), (0.42, 1.65, 0.58)] {
            let at = p + Vec3::Y * h * y;
            m.cone(at, r * scale, 0.0, h * l, 7, color, mat::LEAVES);
        }
    } else {
        let h = 3.2 * scale;
        m.cone(p, 0.26 * scale, 0.18 * scale, h, 5, [98, 76, 56], mat::PLAIN);
        let r = vec3(2.5, 2.7, 2.5) * scale;
        m.blob(p + Vec3::Y * (h + r.y * 0.62), r, color);
    }
}

fn building(b: &Building, m: &mut Mesh) {
    let o = b.footprint;
    let y = b.floor;
    let roll = |k: u32| cell_hash(b.style, k as i32, 17);
    let pick = |k: u32, list: &[Rgb]| list[(roll(k) * list.len() as f32) as usize % list.len()];
    const ROOFS: [Rgb; 5] =
        [[148, 74, 56], [122, 66, 54], [92, 88, 90], [112, 96, 84], [158, 92, 64]];
    const HOUSES: [Rgb; 7] = [
        [226, 216, 196], [210, 190, 160], [196, 120, 92], [232, 230, 222],
        [186, 196, 194], [214, 178, 130], [168, 96, 78],
    ];
    const BLOCKS: [Rgb; 6] = [
        [188, 160, 132], [170, 108, 86], [200, 192, 178], [150, 152, 156],
        [214, 200, 172], [132, 92, 78],
    ];
    const GLASS: [Rgb; 5] =
        [[96, 124, 146], [78, 100, 122], [120, 140, 148], [86, 112, 112], [64, 78, 98]];
    let roof_grey: Rgb = pick(9, &[[126, 124, 120], [108, 108, 110], [146, 142, 134]]);

    m.walls(&o.grown(0.1), b.base, y, CONCRETE, mat::PLAIN, 3.0, 3.0);
    if b.floor > b.base {
        m.top(&o.grown(0.1), y, CONCRETE, mat::PLAIN);
    }
    let top = y + b.height;
    // Flat roof with a parapet and rooftop plant.
    let flat_roof = |m: &mut Mesh, o: &Obb, top: f32, wall: Rgb| {
        m.walls(o, top, top + 0.9, wall, mat::PLAIN, 3.0, 3.0);
        let inner = o.grown(-0.35);
        m.walls(&inner, top, top + 0.9, wall, mat::PLAIN, 3.0, 3.0);
        let (c, d) = (o.corners(), inner.corners());
        for i in 0..4 {
            let j = (i + 1) % 4;
            let rim = [c[i], c[j], d[j], d[i]].map(|p| lift(p, top + 0.9));
            m.quad(rim, Vec3::Y, wall, mat::PLAIN);
        }
        m.top(&inner, top + 0.1, roof_grey, mat::PLAIN);
        for k in 0..2 {
            let r = |j: u32| roll(20 + k * 4 + j) - 0.5;
            let size = vec2(1.4 + roll(30 + k) * 1.6, 1.2 + roll(32 + k));
            let unit = Obb {
                center: o.at(r(0) * o.half.x * 1.1, r(1) * o.half.y * 1.1),
                half: size,
                u: o.u,
            };
            m.boxed(&unit, top, top + 1.6 + roll(34 + k) * 1.4, [156, 158, 160]);
        }
    };
    match b.kind {
        BuildingKind::Tower => {
            let glass = pick(1, &GLASS);
            let masonry = roll(2) < 0.4;
            let (wall, material) =
                if masonry { (pick(3, &BLOCKS), mat::HOMES) } else { (glass, mat::GLASS) };
            m.walls(&o, y, y + 5.0, [120, 118, 116], mat::SHOPFRONT, 4.0, 5.0);
            // Podium, shaft and, on tall ones, a set-back crown.
            let podium = (y + 5.0 + 3.5 * (roll(4) * 3.0).floor()).min(top - 4.0);
            m.walls(&o, y + 5.0, podium, wall, material, 3.2, 3.5);
            m.top(&o, podium, roof_grey, mat::PLAIN);
            let shaft = o.grown(-(1.2 + roll(5) * 1.8));
            let tall = b.height > 42.0;
            let split = if tall { lerp(podium, top, 0.72) } else { top };
            m.walls(&shaft, podium, split, wall, material, 3.2, 3.5);
            if tall {
                m.top(&shaft, split, roof_grey, mat::PLAIN);
                let crown = shaft.grown(-2.2);
                m.walls(&crown, split, top, wall, material, 3.2, 3.5);
                flat_roof(m, &crown, top, wall);
                if roll(6) < 0.4 {
                    m.cone(lift(o.center, top), 0.35, 0.05, 14.0, 6, METAL, mat::PLAIN);
                }
            } else {
                flat_roof(m, &shaft, top, wall);
            }
        }
        BuildingKind::Office => {
            let wall = pick(1, &GLASS);
            m.walls(&o, y, y + 3.8, [132, 130, 126], mat::SHOPFRONT, 4.0, 3.8);
            m.walls(&o, y + 3.8, top, wall, mat::GLASS, 2.6, 3.2);
            flat_roof(m, &o, top, wall);
        }
        BuildingKind::Apartments => {
            let wall = pick(1, &BLOCKS);
            m.walls(&o, y, top, wall, mat::HOMES, 3.1, 3.2);
            if roll(2) < 0.35 && b.height < 14.0 {
                m.gable(&o, top, o.half.y * 0.6, 0.4, pick(3, &ROOFS), wall);
            } else {
                flat_roof(m, &o, top, wall);
            }
        }
        BuildingKind::Shop => {
            let wall = pick(1, &BLOCKS);
            m.walls(&o, y, y + 3.4, wall, mat::SHOPFRONT, 3.6, 3.4);
            m.walls(&o, y + 3.4, top, wall, mat::HOMES, 2.9, 3.0);
            m.gable(&o, top, o.half.y * 0.65, 0.35, pick(3, &ROOFS), wall);
            // Awning over the pavement side.
            let colors = [[176, 58, 50], [54, 104, 84], [58, 84, 130], [196, 148, 60]];
            let c = pick(4, &colors);
            let w = o.half.x * 0.8;
            m.quad(
                [
                    lift(o.at(-w, -o.half.y), y + 3.3),
                    lift(o.at(w, -o.half.y), y + 3.3),
                    lift(o.at(w, -o.half.y - 1.0), y + 2.7),
                    lift(o.at(-w, -o.half.y - 1.0), y + 2.7),
                ],
                Vec3::Y,
                c,
                mat::PLAIN,
            );
        }
        BuildingKind::House => {
            let (wall, roof) = (pick(1, &HOUSES), pick(2, &ROOFS));
            m.walls(&o, y, top, wall, mat::HOMES, 3.0, 2.8);
            let rise = o.half.y * lerp(0.7, 0.95, roll(3));
            m.gable(&o, top, rise, 0.5, roof, wall);
            let stack = Obb {
                center: o.at(o.half.x * 0.6, o.half.y * 0.25),
                half: Vec2::splat(0.4),
                u: o.u,
            };
            m.boxed(&stack, top, top + rise + 0.7, [140, 84, 70]);
            let door = Obb {
                center: o.at(-o.half.x * 0.3, -o.half.y - 0.5),
                half: vec2(1.0, 0.6),
                u: o.u,
            };
            m.boxed(&door, b.base, y + 0.05, CONCRETE);
            m.quad(
                [-0.5, 0.5, 0.5, -0.5].map(|x| x - o.half.x * 0.3).into_iter()
                    .zip([0.05, 0.05, 2.1, 2.1])
                    .map(|(x, h)| lift(o.at(x, -o.half.y - 0.04), y + h))
                    .collect::<Vec<_>>()
                    .try_into()
                    .unwrap(),
                lift(-o.v(), 0.0),
                pick(5, &[[96, 52, 40], [46, 72, 92], [60, 84, 60], [70, 60, 56]]),
                mat::PLAIN,
            );
        }
        BuildingKind::Church => {
            let stone = pick(1, &[[186, 178, 160], [200, 196, 186], [168, 152, 130]]);
            let slate = [84, 88, 96];
            // Nave runs back from the road, so its ridge follows local y.
            let nave = Obb {
                center: o.at(0.0, 2.5),
                half: vec2(o.half.y - 2.5, o.half.x - 1.0),
                u: o.v(),
            };
            m.walls(&nave, y, top, stone, mat::HOMES, 4.2, 8.0);
            m.gable(&nave, top, 5.5, 0.4, slate, stone);
            let tower = Obb { center: o.at(0.0, -o.half.y + 3.0), half: Vec2::splat(2.8), u: o.u };
            m.boxed(&tower, y, y + 17.0, stone);
            let base = lift(tower.center, y + 17.0);
            let tip = base + Vec3::Y * 11.0;
            let c = tower.grown(0.3).corners();
            for i in 0..4 {
                let (a, b) = (lift(c[i], base.y), lift(c[(i + 1) % 4], base.y));
                let mut n = (b - a).cross(tip - a).normalize();
                if n.y < 0.0 {
                    n = -n;
                }
                m.tri([a, b, tip], n, slate, mat::PLAIN);
            }
        }
        BuildingKind::Supermarket => {
            let brand = pick(1, &[[178, 48, 44], [38, 110, 72], [42, 82, 148], [206, 128, 36]]);
            m.walls(&o, y, top - 1.8, [206, 202, 194], mat::PLAIN, 5.0, 5.0);
            m.walls(&o.grown(0.15), top - 1.8, top, brand, mat::PLAIN, 5.0, 5.0);
            flat_roof(m, &o, top, [206, 202, 194]);
            let w = o.half.x * 0.5;
            m.quad_uv(
                [
                    lift(o.at(-w, -o.half.y - 0.05), y),
                    lift(o.at(w, -o.half.y - 0.05), y),
                    lift(o.at(w, -o.half.y - 0.05), y + 3.6),
                    lift(o.at(-w, -o.half.y - 0.05), y + 3.6),
                ],
                lift(-o.v(), 0.0),
                [150, 150, 148],
                mat::SHOPFRONT,
                [vec2(0.0, 0.0), vec2(6.0, 0.0), vec2(6.0, 1.0), vec2(0.0, 1.0)],
            );
        }
        BuildingKind::Warehouse => {
            let wall = pick(1, &[[164, 172, 176], [142, 154, 166], [186, 182, 172], [120, 136, 128]]);
            m.walls(&o, y, top, wall, mat::PLAIN, 5.0, 5.0);
            m.gable(&o, top, o.half.y * 0.16, 0.2, [150, 154, 156], wall);
            // Loading doors.
            let n = (o.half.x / 5.0) as i32;
            for i in 0..n {
                let x = (i as f32 - (n - 1) as f32 * 0.5) * 8.0;
                let z = -o.half.y - 0.05;
                m.quad(
                    [(-2.0, 0.0), (2.0, 0.0), (2.0, 4.2), (-2.0, 4.2)]
                        .map(|(dx, h)| lift(o.at(x + dx, z), y + h)),
                    lift(-o.v(), 0.0),
                    [92, 98, 104],
                    mat::PLAIN,
                );
            }
        }
        BuildingKind::Barn => {
            let wall = pick(1, &[[142, 56, 44], [128, 92, 62], [120, 112, 100]]);
            let long = Obb { center: o.center, half: vec2(o.half.y, o.half.x), u: o.v() };
            m.walls(&long, y, top, wall, mat::PLAIN, 5.0, 5.0);
            m.gable(&long, top, o.half.x * 0.7, 0.5, [104, 100, 98], wall);
            let z = -o.half.y - 0.05;
            m.quad(
                [(-2.2, 0.0), (2.2, 0.0), (2.2, 4.0), (-2.2, 4.0)]
                    .map(|(x, h)| lift(o.at(x, z), y + h)),
                lift(-o.v(), 0.0),
                [226, 218, 204],
                mat::PLAIN,
            );
        }
    }
}

/// A square patch of terrain. All patches with the same number of cells share their index
/// buffers ([`patch_indices`]), which come in coarser versions for distant ones.
pub struct Patch {
    pub lo: Vec3,
    pub hi: Vec3,
    /// `(N+1)^2` grid vertices, then `4(N+1)` for the skirts that hide gaps at the edges.
    pub vertices: Vec<Vertex>,
    /// Has roads, which need the ground at full detail to lie on it properly.
    pub busy: bool,
    /// Simplified roads, on patches of the distant globe that are small enough to show them.
    pub roads: Mesh,
}

/// Cells along the side of a patch inside a detailed tile.
pub const TILE_PATCH: usize = 128;
/// Cells along the side of a patch of the distant globe.
pub const GLOBE_PATCH: usize = 64;

/// Triangles of a patch with `n` cells per side, using every `step`-th vertex.
pub fn patch_indices(n: usize, step: usize) -> Vec<u32> {
    let w = n as u32 + 1;
    let mut out = Vec::new();
    for j in (0..n as u32).step_by(step) {
        for i in (0..n as u32).step_by(step) {
            let s = step as u32;
            let a = j * w + i;
            let (b, c, d) = (a + s, a + s * w, a + s * w + s);
            // Same diagonal as `Terrain::height`.
            out.extend([a, d, b, a, c, d]);
        }
    }
    for side in 0..4u32 {
        let edge = |k: u32| match side {
            0 => k,
            1 => (w - 1) * w + k,
            2 => k * w,
            _ => k * w + w - 1,
        };
        for k in (0..n as u32).step_by(step) {
            let s = step as u32;
            let low = |k: u32| w * w + side * w + k;
            out.extend([edge(k), edge(k + s), low(k + s), edge(k), low(k + s), low(k)]);
        }
    }
    out
}

/// Adds skirts and bounds to the vertices of a square patch.
fn finish_patch(mut vertices: Vec<Vertex>, n: usize, skirt: f32, busy: bool) -> Patch {
    let w = n + 1;
    for side in 0..4 {
        for k in 0..w {
            let mut v = vertices[match side {
                0 => k,
                1 => (w - 1) * w + k,
                2 => k * w,
                _ => k * w + w - 1,
            }];
            v.pos[1] -= skirt;
            vertices.push(v);
        }
    }
    let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
    for v in &vertices {
        lo = lo.min(v.pos.into());
        hi = hi.max(v.pos.into());
    }
    Patch { lo, hi, vertices, busy, roads: Mesh::default() }
}

/// The sea is drawn as part of the ground: the surface is never lower than sea level, and
/// `uv.x` carries the true height so the shader can tell water from land.
fn ground_vertex(pos: Vec3, normal: Vec3, color: Vec3, height: f32) -> Vertex {
    let c = (color * 255.0).clamp(Vec3::ZERO, Vec3::splat(255.0));
    Vertex {
        pos: pos.to_array(),
        normal: pack(normal),
        color: [c.x as u8, c.y as u8, c.z as u8, mat::TERRAIN],
        uv: [height, 0.0],
    }
}

/// Ground of a detailed tile, coloured by land use.
fn ground(world: &World) -> Vec<Patch> {
    let t = &world.terrain;
    let n = t.n;
    let blank = Vertex { pos: [0.0; 3], normal: [0; 4], color: [0; 4], uv: [0.0; 2] };
    let mut verts = vec![blank; n * n];
    par_rows(&mut verts, n, |j, row| {
        for (i, v) in row.iter_mut().enumerate() {
            let p = t.pos(i, j);
            let h = t.h[j * n + i];
            let normal = t.normal(i, j);
            let c = ground_color(world, p, vec2(i as f32, j as f32), h, normal.y, t.road_dist[j * n + i]);
            let pos = world.frame.bend(lift(p, h.max(0.0)));
            *v = ground_vertex(pos, world.frame.bend_dir(p, normal), c, h);
        }
    });
    let mut out = Vec::new();
    for cj in (t.apron..n - 1 - t.apron).step_by(TILE_PATCH) {
        for ci in (t.apron..n - 1 - t.apron).step_by(TILE_PATCH) {
            let mut v = Vec::with_capacity((TILE_PATCH + 1) * (TILE_PATCH + 5));
            let mut busy = false;
            for j in cj..=cj + TILE_PATCH {
                let k = j * n + ci;
                v.extend_from_slice(&verts[k..=k + TILE_PATCH]);
                busy |= t.road_dist[k..=k + TILE_PATCH].iter().any(|d| *d < 6.0);
            }
            out.push(finish_patch(v, TILE_PATCH, 8.0, busy));
        }
    }
    out
}

/// A patch of the globe seen from far away: square `(i, j)` of a face cut into `2^level`.
pub fn globe_patch(planet: &Planet, face: usize, level: u32, i: u32, j: u32) -> Patch {
    const N: usize = GLOBE_PATCH;
    let frame = planet.frame(face, level, i, j);
    let side = (1u64 << level) as f64;
    let at = |k: u32, s: usize| (k as f64 + (s as f64 - 1.0) / N as f64) / side * 2.0 - 1.0;
    // One extra row all round, for normals.
    const W: usize = N + 3;
    let mut pos = vec![Vec3::ZERO; W * W];
    let mut dirs = vec![glam::DVec3::ZERO; W * W];
    let mut heights = vec![0.0f32; W * W];
    for y in 0..W {
        let v = at(j, y);
        for x in 0..W {
            let k = y * W + x;
            dirs[k] = face_dir(face, at(i, x), v);
            heights[k] = planet.height_at(dirs[k]);
            let p = dirs[k] * (planet.radius + heights[k].max(0.0) as f64) - frame.origin();
            pos[k] = glam::dvec3(p.dot(frame.x), p.dot(frame.up), p.dot(frame.z)).as_vec3();
        }
    }
    // Towns show as patches of colour while squares are small enough to resolve them.
    let mut towns = Vec::new();
    if level <= planet.level && planet.level - level <= 3 {
        let span = 1u32 << (planet.level - level);
        for tj in 0..span {
            for ti in 0..span {
                let tile = planet.join(face, i * span + ti, j * span + tj);
                let place = planet.tile_frame(tile);
                for s in planet.settlements(tile).iter() {
                    let city = s.kind == SettlementKind::City;
                    towns.push((place.dir(s.center), s.radius, city));
                }
            }
        }
    }
    let spacing = pos[W + 1].distance(pos[W + 2]);
    let mut v = Vec::with_capacity((N + 1) * (N + 5));
    for y in 1..W - 1 {
        for x in 1..W - 1 {
            let k = y * W + x;
            let normal = (pos[k + W] - pos[k - W]).cross(pos[k + 1] - pos[k - 1]).normalize();
            let globe = dirs[k] * planet.radius;
            let up = dirs[k];
            let up = vec3(
                up.dot(frame.x) as f32,
                up.dot(frame.up) as f32,
                up.dot(frame.z) as f32,
            );
            let h = heights[k];
            let climate = planet.climate(globe, h);
            let patch = planet.patch(globe);
            // Average the woods out where single ones are too small to see.
            let forest = if spacing < 900.0 { planet.forest(globe) } else { 0.1 };
            let mut c = planet.wild_color(climate, forest, patch);
            for &(at, r, city) in &towns {
                let d = (dirs[k].distance(at) * planet.radius) as f32 / r;
                let tint = if city { vec3(0.56, 0.54, 0.51) } else { vec3(0.50, 0.53, 0.36) };
                c = c.lerp(tint, smoothstep(1.0, 0.6, d) * 0.85);
            }
            let c = planet.weather(c, climate, patch, normal.dot(up), h);
            v.push(ground_vertex(pos[k], normal, c, h));
        }
    }
    let sag = spacing * spacing / (2.0 * planet.radius as f32);
    let mut out = finish_patch(v, N, spacing * 0.35 + sag * 4.0 + 4.0, false);
    if level <= planet.level && planet.level - level <= 2 {
        let span = 1u32 << (planet.level - level);
        for k in 0..span * span {
            let tile = planet.join(face, i * span + k % span, j * span + k / span);
            distant_roads(planet, tile, &frame, 24.0 * span as f32, &mut out.roads);
        }
    }
    out
}

/// Roads of a tile as they look from far away: straight from its borders to its towns.
fn distant_roads(planet: &Planet, tile: u32, frame: &Frame, width: f32, out: &mut Mesh) {
    let gates = planet.tile_gates(tile);
    let towns = planet.settlements(tile);
    let place = planet.tile_frame(tile);
    if gates.is_empty() {
        return;
    }
    let middle = gates.iter().map(|g| g.pos).sum::<Vec2>() / gates.len() as f32;
    let hub = |p: Vec2| {
        towns
            .iter()
            .map(|s| s.center)
            .min_by(|a, b| a.distance(p).total_cmp(&b.distance(p)))
            .unwrap_or(middle)
    };
    let mut lines: Vec<(Vec2, Vec2, f32)> = gates
        .iter()
        .map(|g| (g.pos, hub(g.pos), if g.class == RoadClass::Highway { 1.4 } else { 1.0 }))
        .collect();
    lines.extend(towns.iter().skip(1).map(|s| (towns[0].center, s.center, 1.0)));
    for (a, b, scale) in lines {
        let side = right((b - a).normalize_or_zero()) * width * scale * 0.5;
        let steps = (a.distance(b) / 160.0).ceil().max(1.0) as u32;
        for k in 0..=steps {
            let q = a.lerp(b, k as f32 / steps as f32);
            let h = planet.height_at(place.dir(q)).max(0.0) + 3.0;
            for q in [q - side, q + side] {
                let p = place.to_planet(lift(q, h)) - frame.origin();
                let p = glam::dvec3(p.dot(frame.x), p.dot(frame.up), p.dot(frame.z)).as_vec3();
                out.vertices.push(Vertex {
                    pos: p.to_array(),
                    normal: pack(Vec3::Y),
                    color: [92, 92, 94, mat::PLAIN],
                    uv: [0.0; 2],
                });
            }
            if k > 0 {
                let n = out.vertices.len() as u32;
                out.indices.extend([n - 4, n - 3, n - 1, n - 4, n - 1, n - 2]);
            }
        }
    }
}

fn ground_color(world: &World, p: Vec2, grid: Vec2, h: f32, up: f32, road: f32) -> Vec3 {
    let planet = &world.planet;
    let (forest, patch, climate) = world.nature.at(planet, grid, h);
    let mut c = planet.wild_color(climate, forest, patch);
    let s = world.tile.wrapping_mul(0x9E37_79B9);

    let mut near = f32::MAX;
    let mut town = None;
    for site in &world.settlements {
        let d = site.center.distance(p) - site.radius;
        if d < near {
            near = d;
            town = Some(site);
        }
    }
    // Farmland: a patchwork of fields on gentle ground around settlements.
    let farm = smoothstep(40.0, 90.0, near)
        * (1.0 - smoothstep(900.0, 1300.0, near + 400.0 * noise(s ^ 8, p.x / 700.0, p.y / 700.0)))
        * smoothstep(0.975, 0.99, up)
        * (1.0 - smoothstep(0.02, 0.10, forest))
        * smoothstep(0.24, 0.36, climate.warmth)
        * smoothstep(0.24, 0.36, climate.rain)
        // Fields end before the border, since the next tile lays out its own.
        * smoothstep(30.0, 90.0, world.terrain.bounds.depth(p));
    if farm > 0.0 {
        let bend = vec2(noise(s ^ 3, p.x / 400.0, p.y / 400.0), noise(s ^ 4, p.x / 400.0, p.y / 400.0));
        let q = vec2(p.x * 0.94 + p.y * 0.34, p.y * 0.94 - p.x * 0.34) / vec2(150.0, 210.0)
            + bend * 0.35;
        let cell = q.floor();
        let crop = match (cell_hash(s ^ 99, cell.x as i32, cell.y as i32) * 6.0) as u32 {
            0 => vec3(0.72, 0.64, 0.34),
            1 => vec3(0.60, 0.60, 0.30),
            2 => vec3(0.38, 0.54, 0.22),
            3 => vec3(0.50, 0.40, 0.28),
            4 => vec3(0.44, 0.58, 0.26),
            _ => c,
        };
        let f = (q - cell).min(Vec2::ONE - (q - cell));
        let hedge = 1.0 - smoothstep(0.012, 0.03, f.min_element());
        c = c.lerp(crop.lerp(vec3(0.26, 0.36, 0.18), hedge), farm);
    }
    if let Some(site) = town {
        let t = site.center.distance(p) / site.radius;
        if t < 1.1 {
            let in_park = world.parks.iter().any(|k| {
                k.center.distance_squared(p) < 250.0 * 250.0 && in_polygon(p, &k.outline)
            });
            let lawn = vec3(0.40, 0.55, 0.26).lerp(c, 0.3);
            c = c.lerp(lawn, 1.0 - smoothstep(0.9, 1.1, t));
            if in_park {
                c = vec3(0.36, 0.58, 0.25);
            } else if site.kind == SettlementKind::City {
                let paved = 1.0 - smoothstep(0.34, 0.56, t + patch * 0.1);
                c = c.lerp(vec3(0.60, 0.585, 0.55), paved);
            }
        }
    }
    // Worn verges beside rural roads.
    if road < 3.0 && near > 0.0 {
        c = c.lerp(vec3(0.50, 0.48, 0.32), 0.5);
    }
    planet.weather(c, climate, patch, up, h)
}

/// Debug ribbons over every lane and connector, with arrows showing the direction.
pub fn lane_overlay(world: &World) -> Vec<Chunk> {
    let net = &world.roads;
    use crate::lanes::RightOfWay;
    let mut layer = Layer::new(400.0);
    let mut draw = |pts: &[Vec3], color: Rgb, width: f32, up: f32| {
        let path = Path3::new(pts);
        if path.is_empty() {
            return;
        }
        let up = Vec3::Y * up;
        for w in pts.windows(2) {
            let side = right(flat(w[1] - w[0]).normalize_or_zero()) * width * 0.5;
            let side = lift(side, 0.0);
            layer.at(flat(w[0])).quad(
                [w[0] - side + up, w[1] - side + up, w[1] + side + up, w[0] + side + up],
                Vec3::Y,
                color,
                mat::LAMP,
            );
        }
        let mut s = path.len().min(12.0) * 0.5;
        while s < path.len() {
            let (p, d) = path.at(s);
            let side = lift(right(d) * 0.75, 0.0);
            let tip = p + lift(d * 1.6, 0.0) + up * 1.1;
            let back = p - lift(d * 0.6, 0.0) + up * 1.1;
            layer.at(flat(p)).tri([back - side, back + side, tip], Vec3::Y, color, mat::LAMP);
            s += 24.0;
        }
    };
    for l in &net.lanes {
        draw(&l.points, [70, 190, 255], 0.35, 0.35);
    }
    for c in &net.connectors {
        let color = match c.right_of_way {
            RightOfWay::Priority => [90, 235, 120],
            RightOfWay::Yield => [255, 205, 60],
            RightOfWay::Stop => [255, 90, 70],
            RightOfWay::Signal(_) => [225, 120, 255],
        };
        draw(&c.points, color, 0.25, 0.4);
    }
    let mut chunks = layer.finish(&world.frame);
    // A full-cycle lamp window keeps the ribbons lit.
    for v in chunks.iter_mut().flat_map(|c| &mut c.mesh.vertices) {
        v.uv = [0.0, SIGNAL_CYCLE * 2.0];
    }
    chunks
}
