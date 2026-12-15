//! The planet: its shape, climate and the plan of which places are joined by road.
//!
//! The globe is a cube whose six faces are blown up onto a sphere. Each face is divided into
//! `n` x `n` tiles of roughly 4 km. A tile is the unit that gets generated in detail (see
//! [`crate::World`]), independently of its neighbours and only when somebody goes there.
//!
//! Two things make the tiles fit together:
//! - everything natural (heights, forest, climate) is a function of the position on the
//!   globe, so it continues across tile borders;
//! - roads cross a border only at a [`Gate`], whose position, height and road class both
//!   tiles can work out on their own.
//!
//! Which borders have a gate is decided here for the whole planet at once, so that every
//! settlement on it can be reached from every other one.

use crate::geom::smoothstep;
use crate::network::RoadClass;
use crate::noise::{cell_hash, fbm3, noise3};
use crate::rng::Rng;
use crate::settlement::{self, Settlement, SettlementKind};
use crate::terrain::par_rows;
use glam::{dvec3, vec3, DVec3, Vec2, Vec3};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::f64::consts::{FRAC_PI_2, FRAC_PI_4};
use std::sync::{Arc, Mutex};

pub const MIN_DIAMETER_KM: f64 = 8.0;
pub const MAX_DIAMETER_KM: f64 = 14_000.0;
pub const EARTH_DIAMETER_KM: f64 = 12_742.0;

/// Suggested sizes: name and diameter in kilometres.
pub const PRESETS: [(&str, f64); 5] = [
    ("Tiny", 10.0),
    ("Small", 100.0),
    ("Medium", 1000.0),
    ("Moon", 3474.0),
    ("Earth", EARTH_DIAMETER_KM),
];

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlanetConfig {
    pub seed: u64,
    pub diameter_km: f64,
    /// 0 = plains, 1 = mountains.
    pub hilliness: f32,
    /// Share of the surface under the sea, 0 to 0.9.
    pub water: f32,
}

impl Default for PlanetConfig {
    fn default() -> Self {
        PlanetConfig { seed: 1, diameter_km: 100.0, hilliness: 0.45, water: 0.45 }
    }
}

/// A flat patch of ground touching the globe at one point.
///
/// Flat coordinates are metres: `x` and `z` along the ground and `y` up, where distances and
/// directions from the middle of the patch are true ones. [`Frame::bend`] wraps them onto
/// the sphere.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Frame {
    pub radius: f64,
    pub up: DVec3,
    pub x: DVec3,
    pub z: DVec3,
}

impl Frame {
    pub fn new(radius: f64, up: DVec3, toward: DVec3) -> Frame {
        let x = (toward - up * toward.dot(up)).normalize();
        Frame { radius, up, x, z: x.cross(up) }
    }

    /// Point of the globe's surface that the flat coordinates touch, in metres from the
    /// planet's centre.
    pub fn origin(&self) -> DVec3 {
        self.up * self.radius
    }

    /// Direction from the planet's centre to a flat position.
    pub fn dir(&self, p: Vec2) -> DVec3 {
        let p = p.as_dvec2();
        let r = p.length();
        let a = r / self.radius;
        let k = if r < 1e-6 { 1.0 / self.radius } else { a.sin() / r };
        self.up * a.cos() + (self.x * p.x + self.z * p.y) * k
    }

    /// Inverse of [`Frame::dir`].
    pub fn flat(&self, dir: DVec3) -> Vec2 {
        let (x, z) = (dir.dot(self.x), dir.dot(self.z));
        let s = x.hypot(z);
        if s < 1e-14 {
            return Vec2::ZERO;
        }
        let k = s.atan2(dir.dot(self.up)) / s * self.radius;
        glam::dvec2(x * k, z * k).as_vec2()
    }

    /// Flat position to metres from the planet's centre.
    pub fn to_planet(&self, p: Vec3) -> DVec3 {
        self.dir(Vec2::new(p.x, p.z)) * (self.radius + p.y as f64)
    }

    /// Flat position to the same patch curved around the globe, still relative to
    /// [`Frame::origin`] and along the frame's axes. This is what gets drawn.
    pub fn bend(&self, p: Vec3) -> Vec3 {
        let (x, y, z) = (p.x as f64, p.y as f64, p.z as f64);
        let r = self.radius;
        // Series for sin(a)/a and 1-cos(a): exact enough for any patch, and quick.
        let t = (x * x + z * z) / (r * r);
        let sinc = 1.0 - t / 6.0 * (1.0 - t / 20.0 * (1.0 - t / 42.0 * (1.0 - t / 72.0)));
        let fall = t / 2.0 * (1.0 - t / 12.0 * (1.0 - t / 30.0 * (1.0 - t / 56.0)));
        let k = sinc * (1.0 + y / r);
        vec3((x * k) as f32, (y - (r + y) * fall) as f32, (z * k) as f32)
    }

    /// Turns a direction in flat coordinates so it fits the curved patch at `p`.
    pub fn bend_dir(&self, p: Vec2, d: Vec3) -> Vec3 {
        let r = p.length();
        if r < 1e-3 {
            return d;
        }
        let out = vec3(p.x / r, 0.0, p.y / r);
        let (s, c) = (r / self.radius as f32).sin_cos();
        let along = d.dot(out);
        d + out * (along * (c - 1.0) + d.y * s) + Vec3::Y * (d.y * (c - 1.0) - along * s)
    }
}

/// Where a road crosses the border between two tiles, seen from one of them.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Gate {
    /// The same number on both sides of the border.
    pub id: u64,
    /// Tile on the other side.
    pub neighbor: u32,
    /// Border it lies on: 0 is +x, 1 is +z, 2 is -x, 3 is -z.
    pub side: usize,
    pub pos: Vec2,
    /// Heading out of the tile.
    pub out: Vec2,
    pub height: f32,
    pub class: RoadClass,
    /// Road node at the gate, filled in when the tile is generated.
    pub node: usize,
}

/// Limits of a tile in its own flat coordinates.
#[derive(Clone, Copy, Debug)]
pub struct Bounds {
    radius: f32,
    /// Inward normals of the planes (through the planet's centre) that cut out the tile.
    planes: [Vec3; 4],
    /// Distance from the middle to the nearest border.
    pub inner: f32,
}

impl Bounds {
    /// Distance to the nearest border, negative outside.
    pub fn depth(&self, p: Vec2) -> f32 {
        let a = p.length() / self.radius;
        let k = if a < 1e-4 { 1.0 } else { a.sin() / a };
        let d = vec3(p.x * k, a.cos() * self.radius, p.y * k);
        self.planes.iter().map(|n| n.dot(d)).fold(f32::MAX, f32::min)
    }
}

/// Weather at a spot: both values run from 0 to 1.
#[derive(Clone, Copy, Debug)]
pub struct Climate {
    pub warmth: f32,
    pub rain: f32,
}

/// Slowly varying properties of the land in a tile, sampled on a coarse grid.
pub struct Nature {
    step: f32,
    w: usize,
    /// Forest, patch, sea-level warmth and rain.
    data: Vec<[f32; 4]>,
}

impl Nature {
    const STEP: usize = 4;

    pub fn new(planet: &Planet, frame: &Frame, terrain: &crate::terrain::Terrain) -> Nature {
        let w = (terrain.n - 1) / Self::STEP + 2;
        let mut data = vec![[0.0; 4]; w * w];
        let last = terrain.n - 1;
        par_rows(&mut data, w, |j, row| {
            for (i, out) in row.iter_mut().enumerate() {
                let q = terrain.pos((i * Self::STEP).min(last), (j * Self::STEP).min(last));
                let p = frame.dir(q) * planet.radius;
                let c = planet.climate(p, 0.0);
                *out = [planet.forest(p), planet.patch(p), c.warmth, c.rain];
            }
        });
        Nature { step: Self::STEP as f32, w, data }
    }

    /// Forest, patch and climate at grid coordinates of the terrain.
    pub fn at(&self, planet: &Planet, grid: Vec2, height: f32) -> (f32, f32, Climate) {
        let g = (grid / self.step).clamp(Vec2::ZERO, Vec2::splat(self.w as f32 - 1.01));
        let (i, j) = (g.x as usize, g.y as usize);
        let f = g - g.floor();
        let k = j * self.w + i;
        let d = |k: usize| glam::Vec4::from(self.data[k]);
        let v = d(k).lerp(d(k + 1), f.x).lerp(d(k + self.w).lerp(d(k + self.w + 1), f.x), f.y);
        (v.x, v.y, planet.at_height(Climate { warmth: v.z, rain: v.w }, height))
    }
}

pub struct Planet {
    pub config: PlanetConfig,
    /// Metres.
    pub radius: f64,
    /// Tiles along the side of a face, always a power of two.
    pub n: u32,
    /// `n == 1 << level`.
    pub level: u32,
    /// Typical side of a tile in metres.
    pub tile_size: f32,
    /// Tile with a guaranteed city, a good place to start.
    pub capital: u32,
    seed: u32,
    shape: Shape,
    /// One bit per side of each tile that has a gate.
    gates: Vec<u8>,
    /// How the faces join: `[face][side]` gives the face and side met across the border, and
    /// whether the tiles count the other way along it.
    seams: [[(usize, usize, bool); 4]; 6],
    towns: Mutex<HashMap<u32, Arc<Vec<Settlement>>>>,
}

/// Parameters of the height function.
struct Shape {
    sea: f32,
    land_scale: f64,
    land_octaves: u32,
    land_height: f32,
    range_scale: f64,
    range_height: f32,
    hill_height: f32,
    detail_height: f32,
    /// Hills fade in over this height above the sea, which leaves flat coasts.
    coast: f32,
}

const FACES: [DVec3; 6] =
    [DVec3::X, DVec3::Z, DVec3::NEG_X, DVec3::NEG_Z, DVec3::Y, DVec3::NEG_Y];

/// Axes of a face: east, south and outward, with the planet's axis along `Y`.
fn axes(face: usize) -> (DVec3, DVec3, DVec3) {
    let up = FACES[face];
    let u = if face < 4 { DVec3::Y.cross(up) } else { DVec3::X };
    (u, u.cross(up), up)
}

/// Direction of a point on a face; `u` and `v` run from -1 to 1 and may go a little over.
pub fn face_dir(face: usize, u: f64, v: f64) -> DVec3 {
    let (x, z, up) = axes(face);
    (up + x * (u * FRAC_PI_4).tan() + z * (v * FRAC_PI_4).tan()).normalize()
}

/// Face and position on it for a direction.
pub fn locate(dir: DVec3) -> (usize, f64, f64) {
    let face = (0..6)
        .max_by(|&a, &b| dir.dot(FACES[a]).total_cmp(&dir.dot(FACES[b])))
        .unwrap();
    let (x, z, up) = axes(face);
    let d = dir.dot(up);
    ((face), (dir.dot(x) / d).atan() / FRAC_PI_4, (dir.dot(z) / d).atan() / FRAC_PI_4)
}

/// Steepest average slope a road may be asked to climb between two tiles.
const MAX_CLIMB: f32 = 0.05;

impl Planet {
    pub fn new(config: PlanetConfig, progress: &(dyn Fn(&str) + Sync)) -> Planet {
        let config = PlanetConfig {
            diameter_km: config.diameter_km.clamp(MIN_DIAMETER_KM, MAX_DIAMETER_KM),
            hilliness: config.hilliness.clamp(0.0, 1.0),
            water: config.water.clamp(0.0, 0.9),
            ..config
        };
        let radius = config.diameter_km * 500.0;
        let face = radius * FRAC_PI_2;
        let level = (face / 4000.0).log2().round().max(1.0) as u32;
        let n = 1u32 << level;
        let seed = (config.seed ^ (config.seed >> 32)) as u32;
        let h = config.hilliness;
        let land_scale = radius * 0.95;
        let range_scale = (radius * 0.25).clamp(3000.0, 110_000.0);
        let land_height = 1.7 * (radius as f32).sqrt();
        let mut planet = Planet {
            config,
            radius,
            n,
            level,
            tile_size: (face / n as f64) as f32,
            capital: 0,
            seed,
            shape: Shape {
                sea: 0.0,
                land_scale,
                land_octaves: (land_scale / 4000.0).log2().ceil().clamp(2.0, 11.0) as u32,
                land_height,
                range_scale,
                range_height: h * 0.030 * range_scale as f32,
                hill_height: 8.0 + 130.0 * h + 170.0 * h * h,
                detail_height: 1.0 + 5.0 * h,
                coast: (land_height * 0.2).min(60.0),
            },
            gates: Vec::new(),
            seams: [[(0, 0, false); 4]; 6],
            towns: Mutex::new(HashMap::new()),
        };
        for face in 0..6 {
            for side in 0..4 {
                // Step over the middle of the border, a little to one end, and see what is there.
                let over = 1.0001;
                let (u, v) = [(over, 0.3), (0.3, over), (-over, 0.3), (0.3, -over)][side];
                let (f, u, v) = locate(face_dir(face, u, v));
                let (other, along) = if u.abs() > v.abs() {
                    (if u > 0.0 { 0 } else { 2 }, v)
                } else {
                    (if v > 0.0 { 1 } else { 3 }, u)
                };
                planet.seams[face][side] = (f, other, along < 0.0);
            }
        }
        progress("Filling the oceans");
        planet.fill_sea();
        progress("Surveying the planet");
        planet.plan_roads(progress);
        planet.capital = planet.choose_capital();
        planet
    }

    pub fn tiles(&self) -> u32 {
        6 * self.n * self.n
    }

    /// Face, column and row of a tile.
    pub fn split(&self, tile: u32) -> (usize, u32, u32) {
        let k = tile % (self.n * self.n);
        ((tile / (self.n * self.n)) as usize, k % self.n, k / self.n)
    }

    pub fn join(&self, face: usize, i: u32, j: u32) -> u32 {
        face as u32 * self.n * self.n + j * self.n + i
    }

    pub fn tile_at(&self, dir: DVec3) -> u32 {
        let (face, u, v) = locate(dir);
        let k = |t: f64| (((t + 1.0) * 0.5 * self.n as f64) as i64).clamp(0, self.n as i64 - 1);
        self.join(face, k(u) as u32, k(v) as u32)
    }

    /// Frame in the middle of square `(i, j)` of a face divided into `2^level` per side.
    pub fn frame(&self, face: usize, level: u32, i: u32, j: u32) -> Frame {
        let at = |k: u32| (k as f64 + 0.5) / (1u64 << level) as f64 * 2.0 - 1.0;
        Frame::new(self.radius, face_dir(face, at(i), at(j)), axes(face).0)
    }

    pub fn tile_frame(&self, tile: u32) -> Frame {
        let (face, i, j) = self.split(tile);
        self.frame(face, self.level, i, j)
    }

    pub fn bounds(&self, tile: u32) -> Bounds {
        let (face, i, j) = self.split(tile);
        let frame = self.tile_frame(tile);
        let (x, z, up) = axes(face);
        let cut = |axis: DVec3, k: u32| {
            let t = ((k as f64 / self.n as f64 * 2.0 - 1.0) * FRAC_PI_4).tan();
            (axis - up * t).normalize()
        };
        let planes = [-cut(x, i + 1), -cut(z, j + 1), cut(x, i), cut(z, j)].map(|m| {
            dvec3(m.dot(frame.x), m.dot(frame.up), m.dot(frame.z)).as_vec3()
        });
        let mut b = Bounds { radius: self.radius as f32, planes, inner: 0.0 };
        b.inner = b.depth(Vec2::ZERO);
        b
    }

    /// Tile across a side, and which of its sides we arrive through.
    pub fn neighbor(&self, tile: u32, side: usize) -> (u32, usize) {
        let (face, i, j) = self.split(tile);
        let n = self.n;
        match side {
            0 if i + 1 < n => return (tile + 1, 2),
            1 if j + 1 < n => return (tile + n, 3),
            2 if i > 0 => return (tile - 1, 0),
            3 if j > 0 => return (tile - n, 1),
            _ => {}
        }
        let (f, other, flip) = self.seams[face][side];
        let along = if side % 2 == 0 { j } else { i };
        let along = if flip { n - 1 - along } else { along };
        let (i, j) = match other {
            0 => (n - 1, along),
            1 => (along, n - 1),
            2 => (0, along),
            _ => (along, 0),
        };
        (self.join(f, i, j), other)
    }

    /// Bits of the sides through which a road leaves the tile.
    pub fn gate_bits(&self, tile: u32) -> u8 {
        self.gates[tile as usize]
    }

    // ---------------------------------------------------------------- shape

    /// Continental shape before the sea level is taken off.
    fn land(&self, p: DVec3) -> f32 {
        let s = &self.shape;
        fbm3(self.seed ^ 0x51, p / s.land_scale, s.land_octaves, 0.52)
    }

    /// Picks the sea level that floods the requested share of the surface.
    fn fill_sea(&mut self) {
        const SAMPLES: usize = 1 << 15;
        let mut h = vec![0.0f32; SAMPLES];
        let this = &*self;
        par_rows(&mut h, 256, |row, out| {
            for (k, v) in out.iter_mut().enumerate() {
                // Evenly spread points on the globe.
                let i = (row * 256 + k) as f64 + 0.5;
                let y = 1.0 - 2.0 * i / SAMPLES as f64;
                let a = i * 2.399_963_229_728_653;
                let r = (1.0 - y * y).sqrt();
                *v = this.land(dvec3(a.cos() * r, y, a.sin() * r) * this.radius);
            }
        });
        h.sort_by(f32::total_cmp);
        self.shape.sea = if self.config.water < 0.005 {
            h[0] - 0.1
        } else {
            h[(SAMPLES as f32 * self.config.water) as usize]
        };
    }

    /// Large-scale height: continents and mountain ranges, without hills. Where this is
    /// above the sea, so is the finished ground.
    fn broad_height(&self, p: DVec3) -> f32 {
        let s = &self.shape;
        let c = self.land(p) - s.sea;
        let mut h = c * 2.0 * s.land_height;
        let inland = smoothstep(0.02, 0.14, c);
        if inland > 0.0 {
            let mask =
                smoothstep(0.0, 0.4, noise3(self.seed ^ 0x77, p / (s.range_scale * 2.7)));
            if mask > 0.0 {
                let r = 1.0 - fbm3(self.seed ^ 0x91, p / s.range_scale, 5, 0.40).abs() * 2.4;
                h += inland * mask * r.max(0.0) * s.range_height;
            }
        }
        h
    }

    /// Ground height above the sea at a point given in metres from the planet's centre.
    pub fn height(&self, p: DVec3) -> f32 {
        let s = &self.shape;
        let broad = self.broad_height(p);
        if broad <= 0.0 {
            return broad;
        }
        let w = smoothstep(0.0, s.coast, broad);
        let base = fbm3(self.seed ^ 0x2F, p / 2400.0, 4, 0.40);
        let mask = smoothstep(0.05, 0.6, noise3(self.seed ^ 0x4D, p / 5200.0));
        let ridge = if mask > 0.0 {
            (1.0 - fbm3(self.seed ^ 0x5B, p / 1700.0, 3, 0.42).abs() * 2.0).max(0.0)
        } else {
            0.0
        };
        let detail = fbm3(self.seed ^ 0x0D, p / 260.0, 2, 0.5);
        broad
            + w * s.hill_height * (0.5 * base + 0.38 + mask * ridge * 0.8)
            + detail * s.detail_height * smoothstep(0.0, 14.0, broad)
    }

    pub fn height_at(&self, dir: DVec3) -> f32 {
        self.height(dir * self.radius)
    }

    /// Highest the ground could reach, for culling.
    pub fn max_height(&self) -> f32 {
        let s = &self.shape;
        s.land_height * 1.5 + s.range_height + s.hill_height * 2.0 + 20.0
    }

    pub fn forest(&self, p: DVec3) -> f32 {
        fbm3(self.seed ^ 0x29, p / 620.0, 3, 0.5)
    }

    /// Small-scale variation for colours.
    pub fn patch(&self, p: DVec3) -> f32 {
        fbm3(self.seed ^ 0x15, p / 180.0, 2, 0.5)
    }

    pub fn climate(&self, p: DVec3, height: f32) -> Climate {
        let dir = p / self.radius;
        let wobble = noise3(self.seed ^ 0xC1, dir * 3.7) * 0.10 + noise3(self.seed ^ 0xC2, p / 9000.0) * 0.03;
        let warmth = 1.02 - 1.05 * (dir.y.abs() as f32).powf(1.7) + wobble;
        let rain = 0.5 + 0.85 * fbm3(self.seed ^ 0xC5, dir * 2.6, 3, 0.5);
        self.at_height(Climate { warmth, rain: rain.clamp(0.0, 1.0) }, height)
    }

    /// Adjusts a sea-level climate for height: it gets colder going up.
    pub fn at_height(&self, sea_level: Climate, height: f32) -> Climate {
        let high = height.max(0.0) / (self.shape.land_height * 1.2 + 500.0);
        Climate { warmth: (sea_level.warmth - 0.75 * high).clamp(0.0, 1.0), ..sea_level }
    }

    /// Colour of land that nobody has touched.
    pub fn wild_color(&self, c: Climate, forest: f32, patch: f32) -> Vec3 {
        let grass = vec3(0.36, 0.50, 0.23).lerp(vec3(0.47, 0.54, 0.28), patch * 0.8 + 0.5);
        let wood = grass.lerp(vec3(0.25, 0.36, 0.18), smoothstep(0.04, 0.24, forest));
        let dry = vec3(0.74, 0.64, 0.44).lerp(vec3(0.66, 0.52, 0.34), patch * 0.8 + 0.5);
        let cold = vec3(0.48, 0.48, 0.36).lerp(vec3(0.40, 0.44, 0.32), patch + 0.5);
        let desert = smoothstep(0.40, 0.22, c.rain) * smoothstep(0.50, 0.68, c.warmth);
        wood.lerp(dry, desert).lerp(cold, smoothstep(0.36, 0.24, c.warmth))
    }

    /// Adds bare rock, snow and beaches to a ground colour. `up` is the normal's y.
    pub fn weather(&self, c: Vec3, climate: Climate, patch: f32, up: f32, height: f32) -> Vec3 {
        let rock = vec3(0.47, 0.45, 0.42) * (0.9 + 0.2 * patch);
        let c = c.lerp(rock, smoothstep(0.90, 0.80, up));
        let snow = smoothstep(0.20, 0.13, climate.warmth + patch * 0.06) * smoothstep(0.6, 0.8, up);
        let c = c.lerp(vec3(0.93, 0.94, 0.96), snow);
        c.lerp(vec3(0.80, 0.74, 0.56), smoothstep(2.4, 0.8, height))
    }

    // ------------------------------------------------------- roads between tiles

    /// Decides which tile borders have a gate.
    ///
    /// Neighbouring land tiles are linked unless the climb is too steep. That leaves one
    /// network per landmass; a search outward from all of them then finds short causeways
    /// that join them into one. Landmasses of a few tiles stay uninhabited.
    fn plan_roads(&mut self, progress: &(dyn Fn(&str) + Sync)) {
        let total = self.tiles() as usize;
        let n = self.n as usize;
        let this = &*self;
        let mut heights = vec![0i16; total];
        par_rows(&mut heights, n, |row, out| {
            let (face, j) = (row / n, row % n);
            let at = |k: usize| (k as f64 + 0.5) / n as f64 * 2.0 - 1.0;
            for (i, h) in out.iter_mut().enumerate() {
                *h = this.broad_height(face_dir(face, at(i), at(j)) * this.radius) as i16;
            }
        });
        let land = |t: u32| heights[t as usize] >= 4;
        let climb = (MAX_CLIMB * self.tile_size) as i32;
        let mut gates = vec![0u8; total];
        par_rows(&mut gates, n, |row, out| {
            for (i, g) in out.iter_mut().enumerate() {
                let t = (row * n + i) as u32;
                for side in 0..4 {
                    let u = this.neighbor(t, side).0;
                    let rise = heights[t as usize] as i32 - heights[u as usize] as i32;
                    *g |= ((land(t) && land(u) && rise.abs() <= climb) as u8) << side;
                }
            }
        });
        // Thin the grid. Squares of one colour on a chessboard share no sides, so each can
        // lose one side and everything stays connected.
        for face in 0..6 {
            for j in 0..n.saturating_sub(1) {
                for i in (j % 2..n - 1).step_by(2) {
                    let a = (face * n * n + j * n + i) as u32;
                    let sides = [(a, 0), (a, 1), (a + n as u32, 0), (a + 1, 1)];
                    if sides.iter().all(|&(t, s)| gates[t as usize] >> s & 1 == 1) {
                        let k = (cell_hash(this.seed ^ 0xA1, a as i32, 0) * 4.0) as usize;
                        let (t, s) = sides[k.min(3)];
                        let (u, back) = this.neighbor(t, s);
                        gates[t as usize] &= !(1 << s);
                        gates[u as usize] &= !(1 << back);
                    }
                }
            }
        }

        progress("Joining the continents");
        // Networks, by union-find.
        let mut root: Vec<u32> = (0..total as u32).collect();
        fn find(root: &mut [u32], mut i: u32) -> u32 {
            while root[i as usize] != i {
                root[i as usize] = root[root[i as usize] as usize];
                i = root[i as usize];
            }
            i
        }
        for t in 0..total as u32 {
            for side in 0..4 {
                if gates[t as usize] >> side & 1 == 1 {
                    let (a, b) = (find(&mut root, t), find(&mut root, this.neighbor(t, side).0));
                    root[a.max(b) as usize] = a.min(b);
                }
            }
        }
        let mut size = vec![0u32; total];
        for t in 0..total as u32 {
            if land(t) {
                size[find(&mut root, t) as usize] += 1;
            }
        }
        let largest = size.iter().copied().max().unwrap_or(0);
        let enough = largest.min(if total > 10_000 { 12 } else { 3 }).max(1);
        // Label of the network owning each tile, spreading out from the kept ones.
        const NONE: u32 = u32::MAX;
        let mut group: HashMap<u32, u32> = HashMap::new();
        let mut owner = vec![NONE; total];
        let mut front: Vec<u32> = Vec::new();
        for t in 0..total as u32 {
            let r = find(&mut root, t);
            if size[r as usize] < enough {
                gates[t as usize] = 0;
                continue;
            }
            let next = group.len() as u32;
            owner[t as usize] = *group.entry(r).or_insert(next);
            if (0..4).any(|s| find(&mut root, this.neighbor(t, s).0) != r) {
                front.push(t);
            }
        }
        drop((root, size));
        let mut sets: Vec<u32> = (0..group.len() as u32).collect();
        let mut left = sets.len();
        // Side through which the search entered each tile.
        let mut from = vec![4u8; total];
        while left > 1 && !front.is_empty() {
            let mut next = Vec::new();
            for &t in &front {
                for side in 0..4 {
                    let (u, back) = this.neighbor(t, side);
                    let (a, b) = (owner[t as usize], owner[u as usize]);
                    if b == NONE {
                        owner[u as usize] = a;
                        from[u as usize] = back as u8;
                        next.push(u);
                        continue;
                    }
                    let (a, b) = (find(&mut sets, a), find(&mut sets, b));
                    if a == b {
                        continue;
                    }
                    sets[a.max(b) as usize] = a.min(b);
                    left -= 1;
                    gates[t as usize] |= 1 << side;
                    gates[u as usize] |= 1 << back;
                    // Build the causeway back to land on both sides.
                    for mut k in [t, u] {
                        while from[k as usize] < 4 {
                            let side = from[k as usize] as usize;
                            let (m, back) = this.neighbor(k, side);
                            gates[k as usize] |= 1 << side;
                            gates[m as usize] |= 1 << back;
                            k = m;
                        }
                    }
                }
            }
            front = next;
        }
        self.gates = gates;
    }

    /// The gates of a tile, in its own flat coordinates.
    pub fn tile_gates(&self, tile: u32) -> Vec<Gate> {
        let bits = self.gate_bits(tile);
        let frame = self.tile_frame(tile);
        (0..4).filter(|s| bits >> s & 1 == 1).map(|s| self.gate(tile, s, &frame)).collect()
    }

    fn gate(&self, tile: u32, side: usize, frame: &Frame) -> Gate {
        let (other, back) = self.neighbor(tile, side);
        // Both tiles describe the border from the side of the lower-numbered one.
        let (t, s) = if tile < other { (tile, side) } else { (other, back) };
        let id = t as u64 * 4 + s as u64;
        let (face, i, j) = self.split(t);
        let at = |k: f64| k / self.n as f64 * 2.0 - 1.0;
        let (i, j) = (i as f64, j as f64);
        let point = |a: f64| match s {
            0 => face_dir(face, at(i + 1.0), at(j + a)),
            1 => face_dir(face, at(i + a), at(j + 1.0)),
            2 => face_dir(face, at(i), at(j + a)),
            _ => face_dir(face, at(i + a), at(j)),
        };
        // Try a few spots along the border and take the one on the gentlest, driest ground.
        let mut rng = Rng::new(self.config.seed ^ 0x6A7E, id);
        let mut best = (f32::MAX, DVec3::X, 0.0);
        for k in 0..6 {
            let a = 0.28 + 0.44 * (k as f64 + rng.f() as f64) / 6.0;
            let dir = point(a);
            let here = Frame::new(self.radius, dir, axes(face).0);
            let (mut sum, mut lo, mut hi) = (0.0, f32::MAX, f32::MIN);
            for q in 0..9 {
                let reach = if q == 0 { 0.0 } else { 110.0 };
                let p = Vec2::from_angle(q as f32 * std::f32::consts::FRAC_PI_4) * reach;
                let h = self.height_at(here.dir(p));
                sum += h;
                lo = lo.min(h);
                hi = hi.max(h);
            }
            let typical = self.broad_height(dir * self.radius) + self.shape.hill_height * 0.3;
            let mean = sum / 9.0;
            let wet = (2.0 - lo).max(0.0);
            let score = (hi - lo) + (mean - typical).abs() * 0.7 + wet * 3.0 + rng.f() * 12.0;
            if score < best.0 {
                best = (score, dir, mean);
            }
        }
        let (_, dir, height) = best;
        // Outward normal of the border, as a heading in this tile's flat coordinates.
        let pos = frame.flat(dir);
        let mut normal = (point(0.1).cross(point(0.9))).normalize();
        if normal.dot(frame.up) > 0.0 {
            normal = -normal;
        }
        let step = 20.0 / self.radius;
        let ahead = frame.flat((dir + normal * step).normalize());
        // Long-distance highways follow every fourth row and column.
        let (_, ci, cj) = self.split(t);
        let line = if s % 2 == 0 { cj } else { ci };
        let class = if line % 4 == 2 % self.n.min(4) { RoadClass::Highway } else { RoadClass::Country };
        Gate {
            id,
            neighbor: other,
            side,
            pos,
            out: (ahead - pos).normalize(),
            height: height.max(2.5),
            class,
            node: usize::MAX,
        }
    }

    // ------------------------------------------------------------- settlements

    /// How attractive a place is to live in, 0 to 1.
    pub fn density(&self, dir: DVec3) -> f32 {
        let p = dir * self.radius;
        let h = self.broad_height(p);
        if h < 2.0 {
            return 0.0;
        }
        let c = self.climate(p, h);
        let scale = (self.tile_size as f64 * 7.0).min(self.radius * 0.5);
        let crowd = 0.5 + 0.9 * fbm3(self.seed ^ 0xD3, p / scale, 2, 0.5);
        let comfort = smoothstep(0.12, 0.42, c.warmth) * smoothstep(0.10, 0.42, c.rain).max(0.12);
        (crowd * comfort).clamp(0.0, 1.0)
    }

    /// Cities and villages of a tile. Cheap enough to ask about places far away.
    pub fn settlements(&self, tile: u32) -> Arc<Vec<Settlement>> {
        if let Some(s) = self.towns.lock().unwrap().get(&tile) {
            return s.clone();
        }
        let made = Arc::new(settlement::place(self, tile));
        let mut towns = self.towns.lock().unwrap();
        if towns.len() > 60_000 {
            towns.clear();
        }
        towns.insert(tile, made.clone());
        made
    }

    fn choose_capital(&self) -> u32 {
        let total = self.tiles();
        let mut rng = Rng::new(self.config.seed, 21);
        let tries = total.min(6000);
        let mut best = (f32::MIN, 0);
        for k in 0..tries {
            let t = if tries == total { k } else { (rng.next_u64() % total as u64) as u32 };
            let roads = self.gate_bits(t).count_ones();
            if roads == 0 {
                continue;
            }
            let up = self.tile_frame(t).up;
            let p = up * self.radius;
            let score = self.density(up) + roads as f32 * 0.12
                - self.height(p) / (self.shape.hill_height + self.shape.land_height)
                - 0.5 * smoothstep(30.0, 8.0, self.broad_height(p))
                // Away from the poles, where north is easy to lose.
                - 0.4 * up.y.abs() as f32;
            if score > best.0 {
                best = (score, t);
            }
        }
        best.1
    }

    /// Estimated number of `(cities, villages)` on the whole planet, exact when it is small.
    pub fn census(&self) -> (u64, u64) {
        let total = self.tiles();
        let tries = total.min(3000);
        let mut rng = Rng::new(self.config.seed, 22);
        let picks: Vec<u32> = (0..tries)
            .map(|k| if tries == total { k } else { (rng.next_u64() % total as u64) as u32 })
            .collect();
        let mut found = vec![(0u32, 0u32); tries as usize];
        par_rows(&mut found, 1, |row, out| {
            for s in settlement::place(self, picks[row]) {
                match s.kind {
                    SettlementKind::City => out[0].0 += 1,
                    SettlementKind::Village => out[0].1 += 1,
                }
            }
        });
        let scale = total as f64 / tries as f64;
        let sum = |f: fn(&(u32, u32)) -> u32| {
            (found.iter().map(f).sum::<u32>() as f64 * scale).round() as u64
        };
        (sum(|c| c.0).max(1), sum(|c| c.1))
    }
}
