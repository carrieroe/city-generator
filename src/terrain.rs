//! Ground heights of one tile: sampling, and earthworks for roads and car parks.

use crate::geom::{lerp, point_segment, smoothstep, Obb};
use crate::planet::{face_dir, Bounds, Planet};
use glam::{vec2, Mat2, Vec2, Vec3};

/// Ground of one planet tile.
///
/// Heights sit on a grid that follows the tile's borders, so neighbouring tiles share their
/// border points exactly. A few extra rows (the apron) overlap the neighbours.
pub struct Terrain {
    /// Vertices per side.
    pub n: usize,
    /// Typical spacing of the vertices.
    pub cell: f32,
    /// Rows outside the tile on every side.
    pub apron: usize,
    /// The tile lies within `[-half, half]` on x and z.
    pub half: f32,
    pub bounds: Bounds,
    pub h: Vec<f32>,
    /// Distance from each vertex to the nearest road edge (negative on the road).
    pub road_dist: Vec<f32>,
    /// Sea level.
    pub water: f32,
    grid: std::sync::Arc<GridMap>,
}

/// Flat position of every grid vertex, and the way back.
struct GridMap {
    pos: Vec<Vec2>,
    /// From metres to grid steps, near the middle of the tile.
    inverse: Mat2,
}
/// A road segment (or a junction disc when `a == b`) the ground must follow.
#[derive(Clone, Copy)]
pub struct Strip {
    pub a: Vec2,
    pub b: Vec2,
    pub ha: f32,
    pub hb: f32,
    pub half_width: f32,
}

/// Tilted rectangular pad: height is `h0 + gu*x + gv*y` in the rectangle's local axes.
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub struct Pad {
    pub rect: Obb,
    pub h0: f32,
    pub gu: f32,
    pub gv: f32,
}

impl Pad {
    pub fn height(&self, p: Vec2) -> f32 {
        let l = self.rect.local(p);
        self.h0 + self.gu * l.x + self.gv * l.y
    }
}

/// How far earthworks may reach from a road edge.
const REACH: f32 = 58.0;

thread_local! {
    static SERIAL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Makes [`par_rows`] stay on the calling thread, for threads that already share the
/// machine with other workers.
pub fn work_alone() {
    SERIAL.with(|s| s.set(true));
}

/// Runs `f(row, values)` over the rows of a grid on all cores.
pub fn par_rows<T: Send>(data: &mut [T], n: usize, f: impl Fn(usize, &mut [T]) + Sync) {
    let threads = if SERIAL.with(|s| s.get()) {
        1
    } else {
        std::thread::available_parallelism().map_or(4, |t| t.get())
    };
    let rows = data.len().div_ceil(n);
    if threads == 1 {
        data.chunks_mut(n).enumerate().for_each(|(j, row)| f(j, row));
        return;
    }
    // Small bands handed out on demand, because some rows cost more than others.
    let band = rows.div_ceil(threads * 4).max(1);
    let queue = std::sync::Mutex::new(data.chunks_mut(band * n).enumerate());
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| loop {
                let Some((k, rows)) = queue.lock().unwrap().next() else { break };
                for (j, row) in rows.chunks_mut(n).enumerate() {
                    f(k * band + j, row);
                }
            });
        }
    });
}

impl Terrain {
    pub fn generate(planet: &Planet, tile: u32) -> Terrain {
        let (face, ti, tj) = planet.split(tile);
        let frame = planet.tile_frame(tile);
        let cells = (planet.tile_size / 7.0 / 128.0).round().max(2.0) as usize * 128;
        let apron = 6;
        let n = cells + 1 + 2 * apron;
        let at = |k: usize, t: u32| {
            let s = (k as f64 - apron as f64) / cells as f64;
            (t as f64 + s) / planet.n as f64 * 2.0 - 1.0
        };
        let mut data = vec![(Vec2::ZERO, 0.0f32); n * n];
        par_rows(&mut data, n, |j, row| {
            let v = at(j, tj);
            for (i, out) in row.iter_mut().enumerate() {
                let dir = face_dir(face, at(i, ti), v);
                *out = (frame.flat(dir), planet.height_at(dir));
            }
        });
        let (pos, h): (Vec<Vec2>, Vec<f32>) = data.into_iter().unzip();
        let mid = n / 2;
        let at = |i: usize, j: usize| pos[j * n + i];
        let axes = Mat2::from_cols(
            (at(mid + 1, mid) - at(mid - 1, mid)) * 0.5,
            (at(mid, mid + 1) - at(mid, mid - 1)) * 0.5,
        );
        let half = [(apron, apron), (n - 1 - apron, apron), (apron, n - 1 - apron)]
            .into_iter()
            .chain([(n - 1 - apron, n - 1 - apron), (mid, apron), (apron, mid)])
            .map(|(i, j)| at(i, j).abs().max_element())
            .fold(0.0, f32::max);
        Terrain {
            n,
            cell: axes.determinant().abs().sqrt(),
            apron,
            half,
            bounds: planet.bounds(tile),
            h,
            road_dist: vec![1e9; n * n],
            water: 0.0,
            grid: std::sync::Arc::new(GridMap { inverse: axes.inverse(), pos }),
        }
    }

    pub fn pos(&self, i: usize, j: usize) -> Vec2 {
        self.grid.pos[j * self.n + i]
    }

    /// Grid coordinates of a flat position, which may lie off the grid.
    pub fn grid_at(&self, p: Vec2) -> Vec2 {
        let last = (self.n - 2) as f32;
        let mid = Vec2::splat((self.n / 2) as f32);
        let mut g = mid + self.grid.inverse * (p - self.pos(self.n / 2, self.n / 2));
        // The grid is slightly warped, so correct the first guess until it fits.
        for _ in 0..10 {
            let c = g.floor().clamp(Vec2::ZERO, Vec2::splat(last));
            let f = g - c;
            let k = c.y as usize * self.n + c.x as usize;
            let q = &self.grid.pos;
            let (a, b, c, d) = (q[k], q[k + 1], q[k + self.n], q[k + self.n + 1]);
            let here = a + (b - a) * f.x + (c - a) * f.y + (a - b - c + d) * f.x * f.y;
            let miss = p - here;
            g += self.grid.inverse * miss;
            if miss.length_squared() < 1e-5 {
                break;
            }
        }
        g
    }

    /// Grid rows and columns that cover a box, as `(i0, i1, j0, j1)`, all included.
    fn span(&self, lo: Vec2, hi: Vec2) -> (usize, usize, usize, usize) {
        let c = [lo, vec2(hi.x, lo.y), hi, vec2(lo.x, hi.y)].map(|p| self.grid_at(p));
        let a = c.into_iter().reduce(Vec2::min).unwrap();
        let b = c.into_iter().reduce(Vec2::max).unwrap();
        let k = |v: f32| v.clamp(0.0, (self.n - 1) as f32) as usize;
        (k(a.x - 1.0), k(b.x + 2.0), k(a.y - 1.0), k(b.y + 2.0))
    }

    fn locate(&self, grid: Vec2) -> (usize, f32, f32) {
        let g = grid.clamp(Vec2::ZERO, Vec2::splat((self.n - 1) as f32 - 1e-3));
        (g.y as usize * self.n + g.x as usize, g.x.fract(), g.y.fract())
    }

    /// Ground height, exact for the triangles that get rendered.
    pub fn height(&self, p: Vec2) -> f32 {
        self.height_in(self.grid_at(p))
    }

    /// Ground height at grid coordinates.
    pub fn height_in(&self, grid: Vec2) -> f32 {
        let (k, fx, fz) = self.locate(grid);
        let (a, b, c, d) = (self.h[k], self.h[k + 1], self.h[k + self.n], self.h[k + self.n + 1]);
        if fx > fz {
            a + fx * (b - a) + fz * (d - b)
        } else {
            a + fz * (c - a) + fx * (d - c)
        }
    }

    pub fn road_distance(&self, p: Vec2) -> f32 {
        let (k, fx, fz) = self.locate(self.grid_at(p));
        let d = &self.road_dist;
        lerp(lerp(d[k], d[k + 1], fx), lerp(d[k + self.n], d[k + self.n + 1], fx), fz)
    }

    pub fn slope(&self, p: Vec2) -> f32 {
        let e = self.cell.max(4.0);
        let gx = self.height(p + vec2(e, 0.0)) - self.height(p - vec2(e, 0.0));
        let gz = self.height(p + vec2(0.0, e)) - self.height(p - vec2(0.0, e));
        vec2(gx, gz).length() / (2.0 * e)
    }

    pub fn normal(&self, i: usize, j: usize) -> Vec3 {
        let at = |i: usize, j: usize| crate::geom::lift(self.pos(i, j), self.h[j * self.n + i]);
        let (i0, i1) = (i.saturating_sub(1), (i + 1).min(self.n - 1));
        let (j0, j1) = (j.saturating_sub(1), (j + 1).min(self.n - 1));
        (at(i, j1) - at(i, j0)).cross(at(i1, j) - at(i0, j)).normalize()
    }

    /// Whether a point lies at least `margin` metres inside the tile.
    pub fn contains(&self, p: Vec2, margin: f32) -> bool {
        self.bounds.depth(p) > margin
    }
    /// Softens the ground under settlements: still hilly, but buildable.
    pub fn soften(&mut self, sites: &[(Vec2, f32)]) {
        if sites.is_empty() {
            return;
        }
        let src = Terrain {
            h: self.h.clone(),
            road_dist: Vec::new(),
            grid: self.grid.clone(),
            ..*self
        };
        let floor = self.water + 2.5;
        let n = self.n;
        // Offsets, in grid steps, of the points averaged around each vertex.
        let ring: Vec<(i32, i32)> = (0..12)
            .map(|k| {
                let a = k as f32 * std::f32::consts::TAU / 12.0;
                let reach = if k % 2 == 0 { 70.0 } else { 140.0 } / src.cell;
                ((a.cos() * reach).round() as i32, (a.sin() * reach).round() as i32)
            })
            .collect();
        let near = |i: usize, j: usize, (di, dj): (i32, i32)| {
            let k = |a: usize, d: i32| (a as i32 + d).clamp(0, n as i32 - 1) as usize;
            src.h[k(j, dj) * n + k(i, di)]
        };
        let middles: Vec<f32> = sites.iter().map(|s| src.height(s.0)).collect();
        par_rows(&mut self.h, n, |j, row| {
            for (i, out) in row.iter_mut().enumerate() {
                let p = src.pos(i, j);
                for (&(c, r), &hc) in sites.iter().zip(&middles) {
                    let d = p.distance(c);
                    let w = 1.0 - smoothstep(r * 0.9, r * 1.35 + 40.0, d);
                    if w <= 0.0 {
                        continue;
                    }
                    let around: f32 = ring.iter().map(|&d| near(i, j, d)).sum();
                    let sum = near(i, j, (0, 0)) * 2.0 + around;
                    let target = (hc + (sum / 14.0 - hc) * 0.85).max(floor);
                    *out = lerp(*out, target, w);
                }
            }
        });
    }

    /// Gap kept between the road surface and the ground under it.
    pub fn road_gap(&self) -> f32 {
        0.10 + 0.03 * self.cell
    }

    /// Cuts and fills the ground so it meets every road, blending out to natural slopes.
    pub fn carve_roads(&mut self, strips: &[Strip]) {
        let (n, cell) = (self.n, self.cell);
        let pad = cell * 1.2;
        let gap = self.road_gap();
        let mut grid: Vec<(f32, f32)> =
            self.h.iter().copied().zip(std::iter::repeat(1e9)).collect();
        // Bucket strips by the rows they can reach.
        const ROWS: usize = 16;
        let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); n.div_ceil(ROWS)];
        let mut spans = Vec::with_capacity(strips.len());
        for (k, s) in strips.iter().enumerate() {
            let reach = Vec2::splat(s.half_width + pad + REACH);
            let span = self.span(s.a.min(s.b) - reach, s.a.max(s.b) + reach);
            for b in &mut buckets[span.2 / ROWS..=span.3 / ROWS] {
                b.push(k as u32);
            }
            spans.push(span);
        }
        let map = self.grid.clone();
        par_rows(&mut grid, n, |j, row| {
            // Weight, weighted height, road distance, lowest road surface overhead.
            let mut acc = vec![(0.0f32, 0.0f32, 1e9f32, 1e9f32); n];
            for &k in &buckets[j / ROWS] {
                let s = &strips[k as usize];
                let (i0, i1, j0, j1) = spans[k as usize];
                if j < j0 || j > j1 {
                    continue;
                }
                for (i, a) in acc.iter_mut().enumerate().take(i1 + 1).skip(i0) {
                    let (d, t) = point_segment(map.pos[j * n + i], s.a, s.b);
                    let edge = d - s.half_width;
                    let out = (edge - pad).max(0.0);
                    if out > REACH {
                        continue;
                    }
                    let w = 1.0 / (out * out + 0.05).powi(2);
                    a.0 += w;
                    let y = lerp(s.ha, s.hb, t);
                    a.1 += w * y;
                    if out <= 0.0 {
                        a.3 = a.3.min(y);
                    }
                    a.2 = a.2.min(edge);
                }
            }
            for (out, (w, wh, edge, cap)) in row.iter_mut().zip(acc) {
                if w <= 0.0 {
                    continue;
                }
                let d = (edge - pad).max(0.0);
                let target = (wh / w).min(cap) - gap * (1.0 - smoothstep(0.0, 3.0, d));
                let reach = (10.0 + (target - out.0).abs() * 3.0).clamp(12.0, REACH);
                out.0 = lerp(target, out.0, smoothstep(0.0, reach, d));
                out.1 = edge;
            }
        });
        for (k, (h, d)) in grid.into_iter().enumerate() {
            self.h[k] = h;
            self.road_dist[k] = d;
        }
    }

    /// Levels the ground under a pad without disturbing road corridors.
    pub fn carve_pad(&mut self, pad: &Pad) {
        let margin = self.cell * 1.2;
        let blend = 9.0;
        let r = pad.rect.half.length() + margin + blend;
        let c = pad.rect.center;
        let (i0, i1, j0, j1) = self.span(c - Vec2::splat(r), c + Vec2::splat(r));
        for j in j0..=j1 {
            for i in i0..=i1 {
                let k = j * self.n + i;
                if self.road_dist[k] < self.cell * 1.2 {
                    continue;
                }
                let p = self.pos(i, j);
                let d = pad.rect.distance(p) - margin;
                if d < blend {
                    let target = pad.height(p) - 0.2;
                    self.h[k] = lerp(target, self.h[k], smoothstep(0.0, blend, d));
                }
            }
        }
    }
}
