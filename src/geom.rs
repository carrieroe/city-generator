//! Plan-view (x = east, z = south) geometry helpers.
//!
//! Angles and "right hand" follow the view from above: for a heading `d`, [`right`]
//! is the direction to the right of a driver.

use glam::{vec2, vec3, Vec2, Vec3};
use std::collections::HashMap;

pub fn right(d: Vec2) -> Vec2 {
    vec2(-d.y, d.x)
}

pub fn flat(v: Vec3) -> Vec2 {
    vec2(v.x, v.z)
}

pub fn lift(p: Vec2, y: f32) -> Vec3 {
    vec3(p.x, y, p.y)
}

pub fn cross(a: Vec2, b: Vec2) -> f32 {
    a.x * b.y - a.y * b.x
}

pub fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

pub fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Distance from `p` to segment `ab`, plus the parameter of the closest point.
pub fn point_segment(p: Vec2, a: Vec2, b: Vec2) -> (f32, f32) {
    let d = b - a;
    let l2 = d.length_squared();
    let t = if l2 > 1e-9 { ((p - a).dot(d) / l2).clamp(0.0, 1.0) } else { 0.0 };
    (p.distance(a + d * t), t)
}

/// Parameters `(t, u)` where `a + t(b-a)` meets `c + u(d-c)`, for non-parallel lines.
pub fn line_hit(a: Vec2, b: Vec2, c: Vec2, d: Vec2) -> Option<(f32, f32)> {
    let (r, s) = (b - a, d - c);
    let den = cross(r, s);
    if den.abs() < 1e-6 * (r.length() * s.length()).max(1e-6) {
        return None;
    }
    Some((cross(c - a, s) / den, cross(c - a, r) / den))
}

pub fn in_polygon(p: Vec2, poly: &[Vec2]) -> bool {
    let mut inside = false;
    let mut j = poly.len() - 1;
    for i in 0..poly.len() {
        let (a, b) = (poly[i], poly[j]);
        if (a.y > p.y) != (b.y > p.y) && p.x < (b.x - a.x) * (p.y - a.y) / (b.y - a.y) + a.x {
            inside = !inside;
        }
        j = i;
    }
    inside
}

/// Polyline parameterised by arc length.
pub struct Path2 {
    pub pts: Vec<Vec2>,
    cum: Vec<f32>,
}

impl Path2 {
    pub fn new(mut pts: Vec<Vec2>) -> Self {
        pts.dedup_by(|a, b| a.distance_squared(*b) < 1e-6);
        let mut cum = vec![0.0];
        for w in pts.windows(2) {
            cum.push(cum.last().unwrap() + w[0].distance(w[1]));
        }
        Path2 { pts, cum }
    }

    pub fn len(&self) -> f32 {
        *self.cum.last().unwrap()
    }

    pub fn is_empty(&self) -> bool {
        self.pts.len() < 2
    }

    /// Position and unit heading at distance `s`.
    pub fn at(&self, s: f32) -> (Vec2, Vec2) {
        if self.pts.len() < 2 {
            return (self.pts[0], Vec2::X);
        }
        let i = self.cum.partition_point(|&c| c <= s).clamp(1, self.pts.len() - 1);
        let (a, b) = (self.pts[i - 1], self.pts[i]);
        let l = (self.cum[i] - self.cum[i - 1]).max(1e-6);
        let t = ((s - self.cum[i - 1]) / l).clamp(0.0, 1.0);
        (a.lerp(b, t), (b - a) / l)
    }

    /// Evenly spaced copy with steps of about `step`, keeping both ends.
    pub fn resampled(&self, step: f32) -> Vec<Vec2> {
        let n = (self.len() / step).round().max(1.0) as usize;
        (0..=n).map(|i| self.at(self.len() * i as f32 / n as f32).0).collect()
    }
}

/// Corner-cutting smoothing that keeps both ends.
pub fn chaikin(pts: &[Vec2], rounds: usize) -> Vec<Vec2> {
    let mut p = pts.to_vec();
    for _ in 0..rounds {
        if p.len() < 3 {
            break;
        }
        let mut q = vec![p[0]];
        for (i, w) in p.windows(2).enumerate() {
            if i > 0 {
                q.push(w[0].lerp(w[1], 0.25));
            }
            if i + 2 < p.len() {
                q.push(w[0].lerp(w[1], 0.75));
            }
        }
        q.push(*p.last().unwrap());
        p = q;
    }
    p
}

/// Oriented rectangle. `u` is the local x axis, `right(u)` the local y axis.
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub struct Obb {
    pub center: Vec2,
    pub half: Vec2,
    pub u: Vec2,
}

impl Obb {
    pub fn v(&self) -> Vec2 {
        right(self.u)
    }

    /// World position of local coordinates.
    pub fn at(&self, x: f32, y: f32) -> Vec2 {
        self.center + self.u * x + self.v() * y
    }

    pub fn local(&self, p: Vec2) -> Vec2 {
        let d = p - self.center;
        vec2(d.dot(self.u), d.dot(self.v()))
    }

    pub fn corners(&self) -> [Vec2; 4] {
        let h = self.half;
        [self.at(-h.x, -h.y), self.at(h.x, -h.y), self.at(h.x, h.y), self.at(-h.x, h.y)]
    }

    pub fn grown(&self, m: f32) -> Obb {
        Obb { half: self.half + Vec2::splat(m), ..*self }
    }

    pub fn overlaps(&self, o: &Obb) -> bool {
        let d = o.center - self.center;
        for axis in [self.u, self.v(), o.u, o.v()] {
            let reach = |b: &Obb| b.half.x * b.u.dot(axis).abs() + b.half.y * b.v().dot(axis).abs();
            if d.dot(axis).abs() >= reach(self) + reach(o) {
                return false;
            }
        }
        true
    }

    pub fn distance(&self, p: Vec2) -> f32 {
        let q = self.local(p).abs() - self.half;
        q.max(Vec2::ZERO).length()
    }

    pub fn segment_distance(&self, a: Vec2, b: Vec2) -> f32 {
        let c = self.corners();
        if self.distance(a) == 0.0 || self.distance(b) == 0.0 {
            return 0.0;
        }
        let mut best = self.distance(a).min(self.distance(b));
        for i in 0..4 {
            let (p, q) = (c[i], c[(i + 1) % 4]);
            if let Some((t, u)) = line_hit(a, b, p, q) {
                if (0.0..=1.0).contains(&t) && (0.0..=1.0).contains(&u) {
                    return 0.0;
                }
            }
            best = best.min(point_segment(p, a, b).0);
        }
        best
    }
}

/// Uniform hash grid over axis-aligned boxes.
pub struct Grid<T> {
    cell: f32,
    items: Vec<T>,
    map: HashMap<(i32, i32), Vec<u32>>,
}

impl<T> Grid<T> {
    pub fn new(cell: f32) -> Self {
        Grid { cell, items: Vec::new(), map: HashMap::new() }
    }

    fn cells(&self, lo: Vec2, hi: Vec2) -> impl Iterator<Item = (i32, i32)> {
        let (a, b) = ((lo / self.cell).floor(), (hi / self.cell).floor());
        (a.y as i32..=b.y as i32).flat_map(move |y| (a.x as i32..=b.x as i32).map(move |x| (x, y)))
    }

    pub fn insert(&mut self, lo: Vec2, hi: Vec2, item: T) {
        let id = self.items.len() as u32;
        for c in self.cells(lo, hi) {
            self.map.entry(c).or_default().push(id);
        }
        self.items.push(item);
    }

    /// Every item whose box may touch the circle. Items can repeat.
    pub fn near(&self, p: Vec2, r: f32) -> impl Iterator<Item = &T> {
        let r = Vec2::splat(r);
        self.cells(p - r, p + r)
            .filter_map(|c| self.map.get(&c))
            .flatten()
            .map(|&i| &self.items[i as usize])
    }
}
