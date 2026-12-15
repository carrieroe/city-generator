//! Street layouts inside cities and villages.
//!
//! Every layout is a lattice whose neighbours are joined by streets, so it is planar and
//! connected by construction. Streets are then thinned out around a spanning tree.

use crate::geom::right;
use crate::network::RoadClass;
use crate::noise::noise;
use crate::plan::Plan;
use crate::rng::Rng;
use crate::settlement::{Settlement, SettlementKind, StreetPlan};
use crate::terrain::Terrain;
use glam::{vec2, Vec2};
use std::collections::HashMap;
use std::f32::consts::TAU;

struct Layout<'a> {
    s: &'a Settlement,
    terrain: &'a Terrain,
    seed: u32,
    warp: f32,
    warp_scale: f32,
}

impl Layout<'_> {
    /// Bends the lattice so streets curve a little.
    fn warp(&self, p: Vec2) -> Vec2 {
        let q = p / self.warp_scale;
        p + vec2(noise(self.seed, q.x, q.y), noise(self.seed ^ 0xABCD, q.x, q.y)) * self.warp
    }

    /// Irregular town boundary that also avoids lakes and cliffs.
    fn inside(&self, p: Vec2) -> bool {
        let d = p - self.s.center;
        let dir = d.normalize_or_zero() * 1.4;
        let reach = self.s.radius * (0.88 + 0.22 * noise(self.seed ^ 0x55, dir.x + 9.0, dir.y));
        let close = d.length() < self.s.radius * 0.3;
        d.length() < reach.min(self.s.radius)
            && self.terrain.contains(p, 35.0)
            && (close
                || (self.terrain.height(p) > self.terrain.water + 1.5
                    && self.terrain.slope(p) < 0.28))
    }
}

/// Adds the streets of one settlement to the plan. Returns false if it had no room.
pub fn build(plan: &mut Plan, s: &mut Settlement, terrain: &Terrain, seed: u64) -> bool {
    let mut rng = Rng::new(seed, 1000 + s.id as u64);
    let city = s.kind == SettlementKind::City;
    let layout = Layout {
        s,
        terrain,
        seed: rng.next_u64() as u32,
        warp: if city { rng.range(6.0, 16.0) } else { 20.0 },
        warp_scale: if city { 420.0 } else { 230.0 },
    };
    let mut links: Vec<(usize, usize, RoadClass, Vec<Vec2>)> = Vec::new();
    let mut pts: Vec<Vec2> = Vec::new();
    // Tight or awkward sites can leave too few streets; try again with another layout.
    for _ in 0..12 {
        pts.clear();
        links.clear();
        match s.plan {
            StreetPlan::Radial => radial(&layout, &mut rng, &mut pts, &mut links),
            _ => lattice(&layout, &mut rng, &mut pts, &mut links),
        }
        if links.len() >= 12 {
            break;
        }
    }

    // Keep a random spanning tree that favours big roads, then drop some of the rest.
    let mut order: Vec<usize> = (0..links.len()).collect();
    let keys: Vec<f32> = links.iter().map(|l| rng.f() - l.2 as i32 as f32 * 10.0).collect();
    order.sort_by(|&a, &b| keys[a].total_cmp(&keys[b]));
    let mut root: Vec<usize> = (0..pts.len()).collect();
    fn find(root: &mut [usize], mut i: usize) -> usize {
        while root[i] != i {
            root[i] = root[root[i]];
            i = root[i];
        }
        i
    }
    let mut degree = vec![0; pts.len()];
    for l in &links {
        degree[l.0] += 1;
        degree[l.1] += 1;
    }
    let drop = if city { rng.range(0.06, 0.2) } else { 0.34 };
    let mut kept = Vec::new();
    for i in order {
        let (a, b, class, _) = &links[i];
        let (ra, rb) = (find(&mut root, *a), find(&mut root, *b));
        let tree = ra != rb;
        root[ra] = rb;
        // In cities, avoid making dead ends most of the time.
        let dead_end = degree[*a].min(degree[*b]) <= 2 && city && !rng.chance(0.2);
        if !tree && *class < RoadClass::Avenue && !dead_end && rng.chance(drop) {
            degree[*a] -= 1;
            degree[*b] -= 1;
        } else {
            kept.push(i);
        }
    }
    kept.sort_unstable();

    // Only the largest connected part survives.
    let mut size: HashMap<usize, usize> = HashMap::new();
    for i in 0..pts.len() {
        *size.entry(find(&mut root, i)).or_default() += 1;
    }
    let Some((&main, &count)) = size.iter().max_by_key(|(r, n)| (**n, **r)) else { return false };
    if count < 3 {
        return false;
    }
    let mut ids = vec![usize::MAX; pts.len()];
    for i in 0..pts.len() {
        if find(&mut root, i) == main {
            ids[i] = plan.add_node(pts[i], Some(s.id));
        }
    }
    for i in kept {
        let (a, b, class, line) = &links[i];
        if ids[*a] != usize::MAX {
            plan.add_edge(ids[*a], ids[*b], *class, line.clone(), Some(s.id));
        }
    }
    s.center_node = ids
        .iter()
        .copied()
        .filter(|&i| i != usize::MAX)
        .min_by(|&a, &b| {
            let d = |i: usize| plan.nodes[i].p.distance(s.center);
            d(a).total_cmp(&d(b))
        })
        .unwrap();
    plan.nodes[s.center_node].keep = true;
    true
}

type Links = Vec<(usize, usize, RoadClass, Vec<Vec2>)>;

fn lattice(l: &Layout, rng: &mut Rng, pts: &mut Vec<Vec2>, links: &mut Links) {
    let city = l.s.kind == SettlementKind::City;
    let r = l.s.radius;
    let angle = rng.range(0.0, TAU);
    let ax = vec2(angle.cos(), angle.sin());
    let az = right(ax);
    let mut lines = |lo: f32, hi: f32| {
        let mut v = vec![0.0];
        let mut x = 0.0;
        while x < r {
            x += rng.range(lo, hi);
            v.push(x);
        }
        let mut left = Vec::new();
        x = 0.0;
        while x < r {
            x += rng.range(lo, hi);
            left.push(-x);
        }
        let offset = left.len() as i32;
        left.reverse();
        left.extend(v);
        (left, offset)
    };
    let (xs, x0) = if city { lines(72.0, 104.0) } else { lines(68.0, 100.0) };
    let (zs, z0) = if city { lines(92.0, 148.0) } else { lines(72.0, 120.0) };
    let every = rng.int(3, 4);
    let every_z = rng.int(2, 3);
    let place = |x: f32, z: f32| l.warp(l.s.center + ax * x + az * z);

    let mut ids: HashMap<(i32, i32), usize> = HashMap::new();
    for (j, &z) in zs.iter().enumerate() {
        for (i, &x) in xs.iter().enumerate() {
            let p = place(x, z);
            if l.inside(p) {
                ids.insert((i as i32, j as i32), pts.len());
                pts.push(p);
            }
        }
    }
    let class = |main: i32, along: i32, mid: Vec2| {
        if city {
            let t = mid.distance(l.s.center) / r;
            if main.rem_euclid(along) == 0 {
                RoadClass::Avenue
            } else if t < 0.62 {
                RoadClass::Street
            } else {
                RoadClass::Lane
            }
        } else if main == 0 {
            RoadClass::Street
        } else {
            RoadClass::Lane
        }
    };
    for j in 0..zs.len() as i32 {
        for i in 0..xs.len() as i32 {
            let Some(&a) = ids.get(&(i, j)) else { continue };
            for (di, dj) in [(1, 0), (0, 1)] {
                let Some(&b) = ids.get(&(i + di, j + dj)) else { continue };
                let (p, q) = (
                    vec2(xs[i as usize], zs[j as usize]),
                    vec2(xs[(i + di) as usize], zs[(j + dj) as usize]),
                );
                let line: Vec<Vec2> = (0..=6)
                    .map(|k| {
                        let m = p.lerp(q, k as f32 / 6.0);
                        place(m.x, m.y)
                    })
                    .collect();
                let c = if di == 1 {
                    class(j - z0, every_z, line[3])
                } else {
                    class(i - x0, every, line[3])
                };
                links.push((a, b, c, line));
            }
        }
    }
}

fn radial(l: &Layout, rng: &mut Rng, pts: &mut Vec<Vec2>, links: &mut Links) {
    let turn = rng.range(0.0, TAU);
    let spokes0 = rng.int(5, 6) as usize;
    let place = |r: f32, a: f32| l.warp(l.s.center + vec2((a + turn).cos(), (a + turn).sin()) * r);
    let center = pts.len();
    pts.push(place(0.0, 0.0));
    let (mut r, mut n, mut ring) = (0.0, spokes0, 0);
    let mut prev: Vec<Option<usize>> = Vec::new();
    let mut prev_r = 0.0;
    loop {
        r += if ring == 0 { rng.range(105.0, 120.0) } else { rng.range(80.0, 112.0) };
        if r > l.s.radius {
            break;
        }
        ring += 1;
        let split = ring > 1 && TAU * r / n as f32 > 175.0;
        if split {
            n *= 2;
        }
        let ids: Vec<Option<usize>> = (0..n)
            .map(|k| {
                let p = place(r, k as f32 * TAU / n as f32);
                l.inside(p).then(|| {
                    pts.push(p);
                    pts.len() - 1
                })
            })
            .collect();
        let outer = r / l.s.radius > 0.66;
        let ring_class = match ring % 3 {
            2 => RoadClass::Avenue,
            _ if outer => RoadClass::Lane,
            _ => RoadClass::Street,
        };
        for k in 0..n {
            let a = k as f32 * TAU / n as f32;
            if let (Some(i), Some(j)) = (ids[k], ids[(k + 1) % n]) {
                let line = (0..=10)
                    .map(|m| place(r, a + TAU / n as f32 * m as f32 / 10.0))
                    .collect();
                links.push((i, j, ring_class, line));
            }
            let inner = if ring == 1 {
                Some(center)
            } else if split {
                (k % 2 == 0).then(|| prev[k / 2]).flatten()
            } else {
                prev[k]
            };
            if let (Some(i), Some(j)) = (inner, ids[k]) {
                // Alternate spokes are avenues; they keep that rank as the rings split.
                let main = k * spokes0 % n == 0 && (k * spokes0 / n) % 2 == 0;
                let class = match (main, outer) {
                    (true, _) => RoadClass::Avenue,
                    (_, true) => RoadClass::Lane,
                    _ => RoadClass::Street,
                };
                let line =
                    (0..=4).map(|m| place(prev_r + (r - prev_r) * m as f32 / 4.0, a)).collect();
                links.push((i, j, class, line));
            }
        }
        prev = ids;
        prev_r = r;
    }
}
