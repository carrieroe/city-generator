//! Buildings, car parks, parks and footpaths.
//!
//! Lots are laid out along road frontages. Anything that would overlap a road, junction,
//! park or another lot is rejected, so the same code works for every street layout.

use crate::geom::{flat, in_polygon, lift, right, Grid, Obb, Path2};
use crate::network::{RoadClass, RoadNetwork};
use crate::noise::noise;
use crate::rng::Rng;
use crate::settlement::{Settlement, SettlementKind};
use crate::terrain::{Pad, Terrain};
use glam::{vec2, Vec2, Vec3};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize, Hash)]
pub enum BuildingKind {
    Tower,
    Office,
    Apartments,
    Shop,
    House,
    Church,
    Supermarket,
    Warehouse,
    Barn,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Building {
    pub id: usize,
    pub kind: BuildingKind,
    pub settlement: Option<usize>,
    /// Footprint. The front faces local -y, toward the road.
    pub footprint: Obb,
    /// Ground-floor level.
    pub floor: f32,
    /// Bottom of the foundation, below the lowest ground around the building.
    pub base: f32,
    /// Wall height above the floor.
    pub height: f32,
    /// Road the building faces.
    pub edge: usize,
    /// Picks colours and details.
    pub style: u32,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Stall {
    pub pos: Vec3,
    /// Direction a car faces when driven in.
    pub heading: Vec2,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ParkingLot {
    pub id: usize,
    pub settlement: Option<usize>,
    pub pad: Pad,
    pub stalls: Vec<Stall>,
    /// Road that gives access, and the distance along it of the entrance.
    pub edge: usize,
    pub edge_distance: f32,
    /// Nearest lane to the entrance.
    pub lane: usize,
    /// Drivable centrelines. The first runs from the road into the lot and the others
    /// branch off it.
    pub aisles: Vec<Vec<Vec3>>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub enum PathKind {
    Park,
    /// Front walk of a house.
    Walk,
    Driveway,
    /// Unpaved track in the countryside.
    Trail,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Footpath {
    pub kind: PathKind,
    pub width: f32,
    pub points: Vec<Vec3>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Park {
    pub settlement: usize,
    /// Block outline along the road centrelines.
    pub outline: Vec<Vec2>,
    pub center: Vec2,
}

#[derive(Default)]
pub struct Lots {
    pub buildings: Vec<Building>,
    pub parking: Vec<ParkingLot>,
    pub parks: Vec<Park>,
    pub paths: Vec<Footpath>,
}

/// Collision index over roads, junctions and lots.
pub struct Space {
    roads: Grid<(Vec2, Vec2, f32)>,
    lots: Grid<Obb>,
}

impl Space {
    fn new(net: &RoadNetwork) -> Self {
        let mut roads = Grid::new(40.0);
        for s in net.strips() {
            let w = Vec2::splat(s.half_width);
            roads.insert(s.a.min(s.b) - w, s.a.max(s.b) + w, (s.a, s.b, s.half_width));
        }
        Space { roads, lots: Grid::new(40.0) }
    }

    fn hits_road(&self, o: &Obb) -> bool {
        self.roads
            .near(o.center, o.half.length())
            .any(|&(a, b, w)| o.segment_distance(a, b) < w + 0.25)
    }

    fn hits_lot(&self, o: &Obb) -> bool {
        self.lots.near(o.center, o.half.length()).any(|l| l.overlaps(o))
    }

    pub fn free_point(&self, p: Vec2, r: f32) -> bool {
        !self.lots.near(p, r).any(|l| l.distance(p) < r)
            && !self.roads.near(p, r).any(|&(a, b, w)| {
                crate::geom::point_segment(p, a, b).0 < w + r
            })
    }

    fn take(&mut self, o: Obb) {
        let c = o.corners();
        let lo = c.iter().copied().reduce(Vec2::min).unwrap();
        let hi = c.iter().copied().reduce(Vec2::max).unwrap();
        self.lots.insert(lo, hi, o);
    }
}

struct Spec {
    kind: BuildingKind,
    width: f32,
    depth: f32,
    setback: f32,
    gap: f32,
    height: f32,
    /// Depth of a customer car park between the road and the building.
    parking: f32,
}

/// What to build at a spot, by distance from the centre (`t`: 0 middle, 1 edge).
fn choose(rng: &mut Rng, site: &Settlement, t: f32, class: RoadClass, industry: f32) -> Spec {
    use BuildingKind::*;
    let spec = |kind, width, depth, setback, gap, height| Spec {
        kind,
        width,
        depth,
        setback,
        gap,
        height,
        parking: 0.0,
    };
    let house = |rng: &mut Rng| {
        let floors = if rng.chance(0.55) { 2.0 } else { 1.0 };
        spec(
            House,
            rng.range(8.0, 13.0),
            rng.range(7.5, 10.0),
            rng.range(4.5, 8.0),
            rng.range(3.0, 8.0),
            0.4 + 2.8 * floors,
        )
    };
    if site.kind == SettlementKind::Village {
        return match () {
            _ if t < 0.35 && class == RoadClass::Street && rng.chance(0.5) => {
                spec(Shop, rng.range(9.0, 15.0), rng.range(9.0, 12.0), 1.0, 1.5, 6.4)
            }
            _ if t > 0.7 && rng.chance(0.10) => {
                spec(Barn, rng.range(12.0, 16.0), rng.range(18.0, 26.0), 9.0, 8.0, 5.0)
            }
            _ => house(rng),
        };
    }
    let big = site.radius / 700.0;
    let avenue = class == RoadClass::Avenue;
    if t < 0.24 {
        let storeys = (rng.range(6.0, 13.0) + 22.0 * big * rng.f().powi(2)) * (1.25 - t * 2.0);
        spec(Tower, rng.range(20.0, 32.0), rng.range(18.0, 27.0), 1.0, 2.0, storeys * 3.5)
    } else if t < 0.52 {
        let storeys = rng.int(3, 7) as f32;
        let kind = if rng.chance(0.4) { Office } else { Apartments };
        spec(kind, rng.range(15.0, 28.0), rng.range(12.0, 17.0), 1.2, 1.0, storeys * 3.2 + 1.0)
    } else if industry > 0.18 && t > 0.6 {
        let w = rng.range(28.0, 52.0);
        spec(Warehouse, w, rng.range(22.0, 34.0), 8.0, 8.0, rng.range(7.0, 11.0))
    } else if avenue && rng.chance(0.25) {
        Spec {
            parking: rng.range(26.0, 36.0),
            ..spec(Supermarket, rng.range(38.0, 52.0), rng.range(22.0, 30.0), 1.0, 5.0, 7.0)
        }
    } else if rng.chance(if avenue { 0.55 } else { 0.28 } * (1.25 - t)) {
        let storeys = rng.int(2, 4) as f32;
        let kind = if avenue && rng.chance(0.5) { Shop } else { Apartments };
        spec(kind, rng.range(12.0, 22.0), rng.range(10.0, 14.0), 2.0, 2.5, storeys * 3.2)
    } else {
        house(rng)
    }
}

/// Spot along a road where a lot can attach.
struct Frontage {
    edge: usize,
    distance: f32,
    /// Outer edge of the pavement.
    point: Vec2,
    /// Local x axis of lots here; `right(u)` points away from the road.
    u: Vec2,
    /// +1 on the right-hand side of the road's forward direction.
    side: f32,
}

impl Frontage {
    fn rect(&self, width: f32, depth: f32, setback: f32) -> Obb {
        Obb {
            center: self.point + right(self.u) * (setback + depth * 0.5),
            half: vec2(width, depth) * 0.5,
            u: self.u,
        }
    }
}

struct Builder<'a> {
    net: &'a RoadNetwork,
    terrain: &'a mut Terrain,
    space: Space,
    out: Lots,
    rng: Rng,
}

pub fn build(
    net: &RoadNetwork,
    sites: &[Settlement],
    terrain: &mut Terrain,
    seed: u64,
) -> (Lots, Space) {
    let mut b = Builder {
        net,
        space: Space::new(net),
        terrain,
        out: Lots::default(),
        rng: Rng::new(seed, 3),
    };
    for s in sites {
        b.parks(s);
    }
    for s in sites {
        b.landmarks(s);
        b.settlement(s, seed as u32);
    }
    b.farms();
    b.finish();
    (b.out, b.space)
}

impl Builder<'_> {
    fn path(&self, edge: usize) -> Path2 {
        Path2::new(self.net.edges[edge].points.iter().map(|p| flat(*p)).collect())
    }

    fn frontage(&self, edge: usize, path: &Path2, distance: f32, side: f32) -> Frontage {
        let c = self.net.edges[edge].class;
        let (p, d) = path.at(distance);
        let out = right(d) * side;
        let walk = c.sidewalk().max(1.2);
        Frontage {
            edge,
            distance,
            point: p + out * (c.half_width() + walk + 0.3),
            u: d * side,
            side,
        }
    }

    fn usable(&self, o: &Obb, max_relief: f32, parks: bool) -> bool {
        let c = o.corners();
        let hs = c.map(|p| self.terrain.height(p));
        let (lo, hi) = hs.iter().fold((f32::MAX, f32::MIN), |(a, b), &h| (a.min(h), b.max(h)));
        hi - lo < max_relief
            && lo > self.terrain.water + 0.6
            && c.iter().all(|&p| self.terrain.contains(p, 4.0))
            && !self.space.hits_road(o)
            && !self.space.hits_lot(o)
            && (!parks
                || !self.out.parks.iter().any(|k| {
                    k.center.distance_squared(o.center) < 250.0 * 250.0
                        && (in_polygon(o.center, &k.outline)
                            || c.iter().any(|&p| in_polygon(p, &k.outline)))
                }))
    }

    fn add_building(&mut self, f: &Frontage, s: &Spec, rect: Obb, site: Option<usize>) {
        self.space.take(rect.grown(0.4));
        self.out.buildings.push(Building {
            id: self.out.buildings.len(),
            kind: s.kind,
            settlement: site,
            footprint: rect,
            floor: 0.0,
            base: 0.0,
            height: s.height,
            edge: f.edge,
            style: self.rng.next_u64() as u32,
        });
        if s.kind == BuildingKind::House {
            let x = rect.half.x;
            for (kind, width, x) in
                [(PathKind::Driveway, 3.0, x - 1.8), (PathKind::Walk, 1.2, -x * 0.3)]
            {
                let a = rect.at(x, -rect.half.y);
                let b = rect.at(x, -rect.half.y - s.setback - 0.2);
                self.out.paths.push(Footpath {
                    kind,
                    width,
                    points: vec![lift(a, 0.0), lift(b, 0.0)],
                });
            }
        }
    }

    /// Lays out a car park whose front edge lies along the road.
    fn add_parking(&mut self, f: &Frontage, rect: Obb, site: Option<usize>) {
        let net = self.net;
        self.space.take(rect);
        let h = rect.half;
        let path = self.path(f.edge);
        let road_y = |x: f32| {
            let s = f.distance + x * f.side;
            crate::network::Path3::new(&net.edges[f.edge].points).at(s.clamp(0.0, path.len())).0.y
        };
        // Follow the road's slope along the front; tilt gently toward the ground behind.
        let (ya, yb) = (road_y(-h.x), road_y(h.x));
        let back = self.terrain.height(rect.at(0.0, h.y));
        let mid = road_y(0.0) + 0.15;
        let gv = ((back - mid) / (2.0 * h.y)).clamp(-0.04, 0.04);
        let pad = Pad { rect, h0: mid + gv * h.y, gu: (yb - ya) / (2.0 * h.x), gv };
        self.terrain.carve_pad(&pad);

        let on = |x: f32, y: f32| {
            let p = rect.at(x, y);
            lift(p, pad.height(p))
        };
        const MODULE: f32 = 16.5;
        const STALL: f32 = 2.6;
        let modules = (2.0 * h.x / MODULE).floor().max(1.0) as i32;
        let front = -h.y + 3.75;
        let rows = ((2.0 * h.y - 7.5 - 0.5) / STALL).floor() as i32;
        let mut aisles = vec![vec![
            lift(rect.at(0.0, -h.y - 1.5 - net.edges[f.edge].class.sidewalk()), road_y(0.0)),
            on(0.0, -h.y),
            on(0.0, front),
        ]];
        let mut stalls = Vec::new();
        let mut aisle_x = Vec::new();
        for m in 0..modules {
            let x = (m as f32 - (modules - 1) as f32 * 0.5) * MODULE;
            aisle_x.push(x);
            for r in 0..rows {
                let y = -h.y + 7.5 + (r as f32 + 0.5) * STALL;
                for side in [-1.0, 1.0] {
                    stalls.push(Stall { pos: on(x + side * 5.75, y), heading: rect.u * side });
                }
            }
        }
        if modules > 1 {
            aisles.push(vec![on(aisle_x[0], front), on(*aisle_x.last().unwrap(), front)]);
        }
        for &x in &aisle_x {
            aisles.push(vec![on(x, front), on(x, h.y - 1.0)]);
        }
        let e = &net.edges[f.edge];
        let lanes = if f.side > 0.0 { &e.lanes_forward } else { &e.lanes_backward };
        self.out.parking.push(ParkingLot {
            id: self.out.parking.len(),
            settlement: site,
            pad,
            stalls,
            edge: f.edge,
            edge_distance: f.distance,
            lane: *lanes.last().unwrap(),
            aisles,
        });
    }

    fn settlement(&mut self, site: &Settlement, seed: u32) {
        let mut edges: Vec<usize> = (0..self.net.edges.len())
            .filter(|&e| self.net.edges[e].settlement == Some(site.id))
            .collect();
        // Main roads pick their lots first.
        edges.sort_by_key(|&e| std::cmp::Reverse(self.net.edges[e].class));
        for e in edges {
            let edge = &self.net.edges[e];
            let path = self.path(e);
            let end = path.len() - edge.trim_to - 1.0;
            for side in [1.0, -1.0] {
                let mut s = edge.trim_from + 1.0;
                while s < end - 6.0 {
                    let here = path.at(s).0;
                    let t = here.distance(site.center) / site.radius;
                    let q = (here - site.center).normalize_or_zero() * 0.9;
                    let industry = noise(seed ^ site.id as u32, q.x + 4.5, q.y);
                    s += self.try_lot(site, e, &path, s, end, side, t, industry);
                }
            }
        }
    }

    /// Tries to fill the frontage starting at `s`; returns how far to advance.
    #[allow(clippy::too_many_arguments)]
    fn try_lot(
        &mut self,
        site: &Settlement,
        edge: usize,
        path: &Path2,
        s: f32,
        end: f32,
        side: f32,
        t: f32,
        industry: f32,
    ) -> f32 {
        let class = self.net.edges[edge].class;
        let id = Some(site.id);
        let city = site.kind == SettlementKind::City;
        let lot_chance = match () {
            _ if city && t < 0.6 => 0.10,
            _ if city => 0.03,
            _ if t < 0.4 => 0.05,
            _ => 0.0,
        };
        if self.rng.chance(lot_chance) {
            let modules = self.rng.int(1, 3) as f32;
            let (w, d) = (modules * 16.5 + 1.0, self.rng.range(24.0, 36.0));
            if s + w < end {
                let f = self.frontage(edge, path, s + w * 0.5, side);
                let rect = f.rect(w, d, 0.0);
                if self.usable(&rect, 5.0, true) {
                    self.add_parking(&f, rect, id);
                    return w + 1.0;
                }
            }
        }
        for attempt in 0..3 {
            let mut spec = choose(&mut self.rng, site, t, class, industry);
            if attempt == 2 {
                // Last resort: something small that fits leftover corners.
                let k = if city && t < 0.55 { BuildingKind::Shop } else { BuildingKind::House };
                spec = Spec {
                    kind: k,
                    width: 8.5,
                    depth: 8.0,
                    setback: if k == BuildingKind::Shop { 1.0 } else { 4.5 },
                    gap: 2.0,
                    height: 6.2,
                    parking: 0.0,
                };
            }
            if s + spec.width > end {
                continue;
            }
            let f = self.frontage(edge, path, s + spec.width * 0.5, side);
            if spec.parking > 0.0 {
                let lot = f.rect(spec.width, spec.parking, 0.0);
                let shop = f.rect(spec.width, spec.depth, spec.parking + spec.setback);
                if self.usable(&lot, 5.0, true) && self.usable(&shop, 6.0, true) {
                    self.add_parking(&f, lot, id);
                    self.add_building(&f, &spec, shop, id);
                    return spec.width + spec.gap;
                }
                continue;
            }
            let relief = if spec.height > 12.0 { 6.0 } else { 3.6 };
            for extra in [0.0, 2.0] {
                let rect = f.rect(spec.width, spec.depth, spec.setback + extra);
                if self.usable(&rect, relief, true) {
                    spec.setback += extra;
                    self.add_building(&f, &spec, rect, id);
                    return spec.width + spec.gap;
                }
            }
        }
        4.0
    }

    /// One church per village, near the middle.
    fn landmarks(&mut self, site: &Settlement) {
        if site.kind == SettlementKind::City && site.radius < 350.0 {
            return;
        }
        let mut edges: Vec<(f32, usize)> = self
            .net
            .edges
            .iter()
            .filter(|e| e.settlement == Some(site.id))
            .map(|e| (flat(e.points[e.points.len() / 2]).distance(site.center), e.id))
            .collect();
        edges.sort_by(|a, b| a.0.total_cmp(&b.0));
        let spec = Spec {
            kind: BuildingKind::Church,
            width: 11.0,
            depth: 25.0,
            setback: 5.0,
            gap: 0.0,
            height: 8.0,
            parking: 0.0,
        };
        for (_, e) in edges.into_iter().take(12) {
            let path = self.path(e);
            let edge = &self.net.edges[e];
            let mid = (edge.trim_from + path.len() - edge.trim_to) * 0.5;
            for side in [1.0, -1.0] {
                let f = self.frontage(e, &path, mid, side);
                let rect = f.rect(spec.width, spec.depth, spec.setback);
                if self.usable(&rect, 4.0, true) {
                    self.add_building(&f, &spec, rect, Some(site.id));
                    return;
                }
            }
        }
    }

    /// Farmsteads along country roads.
    fn farms(&mut self) {
        for e in 0..self.net.edges.len() {
            let edge = &self.net.edges[e];
            if edge.settlement.is_some() || edge.class != RoadClass::Country {
                continue;
            }
            let path = self.path(e);
            let end = path.len() - edge.trim_to - 30.0;
            let mut s = edge.trim_from + self.rng.range(40.0, 350.0);
            while s < end {
                let side = if self.rng.chance(0.5) { 1.0 } else { -1.0 };
                let f = self.frontage(e, &path, s, side);
                let spec = |kind, width, depth, setback, height| Spec {
                    kind,
                    width,
                    depth,
                    setback,
                    gap: 0.0,
                    height,
                    parking: 0.0,
                };
                let house = spec(BuildingKind::House, 11.0, 9.0, self.rng.range(12.0, 22.0), 6.0);
                let rect = f.rect(house.width, house.depth, house.setback);
                if self.usable(&rect, 2.5, false) {
                    let back = house.setback;
                    self.add_building(&f, &house, rect, None);
                    for shift in [-24.0, 24.0] {
                        let barn = spec(BuildingKind::Barn, 13.0, 22.0, back, 5.0);
                        let mut r = f.rect(barn.width, barn.depth, back + 2.0);
                        r.center += f.u * shift;
                        if self.usable(&r, 3.0, false) && self.rng.chance(0.75) {
                            self.add_building(&f, &barn, r, None);
                        }
                    }
                }
                s += self.rng.range(180.0, 700.0);
            }
        }
    }

    /// Turns some city blocks into parks with paths meeting in the middle.
    fn parks(&mut self, site: &Settlement) {
        let mut blocks = self.blocks(site.id);
        blocks.retain(|b| (3500.0..22000.0).contains(&area(b).abs()));
        if blocks.is_empty() {
            return;
        }
        let share = if site.kind == SettlementKind::City { 0.06 } else { 0.0 };
        let count = (blocks.len() as f32 * share).round().max(1.0) as usize;
        let mut tries = 0;
        let mut made: Vec<Vec2> = Vec::new();
        while made.len() < count && tries < 60 {
            tries += 1;
            let b = self.rng.pick(&blocks).clone();
            let c = centroid(&b);
            let dry = b.iter().all(|&p| self.terrain.height(p) > self.terrain.water + 1.0);
            if !dry || !in_polygon(c, &b) || made.iter().any(|m| m.distance(c) < 160.0) {
                continue;
            }
            if !self.space.free_point(c, 12.0) {
                continue;
            }
            made.push(c);
            // A path from the plaza to each side of the block.
            let ring = Path2::new(b.iter().copied().chain([b[0]]).collect());
            let n = (ring.len() / 75.0).round().clamp(3.0, 7.0) as usize;
            for k in 0..n {
                let goal = ring.at(ring.len() * (k as f32 + 0.5) / n as f32).0;
                let dir = (goal - c).normalize_or_zero();
                let mut len = 5.0;
                while len < c.distance(goal) && self.space.free_point(c + dir * len, 0.1) {
                    len += 0.5;
                }
                // Gentle S-curve.
                let sway = right(dir) * self.rng.range(-5.0, 5.0);
                let points = (0..=12)
                    .map(|i| {
                        let t = i as f32 / 12.0;
                        let wave = (t * std::f32::consts::TAU).sin();
                        lift(c + dir * (4.0 + (len - 4.0) * t) + sway * wave, 0.0)
                    })
                    .collect();
                self.out.paths.push(Footpath { kind: PathKind::Park, width: 2.4, points });
            }
            self.out.parks.push(Park { settlement: site.id, outline: b, center: c });
        }
    }

    /// Outlines of the areas enclosed by a settlement's streets.
    fn blocks(&self, site: usize) -> Vec<Vec<Vec2>> {
        let net = self.net;
        let ours = |e: usize| net.edges[e].settlement == Some(site);
        let mut seen = vec![[false; 2]; net.edges.len()];
        let mut out: Vec<Vec<Vec2>> = Vec::new();
        for start in (0..net.edges.len()).filter(|&e| ours(e)) {
            for dir in 0..2 {
                let (mut e, mut d) = (start, dir);
                let mut poly: Vec<Vec2> = Vec::new();
                while !seen[e][d] {
                    seen[e][d] = true;
                    let pts = net.edges[e].points.iter().map(|p| flat(*p));
                    let n = net.edges[e].points.len() - 1;
                    if d == 0 {
                        poly.extend(pts.take(n));
                    } else {
                        poly.extend(pts.rev().take(n));
                    }
                    // Leave by the next street around the junction.
                    let node = if d == 0 { net.edges[e].to } else { net.edges[e].from };
                    let arms = &net.nodes[node].arms;
                    let arrived = d == 1;
                    let i = arms.iter().position(|a| a.edge == e && a.at_start == arrived).unwrap();
                    let next = (1..=arms.len())
                        .map(|k| &arms[(i + k) % arms.len()])
                        .find(|a| ours(a.edge))
                        .unwrap();
                    e = next.edge;
                    d = if next.at_start { 0 } else { 1 };
                }
                if poly.len() > 3 {
                    out.push(poly);
                }
            }
        }
        // The outside face winds the other way and is the largest.
        let outer = out.iter().map(|p| area(p)).max_by(|a, b| a.abs().total_cmp(&b.abs()));
        if let Some(o) = outer {
            out.retain(|p| area(p).signum() != o.signum());
        }
        out
    }

    /// Fits everything to the final ground.
    fn finish(&mut self) {
        let t = &*self.terrain;
        for b in &mut self.out.buildings {
            let c = b.footprint.corners();
            let hs = c.map(|p| t.height(p));
            let front = (hs[0] + hs[1]) * 0.5;
            let lo = hs.iter().copied().fold(t.height(b.footprint.center), f32::min);
            let hi = hs.iter().copied().fold(f32::MIN, f32::max);
            b.floor = front.max(lo + (hi - lo) * 0.5) + 0.25;
            b.base = lo - 1.0;
        }
        for p in &mut self.out.paths {
            for q in &mut p.points {
                q.y = t.height(flat(*q));
            }
        }
    }
}

pub fn area(p: &[Vec2]) -> f32 {
    (0..p.len()).map(|i| crate::geom::cross(p[i], p[(i + 1) % p.len()])).sum::<f32>() * 0.5
}

fn centroid(p: &[Vec2]) -> Vec2 {
    let o = p[0];
    let (mut sum, mut total) = (Vec2::ZERO, 0.0);
    for i in 0..p.len() {
        let (a, b) = (p[i] - o, p[(i + 1) % p.len()] - o);
        let w = crate::geom::cross(a, b);
        sum += (a + b) * w / 3.0;
        total += w;
    }
    o + sum / total
}
