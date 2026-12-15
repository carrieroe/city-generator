//! The finished road network: 3D roads, junctions and their traffic control.
//!
//! The drivable lane graph built on top of this lives in `lanes.rs`.

use crate::geom::{cross, flat, lift, right, Path2};
use crate::lanes::{Connector, Lane};
use crate::plan::Plan;
use crate::planet::Gate;
use crate::rng::Rng;
use crate::settlement::{Settlement, SettlementKind};
use crate::terrain::{Strip, Terrain};
use glam::{Vec2, Vec3};
use serde::{Deserialize, Serialize};
use std::f32::consts::{PI, TAU};

/// Road types, ordered by importance.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug, Serialize, Deserialize, Hash)]
pub enum RoadClass {
    /// Narrow residential street.
    Lane,
    Street,
    /// Rural road between settlements.
    Country,
    /// Four-lane city road.
    Avenue,
    /// Four-lane rural road between cities.
    Highway,
}

impl RoadClass {
    pub fn lanes_per_side(self) -> usize {
        if self >= RoadClass::Avenue { 2 } else { 1 }
    }

    pub fn lane_width(self) -> f32 {
        match self {
            RoadClass::Lane => 2.9,
            RoadClass::Street => 3.3,
            RoadClass::Country => 3.5,
            RoadClass::Avenue => 3.3,
            RoadClass::Highway => 3.7,
        }
    }

    /// Centre reservation between the two directions.
    pub fn median(self) -> f32 {
        match self {
            RoadClass::Highway => 1.6,
            RoadClass::Avenue => 0.4,
            _ => 0.0,
        }
    }

    /// Half the paved width, kerb to centreline.
    pub fn half_width(self) -> f32 {
        let margin = match self {
            RoadClass::Lane => 0.2,
            RoadClass::Street => 0.5,
            RoadClass::Country => 0.6,
            RoadClass::Avenue => 0.4,
            RoadClass::Highway => 1.2,
        };
        self.lanes_per_side() as f32 * self.lane_width() + self.median() * 0.5 + margin
    }

    /// Width of the pavement on each side (zero on rural roads).
    pub fn sidewalk(self) -> f32 {
        match self {
            RoadClass::Lane => 1.6,
            RoadClass::Street => 2.4,
            RoadClass::Avenue => 3.4,
            _ => 0.0,
        }
    }

    pub fn speed_limit_kmh(self) -> f32 {
        match self {
            RoadClass::Lane => 30.0,
            RoadClass::Street => 40.0,
            RoadClass::Avenue => 50.0,
            RoadClass::Country => 80.0,
            RoadClass::Highway => 100.0,
        }
    }

    pub fn max_grade(self) -> f32 {
        match self {
            RoadClass::Lane => 0.15,
            RoadClass::Street => 0.13,
            RoadClass::Avenue => 0.10,
            RoadClass::Country => 0.10,
            RoadClass::Highway => 0.07,
        }
    }
}

/// Every signal plan shares this cycle length, in seconds.
pub const SIGNAL_CYCLE: f32 = 60.0;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SignalPhase {
    /// Roads whose approach to this junction is green in this phase.
    pub edges: Vec<usize>,
    /// Seconds into the cycle at which green begins.
    pub start: f32,
    pub green: f32,
    pub yellow: f32,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub enum Light {
    Green,
    Yellow,
    Red,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum Control {
    /// Turning circle at the end of a road.
    DeadEnd,
    /// Two roads joining end to end; nobody gives way.
    Through,
    /// `major` roads have priority, the others stop or yield.
    Priority { major: Vec<usize>, stop: bool },
    AllWayStop,
    Signals { offset: f32, phases: Vec<SignalPhase> },
    /// One-way ring; entering traffic yields.
    Roundabout { outer_radius: f32, inner_radius: f32 },
    /// The road carries on in the neighbouring tile, through `World::gates[gate]`.
    Border { gate: usize },
}

/// One road end at a junction.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Arm {
    pub edge: usize,
    /// True when the road starts here (`edge.from` is this node).
    pub at_start: bool,
    /// Unit heading away from the junction at the mouth.
    pub dir: Vec2,
    /// Centre of the road where it meets the junction area.
    pub mouth: Vec3,
    /// Distance along the road from the node to the mouth.
    pub trim: f32,
}

impl Arm {
    pub fn angle(&self) -> f32 {
        self.dir.y.atan2(self.dir.x)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Node {
    pub id: usize,
    pub pos: Vec3,
    pub settlement: Option<usize>,
    pub control: Control,
    /// Sorted clockwise as seen from above.
    pub arms: Vec<Arm>,
}

impl Node {
    /// Signal state for a phase at a time in seconds.
    pub fn light(&self, phase: usize, time: f32) -> Light {
        let Control::Signals { offset, phases } = &self.control else { return Light::Green };
        let p = &phases[phase];
        let t = (time + offset - p.start).rem_euclid(SIGNAL_CYCLE);
        if t < p.green {
            Light::Green
        } else if t < p.green + p.yellow {
            Light::Yellow
        } else {
            Light::Red
        }
    }

    /// Radius of the circular part of the junction, if it has one.
    pub fn circle(&self) -> Option<f32> {
        match self.control {
            Control::Roundabout { outer_radius, .. } => Some(outer_radius),
            Control::DeadEnd => Some(DEAD_END_RADIUS),
            _ => None,
        }
    }

    pub fn is_border(&self) -> bool {
        matches!(self.control, Control::Border { .. })
    }

    /// Rough radius covering the whole paved junction.
    pub fn extent(&self) -> f32 {
        let arms = self.arms.iter().map(|a| a.trim).fold(0.0, f32::max);
        self.circle().unwrap_or(0.0).max(arms)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Edge {
    pub id: usize,
    pub from: usize,
    pub to: usize,
    pub class: RoadClass,
    pub settlement: Option<usize>,
    /// Centreline from node to node, about every 5 m. Junction areas are flat.
    pub points: Vec<Vec3>,
    pub length: f32,
    /// Length covered by the junction at each end.
    pub trim_from: f32,
    pub trim_to: f32,
    pub speed_limit_kmh: f32,
    /// Lanes running `from` -> `to`, innermost first.
    pub lanes_forward: Vec<usize>,
    /// Lanes running `to` -> `from`, innermost first.
    pub lanes_backward: Vec<usize>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct RoadNetwork {
    pub nodes: Vec<Node>,
    pub edges: Vec<Edge>,
    pub lanes: Vec<Lane>,
    pub connectors: Vec<Connector>,
}

pub const DEAD_END_RADIUS: f32 = 8.5;

/// Length of level road on each side of a border.
const GATE_LEVEL: f32 = 10.0;

/// 3D polyline sampling by arc length (measured in plan view).
pub struct Path3 {
    plan: Path2,
    y: Vec<f32>,
}

impl Path3 {
    pub fn new(pts: &[Vec3]) -> Self {
        let mut kept: Vec<Vec3> = Vec::with_capacity(pts.len());
        for &p in pts {
            if kept.last().map_or(true, |q| flat(*q).distance_squared(flat(p)) >= 1e-6) {
                kept.push(p);
            }
        }
        Path3 {
            plan: Path2::new(kept.iter().map(|p| flat(*p)).collect()),
            y: kept.iter().map(|p| p.y).collect(),
        }
    }

    pub fn len(&self) -> f32 {
        self.plan.len()
    }

    pub fn is_empty(&self) -> bool {
        self.plan.is_empty()
    }

    pub fn at(&self, s: f32) -> (Vec3, Vec2) {
        let (p, d) = self.plan.at(s);
        let mut acc = 0.0;
        for (i, w) in self.plan.pts.windows(2).enumerate() {
            let l = w[0].distance(w[1]);
            if s <= acc + l || i + 2 == self.plan.pts.len() {
                let t = ((s - acc) / l.max(1e-6)).clamp(0.0, 1.0);
                return (lift(p, self.y[i] + (self.y[i + 1] - self.y[i]) * t), d);
            }
            acc += l;
        }
        (lift(p, self.y[0]), d)
    }
}

impl RoadNetwork {
    pub fn arm_class(&self, arm: &Arm) -> RoadClass {
        self.edges[arm.edge].class
    }

    /// Turns the plan into roads: chooses junction types, sizes junctions and fits
    /// heights to the terrain within each road's maximum gradient.
    pub fn from_plan(
        plan: &Plan,
        sites: &[Settlement],
        gates: &[Gate],
        terrain: &Terrain,
        seed: u64,
    ) -> Self {
        let mut rng = Rng::new(seed, 2);
        let mut net = RoadNetwork::default();
        let adj = plan.adjacency();
        let mut ids = vec![usize::MAX; plan.nodes.len()];
        for (i, n) in plan.nodes.iter().enumerate().filter(|(i, _)| !adj[*i].is_empty()) {
            ids[i] = net.nodes.len();
            let ground = terrain.height(n.p).max(terrain.water + 2.0);
            net.nodes.push(Node {
                id: ids[i],
                pos: lift(n.p, n.gate.map_or(ground, |g| gates[g].height)),
                settlement: n.settlement,
                control: n.gate.map_or(Control::Through, |gate| Control::Border { gate }),
                arms: Vec::new(),
            });
        }
        let centers: Vec<usize> = sites.iter().map(|s| ids[s.center_node]).collect();
        let mut paths = Vec::new();
        for e in plan.edges.iter().filter(|e| e.alive) {
            let id = net.edges.len();
            let path = Path2::new(e.pts.clone());
            let (from, to) = (ids[e.a], ids[e.b]);
            for (node, at_start) in [(from, true), (to, false)] {
                net.nodes[node].arms.push(Arm {
                    edge: id,
                    at_start,
                    dir: arm_heading(&path, at_start, 15.0),
                    mouth: Vec3::ZERO,
                    trim: 0.0,
                });
            }
            net.edges.push(Edge {
                id,
                from,
                to,
                class: e.class,
                settlement: e.settlement,
                points: Vec::new(),
                length: path.len(),
                trim_from: 0.0,
                trim_to: 0.0,
                speed_limit_kmh: e.class.speed_limit_kmh(),
                lanes_forward: Vec::new(),
                lanes_backward: Vec::new(),
            });
            paths.push(path);
        }
        for i in 0..net.nodes.len() {
            net.nodes[i].arms.sort_by(|a, b| a.angle().total_cmp(&b.angle()));
            if !net.nodes[i].is_border() {
                net.nodes[i].control = net.choose_control(i, sites, &centers, &mut rng);
            }
        }
        net.size_junctions(&paths);
        net.fit_heights(&paths, terrain);
        net.build_lanes();
        net
    }

    /// Clockwise gap from arm `i` to the next arm.
    fn gap(&self, node: usize, i: usize) -> f32 {
        let arms = &self.nodes[node].arms;
        if arms.len() == 1 {
            return TAU;
        }
        (arms[(i + 1) % arms.len()].angle() - arms[i].angle()).rem_euclid(TAU)
    }

    /// Outer radius for a roundabout at this node, if one fits.
    fn roundabout_radius(&self, node: usize, base: f32) -> Option<f32> {
        let arms = &self.nodes[node].arms;
        let around: f32 =
            arms.iter().map(|a| 2.0 * self.arm_class(a).half_width() + 7.0).sum::<f32>();
        let r = base.max(around / TAU);
        let fits = (0..arms.len()).all(|i| {
            let e = &self.edges[arms[i].edge];
            self.gap(node, i) > 0.66 && e.length > 2.0 * r + 34.0 && e.from != e.to
        });
        fits.then_some(r)
    }

    fn choose_control(
        &self,
        node: usize,
        sites: &[Settlement],
        centers: &[usize],
        rng: &mut Rng,
    ) -> Control {
        let n = &self.nodes[node];
        let arms = &n.arms;
        if arms.len() == 1 {
            return Control::DeadEnd;
        }
        if arms.len() == 2 {
            return Control::Through;
        }
        let class = |i: usize| self.arm_class(&arms[i]);
        let big = (0..arms.len()).filter(|&i| class(i) >= RoadClass::Avenue).count();
        let is_center = centers.contains(&node);
        let site = n.settlement.map(|s| &sites[s]);
        let city = site.is_some_and(|s| s.kind == SettlementKind::City);
        // Distance from the town centre, 0 in the middle and 1 at the edge.
        let t = site.map_or(1.0, |s| flat(n.pos).distance(s.center) / s.radius);
        let (round_chance, base) = match site {
            None if arms.len() > 3 => (0.8, 22.0),
            None => (0.45, 21.0),
            Some(_) if is_center => (if city { 1.0 } else { 0.5 }, if city { 22.0 } else { 14.0 }),
            Some(_) if city && big >= 3 => (0.30, 20.0),
            Some(_) if city => (0.04, 15.0),
            Some(_) => (0.06, 13.5),
        };
        if arms.len() > 4 || rng.chance(round_chance) {
            if let Some(outer) = self.roundabout_radius(node, base) {
                let ring = if big > 0 { 8.0 } else { 6.5 };
                return Control::Roundabout { outer_radius: outer, inner_radius: outer - ring };
            }
        }
        let signal_chance = match site {
            None => if big >= 2 { 0.7 } else { 0.0 },
            Some(_) if !city => 0.0,
            Some(_) if big >= 3 => 1.0,
            Some(_) if big == 2 => 0.75 - 0.45 * t,
            Some(_) => 0.35 - 0.6 * t,
        };
        if arms.len() > 4 || rng.chance(signal_chance) {
            return self.signal_plan(node, rng);
        }
        // Give priority to the most important, straightest pair of roads.
        let mut best = (f32::MIN, 0, 1);
        for i in 0..arms.len() {
            for j in i + 1..arms.len() {
                let rank = class(i).min(class(j)) as i32 as f32;
                let score = rank * 2.0 - arms[i].dir.dot(arms[j].dir);
                if score > best.0 {
                    best = (score, i, j);
                }
            }
        }
        let (_, i, j) = best;
        let uniform = (1..arms.len()).all(|k| class(k) == class(0));
        if arms.len() == 4 && uniform && rng.chance(0.6) {
            return Control::AllWayStop;
        }
        Control::Priority {
            major: vec![arms[i].edge, arms[j].edge],
            stop: rng.chance(0.5),
        }
    }

    /// Opposite roads share a phase; the cycle is split between the phases.
    fn signal_plan(&self, node: usize, rng: &mut Rng) -> Control {
        let arms = &self.nodes[node].arms;
        let mut left: Vec<usize> = (0..arms.len()).collect();
        let mut groups: Vec<Vec<usize>> = Vec::new();
        while let Some(i) = left.first().copied() {
            left.remove(0);
            let opposite = left
                .iter()
                .copied()
                .filter(|&j| arms[i].dir.dot(arms[j].dir) < -0.75)
                .min_by(|&a, &b| {
                    arms[i].dir.dot(arms[a].dir).total_cmp(&arms[i].dir.dot(arms[b].dir))
                });
            let mut g = vec![arms[i].edge];
            if let Some(j) = opposite {
                left.retain(|&k| k != j);
                g.push(arms[j].edge);
            }
            groups.push(g);
        }
        let slot = SIGNAL_CYCLE / groups.len() as f32;
        let phases = groups
            .into_iter()
            .enumerate()
            .map(|(k, edges)| SignalPhase {
                edges,
                start: k as f32 * slot,
                green: slot - 5.0,
                yellow: 3.0,
            })
            .collect();
        Control::Signals { offset: rng.range(0.0, SIGNAL_CYCLE), phases }
    }

    /// Decides how far each junction reaches into its roads.
    fn size_junctions(&mut self, paths: &[Path2]) {
        for i in 0..self.nodes.len() {
            let n = &self.nodes[i];
            let k = n.arms.len();
            let half = |a: usize| self.arm_class(&n.arms[a]).half_width();
            let walk = |a: usize| self.arm_class(&n.arms[a]).sidewalk();
            let mut trims = vec![1.0f32; k];
            if n.is_border() {
                trims = vec![0.0; k];
            } else if let Some(r) = n.circle() {
                let flare = if k == 1 { 3.0 } else { 6.0 };
                trims = vec![r + flare; k];
            } else {
                for a in 0..k {
                    let b = (a + 1) % k;
                    let gap = self.gap(i, a);
                    let corner = walk(a).max(walk(b)) + 3.0;
                    let (wa, wb) = (half(a), half(b));
                    let (ta, tb) = if gap < 2.6 {
                        let (s, c) = (gap.sin().max(0.2), gap.cos());
                        ((wa * c + wb) / s + corner, (wb * c + wa) / s + corner)
                    } else {
                        // Nearly straight or an outside bend: only tapers are needed.
                        let taper = if k == 2 { 2.0 + (wa - wb).abs() * 2.0 } else { 3.0 };
                        (taper, taper)
                    };
                    trims[a] = trims[a].max(ta.min(48.0));
                    trims[b] = trims[b].max(tb.min(48.0));
                }
            }
            for (a, &t) in trims.iter().enumerate() {
                self.nodes[i].arms[a].trim = t;
                let arm = self.nodes[i].arms[a].clone();
                let e = &mut self.edges[arm.edge];
                if arm.at_start {
                    e.trim_from = t;
                } else {
                    e.trim_to = t;
                }
            }
        }
        // Keep some road between junctions on very short edges.
        for e in &mut self.edges {
            let room = (e.length - 6.0).max(e.length * 0.5);
            let used = e.trim_from + e.trim_to;
            if used > room {
                e.trim_from *= room / used;
                e.trim_to *= room / used;
            }
        }
        for n in &mut self.nodes {
            for arm in &mut n.arms {
                let e = &self.edges[arm.edge];
                let path = &paths[arm.edge];
                let (s, sign) = if arm.at_start {
                    arm.trim = e.trim_from;
                    (arm.trim, 1.0)
                } else {
                    arm.trim = e.trim_to;
                    (path.len() - arm.trim, -1.0)
                };
                let (p, d) = path.at(s);
                arm.dir = d * sign;
                arm.mouth = lift(p, n.pos.y);
            }
            n.arms.sort_by(|a, b| {
                let f = |x: &Arm| {
                    let d = flat(x.mouth) - flat(n.pos);
                    d.y.atan2(d.x)
                };
                f(a).total_cmp(&f(b))
            });
        }
    }

    fn fit_heights(&mut self, paths: &[Path2], terrain: &Terrain) {
        // Start from locally averaged ground so junction pads sit well.
        for n in self.nodes.iter_mut().filter(|n| !n.is_border()) {
            let c = flat(n.pos);
            let r = n.extent().max(10.0);
            let mut sum = 0.0;
            for k in 0..8 {
                let a = k as f32 * PI / 4.0;
                sum += terrain.height(c + glam::vec2(a.cos(), a.sin()) * r);
            }
            n.pos.y = (sum / 8.0 * 0.6 + n.pos.y * 0.4).max(terrain.water + 2.0);
        }
        // Pull neighbours together until every road can stay within its gradient.
        for _ in 0..400 {
            let mut worst = 0.0f32;
            for e in &self.edges {
                let fixed = [e.from, e.to].map(|n| self.nodes[n].is_border());
                let level = fixed.iter().filter(|f| **f).count() as f32 * GATE_LEVEL;
                let run = (e.length - e.trim_from - e.trim_to - level).max(1.0);
                let limit = e.class.max_grade() * 0.92 * run;
                let diff = self.nodes[e.to].pos.y - self.nodes[e.from].pos.y;
                let excess = diff.abs() - limit;
                if excess > 0.0 && fixed != [true, true] {
                    worst = worst.max(excess);
                    // Border heights are agreed with the neighbour and stay put.
                    let (a, b) = match fixed {
                        [true, _] => (0.0, 1.0),
                        [_, true] => (1.0, 0.0),
                        _ => (0.5, 0.5),
                    };
                    let step = excess * diff.signum();
                    self.nodes[e.from].pos.y += step * a;
                    self.nodes[e.to].pos.y -= step * b;
                }
            }
            if worst < 0.01 {
                break;
            }
        }
        for (e, path) in self.edges.iter_mut().zip(paths) {
            let (ha, hb) = (self.nodes[e.from].pos.y, self.nodes[e.to].pos.y);
            // The last metres before a border are level, so both halves meet smoothly.
            let level = [e.from, e.to]
                .map(|n| if self.nodes[n].is_border() { GATE_LEVEL } else { 0.0 });
            let (s0, s1) = (e.trim_from, path.len() - e.trim_to);
            let run = s1 - s0;
            let n = (run / 5.0).ceil().max(2.0) as usize;
            let ds = run / n as f32;
            // Both ends stay where they are, even if that takes a slightly steeper road:
            // borders have to match the neighbouring tile.
            let usable = (run - level[0] - level[1] - ds).max(1.0);
            let g = e.class.max_grade().max((hb - ha).abs() / usable);
            let pos: Vec<Vec2> = (0..=n).map(|i| path.at(s0 + ds * i as f32).0).collect();
            let mut y: Vec<f32> =
                pos.iter().map(|&p| terrain.height(p).max(terrain.water + 2.0)).collect();
            // Smooth over about 40 m, then clamp to what the gradient allows.
            for _ in 0..24 {
                let q = y.clone();
                for i in 0..=n {
                    let (a, b) = (q[i.saturating_sub(1)], q[(i + 1).min(n)]);
                    y[i] = (a + 2.0 * q[i] + b) * 0.25;
                }
            }
            let reach = |y: &mut [f32]| {
                for (i, v) in y.iter_mut().enumerate() {
                    let s = ds * i as f32;
                    let sa = (s - level[0]).max(0.0) * g;
                    let sb = (run - s - level[1]).max(0.0) * g;
                    let lo = (ha - sa).max(hb - sb);
                    let hi = (ha + sa).min(hb + sb);
                    *v = if lo <= hi { v.clamp(lo, hi) } else { (lo + hi) * 0.5 };
                }
            };
            reach(&mut y);
            for i in 1..=n {
                y[i] = y[i].clamp(y[i - 1] - g * ds, y[i - 1] + g * ds);
            }
            for i in (0..n).rev() {
                y[i] = y[i].clamp(y[i + 1] - g * ds, y[i + 1] + g * ds);
            }
            for _ in 0..4 {
                let q = y.clone();
                for i in 1..n {
                    y[i] = (q[i - 1] + 2.0 * q[i] + q[i + 1]) * 0.25;
                }
            }
            reach(&mut y);
            let mut pts = vec![lift(path.at(0.0).0, ha)];
            // Keep the plan shape inside the junction too.
            pts.extend((1..3).map(|k| lift(path.at(s0 * k as f32 / 3.0).0, ha)));
            pts.extend(pos.iter().zip(&y).map(|(&p, &h)| lift(p, h)));
            pts.extend((1..3).map(|k| lift(path.at(s1 + e.trim_to * k as f32 / 3.0).0, hb)));
            pts.push(lift(path.at(path.len()).0, hb));
            e.points = pts;
            // Resampling a curve shortens it slightly; store the real length.
            e.length = Path3::new(&e.points).len();
        }
        for n in &mut self.nodes {
            for a in &mut n.arms {
                a.mouth.y = n.pos.y;
            }
        }
    }

    /// Points of the road between its two junctions.
    pub fn open_road(&self, edge: usize) -> &[Vec3] {
        let p = &self.edges[edge].points;
        &p[3..p.len() - 3]
    }

    /// Segments the terrain has to follow.
    pub fn strips(&self) -> Vec<Strip> {
        let mut out = Vec::new();
        for e in &self.edges {
            let w = e.class.half_width() + e.class.sidewalk().max(1.2);
            for p in e.points.windows(2) {
                out.push(Strip {
                    a: flat(p[0]),
                    b: flat(p[1]),
                    ha: p[0].y,
                    hb: p[1].y,
                    half_width: w,
                });
            }
        }
        for n in &self.nodes {
            let c = flat(n.pos);
            if n.is_border() {
                // Shape the ground a little way into the neighbouring tile as well.
                let e = self.arm_class(&n.arms[0]);
                out.push(Strip {
                    a: c,
                    b: c - n.arms[0].dir * 14.0,
                    ha: n.pos.y,
                    hb: n.pos.y,
                    half_width: e.half_width() + e.sidewalk().max(1.2),
                });
                continue;
            }
            let wide = n.arms.iter().map(|a| self.arm_class(a).sidewalk()).fold(1.2, f32::max);
            let r = match n.circle() {
                Some(r) => r + wide,
                None => n.extent() * 0.9,
            };
            out.push(Strip { a: c, b: c, ha: n.pos.y, hb: n.pos.y, half_width: r });
        }
        out
    }

    /// Whether a zebra crossing spans this arm.
    pub fn has_crossing(&self, node: &Node, arm: &Arm) -> bool {
        let e = &self.edges[arm.edge];
        let minor = match &node.control {
            Control::DeadEnd | Control::Through | Control::Border { .. } => false,
            Control::Priority { major, .. } => !major.contains(&arm.edge),
            _ => true,
        };
        minor && e.class.sidewalk() > 0.0 && e.length - e.trim_from - e.trim_to > 16.0
    }

    /// Distance from the junction mouth back to where vehicles must stop.
    pub fn stop_line(&self, node: &Node, arm: &Arm) -> f32 {
        if self.has_crossing(node, arm) { 4.8 } else { 0.4 }
    }

    /// Signed turn from entering along `a` to leaving along `b`; positive is right.
    pub fn turn_angle(a: &Arm, b: &Arm) -> f32 {
        let heading = -a.dir;
        cross(heading, b.dir).atan2(heading.dot(b.dir))
    }
}

/// Heading of a road leaving its start (or end), averaged over `reach` metres.
fn arm_heading(path: &Path2, at_start: bool, reach: f32) -> Vec2 {
    let r = reach.min(path.len() * 0.5);
    let (s0, s1) = if at_start { (0.0, r) } else { (path.len(), path.len() - r) };
    (path.at(s1).0 - path.at(s0).0).normalize_or_zero()
}

/// Kerb outline between two neighbouring arms, clockwise, with outward normals.
pub fn corner_outline(net: &RoadNetwork, node: &Node, i: usize) -> Vec<(Vec2, Vec2)> {
    let j = (i + 1) % node.arms.len();
    let (a, b) = (&node.arms[i], &node.arms[j]);
    let (wa, wb) = (net.arm_class(a).half_width(), net.arm_class(b).half_width());
    let p = flat(a.mouth) + right(a.dir) * wa;
    let q = flat(b.mouth) - right(b.dir) * wb;
    let c = flat(node.pos);
    let mut pts: Vec<Vec2> = Vec::new();
    let mut circle_used = false;
    if let Some(r) = node.circle() {
        let ang = |m: Vec3| (flat(m) - c).y.atan2((flat(m) - c).x);
        let open = |w: f32| ((w + 3.5) / r).min(0.9).asin();
        let gap = if i == j { TAU } else { (ang(b.mouth) - ang(a.mouth)).rem_euclid(TAU) };
        let a0 = ang(a.mouth) + open(wa);
        let sweep = gap - open(wa) - open(wb);
        if sweep > 0.03 {
            circle_used = true;
            let on = |t: f32| c + Vec2::from_angle(t) * r;
            let tangent = |t: f32| right(Vec2::from_angle(t));
            bend(&mut pts, p, -a.dir, on(a0), -tangent(a0));
            let steps = (sweep * r / 1.4).ceil() as usize;
            for k in 1..steps {
                pts.push(on(a0 + sweep * k as f32 / steps as f32));
            }
            bend(&mut pts, on(a0 + sweep), tangent(a0 + sweep), q, -b.dir);
        }
    }
    if !circle_used {
        bend(&mut pts, p, -a.dir, q, -b.dir);
    }
    pts.dedup_by(|x, y| x.distance_squared(*y) < 1e-4);
    let n = pts.len();
    (0..n)
        .map(|k| {
            let normal = if k == 0 {
                right(a.dir)
            } else if k == n - 1 {
                -right(b.dir)
            } else {
                -right((pts[k + 1] - pts[k - 1]).normalize_or_zero())
            };
            (pts[k], normal)
        })
        .collect()
}

/// Curve from `p` to `q`; `dp` and `dq` point from each end toward the bend.
fn bend(out: &mut Vec<Vec2>, p: Vec2, dp: Vec2, q: Vec2, dq: Vec2) {
    let span = p.distance(q);
    let ctrl = crate::geom::line_hit(p, p + dp, q, q + dq)
        .filter(|&(t, u)| t > 0.0 && u > 0.0 && t < span * 2.0 && u < span * 2.0)
        .map(|(t, _)| p + dp * t);
    const N: usize = 8;
    for k in 0..=N {
        let t = k as f32 / N as f32;
        out.push(match ctrl {
            Some(c) => p.lerp(c, t).lerp(c.lerp(q, t), t),
            None => p.lerp(q, t),
        });
    }
}
