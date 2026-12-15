//! Lane-level graph for vehicles.
//!
//! A vehicle drives along a [`Lane`], picks one of the lane's `next` [`Connector`]s to cross
//! the junction, and continues on `connector.to_lane`. Traffic drives on the right.
//!
//! - `lane.points` / `connector.points` are 3D paths to follow.
//! - `lane.left` / `lane.right` are neighbours going the same way, for lane changes.
//! - `connector.right_of_way` is the sign or signal facing the driver.
//! - `connector.yields_to` lists the movements that must be clear before entering.

use crate::geom::{flat, lift, line_hit, right};
use crate::network::{Arm, Control, Light, Path3, RoadNetwork};
use crate::plan::Visit;
use glam::{Vec2, Vec3};
use serde::{Deserialize, Serialize};
use std::collections::{BinaryHeap, HashMap};
use std::f32::consts::TAU;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Lane {
    pub id: usize,
    pub edge: usize,
    pub from_node: usize,
    pub to_node: usize,
    /// 0 is the lane nearest the middle of the road.
    pub index: usize,
    pub width: f32,
    pub speed_limit_kmh: f32,
    pub length: f32,
    /// Distance along the lane of the stop line before the next junction.
    pub stop_at: f32,
    /// Centre of the lane in driving direction.
    pub points: Vec<Vec3>,
    pub left: Option<usize>,
    pub right: Option<usize>,
    pub next: Vec<usize>,
    pub prev: Vec<usize>,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug, Serialize, Deserialize)]
pub enum Turn {
    Straight,
    Right,
    Left,
    UTurn,
}

#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub enum RightOfWay {
    Priority,
    Yield,
    Stop,
    /// Obey the junction's signal phase with this index.
    Signal(usize),
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Connector {
    pub id: usize,
    pub node: usize,
    pub from_lane: usize,
    pub to_lane: usize,
    pub turn: Turn,
    pub speed_limit_kmh: f32,
    pub length: f32,
    pub points: Vec<Vec3>,
    pub right_of_way: RightOfWay,
    /// Other movements through this junction whose paths cross or merge with this one.
    pub conflicts: Vec<usize>,
    /// The subset of `conflicts` that goes first.
    pub yields_to: Vec<usize>,
}

/// One instruction of a route.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub enum Step {
    Drive(usize),
    ChangeLane(usize),
    Cross(usize),
}

fn plan_length(p: &[Vec3]) -> f32 {
    p.windows(2).map(|w| w[0].distance(w[1])).sum()
}

fn bezier(p: Vec2, dp: Vec2, q: Vec2, dq: Vec2, n: usize) -> Vec<Vec2> {
    let h = p.distance(q) * 0.42;
    let (a, b) = (p + dp * h, q - dq * h);
    (0..=n)
        .map(|k| {
            let t = k as f32 / n as f32;
            let (x, y, z) = (p.lerp(a, t), a.lerp(b, t), b.lerp(q, t));
            x.lerp(y, t).lerp(y.lerp(z, t), t)
        })
        .collect()
}

impl RoadNetwork {
    pub(crate) fn build_lanes(&mut self) {
        for e in 0..self.edges.len() {
            let class = self.edges[e].class;
            let open = self.open_road(e).to_vec();
            for forward in [true, false] {
                let mut line = open.clone();
                if !forward {
                    line.reverse();
                }
                let n = class.lanes_per_side();
                let base = self.lanes.len();
                let edge = &self.edges[e];
                let (from, to) = if forward { (edge.from, edge.to) } else { (edge.to, edge.from) };
                for index in 0..n {
                    let offset =
                        class.median() * 0.5 + (index as f32 + 0.5) * class.lane_width();
                    let last = line.len() - 1;
                    let points: Vec<Vec3> = (0..=last)
                        .map(|i| {
                            // Use the junction arm's heading at the ends so lanes meet mouths.
                            let d = flat(line[(i + 1).min(last)] - line[i.saturating_sub(1)]);
                            let p = flat(line[i]) + right(d.normalize_or_zero()) * offset;
                            lift(p, line[i].y)
                        })
                        .collect();
                    self.lanes.push(Lane {
                        id: base + index,
                        edge: e,
                        from_node: from,
                        to_node: to,
                        index,
                        width: class.lane_width(),
                        speed_limit_kmh: class.speed_limit_kmh(),
                        length: plan_length(&points),
                        stop_at: 0.0,
                        points,
                        left: (index > 0).then(|| base + index - 1),
                        right: (index + 1 < n).then_some(base + index + 1),
                        next: Vec::new(),
                        prev: Vec::new(),
                    });
                }
                let ids = (base..base + n).collect();
                if forward {
                    self.edges[e].lanes_forward = ids;
                } else {
                    self.edges[e].lanes_backward = ids;
                }
            }
        }
        for n in 0..self.nodes.len() {
            self.connect_node(n);
        }
    }

    /// Lanes arriving at the junction through this arm, innermost first.
    pub fn lanes_in(&self, arm: &Arm) -> &[usize] {
        let e = &self.edges[arm.edge];
        if arm.at_start { &e.lanes_backward } else { &e.lanes_forward }
    }

    /// Lanes leaving the junction through this arm, innermost first.
    pub fn lanes_out(&self, arm: &Arm) -> &[usize] {
        let e = &self.edges[arm.edge];
        if arm.at_start { &e.lanes_forward } else { &e.lanes_backward }
    }

    fn connect_node(&mut self, node: usize) {
        let arms = self.nodes[node].arms.clone();
        let k = arms.len();
        let round = matches!(self.nodes[node].control, Control::Roundabout { .. });
        for arm in &arms {
            let border = self.nodes[node].is_border();
            let line = if border { 0.0 } else { self.stop_line(&self.nodes[node], arm) };
            for l in self.lanes_in(arm).to_vec() {
                self.lanes[l].stop_at = (self.lanes[l].length - line).max(0.0);
            }
        }
        if self.nodes[node].is_border() {
            return;
        }
        // (from arm, to arm, from lane, to lane, turn)
        let mut moves: Vec<(usize, usize, usize, usize, Turn)> = Vec::new();
        for i in 0..k {
            let ins = self.lanes_in(&arms[i]).to_vec();
            let n = ins.len();
            let mut reached = vec![false; n];
            for j in 0..k {
                if i == j && k > 1 && !round {
                    continue;
                }
                let outs = self.lanes_out(&arms[j]).to_vec();
                let m = outs.len();
                let angle = RoadNetwork::turn_angle(&arms[i], &arms[j]);
                let turn = if i == j {
                    Turn::UTurn
                } else if angle.abs() < 0.7 {
                    Turn::Straight
                } else if angle > 0.0 {
                    Turn::Right
                } else {
                    Turn::Left
                };
                let mut add = |a: usize, b: usize| {
                    reached[a] = true;
                    moves.push((i, j, ins[a], outs[b], turn));
                };
                match turn {
                    _ if k <= 2 => {
                        for a in 0..n.max(m) {
                            add(a.min(n - 1), a.min(m - 1));
                        }
                    }
                    Turn::Right => add(n - 1, m - 1),
                    Turn::Left | Turn::UTurn => add(0, 0),
                    Turn::Straight => {
                        for a in 0..n {
                            add(a, a.min(m - 1));
                        }
                    }
                }
            }
            // A lane with no legal move takes whatever its neighbour does.
            for a in 0..n {
                if !reached[a] {
                    let near = if a == 0 { 1.min(n - 1) } else { a - 1 };
                    let copy: Vec<_> = moves.iter().filter(|m| m.2 == ins[near]).copied().collect();
                    for (i, j, _, to, turn) in copy {
                        let outs = self.lanes_out(&arms[j]);
                        let to = outs.get(a).copied().unwrap_or(to);
                        moves.push((i, j, ins[a], to, turn));
                    }
                }
            }
        }
        // Every outgoing lane must be reachable without relying on a lane change.
        for j in 0..k {
            for (b, &out) in self.lanes_out(&arms[j]).iter().enumerate() {
                if moves.iter().any(|m| m.3 == out) {
                    continue;
                }
                let source = moves
                    .iter()
                    .filter(|m| m.1 == j && m.0 != j)
                    .min_by_key(|m| (m.4, (self.lanes[m.2].index as i32 - b as i32).abs()))
                    .copied();
                if let Some((i, _, from, _, turn)) = source {
                    moves.push((i, j, from, out, turn));
                }
            }
        }

        let first = self.connectors.len();
        for &(i, j, from, to, turn) in &moves {
            let points = self.connector_path(node, &arms[i], &arms[j], from, to, i == j);
            let id = self.connectors.len();
            let limit = self.lanes[from].speed_limit_kmh.min(self.lanes[to].speed_limit_kmh);
            let slow = match turn {
                _ if round => 30.0,
                Turn::Straight => limit,
                Turn::UTurn => 10.0,
                _ if k == 2 => 35.0,
                _ => 22.0,
            };
            let way = match &self.nodes[node].control {
                Control::DeadEnd | Control::Through | Control::Border { .. } => {
                    RightOfWay::Priority
                }
                Control::AllWayStop => RightOfWay::Stop,
                Control::Roundabout { .. } => RightOfWay::Yield,
                Control::Priority { major, stop } => {
                    if major.contains(&arms[i].edge) {
                        RightOfWay::Priority
                    } else if *stop {
                        RightOfWay::Stop
                    } else {
                        RightOfWay::Yield
                    }
                }
                Control::Signals { phases, .. } => RightOfWay::Signal(
                    phases.iter().position(|p| p.edges.contains(&arms[i].edge)).unwrap(),
                ),
            };
            self.connectors.push(Connector {
                id,
                node,
                from_lane: from,
                to_lane: to,
                turn,
                speed_limit_kmh: slow.min(limit),
                length: plan_length(&points),
                points,
                right_of_way: way,
                conflicts: Vec::new(),
                yields_to: Vec::new(),
            });
            self.lanes[from].next.push(id);
            self.lanes[to].prev.push(id);
        }
        self.find_conflicts(node, first, &moves, &arms);
    }

    fn connector_path(
        &self,
        node: usize,
        a: &Arm,
        b: &Arm,
        from: usize,
        to: usize,
        u_turn: bool,
    ) -> Vec<Vec3> {
        let n = &self.nodes[node];
        let c = flat(n.pos);
        let start = *self.lanes[from].points.last().unwrap();
        let end = self.lanes[to].points[0];
        let (p, q) = (flat(start), flat(end));
        let around = |r: f32, spread: f32| -> Option<Vec<Vec2>> {
            // Counter-clockwise from above, i.e. decreasing angle.
            let ang = |arm: &Arm| {
                let d = flat(arm.mouth) - c;
                d.y.atan2(d.x)
            };
            let turn = if u_turn { TAU } else { (ang(a) - ang(b)).rem_euclid(TAU) };
            let open = |arm: &Arm| ((self.arm_class(arm).half_width() * 0.5 + spread) / r).min(0.8).asin();
            let a0 = ang(a) - open(a);
            let sweep = turn - open(a) - open(b);
            if sweep < 0.08 {
                return None;
            }
            let on = |t: f32| c + Vec2::from_angle(t) * r;
            let heading = |t: f32| -right(Vec2::from_angle(t));
            let mut pts = bezier(p, -a.dir, on(a0), heading(a0), 7);
            let steps = (sweep * r / 3.0).ceil() as usize;
            pts.extend((1..steps).map(|k| on(a0 - sweep * k as f32 / steps as f32)));
            pts.extend(bezier(on(a0 - sweep), heading(a0 - sweep), q, b.dir, 7));
            Some(pts)
        };
        let pts = match n.control {
            Control::Roundabout { outer_radius, inner_radius } => {
                around((outer_radius + inner_radius) * 0.5, 5.0)
            }
            Control::DeadEnd => around(n.circle().unwrap() - 2.6, 1.0),
            _ => None,
        }
        .unwrap_or_else(|| bezier(p, -a.dir, q, b.dir, 10));
        let mut line: Vec<Vec3> = pts.into_iter().map(|v| lift(v, n.pos.y)).collect();
        line.dedup_by(|x, y| x.distance_squared(*y) < 1e-4);
        let last = line.len() - 1;
        line[0] = start;
        line[last] = end;
        line
    }

    fn find_conflicts(
        &mut self,
        node: usize,
        first: usize,
        moves: &[(usize, usize, usize, usize, Turn)],
        arms: &[Arm],
    ) {
        let c = flat(self.nodes[node].pos);
        let round = matches!(self.nodes[node].control, Control::Roundabout { .. });
        let ang = |i: usize| {
            let d = flat(arms[i].mouth) - c;
            d.y.atan2(d.x)
        };
        let count = moves.len();
        for x in 0..count {
            for y in x + 1..count {
                let (mx, my) = (moves[x], moves[y]);
                if mx.2 == my.2 || mx.0 == my.0 && !round {
                    continue;
                }
                let (cx, cy) = (&self.connectors[first + x], &self.connectors[first + y]);
                if mx.3 != my.3 && !paths_touch(&cx.points, &cy.points) {
                    continue;
                }
                if let (RightOfWay::Signal(p), RightOfWay::Signal(q)) =
                    (cx.right_of_way, cy.right_of_way)
                {
                    // Opposing greens never overlap.
                    if p != q {
                        continue;
                    }
                }
                // Does `x` let `y` go first?
                let gives_way = |x: usize, y: usize| {
                    let (a, b) = (moves[x], moves[y]);
                    if round {
                        // Yield to traffic already on the ring passing this entry.
                        let upstream = (ang(b.0) - ang(a.0)).rem_euclid(TAU);
                        let travel = if b.0 == b.1 {
                            TAU
                        } else {
                            (ang(b.0) - ang(b.1)).rem_euclid(TAU)
                        };
                        return a.0 != b.0 && upstream < travel - 1e-3;
                    }
                    let rank = |m: usize| {
                        let c = &self.connectors[first + m];
                        let sign = match c.right_of_way {
                            RightOfWay::Priority | RightOfWay::Signal(_) => 0,
                            RightOfWay::Yield => 1,
                            RightOfWay::Stop => 2,
                        };
                        (sign, c.turn)
                    };
                    rank(x) > rank(y)
                };
                let (xy, yx) = (gives_way(x, y), gives_way(y, x));
                let (ix, iy) = (first + x, first + y);
                self.connectors[ix].conflicts.push(iy);
                self.connectors[iy].conflicts.push(ix);
                if xy {
                    self.connectors[ix].yields_to.push(iy);
                }
                if yx {
                    self.connectors[iy].yields_to.push(ix);
                }
            }
        }
    }

    /// Signal shown to a vehicle about to enter this connector.
    pub fn light(&self, connector: usize, time: f32) -> Option<Light> {
        let c = &self.connectors[connector];
        match c.right_of_way {
            RightOfWay::Signal(phase) => Some(self.nodes[c.node].light(phase, time)),
            _ => None,
        }
    }

    /// Closest lane to a point, with the distance travelled along it.
    pub fn nearest_lane(&self, p: Vec3) -> Option<(usize, f32)> {
        let mut best: Option<(f32, usize, f32)> = None;
        for l in &self.lanes {
            let mut s = 0.0;
            for w in l.points.windows(2) {
                let len = w[0].distance(w[1]);
                let (d, t) = crate::geom::point_segment(flat(p), flat(w[0]), flat(w[1]));
                if best.map_or(true, |(b, _, _)| d < b) {
                    best = Some((d, l.id, s + len * t));
                }
                s += len;
            }
        }
        best.map(|(_, l, s)| (l, s))
    }

    /// Pose on a lane or connector path after `distance` metres: position and heading.
    pub fn pose(points: &[Vec3], distance: f32) -> (Vec3, Vec2) {
        Path3::new(points).at(distance)
    }

    /// Fastest route between two lanes, by travel time at the speed limit.
    pub fn route(&self, from: usize, to: usize) -> Option<Vec<Step>> {
        let mut dist: HashMap<usize, f32> = HashMap::from([(from, 0.0)]);
        let mut via: HashMap<usize, (usize, Step)> = HashMap::new();
        let mut heap = BinaryHeap::from([Visit(0.0, from)]);
        let secs = |len: f32, kmh: f32| len / (kmh / 3.6);
        while let Some(Visit(d, l)) = heap.pop() {
            if l == to {
                let mut steps = vec![Step::Drive(to)];
                let mut at = to;
                while at != from {
                    let (prev, step) = via[&at];
                    steps.push(step);
                    steps.push(Step::Drive(prev));
                    at = prev;
                }
                steps.reverse();
                return Some(steps);
            }
            if d > dist[&l] {
                continue;
            }
            let lane = &self.lanes[l];
            let ahead = lane.next.iter().map(|&c| {
                let k = &self.connectors[c];
                let cost = secs(lane.length, lane.speed_limit_kmh)
                    + secs(k.length, k.speed_limit_kmh);
                (k.to_lane, cost, Step::Cross(c))
            });
            let aside = lane.left.into_iter().chain(lane.right);
            let aside = aside.map(|m| (m, 2.0, Step::ChangeLane(m)));
            for (m, cost, step) in ahead.chain(aside) {
                if d + cost < dist.get(&m).copied().unwrap_or(f32::MAX) {
                    dist.insert(m, d + cost);
                    via.insert(m, (l, step));
                    heap.push(Visit(d + cost, m));
                }
            }
        }
        None
    }
}

/// True when two paths cross or come close enough for cars to collide.
fn paths_touch(a: &[Vec3], b: &[Vec3]) -> bool {
    for p in a.windows(2) {
        for q in b.windows(2) {
            let (p0, p1, q0, q1) = (flat(p[0]), flat(p[1]), flat(q[0]), flat(q[1]));
            if let Some((t, u)) = line_hit(p0, p1, q0, q1) {
                if (0.0..=1.0).contains(&t) && (0.0..=1.0).contains(&u) {
                    return true;
                }
            }
            if crate::geom::point_segment(p0, q0, q1).0 < 1.2 {
                return true;
            }
        }
    }
    false
}
