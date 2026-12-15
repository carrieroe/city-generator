//! Cars driving on the generated roads.
//!
//! [`Traffic`] holds the tiles around the viewer. Cars follow lanes and connectors, keep a
//! safe distance, obey speed limits, signs and signals, give way where the road data says
//! so, and carry on into the next tile at a border.
//!
//! A car may enter a junction once it holds a reservation for its path. Paths that cross it
//! cannot be reserved until the car has cleared them, so cars never meet in a junction.

use crate::geom::{flat, point_segment};
use crate::lanes::{RightOfWay, Turn};
use crate::mesh::{paint_color, VEHICLES};
use crate::network::{Control, Light, RoadClass};
use crate::rng::Rng;
use crate::world::World;
use glam::{DVec3, Vec3};
use std::sync::Arc;

/// A lane or connector prepared for driving.
pub struct Track {
    points: Vec<Vec3>,
    /// Distance along the track at each point.
    dist: Vec<f32>,
    /// Sensible speed at each point in m/s, slowing in time for bends.
    speed: Vec<f32>,
}

impl Track {
    fn new(points: &[Vec3], limit_kmh: f32) -> Track {
        let mut dist = vec![0.0];
        for w in points.windows(2) {
            dist.push(dist.last().unwrap() + w[0].distance(w[1]));
        }
        let top = limit_kmh / 3.6;
        let n = points.len();
        let mut speed = vec![top; n];
        for i in 1..n.saturating_sub(1) {
            let (a, b) = (points[i] - points[i - 1], points[i + 1] - points[i]);
            let turn = flat(a).angle_between(flat(b)).abs();
            if turn > 1e-3 {
                let radius = (a.length() + b.length()) * 0.5 / turn;
                speed[i] = (2.4 * radius).sqrt().clamp(2.5, top);
            }
        }
        for i in (0..n - 1).rev() {
            let gap = dist[i + 1] - dist[i];
            speed[i] = speed[i].min((speed[i + 1].powi(2) + 2.0 * 1.6 * gap).sqrt());
        }
        Track { points: points.to_vec(), dist, speed }
    }

    pub fn len(&self) -> f32 {
        *self.dist.last().unwrap()
    }

    pub fn is_empty(&self) -> bool {
        self.points.len() < 2
    }

    fn find(&self, s: f32) -> (usize, f32) {
        let i = self.dist.partition_point(|d| *d <= s).clamp(1, self.dist.len() - 1);
        let gap = (self.dist[i] - self.dist[i - 1]).max(1e-5);
        (i, ((s - self.dist[i - 1]) / gap).clamp(0.0, 1.0))
    }

    pub fn at(&self, s: f32) -> Vec3 {
        let (i, t) = self.find(s);
        self.points[i - 1].lerp(self.points[i], t)
    }

    fn speed_at(&self, s: f32) -> f32 {
        let (i, t) = self.find(s);
        self.speed[i - 1] + (self.speed[i] - self.speed[i - 1]) * t
    }
}

/// Stretch of another connector that runs through the path of this one.
struct Meeting {
    other: usize,
    enter: f32,
    leave: f32,
    /// The other movement goes first.
    give_way: bool,
}

/// A connector that shares a stretch of road with this one, in the same direction.
struct Merge {
    other: usize,
    /// Where the shared stretch starts on this connector.
    mine: f32,
    /// Where it starts and ends on the other one.
    theirs: (f32, f32),
}

/// The part of `track` that runs along `path` in the same direction.
fn shared(track: &Track, path: &[Vec3]) -> Option<(f32, f32)> {
    let steps = (track.len() / 1.5).ceil().max(1.0) as usize;
    let mut out: Option<(f32, f32)> = None;
    for k in 0..=steps {
        let s = track.len() * k as f32 / steps as f32;
        let (i, _) = track.find(s);
        let p = flat(track.at(s));
        let dir = flat(track.points[i] - track.points[i - 1]).normalize_or_zero();
        let along = path.windows(2).any(|w| {
            let (a, b) = (flat(w[0]), flat(w[1]));
            (b - a).normalize_or_zero().dot(dir) > 0.5 && point_segment(p, a, b).0 < 2.1
        });
        match &mut out {
            Some(range) if along => range.1 = s,
            None if along => out = Some((s, s)),
            _ => {}
        }
    }
    out
}

/// One tile with its roads prepared for driving.
pub struct Roads {
    pub world: Arc<World>,
    lanes: Vec<Track>,
    connectors: Vec<Track>,
    meetings: Vec<Vec<Meeting>>,
    merges: Vec<Vec<Merge>>,
    /// Connector belongs to a roundabout.
    ring: Vec<bool>,
    /// Lanes with their share of the traffic, as a running total.
    demand: Vec<f32>,
}

impl Roads {
    pub fn new(world: Arc<World>) -> Roads {
        let net = &world.roads;
        let track = |p: &[Vec3], v: f32| Track::new(p, v);
        let lanes: Vec<Track> =
            net.lanes.iter().map(|l| track(&l.points, l.speed_limit_kmh)).collect();
        let connectors: Vec<Track> =
            net.connectors.iter().map(|c| track(&c.points, c.speed_limit_kmh)).collect();
        let meetings = net
            .connectors
            .iter()
            .map(|c| {
                let meet = |&other: &usize| {
                    let t = &connectors[other];
                    let (mut enter, mut leave) = (f32::MAX, 0.0f32);
                    let steps = (t.len() / 1.2).ceil() as usize;
                    for k in 0..=steps {
                        let s = t.len() * k as f32 / steps as f32;
                        let p = flat(t.at(s));
                        let near = c
                            .points
                            .windows(2)
                            .any(|w| point_segment(p, flat(w[0]), flat(w[1])).0 < 2.6);
                        if near {
                            enter = enter.min(s);
                            leave = leave.max(s);
                        }
                    }
                    if enter > leave {
                        (enter, leave) = (0.0, t.len());
                    }
                    let give_way = c.yields_to.contains(&other);
                    Meeting { other, enter, leave, give_way }
                };
                c.conflicts.iter().map(meet).collect()
            })
            .collect();
        let merges = net
            .connectors
            .iter()
            .enumerate()
            .map(|(k, c)| {
                let from = net.lanes[c.from_lane].edge;
                let mut near: Vec<usize> = c.conflicts.clone();
                for a in &net.nodes[c.node].arms {
                    for &l in net.lanes_in(a) {
                        near.extend(net.lanes[l].next.iter().copied().filter(|&o| {
                            let o = &net.connectors[o];
                            o.to_lane == c.to_lane || net.lanes[o.from_lane].edge == from
                        }));
                    }
                }
                near.sort_unstable();
                near.dedup();
                near.into_iter()
                    .filter(|&o| o != k)
                    .filter_map(|other| {
                        let mine = shared(&connectors[k], &net.connectors[other].points)?.0;
                        let theirs = shared(&connectors[other], &c.points)?;
                        Some(Merge { other, mine, theirs })
                    })
                    .collect()
            })
            .collect();
        let ring = net
            .connectors
            .iter()
            .map(|c| matches!(net.nodes[c.node].control, Control::Roundabout { .. }))
            .collect();
        let mut total = 0.0;
        let demand = net
            .lanes
            .iter()
            .map(|l| {
                let spacing = match net.edges[l.edge].class {
                    RoadClass::Lane => 240.0,
                    RoadClass::Street => 110.0,
                    RoadClass::Avenue => 75.0,
                    RoadClass::Country => 260.0,
                    RoadClass::Highway => 190.0,
                };
                total += l.length / spacing;
                total
            })
            .collect();
        Roads { lanes, connectors, meetings, merges, ring, demand, world }
    }

    fn track(&self, on: On) -> &Track {
        match on {
            On::Lane(l) => &self.lanes[l],
            On::Connector(c) => &self.connectors[c],
        }
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum On {
    Lane(usize),
    Connector(usize),
}

#[derive(Clone, Copy, Debug)]
pub struct Car {
    /// Index into the active tiles.
    slot: usize,
    pub on: On,
    /// Distance of the front bumper along the lane or connector.
    pub s: f32,
    /// Metres per second.
    pub speed: f32,
    pub braking: bool,
    /// Index into [`VEHICLES`].
    pub kind: usize,
    pub color: [u8; 3],
    /// Connector to take at the end of the lane.
    next: Option<usize>,
    /// Holds a reservation for `next`.
    cleared: bool,
    /// Seconds spent standing still.
    standing: f32,
    /// How this driver relates to the speed limit.
    pace: f32,
    /// Front and rear of the car in metres from the planet's centre.
    pub head: DVec3,
    pub tail: DVec3,
}

impl Car {
    fn length(&self) -> f32 {
        VEHICLES[self.kind][0]
    }

    fn rear(&self) -> f32 {
        self.s - self.length()
    }
}

/// A tile with cars on it. Queues are ordered from the front car to the last.
struct Active {
    roads: Arc<Roads>,
    lanes: Vec<Vec<u32>>,
    connectors: Vec<Vec<u32>>,
    reserved: Vec<u16>,
    count: usize,
    fresh: bool,
}

pub struct Traffic {
    /// 1 is normal, 0 is none.
    pub level: f32,
    pub time: f64,
    active: Vec<Option<Active>>,
    cars: Vec<Option<Car>>,
    free: Vec<u32>,
    rng: Rng,
}

const ACCELERATION: f32 = 1.9;
const COMFORT_BRAKE: f32 = 2.2;
/// Gap between standing cars.
const GAP: f32 = 2.0;
/// Seconds kept to the car in front.
const HEADWAY: f32 = 1.15;

/// Intelligent Driver Model: acceleration behind something `gap` metres ahead.
fn follow(v: f32, gap: f32, lead: f32) -> f32 {
    let brake = 2.0 * (ACCELERATION * COMFORT_BRAKE).sqrt();
    let want = GAP + (v * HEADWAY + v * (v - lead) / brake).max(0.0);
    let k = want / gap.max(0.1);
    -ACCELERATION * k * k
}

impl Traffic {
    pub fn new(seed: u64) -> Traffic {
        Traffic {
            level: 1.0,
            time: 0.0,
            active: Vec::new(),
            cars: Vec::new(),
            free: Vec::new(),
            rng: Rng::new(seed, 77),
        }
    }

    pub fn cars(&self) -> impl Iterator<Item = &Car> {
        self.cars.iter().flatten()
    }

    pub fn count(&self) -> usize {
        self.active.iter().flatten().map(|a| a.count).sum()
    }

    /// The tile a car is on.
    pub fn roads(&self, car: &Car) -> &Arc<Roads> {
        &self.active[car.slot].as_ref().unwrap().roads
    }

    /// Chooses which tiles have traffic. Cars on tiles no longer listed disappear.
    pub fn set_tiles(&mut self, tiles: &[Arc<Roads>]) {
        for slot in 0..self.active.len() {
            let Some(a) = &self.active[slot] else { continue };
            if !tiles.iter().any(|t| Arc::ptr_eq(t, &a.roads)) {
                for k in 0..self.cars.len() {
                    if self.cars[k].is_some_and(|c| c.slot == slot) {
                        self.cars[k] = None;
                        self.free.push(k as u32);
                    }
                }
                self.active[slot] = None;
            }
        }
        for t in tiles {
            if self.active.iter().flatten().any(|a| Arc::ptr_eq(t, &a.roads)) {
                continue;
            }
            let a = Active {
                lanes: vec![Vec::new(); t.lanes.len()],
                connectors: vec![Vec::new(); t.connectors.len()],
                reserved: vec![0; t.connectors.len()],
                roads: t.clone(),
                count: 0,
                fresh: true,
            };
            match self.active.iter().position(|a| a.is_none()) {
                Some(k) => self.active[k] = Some(a),
                None => self.active.push(Some(a)),
            }
        }
    }

    pub fn step(&mut self, dt: f32, eye: DVec3) {
        let steps = (dt / 0.05).ceil().clamp(1.0, 4.0);
        let h = (dt / steps).min(0.05);
        self.populate(eye);
        for _ in 0..steps as i32 {
            self.time += h as f64;
            for k in 0..self.cars.len() {
                if self.cars[k].is_some() {
                    let a = self.decide(k, h);
                    self.advance(k, a, h, eye);
                }
            }
        }
    }

    fn queue(&self, slot: usize, on: On) -> &Vec<u32> {
        let a = self.active[slot].as_ref().unwrap();
        match on {
            On::Lane(l) => &a.lanes[l],
            On::Connector(c) => &a.connectors[c],
        }
    }

    fn queue_mut(&mut self, slot: usize, on: On) -> &mut Vec<u32> {
        let a = self.active[slot].as_mut().unwrap();
        match on {
            On::Lane(l) => &mut a.lanes[l],
            On::Connector(c) => &mut a.connectors[c],
        }
    }

    fn car(&self, id: u32) -> &Car {
        self.cars[id as usize].as_ref().unwrap()
    }

    /// Position of the last car's rear bumper on a lane or connector, and its speed.
    fn last_on(&self, slot: usize, on: On) -> Option<(f32, f32)> {
        self.queue(slot, on).last().map(|&c| (self.car(c).rear(), self.car(c).speed))
    }

    /// Picks the acceleration of a car, and makes or drops its junction reservation.
    fn decide(&mut self, k: usize, dt: f32) -> f32 {
        let mut car = self.cars[k].unwrap();
        let slot = car.slot;
        let roads = self.active[slot].as_ref().unwrap().roads.clone();
        let net = &roads.world.roads;
        let track = roads.track(car.on);
        let remaining = track.len() - car.s;
        let v = car.speed;
        let mut target = track.speed_at(car.s) * car.pace;
        let mut a = f32::MAX;
        let mut behind = |gap: f32, lead: f32| a = a.min(follow(v, gap, lead));

        let queue = self.queue(slot, car.on);
        let place = queue.iter().position(|&c| c as usize == k).unwrap_or(0);
        let ahead = (place > 0).then(|| *self.car(queue[place - 1]));
        if let Some(c) = &ahead {
            behind(c.rear() - car.s, c.speed);
        }
        match car.on {
            On::Lane(l) => {
                if let Some(next) = car.next {
                    let turn = &roads.connectors[next];
                    target = target.min(
                        ((turn.speed[0] * car.pace).powi(2) + 2.0 * 1.6 * remaining.max(0.0)).sqrt(),
                    );
                    let line = net.lanes[l].stop_at - car.s;
                    let light = net.light(next, self.time as f32);
                    if car.cleared && light.is_some_and(|l| l != Light::Green) {
                        // The light changed: stop if that is still comfortable.
                        if line > 0.5 && v * v / (2.0 * line) < 3.2 {
                            car.cleared = false;
                            self.active[slot].as_mut().unwrap().reserved[next] -= 1;
                        }
                    }
                    let sight = v * v / 3.0 + v * 0.8 + 5.0;
                    if !car.cleared && line < sight {
                        let first = ahead.map_or(true, |c| c.cleared);
                        if first && self.may_enter(&car, l, next, line, &roads) {
                            car.cleared = true;
                            self.active[slot].as_mut().unwrap().reserved[next] += 1;
                        } else {
                            behind(line + GAP - 0.2, 0.0);
                        }
                    }
                    if ahead.is_none() {
                        for &c in &net.lanes[l].next {
                            if let Some((rear, speed)) = self.last_on(slot, On::Connector(c)) {
                                if c == next && car.cleared || rear < 3.0 {
                                    behind(remaining + rear, speed);
                                }
                            }
                        }
                    }
                    if car.cleared {
                        self.merging(k, slot, next, -remaining, &roads, &mut behind);
                    }
                    if ahead.is_none() && car.cleared {
                        let on = On::Lane(net.connectors[next].to_lane);
                        if let Some((rear, speed)) = self.last_on(slot, on) {
                            behind(remaining + turn.len() + rear, speed);
                        }
                    }
                } else if ahead.is_none() {
                    if let Some((s, lane)) = self.across(&roads, l) {
                        if let Some((rear, speed)) = self.last_on(s, On::Lane(lane)) {
                            behind(remaining + rear, speed);
                        }
                    }
                }
            }
            On::Connector(c) => {
                self.merging(k, slot, c, car.s, &roads, &mut behind);
                let to = &net.lanes[net.connectors[c].to_lane];
                if ahead.is_none() {
                    if let Some((rear, speed)) = self.last_on(slot, On::Lane(to.id)) {
                        behind(remaining + rear, speed);
                    }
                }
                if !to.next.is_empty() {
                    // Be able to stop at the far end of the next lane, however short it is.
                    target = target.min((2.0 * 2.0 * (remaining + to.stop_at)).sqrt());
                }
            }
        }
        let free = ACCELERATION * (1.0 - (v / target.max(0.5)).powi(4)).max(-1.6);
        // The two terms add up in the driver model.
        let a = if a == f32::MAX { free } else { free.min(ACCELERATION) + a };
        car.standing = if v < 0.15 { car.standing + dt } else { 0.0 };
        car.braking = a < -0.6 || v < 0.1;
        self.cars[k] = Some(car);
        a.clamp(-8.0, ACCELERATION)
    }

    /// Calls `behind` with the gap to, and speed of, cars on merging paths that are closer
    /// to the shared stretch, or farther along it, than car `k` at `s` on connector `c`.
    fn merging(
        &self,
        k: usize,
        slot: usize,
        c: usize,
        s: f32,
        roads: &Roads,
        behind: &mut dyn FnMut(f32, f32),
    ) {
        let a = self.active[slot].as_ref().unwrap();
        for m in &roads.merges[c] {
            let shift = m.mine - m.theirs.0;
            for &o in &a.connectors[m.other] {
                let car = self.car(o);
                // Where the other car would be on this path.
                let at = car.s + shift;
                let first = at > s || at == s && (o as usize) < k;
                if first && car.rear() < m.theirs.1 {
                    behind((at - car.length() - s).max(0.2), car.speed);
                }
            }
        }
    }

    /// Whether the path through the junction is free and it is this car's turn.
    fn may_enter(&self, car: &Car, lane: usize, next: usize, line: f32, roads: &Roads) -> bool {
        let net = &roads.world.roads;
        let way = net.connectors[next].right_of_way;
        match way {
            RightOfWay::Signal(_) => {
                if net.light(next, self.time as f32) != Some(Light::Green) {
                    return false;
                }
            }
            RightOfWay::Stop if line > 2.5 || car.standing < 0.5 => return false,
            _ => {}
        }
        let meetings = &roads.meetings[next];
        if meetings.is_empty() {
            return true;
        }
        let a = self.active[car.slot].as_ref().unwrap();
        // Leave the junction free when there is no room behind it.
        let to = net.connectors[next].to_lane;
        if let Some((rear, speed)) = self.last_on(car.slot, On::Lane(to)) {
            let pending: f32 = net.lanes[to]
                .prev
                .iter()
                .flat_map(|&c| &a.connectors[c])
                .map(|&c| self.car(c).length() + GAP)
                .sum();
            if speed < 4.0 && rear < pending + car.length() + GAP {
                return false;
            }
        }
        let ring = roads.ring[next];
        for m in meetings {
            let held = a.reserved[m.other] > 0;
            if ring {
                // Join behind cars that have passed, and well before those still coming.
                let close = a.connectors[m.other].iter().any(|&c| {
                    let c = self.car(c);
                    c.s > m.enter - 20.0 && c.rear() < m.enter + 5.0
                });
                if close || held && m.enter < 24.0 {
                    return false;
                }
                continue;
            }
            if held || a.connectors[m.other].iter().any(|&c| self.car(c).rear() < m.leave + 0.5) {
                return false;
            }
            if m.give_way {
                let from = net.connectors[m.other].from_lane;
                if from == lane {
                    continue;
                }
                let stop = net.lanes[from].stop_at;
                for &c in a.lanes[from].iter().take(3) {
                    let c = self.car(c);
                    if c.next != Some(m.other) {
                        continue;
                    }
                    // Two drivers waiting for each other: whoever has waited longest goes.
                    if c.speed < 0.5 && car.standing > 3.0 {
                        continue;
                    }
                    if (stop - c.s) / c.speed.max(3.0) < 4.5 {
                        return false;
                    }
                }
            }
        }
        true
    }

    /// The lane that continues `lane` beyond the tile's border, if that tile is active.
    fn across(&self, roads: &Roads, lane: usize) -> Option<(usize, usize)> {
        let net = &roads.world.roads;
        let l = &net.lanes[lane];
        let Control::Border { gate } = net.nodes[l.to_node].control else { return None };
        let gate = &roads.world.gates[gate];
        let slot = self.active.iter().position(|a| {
            a.as_ref().is_some_and(|a| a.roads.world.tile == gate.neighbor)
        })?;
        let other = &self.active[slot].as_ref().unwrap().roads.world;
        let twin = other.gates.iter().find(|g| g.id == gate.id)?;
        let node = other.roads.nodes.get(twin.node)?;
        let lanes = other.roads.lanes_out(node.arms.first()?);
        Some((slot, *lanes.get(l.index).or(lanes.last())?))
    }

    fn advance(&mut self, k: usize, a: f32, dt: f32, eye: DVec3) {
        let mut car = self.cars[k].unwrap();
        let before = car.speed;
        car.speed = (before + a * dt).max(0.0);
        car.s += (before + car.speed) * 0.5 * dt;
        loop {
            let roads = self.active[car.slot].as_ref().unwrap().roads.clone();
            let len = roads.track(car.on).len();
            if car.s < len {
                break;
            }
            let net = &roads.world.roads;
            let (slot, on) = match car.on {
                On::Lane(l) => match car.next {
                    Some(c) if car.cleared => {
                        self.active[car.slot].as_mut().unwrap().reserved[c] -= 1;
                        car.cleared = false;
                        (car.slot, On::Connector(c))
                    }
                    Some(_) => {
                        car.s = len - 0.01;
                        car.speed = 0.0;
                        break;
                    }
                    None => match self.across(&roads, l) {
                        Some((slot, lane)) => (slot, On::Lane(lane)),
                        None => {
                            self.remove(k);
                            return;
                        }
                    },
                },
                On::Connector(c) => (car.slot, On::Lane(net.connectors[c].to_lane)),
            };
            self.queue_mut(car.slot, car.on).retain(|&c| c as usize != k);
            if slot != car.slot {
                self.active[car.slot].as_mut().unwrap().count -= 1;
                self.active[slot].as_mut().unwrap().count += 1;
            }
            car.s -= len;
            car.slot = slot;
            car.on = on;
            self.queue_mut(slot, on).push(k as u32);
            if let On::Lane(l) = on {
                let roads = self.active[slot].as_ref().unwrap().roads.clone();
                car.next = self.choose_turn(&roads, l);
            }
        }
        let roads = &self.active[car.slot].as_ref().unwrap().roads;
        car.head = roads.world.frame.to_planet(roads.track(car.on).at(car.s));
        // The rear is towed along behind the front, as on a real car.
        let reach = car.length() as f64 * 0.9;
        car.tail = car.head + (car.tail - car.head).normalize_or_zero() * reach;
        // Give up on cars that are hopelessly stuck, out of sight.
        if car.standing > 80.0 && car.head.distance(eye) > 150.0 {
            self.cars[k] = Some(car);
            self.remove(k);
            return;
        }
        self.cars[k] = Some(car);
    }

    fn choose_turn(&mut self, roads: &Roads, lane: usize) -> Option<usize> {
        let net = &roads.world.roads;
        let options = &net.lanes[lane].next;
        let weight = |c: usize| {
            let k = &net.connectors[c];
            let to = &net.lanes[k.to_lane];
            let dead = matches!(net.nodes[to.to_node].control, Control::DeadEnd);
            let turn = match k.turn {
                Turn::Straight => 5.0,
                Turn::Right | Turn::Left => 2.0,
                Turn::UTurn => 0.02,
            };
            turn * if dead { 0.15 } else { 1.0 } * (1.0 + net.edges[to.edge].class as i32 as f32 * 0.5)
        };
        let total: f32 = options.iter().map(|&c| weight(c)).sum();
        let mut roll = self.rng.f() * total;
        for &c in options {
            roll -= weight(c);
            if roll <= 0.0 {
                return Some(c);
            }
        }
        options.last().copied()
    }

    fn remove(&mut self, k: usize) {
        let Some(car) = self.cars[k].take() else { return };
        self.free.push(k as u32);
        self.queue_mut(car.slot, car.on).retain(|&c| c as usize != k);
        let a = self.active[car.slot].as_mut().unwrap();
        a.count -= 1;
        if let (true, Some(c)) = (car.cleared, car.next) {
            a.reserved[c] -= 1;
        }
    }

    /// Tops up the number of cars on every active tile.
    fn populate(&mut self, eye: DVec3) {
        for slot in 0..self.active.len() {
            let Some(a) = &mut self.active[slot] else { continue };
            let target = (a.roads.demand.last().copied().unwrap_or(0.0) * self.level) as usize;
            let fresh = std::mem::replace(&mut a.fresh, false);
            let missing = target.saturating_sub(a.count);
            let tries = if fresh { missing * 2 } else { missing.min(6) };
            let excess = a.count > target + target / 4 + 5;
            for _ in 0..tries {
                self.spawn(slot, eye, !fresh);
            }
            if excess {
                let far = (0..self.cars.len()).find(|&k| {
                    let c = &self.cars[k];
                    c.is_some_and(|c| {
                        c.slot == slot && (c.head.distance(eye) > 400.0 || self.level <= 0.0)
                    })
                });
                if let Some(k) = far {
                    self.remove(k);
                }
            }
        }
    }

    fn spawn(&mut self, slot: usize, eye: DVec3, hidden: bool) {
        let roads = self.active[slot].as_ref().unwrap().roads.clone();
        let net = &roads.world.roads;
        let pick = self.rng.f() * roads.demand.last().unwrap();
        let lane = roads.demand.partition_point(|d| *d < pick).min(net.lanes.len() - 1);
        let room = net.lanes[lane].stop_at - 14.0;
        if room < 14.0 {
            return;
        }
        let s = self.rng.range(13.0, room);
        let track = &roads.lanes[lane];
        let head = roads.world.frame.to_planet(track.at(s));
        // Cars should not pop into view.
        if hidden && head.distance(eye) < 700.0 {
            return;
        }
        let kind = match self.rng.f() {
            r if r < 0.80 => 0,
            r if r < 0.91 => 1,
            r if r < 0.97 => 2,
            _ => 3,
        };
        let length = VEHICLES[kind][0];
        let queue = self.queue(slot, On::Lane(lane));
        let at = queue.partition_point(|&c| self.car(c).s > s);
        let clear = |c: Option<&u32>, f: &dyn Fn(&Car) -> bool| c.map_or(true, |&c| f(self.car(c)));
        let front = clear(at.checked_sub(1).and_then(|k| queue.get(k)), &|c| c.rear() > s + 9.0);
        if !front || !clear(queue.get(at), &|c| c.s + 9.0 < s - length) {
            return;
        }
        let color = if kind == 3 { [196, 52, 44] } else { paint_color(self.rng.f()) };
        let next = self.choose_turn(&roads, lane);
        let car = Car {
            slot,
            on: On::Lane(lane),
            s,
            speed: track.speed_at(s) * 0.6,
            braking: false,
            kind,
            color,
            next,
            cleared: false,
            standing: 0.0,
            pace: self.rng.range(0.86, 1.08),
            head,
            tail: roads.world.frame.to_planet(track.at(s - length * 0.9)),
        };
        let id = match self.free.pop() {
            Some(k) => {
                self.cars[k as usize] = Some(car);
                k
            }
            None => {
                self.cars.push(Some(car));
                self.cars.len() as u32 - 1
            }
        };
        self.queue_mut(slot, On::Lane(lane)).insert(at, id);
        self.active[slot].as_mut().unwrap().count += 1;
    }
}
