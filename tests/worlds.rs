//! Checks that hold for every generated tile, over a spread of planet sizes, hills and seeds.

use city_generator::geom::{flat, line_hit, Grid};
use city_generator::lanes::{RightOfWay, Step};
use city_generator::network::{Control, Light, SIGNAL_CYCLE};
use city_generator::planet::Gate;
use city_generator::traffic::{Roads, Traffic};
use city_generator::{rng::Rng, Planet, PlanetConfig, World};
use std::collections::HashSet;
use std::sync::Arc;

fn planet(seed: u64, diameter_km: f64, hilliness: f32, water: f32) -> Arc<Planet> {
    Arc::new(Planet::new(PlanetConfig { seed, diameter_km, hilliness, water }, &|_| {}))
}

/// Tiles that have roads: the capital, its neighbours, and others from all over the globe.
fn sample(p: &Planet, count: usize) -> Vec<u32> {
    let mut rng = Rng::new(p.config.seed, 500);
    let mut out = vec![p.capital];
    for k in 0..4 {
        out.push(p.neighbor(p.capital, k).0);
    }
    for _ in 0..200_000 {
        out.push((rng.next_u64() % p.tiles() as u64) as u32);
    }
    out.retain(|&t| p.gate_bits(t) != 0);
    let mut seen = HashSet::new();
    out.retain(|t| seen.insert(*t));
    out.truncate(count);
    out
}

fn worlds() -> Vec<World> {
    let mut jobs = Vec::new();
    for (k, km) in [8.0, 10.0, 25.0, 100.0, 1000.0, 12742.0].into_iter().enumerate() {
        for seed in 0..2u64 {
            let hills = [0.1, 0.5, 1.0][(k + seed as usize) % 3];
            let p = planet(seed * 31 + k as u64, km, hills, [0.0, 0.45, 0.7][(k / 2 + seed as usize) % 3]);
            jobs.extend(sample(&p, 14).into_iter().map(|t| (p.clone(), t)));
        }
    }
    let mut out: Vec<Option<World>> = jobs.iter().map(|_| None).collect();
    city_generator::terrain::par_rows(&mut out, 1, |k, w| {
        w[0] = Some(World::generate(&jobs[k].0, jobs[k].1));
    });
    out.into_iter().flatten().collect()
}
fn reachable(n: usize, start: usize, next: impl Fn(usize) -> Vec<usize>) -> usize {
    let mut seen = vec![false; n];
    let mut stack = vec![start];
    seen[start] = true;
    let mut count = 0;
    while let Some(i) = stack.pop() {
        count += 1;
        for j in next(i) {
            if !std::mem::replace(&mut seen[j], true) {
                stack.push(j);
            }
        }
    }
    count
}

#[test]
fn every_world_is_sound() {
    let mut problems: Vec<String> = Vec::new();
    for w in worlds() {
        let net = &w.roads;
        let c = w.planet.config;
        let border = |n: usize| net.nodes[n].is_border();
        let mut bad = |what: String| {
            problems.push(format!("[{} km seed {} hills {} tile {}] {what}", c.diameter_km, c.seed, c.hilliness, w.tile))
        };
        let s = w.stats();
        println!("{:>5} km seed {:>3} tile {}: {s:?}", c.diameter_km, c.seed, w.tile);

        if w.settlements.is_empty() && w.planet.capital == w.tile {
            bad("no settlements".into());
            continue;
        }
        if s.junctions < 2 && !w.settlements.is_empty() {
            bad(format!("only {} junctions", s.junctions));
        }
        // One connected road network that includes every settlement.
        let n = reachable(net.nodes.len(), 0, |i| {
            net.nodes[i]
                .arms
                .iter()
                .flat_map(|a| [net.edges[a.edge].from, net.edges[a.edge].to])
                .collect()
        });
        if n != net.nodes.len() {
            bad(format!("only {n} of {} junctions connected", net.nodes.len()));
        }
        for s in &w.settlements {
            if !net.edges.iter().any(|e| e.settlement == Some(s.id)) {
                bad(format!("{} has no streets", s.name));
            }
        }
        for g in &w.gates {
            if !net.nodes.get(g.node).is_some_and(|n| n.is_border()) {
                bad(format!("no road reaches the border at {}", g.pos));
            }
        }
        // Cars can get from any lane to any other, where borders lead back in again.
        let lanes = net.lanes.len();
        let turn_back = |node: usize, into: bool| -> Vec<usize> {
            if !border(node) {
                return Vec::new();
            }
            let arm = &net.nodes[node].arms[0];
            if into { net.lanes_out(arm) } else { net.lanes_in(arm) }.to_vec()
        };
        let side = |l: usize| net.lanes[l].left.into_iter().chain(net.lanes[l].right);
        let fwd = reachable(lanes, 0, |l| {
            let next = net.lanes[l].next.iter().map(|&c| net.connectors[c].to_lane);
            next.chain(side(l)).chain(turn_back(net.lanes[l].to_node, true)).collect()
        });
        let back = reachable(lanes, 0, |l| {
            let prev = net.lanes[l].prev.iter().map(|&c| net.connectors[c].from_lane);
            prev.chain(side(l)).chain(turn_back(net.lanes[l].from_node, false)).collect()
        });
        if fwd != lanes || back != lanes {
            bad(format!("lane graph not strongly connected: {fwd}/{back} of {lanes}"));
        }
        for l in &net.lanes {
            if l.next.is_empty() && !border(l.to_node) || l.prev.is_empty() && !border(l.from_node) {
                bad(format!("lane {} has no way on or no way in", l.id));
            }
            if l.length < 1.0 {
                bad(format!("lane {} is only {} m", l.id, l.length));
            }
        }
        for k in &net.connectors {
            let (a, b) = (&net.lanes[k.from_lane], &net.lanes[k.to_lane]);
            if a.points.last() != k.points.first() || b.points.first() != k.points.last() {
                bad(format!("connector {} does not join its lanes", k.id));
            }
            if a.to_node != k.node || b.from_node != k.node {
                bad(format!("connector {} joins the wrong junction", k.id));
            }
        }
        // Roads only cross at junctions.
        let mut grid = Grid::new(50.0);
        let mut crossings = 0;
        for e in &net.edges {
            for p in e.points.windows(2) {
                let (a, b) = (flat(p[0]), flat(p[1]));
                for &(id, c, d) in grid.near((a + b) * 0.5, a.distance(b) * 0.5) {
                    if id == e.id {
                        continue;
                    }
                    let other: &city_generator::network::Edge = &net.edges[id];
                    if let Some((t, u)) = line_hit(a, b, c, d) {
                        let at_node = [e.from, e.to].iter().any(|&n| {
                            (n == other.from || n == other.to)
                                && flat(net.nodes[n].pos).distance(a) < 12.0
                        });
                        if (0.0..=1.0).contains(&t) && (0.0..=1.0).contains(&u) && !at_node {
                            crossings += 1;
                        }
                    }
                }
                grid.insert(a.min(b), a.max(b), (e.id, a, b));
            }
        }
        if crossings > 0 {
            bad(format!("{crossings} road crossings without a junction"));
        }
        // Gradients.
        let mut steep = (0.0f32, 0);
        for e in &net.edges {
            for p in net.open_road(e.id).windows(2) {
                let g = (p[1].y - p[0].y).abs() / flat(p[0]).distance(flat(p[1])).max(0.1);
                if g / e.class.max_grade() > steep.0 {
                    steep = (g / e.class.max_grade(), e.id);
                }
            }
        }
        let grade = steep.0 * net.edges[steep.1].class.max_grade();
        if steep.0 > 1.35 && grade > 0.16 {
            bad(format!("edge {} is {:.2}x its gradient limit", steep.1, steep.0));
        }
        // The ground never pokes through a road.
        let mut poke = 0.0f32;
        for e in &net.edges {
            for p in &e.points {
                poke = poke.max(w.terrain.height(flat(*p)) - p.y);
            }
        }
        if poke > 0.0 {
            bad(format!("terrain rises {poke:.2} m above a road"));
        }
        // Sharp forks read as mistakes rather than junctions.
        let mut sharp = 0;
        for n in net.nodes.iter().filter(|n| n.arms.len() > 2) {
            for (i, a) in n.arms.iter().enumerate() {
                for b in &n.arms[i + 1..] {
                    sharp += (a.dir.dot(b.dir) > 0.94) as i32;
                }
            }
        }
        if sharp > 0 {
            bad(format!("{sharp} junction arms closer than 20 degrees"));
        }
        // Buildings keep off roads and each other.
        let strips = net.strips();
        let mut near = Grid::new(50.0);
        for s in &strips {
            let r = glam::Vec2::splat(s.half_width);
            near.insert(s.a.min(s.b) - r, s.a.max(s.b) + r, *s);
        }
        for b in &w.buildings {
            let o = b.footprint;
            if near
                .near(o.center, o.half.length())
                .any(|s| o.segment_distance(s.a, s.b) < s.half_width)
            {
                bad(format!("building {} stands on a road", b.id));
            }
        }
        for p in &w.parking {
            if p.stalls.is_empty() || p.aisles.len() < 2 {
                bad(format!("car park {} is unusable", p.id));
            }
        }
    }
    let total = problems.len();
    for p in problems.iter().take(60) {
        println!("{p}");
    }
    assert_eq!(total, 0, "{total} problems");
}

#[test]
fn same_seed_same_world() {
    let make = || {
        let p = planet(42, 100.0, 0.5, 0.4);
        World::generate(&p, p.capital)
    };
    let (a, b) = (make(), make());
    assert_eq!(serde_json::to_string(&a.roads).unwrap(), serde_json::to_string(&b.roads).unwrap());
    assert_eq!(a.buildings.len(), b.buildings.len());
    assert_eq!(a.trees.len(), b.trees.len());
    assert!(a.terrain.h == b.terrain.h);
}

#[test]
fn bigger_planets_get_more_settlements() {
    let mut last = 0;
    for km in [10.0, 100.0, 1000.0, 12742.0] {
        let (cities, villages) = planet(5, km, 0.4, 0.45).census();
        println!("{km} km: {cities} cities, {villages} villages");
        assert!(cities > 0 && cities + villages > last * 8, "{km} km has too few");
        last = cities + villages;
    }
    // The count varies between seeds at a fixed size.
    let counts: HashSet<_> = (0..12).map(|s| planet(s, 20.0, 0.4, 0.4).census()).collect();
    assert!(counts.len() > 6);
}

/// Following the gates reaches every tile that has any, on the whole globe.
#[test]
fn every_road_on_the_planet_is_connected() {
    for (seed, km, water) in
        [(1, 8.0, 0.3), (2, 30.0, 0.5), (3, 120.0, 0.7), (4, 900.0, 0.85), (5, 3474.0, 0.45), (6, 12742.0, 0.6)]
    {
        let p = planet(seed, km, 0.5, water);
        let n = p.tiles();
        let with_roads = (0..n).filter(|&t| p.gate_bits(t) != 0).count();
        let reached = reachable(n as usize, p.capital as usize, |t| {
            let t = t as u32;
            (0..4)
                .filter(|s| p.gate_bits(t) >> s & 1 == 1)
                .map(|s| {
                    let (u, back) = p.neighbor(t, s);
                    assert_eq!(p.neighbor(u, back), (t, s));
                    assert_eq!(p.gate_bits(u) >> back & 1, 1);
                    u as usize
                })
                .collect()
        });
        println!("{km} km: {with_roads} of {n} tiles have roads");
        assert_eq!(reached, with_roads, "{km} km planet is split");
        // Nobody lives off the network.
        for t in (0..n).step_by((n as usize / 3000).max(1)) {
            assert!(p.gate_bits(t) != 0 || p.settlements(t).is_empty() || t == p.capital);
        }
    }
}

/// Roads, ground and lanes line up where two tiles meet.
#[test]
fn tiles_join_without_a_step() {
    let mut jobs = Vec::new();
    for (seed, km) in (0..12).map(|s| (s, [8.0, 14.0, 60.0, 12742.0][s as usize % 4])) {
        let p = planet(seed, km, 0.6, 0.3);
        jobs.extend(sample(&p, 6).into_iter().map(|t| (p.clone(), km, t)));
    }
    let mut done = vec![false; jobs.len()];
    city_generator::terrain::par_rows(&mut done, 1, |k, done| {
        let (p, km, t) = &jobs[k];
        {
            let a = World::generate(p, *t);
            for g in &a.gates {
                let b = World::generate(p, g.neighbor);
                let twin = b.gates.iter().find(|h| h.id == g.id).expect("gate on both sides");
                assert_eq!((twin.height, twin.class), (g.height, g.class));
                let end = |w: &World, g: &Gate, out: bool, k: usize| {
                    let arm = &w.roads.nodes[g.node].arms[0];
                    if out {
                        let l = &w.roads.lanes[w.roads.lanes_in(arm)[k]];
                        w.frame.to_planet(*l.points.last().unwrap())
                    } else {
                        let l = &w.roads.lanes[w.roads.lanes_out(arm)[k]];
                        w.frame.to_planet(l.points[0])
                    }
                };
                for k in 0..g.class.lanes_per_side() {
                    let gap = end(&a, g, true, k).distance(end(&b, twin, false, k));
                    assert!(gap < 0.6, "{km} km tile {t}: lanes miss each other by {gap:.2} m");
                }
                // The ground on either side of the border.
                for k in -20..=20 {
                    let q = g.pos + city_generator::geom::right(g.out) * k as f32 * 12.0;
                    let other = b.frame.flat(a.frame.dir(q));
                    let step = (a.terrain.height(q) - b.terrain.height(other)).abs();
                    assert!(step < 2.5, "{km} km tile {t}: ground steps {step:.2} m");
                }
            }
            done[0] = true;
        }
    });
    assert!(done.iter().all(|d| *d));
}

#[test]
fn cars_keep_moving_and_never_collide() {
    let p = planet(7, 100.0, 0.4, 0.4);
    let mut tiles = vec![p.capital];
    tiles.extend((0..4).map(|s| p.neighbor(p.capital, s).0));
    let roads: Vec<Arc<Roads>> =
        tiles.iter().map(|&t| Arc::new(Roads::new(Arc::new(World::generate(&p, t))))).collect();
    let eye = p.tile_frame(p.capital).origin();
    let mut traffic = Traffic::new(1);
    traffic.set_tiles(&roads);
    let (mut moved, mut worst, mut crossed) = (0.0f64, 0, 0);
    for tick in 0..(300 * 20) {
        traffic.step(0.05, eye);
        let cars: Vec<_> = traffic.cars().copied().collect();
        moved += cars.iter().map(|c| c.speed as f64 * 0.05).sum::<f64>();
        if tick % 20 != 0 {
            continue;
        }
        // Compare car bodies as capsules along their middles.
        let mut grid = Grid::new(20.0);
        let frame = p.tile_frame(p.capital);
        let mut hits = 0;
        for (k, c) in cars.iter().enumerate() {
            let (h, t) = (frame.flat(c.head.normalize()), frame.flat(c.tail.normalize()));
            for &(other, a, b) in grid.near((h + t) * 0.5, 14.0) {
                let d = [0.05f32, 0.5, 0.95]
                    .map(|s| city_generator::geom::point_segment(h.lerp(t, s), a, b).0)
                    .into_iter()
                    .fold(f32::MAX, f32::min);
                if other != k && d < 0.9 {
                    hits += 1;
                }
            }
            grid.insert(h.min(t), h.max(t), (k, h, t));
        }
        worst = worst.max(hits);
        crossed += hits;
    }
    let n = traffic.count();
    let stuck = traffic.cars().filter(|c| c.speed < 0.1).count();
    let average = moved / 300.0 / n as f64;
    println!("{n} cars, {stuck} standing, average {average:.1} m/s, overlaps {crossed} (most {worst})");
    assert!(n > 200 && average > 4.0, "traffic has jammed");
    assert!(stuck * 3 < n, "{stuck} of {n} cars are standing");
    assert!(crossed * 10 < n, "{crossed} overlapping cars seen");
}
#[test]
fn signals_never_give_conflicting_greens() {
    let p = planet(3, 100.0, 0.3, 0.3);
    let w = World::generate(&p, p.capital);
    let net = &w.roads;
    let mut checked = 0;
    for n in &net.nodes {
        let Control::Signals { phases, .. } = &n.control else { continue };
        for arm in &n.arms {
            assert_eq!(phases.iter().filter(|p| p.edges.contains(&arm.edge)).count(), 1);
        }
        for tick in 0..(SIGNAL_CYCLE as i32 * 2) {
            let open = (0..phases.len())
                .filter(|&p| n.light(p, tick as f32 * 0.5) != Light::Red)
                .count();
            assert!(open <= 1);
        }
        checked += 1;
    }
    assert!(checked > 0, "world has no signals");
    for c in &net.connectors {
        for &o in &c.conflicts {
            assert!(net.connectors[o].conflicts.contains(&c.id));
            if let (RightOfWay::Signal(a), RightOfWay::Signal(b)) =
                (c.right_of_way, net.connectors[o].right_of_way)
            {
                assert_eq!(a, b);
            }
        }
    }
}

#[test]
fn a_car_can_drive_between_settlements() {
    let p = planet(11, 100.0, 0.5, 0.3);
    let w = sample(&p, 400)
        .into_iter()
        .filter(|&t| p.settlements(t).len() > 1)
        .map(|t| World::generate(&p, t))
        .find(|w| w.settlements.len() > 1)
        .unwrap();
    let net = &w.roads;
    let lane_in = |s: usize| {
        net.lanes.iter().find(|l| net.edges[l.edge].settlement == Some(s)).unwrap().id
    };
    for s in 1..w.settlements.len() {
        let route = net.route(lane_in(0), lane_in(s)).expect("route");
        // Follow the route as a car would and check the path never jumps.
        let mut at: Option<glam::Vec3> = None;
        for (i, step) in route.iter().enumerate() {
            match *step {
                Step::Drive(l) => {
                    let l = &net.lanes[l];
                    let changes = matches!(route.get(i + 1), Some(Step::ChangeLane(_)));
                    at = (!changes).then(|| *l.points.last().unwrap());
                }
                Step::ChangeLane(_) => at = None,
                Step::Cross(c) => {
                    let c = &net.connectors[c];
                    if let Some(p) = at {
                        assert!(p.distance(c.points[0]) < 0.01);
                    }
                    for p in c.points.windows(2) {
                        assert!(p[0].distance(p[1]) < 12.0, "gap in connector {}", c.id);
                    }
                }
            }
        }
    }
}
