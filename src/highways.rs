//! Roads between settlements, and to the gates on the tile's borders.
//!
//! Settlements and gates are linked by a minimum spanning tree (so everything is reachable) plus a
//! few shortcuts. Each link is routed over the terrain with A*, which avoids steep ground,
//! lakes and other towns, and prefers to reuse roads that already exist. Where routes
//! merge or split, a rural junction appears.

use crate::network::RoadClass;
use crate::planet::Gate;
use crate::plan::{Plan, Visit};
use crate::settlement::{Settlement, SettlementKind};
use crate::terrain::Terrain;
use glam::{vec2, Vec2};
use std::collections::{BinaryHeap, HashMap};

struct Gateway {
    dir: Vec2,
    node: usize,
    /// Point outside town where the road joins the routing grid.
    anchor: Vec2,
    class: RoadClass,
}

struct Router {
    n: i32,
    cell: f32,
    half: f32,
    height: Vec<f32>,
    /// Cost multiplier per cell for lakes, towns and the map border.
    weight: Vec<f32>,
    /// Number of road links at each cell.
    used: Vec<u8>,
    links: HashMap<(usize, usize), RoadClass>,
}

impl Router {
    fn new(terrain: &Terrain, sites: &[Settlement]) -> Self {
        let cell = (terrain.half * 2.0 / 260.0).clamp(20.0, 60.0);
        let n = (terrain.half * 2.0 / cell).floor() as i32;
        let mut r = Router {
            n,
            cell,
            half: n as f32 * cell * 0.5,
            height: Vec::new(),
            weight: Vec::new(),
            used: vec![0; (n * n) as usize],
            links: HashMap::new(),
        };
        for k in 0..(n * n) as usize {
            let p = r.pos(k);
            r.height.push(terrain.height(p));
            let mut w = 1.0;
            if terrain.height(p) < terrain.water + 1.5 {
                w *= 9.0;
            }
            if sites.iter().any(|s| s.center.distance(p) < s.radius + 25.0) {
                w *= 60.0;
            }
            if !terrain.contains(p, 60.0) {
                w *= 30.0;
            }
            r.weight.push(w);
        }
        r
    }

    fn pos(&self, k: usize) -> Vec2 {
        let (x, z) = (k as i32 % self.n, k as i32 / self.n);
        vec2(x as f32 + 0.5, z as f32 + 0.5) * self.cell - Vec2::splat(self.half)
    }

    fn cell_at(&self, p: Vec2) -> usize {
        let q = ((p + Vec2::splat(self.half)) / self.cell).floor();
        let c = |v: f32| (v as i32).clamp(0, self.n - 1);
        (c(q.y) * self.n + c(q.x)) as usize
    }

    fn linked(&self, a: usize, b: usize) -> bool {
        self.links.contains_key(&(a.min(b), a.max(b)))
    }

    fn crowded(&self, k: usize) -> bool {
        let (x, z) = (k as i32 % self.n, k as i32 / self.n);
        (-2..=2).any(|dz| {
            (-2..=2).any(|dx| {
                let (u, v) = (x + dx, z + dz);
                u >= 0
                    && v >= 0
                    && u < self.n
                    && v < self.n
                    && self.used[(v * self.n + u) as usize] > 0
            })
        })
    }

    fn connect(&mut self, from: usize, to: usize, class: RoadClass) {
        const REUSE: f32 = 0.35;
        let n = self.n;
        let total = self.height.len();
        let mut dist = vec![f32::MAX; total];
        let mut via = vec![usize::MAX; total];
        let goal = self.pos(to);
        let mut heap = BinaryHeap::from([Visit(0.0, from)]);
        dist[from] = 0.0;
        let mut closed = vec![false; total];
        while let Some(Visit(_, a)) = heap.pop() {
            if a == to {
                break;
            }
            if std::mem::replace(&mut closed[a], true) {
                continue;
            }
            let (x, z) = (a as i32 % n, a as i32 / n);
            for (dx, dz) in
                [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]
            {
                let (u, v) = (x + dx, z + dz);
                if u < 0 || v < 0 || u >= n || v >= n {
                    continue;
                }
                let b = (v * n + u) as usize;
                // Never cross an existing diagonal road without a junction.
                if dx != 0
                    && dz != 0
                    && self.linked((z * n + u) as usize, (v * n + x) as usize)
                {
                    continue;
                }
                let len = if dx != 0 && dz != 0 { self.cell * 1.4142 } else { self.cell };
                let c = if self.linked(a, b) {
                    len * REUSE
                } else {
                    let grade = (self.height[a] - self.height[b]).abs() / len;
                    let near = if self.crowded(b) { 1.8 } else { 1.0 };
                    len * (1.0 + (grade / 0.045).powi(2)) * self.weight[b] * near
                };
                let d = dist[a] + c;
                if d < dist[b] {
                    dist[b] = d;
                    via[b] = a;
                    heap.push(Visit(d + self.pos(b).distance(goal) * REUSE, b));
                }
            }
        }
        let mut b = to;
        while b != from {
            let a = via[b];
            if a == usize::MAX {
                return;
            }
            let key = (a.min(b), a.max(b));
            if let Some(c) = self.links.get_mut(&key) {
                *c = (*c).max(class);
            } else {
                self.links.insert(key, class);
                self.used[a] += 1;
                self.used[b] += 1;
            }
            b = a;
        }
    }
}

/// Pairs of places to connect directly, shortest first.
fn choose_links(places: &[Vec2]) -> Vec<(usize, usize)> {
    let n = places.len();
    let d = |a: usize, b: usize| places[a].distance(places[b]);
    let mut pairs: Vec<(usize, usize)> =
        (0..n).flat_map(|a| (a + 1..n).map(move |b| (a, b))).collect();
    pairs.sort_by(|x, y| d(x.0, x.1).total_cmp(&d(y.0, y.1)));
    // Shortest-path table over the links chosen so far.
    let mut path = vec![vec![f32::MAX; n]; n];
    for (i, row) in path.iter_mut().enumerate() {
        row[i] = 0.0;
    }
    let mut chosen = Vec::new();
    let mut extra = n / 2;
    for tree in [true, false] {
        for &(a, b) in &pairs {
            let direct = d(a, b);
            let wanted = if tree {
                path[a][b] == f32::MAX
            } else {
                extra > 0 && path[a][b] > direct * 1.7
            };
            if !wanted {
                continue;
            }
            if !tree {
                extra -= 1;
            }
            chosen.push((a, b));
            let old = path.clone();
            for i in 0..n {
                for j in 0..n {
                    for (x, y) in [(a, b), (b, a)] {
                        if old[i][x] < f32::MAX && old[y][j] < f32::MAX {
                            path[i][j] = path[i][j].min(old[i][x] + direct + old[y][j]);
                        }
                    }
                }
            }
        }
    }
    chosen
}

pub fn build(plan: &mut Plan, sites: &[Settlement], borders: &[Gate], terrain: &Terrain) {
    // Settlements come first in the list of places, then the border gates.
    let towns = sites.len();
    let places: Vec<Vec2> =
        sites.iter().map(|s| s.center).chain(borders.iter().map(|g| g.pos)).collect();
    let mut links = choose_links(&places);
    // Highways run straight on to the opposite border.
    for (i, a) in borders.iter().enumerate() {
        for (j, b) in borders.iter().enumerate().skip(i + 1) {
            let through = a.class == RoadClass::Highway && b.class == a.class;
            if through && b.side == a.side + 2 && !links.contains(&(towns + i, towns + j)) {
                links.push((towns + i, towns + j));
            }
        }
    }
    let mut gates: Vec<Vec<Gateway>> = places.iter().map(|_| Vec::new()).collect();
    for (k, g) in borders.iter().enumerate() {
        let node = plan.add_node(g.pos, None);
        plan.nodes[node].gate = Some(k);
        plan.nodes[node].keep = true;
        let anchor = g.pos - g.out * 100.0;
        gates[towns + k].push(Gateway { dir: g.out, node, anchor, class: g.class });
    }
    let mut gate_for = |place: usize, toward: Vec2, class: RoadClass| -> usize {
        let Some(s) = sites.get(place) else { return 0 };
        let dir = (toward - s.center).normalize_or_zero();
        let list = &mut gates[s.id];
        if let Some(k) = list.iter().position(|g| g.dir.dot(dir) > 0.60) {
            list[k].class = list[k].class.max(class);
            return k;
        }
        // The outermost node in that direction: a road leaving it cannot cross a street.
        let node = (0..plan.nodes.len())
            .filter(|&i| plan.nodes[i].settlement == Some(s.id))
            .max_by(|&a, &b| plan.nodes[a].p.dot(dir).total_cmp(&plan.nodes[b].p.dot(dir)))
            .unwrap();
        let p = plan.nodes[node].p;
        let mut reach = 60.0;
        while (p + dir * reach).distance(s.center) < s.radius + 50.0 {
            reach += 5.0;
        }
        list.push(Gateway { dir, node, anchor: p + dir * reach, class });
        list.len() - 1
    };
    let jobs: Vec<_> = links
        .iter()
        .map(|&(a, b)| {
            let major = |k: usize| match sites.get(k) {
                Some(s) => s.kind == SettlementKind::City,
                None => borders[k - towns].class == RoadClass::Highway,
            };
            let class =
                if major(a) && major(b) { RoadClass::Highway } else { RoadClass::Country };
            (a, gate_for(a, places[b], class), b, gate_for(b, places[a], class), class)
        })
        .collect();

    let mut router = Router::new(terrain, sites);
    for &(a, ga, b, gb, class) in &jobs {
        let from = router.cell_at(gates[a][ga].anchor);
        let to = router.cell_at(gates[b][gb].anchor);
        router.connect(from, to, class);
    }
    if jobs.is_empty() && borders.len() == 1 {
        // Nothing here to reach: the road ends at a turning circle in the countryside.
        let from = router.cell_at(gates[0][0].anchor);
        let to = router.cell_at(borders[0].pos - borders[0].out * 600.0);
        router.connect(from, to, RoadClass::Country);
    }
    add_rural_roads(plan, &router, &gates);

    plan.merge_through_nodes();
    plan.contract_short(130.0);
    plan.merge_through_nodes();
    plan.smooth_rural();
    plan.square_gates(borders);
    plan.fix_sharp_forks();
    plan.split_crossings();

    // The way from each gateway to the centre becomes a main road.
    for (s, list) in sites.iter().zip(&gates) {
        let main = if s.kind == SettlementKind::City { RoadClass::Avenue } else { RoadClass::Street };
        for g in list {
            let route = plan.route(g.node, s.center_node, |e| {
                let w = if e.class >= main { 0.55 } else { 1.0 };
                (e.settlement == Some(s.id)).then(|| e.length() * w)
            });
            for e in route.unwrap_or_default() {
                plan.edges[e].class = plan.edges[e].class.max(main);
            }
        }
    }
    plan.merge_through_nodes();
}

fn add_rural_roads(plan: &mut Plan, router: &Router, gates: &[Vec<Gateway>]) {
    let mut keys: Vec<_> = router.links.iter().map(|(&k, &c)| (k, c)).collect();
    keys.sort_unstable_by_key(|(k, _)| *k);
    let mut node_of: HashMap<usize, usize> = HashMap::new();
    for g in gates.iter().flatten() {
        let cell = router.cell_at(g.anchor);
        let anchor = *node_of.entry(cell).or_insert_with(|| plan.add_node(g.anchor, None));
        plan.nodes[g.node].keep = true;
        let (p, q) = (plan.nodes[g.node].p, plan.nodes[anchor].p);
        plan.add_edge(g.node, anchor, g.class, vec![p, p.lerp(q, 0.5), q], None);
    }
    for ((a, b), class) in keys {
        let mut node = |k: usize| {
            *node_of.entry(k).or_insert_with(|| plan.add_node(router.pos(k), None))
        };
        let (a, b) = (node(a), node(b));
        let line = vec![plan.nodes[a].p, plan.nodes[b].p];
        plan.add_edge(a, b, class, line, None);
    }
}
