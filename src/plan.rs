//! Editable plan-view road graph used while the network is being designed.
//! `network.rs` turns the finished plan into the 3D road network.

use crate::geom::{chaikin, line_hit, Grid, Path2};
use crate::network::RoadClass;
use glam::Vec2;
use std::collections::BinaryHeap;

#[derive(Clone, Debug)]
pub struct PlanNode {
    pub p: Vec2,
    pub settlement: Option<usize>,
    /// Never merged away.
    pub keep: bool,
    /// Index of the border gate here, if any.
    pub gate: Option<usize>,
}

#[derive(Clone, Debug)]
pub struct PlanEdge {
    pub a: usize,
    pub b: usize,
    pub class: RoadClass,
    /// Centreline from node `a` to node `b`, both included.
    pub pts: Vec<Vec2>,
    pub settlement: Option<usize>,
    pub alive: bool,
}

impl PlanEdge {
    pub fn length(&self) -> f32 {
        self.pts.windows(2).map(|w| w[0].distance(w[1])).sum()
    }

    pub fn other(&self, n: usize) -> usize {
        if self.a == n { self.b } else { self.a }
    }

    /// Direction in which the edge leaves node `n`, averaged over the first metres.
    pub fn heading_from(&self, n: usize) -> Vec2 {
        let path = Path2::new(self.pts.clone());
        let reach = 18.0f32.min(path.len() * 0.5);
        let (s0, s1) = if self.a == n { (0.0, reach) } else { (path.len(), path.len() - reach) };
        (path.at(s1).0 - path.at(s0).0).normalize_or_zero()
    }
}

#[derive(Default)]
pub struct Plan {
    pub nodes: Vec<PlanNode>,
    pub edges: Vec<PlanEdge>,
}

/// Min-heap entry for Dijkstra / A*.
#[derive(PartialEq)]
pub struct Visit(pub f32, pub usize);
impl Eq for Visit {}
impl Ord for Visit {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        o.0.total_cmp(&self.0).then(o.1.cmp(&self.1))
    }
}
impl PartialOrd for Visit {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}

impl Plan {
    pub fn add_node(&mut self, p: Vec2, settlement: Option<usize>) -> usize {
        self.nodes.push(PlanNode { p, settlement, keep: false, gate: None });
        self.nodes.len() - 1
    }

    pub fn add_edge(
        &mut self,
        a: usize,
        b: usize,
        class: RoadClass,
        pts: Vec<Vec2>,
        settlement: Option<usize>,
    ) -> usize {
        self.edges.push(PlanEdge { a, b, class, pts, settlement, alive: true });
        self.edges.len() - 1
    }

    /// Edge ids at every node.
    pub fn adjacency(&self) -> Vec<Vec<usize>> {
        let mut adj = vec![Vec::new(); self.nodes.len()];
        for (i, e) in self.edges.iter().enumerate().filter(|(_, e)| e.alive) {
            adj[e.a].push(i);
            adj[e.b].push(i);
        }
        adj
    }

    /// Cheapest route as edge ids, using edges for which `cost` returns a value.
    pub fn route(
        &self,
        from: usize,
        to: usize,
        cost: impl Fn(&PlanEdge) -> Option<f32>,
    ) -> Option<Vec<usize>> {
        let adj = self.adjacency();
        let mut dist = vec![f32::MAX; self.nodes.len()];
        let mut via = vec![usize::MAX; self.nodes.len()];
        let mut heap = BinaryHeap::from([Visit(0.0, from)]);
        dist[from] = 0.0;
        while let Some(Visit(d, n)) = heap.pop() {
            if n == to {
                let (mut path, mut n) = (Vec::new(), to);
                while n != from {
                    path.push(via[n]);
                    n = self.edges[via[n]].other(n);
                }
                path.reverse();
                return Some(path);
            }
            if d > dist[n] {
                continue;
            }
            for &e in &adj[n] {
                let Some(c) = cost(&self.edges[e]) else { continue };
                let m = self.edges[e].other(n);
                if d + c < dist[m] {
                    dist[m] = d + c;
                    via[m] = e;
                    heap.push(Visit(d + c, m));
                }
            }
        }
        None
    }

    /// Joins two edges that meet at a plain through-node into one edge. Inside
    /// settlements only near-straight pairs merge, so real corners stay corners.
    pub fn merge_through_nodes(&mut self) {
        let mut adj = self.adjacency();
        for n in 0..self.nodes.len() {
            if self.nodes[n].keep || adj[n].len() != 2 || adj[n][0] == adj[n][1] {
                continue;
            }
            let (i, j) = (adj[n][0], adj[n][1]);
            let (e, f) = (&self.edges[i], &self.edges[j]);
            let (a, b) = (e.other(n), f.other(n));
            if a == b || e.settlement != f.settlement {
                continue;
            }
            let in_town = e.settlement.is_some();
            if in_town
                && (e.class != f.class || e.heading_from(n).dot(f.heading_from(n)) > -0.82)
            {
                continue;
            }
            // A road that leaves the tile keeps the class agreed with the neighbour.
            let class = match (self.nodes[a].gate, self.nodes[b].gate) {
                (Some(_), Some(_)) if e.class != f.class => continue,
                (Some(_), _) => e.class,
                (_, Some(_)) => f.class,
                _ => e.class.max(f.class),
            };
            let mut pts = e.pts.clone();
            if e.a == n {
                pts.reverse();
            }
            let mut rest = f.pts.clone();
            if f.b == n {
                rest.reverse();
            }
            pts.extend_from_slice(&rest[1..]);
            self.edges[i] =
                PlanEdge { a, b, class, pts, settlement: e.settlement, alive: true };
            self.edges[j].alive = false;
            adj[n].clear();
            for x in adj[b].iter_mut() {
                if *x == j {
                    *x = i;
                }
            }
        }
    }

    /// Pulls rural junctions that are too close together into a single junction.
    pub fn contract_short(&mut self, limit: f32) {
        loop {
            let adj = self.adjacency();
            let mut best: Option<(f32, usize)> = None;
            for (i, e) in self.edges.iter().enumerate() {
                let rural = |n: usize| self.nodes[n].settlement.is_none();
                if !e.alive || e.settlement.is_some() || !rural(e.a) || !rural(e.b) {
                    continue;
                }
                let len = e.length();
                let drop_loop = e.a == e.b && len < 500.0;
                let short = len < limit && adj[e.a].len() > 2 && adj[e.b].len() > 2;
                if (drop_loop || short) && best.map_or(true, |(l, _)| len < l) {
                    best = Some((len, i));
                }
            }
            let Some((_, i)) = best else { break };
            let (a, b) = (self.edges[i].a, self.edges[i].b);
            self.edges[i].alive = false;
            if a == b {
                continue;
            }
            let p = if self.nodes[a].keep {
                self.nodes[a].p
            } else if self.nodes[b].keep {
                self.nodes[b].p
            } else {
                (self.nodes[a].p + self.nodes[b].p) * 0.5
            };
            self.nodes[a].p = p;
            self.nodes[a].keep |= self.nodes[b].keep;
            let moved: Vec<usize> = adj[a].iter().chain(&adj[b]).copied().collect();
            for k in moved {
                let e = &mut self.edges[k];
                if !e.alive {
                    continue;
                }
                let ends = (e.a == a || e.a == b, e.b == a || e.b == b);
                // Replace the part near the junction with a straight run-in.
                let n = e.pts.len();
                let mut pts: Vec<Vec2> = e.pts[1..n - 1]
                    .iter()
                    .copied()
                    .filter(|q| q.distance(p) > limit * 0.6)
                    .collect();
                pts.insert(0, if ends.0 { p } else { e.pts[0] });
                pts.push(if ends.1 { p } else { e.pts[n - 1] });
                e.pts = pts;
                if ends.0 {
                    e.a = a;
                }
                if ends.1 {
                    e.b = a;
                }
            }
        }
        // Two short roads between the same junctions are redundant.
        for i in 0..self.edges.len() {
            for j in i + 1..self.edges.len() {
                let (e, f) = (&self.edges[i], &self.edges[j]);
                let same = (e.a, e.b) == (f.a, f.b) || (e.a, e.b) == (f.b, f.a);
                if !e.alive || !f.alive || !same || e.settlement.or(f.settlement).is_some() {
                    continue;
                }
                let apart = e.heading_from(e.a).dot(f.heading_from(e.a)) < 0.5;
                if e.length().max(f.length()) < 400.0 || !apart {
                    let drop = if e.length() > f.length() { i } else { j };
                    self.edges[drop].alive = false;
                }
            }
        }
    }

    /// Rounds off the stair-steps the route finder leaves in rural roads.
    pub fn smooth_rural(&mut self) {
        for e in self.edges.iter_mut().filter(|e| e.alive && e.settlement.is_none()) {
            let mut p = Path2::new(e.pts.clone()).resampled(20.0);
            for _ in 0..12 {
                let q = p.clone();
                for i in 1..p.len().saturating_sub(1) {
                    p[i] = (q[i - 1] + q[i] * 2.0 + q[i + 1]) * 0.25;
                }
            }
            e.pts = chaikin(&p, 2);
        }
    }

    /// Makes roads arrive at border gates square to the border, so they line up with the
    /// neighbouring tile's half.
    pub fn square_gates(&mut self, gates: &[crate::planet::Gate]) {
        for n in 0..self.nodes.len() {
            let Some(g) = self.nodes[n].gate else { continue };
            for e in self.edges.iter_mut().filter(|e| e.alive && (e.a == n || e.b == n)) {
                let flip = e.b == n;
                if flip {
                    e.pts.reverse();
                }
                let path = Path2::new(std::mem::take(&mut e.pts));
                let reach = (path.len() * 0.5).min(130.0);
                let (q, d) = path.at(reach);
                let p = gates[g].pos;
                let (a, b) = (p - gates[g].out * reach * 0.45, q - d * reach * 0.35);
                let mut pts: Vec<Vec2> = (0..=14)
                    .map(|k| {
                        let t = k as f32 / 14.0;
                        let (x, y, z) = (p.lerp(a, t), a.lerp(b, t), b.lerp(q, t));
                        x.lerp(y, t).lerp(y.lerp(z, t), t)
                    })
                    .collect();
                let mut s = reach + 8.0;
                while s < path.len() - 4.0 {
                    pts.push(path.at(s).0);
                    s += 8.0;
                }
                pts.push(*path.pts.last().unwrap());
                if flip {
                    pts.reverse();
                }
                e.pts = pts;
            }
        }
    }

    /// Two arms leaving a rural junction almost side by side are swapped for one road
    /// that forks further out, where they have separated.
    pub fn fix_sharp_forks(&mut self) {
        for _ in 0..4 {
            let adj = self.adjacency();
            let mut found = None;
            'scan: for (n, arms) in adj.iter().enumerate() {
                if self.nodes[n].settlement.is_some() || arms.len() < 3 {
                    continue;
                }
                for (k, &i) in arms.iter().enumerate() {
                    for &j in &arms[k + 1..] {
                        let dot = self.edges[i].heading_from(n).dot(self.edges[j].heading_from(n));
                        if dot > 0.82 && i != j {
                            found = Some((n, i, j));
                            break 'scan;
                        }
                    }
                }
            }
            let Some((n, i, j)) = found else { return };
            let from_n = |e: &PlanEdge| {
                let mut p = e.pts.clone();
                if e.a != n {
                    p.reverse();
                }
                Path2::new(p)
            };
            let (p, q) = (from_n(&self.edges[i]), from_n(&self.edges[j]));
            let end = (p.len().min(q.len()) - 60.0).max(0.0);
            let mut s = 40.0;
            while s < end && p.at(s).0.distance(q.at(s).0) < 32.0 {
                s += 10.0;
            }
            if s >= end {
                // They never separate: the longer one is a duplicate, if it can go.
                let drop = if p.len() > q.len() { i } else { j };
                self.edges[drop].alive = false;
                let e = self.edges[drop].clone();
                if self.route(e.a, e.b, |e| Some(e.length())).is_none() {
                    self.edges[drop].alive = true;
                    return;
                }
                continue;
            }
            let fork = p.at((s - 30.0).max(30.0)).0.lerp(q.at((s - 30.0).max(30.0)).0, 0.5);
            let m = self.add_node(fork, None);
            let tail = |path: &Path2| {
                let mut v = vec![fork];
                let mut d = s + 10.0;
                while d < path.len() - 5.0 {
                    v.push(path.at(d).0);
                    d += 10.0;
                }
                v.push(*path.pts.last().unwrap());
                v
            };
            let (tp, tq) = (tail(&p), tail(&q));
            let (oi, oj) = (self.edges[i].other(n), self.edges[j].other(n));
            let (ci, cj) = (self.edges[i].class, self.edges[j].class);
            self.edges[i].alive = false;
            self.edges[j].alive = false;
            let start = self.nodes[n].p;
            self.add_edge(n, m, ci.max(cj), vec![start, start.lerp(fork, 0.5), fork], None);
            self.add_edge(m, oi, ci, tp, None);
            self.add_edge(m, oj, cj, tq, None);
        }
    }

    /// Adds a junction wherever two centrelines cross, so no roads overlap unconnected.
    pub fn split_crossings(&mut self) {
        for _ in 0..200 {
            let Some((i, s, j, u, p)) = self.find_crossing() else { return };
            let n = self.add_node(p, self.edges[i].settlement.or(self.edges[j].settlement));
            for (k, at) in [(i, s), (j, u)] {
                let e = self.edges[k].clone();
                self.edges[k].alive = false;
                let mut head = e.pts[..=at].to_vec();
                head.push(p);
                let mut tail = vec![p];
                tail.extend_from_slice(&e.pts[at + 1..]);
                self.add_edge(e.a, n, e.class, head, e.settlement);
                self.add_edge(n, e.b, e.class, tail, e.settlement);
            }
        }
    }

    fn find_crossing(&self) -> Option<(usize, usize, usize, usize, Vec2)> {
        let mut grid: Grid<(usize, usize, Vec2, Vec2)> = Grid::new(60.0);
        for (i, e) in self.edges.iter().enumerate().filter(|(_, e)| e.alive) {
            for (k, w) in e.pts.windows(2).enumerate() {
                for &(j, m, c, d) in
                    grid.near((w[0] + w[1]) * 0.5, w[0].distance(w[1]) * 0.5)
                {
                    if j == i {
                        continue;
                    }
                    let Some((t, u)) = line_hit(w[0], w[1], c, d) else { continue };
                    if !(0.0..=1.0).contains(&t) || !(0.0..=1.0).contains(&u) {
                        continue;
                    }
                    let p = w[0].lerp(w[1], t);
                    let o = &self.edges[j];
                    let shared = [e.a, e.b]
                        .iter()
                        .any(|&n| (n == o.a || n == o.b) && self.nodes[n].p.distance(p) < 1.0);
                    if !shared {
                        return Some((i, k, j, m, p));
                    }
                }
                grid.insert(w[0].min(w[1]), w[0].max(w[1]), (i, k, w[0], w[1]));
            }
        }
        None
    }
}
