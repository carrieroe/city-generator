//! Detailed generation of one tile of the planet.

use crate::geom::{flat, in_polygon, lift, right};
use crate::lots::{self, Building, Footpath, Park, ParkingLot, PathKind, Space};
use crate::network::{Control, RoadNetwork};
use crate::noise::cell_hash;
use crate::plan::Plan;
use crate::planet::{Frame, Gate, Nature, Planet, PlanetConfig};
use crate::rng::Rng;
use crate::settlement::{Settlement, SettlementKind};
use crate::terrain::Terrain;
use crate::{highways, streets};
use glam::{vec2, Vec3};
use serde::Serialize;
use std::sync::Arc;

#[derive(Clone, Copy, Debug)]
pub struct Tree {
    pub pos: Vec3,
    pub scale: f32,
    pub conifer: bool,
    pub tint: f32,
}

/// One tile of the planet. Everything in it uses the flat coordinates of `frame`.
pub struct World {
    pub planet: Arc<Planet>,
    pub tile: u32,
    pub frame: Frame,
    seed: u64,
    /// Where roads continue into neighbouring tiles.
    pub gates: Vec<Gate>,
    pub terrain: Terrain,
    pub nature: Nature,
    pub settlements: Vec<Settlement>,
    pub roads: RoadNetwork,
    pub buildings: Vec<Building>,
    pub parking: Vec<ParkingLot>,
    pub parks: Vec<Park>,
    pub paths: Vec<Footpath>,
    pub trees: Vec<Tree>,
}

#[derive(Clone, Debug, Default)]
pub struct Stats {
    pub cities: usize,
    pub villages: usize,
    pub road_km: f32,
    pub junctions: usize,
    pub signals: usize,
    pub roundabouts: usize,
    pub lanes: usize,
    pub buildings: usize,
    pub car_parks: usize,
    pub stalls: usize,
}

impl World {
    /// Builds one tile of a planet. The same planet and tile always give the same result,
    /// whatever else has been generated.
    pub fn generate(planet: &Arc<Planet>, tile: u32) -> World {
        let seed = Rng::new(planet.config.seed, 0x1000 + tile as u64).next_u64();
        let mut terrain = Terrain::generate(planet, tile);

        let sites = planet.settlements(tile);
        let discs: Vec<_> = sites.iter().map(|s| (s.center, s.radius)).collect();
        terrain.soften(&discs);

        let mut plan = Plan::default();
        let mut kept: Vec<Settlement> = Vec::new();
        for s in sites.iter() {
            let mut s = Settlement { id: kept.len(), ..s.clone() };
            if streets::build(&mut plan, &mut s, &terrain, seed) {
                kept.push(s);
            }
        }
        let mut sites = kept;

        let mut gates = planet.tile_gates(tile);
        highways::build(&mut plan, &sites, &gates, &terrain);
        let roads = RoadNetwork::from_plan(&plan, &sites, &gates, &terrain, seed);
        for s in &mut sites {
            // Switch from plan ids to final node ids.
            s.center_node = roads
                .nodes
                .iter()
                .filter(|n| n.settlement == Some(s.id))
                .min_by(|a, b| {
                    let d = |n: &crate::network::Node| flat(n.pos).distance(s.center);
                    d(a).total_cmp(&d(b))
                })
                .map_or(0, |n| n.id);
        }
        for n in &roads.nodes {
            if let Control::Border { gate } = n.control {
                gates[gate].node = n.id;
            }
        }
        terrain.carve_roads(&roads.strips());
        let (lots, space) = lots::build(&roads, &sites, &mut terrain, seed);

        let frame = planet.tile_frame(tile);
        let mut world = World {
            planet: planet.clone(),
            tile,
            nature: Nature::new(planet, &frame, &terrain),
            frame,
            seed,
            gates,
            terrain,
            settlements: sites,
            roads,
            buildings: lots.buildings,
            parking: lots.parking,
            parks: lots.parks,
            paths: lots.paths,
            trees: Vec::new(),
        };
        world.add_trails(&space);
        world.plant_trees(&space);
        world
    }

    pub fn stats(&self) -> Stats {
        let cities =
            self.settlements.iter().filter(|s| s.kind == SettlementKind::City).count();
        let count = |f: fn(&Control) -> bool| {
            self.roads.nodes.iter().filter(|n| f(&n.control)).count()
        };
        Stats {
            cities,
            villages: self.settlements.len() - cities,
            road_km: self.roads.edges.iter().map(|e| e.length).sum::<f32>() / 1000.0,
            junctions: self.roads.nodes.iter().filter(|n| n.arms.len() > 2).count(),
            signals: count(|c| matches!(c, Control::Signals { .. })),
            roundabouts: count(|c| matches!(c, Control::Roundabout { .. })),
            lanes: self.roads.lanes.len(),
            buildings: self.buildings.len(),
            car_parks: self.parking.len(),
            stalls: self.parking.iter().map(|p| p.stalls.len()).sum(),
        }
    }

    /// Everything except the terrain heights and trees, as JSON.
    pub fn export_json(&self, path: &std::path::Path) -> std::io::Result<()> {
        #[derive(Serialize)]
        struct Export<'a> {
            /// Metres; x east, y up, z south. Plan vectors are `[x, z]`.
            units: &'a str,
            signal_cycle_seconds: f32,
            planet: &'a PlanetConfig,
            tile: u32,
            /// Placement on the globe: unit axes, with the origin at `up * radius`.
            frame: Frame,
            gates: &'a [Gate],
            settlements: &'a [Settlement],
            roads: &'a RoadNetwork,
            buildings: &'a [Building],
            parking: &'a [ParkingLot],
            parks: &'a [Park],
            paths: &'a [Footpath],
        }
        let file = std::io::BufWriter::new(std::fs::File::create(path)?);
        serde_json::to_writer(
            file,
            &Export {
                units: "metres; x east, y up, z south; 2D vectors are [x, z]",
                signal_cycle_seconds: crate::network::SIGNAL_CYCLE,
                planet: &self.planet.config,
                tile: self.tile,
                frame: self.frame,
                gates: &self.gates,
                settlements: &self.settlements,
                roads: &self.roads,
                buildings: &self.buildings,
                parking: &self.parking,
                parks: &self.parks,
                paths: &self.paths,
            },
        )
        .map_err(std::io::Error::from)
    }

    /// Unpaved tracks wandering from the edge of each settlement into the countryside.
    fn add_trails(&mut self, space: &Space) {
        let mut rng = Rng::new(self.seed, 7);
        for s in &self.settlements {
            let nodes: Vec<&crate::network::Node> = self
                .roads
                .nodes
                .iter()
                .filter(|n| {
                    n.settlement == Some(s.id)
                        && flat(n.pos).distance(s.center) > s.radius * 0.55
                })
                .collect();
            if nodes.is_empty() {
                continue;
            }
            for _ in 0..rng.int(1, 3) {
                let n = *rng.pick(&nodes);
                let out = (flat(n.pos) - s.center).normalize_or_zero();
                let mut p = flat(n.pos) + out * (n.extent() + 3.5);
                let mut dir = out;
                let mut pts = Vec::new();
                let goal = rng.int(25, 70);
                for _ in 0..goal {
                    let ok = space.free_point(p, 1.2)
                        && self.terrain.contains(p, 20.0)
                        && self.terrain.height(p) > self.terrain.water + 0.8;
                    if !ok {
                        break;
                    }
                    pts.push(lift(p, self.terrain.height(p)));
                    // Wander, and lean toward gentler ground.
                    let side = right(dir);
                    let probe = |d| (self.terrain.height(p + d) - self.terrain.height(p)).abs();
                    let easier = probe(dir * 9.0 - side * 5.0) - probe(dir * 9.0 + side * 5.0);
                    let turn = rng.range(-0.22, 0.22) + easier.clamp(-0.12, 0.12);
                    dir = (dir + side * turn).normalize();
                    p += dir * 9.0;
                }
                if pts.len() > 8 {
                    let plan: Vec<_> = pts.iter().map(|p| flat(*p)).collect();
                    let points = crate::geom::chaikin(&plan, 2)
                        .into_iter()
                        .map(|p| lift(p, self.terrain.height(p)))
                        .collect();
                    self.paths.push(Footpath { kind: PathKind::Trail, width: 2.0, points });
                }
            }
        }
    }

    fn plant_trees(&mut self, space: &Space) {
        let s = self.seed as u32;
        let t = &self.terrain;
        let step = 8.0;
        let n = (t.half * 2.0 / step) as i32;
        let trail_near = {
            let mut g = crate::geom::Grid::new(20.0);
            for p in self.paths.iter().flat_map(|p| p.points.windows(2)) {
                let (a, b) = (flat(p[0]), flat(p[1]));
                g.insert(a.min(b), a.max(b), (a, b));
            }
            g
        };
        let mut trees = Vec::new();
        for j in 0..n {
            for i in 0..n {
                let r = |k: u32| cell_hash(s ^ (k * 7919), i, j);
                let p = vec2(i as f32 + r(1), j as f32 + r(2)) * step - glam::Vec2::splat(t.half);
                if r(3) > 0.80 {
                    continue;
                }
                let grid = t.grid_at(p);
                let h = t.height_in(grid);
                let (forest, _, climate) = self.nature.at(&self.planet, grid, h);
                let town = self
                    .settlements
                    .iter()
                    .find(|s| s.center.distance(p) < s.radius * 1.02 + 20.0);
                let in_park = town.is_some()
                    && self.parks.iter().any(|k| {
                        k.center.distance_squared(p) < 250.0 * 250.0 && in_polygon(p, &k.outline)
                    });
                let density = match town {
                    _ if in_park => 0.55,
                    Some(_) => 0.22,
                    None => crate::geom::smoothstep(0.06, 0.26, forest) * 0.80 + 0.012,
                };
                if r(3) > density {
                    continue;
                }
                if h < t.water + 1.2 || !t.contains(p, 4.0) || t.slope(p) > 0.55 {
                    continue;
                }
                // Deserts and frozen ground carry few trees.
                let grows = crate::geom::smoothstep(0.18, 0.34, climate.warmth)
                    * crate::geom::smoothstep(0.22, 0.42, climate.rain).max(0.06);
                if r(3) > density * grows || t.road_distance(p) < 2.5 || !space.free_point(p, if town.is_some() { 3.2 } else { 2.2 }) {
                    continue;
                }
                if trail_near
                    .near(p, 4.0)
                    .any(|&(a, b)| crate::geom::point_segment(p, a, b).0 < 2.8)
                    || (in_park && self.parks.iter().any(|k| k.center.distance(p) < 9.0))
                {
                    continue;
                }
                let cold = crate::geom::smoothstep(0.62, 0.32, climate.warmth);
                trees.push(Tree {
                    pos: lift(p, h),
                    scale: 0.7 + r(4) * 0.7,
                    conifer: town.is_none() && r(5) < 0.12 + cold * 0.85,
                    tint: r(6),
                });
            }
        }
        self.trees = trees;
    }
}
