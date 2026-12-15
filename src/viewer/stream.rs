//! Keeps the part of the planet around the camera loaded.
//!
//! The globe is drawn as a tree of square patches that split into four as the camera gets
//! closer. Below the size of a tile, the patch is replaced by the tile in full detail. All
//! generation happens on background threads; until something is ready its coarser parent
//! stays on screen, so the frame rate never waits for it.

use crate::render::{GpuGlobe, GpuTile, Renderer, View};
use city_generator::mesh::{self, CarInstance, Chunk, Grove, Patch, WorldMesh};
use city_generator::planet::Frame;
use city_generator::traffic::Roads;
use city_generator::{Planet, World};
use macroquad::miniquad::RenderingBackend;
use macroquad::prelude::glam::DVec3;
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex};

/// A square of a cube face: `(face, level, i, j)`.
pub type Square = (u8, u8, u32, u32);

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
enum Task {
    Globe(Square),
    Tile(u32),
    Overlay(u32),
}

enum Made {
    Globe(Square, Frame, Patch),
    Tile(u32, Arc<Roads>, WorldMesh),
    Overlay(u32, Vec<Chunk>),
}

struct Job {
    /// Lower is more urgent.
    rank: f32,
    task: Task,
    roads: Option<Arc<Roads>>,
}

#[derive(Default)]
struct Queue {
    planet: Option<Arc<Planet>>,
    /// Counts planets, so that results for an old one can be told apart.
    age: u64,
    /// Most urgent last.
    jobs: Vec<Job>,
    busy: HashSet<Task>,
    /// Old tiles, freed in the background because that takes a while too.
    trash: Vec<Arc<Roads>>,
}

type Shared = Arc<(Mutex<Queue>, Condvar)>;

/// Lets the main thread go first when the processor is busy.
fn lower_priority() {
    #[cfg(windows)]
    {
        #[link(name = "kernel32")]
        extern "system" {
            fn GetCurrentThread() -> isize;
            fn SetThreadPriority(thread: isize, priority: i32) -> i32;
        }
        const BELOW_NORMAL: i32 = -1;
        // Safe: the handle refers to this very thread.
        unsafe { SetThreadPriority(GetCurrentThread(), BELOW_NORMAL) };
    }
}

fn worker(shared: Shared, done: Sender<(u64, Made)>) {
    city_generator::terrain::work_alone();
    lower_priority();
    loop {
        let (planet, age, job) = {
            let mut q = shared.0.lock().unwrap();
            loop {
                if let Some(old) = q.trash.pop() {
                    drop(q);
                    drop(old);
                    q = shared.0.lock().unwrap();
                    continue;
                }
                if let Some(job) = q.jobs.pop() {
                    q.busy.insert(job.task.clone());
                    break (q.planet.clone().unwrap(), q.age, job);
                }
                q = shared.1.wait(q).unwrap();
            }
        };
        let made = match job.task {
            Task::Globe(s) => {
                let (face, level) = (s.0 as usize, s.1 as u32);
                let patch = mesh::globe_patch(&planet, face, level, s.2, s.3);
                Made::Globe(s, planet.frame(face, level, s.2, s.3), patch)
            }
            Task::Tile(t) => {
                let world = Arc::new(World::generate(&planet, t));
                let mesh = mesh::build(&world);
                Made::Tile(t, Arc::new(Roads::new(world)), mesh)
            }
            Task::Overlay(t) => Made::Overlay(t, mesh::lane_overlay(&job.roads.unwrap().world)),
        };
        if done.send((age, made)).is_err() {
            return;
        }
    }
}

/// Parts of a tile still to be copied to the graphics card.
enum Piece {
    Ground(Patch),
    Solid(Chunk),
    Decal(Chunk),
    Detail(Chunk),
    Grove(Grove),
    Parked(usize, Vec<CarInstance>),
}

impl Piece {
    fn bytes(&self) -> usize {
        let chunk = |c: &Chunk| c.mesh.vertices.len() * 28 + c.mesh.indices.len() * 4;
        match self {
            Piece::Ground(p) => p.vertices.len() * 28,
            Piece::Solid(c) | Piece::Decal(c) | Piece::Detail(c) => chunk(c),
            Piece::Grove(g) => (g.conifers.len() + g.broadleaf.len()) * 16,
            Piece::Parked(_, c) => c.len() * 28,
        }
    }
}

struct Upload {
    tile: u32,
    roads: Arc<Roads>,
    gpu: GpuTile,
    pieces: VecDeque<Piece>,
}

pub struct Loaded {
    pub roads: Arc<Roads>,
    pub gpu: GpuTile,
}

struct Node {
    gpu: GpuGlobe,
    used: u64,
}

pub struct Stream {
    shared: Shared,
    done: Receiver<(u64, Made)>,
    pub planet: Arc<Planet>,
    nodes: HashMap<Square, Node>,
    pub tiles: HashMap<u32, Loaded>,
    uploads: VecDeque<Upload>,
    frame: u64,
    /// Squares to draw this frame.
    draw_globe: Vec<Square>,
    draw_tiles: Vec<u32>,
    wanted: Vec<Job>,
    /// How far away tiles are shown in detail.
    pub view_distance: f64,
}

/// Bytes copied to the graphics card per frame at most.
const UPLOAD_BUDGET: usize = 5 << 20;

impl Stream {
    pub fn new(planet: Arc<Planet>) -> Stream {
        let shared: Shared = Default::default();
        let (tx, done) = channel();
        // Leave some cores for the main thread, the graphics driver and everyone else.
        let cores = std::thread::available_parallelism().map_or(4, |n| n.get());
        for _ in 0..(cores * 2 / 3).clamp(1, 14) {
            let (shared, tx) = (shared.clone(), tx.clone());
            std::thread::Builder::new()
                .name("generator".into())
                .spawn(move || worker(shared, tx))
                .expect("could not start a worker thread");
        }
        let mut s = Stream {
            shared,
            done,
            planet: planet.clone(),
            nodes: HashMap::new(),
            tiles: HashMap::new(),
            uploads: VecDeque::new(),
            frame: 0,
            draw_globe: Vec::new(),
            draw_tiles: Vec::new(),
            wanted: Vec::new(),
            view_distance: 9000.0,
        };
        s.reset_queue(planet);
        s
    }

    fn reset_queue(&mut self, planet: Arc<Planet>) {
        let mut q = self.shared.0.lock().unwrap();
        q.planet = Some(planet.clone());
        q.age += 1;
        q.jobs.clear();
        q.busy.clear();
        drop(q);
        self.planet = planet;
    }

    pub fn set_planet(&mut self, ctx: &mut dyn RenderingBackend, planet: Arc<Planet>) {
        self.reset_queue(planet);
        for (_, n) in self.nodes.drain() {
            n.gpu.delete(ctx);
        }
        for (_, t) in self.tiles.drain() {
            t.gpu.delete(ctx);
        }
        for u in self.uploads.drain(..) {
            u.gpu.delete(ctx);
        }
    }

    /// Nothing left to load for the current view.
    pub fn idle(&self) -> bool {
        let q = self.shared.0.lock().unwrap();
        self.frame > 3 && self.uploads.is_empty() && q.jobs.is_empty() && q.busy.is_empty()
    }


    /// Receives finished work, copies some of it to the graphics card, and decides what to
    /// draw and what to load next.
    pub fn update(&mut self, ctx: &mut dyn RenderingBackend, v: &View) {
        self.frame += 1;
        let mut budget = UPLOAD_BUDGET as i64;
        while budget > 0 {
            let Ok((age, made)) = self.done.try_recv() else { break };
            let mut q = self.shared.0.lock().unwrap();
            if age != q.age {
                continue;
            }
            match made {
                Made::Globe(s, frame, patch) => {
                    q.busy.remove(&Task::Globe(s));
                    drop(q);
                    budget -= patch.vertices.len() as i64 * 28;
                    let gpu = GpuGlobe::new(ctx, frame, patch);
                    self.nodes.insert(s, Node { gpu, used: self.frame });
                }
                Made::Tile(t, roads, m) => {
                    q.busy.remove(&Task::Tile(t));
                    drop(q);
                    let mut pieces = VecDeque::new();
                    pieces.extend(m.ground.into_iter().map(Piece::Ground));
                    pieces.extend(m.solid.into_iter().map(Piece::Solid));
                    pieces.extend(m.decal.into_iter().map(Piece::Decal));
                    pieces.extend(m.detail.into_iter().map(Piece::Detail));
                    pieces.extend(m.groves.into_iter().map(Piece::Grove));
                    for (kind, list) in m.parked.into_iter().enumerate() {
                        if !list.is_empty() {
                            pieces.push_back(Piece::Parked(kind, list));
                        }
                    }
                    let gpu = GpuTile::new(roads.world.frame);
                    self.uploads.push_back(Upload { tile: t, roads, gpu, pieces });
                }
                Made::Overlay(t, chunks) => {
                    q.busy.remove(&Task::Overlay(t));
                    drop(q);
                    if let Some(l) = self.tiles.get_mut(&t) {
                        let list: Vec<_> =
                            chunks.iter().map(|c| Renderer::upload_chunk(ctx, c)).collect();
                        l.gpu.overlay = Some(list);
                    }
                }
            }
        }
        while budget > 0 {
            let Some(u) = self.uploads.front_mut() else { break };
            let Some(piece) = u.pieces.pop_front() else {
                let u = self.uploads.pop_front().unwrap();
                self.tiles.insert(u.tile, Loaded { roads: u.roads, gpu: u.gpu });
                continue;
            };
            budget -= piece.bytes() as i64 + 4096;
            let g = &mut u.gpu;
            match piece {
                Piece::Ground(p) => g.ground.push(Renderer::upload_patch(ctx, &p)),
                Piece::Solid(c) => g.solid.push(Renderer::upload_chunk(ctx, &c)),
                Piece::Decal(c) => g.decal.push(Renderer::upload_chunk(ctx, &c)),
                Piece::Detail(c) => g.detail.push(Renderer::upload_chunk(ctx, &c)),
                Piece::Grove(t) => g.groves.push(Renderer::upload_grove(ctx, &t)),
                Piece::Parked(kind, list) => {
                    g.parked.push((kind, Renderer::upload_cars(ctx, &list), list.len()))
                }
            }
        }

        self.draw_globe.clear();
        self.draw_tiles.clear();
        self.wanted.clear();
        for face in 0..6 {
            self.visit((face, 0, 0, 0), v);
        }
        self.evict(ctx, v);
        if v.overlay {
            for (&t, l) in &self.tiles {
                let d = l.gpu.frame.origin().distance(v.eye);
                if l.gpu.overlay.is_none() && d < 5000.0 {
                    let roads = Some(l.roads.clone());
                    self.wanted.push(Job { rank: d as f32 / 5000.0, task: Task::Overlay(t), roads });
                }
            }
        }
        let mut q = self.shared.0.lock().unwrap();
        self.wanted.retain(|j| !q.busy.contains(&j.task));
        self.wanted.sort_by(|a, b| b.rank.total_cmp(&a.rank));
        let count = self.wanted.len();
        q.jobs = std::mem::take(&mut self.wanted);
        drop(q);
        if count > 0 {
            self.shared.1.notify_all();
        }
    }

    /// Distance from the camera to the nearest point of a square, roughly.
    fn distance(&self, s: Square, v: &View) -> (f64, f64) {
        let p = &self.planet;
        let f = p.frame(s.0 as usize, s.1 as u32, s.2, s.3);
        let size = p.radius * std::f64::consts::FRAC_PI_2 / (1u64 << s.1) as f64;
        let angle = f.up.dot(v.eye.normalize()).clamp(-1.0, 1.0).acos();
        // Squares are up to 1.41 times as wide along the diagonal.
        let along = (angle * p.radius - size * 0.62).max(0.0);
        (along.hypot(v.altitude), size)
    }

    /// How far tiles are detailed: farther from high up, where the ground itself is far.
    fn detail_reach(&self, v: &View) -> f64 {
        self.view_distance.max((v.altitude * 1.5).min(14_000.0))
    }

    fn visit(&mut self, s: Square, v: &View) {
        let (distance, size) = self.distance(s, v);
        if distance > v.reach * 1.15 + size * 0.2 {
            return; // beyond the horizon
        }
        let (face, level, i, j) = s;
        let deepest = level as u32 == self.planet.level;
        if deepest {
            let tile = self.planet.join(face as usize, i, j);
            let reach = self.detail_reach(v);
            if distance < reach {
                if self.tiles.contains_key(&tile) {
                    self.draw_tiles.push(tile);
                    return;
                }
                if !self.uploads.iter().any(|u| u.tile == tile) {
                    let rank = (distance / reach) as f32 * 0.5;
                    self.wanted.push(Job { rank, task: Task::Tile(tile), roads: None });
                }
            }
        } else if distance < size * 1.6 {
            let children = [(0, 0), (1, 0), (0, 1), (1, 1)]
                .map(|(a, b)| (face, level + 1, i * 2 + a, j * 2 + b));
            let mut ready = true;
            for c in children {
                match self.nodes.get_mut(&c) {
                    Some(n) => n.used = self.frame,
                    None => {
                        ready = false;
                        let rank = (distance / size) as f32 * 0.2;
                        self.wanted.push(Job { rank, task: Task::Globe(c), roads: None });
                    }
                }
            }
            if ready {
                for c in children {
                    self.visit(c, v);
                }
                return;
            }
        }
        match self.nodes.get_mut(&s) {
            Some(n) => {
                n.used = self.frame;
                self.draw_globe.push(s);
            }
            None => self.wanted.push(Job { rank: 0.0, task: Task::Globe(s), roads: None }),
        }
    }

    fn evict(&mut self, ctx: &mut dyn RenderingBackend, v: &View) {
        if self.nodes.len() > 1200 {
            let old = self.frame.saturating_sub(240);
            let gone: Vec<Square> =
                self.nodes.iter().filter(|(_, n)| n.used < old).map(|(s, _)| *s).take(16).collect();
            for s in gone {
                self.nodes.remove(&s).unwrap().gpu.delete(ctx);
            }
        }
        // Keep tiles a little longer than needed, so turning back does not reload them.
        let limit = self.detail_reach(v) * 1.3 + self.planet.tile_size as f64;
        let level = self.planet.level as u8;
        let far = self.tiles.keys().copied().find(|&t| {
            let (f, i, j) = self.planet.split(t);
            self.distance((f as u8, level, i, j), v).0 > limit
        });
        if let Some(t) = far {
            let l = self.tiles.remove(&t).unwrap();
            l.gpu.delete(ctx);
            self.shared.0.lock().unwrap().trash.push(l.roads);
            self.shared.1.notify_one();
        }
    }

    pub fn globe(&self) -> Vec<&GpuGlobe> {
        self.draw_globe.iter().map(|s| &self.nodes[s].gpu).collect()
    }

    pub fn detailed(&self) -> Vec<&GpuTile> {
        self.draw_tiles.iter().filter_map(|t| self.tiles.get(t)).map(|l| &l.gpu).collect()
    }

    /// Ground height above the sea, from the detailed tile if it is loaded.
    pub fn ground(&self, dir: DVec3) -> f64 {
        let h = match self.tiles.get(&self.planet.tile_at(dir)) {
            Some(l) => l.roads.world.terrain.height(l.gpu.frame.flat(dir)),
            None => self.planet.height_at(dir),
        };
        h.max(0.0) as f64
    }
}
