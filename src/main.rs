//! Interactive viewer and command-line front end for the generator.

#[path = "viewer/camera.rs"]
mod camera;
#[path = "viewer/render.rs"]
mod render;
#[path = "viewer/stream.rs"]
mod stream;
#[path = "viewer/tour.rs"]
mod tour;
#[path = "viewer/ui.rs"]
mod ui;

use camera::Camera;
use city_generator::geom::lift;
use city_generator::mesh::{CarInstance, VEHICLES};
use city_generator::planet::{MAX_DIAMETER_KM, MIN_DIAMETER_KM, PRESETS};
use city_generator::settlement::SettlementKind;
use city_generator::traffic::{Roads, Traffic};
use city_generator::{rng::Rng, Planet, PlanetConfig, World};
use macroquad::prelude::glam::DVec3;
use macroquad::prelude::*;
use render::{Renderer, View};
use std::collections::{HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{channel, Receiver};
use std::sync::Arc;
use stream::Stream;
use tour::{Place, Shot};

const HELP: &str = "\
City Generator

USAGE: city-generator [OPTIONS]

  --diameter <KM>   Planet diameter in kilometres, 8 to 14000, or one of:
                    tiny (10), small (100, default), medium (1000),
                    moon (3474), earth (12742)
  --seed <N>        Planet seed (default 1)
  --hills <0..1>    0 is flat, 1 is mountainous (default 0.45)
  --water <0..0.9>  Share of the surface under the sea (default 0.45)
  --traffic <0..2>  Amount of traffic (default 1)
  --export <FILE>   Write the capital's tile (roads, lanes, buildings...) as JSON
  --headless        Generate (and export) without opening a window
  --shots <DIR>     Save a set of screenshots to a folder, then exit
  --bench           Fly around planets of several sizes and report frame times
                    (only the given size if --diameter is used)
  --help            Show this text";

struct Args {
    config: PlanetConfig,
    sized: bool,
    traffic: f32,
    export: Option<PathBuf>,
    headless: bool,
    shots: Option<PathBuf>,
    bench: bool,
}

fn parse_args() -> Result<Args, String> {
    let mut out = Args {
        config: PlanetConfig::default(),
        sized: false,
        traffic: 1.0,
        export: None,
        headless: false,
        shots: None,
        bench: false,
    };
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut value = || args.next().ok_or(format!("{a} needs a value"));
        let number = |v: String, lo: f64, hi: f64| {
            let n = v.parse::<f64>().ok().filter(|v| v.is_finite());
            let n = n.ok_or(format!("{v} is not a number"))?;
            if n < lo || n > hi {
                return Err(format!("{a} must be {lo} to {hi}"));
            }
            Ok(n)
        };
        match a.as_str() {
            "--diameter" => {
                let v = value()?;
                let preset = PRESETS.iter().find(|p| p.0.eq_ignore_ascii_case(&v));
                out.config.diameter_km = match preset {
                    Some(p) => p.1,
                    None => number(v, MIN_DIAMETER_KM, MAX_DIAMETER_KM)?,
                };
                out.sized = true;
            }
            "--hills" => out.config.hilliness = number(value()?, 0.0, 1.0)? as f32,
            "--water" => out.config.water = number(value()?, 0.0, 0.9)? as f32,
            "--traffic" => out.traffic = number(value()?, 0.0, 2.0)? as f32,
            "--seed" => {
                out.config.seed = value()?.parse().map_err(|_| "--seed must be a whole number")?
            }
            "--export" => out.export = Some(value()?.into()),
            "--shots" => out.shots = Some(value()?.into()),
            "--headless" => out.headless = true,
            "--bench" => out.bench = true,
            "--help" | "-h" => {
                println!("{HELP}");
                std::process::exit(0);
            }
            _ => return Err(format!("unknown option {a}\n\n{HELP}")),
        }
    }
    Ok(out)
}

/// 1234567 -> "1,234,567"
fn grouped(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    out
}

fn print_tile(w: &World) {
    let s = w.stats();
    println!("Tile {} ({:.1} km across)", w.tile, w.planet.tile_size / 1000.0);
    println!("  settlements  {} cities, {} villages", s.cities, s.villages);
    println!("  roads        {:.1} km, {} lanes", s.road_km, s.lanes);
    println!(
        "  junctions    {} ({} with signals, {} roundabouts)",
        s.junctions, s.signals, s.roundabouts
    );
    println!("  buildings    {}", s.buildings);
    println!("  car parks    {} with {} stalls", s.car_parks, s.stalls);
}

fn main() {
    let args = parse_args().unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(2);
    });
    if args.headless || args.export.is_some() {
        let planet = Arc::new(Planet::new(args.config, &|stage| println!("{stage}...")));
        let (cities, villages) = planet.census();
        println!("{} km planet, seed {}", args.config.diameter_km, args.config.seed);
        println!("  about {} cities and {} villages", grouped(cities), grouped(villages));
        let w = World::generate(&planet, planet.capital);
        print_tile(&w);
        if let Some(path) = &args.export {
            match w.export_json(path) {
                Ok(()) => println!("Wrote {}", path.display()),
                Err(e) => {
                    eprintln!("Could not write {}: {e}", path.display());
                    std::process::exit(1);
                }
            }
        }
        return;
    }
    let size = if args.bench { (1920, 1080) } else { (1440, 860) };
    let conf = Conf {
        window_title: "City Generator".into(),
        window_width: size.0,
        window_height: size.1,
        sample_count: 4,
        high_dpi: true,
        platform: miniquad::conf::Platform {
            swap_interval: args.bench.then_some(0),
            ..Default::default()
        },
        ..Default::default()
    };
    macroquad::Window::from_config(conf, run(args));
}

struct Ready {
    planet: Arc<Planet>,
    census: (u64, u64),
    /// The capital, when a tour of it was asked for.
    shots: Vec<Shot>,
}

enum Message {
    Progress(String),
    Done(Ready),
}

/// Surveys a planet in the background.
fn start(config: PlanetConfig, tour: bool) -> Receiver<Message> {
    let (tx, rx) = channel();
    std::thread::spawn(move || {
        let progress = std::sync::Mutex::new(tx.clone());
        let planet = Arc::new(Planet::new(config, &|s| {
            let _ = progress.lock().unwrap().send(Message::Progress(s.into()));
        }));
        let census = planet.census();
        let shots =
            if tour { tour::shots(&World::generate(&planet, planet.capital)) } else { vec![] };
        let _ = tx.send(Message::Done(Ready { planet, census, shots }));
    });
    rx
}

#[derive(Clone)]
struct Town {
    name: String,
    city: bool,
    tile: u32,
    /// On the flat map of its tile, with the ground height.
    center: Vec3,
    radius: f32,
}

fn towns_in(planet: &Planet, tile: u32) -> Vec<Town> {
    let frame = planet.tile_frame(tile);
    let town = |s: &city_generator::settlement::Settlement| Town {
        name: s.name.clone(),
        city: s.kind == SettlementKind::City,
        tile,
        center: lift(s.center, planet.height_at(frame.dir(s.center)).max(0.0)),
        radius: s.radius,
    };
    planet.settlements(tile).iter().map(town).collect()
}

/// Looks for settlements around a tile, nearest first.
fn search_near(planet: Arc<Planet>, tile: u32, count: usize) -> Receiver<Vec<Town>> {
    let (tx, rx) = channel();
    std::thread::spawn(move || {
        let (mut queue, mut seen) = (VecDeque::from([tile]), HashSet::from([tile]));
        let mut found = Vec::new();
        while let Some(t) = queue.pop_front() {
            found.extend(towns_in(&planet, t));
            if found.len() >= count || seen.len() > 3000 {
                break;
            }
            for side in 0..4 {
                let next = planet.neighbor(t, side).0;
                if seen.insert(next) {
                    queue.push_back(next);
                }
            }
        }
        found.truncate(count);
        let _ = tx.send(found);
    });
    rx
}

/// Finds some city anywhere on the planet.
fn search_random(planet: Arc<Planet>, seed: u64) -> Receiver<Vec<Town>> {
    let (tx, rx) = channel();
    std::thread::spawn(move || {
        let mut rng = Rng::new(seed, 1);
        let mut best = Vec::new();
        for _ in 0..4000 {
            let t = (rng.next_u64() % planet.tiles() as u64) as u32;
            if planet.gate_bits(t) == 0 {
                continue;
            }
            let mut towns = towns_in(&planet, t);
            towns.sort_by_key(|t| !t.city);
            if towns.first().is_some_and(|t| t.city) {
                best = towns;
                break;
            }
            if best.is_empty() {
                best = towns;
            }
        }
        best.truncate(1);
        let _ = tx.send(best);
    });
    rx
}

/// Slider position <-> diameter, on a logarithmic scale with round numbers.
fn diameter_from(t: f32) -> f64 {
    let d = MIN_DIAMETER_KM * (MAX_DIAMETER_KM / MIN_DIAMETER_KM).powf(t as f64);
    let step = 10f64.powf(d.log10().floor() - 1.0);
    ((d / step).round() * step).clamp(MIN_DIAMETER_KM, MAX_DIAMETER_KM)
}

fn slider_from(km: f64) -> f32 {
    ((km / MIN_DIAMETER_KM).ln() / (MAX_DIAMETER_KM / MIN_DIAMETER_KM).ln()).clamp(0.0, 1.0) as f32
}

/// The sun stands still over the planet, but is dragged along so that it is always a pleasant
/// time of day wherever the camera goes.
fn place_sun(sun: DVec3, zenith: DVec3) -> DVec3 {
    let cos = sun.dot(zenith).clamp(-1.0, 1.0);
    let angle = cos.acos().clamp(25f64.to_radians(), 62f64.to_radians());
    let side = (sun - zenith * cos).try_normalize().unwrap_or(zenith.any_orthonormal_vector());
    (zenith * angle.cos() + side * angle.sin()).normalize()
}

/// Tiles near enough to the camera to have traffic. Those that already do are kept longer.
fn busy_tiles(stream: &Stream, v: &View, now: &[Arc<Roads>]) -> Vec<Arc<Roads>> {
    if v.altitude > 5000.0 {
        return Vec::new();
    }
    let zenith = v.eye.normalize();
    let mut out: Vec<(f32, Arc<Roads>)> = Vec::new();
    for l in stream.tiles.values() {
        if l.roads.world.roads.lanes.is_empty() {
            continue;
        }
        let frame = &l.roads.world.frame;
        if frame.up.dot(zenith) < 0.5 {
            continue;
        }
        let d = frame.flat(zenith).abs() - Vec2::splat(stream.planet.tile_size * 0.5);
        let d = d.max(Vec2::ZERO).length();
        let has = now.iter().any(|r| Arc::ptr_eq(r, &l.roads));
        if d < if has { 3000.0 } else { 2300.0 } {
            out.push((d, l.roads.clone()));
        }
    }
    out.sort_by(|a, b| a.0.total_cmp(&b.0));
    out.into_iter().map(|t| t.1).collect()
}

fn car_instances(traffic: &Traffic, eye: DVec3, out: &mut [Vec<CarInstance>]) {
    out.iter_mut().for_each(|l| l.clear());
    for c in traffic.cars() {
        let head = (c.head - eye).as_vec3();
        if head.length_squared() > 4200.0 * 4200.0 {
            continue;
        }
        let ahead = (c.head - c.tail).as_vec3().normalize_or_zero();
        let pos = head - ahead * VEHICLES[c.kind][0] * 0.5;
        let [r, g, b] = c.color;
        out[c.kind].push(CarInstance {
            pos: pos.into(),
            color: [r, g, b, if c.braking { 255 } else { 0 }],
            heading: ahead.into(),
        });
    }
}

const PANEL: Color = Color::new(0.08, 0.10, 0.13, 0.88);

async fn run(args: Args) {
    let mut renderer = Renderer::new(unsafe { get_internal_gl().quad_context });
    macroquad::rand::srand(miniquad::date::now() as u64);
    let mut ui = ui::Ui::new();
    let mut config = args.config;
    let mut bench: VecDeque<f64> = VecDeque::new();
    if args.bench {
        bench.extend(PRESETS.iter().map(|p| p.1).filter(|_| !args.sized));
        if args.sized {
            bench.push_back(config.diameter_km);
        }
        config.diameter_km = bench.pop_front().unwrap();
    }
    let scripted = args.bench || args.shots.is_some();
    let mut seed_text = config.seed.to_string();
    let mut size_text = config.diameter_km.to_string();
    let mut size_t = slider_from(config.diameter_km);
    let mut job = Some(start(config, args.shots.is_some()));
    let mut stage = String::from("Starting");
    let mut stream: Option<Stream> = None;
    let mut census = (0, 0);
    let mut traffic = Traffic::new(config.seed);
    traffic.level = args.traffic;
    let mut busy: Vec<Arc<Roads>> = Vec::new();
    let mut cars: Vec<Vec<CarInstance>> = VEHICLES.iter().map(|_| Vec::new()).collect();
    let mut cam = Camera::new(DVec3::Z, 1000.0);
    let mut sun = DVec3::new(0.3, 0.5, 0.8).normalize();
    let (mut shadows, mut trees, mut overlay, mut panel) = (true, true, false, true);
    let mut towns: Vec<Town> = Vec::new();
    let mut near: Option<(u32, Option<Receiver<Vec<Town>>>)> = None;
    let mut roll: Option<Receiver<Vec<Town>>> = None;
    let mut toast: Option<(String, f64)> = None;
    let mut queue: Vec<Shot> = Vec::new();
    let mut settle = 0;
    let (mut leg, mut clock) = (None::<usize>, 0.0f64);
    let mut times: Vec<f32> = Vec::new();
    let mut all_times: Vec<f32> = Vec::new();
    // For the benchmark: millions of triangles, and frames with the ground below detailed.
    let (mut drawn, mut detailed) = (0.0f64, 0usize);
    let mut parts = [0.0f32; 3];
    let mut last = std::time::Instant::now();
    let mut fps = 60.0f32;

    let visit = |cam: &mut Camera, planet: &Planet, t: &Town| {
        cam.look(&planet.tile_frame(t.tile), t.center, 0.7, t.radius * 1.5, t.radius * 0.75);
    };

    loop {
        let now = std::time::Instant::now();
        let frame_time = (now - last).as_secs_f32();
        last = now;
        fps += (1.0 / frame_time.max(1e-4) - fps) * 0.05;
        let dt = frame_time.min(0.1);

        let messages: Vec<Message> = job.iter().flat_map(|rx| rx.try_iter()).collect();
        for m in messages {
            match m {
                Message::Progress(s) => stage = s,
                Message::Done(r) => {
                    job = None;
                    census = r.census;
                    busy.clear();
                    let level = traffic.level;
                    traffic = Traffic::new(r.planet.config.seed);
                    traffic.level = level;
                    let home = r.planet.tile_frame(r.planet.capital).up;
                    cam.above(home, r.planet.radius * 1.5, -1.45);
                    if let Some(t) = towns_in(&r.planet, r.planet.capital).first() {
                        if !scripted || args.bench {
                            visit(&mut cam, &r.planet, t);
                        }
                    }
                    towns.clear();
                    near = None;
                    roll = None;
                    queue = r.shots;
                    queue.reverse();
                    leg = None;
                    match &mut stream {
                        Some(s) => {
                            s.set_planet(unsafe { get_internal_gl().quad_context }, r.planet)
                        }
                        None => stream = Some(Stream::new(r.planet)),
                    }
                }
            }
        }

        if let Some(stream) = &mut stream {
            let planet = stream.planet.clone();
            let radius = planet.radius;
            if args.bench {
                if let Some(k) = leg {
                    let ground = stream.ground(cam.zenith);
                    tour::fly(&mut cam, k, clock, dt as f64, radius, ground);
                }
            } else if args.shots.is_some() {
                let Some(s) = queue.last() else { break };
                overlay = s.overlay;
                let frame = planet.tile_frame(planet.capital);
                match s.place {
                    Place::Above(h, pitch) => cam.above(frame.up, h, pitch),
                    Place::At(p, yaw, back, up) => cam.look(&frame, p, yaw, back, up),
                }
            } else {
                cam.steer(radius, dt as f64, panel && ui.wants_mouse(), ui.typing());
            }
            let ground = stream.ground(cam.zenith);
            cam.settle(ground);
            sun = place_sun(sun, cam.zenith);
            let horizon = |h: f64| ((radius + h).powi(2) - radius * radius).max(0.0).sqrt();
            let mut view = View {
                eye: cam.eye(radius),
                forward: cam.forward(),
                up: cam.up(),
                sun,
                radius,
                height: cam.height,
                altitude: cam.height - ground,
                reach: horizon(cam.height) + horizon(planet.max_height() as f64),
                aspect: screen_width() / screen_height().max(1.0),
                // Signals repeat every minute, so this wraps without a jump.
                time: 0.0,
                shadows,
                trees,
                overlay,
            };
            let mut gl = unsafe { get_internal_gl() };
            gl.flush();
            let t0 = std::time::Instant::now();
            stream.update(gl.quad_context, &view);
            let t1 = std::time::Instant::now();
            busy = busy_tiles(stream, &view, &busy);
            traffic.set_tiles(&busy);
            traffic.step(dt, view.eye);

            let loaded = stream.idle();
            if args.shots.is_some() && loaded && settle == 0 {
                // Let the traffic spread out before the picture is taken.
                for _ in 0..900 {
                    traffic.step(0.05, view.eye);
                }
            }
            view.time = (traffic.time % 3600.0) as f32;
            car_instances(&traffic, view.eye, &mut cars);
            let t2 = std::time::Instant::now();
            renderer.draw(gl.quad_context, &view, &stream.globe(), &stream.detailed(), &cars);
            let spent = [t1 - t0, t2 - t1, t2.elapsed()].map(|d| d.as_secs_f32() * 1000.0);

            if let (Some(dir), Some(s)) = (&args.shots, queue.last()) {
                settle = if loaded { settle + 1 } else { 0 };
                if settle > 2 {
                    settle = 0;
                    let _ = std::fs::create_dir_all(dir);
                    // Read the back buffer before it is swapped away.
                    let path = dir.join(format!("{}.png", s.name));
                    get_screen_data().export_png(&path.to_string_lossy());
                    queue.pop();
                }
            }

            if args.bench {
                match leg {
                    None if loaded && job.is_none() => {
                        println!("\n{} km planet", planet.config.diameter_km);
                        (leg, clock) = (Some(0), 0.0);
                        times.clear();
                        all_times.clear();
                    }
                    Some(k) => {
                        times.push(frame_time * 1000.0);
                        drawn += renderer.drawn.1 as f64 / 1e6;
                        detailed += stream.tiles.contains_key(&planet.tile_at(cam.zenith)) as usize;
                        if frame_time > 0.0167 {
                            println!(
                                "    slow frame: {:.1} ms (loading {:.1}, cars {:.1}, drawing {:.1})",
                                frame_time * 1000.0, parts[0], parts[1], parts[2]
                            );
                        }
                        clock += dt as f64;
                        if clock > tour::FLIGHT[k].1 {
                            println!("  {:36} {}", tour::FLIGHT[k].0, tour::summary(&times));
                            println!(
                                "  {:36} {:.1} M triangles, {} cars, ground below detailed {:.0}% of the time",
                                "",
                                drawn / times.len() as f64,
                                traffic.count(),
                                detailed as f64 * 100.0 / times.len() as f64
                            );
                            (drawn, detailed) = (0.0, 0);
                            all_times.append(&mut times);
                            clock = 0.0;
                            leg = Some(k + 1);
                            if k + 1 == tour::FLIGHT.len() {
                                println!("  {:36} {}", "whole flight", tour::summary(&all_times));
                                let Some(next) = bench.pop_front() else { break };
                                config.diameter_km = next;
                                job = Some(start(config, false));
                                leg = None;
                                // Ignore the old planet until the new one is there.
                                while job.as_ref().is_some_and(|rx| {
                                    match rx.recv() {
                                        Ok(Message::Done(r)) => {
                                            let t = towns_in(&r.planet, r.planet.capital);
                                            let home = r.planet.tile_frame(r.planet.capital).up;
                                            cam.above(home, 800.0, -0.4);
                                            if let Some(t) = t.first() {
                                                visit(&mut cam, &r.planet, t);
                                            }
                                            busy.clear();
                                            traffic.set_tiles(&[]);
                                            let ctx = unsafe { get_internal_gl().quad_context };
                                            stream.set_planet(ctx, r.planet);
                                            false
                                        }
                                        Ok(_) => true,
                                        Err(_) => false,
                                    }
                                }) {}
                                job = None;
                            }
                        }
                    }
                    _ => {}
                }
            }

            parts = spent;

            // Keep the list of nearby places up to date.
            let tile = planet.tile_at(cam.zenith);
            if let Some(list) =
                near.as_ref().and_then(|n| n.1.as_ref()).and_then(|rx| rx.try_recv().ok())
            {
                towns = list;
                near.as_mut().unwrap().1 = None;
            }
            let searching = near.as_ref().is_some_and(|n| n.1.is_some());
            if !scripted && !searching && near.as_ref().map(|n| n.0) != Some(tile) {
                near = Some((tile, Some(search_near(planet.clone(), tile, 5))));
            }
            if let Some(list) = roll.as_ref().and_then(|rx| rx.try_recv().ok()) {
                if let Some(t) = list.first() {
                    visit(&mut cam, &planet, t);
                }
                roll = None;
            }
        } else {
            clear_background(Color::new(0.02, 0.03, 0.05, 1.0));
        }

        if scripted {
            next_frame().await;
            continue;
        }
        if is_key_pressed(KeyCode::Tab) {
            panel = !panel;
        }
        if is_key_pressed(KeyCode::L) && !ui.typing() {
            overlay = !overlay;
        }
        if panel {
            ui.begin();
            ui.title("City Generator");
            if ui.diameter(&mut size_text) {
                if let Ok(v) = size_text.parse::<f64>() {
                    size_t = slider_from(v.max(0.1));
                }
            }
            let typed = size_text.parse::<f64>().ok();
            let valid = typed.filter(|v| (MIN_DIAMETER_KM..=MAX_DIAMETER_KM).contains(v));
            let name = PRESETS
                .iter()
                .find(|p| Some(p.1) == valid)
                .map_or(String::new(), |p| format!("{} size", p.0));
            if ui.slider("size", "Planet", &name, &mut size_t) {
                size_text = diameter_from(size_t).to_string();
            }
            match valid {
                Some(d) => {
                    let area = std::f64::consts::PI * d * d;
                    ui.note(&format!("Surface {} km\u{b2}", grouped(area as u64)))
                }
                None => ui.note("Enter 8 to 14,000 km"),
            }
            if let Some(i) = ui.row(&["Tiny", "Small", "Med.", "Moon", "Earth"]) {
                size_t = slider_from(PRESETS[i].1);
                size_text = PRESETS[i].1.to_string();
            }
            let land = match config.hilliness {
                h if h < 0.15 => "Plains",
                h if h < 0.4 => "Rolling",
                h if h < 0.7 => "Hilly",
                _ => "Mountains",
            };
            ui.slider("hills", "Terrain", land, &mut config.hilliness);
            let mut sea = config.water / 0.9;
            if ui.slider("water", "Sea", &format!("{:.0}%", config.water * 100.0), &mut sea) {
                config.water = sea * 0.9;
            }
            let mut go = false;
            if ui.seed(&mut seed_text) {
                seed_text = macroquad::rand::gen_range(1, 999_999).to_string();
                go = true;
            }
            go |= ui.button(if job.is_some() { "Generating..." } else { "Generate" }, true);
            if let (true, None, Some(d)) = (go, &job, valid) {
                config.diameter_km = d;
                config.seed = seed_text.parse().unwrap_or(0);
                stage = "Starting".into();
                job = Some(start(config, false));
            }
            if let Some(stream) = &mut stream {
                let planet = stream.planet.clone();
                ui.note(&format!(
                    "{} cities, {} villages",
                    grouped(census.0),
                    grouped(census.1)
                ));
                let mut level = traffic.level / 2.0;
                let label = format!("{:.0}% ({} cars)", traffic.level * 100.0, traffic.count());
                if ui.slider("traffic", "Traffic", &label, &mut level) {
                    traffic.level = level * 2.0;
                }
                let mut far = (stream.view_distance / 1000.0 - 4.0) as f32 / 12.0;
                let label = format!("{:.0} km", stream.view_distance / 1000.0);
                if ui.slider("far", "Detail distance", &label, &mut far) {
                    stream.view_distance = (far as f64 * 12.0 + 4.0) * 1000.0;
                }
                ui.toggle("Show lanes (L)", &mut overlay);
                ui.toggle("Shadows", &mut shadows);
                ui.toggle("Trees and street furniture", &mut trees);
                ui.gap(2.0);
                match ui.row(&["From space", "Random city"]) {
                    Some(0) => cam.above(cam.zenith, planet.radius * 1.5, -1.45),
                    Some(_) if roll.is_none() => {
                        let seed = macroquad::rand::gen_range(0u64, u64::MAX);
                        roll = Some(search_random(planet.clone(), seed));
                    }
                    _ => {}
                }
                ui.note(if towns.is_empty() { "No towns nearby" } else { "Nearby" });
                for t in &towns {
                    let kind = if t.city { "city" } else { "village" };
                    if ui.button(&format!("{} ({kind})", t.name), false) {
                        visit(&mut cam, &planet, t);
                    }
                }
                if ui.button("Export this area as JSON", false) {
                    let text = export_here(stream, cam.zenith);
                    toast = Some((text, get_time() + 6.0));
                }
            }
            ui.end();
        }

        let (w, h) = (screen_width(), screen_height());
        let height = match cam.height {
            h if h < 10_000.0 => format!("{h:.0} m up"),
            h => format!("{} km up", grouped((h / 1000.0) as u64)),
        };
        let hint = format!(
            "Drag: look    WASD: fly    Q/E: down/up    Shift: faster    Wheel: speed    \
             Tab: hide panel    {height}    {fps:.0} fps"
        );
        let x = w - ui.width(&hint, 15.0) - 16.0;
        draw_rectangle(x - 10.0, h - 34.0, w, 34.0, Color::new(0.08, 0.10, 0.13, 0.6));
        ui.text(&hint, x, h - 12.0, 15.0, Color::new(0.9, 0.92, 0.94, 1.0));
        if job.is_some() {
            let x = (w - ui.width(&stage, 24.0)) * 0.5;
            draw_rectangle(x - 24.0, h * 0.5 - 34.0, w - 2.0 * x + 48.0, 54.0, PANEL);
            ui.text(&stage, x, h * 0.5 + 2.0, 24.0, WHITE);
        }
        if let Some((text, until)) = &toast {
            let x = (w - ui.width(text, 17.0)) * 0.5;
            draw_rectangle(x - 16.0, 16.0, w - 2.0 * x + 32.0, 36.0, PANEL);
            ui.text(text, x, 40.0, 17.0, WHITE);
            if get_time() > *until {
                toast = None;
            }
        }
        next_frame().await;
    }
}

/// Saves the tile below the camera.
fn export_here(stream: &Stream, zenith: DVec3) -> String {
    let tile = stream.planet.tile_at(zenith);
    let Some(l) = stream.tiles.get(&tile) else {
        return "Fly closer to the ground first".into();
    };
    let c = stream.planet.config;
    let name = format!("planet-{}km-seed{}-tile{tile}.json", c.diameter_km, c.seed);
    let path = std::env::current_dir().unwrap_or_default().join(Path::new(&name));
    match l.roads.world.export_json(&path) {
        Ok(()) => format!("Saved {}", path.display()),
        Err(e) => format!("Could not save: {e}"),
    }
}
