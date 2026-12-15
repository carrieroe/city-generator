//! Scripted cameras: the screenshot tour and the frame-rate benchmark.

use crate::camera::Camera;
use city_generator::geom::{flat, lift};
use city_generator::network::{Control, Edge, Node};
use city_generator::settlement::SettlementKind;
use city_generator::World;
use macroquad::prelude::*;

pub enum Place {
    /// Height above the sea and pitch, over the capital.
    Above(f64, f64),
    /// Target, yaw, distance and height.
    At(Vec3, f32, f32, f32),
}

pub struct Shot {
    pub name: &'static str,
    pub place: Place,
    pub overlay: bool,
}

/// Views that show off each kind of feature of a tile, and of its planet.
pub fn shots(w: &World) -> Vec<Shot> {
    let mut out = Vec::new();
    let radius = w.planet.radius;
    for (name, height, pitch) in [
        ("01-planet", radius * 1.9, -1.50),
        ("02-orbit", (radius * 0.22).min(400_000.0), -0.75),
        ("03-high", 9000.0, -0.6),
    ] {
        out.push(Shot { name, place: Place::Above(height, pitch), overlay: false });
    }
    let mut add = |name, target: Vec3, yaw, back, up, overlay| {
        out.push(Shot { name, place: Place::At(target, yaw, back, up), overlay })
    };
    let ground = |p: Vec2| lift(p, w.terrain.height(p));
    let net = &w.roads;
    for (kind, names) in [
        (SettlementKind::City, ["04-city", "05-city-centre", "06-city-street"]),
        (SettlementKind::Village, ["07-village", "08-village-centre", "09-village-street"]),
    ] {
        let Some(s) = w.settlements.iter().find(|s| s.kind == kind) else { continue };
        let c = ground(s.center);
        add(names[0], c, 0.6, s.radius * 1.5, s.radius * 0.8, false);
        add(names[1], c, 2.2, 150.0, 85.0, false);
        let offset = |e: &Edge| {
            (flat(e.points[e.points.len() / 2]).distance(s.center) - s.radius * 0.35).abs()
        };
        let e = net
            .edges
            .iter()
            .filter(|e| e.settlement == Some(s.id) && e.length > 70.0)
            .min_by(|a, b| offset(a).total_cmp(&offset(b)));
        if let Some(e) = e {
            let p = net.open_road(e.id);
            let d = flat(p[p.len() / 2] - p[0]).normalize();
            add(names[2], p[p.len() / 2] + Vec3::Y * 1.5, d.y.atan2(d.x), 28.0, 3.5, false);
        }
    }
    let signals = |c: &Control| matches!(c, Control::Signals { .. });
    let round = |c: &Control| matches!(c, Control::Roundabout { .. });
    let mut node = |name, f: &dyn Fn(&Node) -> bool, back, up, overlay| {
        // The busiest junction of its kind.
        if let Some(n) = net.nodes.iter().filter(|n| f(n)).max_by_key(|n| (n.arms.len(), n.id)) {
            let d = n.arms[0].dir;
            add(name, n.pos, d.y.atan2(d.x) + 0.35, back, up, overlay);
        }
    };
    node("10-signals", &|n| signals(&n.control), 48.0, 24.0, false);
    node("11-signals-lanes", &|n| signals(&n.control), 34.0, 40.0, true);
    node("12-roundabout", &|n| round(&n.control), 62.0, 38.0, false);
    node("13-border", &|n| n.is_border(), 60.0, 30.0, false);
    if let Some(e) =
        net.edges.iter().filter(|e| e.settlement.is_none()).max_by(|a, b| a.length.total_cmp(&b.length))
    {
        let p = net.open_road(e.id);
        let d = flat(p[p.len() / 2] - p[p.len() / 2 - 1]).normalize();
        add("14-country-road", p[p.len() / 2], d.y.atan2(d.x) + 0.2, 90.0, 30.0, false);
    }
    if let Some(p) = w.parking.iter().max_by_key(|p| p.stalls.len()) {
        let c = p.pad.rect.center;
        let v = p.pad.rect.v();
        add("15-car-park", lift(c, p.pad.height(c)), v.y.atan2(v.x) + 0.3, 52.0, 34.0, false);
    }
    out
}

/// Parts of the benchmark flight: name and length in seconds.
pub const FLIGHT: [(&str, f64); 6] = [
    ("over the roofs, 40 m up at 40 m/s", 8.0),
    ("250 m up at 250 m/s", 8.0),
    ("1.5 km up at 1.2 km/s", 8.0),
    ("climb into space", 10.0),
    ("drop down elsewhere", 10.0),
    ("low over new land at 100 m/s", 8.0),
];

/// Moves the camera for one frame of the benchmark. `t` is the time within part `leg`.
pub fn fly(cam: &mut Camera, leg: usize, t: f64, dt: f64, radius: f64, ground: f64) {
    let share = t / FLIGHT[leg].1;
    let space = radius * 1.5;
    let (above, speed) = match leg {
        0 => (40.0, 40.0),
        1 => (250.0, 250.0),
        2 => (1500.0, 1200.0),
        3 => {
            let h = 1500.0 * (space / 1500.0).powf(share);
            (h, h * 0.35)
        }
        4 => {
            let h = space * (90.0 / space).powf(share);
            (h, h * 0.35)
        }
        _ => (90.0, 100.0),
    };
    cam.travel(radius, speed * dt, 0.0);
    cam.turn(0.12 * dt);
    let goal = ground + above;
    cam.height += (goal - cam.height) * (dt * 4.0).min(1.0);
    let pitch = -0.28 - 1.1 * ((cam.height - ground) / (radius * 1.2)).clamp(0.0, 1.0);
    cam.pitch += (pitch - cam.pitch) * (dt * 2.0).min(1.0);
}

/// Frame times of one part of the flight, in milliseconds.
pub fn summary(times: &[f32]) -> String {
    let mut t = times.to_vec();
    t.sort_by(f32::total_cmp);
    let n = t.len().max(1);
    let at = |q: f32| t.get(((n - 1) as f32 * q) as usize).copied().unwrap_or(0.0);
    let mean = t.iter().sum::<f32>() / n as f32;
    let slow = t.iter().filter(|v| **v > 16.7).count();
    format!(
        "{:5.0} fps   median {:5.2} ms   99% under {:5.2} ms   worst {:5.2} ms   over 16.7 ms: {slow} of {n}",
        1000.0 / mean.max(0.001),
        at(0.5),
        at(0.99),
        at(1.0)
    )
}
