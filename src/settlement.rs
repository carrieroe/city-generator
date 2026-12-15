//! Decides how many cities and villages a tile of the planet gets, and where they go.

use crate::planet::{Frame, Planet};
use crate::rng::Rng;
use glam::{vec2, Vec2};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub enum SettlementKind {
    City,
    Village,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub enum StreetPlan {
    /// Gently warped grid.
    Grid,
    /// Rings and spokes around a central roundabout.
    Radial,
    /// Irregular lanes with cul-de-sacs.
    Organic,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Settlement {
    pub id: usize,
    pub name: String,
    pub kind: SettlementKind,
    pub plan: StreetPlan,
    pub center: Vec2,
    pub radius: f32,
    /// Road node nearest the middle of the settlement.
    pub center_node: usize,
}

const STARTS: [&str; 30] = [
    "Alder", "Ash", "Birch", "Black", "Bram", "Bright", "Brook", "Clear", "Crow", "East", "Elm",
    "Fair", "Fern", "Glen", "Gold", "Green", "Hart", "Hazel", "High", "Kings", "Lang", "Maple",
    "Mill", "North", "Oak", "Raven", "Rose", "Stone", "West", "Wood",
];
const CITY_ENDS: [&str; 8] = ["ford", "port", "burgh", "minster", "haven", "chester", "ton", "bridge"];
const VILLAGE_ENDS: [&str; 10] =
    ["ham", "by", "stead", "wick", "ley", "combe", "thorpe", "dale", "well", "field"];

/// Semi-random `(cities, villages)` for a tile, from how attractive the land is (0 to 1).
/// Crowded regions get a city in most tiles, remote ones only the odd village.
pub fn settlement_counts(density: f32, rng: &mut Rng) -> (usize, usize) {
    let city = rng.chance(0.03 + 0.55 * density * density);
    let villages = density * 3.6 * rng.range(0.4, 1.4) + rng.f() * 0.9 - 0.25;
    (city as usize, villages.max(0.0) as usize)
}

/// Settlements of one tile. Uses only the planet's natural ground, so the result is known
/// before the tile itself has been generated.
pub fn place(planet: &Planet, tile: u32) -> Vec<Settlement> {
    let capital = tile == planet.capital;
    if planet.gate_bits(tile) == 0 && !capital {
        return Vec::new();
    }
    let frame = planet.tile_frame(tile);
    let bounds = planet.bounds(tile);
    let density = planet.density(frame.up);
    let mut rng = Rng::new(planet.config.seed ^ 0x70, tile as u64);
    if density <= 0.0 && !capital {
        return Vec::new();
    }
    let (mut cities, villages) = settlement_counts(density, &mut rng);
    if capital {
        cities = 1;
    }
    let mut out: Vec<Settlement> = Vec::new();
    for k in 0..cities + villages {
        let is_city = k < cities;
        let wanted = match (is_city, capital) {
            (true, true) => 1000.0,
            (true, false) => rng.range(330.0, 900.0) * (0.6 + 0.5 * density),
            _ => rng.range(140.0, 260.0),
        };
        let radius = f32::min(wanted, (bounds.inner - 170.0) / 1.45);
        let reach = radius * 1.35 + 150.0;
        let site = find_site(&mut rng, planet, &frame, &out, radius, capital && k == 0, |p| {
            bounds.depth(p) > reach
        });
        let Some(center) = site else { continue };
        let kind = if is_city { SettlementKind::City } else { SettlementKind::Village };
        let plan = match kind {
            SettlementKind::City if radius > 330.0 && rng.chance(0.4) => StreetPlan::Radial,
            SettlementKind::City => StreetPlan::Grid,
            SettlementKind::Village => StreetPlan::Organic,
        };
        let name = loop {
            let ends: &[&str] = if is_city { &CITY_ENDS } else { &VILLAGE_ENDS };
            let mut n = format!("{}{}", rng.pick(&STARTS), rng.pick(ends));
            if rng.chance(0.2) {
                n = format!("{} {}", rng.pick(&["Upper", "Lower", "Little", "Great", "New"]), n);
            }
            if out.iter().all(|s| s.name != n) {
                break n;
            }
        };
        out.push(Settlement { id: out.len(), name, kind, plan, center, radius, center_node: 0 });
    }
    out
}

fn find_site(
    rng: &mut Rng,
    planet: &Planet,
    frame: &Frame,
    placed: &[Settlement],
    radius: f32,
    must: bool,
    inside: impl Fn(Vec2) -> bool,
) -> Option<Vec2> {
    let span = planet.tile_size * 0.6;
    let mut best: Option<(f32, Vec2)> = None;
    let mut looked = 0;
    for _ in 0..400 {
        let p = vec2(rng.range(-span, span), rng.range(-span, span));
        let gap = placed
            .iter()
            .map(|s| s.center.distance(p) - s.radius - radius)
            .fold(f32::MAX, f32::min);
        if gap < 230.0 || !inside(p) {
            continue;
        }
        looked += 1;
        if looked > 36 {
            break;
        }
        let (mut lo, mut hi, mut wet) = (f32::MAX, f32::MIN, 0);
        const SPOTS: i32 = 13;
        for k in 0..SPOTS {
            let a = k as f32 * 2.4;
            let reach = radius * (k as f32 / (SPOTS - 1) as f32).sqrt();
            let h = planet.height_at(frame.dir(p + vec2(a.cos(), a.sin()) * reach));
            lo = lo.min(h);
            hi = hi.max(h);
            wet += (h < 1.0) as i32;
        }
        if wet > 1 && !must {
            continue;
        }
        let relief = (hi - lo) / (2.0 * radius);
        if relief > 0.30 && !must {
            continue;
        }
        // Prefer gentle, dry ground, with enough noise to keep layouts varied.
        let score = relief * 2.5 + wet as f32 * 0.5 + rng.f() * 0.5;
        if best.map_or(true, |(s, _)| score < s) {
            best = Some((score, p));
        }
    }
    best.map(|(_, p)| p).or(must.then_some(Vec2::ZERO))
}