//! Gradient noise: 2D for street layouts, 3D for anything that covers the planet.

use glam::DVec3;

fn hash(seed: u32, x: i32, y: i32) -> u32 {
    let mut h = seed ^ (x as u32).wrapping_mul(0x85EB_CA6B) ^ (y as u32).wrapping_mul(0xC2B2_AE35);
    h = (h ^ (h >> 15)).wrapping_mul(0x2C1B_3C6D);
    h = (h ^ (h >> 12)).wrapping_mul(0x297A_2D39);
    h ^ (h >> 15)
}

/// Uniform `[0, 1)` value for an integer cell.
pub fn cell_hash(seed: u32, x: i32, y: i32) -> f32 {
    (hash(seed, x, y) >> 8) as f32 / (1u32 << 24) as f32
}

/// Gradient noise, roughly in `[-1, 1]`.
pub fn noise(seed: u32, x: f32, y: f32) -> f32 {
    let (xf, yf) = (x.floor(), y.floor());
    let (xi, yi) = (xf as i32, yf as i32);
    let (fx, fy) = (x - xf, y - yf);
    let fade = |t: f32| t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
    let grad = |dx: i32, dy: i32| {
        let a = cell_hash(seed, xi + dx, yi + dy) * std::f32::consts::TAU;
        a.cos() * (fx - dx as f32) + a.sin() * (fy - dy as f32)
    };
    let (u, v) = (fade(fx), fade(fy));
    let a = grad(0, 0) + (grad(1, 0) - grad(0, 0)) * u;
    let b = grad(0, 1) + (grad(1, 1) - grad(0, 1)) * u;
    (a + (b - a) * v) * 1.5
}

pub fn fbm(seed: u32, x: f32, y: f32, octaves: u32, gain: f32) -> f32 {
    let (mut sum, mut amp, mut freq, mut norm) = (0.0, 1.0, 1.0, 0.0);
    for o in 0..octaves {
        sum += amp * noise(seed.wrapping_add(o * 1013), x * freq, y * freq);
        norm += amp;
        amp *= gain;
        freq *= 2.03;
    }
    sum / norm
}

/// Directions to the edges of a cube, four of them repeated to make sixteen.
const EDGES: [[f32; 3]; 16] = [
    [1., 1., 0.], [-1., 1., 0.], [1., -1., 0.], [-1., -1., 0.], [1., 0., 1.], [-1., 0., 1.],
    [1., 0., -1.], [-1., 0., -1.], [0., 1., 1.], [0., -1., 1.], [0., 1., -1.], [0., -1., -1.],
    [1., 1., 0.], [-1., 1., 0.], [0., -1., 1.], [0., -1., -1.],
];

/// 3D gradient noise, roughly in `[-1, 1]`. Positions are `f64` because a planet's surface
/// is too large for `f32` to hold both the whole globe and its smallest bumps.
///
/// Nearly all generation time is spent here, so it avoids branches and library calls.
#[inline]
pub fn noise3(seed: u32, p: DVec3) -> f32 {
    let floor = |v: f64| {
        let k = v as i64;
        k - (v < k as f64) as i64
    };
    let (x, y, z) = (floor(p.x), floor(p.y), floor(p.z));
    let (fx, fy, fz) =
        ((p.x - x as f64) as f32, (p.y - y as f64) as f32, (p.z - z as f64) as f32);
    let fade = |t: f32| t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
    let (u, v, w) = (fade(fx), fade(fy), fade(fz));
    let hx = [x as u32, (x + 1) as u32].map(|k| k.wrapping_mul(0x85EB_CA6B) ^ seed);
    let hy = [y as u32, (y + 1) as u32].map(|k| k.wrapping_mul(0xC2B2_AE35));
    let hz = [z as u32, (z + 1) as u32].map(|k| k.wrapping_mul(0x27D4_EB2F));
    let grad = |i: usize, j: usize, k: usize| {
        let mut h = hx[i] ^ hy[j] ^ hz[k];
        h = (h ^ (h >> 15)).wrapping_mul(0x2C1B_3C6D);
        h = (h ^ (h >> 12)).wrapping_mul(0x297A_2D39);
        let g = &EDGES[(h >> 28) as usize];
        g[0] * (fx - i as f32) + g[1] * (fy - j as f32) + g[2] * (fz - k as f32)
    };
    let mix = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let plane = |k: usize| {
        mix(
            mix(grad(0, 0, k), grad(1, 0, k), u),
            mix(grad(0, 1, k), grad(1, 1, k), u),
            v,
        )
    };
    mix(plane(0), plane(1), w) * 1.25
}
pub fn fbm3(seed: u32, p: DVec3, octaves: u32, gain: f32) -> f32 {
    let (mut sum, mut amp, mut freq, mut norm) = (0.0, 1.0, 1.0, 0.0);
    for o in 0..octaves {
        sum += amp * noise3(seed.wrapping_add(o * 1013), p * freq);
        norm += amp;
        amp *= gain;
        freq *= 2.03;
    }
    sum / norm
}