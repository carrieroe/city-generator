//! A camera that flies around a globe: "level" always means level where you are.

use city_generator::planet::Frame;
use macroquad::prelude::glam::DVec3;
use macroquad::prelude::*;

pub struct Camera {
    /// Straight up from the planet's centre to the camera.
    pub zenith: DVec3,
    /// Metres above the sea.
    pub height: f64,
    /// Level direction the camera faces.
    ahead: DVec3,
    pub pitch: f64,
    /// Set with the mouse wheel.
    pub pace: f64,
    last_mouse: Vec2,
    /// Ground height below, as of the last frame.
    ground: Option<f64>,
}

impl Camera {
    pub fn new(zenith: DVec3, height: f64) -> Camera {
        Camera {
            zenith,
            height,
            ahead: zenith.any_orthonormal_vector(),
            pitch: -1.3,
            pace: 1.0,
            last_mouse: mouse_position().into(),
            ground: None,
        }
    }

    pub fn forward(&self) -> DVec3 {
        self.ahead * self.pitch.cos() + self.zenith * self.pitch.sin()
    }

    pub fn up(&self) -> DVec3 {
        self.zenith * self.pitch.cos() - self.ahead * self.pitch.sin()
    }

    pub fn eye(&self, radius: f64) -> DVec3 {
        self.zenith * (radius + self.height)
    }

    /// Places the camera `back` metres from a point and `up` metres above it, looking at it.
    pub fn look(&mut self, frame: &Frame, target: Vec3, yaw: f32, back: f32, up: f32) {
        let level = vec3(yaw.cos(), 0.0, yaw.sin());
        let eye = frame.to_planet(target - level * back + Vec3::Y * up);
        let view = (frame.to_planet(target) - eye).normalize();
        self.zenith = eye.normalize();
        self.height = eye.length() - frame.radius;
        self.pitch = view.dot(self.zenith).clamp(-1.0, 1.0).asin();
        self.ahead = (view - self.zenith * view.dot(self.zenith)).normalize();
        self.ground = None;
    }

    /// Goes above a place and looks down on it, `height` metres above the sea.
    pub fn above(&mut self, place: DVec3, height: f64, pitch: f64) {
        self.zenith = place.normalize();
        let pole = if self.zenith.y.abs() < 0.98 { DVec3::Y } else { DVec3::X };
        self.ahead = (pole - self.zenith * pole.dot(self.zenith)).normalize();
        self.height = height;
        self.pitch = pitch;
        self.ground = None;
    }

    pub fn turn(&mut self, angle: f64) {
        let right = self.ahead.cross(self.zenith);
        self.ahead = (self.ahead * angle.cos() + right * angle.sin()).normalize();
    }

    /// Moves level over the surface, following its curve.
    pub fn travel(&mut self, radius: f64, forward: f64, sideways: f64) {
        let way = self.ahead * forward + self.ahead.cross(self.zenith) * sideways;
        let distance = way.length();
        if distance < 1e-9 {
            return;
        }
        let way = way / distance;
        let (s, c) = (distance / (radius + self.height)).sin_cos();
        let along = self.ahead.dot(way);
        let rest = self.ahead - way * along;
        let turned = way * c - self.zenith * s;
        self.zenith = (self.zenith * c + way * s).normalize();
        let ahead = rest + turned * along;
        self.ahead = (ahead - self.zenith * ahead.dot(self.zenith)).normalize();
    }

    /// Metres per second at the current height: slow near the ground, fast in space.
    pub fn speed(&self) -> f64 {
        let above = self.height - self.ground.unwrap_or(0.0);
        (12.0 + above.max(0.0) * 0.8) * self.pace
    }

    /// Reacts to mouse and keyboard.
    pub fn steer(&mut self, radius: f64, dt: f64, ui_busy: bool, typing: bool) {
        let mouse: Vec2 = mouse_position().into();
        let delta = (mouse - self.last_mouse).as_dvec2();
        self.last_mouse = mouse;
        let drag = is_mouse_button_down(MouseButton::Right)
            || (is_mouse_button_down(MouseButton::Left) && !ui_busy);
        if drag {
            self.turn(delta.x * 0.0035);
            self.pitch -= delta.y * 0.0035;
        }
        let wheel = mouse_wheel().1;
        if wheel != 0.0 && !ui_busy {
            self.pace = (self.pace * if wheel > 0.0 { 1.25 } else { 0.8 }).clamp(0.1, 10.0);
        }
        if !typing {
            let key = |a, b| is_key_down(a) as i32 as f64 - is_key_down(b) as i32 as f64;
            let boost = if is_key_down(KeyCode::LeftShift) { 4.0 } else { 1.0 };
            let step = self.speed() * boost * dt;
            let ways = [key(KeyCode::W, KeyCode::S), key(KeyCode::D, KeyCode::A)];
            let norm = ways[0].hypot(ways[1]).max(1.0);
            self.travel(radius, step * ways[0] / norm, step * ways[1] / norm);
            // Climbing is proportional to height, so that it never overshoots the ground.
            self.height += step * key(KeyCode::E, KeyCode::Q);
            self.turn(key(KeyCode::Right, KeyCode::Left) * dt * 1.3);
            self.pitch += key(KeyCode::Up, KeyCode::Down) * dt;
        }
        self.pitch = self.pitch.clamp(-1.55, 1.55);
        self.height = self.height.min(radius * 4.0);
    }

    /// Stays above the ground, and rises and falls with it when flying low.
    pub fn settle(&mut self, ground: f64) {
        if let Some(before) = self.ground {
            let above = self.height - before;
            let hug = (1.0 - (above - 60.0) / 400.0).clamp(0.0, 1.0);
            self.height += (ground - before) * hug;
        }
        self.height = self.height.max(ground + 1.7);
        self.ground = Some(ground);
    }
}
