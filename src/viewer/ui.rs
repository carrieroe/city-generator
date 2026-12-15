//! A small immediate-mode panel: just the widgets this app needs.

use macroquad::prelude::*;

const WIDTH: f32 = 290.0;
const PAD: f32 = 14.0;
const INK: Color = Color::new(0.93, 0.94, 0.95, 1.0);
const DIM: Color = Color::new(0.66, 0.70, 0.74, 1.0);
const FIELD: Color = Color::new(1.0, 1.0, 1.0, 0.09);
const HOVER: Color = Color::new(1.0, 1.0, 1.0, 0.17);
const ACCENT: Color = Color::new(0.98, 0.70, 0.26, 1.0);

pub struct Ui {
    font: Option<Font>,
    y: f32,
    /// Widget being dragged or typed into.
    active: Option<&'static str>,
    height: f32,
}

impl Ui {
    pub fn new() -> Ui {
        // A system font if there is one; the built-in bitmap font otherwise.
        let font = [
            "C:\\Windows\\Fonts\\segoeui.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
        .iter()
        .find_map(|p| std::fs::read(p).ok())
        .and_then(|b| load_ttf_font_from_bytes(&b).ok());
        Ui { font, y: 0.0, active: None, height: 300.0 }
    }

    pub fn text(&self, s: &str, x: f32, y: f32, size: f32, color: Color) {
        draw_text_ex(
            s,
            x.round(),
            y.round(),
            TextParams {
                font: self.font.as_ref(),
                font_size: size as u16,
                color,
                ..Default::default()
            },
        );
    }

    pub fn width(&self, s: &str, size: f32) -> f32 {
        measure_text(s, self.font.as_ref(), size as u16, 1.0).width
    }

    /// Whether the mouse or keyboard belongs to the panel right now.
    pub fn wants_mouse(&self) -> bool {
        let (x, y) = mouse_position();
        self.active.is_some() || (x < WIDTH + 20.0 && y < self.height + 20.0)
    }

    pub fn typing(&self) -> bool {
        matches!(self.active, Some("seed" | "diameter"))
    }

    pub fn begin(&mut self) {
        draw_rectangle(10.0, 10.0, WIDTH, self.height, Color::new(0.08, 0.10, 0.13, 0.86));
        self.y = 10.0 + PAD;
        if !is_mouse_button_down(MouseButton::Left) && !self.typing() {
            self.active = None;
        }
    }

    pub fn end(&mut self) {
        self.height = self.y + PAD - 10.0;
    }

    pub fn title(&mut self, s: &str) {
        self.text(s, 10.0 + PAD, self.y + 17.0, 22.0, INK);
        self.y += 32.0;
    }

    pub fn note(&mut self, s: &str) {
        self.text(s, 10.0 + PAD, self.y + 12.0, 15.0, DIM);
        self.y += 20.0;
    }

    pub fn gap(&mut self, h: f32) {
        self.y += h;
    }

    fn area(&mut self, h: f32) -> Rect {
        let r = Rect::new(10.0 + PAD, self.y, WIDTH - 2.0 * PAD, h);
        self.y += h + 8.0;
        r
    }

    fn hovered(r: Rect) -> bool {
        r.contains(mouse_position().into())
    }

    fn button_in(&self, r: Rect, label: &str, strong: bool) -> bool {
        let over = Self::hovered(r);
        let fill = match (strong, over) {
            (true, false) => ACCENT,
            (true, true) => Color::new(1.0, 0.80, 0.44, 1.0),
            (_, true) => HOVER,
            _ => FIELD,
        };
        draw_rectangle(r.x, r.y, r.w, r.h, fill);
        let ink = if strong { Color::new(0.12, 0.10, 0.06, 1.0) } else { INK };
        let x = r.x + (r.w - self.width(label, 16.0)) * 0.5;
        self.text(label, x, r.y + r.h * 0.5 + 5.0, 16.0, ink);
        over && is_mouse_button_pressed(MouseButton::Left)
    }

    pub fn button(&mut self, label: &str, strong: bool) -> bool {
        let r = self.area(if strong { 36.0 } else { 27.0 });
        self.button_in(r, label, strong)
    }

    /// A row of equal buttons; returns the one clicked.
    pub fn row(&mut self, labels: &[&str]) -> Option<usize> {
        let r = self.area(25.0);
        let w = (r.w - 6.0 * (labels.len() - 1) as f32) / labels.len() as f32;
        (0..labels.len()).find(|&i| {
            let cell = Rect::new(r.x + i as f32 * (w + 6.0), r.y, w, r.h);
            self.button_in(cell, labels[i], false)
        })
    }

    /// Slider over `0..=1`; the caller maps it to a real value and label.
    pub fn slider(&mut self, id: &'static str, label: &str, value: &str, t: &mut f32) -> bool {
        self.text(label, 10.0 + PAD, self.y + 12.0, 16.0, INK);
        let w = self.width(value, 16.0);
        self.text(value, 10.0 + WIDTH - PAD - w, self.y + 12.0, 16.0, ACCENT);
        self.y += 20.0;
        let r = self.area(16.0);
        if Self::hovered(r) && is_mouse_button_pressed(MouseButton::Left) {
            self.active = Some(id);
        }
        let held = self.active == Some(id);
        if held {
            *t = ((mouse_position().0 - r.x) / r.w).clamp(0.0, 1.0);
        }
        draw_rectangle(r.x, r.y + 6.0, r.w, 4.0, HOVER);
        draw_rectangle(r.x, r.y + 6.0, r.w * *t, 4.0, ACCENT);
        draw_circle(r.x + r.w * *t, r.y + 8.0, 7.0, INK);
        held
    }

    pub fn toggle(&mut self, label: &str, on: &mut bool) {
        let r = self.area(20.0);
        let over = Self::hovered(r);
        draw_rectangle(r.x, r.y + 1.0, 17.0, 17.0, if over { HOVER } else { FIELD });
        if *on {
            draw_rectangle(r.x + 4.0, r.y + 5.0, 9.0, 9.0, ACCENT);
        }
        self.text(label, r.x + 26.0, r.y + 15.0, 16.0, INK);
        if over && is_mouse_button_pressed(MouseButton::Left) {
            *on = !*on;
        }
    }

    /// A field to type a number into. Returns whether it changed.
    fn entry(&mut self, id: &'static str, field: Rect, label: &str, value: &mut String) -> bool {
        if is_mouse_button_pressed(MouseButton::Left) {
            if Self::hovered(field) {
                self.active = Some(id);
                while get_char_pressed().is_some() {}
            } else if self.active == Some(id) {
                self.active = None;
            }
        }
        let typing = self.active == Some(id);
        let before = value.clone();
        if typing {
            while let Some(c) = get_char_pressed() {
                let point = c == '.' && id == "diameter" && !value.contains('.');
                if (c.is_ascii_digit() || point) && value.len() < 12 {
                    value.push(c);
                }
            }
            if is_key_pressed(KeyCode::Backspace) {
                value.pop();
            }
            if is_key_pressed(KeyCode::Enter) || is_key_pressed(KeyCode::Escape) {
                self.active = None;
            }
        }
        draw_rectangle(field.x, field.y, field.w, field.h, if typing { HOVER } else { FIELD });
        let caret = if typing && get_time().fract() < 0.5 { "|" } else { "" };
        self.text(&format!("{label}  {value}{caret}"), field.x + 8.0, field.y + 18.0, 16.0, INK);
        *value != before
    }

    /// Field for the planet's diameter in kilometres.
    pub fn diameter(&mut self, value: &mut String) -> bool {
        let r = self.area(27.0);
        let changed = self.entry("diameter", r, "Diameter", value);
        self.text("km", r.x + r.w - 26.0, r.y + 18.0, 16.0, DIM);
        changed
    }

    /// Seed field with a button that rolls a new value.
    pub fn seed(&mut self, value: &mut String) -> bool {
        let r = self.area(27.0);
        self.entry("seed", Rect::new(r.x, r.y, r.w - 92.0, r.h), "Seed", value);
        self.button_in(Rect::new(r.x + r.w - 86.0, r.y, 86.0, r.h), "Random", false)
    }
}