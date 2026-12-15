//! OpenGL renderer for a planet.
//!
//! Positions on the globe are `f64`. Everything on the graphics card is stored relative to
//! its own [`Frame`] and placed relative to the camera each frame, so `f32` is precise enough
//! at any scale. Distances from centimetres to thousands of kilometres do not fit in one depth
//! buffer, so the far and near parts of the view are drawn one after the other.

use city_generator::mesh::{
    self, CarInstance, Chunk, Grove, Patch, TreeInstance, Vertex, GLOBE_PATCH, TILE_PATCH, VEHICLES,
};
use city_generator::planet::Frame;
use macroquad::miniquad::*;
use macroquad::prelude::glam::{DMat3, DVec3};
use macroquad::prelude::{vec4, Mat4, Vec3, Vec4};

const SHADOW_SIZE: u32 = 4096;
const MAX_CARS: usize = 8192;

pub struct GpuChunk {
    lo: Vec3,
    hi: Vec3,
    count: i32,
    vertices: BufferId,
    indices: BufferId,
}

pub struct GpuPatch {
    lo: Vec3,
    hi: Vec3,
    busy: bool,
    vertices: BufferId,
}

/// A patch of the distant globe.
pub struct GpuGlobe {
    pub frame: Frame,
    pub patch: GpuPatch,
    roads: Option<GpuChunk>,
}

impl GpuGlobe {
    pub fn new(ctx: Ctx, frame: Frame, p: Patch) -> GpuGlobe {
        let patch = Renderer::upload_patch(ctx, &p);
        let roads = (!p.roads.indices.is_empty())
            .then(|| Renderer::upload_chunk(ctx, &Chunk { lo: p.lo, hi: p.hi, mesh: p.roads }));
        GpuGlobe { frame, patch, roads }
    }

    pub fn delete(self, ctx: Ctx) {
        ctx.delete_buffer(self.patch.vertices);
        if let Some(r) = self.roads {
            ctx.delete_buffer(r.vertices);
            ctx.delete_buffer(r.indices);
        }
    }
}

pub struct GpuGrove {
    lo: Vec3,
    hi: Vec3,
    /// Conifers and broadleaf trees.
    kinds: [(Option<BufferId>, usize); 2],
}

/// A tile in full detail.
pub struct GpuTile {
    pub frame: Frame,
    pub ground: Vec<GpuPatch>,
    pub solid: Vec<GpuChunk>,
    pub decal: Vec<GpuChunk>,
    pub detail: Vec<GpuChunk>,
    pub groves: Vec<GpuGrove>,
    pub parked: Vec<(usize, BufferId, usize)>,
    pub overlay: Option<Vec<GpuChunk>>,
}

impl GpuTile {
    pub fn new(frame: Frame) -> GpuTile {
        GpuTile {
            frame,
            ground: Vec::new(),
            solid: Vec::new(),
            decal: Vec::new(),
            detail: Vec::new(),
            groves: Vec::new(),
            parked: Vec::new(),
            overlay: None,
        }
    }

    pub fn delete(self, ctx: Ctx) {
        for p in &self.ground {
            ctx.delete_buffer(p.vertices);
        }
        let layers = [self.solid, self.decal, self.detail, self.overlay.unwrap_or_default()];
        for c in layers.iter().flatten() {
            ctx.delete_buffer(c.vertices);
            ctx.delete_buffer(c.indices);
        }
        for b in self.groves.iter().flat_map(|g| g.kinds).filter_map(|k| k.0) {
            ctx.delete_buffer(b);
        }
        for p in &self.parked {
            ctx.delete_buffer(p.1);
        }
    }
}

/// What the camera sees. Directions are unit vectors on the planet's axes.
pub struct View {
    /// Metres from the planet's centre.
    pub eye: DVec3,
    pub forward: DVec3,
    pub up: DVec3,
    pub sun: DVec3,
    pub radius: f64,
    /// Height above the sea.
    pub height: f64,
    /// Height above the ground below.
    pub altitude: f64,
    /// Distance to the farthest ground that can stick out above the horizon.
    pub reach: f64,
    pub aspect: f32,
    pub time: f32,
    pub shadows: bool,
    pub trees: bool,
    pub overlay: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Uniforms {
    mvp: Mat4,
    light: Mat4,
    /// Camera position; w is the planet's radius.
    eye: Vec4,
    sun: Vec4,
    /// Planet's centre; w is the size factor for thinned-out trees.
    center: Vec4,
    /// time, decal pull, shadow radius, camera height
    params: Vec4,
    /// scale height of the air, its density at sea level
    air: Vec4,
}

#[repr(C)]
struct SkyUniforms {
    right: Vec4,
    up: Vec4,
    forward: Vec4,
    sun: Vec4,
    zenith: Vec4,
    /// radius, camera height, scale height, density
    planet: Vec4,
}

struct Model {
    vertices: BufferId,
    indices: BufferId,
    count: i32,
}

pub struct Renderer {
    main: Pipeline,
    shadow: Pipeline,
    trees: Pipeline,
    trees_shadow: Pipeline,
    cars: Pipeline,
    cars_shadow: Pipeline,
    sky: Pipeline,
    sky_bindings: Bindings,
    shadow_pass: RenderPass,
    shadow_map: TextureId,
    globe_indices: (BufferId, i32),
    /// Full, half and quarter detail.
    tile_indices: [(BufferId, i32); 3],
    /// `[conifer, broadleaf][full, simple]`
    tree_models: [[Model; 2]; 2],
    car_models: Vec<(Model, BufferId)>,
    /// Draw calls and triangles of the last frame.
    pub drawn: (usize, usize),
}

type Ctx<'a> = &'a mut dyn RenderingBackend;

/// How an object sits in front of the camera.
struct Placed {
    model: Mat4,
    uniforms: Uniforms,
    planes: [Vec4; 6],
}

/// The camera for one slice of the view.
struct Lens {
    /// Projection and rotation, without any translation.
    matrix: Mat4,
    light: Mat4,
}

fn buffer<T>(ctx: &mut dyn RenderingBackend, kind: BufferType, data: &[T]) -> BufferId {
    ctx.new_buffer(kind, BufferUsage::Immutable, BufferSource::slice(data))
}

impl Renderer {
    pub fn new(ctx: Ctx) -> Renderer {
        let texture = |ctx: &mut dyn RenderingBackend, format| {
            ctx.new_render_texture(TextureParams {
                width: SHADOW_SIZE,
                height: SHADOW_SIZE,
                format,
                min_filter: FilterMode::Nearest,
                mag_filter: FilterMode::Nearest,
                ..Default::default()
            })
        };
        let color = texture(ctx, TextureFormat::RGBA8);
        let shadow_map = texture(ctx, TextureFormat::Depth32);
        let shadow_pass = ctx.new_render_pass(color, Some(shadow_map));

        let names = |list: &[(&str, UniformType)]| UniformBlockLayout {
            uniforms: list.iter().map(|(n, t)| UniformDesc::new(n, *t)).collect(),
        };
        let (m, v) = (UniformType::Mat4, UniformType::Float4);
        let block = [
            ("mvp", m), ("light", m), ("eye", v), ("sun", v), ("center", v), ("params", v), ("air", v),
        ];
        let per_vertex = [
            VertexAttribute::with_buffer("pos", VertexFormat::Float3, 0),
            VertexAttribute::with_buffer("normal", VertexFormat::Byte4, 0),
            VertexAttribute::with_buffer("color", VertexFormat::Byte4, 0),
            VertexAttribute::with_buffer("uv", VertexFormat::Float2, 0),
        ];
        let instance = BufferLayout { step_func: VertexStep::PerInstance, ..Default::default() };
        let mut pipelines = Vec::new();
        for kind in ["", "#define TREE\n", "#define CAR\n"] {
            let vertex = VERTEX.replacen('\n', &format!("\n{kind}"), 1);
            let mut attributes = per_vertex.to_vec();
            let mut layout = vec![BufferLayout::default()];
            if !kind.is_empty() {
                layout.push(instance.clone());
                attributes.push(VertexAttribute::with_buffer("i_pos", VertexFormat::Float3, 1));
                attributes.push(VertexAttribute::with_buffer("i_color", VertexFormat::Byte4, 1));
            }
            if kind.contains("CAR") {
                attributes.push(VertexAttribute::with_buffer("i_heading", VertexFormat::Float3, 1));
            }
            for shadow in [false, true] {
                let meta = ShaderMeta {
                    images: if shadow { vec![] } else { vec!["shadow_map".into()] },
                    uniforms: names(&block),
                };
                let fragment = if shadow { SHADOW_FRAGMENT } else { FRAGMENT };
                let shader = ctx
                    .new_shader(ShaderSource::Glsl { vertex: &vertex, fragment }, meta)
                    .unwrap_or_else(|e| panic!("{e}"));
                let params = PipelineParams {
                    depth_test: Comparison::LessOrEqual,
                    depth_write: true,
                    ..Default::default()
                };
                pipelines.push(ctx.new_pipeline(&layout, &attributes, shader, params));
            }
        }
        let sky_block =
            ["right", "up", "forward", "sun", "zenith", "planet"].map(|n| (n, UniformType::Float4));
        let sky_shader = ctx
            .new_shader(
                ShaderSource::Glsl { vertex: SKY_VERTEX, fragment: SKY_FRAGMENT },
                ShaderMeta { images: vec![], uniforms: names(&sky_block) },
            )
            .unwrap_or_else(|e| panic!("{e}"));
        let sky = ctx.new_pipeline(
            &[BufferLayout::default()],
            &[VertexAttribute::new("pos", VertexFormat::Float2)],
            sky_shader,
            PipelineParams::default(),
        );
        let corners: [[f32; 2]; 3] = [[-1.0, -1.0], [3.0, -1.0], [-1.0, 3.0]];
        let sky_bindings = Bindings {
            vertex_buffers: vec![buffer(ctx, BufferType::VertexBuffer, &corners)],
            index_buffer: buffer(ctx, BufferType::IndexBuffer, &[0u32, 1, 2]),
            images: vec![],
        };
        let mut indices = |n: usize, step: usize| {
            let list = mesh::patch_indices(n, step);
            (buffer(ctx, BufferType::IndexBuffer, &list), list.len() as i32)
        };
        let globe_indices = indices(GLOBE_PATCH, 1);
        let tile_indices = [1, 2, 4].map(|s| indices(TILE_PATCH, s));
        let mut model = |m: mesh::Mesh| Model {
            vertices: buffer(ctx, BufferType::VertexBuffer, &m.vertices),
            indices: buffer(ctx, BufferType::IndexBuffer, &m.indices),
            count: m.indices.len() as i32,
        };
        let tree_models =
            [true, false].map(|c| [false, true].map(|simple| model(mesh::tree_model(c, simple))));
        let models: Vec<Model> = (0..VEHICLES.len()).map(|k| model(mesh::vehicle(k))).collect();
        let car_models = models
            .into_iter()
            .map(|m| {
                let size = MAX_CARS * std::mem::size_of::<CarInstance>();
                let b = ctx.new_buffer(
                    BufferType::VertexBuffer,
                    BufferUsage::Stream,
                    BufferSource::empty::<CarInstance>(size / std::mem::size_of::<CarInstance>()),
                );
                (m, b)
            })
            .collect();
        Renderer {
            main: pipelines[0],
            shadow: pipelines[1],
            trees: pipelines[2],
            trees_shadow: pipelines[3],
            cars: pipelines[4],
            cars_shadow: pipelines[5],
            sky,
            sky_bindings,
            shadow_pass,
            shadow_map,
            globe_indices,
            tile_indices,
            tree_models,
            car_models,
            drawn: (0, 0),
        }
    }

    pub fn upload_patch(ctx: Ctx, p: &Patch) -> GpuPatch {
        GpuPatch {
            lo: p.lo,
            hi: p.hi,
            busy: p.busy,
            vertices: buffer::<Vertex>(ctx, BufferType::VertexBuffer, &p.vertices),
        }
    }

    pub fn upload_chunk(ctx: Ctx, c: &Chunk) -> GpuChunk {
        GpuChunk {
            lo: c.lo,
            hi: c.hi,
            count: c.mesh.indices.len() as i32,
            vertices: buffer::<Vertex>(ctx, BufferType::VertexBuffer, &c.mesh.vertices),
            indices: buffer(ctx, BufferType::IndexBuffer, &c.mesh.indices),
        }
    }

    pub fn upload_grove(ctx: Ctx, g: &Grove) -> GpuGrove {
        let mut up = |list: &Vec<TreeInstance>| {
            let b = (!list.is_empty()).then(|| buffer(ctx, BufferType::VertexBuffer, list));
            (b, list.len())
        };
        GpuGrove { lo: g.lo, hi: g.hi, kinds: [up(&g.conifers), up(&g.broadleaf)] }
    }

    pub fn upload_cars(ctx: Ctx, list: &[CarInstance]) -> BufferId {
        buffer(ctx, BufferType::VertexBuffer, list)
    }

    fn place(v: &View, lens: &Lens, shadow_radius: f32, air: Vec4, frame: Option<&Frame>) -> Placed {
        // Without a frame, coordinates are already relative to the camera.
        let (x, up, z, origin) = match frame {
            Some(f) => (f.x, f.up, f.z, f.origin()),
            None => (DVec3::X, DVec3::Y, DVec3::Z, v.eye),
        };
        let model = Mat4::from_cols(
            x.as_vec3().extend(0.0),
            up.as_vec3().extend(0.0),
            z.as_vec3().extend(0.0),
            (origin - v.eye).as_vec3().extend(1.0),
        );
        let turn = DMat3::from_cols(x, up, z).transpose();
        let eye = (turn * (v.eye - origin)).as_vec3();
        let center = (turn * -origin).as_vec3();
        let mvp = lens.matrix * model;
        Placed {
            model,
            planes: frustum(&mvp),
            uniforms: Uniforms {
                mvp,
                light: lens.light * model,
                eye: eye.extend(v.radius as f32),
                sun: (turn * v.sun).as_vec3().extend(0.0),
                center: center.extend(1.0),
                params: vec4(v.time, 0.0, shadow_radius, v.height as f32),
                air,
            },
        }
    }

    /// Draws a frame. `cars` are positioned relative to the camera, by vehicle kind.
    pub fn draw(
        &mut self,
        ctx: Ctx,
        v: &View,
        globe: &[&GpuGlobe],
        tiles: &[&GpuTile],
        cars: &[Vec<CarInstance>],
    ) {
        let altitude = v.altitude.max(1.0) as f32;
        let mut car_counts = Vec::new();
        for ((_, b), list) in self.car_models.iter().zip(cars) {
            let n = list.len().min(MAX_CARS);
            if n > 0 {
                ctx.buffer_update(*b, BufferSource::slice(&list[..n]));
            }
            car_counts.push(n);
        }

        // The air thins out with height; small planets get a thinner, denser layer.
        let scale_height = (v.radius as f32 * 0.04).clamp(800.0, 8000.0);
        let density = 0.14 / scale_height;
        let air = vec4(scale_height, density, 0.0, 0.0);

        // One shadow map that covers more ground, more coarsely, from higher up.
        let want = (altitude * 1.7 + 130.0).clamp(160.0, 2600.0);
        let radius = 2f32.powf((want.log2() * 4.0).ceil() / 4.0);
        let zenith = v.eye.normalize();
        let level = (v.forward - zenith * v.forward.dot(zenith)).normalize_or_zero();
        let focus = level * radius as f64 * 0.72 - zenith * v.altitude;
        let pole = if v.sun.y.abs() < 0.95 { DVec3::Y } else { DVec3::X };
        let sx = pole.cross(v.sun).normalize();
        let sy = v.sun.cross(sx);
        // Move in whole texels, measured on the planet, so shadow edges do not crawl.
        let texel = 2.0 * radius as f64 / SHADOW_SIZE as f64;
        let snap = |axis: DVec3| {
            let here = v.eye.dot(axis);
            (((here + focus.dot(axis)) / texel).floor() * texel - here) as f32
        };
        let (cx, cy, cz) = (snap(sx), snap(sy), focus.dot(v.sun) as f32);
        let depth = radius * 1.5 + 500.0;
        let sun_view =
            Mat4::from_mat3(DMat3::from_cols(sx, sy, v.sun).transpose().as_mat3());
        let light = Mat4::orthographic_rh_gl(
            cx - radius,
            cx + radius,
            cy - radius,
            cy + radius,
            -cz - depth,
            -cz + depth,
        ) * sun_view;
        let shadows = v.shadows && altitude < 12_000.0;
        let shade = if shadows { radius } else { 0.0 };

        let mut drawn = (0usize, 0usize);
        if shadows {
            ctx.begin_pass(Some(self.shadow_pass), PassAction::clear_color(1.0, 1.0, 1.0, 1.0));
            let lens = Lens { matrix: light, light };
            self.scene(ctx, v, &lens, shade, air, globe, tiles, &car_counts, true, &mut drawn);
            ctx.end_render_pass();
        }

        ctx.begin_default_pass(PassAction::clear_color(0.0, 0.0, 0.0, 1.0));
        let fov = 55f32.to_radians();
        let (forward, up) = (v.forward.as_vec3(), v.up.as_vec3());
        let right = forward.cross(up).normalize();
        let t = (fov * 0.5).tan();
        ctx.apply_pipeline(&self.sky);
        ctx.apply_bindings(&self.sky_bindings);
        ctx.apply_uniforms(UniformsSource::table(&SkyUniforms {
            right: (right * t * v.aspect).extend(0.0),
            up: (up * t).extend(0.0),
            forward: forward.extend(0.0),
            sun: v.sun.as_vec3().extend(0.0),
            zenith: zenith.as_vec3().extend(0.0),
            planet: vec4(v.radius as f32, v.height as f32, scale_height, density),
        }));
        ctx.draw(0, 3, 1);

        let near = (altitude * 0.1).max(0.25);
        let split = (near * 6000.0).max(1500.0);
        let far = v.reach as f32 * 1.1 + 1000.0;
        let turn = Mat4::look_to_rh(Vec3::ZERO, forward, up);
        let slices = if far > split { vec![(split * 0.96, far), (near, split)] } else { vec![(near, far)] };
        for (k, (near, far)) in slices.into_iter().enumerate() {
            if k > 0 {
                ctx.clear(None, Some(1.0), None);
            }
            let matrix = Mat4::perspective_rh_gl(fov, v.aspect, near, far) * turn;
            let lens = Lens { matrix, light };
            self.scene(ctx, v, &lens, shade, air, globe, tiles, &car_counts, false, &mut drawn);
        }
        ctx.end_render_pass();
        self.drawn = drawn;
    }

    #[allow(clippy::too_many_arguments)]
    fn scene(
        &self,
        ctx: Ctx,
        v: &View,
        lens: &Lens,
        shade: f32,
        air: Vec4,
        globe: &[&GpuGlobe],
        tiles: &[&GpuTile],
        cars: &[usize],
        shadow: bool,
        drawn: &mut (usize, usize),
    ) {
        let altitude = v.altitude.max(1.0) as f32;
        let images = if shadow { vec![] } else { vec![self.shadow_map] };
        let mut draw = |ctx: &mut dyn RenderingBackend,
                        vertices: &[BufferId],
                        indices: BufferId,
                        count: i32,
                        copies: usize| {
            ctx.apply_bindings_from_slice(vertices, indices, &images);
            ctx.draw(0, count, copies as i32);
            drawn.0 += 1;
            drawn.1 += count as usize / 3 * copies;
        };
        let set = |ctx: &mut dyn RenderingBackend, u: &Uniforms| {
            ctx.apply_uniforms(UniformsSource::table(u))
        };
        let placed: Vec<Placed> =
            tiles.iter().map(|t| Self::place(v, lens, shade, air, Some(&t.frame))).collect();
        let gap = |p: &Placed, lo: Vec3, hi: Vec3| {
            let e = p.uniforms.eye.truncate();
            (lo - e).max(e - hi).max(Vec3::ZERO).length()
        };

        ctx.apply_pipeline(if shadow { &self.shadow } else { &self.main });
        for g in globe {
            let p = Self::place(v, lens, shade, air, Some(&g.frame));
            if visible(&p.planes, g.patch.lo, g.patch.hi) {
                set(ctx, &p.uniforms);
                let (indices, count) = self.globe_indices;
                draw(ctx, &[g.patch.vertices], indices, count, 1);
                if let (false, Some(r)) = (shadow, &g.roads) {
                    let mut u = p.uniforms;
                    u.params.y = 0.006;
                    set(ctx, &u);
                    draw(ctx, &[r.vertices], r.indices, r.count, 1);
                }
            }
        }
        let detail_reach = 1100.0 + altitude * 1.5;
        for (t, p) in tiles.iter().zip(&placed) {
            set(ctx, &p.uniforms);
            for g in t.ground.iter().filter(|g| visible(&p.planes, g.lo, g.hi)) {
                let d = gap(p, g.lo, g.hi);
                let k = match d {
                    d if d < if g.busy { 5000.0 } else { 900.0 } => 0,
                    d if d < if g.busy { 9000.0 } else { 2500.0 } => 1,
                    _ => 2,
                };
                let (indices, count) = self.tile_indices[k];
                draw(ctx, &[g.vertices], indices, count, 1);
            }
            let mut layer = |ctx: &mut dyn RenderingBackend, list: &[GpuChunk], reach: f32| {
                for c in list {
                    if visible(&p.planes, c.lo, c.hi) && gap(p, c.lo, c.hi) < reach {
                        draw(ctx, &[c.vertices], c.indices, c.count, 1);
                    }
                }
            };
            layer(ctx, &t.solid, f32::MAX);
            if v.trees {
                layer(ctx, &t.detail, detail_reach);
            }
            if shadow {
                continue;
            }
            let pulled = |pull: f32| {
                let mut u = p.uniforms;
                u.params.y = pull;
                u
            };
            set(ctx, &pulled(0.0022));
            layer(ctx, &t.decal, 2000.0 + altitude * 2.0);
            if let (true, Some(list)) = (v.overlay, &t.overlay) {
                set(ctx, &pulled(0.006));
                layer(ctx, list, f32::MAX);
            }
        }

        if v.trees {
            ctx.apply_pipeline(if shadow { &self.trees_shadow } else { &self.trees });
            let reach = 3200.0 + (altitude * 1.5).min(3000.0);
            for (t, p) in tiles.iter().zip(&placed) {
                for g in &t.groves {
                    let d = gap(p, g.lo, g.hi);
                    if d > reach || !visible(&p.planes, g.lo, g.hi) {
                        continue;
                    }
                    // Distant woods are drawn with fewer, larger trees.
                    let share = (420.0 / d.max(420.0)).powf(1.35);
                    let mut u = p.uniforms;
                    u.center.w = share.powf(-0.38).min(2.4) * (1.0 - (d / reach).powi(6)).max(0.05);
                    set(ctx, &u);
                    for (k, (instances, total)) in g.kinds.iter().enumerate() {
                        let Some(instances) = instances else { continue };
                        let n = (*total as f32 * share).ceil() as usize;
                        let m = &self.tree_models[k][(d > 220.0) as usize];
                        draw(ctx, &[m.vertices, *instances], m.indices, m.count, n);
                    }
                }
            }
        }

        if altitude < 5000.0 {
            ctx.apply_pipeline(if shadow { &self.cars_shadow } else { &self.cars });
            for (t, p) in tiles.iter().zip(&placed) {
                if t.parked.is_empty() || p.model.w_axis.truncate().length() > 6500.0 {
                    continue;
                }
                set(ctx, &p.uniforms);
                for &(kind, b, n) in &t.parked {
                    let m = &self.car_models[kind].0;
                    draw(ctx, &[m.vertices, b], m.indices, m.count, n);
                }
            }
            set(ctx, &Self::place(v, lens, shade, air, None).uniforms);
            for ((m, b), &n) in self.car_models.iter().zip(cars) {
                if n > 0 {
                    draw(ctx, &[m.vertices, *b], m.indices, m.count, n);
                }
            }
        }
    }
}

fn frustum(m: &Mat4) -> [Vec4; 6] {
    let r = [m.row(0), m.row(1), m.row(2), m.row(3)];
    [r[3] + r[0], r[3] - r[0], r[3] + r[1], r[3] - r[1], r[3] + r[2], r[3] - r[2]]
}

fn visible(planes: &[Vec4; 6], lo: Vec3, hi: Vec3) -> bool {
    planes.iter().all(|p| {
        let n = p.truncate();
        let far = Vec3::select(n.cmpge(Vec3::ZERO), hi, lo);
        n.dot(far) + p.w >= 0.0
    })
}

const VERTEX: &str = r#"#version 330
in vec3 pos;
in vec4 normal;
in vec4 color;
in vec2 uv;
in vec3 i_pos;
in vec4 i_color;
in vec3 i_heading;
uniform mat4 mvp;
uniform vec4 eye;
uniform vec4 center;
uniform vec4 params;
out vec3 v_pos;
out vec3 v_normal;
out vec3 v_color;
out vec2 v_uv;
flat out int v_mat;
void main() {
    v_pos = pos;
    v_normal = normal.xyz / 127.0 - 1.0;
    v_color = color.rgb / 255.0;
    v_mat = int(color.a + 0.5);
    v_uv = uv;
#ifdef TREE
    vec3 up = normalize(i_pos - center.xyz);
    float a = fract(i_pos.x * 0.73 + i_pos.z * 0.31) * 6.283;
    vec3 t = normalize(vec3(up.y, -up.x, 0.0));
    vec3 b = cross(t, up);
    mat3 turn = mat3(t * cos(a) + b * sin(a), up, b * cos(a) - t * sin(a));
    v_pos = i_pos + turn * pos * (i_color.a / 100.0 * center.w);
    v_normal = turn * v_normal;
    if (v_mat == 24) v_color = i_color.rgb / 255.0;
#endif
#ifdef CAR
    vec3 ahead = normalize(i_heading);
    vec3 side = normalize(cross(ahead, normalize(i_pos - center.xyz)));
    mat3 turn = mat3(ahead, cross(side, ahead), side);
    v_pos = i_pos + turn * pos;
    v_normal = turn * v_normal;
    if (v_mat == 25) v_color = i_color.rgb / 255.0;
    if (v_mat == 26) v_uv = vec2(i_color.a, 0.0);
#endif
    // Moving along the view ray changes depth but not screen position.
    gl_Position = mvp * vec4(mix(v_pos, eye.xyz, params.y), 1.0);
}
"#;

const SHADOW_FRAGMENT: &str = r#"#version 330
out vec4 frag;
void main() { frag = vec4(1.0); }
"#;

const SKY_VERTEX: &str = r#"#version 330
in vec2 pos;
out vec2 v_ndc;
void main() { v_ndc = pos; gl_Position = vec4(pos, 0.0, 1.0); }
"#;

const SKY_FRAGMENT: &str = r#"#version 330
in vec2 v_ndc;
uniform vec4 right;
uniform vec4 up;
uniform vec4 forward;
uniform vec4 sun;
uniform vec4 zenith;
uniform vec4 planet;
out vec4 frag;

float hash(vec3 p) {
    p = fract(p * 0.1031);
    p += dot(p, p.zyx + 31.32);
    return fract((p.x + p.y) * p.z);
}
// Amount of air along a ray that climbs from height h with the given slope.
float air(float h, float slope) {
    float level = sqrt(1.5708 * (planet.x + h) / planet.z);
    return planet.w * planet.z * exp(-h / planet.z) / (slope + (1.0 - slope) / level);
}
void main() {
    vec3 d = normalize(forward.xyz + right.xyz * v_ndc.x + up.xyz * v_ndc.y);
    float r = planet.x + planet.y;
    float slope = dot(d, zenith.xyz);
    float thick;
    vec3 at = zenith.xyz;
    if (slope >= 0.0) {
        thick = air(planet.y, slope);
    } else {
        // The ray dips to a lowest point before it climbs out again.
        float low = max(r * sqrt(max(1.0 - slope * slope, 0.0)) - planet.x, 0.0);
        thick = 2.0 * air(low, 0.0) - air(planet.y, -slope);
        at = normalize(zenith.xyz - d * slope);
    }
    float day = smoothstep(-0.25, 0.25, dot(at, sun.xyz));
    vec3 sky = 1.0 - exp(-max(thick, 0.0) * vec3(3.3, 6.3, 13.0));
    vec3 c = sky * vec3(0.80, 0.87, 0.93) * day;
    // Stars where the air is thin or dark.
    vec3 g = d * 160.0;
    vec3 cell = floor(g);
    float star = step(0.9965, hash(cell)) * smoothstep(0.5, 0.1, length(g - cell - 0.5));
    c += star * (0.35 + 0.65 * hash(cell + 7.0)) * max(1.0 - dot(c, vec3(0.8)), 0.0);
    float s = max(dot(d, sun.xyz), 0.0);
    c += vec3(1.0, 0.88, 0.68) * (smoothstep(0.99985, 0.99995, s) + pow(s, 900.0) * 0.7
        + 0.14 * pow(s, 12.0) * sky.g);
    frag = vec4(c, 1.0);
}
"#;
const FRAGMENT: &str = r#"#version 330
in vec3 v_pos;
in vec3 v_normal;
in vec3 v_color;
in vec2 v_uv;
flat in int v_mat;
uniform sampler2D shadow_map;
uniform mat4 light;
uniform vec4 eye;
uniform vec4 sun;
uniform vec4 center;
uniform vec4 params;
uniform vec4 air;
out vec4 frag;

float hash(vec2 p) {
    p = fract(p * vec2(0.1031, 0.1130));
    p += dot(p, p.yx + 33.33);
    return fract((p.x + p.y) * p.x);
}
float noise(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x),
               mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y);
}
// Anti-aliased 0..1 coverage of x inside [a, b].
float band(float x, float a, float b) {
    float w = max(fwidth(x), 1e-4);
    return clamp((x - a) / w + 0.5, 0.0, 1.0) * clamp((b - x) / w + 0.5, 0.0, 1.0)
        * min(1.0, (b - a) / w);
}
float dashes(float s, float period, float on) {
    float w = fwidth(s) / period;
    float d = abs(fract(s / period) - 0.5) * 2.0;
    float edge = on / period;
    return mix(clamp((edge - d) / max(w * 2.0, 1e-4) + 0.5, 0.0, 1.0), edge, clamp(w * 2.0, 0.0, 1.0));
}
// Coverage of a window rectangle in each unit cell of uv.
float windows(vec2 uv, vec4 r) {
    vec2 w = max(fwidth(uv), vec2(1e-4));
    vec2 f = fract(uv);
    vec2 a = clamp((f - r.xy) / w + 0.5, 0.0, 1.0) * clamp((r.zw - f) / w + 0.5, 0.0, 1.0);
    float average = (r.z - r.x) * (r.w - r.y);
    return mix(a.x * a.y, average, clamp(max(w.x, w.y) * 1.6 - 0.3, 0.0, 1.0));
}
float markings(int road, float x, float s) {
    float a = abs(x);
    if (road == 0) return 0.0;
    if (road == 1) return band(a, -1.0, 0.06) * dashes(s, 8.0, 3.0);
    if (road == 2) return max(band(a, -1.0, 0.07) * dashes(s, 12.0, 4.5), band(a, 3.55, 3.69));
    if (road == 3) return max(band(a, 0.08, 0.2), band(a, 3.44, 3.56) * dashes(s, 9.0, 3.0));
    return max(max(band(a, 0.62, 0.8), band(a, 8.3, 8.5)),
               band(a, 4.43, 4.57) * dashes(s, 13.5, 4.5));
}
float shadow(vec3 n) {
    if (params.z <= 0.0) return 1.0;
    // Look up slightly off the surface to avoid striping on steep walls.
    float shift = 2.0 * params.z / float(textureSize(shadow_map, 0).x) * 1.8;
    vec3 c = (light * vec4(v_pos + n * shift, 1.0)).xyz * 0.5 + 0.5;
    vec2 e = abs(c.xy - 0.5) * 2.0;
    float fade = smoothstep(0.85, 1.0, max(e.x, e.y));
    if (fade >= 1.0 || c.z > 1.0) return 1.0;
    float size = float(textureSize(shadow_map, 0).x);
    float texel = 2.0 * params.z / size;
    float slope = 1.0 - max(dot(n, sun.xyz), 0.0);
    float bias = (0.06 + texel * (1.2 + 3.0 * slope)) / (2.0 * (params.z * 1.5 + 500.0));
    float lit = 0.0;
    for (int y = -1; y <= 1; y++)
        for (int x = -1; x <= 1; x++)
            lit += step(c.z - bias, texture(shadow_map, c.xy + vec2(x, y) * 1.1 / size).r);
    return mix(lit / 9.0, 1.0, fade);
}

void main() {
    vec3 n = normalize(v_normal);
    vec3 up = v_pos - center.xyz;
    float height = length(up);
    up /= height;
    height -= eye.w;
    bool sea = v_mat == 1 && v_uv.x < 0.0;
    vec3 to_eye = eye.xyz - v_pos;
    float dist = length(to_eye);
    vec3 v = to_eye / dist;
    vec3 c = v_color;
    float gloss = 0.0;
    float near = 1.0 - smoothstep(60.0, 500.0, dist);

    if (v_mat == 23) {
        // Lamps glow during their part of the signal cycle.
        float t = mod(params.x - v_uv.x, 60.0);
        vec3 lamp = t < v_uv.y ? c * 1.15 : c * 0.16;
        frag = vec4(lamp, 1.0);
        return;
    } else if (v_mat == 26) {
        c = v_uv.x > 0.5 ? vec3(1.0, 0.16, 0.10) : c * 0.55;
    } else if (v_mat == 25) {
        gloss = 0.45;
    } else if (v_mat == 1 && !sea) {
        float g = noise(v_pos.xz * 0.9) * 0.6 + noise(v_pos.xz * 4.1) * 0.4;
        float m = noise(v_pos.xz * 0.07);
        c *= 1.0 + (g - 0.5) * 0.30 * near + (m - 0.5) * 0.14;
    } else if (v_mat >= 2 && v_mat <= 4) {
        vec4 r = v_mat == 2 ? vec4(0.27, 0.30, 0.73, 0.80)
               : v_mat == 3 ? vec4(0.05, 0.10, 0.95, 0.94) : vec4(0.07, 0.10, 0.93, 0.76);
        float w = windows(v_uv, r);
        float tone = hash(floor(v_uv) + floor(v_pos.xz * 0.02));
        vec3 glass = v_mat == 3 ? c * (0.72 + 0.4 * tone) : mix(vec3(0.13, 0.17, 0.22), vec3(0.34, 0.38, 0.40), tone * tone);
        vec3 frame = v_mat == 3 ? c * 0.55 + 0.16 : c;
        c = mix(frame, glass, w);
        gloss = w;
    } else if (v_mat >= 10 && v_mat <= 14) {
        c *= 0.93 + 0.14 * noise(v_pos.xz * 1.7) * near + 0.05 * noise(v_pos.xz * 0.15);
        // Grass on the centre reservation of highways.
        if (v_mat == 14) c = mix(c, vec3(0.36, 0.46, 0.25), band(abs(v_uv.x), -1.0, 0.55));
        c = mix(c, vec3(0.88, 0.88, 0.85), markings(v_mat - 10, v_uv.x, v_uv.y) * 0.9);
    } else if (v_mat == 20) {
        c *= 0.93 + 0.14 * noise(v_pos.xz * 1.7) * near + 0.05 * noise(v_pos.xz * 0.15);
    } else if (v_mat == 21) {
        vec2 f = abs(fract(v_uv / 1.2) - 0.5);
        float joint = smoothstep(0.46, 0.49, max(f.x, f.y));
        c *= 1.0 - joint * 0.13 * (1.0 - smoothstep(20.0, 90.0, dist));
    } else if (v_mat == 22 || sea) {
        if (sea) c = mix(vec3(0.20, 0.44, 0.46), vec3(0.055, 0.19, 0.33), smoothstep(0.0, -16.0, v_uv.x));
        float t = params.x * 0.6;
        vec2 p = v_pos.xz;
        vec2 ripple = vec2(noise(p * 0.35 + t) - noise(p * 0.35 - t + 40.0),
                           noise(p * 0.31 - t + 9.0) - noise(p * 0.31 + t + 71.0));
        float calm = 0.10 * (1.0 - smoothstep(150.0, 1500.0, dist));
        n = normalize(up + vec3(ripple.x, 0.0, ripple.y) * calm);
        gloss = 1.0;
    } else if (v_mat == 24) {
        c *= 0.86 + 0.28 * noise(v_pos.xz * 1.9 + v_pos.y * 1.3) * near;
    }

    vec3 albedo = pow(c, vec3(2.2));
    float facing = dot(n, sun.xyz);
    float direct = v_mat == 24 ? max(facing * 0.7 + 0.3, 0.0) : max(facing, 0.0);
    float day = smoothstep(-0.18, 0.22, dot(up, sun.xyz));
    float lit = direct * shadow(n) * day;
    vec3 sky = mix(vec3(0.24, 0.22, 0.19), vec3(0.42, 0.52, 0.66), dot(n, up) * 0.5 + 0.5) * (0.04 + 0.96 * day);
    vec3 color = albedo * (sky * 0.95 + vec3(2.05, 1.88, 1.60) * lit);
    if (gloss > 0.0) {
        vec3 r = reflect(-v, n);
        vec3 env = mix(vec3(0.52, 0.64, 0.74), vec3(0.16, 0.32, 0.60), clamp(dot(r, up), 0.0, 1.0)) * day;
        float fresnel = 0.06 + 0.70 * pow(1.0 - max(dot(n, v), 0.0), 4.0);
        color = mix(color, env, fresnel * gloss);
        color += vec3(1.0, 0.9, 0.7) * pow(max(dot(r, sun.xyz), 0.0), 220.0) * gloss * lit * 1.5;
    }
    // Haze: the air between here and the camera, which gets thinner with height.
    float climb = (height - params.w) / air.x;
    float low = exp(-max(params.w, 0.0) / air.x);
    float mean = abs(climb) < 0.001 ? low : (low - exp(-max(height, 0.0) / air.x)) / climb;
    vec3 fog = 1.0 - exp(-dist * air.y * max(mean, 0.0) * vec3(0.85, 1.05, 1.4));
    vec3 haze = pow(vec3(0.74, 0.82, 0.89), vec3(2.2)) * day;
    color = mix(color, haze, fog * 0.94);
    color = color / (1.0 + color * 0.18);
    frag = vec4(pow(color, vec3(1.0 / 2.2)), 1.0);
}
"#;
