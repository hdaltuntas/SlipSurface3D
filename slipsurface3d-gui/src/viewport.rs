//! Lightweight software 3D viewport drawn with egui's painter.

use eframe::egui;
use egui::{Color32, Pos2, Rect, Sense, Stroke, Vec2};

use slipsurface3d::analysis::AnalysisResults3D;
use slipsurface3d::exchange::horizon_mesh;
use slipsurface3d::geometry::surfaces::{MeshData, SlipSurface};
use slipsurface3d::project_model::Project3D;

#[derive(Clone, Debug)]
pub struct ViewportState {
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f64,
    pub target: [f64; 3],
    pub show_columns: bool,
    pub show_slip: bool,
    pub show_water: bool,
    pub show_ground: bool,
    pub show_safety_map: bool,
    pub show_local_minima: bool,
    pub show_forces: bool,
    pub show_axes: bool,
    pub show_bolts: bool,
    pub strata_opacity: f32,
    pub scalar_field: usize,
    pub selected_column: Option<usize>,
    pub initialized: bool,
}

impl Default for ViewportState {
    fn default() -> Self {
        Self {
            yaw: -0.7,
            pitch: 0.55,
            distance: 120.0,
            target: [25.0, 20.0, 0.0],
            show_columns: true,
            show_slip: true,
            show_water: true,
            show_ground: true,
            show_safety_map: false,
            show_local_minima: true,
            show_forces: true,
            show_axes: true,
            show_bolts: true,
            strata_opacity: 0.55,
            scalar_field: 0,
            selected_column: None,
            initialized: false,
        }
    }
}

pub const SCALAR_FIELDS: [&str; 7] = [
    "Effective Normal Stress σ'n [kPa]",
    "Mobilized Shear Stress τ_mob [kPa]",
    "Basal Pore Pressure u [kPa]",
    "Column Height h [m]",
    "Column Weight W [kN]",
    "Basal Dip Angle α_s [deg]",
    "Basal Material ID",
];

#[derive(Clone, Copy)]
struct Camera {
    eye: [f64; 3],
    right: [f64; 3],
    up: [f64; 3],
    forward: [f64; 3],
    focal: f64,
    center: Pos2,
}

impl Camera {
    fn project(&self, p: [f64; 3]) -> Option<(Pos2, f64)> {
        if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
            return None;
        }
        let v = [p[0] - self.eye[0], p[1] - self.eye[1], p[2] - self.eye[2]];
        let x = dot(v, self.right);
        let y = dot(v, self.up);
        let z = dot(v, self.forward);
        if !z.is_finite() || z <= 0.05 {
            return None;
        }
        let f = self.focal;
        let sx = self.center.x + (x * f / z) as f32;
        let sy = self.center.y - (y * f / z) as f32;
        if !sx.is_finite() || !sy.is_finite() {
            return None;
        }
        Some((Pos2::new(sx, sy), z))
    }
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn mul(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn norm(a: [f64; 3]) -> [f64; 3] {
    let l = dot(a, a).sqrt().max(1e-12);
    mul(a, 1.0 / l)
}

fn scalar_color(t: f32, alpha: u8) -> Color32 {
    let t = t.clamp(0.0, 1.0);
    let (r, g, b) = if t < 0.25 {
        let u = t / 0.25;
        (0.0, u, 1.0)
    } else if t < 0.5 {
        let u = (t - 0.25) / 0.25;
        (0.0, 1.0, 1.0 - u)
    } else if t < 0.75 {
        let u = (t - 0.5) / 0.25;
        (u, 1.0, 0.0)
    } else {
        let u = (t - 0.75) / 0.25;
        (1.0, 1.0 - u, 0.0)
    };
    Color32::from_rgba_unmultiplied(
        (r * 255.0) as u8,
        (g * 255.0) as u8,
        (b * 255.0) as u8,
        alpha,
    )
}

fn shade(color: Color32, light: f64) -> Color32 {
    let f = (0.45 + 0.55 * light.clamp(0.0, 1.0)) as f32;
    Color32::from_rgba_unmultiplied(
        (color.r() as f32 * f) as u8,
        (color.g() as f32 * f) as u8,
        (color.b() as f32 * f) as u8,
        color.a(),
    )
}

struct Tri {
    pts: [Pos2; 3],
    depth: f64,
    color: Color32,
}

struct Line3 {
    a: Pos2,
    b: Pos2,
    color: Color32,
    width: f32,
}

struct Scene {
    tris: Vec<Tri>,
    lines: Vec<Line3>,
    labels: Vec<(Pos2, String, Color32)>,
    columns: Vec<(usize, Pos2, f64)>,
}

impl ViewportState {
    fn ensure_initialized(&mut self, project: &Project3D) {
        if self.initialized {
            return;
        }
        let cx = 0.5 * (project.x_min + project.x_max);
        let cy = 0.5 * (project.y_min + project.y_max);
        let cz = 0.5 * (project.z_min + 10.0);
        self.target = [cx, cy, cz];
        let span = (project.x_max - project.x_min)
            .max(project.y_max - project.y_min)
            .max(20.0);
        self.distance = span * 1.9;
        self.initialized = true;
    }

    pub fn reset_camera(&mut self, project: &Project3D, view: &str) {
        self.initialized = false;
        self.ensure_initialized(project);
        match view {
            "iso" => {
                self.yaw = -0.7;
                self.pitch = 0.55;
            }
            "xy" => {
                self.yaw = -std::f32::consts::FRAC_PI_2;
                self.pitch = 1.45;
            }
            "xz" => {
                self.yaw = -std::f32::consts::FRAC_PI_2;
                self.pitch = 0.0;
            }
            "yz" => {
                self.yaw = 0.0;
                self.pitch = 0.0;
            }
            _ => {}
        }
    }

    fn camera(&self, rect: Rect) -> Camera {
        let cp = self.pitch.cos() as f64;
        let sp = self.pitch.sin() as f64;
        let cy = self.yaw.cos() as f64;
        let sy = self.yaw.sin() as f64;
        let dir = [cp * cy, cp * sy, sp];
        let eye = add(self.target, mul(dir, self.distance));
        let forward = norm(sub(self.target, eye));
        let world_up = [0.0, 0.0, 1.0];
        let right = norm(cross(forward, world_up));
        let up = cross(right, forward);
        Camera {
            eye,
            right,
            up,
            forward,
            focal: rect.width().min(rect.height()) as f64 * 1.05,
            center: rect.center(),
        }
    }

    pub fn show(
        &mut self,
        ui: &mut egui::Ui,
        project: &Project3D,
        results: Option<&AnalysisResults3D>,
        method: &str,
        preview: Option<&SlipSurface>,
    ) -> Option<usize> {
        self.ensure_initialized(project);
        let size = ui.available_size();
        let (response, painter) = ui.allocate_painter(size, Sense::click_and_drag());
        let rect = response.rect;
        painter.rect_filled(rect, 0.0, Color32::from_rgb(14, 20, 30));

        if response.dragged() {
            let d = response.drag_delta();
            self.yaw -= d.x * 0.008;
            self.pitch = (self.pitch + d.y * 0.008).clamp(-1.5, 1.5);
        }
        if response.hovered() {
            let scroll = ui.input(|i| i.smooth_scroll_delta.y);
            if scroll.abs() > 0.0 {
                self.distance *= (1.0 - scroll as f64 * 0.0015).clamp(0.5, 1.5);
                self.distance = self.distance.clamp(2.0, 5000.0);
            }
        }

        let cam = self.camera(rect);
        let mut scene = Scene {
            tris: Vec::new(),
            lines: Vec::new(),
            labels: Vec::new(),
            columns: Vec::new(),
        };

        let light_dir = norm([0.4, -0.6, 0.8]);
        let gz = |x: f64, y: f64| {
            project
                .ground
                .as_ref()
                .map(|g| g.z_at(x, y))
                .unwrap_or(f64::NAN)
        };

        if self.show_ground {
            if let Some(ground) = &project.ground {
                let mesh = horizon_mesh(
                    ground,
                    (project.x_min, project.x_max),
                    (project.y_min, project.y_max),
                    54,
                    42,
                );
                let zmin = project.z_min;
                let zmax = mesh
                    .vertices
                    .iter()
                    .map(|v| v[2])
                    .fold(f64::NEG_INFINITY, f64::max);
                add_mesh(
                    &mut scene,
                    &cam,
                    &mesh,
                    |z, n| {
                        let t = ((z - zmin) / (zmax - zmin).max(1e-6)).clamp(0.0, 1.0);
                        let base = Color32::from_rgb(
                            (90.0 + 70.0 * t) as u8,
                            (110.0 + 40.0 * t) as u8,
                            (70.0 + 20.0 * t) as u8,
                        );
                        shade(base, dot(n, light_dir).abs())
                    },
                    (self.strata_opacity * 255.0) as u8,
                );
            }
        }

        if self.show_water {
            if let Some(wt) = &project.water_table {
                let mesh = horizon_mesh(
                    wt,
                    (project.x_min, project.x_max),
                    (project.y_min, project.y_max),
                    44,
                    34,
                );
                add_mesh(
                    &mut scene,
                    &cam,
                    &mesh,
                    |_, n| shade(Color32::from_rgb(60, 140, 210), dot(n, light_dir).abs()),
                    90,
                );
            }
        }

        if let Some(res) = results {
            let surf = &res.critical_surface;
            if self.show_slip {
                let mesh = surf.to_mesh(
                    (project.x_min, project.x_max),
                    (project.y_min, project.y_max),
                    Some(&gz),
                    48,
                    40,
                );
                add_mesh(
                    &mut scene,
                    &cam,
                    &mesh,
                    |_, n| {
                        shade(
                            Color32::from_rgba_unmultiplied(230, 120, 50, 170),
                            dot(n, light_dir).abs(),
                        )
                    },
                    190,
                );
            }
            if self.show_local_minima && res.local_minima.len() > 1 {
                let colors = [
                    Color32::from_rgb(245, 158, 11),
                    Color32::from_rgb(168, 85, 247),
                    Color32::from_rgb(6, 182, 212),
                    Color32::from_rgb(132, 204, 22),
                    Color32::from_rgb(236, 72, 153),
                ];
                for (i, lm) in res.local_minima.iter().enumerate().skip(1) {
                    let mesh = lm.surface.to_mesh(
                        (project.x_min, project.x_max),
                        (project.y_min, project.y_max),
                        Some(&gz),
                        36,
                        30,
                    );
                    let col = colors[i % colors.len()];
                    add_mesh(&mut scene, &cam, &mesh, move |_, _| col, 150);
                }
            }
            if self.show_columns {
                self.add_columns(&mut scene, &cam, res, method);
            }
        } else if let Some(pv) = preview {
            if self.show_slip {
                let mesh = pv.to_mesh(
                    (project.x_min, project.x_max),
                    (project.y_min, project.y_max),
                    Some(&gz),
                    40,
                    34,
                );
                add_mesh(
                    &mut scene,
                    &cam,
                    &mesh,
                    |_, n| {
                        shade(
                            Color32::from_rgba_unmultiplied(90, 220, 170, 170),
                            dot(n, light_dir).abs(),
                        )
                    },
                    190,
                );
            }
        }

        if self.show_safety_map {
            if let Some(sm) = results.and_then(|r| r.safety_map.as_ref()) {
                let nx = sm.x_coords.len();
                let ny = sm.y_coords.len();
                for i in 0..nx.saturating_sub(1) {
                    for j in 0..ny.saturating_sub(1) {
                        let f = sm.min_fos[i][j];
                        if !f.is_finite() {
                            continue;
                        }
                        let t = ((f - 0.8) / 1.2).clamp(0.0, 1.0) as f32;
                        let color = scalar_color(1.0 - t, 210);
                        let z = sm.z_ground[i][j] + 0.06;
                        let p = [
                            [sm.x_coords[i], sm.y_coords[j], z],
                            [
                                sm.x_coords[i + 1],
                                sm.y_coords[j],
                                sm.z_ground[i + 1][j] + 0.06,
                            ],
                            [
                                sm.x_coords[i + 1],
                                sm.y_coords[j + 1],
                                sm.z_ground[i + 1][j + 1] + 0.06,
                            ],
                            [
                                sm.x_coords[i],
                                sm.y_coords[j + 1],
                                sm.z_ground[i][j + 1] + 0.06,
                            ],
                        ];
                        add_quad(&mut scene, &cam, p, color);
                    }
                }
            }
        }

        if self.show_bolts {
            for bolt in &project.bolts {
                let a = cam.project(bolt.head);
                let b = cam.project(bolt.tip);
                if let (Some((pa, _)), Some((pb, _))) = (a, b) {
                    scene.lines.push(Line3 {
                        a: pa,
                        b: pb,
                        color: Color32::from_rgb(220, 80, 70),
                        width: 2.0,
                    });
                }
            }
        }

        if self.show_axes {
            let ox = project.x_min;
            let oy = project.y_min;
            let oz = project.z_min;
            let len = 0.12 * (project.x_max - project.x_min).max(project.y_max - project.y_min);
            for (end, label, color) in [
                ([ox + len, oy, oz], "X", Color32::from_rgb(230, 80, 80)),
                ([ox, oy + len, oz], "Y", Color32::from_rgb(80, 200, 100)),
                ([ox, oy, oz + len], "Z", Color32::from_rgb(90, 140, 240)),
            ] {
                if let (Some((a, _)), Some((b, _))) = (cam.project([ox, oy, oz]), cam.project(end))
                {
                    scene.lines.push(Line3 {
                        a,
                        b,
                        color,
                        width: 2.5,
                    });
                    scene.labels.push((b, label.to_string(), color));
                }
            }
        }

        // Bounding box.
        let (x0, x1, y0, y1, z0, _z1) = (
            project.x_min,
            project.x_max,
            project.y_min,
            project.y_max,
            project.z_min,
            project.z_min + 0.0,
        );
        let ztop = project
            .ground
            .as_ref()
            .map(|g| {
                let mut m = f64::NEG_INFINITY;
                for i in 0..6 {
                    for j in 0..6 {
                        let x = x0 + (x1 - x0) * i as f64 / 5.0;
                        let y = y0 + (y1 - y0) * j as f64 / 5.0;
                        m = m.max(g.z_at(x, y));
                    }
                }
                m
            })
            .unwrap_or(10.0);
        let corners = [
            [x0, y0, z0],
            [x1, y0, z0],
            [x1, y1, z0],
            [x0, y1, z0],
            [x0, y0, ztop],
            [x1, y0, ztop],
            [x1, y1, ztop],
            [x0, y1, ztop],
        ];
        let edges = [
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 0),
            (4, 5),
            (5, 6),
            (6, 7),
            (7, 4),
            (0, 4),
            (1, 5),
            (2, 6),
            (3, 7),
        ];
        for (a, b) in edges {
            if let (Some((pa, _)), Some((pb, _))) =
                (cam.project(corners[a]), cam.project(corners[b]))
            {
                scene.lines.push(Line3 {
                    a: pa,
                    b: pb,
                    color: Color32::from_rgba_unmultiplied(120, 140, 170, 70),
                    width: 1.0,
                });
            }
        }

        // Painter's algorithm — emit directly as egui::Mesh to avoid epaint's
        // Path::add_line_loop miter-normal explosion on acute/edge-on 3D triangles.
        scene.tris.sort_by(|a, b| {
            b.depth
                .partial_cmp(&a.depth)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        const MAX_TRIS_PER_MESH: usize = 20_000;
        for chunk in scene.tris.chunks(MAX_TRIS_PER_MESH) {
            let mut mesh = egui::Mesh::default();
            mesh.vertices.reserve(chunk.len() * 3);
            mesh.indices.reserve(chunk.len() * 3);
            for tri in chunk {
                if !tri.pts.iter().all(|p| p.x.is_finite() && p.y.is_finite()) {
                    continue;
                }
                let base = mesh.vertices.len() as u32;
                mesh.colored_vertex(tri.pts[0], tri.color);
                mesh.colored_vertex(tri.pts[1], tri.color);
                mesh.colored_vertex(tri.pts[2], tri.color);
                mesh.add_triangle(base, base + 1, base + 2);
            }
            if !mesh.indices.is_empty() {
                painter.add(egui::Shape::mesh(mesh));
            }
        }
        for line in &scene.lines {
            painter.line_segment([line.a, line.b], Stroke::new(line.width, line.color));
        }
        for (pos, text, color) in &scene.labels {
            painter.text(
                *pos,
                egui::Align2::LEFT_BOTTOM,
                text,
                egui::FontId::proportional(13.0),
                *color,
            );
        }

        let mut picked = None;
        if response.clicked() {
            if let Some(mouse) = response.interact_pointer_pos() {
                let mut best = None;
                let mut best_d = 16.0f32;
                for (idx, pos, _) in &scene.columns {
                    let d = pos.distance(mouse);
                    if d < best_d {
                        best_d = d;
                        best = Some(*idx);
                    }
                }
                if let Some(idx) = best {
                    self.selected_column = Some(idx);
                    picked = Some(idx);
                }
            }
        }

        // Overlay hint.
        painter.text(
            rect.left_top() + Vec2::new(10.0, 8.0),
            egui::Align2::LEFT_TOP,
            "Drag to orbit · Scroll to zoom · Click a column to inspect",
            egui::FontId::proportional(11.0),
            Color32::from_gray(150),
        );
        if let Some(idx) = self.selected_column {
            painter.text(
                rect.left_top() + Vec2::new(10.0, 24.0),
                egui::Align2::LEFT_TOP,
                format!("Selected column #{idx}"),
                egui::FontId::proportional(12.0),
                Color32::from_rgb(250, 200, 90),
            );
        }
        picked
    }

    fn add_columns(
        &mut self,
        scene: &mut Scene,
        cam: &Camera,
        res: &AnalysisResults3D,
        method: &str,
    ) {
        let cols = &res.columns;
        let mres = res
            .result_for(method)
            .unwrap_or_else(|| res.primary_result());
        let values: Vec<f64> = match self.scalar_field {
            0 => mres.sigma_n_eff.clone().unwrap_or_default(),
            1 => mres.tau_mob.clone().unwrap_or_default(),
            2 => cols.u.clone(),
            3 => cols.h.clone(),
            4 => cols.w.clone(),
            5 => cols.alpha_s.iter().map(|a| a.to_degrees()).collect(),
            6 => cols.mat_idx.iter().map(|&i| i as f64).collect(),
            _ => cols.h.clone(),
        };
        let (mut vmin, mut vmax) = (f64::INFINITY, f64::NEG_INFINITY);
        for &v in &values {
            if v.is_finite() {
                vmin = vmin.min(v);
                vmax = vmax.max(v);
            }
        }
        if !vmin.is_finite() || !vmax.is_finite() {
            vmin = 0.0;
            vmax = 1.0;
        }
        let span = (vmax - vmin).max(1e-9);
        let hx = 0.5 * cols.dx;
        let hy = 0.5 * cols.dy;
        let light_dir = norm([0.4, -0.6, 0.8]);
        for i in 0..cols.n() {
            let t = if self.scalar_field == 6 {
                let nmat = res.columns.materials.len().max(1) as f64;
                (cols.mat_idx[i] as f64 / nmat.max(1.0)) as f32
            } else {
                (((values.get(i).copied().unwrap_or(vmin) - vmin) / span) as f32).clamp(0.0, 1.0)
            };
            let is_selected = self.selected_column == Some(i);
            let color = if is_selected {
                Color32::from_rgba_unmultiplied(255, 255, 255, 220)
            } else {
                scalar_color(t, 180)
            };
            let x = cols.x[i];
            let y = cols.y[i];
            let zb = cols.z_base[i];
            let zt = cols.z_top[i];
            if !x.is_finite() || !y.is_finite() || !zb.is_finite() || !zt.is_finite() {
                continue;
            }
            let dzx = if cols.dz_dx[i].is_finite() {
                cols.dz_dx[i]
            } else {
                0.0
            };
            let dzy = if cols.dz_dy[i].is_finite() {
                cols.dz_dy[i]
            } else {
                0.0
            };
            let max_dev = (hx.max(hy) * 2.0).max(cols.h[i].abs());
            let base_corner_z = |dx_c: f64, dy_c: f64| -> f64 {
                let z_surf = cols.surface.z_at(x + dx_c, y + dy_c);
                let z_raw = if z_surf.is_finite() {
                    z_surf
                } else {
                    zb + dzx * dx_c + dzy * dy_c
                };
                z_raw.clamp(zb - max_dev, zt)
            };
            let corners = [
                [x - hx, y - hy, base_corner_z(-hx, -hy)],
                [x + hx, y - hy, base_corner_z(hx, -hy)],
                [x + hx, y + hy, base_corner_z(hx, hy)],
                [x - hx, y + hy, base_corner_z(-hx, hy)],
            ];
            let top = [
                [x - hx, y - hy, zt],
                [x + hx, y - hy, zt],
                [x + hx, y + hy, zt],
                [x - hx, y + hy, zt],
            ];
            let verts = [
                corners[0], corners[1], corners[2], corners[3], top[0], top[1], top[2], top[3],
            ];
            let faces = [
                [0, 1, 2, 3],
                [4, 5, 6, 7],
                [0, 1, 5, 4],
                [1, 2, 6, 5],
                [2, 3, 7, 6],
                [3, 0, 4, 7],
            ];
            for f in faces {
                let p = [verts[f[0]], verts[f[1]], verts[f[2]], verts[f[3]]];
                let n = norm(cross(sub(p[1], p[0]), sub(p[2], p[0])));
                let shaded = shade(color, dot(n, light_dir).abs());
                add_quad_colored(&mut scene.tris, cam, p, shaded);
            }
            if let Some((pos, depth)) = cam.project([x, y, zt]) {
                scene.columns.push((i, pos, depth));
            }
        }

        if self.show_forces {
            self.add_force_arrows(scene, cam, res, method);
        }
    }

    fn add_force_arrows(
        &self,
        scene: &mut Scene,
        cam: &Camera,
        res: &AnalysisResults3D,
        method: &str,
    ) {
        let Some(idx) = self.selected_column else {
            return;
        };
        let cols = &res.columns;
        if idx >= cols.n() {
            return;
        }
        let mres = res
            .result_for(method)
            .unwrap_or_else(|| res.primary_result());
        let base = [cols.x[idx], cols.y[idx], cols.z_base[idx]];
        let s_dir = [
            cols.azimuth_deg.to_radians().cos(),
            cols.azimuth_deg.to_radians().sin(),
            0.0,
        ];
        let w = cols.w[idx];
        let neff = mres.base_normal_eff.as_ref().map(|v| v[idx]).unwrap_or(0.0);
        let smob = mres.base_shear_mob.as_ref().map(|v| v[idx]).unwrap_or(0.0);
        let u = cols.u[idx] * cols.area_base[idx];
        let scale = 0.12 * (cols.h[idx].max(1.0)) / w.abs().max(1e-6);
        let normal = cols.normal_xyz[idx];
        let ca = cols.cos_alpha_s[idx];
        let sa = cols.sin_alpha_s[idx];
        let arrows = [
            ([0.0, 0.0, -w * scale], Color32::from_rgb(250, 210, 90), "W"),
            (
                mul(normal, neff * scale),
                Color32::from_rgb(90, 200, 120),
                "N'",
            ),
            (
                [
                    -ca * s_dir[0] * smob * scale,
                    -ca * s_dir[1] * smob * scale,
                    sa * smob * scale,
                ],
                Color32::from_rgb(230, 90, 80),
                "S_mob",
            ),
            (mul(normal, u * scale), Color32::from_rgb(90, 150, 240), "U"),
        ];
        for (vec, color, label) in arrows {
            let end = add(base, vec);
            if let (Some((a, _)), Some((b, _))) = (cam.project(base), cam.project(end)) {
                scene.lines.push(Line3 {
                    a,
                    b,
                    color,
                    width: 2.5,
                });
                scene.labels.push((b, label.to_string(), color));
            }
        }
    }
}

fn add_quad(scene: &mut Scene, cam: &Camera, p: [[f64; 3]; 4], color: Color32) {
    add_quad_colored(&mut scene.tris, cam, p, color);
}

fn add_quad_colored(tris: &mut Vec<Tri>, cam: &Camera, p: [[f64; 3]; 4], color: Color32) {
    let proj: Option<Vec<(Pos2, f64)>> = p.iter().map(|&v| cam.project(v)).collect();
    let Some(proj) = proj else {
        return;
    };
    if proj.len() < 4 {
        return;
    }
    let d = (proj[0].1 + proj[1].1 + proj[2].1 + proj[3].1) * 0.25;
    tris.push(Tri {
        pts: [proj[0].0, proj[1].0, proj[2].0],
        depth: d,
        color,
    });
    tris.push(Tri {
        pts: [proj[0].0, proj[2].0, proj[3].0],
        depth: d,
        color,
    });
}

fn add_mesh<F>(scene: &mut Scene, cam: &Camera, mesh: &MeshData, color: F, alpha: u8)
where
    F: Fn(f64, [f64; 3]) -> Color32,
{
    for t in &mesh.triangles {
        if t[0] >= mesh.vertices.len() || t[1] >= mesh.vertices.len() || t[2] >= mesh.vertices.len()
        {
            continue;
        }
        let a = mesh.vertices[t[0]];
        let b = mesh.vertices[t[1]];
        let c = mesh.vertices[t[2]];
        let n = norm(cross(sub(b, a), sub(c, a)));
        let pa = cam.project(a);
        let pb = cam.project(b);
        let pc = cam.project(c);
        let (Some((pa, za)), Some((pb, zb)), Some((pc, zc))) = (pa, pb, pc) else {
            continue;
        };
        let z = (a[2] + b[2] + c[2]) / 3.0;
        let base = color(z, n);
        let col = Color32::from_rgba_unmultiplied(base.r(), base.g(), base.b(), alpha);
        scene.tris.push(Tri {
            pts: [pa, pb, pc],
            depth: (za + zb + zc) / 3.0,
            color: col,
        });
    }
}
