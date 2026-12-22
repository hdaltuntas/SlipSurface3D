//! 3D surface loads, point loads, reinforcement, and tension cracks.

use serde::{Deserialize, Serialize};

use crate::geometry::surfaces::SlipSurface;

pub const SUPPORT_KINDS_3D: [&str; 5] = [
    "end_anchored",
    "grouted_tieback",
    "soil_nail",
    "micropile",
    "geotextile",
];

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PatchLoad3D {
    pub x1: f64,
    pub x2: f64,
    pub y1: f64,
    pub y2: f64,
    pub q1: f64,
    #[serde(default)]
    pub q2: Option<f64>,
    #[serde(default)]
    pub azimuth_deg: f64,
    #[serde(default = "default_plunge")]
    pub plunge_deg: f64,
    #[serde(default = "default_patch_name")]
    pub name: String,
    #[serde(default)]
    pub from_stage: i32,
}

fn default_plunge() -> f64 {
    90.0
}
fn default_patch_name() -> String {
    "Patch Load".to_string()
}

impl PatchLoad3D {
    pub fn new(x1: f64, x2: f64, y1: f64, y2: f64, q1: f64, q2: Option<f64>) -> Self {
        let mut p = Self {
            x1,
            x2,
            y1,
            y2,
            q1,
            q2,
            azimuth_deg: 0.0,
            plunge_deg: 90.0,
            name: default_patch_name(),
            from_stage: 0,
        };
        p.normalize();
        p
    }
    fn normalize(&mut self) {
        if self.x2 < self.x1 {
            std::mem::swap(&mut self.x1, &mut self.x2);
            if let Some(q2) = self.q2 {
                let q1 = self.q1;
                self.q1 = q2;
                self.q2 = Some(q1);
            }
        }
        if self.y2 < self.y1 {
            std::mem::swap(&mut self.y1, &mut self.y2);
        }
        if self.q2.is_none() {
            self.q2 = Some(self.q1);
        }
    }
    /// `q1` acts at `x1` and `q2` at `x2`, in whichever order they are given.
    pub fn pressure_at(&self, x: f64, y: f64) -> f64 {
        let within = |v: f64, a: f64, b: f64| v >= a.min(b) && v <= a.max(b);
        if !within(x, self.x1, self.x2) || !within(y, self.y1, self.y2) {
            return 0.0;
        }
        let span = self.x2 - self.x1;
        let t = if span.abs() > 1e-12 {
            ((x - self.x1) / span).clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.q1 + t * (self.q2.unwrap_or(self.q1) - self.q1)
    }
    pub fn unit_direction_xyz(&self) -> [f64; 3] {
        let pl = self.plunge_deg.to_radians();
        let az = self.azimuth_deg.to_radians();
        let ch = pl.cos();
        [ch * az.cos(), ch * az.sin(), -pl.sin()]
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PointLoad3D {
    pub x: f64,
    pub y: f64,
    pub z: f64,
    pub magnitude_kn: f64,
    #[serde(default = "default_azimuth")]
    pub azimuth_deg: f64,
    #[serde(default = "default_plunge")]
    pub plunge_deg: f64,
    #[serde(default = "default_point_name")]
    pub name: String,
    #[serde(default)]
    pub from_stage: i32,
}

fn default_azimuth() -> f64 {
    180.0
}
fn default_point_name() -> String {
    "Point Load".to_string()
}

impl PointLoad3D {
    pub fn force_xyz(&self) -> [f64; 3] {
        let pl = self.plunge_deg.to_radians();
        let az = self.azimuth_deg.to_radians();
        let ch = pl.cos();
        [
            self.magnitude_kn * ch * az.cos(),
            self.magnitude_kn * ch * az.sin(),
            -self.magnitude_kn * pl.sin(),
        ]
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SupportType3D {
    #[serde(default = "default_support_name")]
    pub name: String,
    #[serde(default = "default_support_kind")]
    pub kind: String,
    #[serde(default = "default_tensile")]
    pub tensile_kn: f64,
    #[serde(default = "default_plate")]
    pub plate_kn: f64,
    #[serde(default = "default_bond")]
    pub bond_strength_kn_m: f64,
    #[serde(default = "default_bond_len")]
    pub bond_length_m: f64,
    #[serde(default = "default_pile")]
    pub pile_shear_kn: f64,
    #[serde(default = "default_application")]
    pub application: String,
    #[serde(default = "default_support_color")]
    pub color: String,
}

fn default_support_name() -> String {
    "Tieback 1".to_string()
}
fn default_support_kind() -> String {
    "grouted_tieback".to_string()
}
fn default_tensile() -> f64 {
    200.0
}
fn default_plate() -> f64 {
    150.0
}
fn default_bond() -> f64 {
    80.0
}
fn default_bond_len() -> f64 {
    5.0
}
fn default_pile() -> f64 {
    100.0
}
fn default_application() -> String {
    "active".to_string()
}
fn default_support_color() -> String {
    "#d9534f".to_string()
}

impl Default for SupportType3D {
    fn default() -> Self {
        Self {
            name: default_support_name(),
            kind: default_support_kind(),
            tensile_kn: default_tensile(),
            plate_kn: default_plate(),
            bond_strength_kn_m: default_bond(),
            bond_length_m: default_bond_len(),
            pile_shear_kn: default_pile(),
            application: default_application(),
            color: default_support_color(),
        }
    }
}

impl SupportType3D {
    pub fn capacity_kn(&self, l_above: f64, l_below: f64) -> f64 {
        if l_below <= 1e-6 || l_above < -1e-6 {
            return 0.0;
        }
        match self.kind.as_str() {
            "end_anchored" => {
                if self.plate_kn > 0.0 {
                    self.tensile_kn.min(self.plate_kn)
                } else {
                    self.tensile_kn
                }
            }
            "grouted_tieback" => {
                let total = l_above + l_below;
                let bonded_in_anchor = l_below.min(if self.bond_length_m > 0.0 {
                    self.bond_length_m
                } else {
                    total
                });
                let pullout = self.bond_strength_kn_m * bonded_in_anchor;
                let mut head_cap = self.plate_kn
                    + self.bond_strength_kn_m * (l_above - (total - self.bond_length_m)).max(0.0);
                if self.plate_kn <= 0.0 {
                    head_cap = self.tensile_kn;
                }
                self.tensile_kn.min(pullout).min(head_cap)
            }
            "soil_nail" | "geotextile" => {
                let pullout_below = self.bond_strength_kn_m * l_below;
                let pullout_above = self.plate_kn + self.bond_strength_kn_m * l_above.max(0.0);
                self.tensile_kn.min(pullout_below).min(pullout_above)
            }
            "micropile" => self.pile_shear_kn,
            _ => 0.0,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Bolt3D {
    pub head_xyz: [f64; 3],
    pub tip_xyz: [f64; 3],
    pub support_type: SupportType3D,
    #[serde(default = "default_bolt_label")]
    pub label: String,
}

fn default_bolt_label() -> String {
    "Bolt".to_string()
}

impl Bolt3D {
    /// Intersection with the surface: (hit xyz, force on sliding mass, capacity).
    pub fn intersect_surface(
        &self,
        surface: &SlipSurface,
        n_samples: usize,
    ) -> Option<([f64; 3], [f64; 3], f64)> {
        let a = self.head_xyz;
        let b = self.tip_xyz;
        let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let total = (ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2]).sqrt();
        if total <= 1e-6 {
            return None;
        }
        let (hit, _) = surface.intersect_segment(a, b, n_samples)?;
        let hit_t = ((hit[0] - a[0]) * ab[0] + (hit[1] - a[1]) * ab[1] + (hit[2] - a[2]) * ab[2])
            / (total * total);
        if !(0.0..=1.0).contains(&hit_t) {
            return None;
        }
        let l_above = hit_t * total;
        let l_below = (1.0 - hit_t) * total;
        let cap = self.support_type.capacity_kn(l_above, l_below);
        if cap <= 0.0 {
            return None;
        }
        let u = [ab[0] / total, ab[1] / total, ab[2] / total];
        Some((hit, [cap * u[0], cap * u[1], cap * u[2]], cap))
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TensionCrack3D {
    #[serde(default)]
    pub depth_m: f64,
    #[serde(default)]
    pub water_fill_fraction: f64,
}

impl Default for TensionCrack3D {
    fn default() -> Self {
        Self {
            depth_m: 0.0,
            water_fill_fraction: 0.0,
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct LoadSet3D {
    #[serde(default)]
    pub patch_loads: Vec<PatchLoad3D>,
    #[serde(default)]
    pub point_loads: Vec<PointLoad3D>,
    #[serde(default)]
    pub bolts: Vec<Bolt3D>,
    #[serde(default)]
    pub tension_crack: Option<TensionCrack3D>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BoltPatternSpec3D {
    pub x_min: f64,
    pub x_max: f64,
    pub y_min: f64,
    pub y_max: f64,
    #[serde(default = "default_spacing")]
    pub spacing_x: f64,
    #[serde(default = "default_spacing")]
    pub spacing_y: f64,
    #[serde(default = "default_bolt_length")]
    pub length_m: f64,
    #[serde(default = "default_plunge_15")]
    pub plunge_deg: f64,
    #[serde(default)]
    pub trend_azimuth_deg: f64,
    #[serde(default = "default_support_name")]
    pub support_type_name: String,
    #[serde(default = "default_label_prefix")]
    pub label_prefix: String,
    #[serde(default)]
    pub stagger_rows: bool,
}

fn default_spacing() -> f64 {
    3.0
}
fn default_bolt_length() -> f64 {
    12.0
}
fn default_plunge_15() -> f64 {
    15.0
}
fn default_label_prefix() -> String {
    "Pattern Bolt".to_string()
}

impl Default for BoltPatternSpec3D {
    fn default() -> Self {
        Self {
            x_min: 0.0,
            x_max: 20.0,
            y_min: 0.0,
            y_max: 20.0,
            spacing_x: default_spacing(),
            spacing_y: default_spacing(),
            length_m: default_bolt_length(),
            plunge_deg: default_plunge_15(),
            trend_azimuth_deg: 0.0,
            support_type_name: default_support_name(),
            label_prefix: default_label_prefix(),
            stagger_rows: false,
        }
    }
}

/// Generate collar-on-terrain bolt dicts.
pub fn generate_bolt_pattern_3d(
    ground_z_fn: &dyn Fn(f64, f64) -> f64,
    spec: &BoltPatternSpec3D,
) -> Result<Vec<Bolt3D>, String> {
    if !(spec.length_m > 0.0 && spec.spacing_x > 0.0 && spec.spacing_y > 0.0) {
        return Err("Bolt pattern length and spacings must be positive.".into());
    }
    let x0 = spec.x_min.min(spec.x_max);
    let x1 = spec.x_min.max(spec.x_max);
    let y0 = spec.y_min.min(spec.y_max);
    let y1 = spec.y_min.max(spec.y_max);
    let nx = (((x1 - x0) / spec.spacing_x + 1e-9).floor() as usize + 1).max(1);
    let ny = (((y1 - y0) / spec.spacing_y + 1e-9).floor() as usize + 1).max(1);
    let xs: Vec<f64> = if nx > 1 {
        (0..nx).map(|i| x0 + i as f64 * spec.spacing_x).collect()
    } else {
        vec![0.5 * (x0 + x1)]
    };
    let ys: Vec<f64> = if ny > 1 {
        (0..ny).map(|i| y0 + i as f64 * spec.spacing_y).collect()
    } else {
        vec![0.5 * (y0 + y1)]
    };
    let pl = spec.plunge_deg.to_radians();
    let az = spec.trend_azimuth_deg.to_radians();
    let dir = [
        spec.length_m * pl.cos() * az.cos(),
        spec.length_m * pl.cos() * az.sin(),
        -spec.length_m * pl.sin(),
    ];
    let mut out = Vec::new();
    let mut idx = 1;
    for (r_i, &xv) in xs.iter().enumerate() {
        let y_shift = if spec.stagger_rows && r_i % 2 == 1 {
            0.5 * spec.spacing_y
        } else {
            0.0
        };
        for &yv_raw in &ys {
            let yv = yv_raw + y_shift;
            if yv > y1 + 1e-6 {
                continue;
            }
            let zv = ground_z_fn(xv, yv);
            let head = [xv, yv, zv];
            let tip = [xv + dir[0], yv + dir[1], zv + dir[2]];
            out.push(Bolt3D {
                head_xyz: head,
                tip_xyz: tip,
                support_type: SupportType3D {
                    name: spec.support_type_name.clone(),
                    ..Default::default()
                },
                label: format!("{} {}", spec.label_prefix, idx),
            });
            idx += 1;
        }
    }
    Ok(out)
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GeotextileSheet3D {
    #[serde(default = "default_geotextile_name")]
    pub name: String,
    #[serde(default)]
    pub x1: f64,
    #[serde(default = "default_ten")]
    pub x2: f64,
    #[serde(default)]
    pub y1: f64,
    #[serde(default = "default_ten")]
    pub y2: f64,
    #[serde(default)]
    pub z: f64,
    #[serde(default = "default_tensile_m")]
    pub tensile_kn_m: f64,
    #[serde(default = "default_pullout")]
    pub pullout_kpa: f64,
    #[serde(default)]
    pub anchorage_kn_m: f64,
    #[serde(default)]
    pub azimuth_deg: f64,
    #[serde(default)]
    pub dip_deg: f64,
    #[serde(default = "default_azimuth")]
    pub dip_dir_deg: f64,
    #[serde(default = "default_strip_spacing")]
    pub strip_spacing: f64,
    #[serde(default = "default_passive")]
    pub application: String,
    #[serde(default)]
    pub from_stage: i32,
}

fn default_geotextile_name() -> String {
    "Geotextile 1".to_string()
}
fn default_ten() -> f64 {
    10.0
}
fn default_tensile_m() -> f64 {
    50.0
}
fn default_pullout() -> f64 {
    20.0
}
fn default_strip_spacing() -> f64 {
    1.0
}
fn default_passive() -> String {
    "passive".to_string()
}

impl Default for GeotextileSheet3D {
    fn default() -> Self {
        Self {
            name: default_geotextile_name(),
            x1: 0.0,
            x2: 10.0,
            y1: 0.0,
            y2: 10.0,
            z: 0.0,
            tensile_kn_m: default_tensile_m(),
            pullout_kpa: default_pullout(),
            anchorage_kn_m: 0.0,
            azimuth_deg: 0.0,
            dip_deg: 0.0,
            dip_dir_deg: default_azimuth(),
            strip_spacing: default_strip_spacing(),
            application: default_passive(),
            from_stage: 0,
        }
    }
}

impl GeotextileSheet3D {
    pub fn z_at(&self, x: f64, y: f64) -> f64 {
        let dd = self.dip_dir_deg.to_radians();
        let xc = 0.5 * (self.x1 + self.x2);
        let yc = 0.5 * (self.y1 + self.y2);
        let drop = self.dip_deg.to_radians().tan() * ((x - xc) * dd.cos() + (y - yc) * dd.sin());
        self.z - drop
    }
    pub fn corners(&self) -> [[f64; 3]; 4] {
        let xy = [
            [self.x1, self.y1],
            [self.x2, self.y1],
            [self.x2, self.y2],
            [self.x1, self.y2],
        ];
        [
            [xy[0][0], xy[0][1], self.z_at(xy[0][0], xy[0][1])],
            [xy[1][0], xy[1][1], self.z_at(xy[1][0], xy[1][1])],
            [xy[2][0], xy[2][1], self.z_at(xy[2][0], xy[2][1])],
            [xy[3][0], xy[3][1], self.z_at(xy[3][0], xy[3][1])],
        ]
    }
    /// Strip centre lines as (a, b, width).
    pub fn strip_segments(&self) -> Vec<([f64; 3], [f64; 3], f64)> {
        if self.strip_spacing.is_nan() || self.strip_spacing <= 0.0 {
            return Vec::new();
        }
        let az = self.azimuth_deg.to_radians();
        let d = [az.cos(), az.sin()];
        let n = [-d[1], d[0]];
        let centre = [0.5 * (self.x1 + self.x2), 0.5 * (self.y1 + self.y2)];
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for c in self.corners() {
            let off = (c[0] - centre[0]) * n[0] + (c[1] - centre[1]) * n[1];
            lo = lo.min(off);
            hi = hi.max(off);
        }
        let n_strips = (((hi - lo) / self.strip_spacing).round() as usize).max(1);
        let width = (hi - lo) / n_strips as f64;
        let mut out = Vec::new();
        for i in 0..n_strips {
            let origin = [
                centre[0] + (lo + (i as f64 + 0.5) * width) * n[0],
                centre[1] + (lo + (i as f64 + 0.5) * width) * n[1],
            ];
            let mut t0 = f64::NEG_INFINITY;
            let mut t1 = f64::INFINITY;
            for (axis, (a, b)) in [(0usize, (self.x1, self.x2)), (1, (self.y1, self.y2))] {
                let (b_lo, b_hi) = (a.min(b), a.max(b));
                if d[axis].abs() < 1e-12 {
                    if !(b_lo - 1e-9 <= origin[axis] && origin[axis] <= b_hi + 1e-9) {
                        t0 = 1.0;
                        t1 = 0.0;
                    }
                    continue;
                }
                let ta = (b_lo - origin[axis]) / d[axis];
                let tb = (b_hi - origin[axis]) / d[axis];
                t0 = t0.max(ta.min(tb));
                t1 = t1.min(ta.max(tb));
            }
            if t1 - t0 <= 1e-6 {
                continue;
            }
            let pa = [origin[0] + t0 * d[0], origin[1] + t0 * d[1]];
            let pb = [origin[0] + t1 * d[0], origin[1] + t1 * d[1]];
            out.push((
                [pa[0], pa[1], self.z_at(pa[0], pa[1])],
                [pb[0], pb[1], self.z_at(pb[0], pb[1])],
                width,
            ));
        }
        out
    }
    pub fn to_bolts(&self, ground_z_fn: &dyn Fn(f64, f64) -> f64) -> Vec<Bolt3D> {
        let mut bolts = Vec::new();
        for (i, (a, b, width)) in self.strip_segments().iter().enumerate() {
            let st = SupportType3D {
                name: format!("{} strip", self.name),
                kind: "geotextile".into(),
                tensile_kn: self.tensile_kn_m * width,
                plate_kn: self.anchorage_kn_m * width,
                bond_strength_kn_m: self.pullout_kpa * width,
                bond_length_m: 0.0,
                pile_shear_kn: 0.0,
                application: self.application.clone(),
                color: "#0ea5e9".into(),
            };
            let cover_a = ground_z_fn(a[0], a[1]) - a[2];
            let cover_b = ground_z_fn(b[0], b[1]) - b[2];
            let (head, tip) = if cover_a <= cover_b {
                (*a, *b)
            } else {
                (*b, *a)
            };
            bolts.push(Bolt3D {
                head_xyz: head,
                tip_xyz: tip,
                support_type: st,
                label: format!("{} strip {}", self.name, i + 1),
            });
        }
        bolts
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PileRow3D {
    #[serde(default = "default_pile_row_name")]
    pub name: String,
    #[serde(default)]
    pub x1: f64,
    #[serde(default)]
    pub y1: f64,
    #[serde(default)]
    pub x2: f64,
    #[serde(default = "default_ten")]
    pub y2: f64,
    #[serde(default = "default_pile_spacing")]
    pub spacing: f64,
    #[serde(default = "default_bolt_length")]
    pub length_m: f64,
    #[serde(default = "default_pile_shear")]
    pub shear_kn: f64,
    #[serde(default = "default_passive")]
    pub application: String,
    #[serde(default)]
    pub from_stage: i32,
}

fn default_pile_row_name() -> String {
    "Pile Row 1".to_string()
}
fn default_pile_spacing() -> f64 {
    2.0
}
fn default_pile_shear() -> f64 {
    150.0
}

impl Default for PileRow3D {
    fn default() -> Self {
        Self {
            name: default_pile_row_name(),
            x1: 0.0,
            y1: 0.0,
            x2: 0.0,
            y2: 10.0,
            spacing: default_pile_spacing(),
            length_m: default_bolt_length(),
            shear_kn: default_pile_shear(),
            application: default_passive(),
            from_stage: 0,
        }
    }
}

impl PileRow3D {
    pub fn pile_positions(&self) -> Vec<[f64; 2]> {
        if self.spacing.is_nan() || self.spacing <= 0.0 {
            return Vec::new();
        }
        let row_len = ((self.x2 - self.x1).powi(2) + (self.y2 - self.y1).powi(2)).sqrt();
        let n = ((row_len / self.spacing + 1e-9).floor() as usize) + 1;
        if n == 1 || row_len < 1e-9 {
            return vec![[0.5 * (self.x1 + self.x2), 0.5 * (self.y1 + self.y2)]];
        }
        let margin = 0.5 * (row_len - (n - 1) as f64 * self.spacing);
        (0..n)
            .map(|i| {
                let t = (margin + i as f64 * self.spacing) / row_len;
                [
                    self.x1 + t * (self.x2 - self.x1),
                    self.y1 + t * (self.y2 - self.y1),
                ]
            })
            .collect()
    }
    pub fn to_bolts(&self, ground_z_fn: &dyn Fn(f64, f64) -> f64) -> Vec<Bolt3D> {
        let st = SupportType3D {
            name: format!("{} pile", self.name),
            kind: "micropile".into(),
            tensile_kn: 0.0,
            plate_kn: 0.0,
            bond_strength_kn_m: 0.0,
            bond_length_m: 0.0,
            pile_shear_kn: self.shear_kn,
            application: self.application.clone(),
            color: "#64748b".into(),
        };
        self.pile_positions()
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let z_head = ground_z_fn(p[0], p[1]);
                Bolt3D {
                    head_xyz: [p[0], p[1], z_head],
                    tip_xyz: [p[0], p[1], z_head - self.length_m],
                    support_type: st.clone(),
                    label: format!("{} pile {}", self.name, i + 1),
                }
            })
            .collect()
    }
}
