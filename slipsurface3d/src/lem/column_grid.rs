//! Data structures for the 3D Method of Columns.

use std::sync::Arc;

use crate::geometry::surfaces::SlipSurface;
use crate::loads::LoadSet3D;
use crate::materials::Material3D;

pub const GAMMA_W: f64 = 9.81; // kN/m^3

#[derive(Debug)]
pub struct ColumnDiscretizationError(pub String);

impl std::fmt::Display for ColumnDiscretizationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}
impl std::error::Error for ColumnDiscretizationError {}

pub type PoreFn = Arc<dyn Fn(f64, f64, f64) -> f64 + Send + Sync>;

#[derive(Clone, Default)]
pub struct ColumnOptions {
    pub nx: usize,
    pub ny: usize,
    pub n_sub: usize,
    pub gamma_w: f64,
    pub pore_mode: String,
    pub ru: f64,
    pub kh: f64,
    pub kv: f64,
    pub sliding_mode: String,
    pub azimuth_deg: f64,
    pub min_depth: f64,
    pub min_columns: usize,
    pub loads: Option<LoadSet3D>,
    pub pore_pressure_fn: Option<PoreFn>,
}

impl ColumnOptions {
    pub fn new() -> Self {
        Self {
            nx: 28,
            ny: 24,
            n_sub: 20,
            gamma_w: GAMMA_W,
            pore_mode: "water_table".to_string(),
            ru: 0.0,
            kh: 0.0,
            kv: 0.0,
            sliding_mode: "auto".to_string(),
            azimuth_deg: 180.0,
            min_depth: 0.05,
            min_columns: 6,
            loads: None,
            pore_pressure_fn: None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct SupportHit3D {
    pub label: String,
    pub hit_xyz: [f64; 3],
    pub force_xyz_kn: [f64; 3],
    pub capacity_kn: f64,
    pub application: String,
    pub kind: String,
    pub col_idx: usize,
}

#[derive(Clone)]
pub struct ColumnGrid {
    pub ix: Vec<usize>,
    pub iy: Vec<usize>,
    pub nx_grid: usize,
    pub ny_grid: usize,
    pub dx: f64,
    pub dy: f64,
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub z_base: Vec<f64>,
    pub z_top: Vec<f64>,
    pub z_cg: Vec<f64>,
    pub h: Vec<f64>,
    pub d_a: Vec<f64>,
    pub area_base: Vec<f64>,

    pub azimuth_deg: f64,
    pub s: Vec<f64>,
    pub t: Vec<f64>,
    pub sc: f64,
    pub zc: f64,
    pub dz_dx: Vec<f64>,
    pub dz_dy: Vec<f64>,
    pub tan_alpha_s: Vec<f64>,
    pub tan_alpha_t: Vec<f64>,
    pub alpha_s: Vec<f64>,
    pub sin_alpha_s: Vec<f64>,
    pub cos_alpha_s: Vec<f64>,
    pub jacobian: Vec<f64>,
    pub ns: Vec<f64>,
    pub nt: Vec<f64>,
    pub nz: Vec<f64>,
    pub normal_xyz: Vec<[f64; 3]>,

    pub w: Vec<f64>,
    pub u: Vec<f64>,
    pub u_excess: Vec<f64>,
    pub sigma_v_eff: Vec<f64>,
    pub mat_idx: Vec<usize>,
    pub materials: Vec<Material3D>,
    pub material_colors: Vec<String>,
    pub surface: SlipSurface,

    pub kh: f64,
    pub kv: f64,
    pub qs_active: Vec<f64>,
    pub qt_active: Vec<f64>,
    pub qz_active: Vec<f64>,
    pub ms_active: Vec<f64>,
    pub qs_passive: Vec<f64>,
    pub qt_passive: Vec<f64>,
    pub qz_passive: Vec<f64>,
    pub ms_passive: Vec<f64>,
    pub fx_active: Vec<f64>,
    pub fy_active: Vec<f64>,
    pub fx_passive: Vec<f64>,
    pub fy_passive: Vec<f64>,
    /// Azimuth-independent load moments `Σ(x·Fz − z·Fx)` and `Σ(y·Fz − z·Fy)`.
    pub mx_active: Vec<f64>,
    pub my_active: Vec<f64>,
    pub mx_passive: Vec<f64>,
    pub my_passive: Vec<f64>,
    /// Tension-crack water force (global X, Y) and its first moment `Σ z·F`.
    pub crack_water_xy: [f64; 2],
    pub crack_water_z_xy: [f64; 2],
    pub crack_water_force_s: f64,
    pub crack_water_force_t: f64,
    pub crack_water_moment: f64,
    pub support_hits: Vec<SupportHit3D>,
}

impl ColumnGrid {
    pub fn n(&self) -> usize {
        self.x.len()
    }
    pub fn total_volume(&self) -> f64 {
        self.h.iter().zip(&self.d_a).map(|(h, a)| h * a).sum()
    }
    pub fn total_weight(&self) -> f64 {
        self.w.iter().sum()
    }
    pub fn max_depth(&self) -> f64 {
        self.h.iter().copied().fold(0.0, f64::max)
    }
    pub fn wv(&self) -> Vec<f64> {
        self.w.iter().map(|w| w * (1.0 - self.kv)).collect()
    }
    pub fn fh(&self) -> Vec<f64> {
        self.w.iter().map(|w| w * self.kh).collect()
    }

    /// Add a force (global components) applied at `point` to column `col`.
    /// Call `orient` afterwards to refresh the sliding-frame components.
    pub fn add_force(&mut self, col: usize, passive: bool, point: [f64; 3], force: [f64; 3]) {
        let (fx, fy, qz, mx, my) = if passive {
            (
                &mut self.fx_passive,
                &mut self.fy_passive,
                &mut self.qz_passive,
                &mut self.mx_passive,
                &mut self.my_passive,
            )
        } else {
            (
                &mut self.fx_active,
                &mut self.fy_active,
                &mut self.qz_active,
                &mut self.mx_active,
                &mut self.my_active,
            )
        };
        fx[col] += force[0];
        fy[col] += force[1];
        qz[col] += force[2];
        mx[col] += point[0] * force[2] - point[2] * force[0];
        my[col] += point[1] * force[2] - point[2] * force[1];
    }

    /// Compute every quantity that depends on the sliding azimuth.
    pub fn orient(&mut self, azimuth_deg: f64) {
        let az = azimuth_deg.rem_euclid(360.0);
        let psi = az.to_radians();
        let (sx, sy) = (psi.cos(), psi.sin());
        let (tx, ty) = (-sy, sx);
        let n = self.n();
        for i in 0..n {
            let tan_as = -(self.dz_dx[i] * sx + self.dz_dy[i] * sy);
            let tan_at = -(self.dz_dx[i] * tx + self.dz_dy[i] * ty);
            let alpha = tan_as.atan();
            self.s[i] = self.x[i] * sx + self.y[i] * sy;
            self.t[i] = self.x[i] * tx + self.y[i] * ty;
            self.tan_alpha_s[i] = tan_as;
            self.tan_alpha_t[i] = tan_at;
            self.alpha_s[i] = alpha;
            self.sin_alpha_s[i] = alpha.sin();
            self.cos_alpha_s[i] = alpha.cos();
            self.ns[i] = tan_as / self.jacobian[i];
            self.nt[i] = tan_at / self.jacobian[i];
        }
        let (sc, zc) = self.surface.rotation_center_sz(az).unwrap_or_else(|| {
            let s_min = self.s.iter().copied().fold(f64::INFINITY, f64::min);
            let s_max = self.s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let z_max = self.z_top.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            (
                0.5 * (s_min + s_max),
                z_max + 0.6 * (s_max - s_min).max(1.0),
            )
        });

        // A micropile resists along the column base, opposite to sliding.
        for k in 0..self.support_hits.len() {
            let hit = &self.support_hits[k];
            if hit.kind != "micropile" {
                continue;
            }
            let (col, cap, point, old) =
                (hit.col_idx, hit.capacity_kn, hit.hit_xyz, hit.force_xyz_kn);
            let passive = hit.application == "passive";
            let (ca, sa) = (self.cos_alpha_s[col], self.sin_alpha_s[col]);
            let new = [-ca * sx * cap, -ca * sy * cap, sa * cap];
            let delta = [new[0] - old[0], new[1] - old[1], new[2] - old[2]];
            self.add_force(col, passive, point, delta);
            self.support_hits[k].force_xyz_kn = new;
        }

        for i in 0..n {
            let qs_a = self.fx_active[i] * sx + self.fy_active[i] * sy;
            let qs_p = self.fx_passive[i] * sx + self.fy_passive[i] * sy;
            self.qs_active[i] = qs_a;
            self.qs_passive[i] = qs_p;
            self.qt_active[i] = self.fx_active[i] * tx + self.fy_active[i] * ty;
            self.qt_passive[i] = self.fx_passive[i] * tx + self.fy_passive[i] * ty;
            // M = (s - sc)·Fz - (z - zc)·Fs about the rotation axis.
            self.ms_active[i] = sx * self.mx_active[i] + sy * self.my_active[i]
                - sc * self.qz_active[i]
                + zc * qs_a;
            self.ms_passive[i] = sx * self.mx_passive[i] + sy * self.my_passive[i]
                - sc * self.qz_passive[i]
                + zc * qs_p;
        }
        let [cfx, cfy] = self.crack_water_xy;
        let [czx, czy] = self.crack_water_z_xy;
        self.crack_water_force_s = cfx * sx + cfy * sy;
        self.crack_water_force_t = cfx * tx + cfy * ty;
        self.crack_water_moment = zc * self.crack_water_force_s - (czx * sx + czy * sy);
        self.azimuth_deg = az;
        self.sc = sc;
        self.zc = zc;
    }

    /// Re-orient the sliding-frame projections to a new azimuth.
    pub fn reproject_azimuth(&self, new_azimuth_deg: f64) -> ColumnGrid {
        let mut out = self.clone();
        out.orient(new_azimuth_deg);
        out
    }
}
