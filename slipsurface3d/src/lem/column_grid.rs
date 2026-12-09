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
    pub crack_water_force_s: f64,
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

    /// Re-orient the sliding-frame projections to a new azimuth.
    pub fn reproject_azimuth(&self, new_azimuth_deg: f64) -> ColumnGrid {
        let az = new_azimuth_deg.rem_euclid(360.0);
        let psi = az.to_radians();
        let (sx, sy) = (psi.cos(), psi.sin());
        let (tx, ty) = (-sy, sx);
        let n = self.n();
        let mut s = vec![0.0; n];
        let mut t = vec![0.0; n];
        let mut tan_as = vec![0.0; n];
        let mut tan_at = vec![0.0; n];
        let mut alpha_s = vec![0.0; n];
        let mut sin_as = vec![0.0; n];
        let mut cos_as = vec![0.0; n];
        let mut ns = vec![0.0; n];
        let mut nt = vec![0.0; n];
        for i in 0..n {
            s[i] = self.x[i] * sx + self.y[i] * sy;
            t[i] = self.x[i] * tx + self.y[i] * ty;
            tan_as[i] = -(self.dz_dx[i] * sx + self.dz_dy[i] * sy);
            tan_at[i] = -(self.dz_dx[i] * tx + self.dz_dy[i] * ty);
            alpha_s[i] = tan_as[i].atan();
            sin_as[i] = alpha_s[i].sin();
            cos_as[i] = alpha_s[i].cos();
            ns[i] = tan_as[i] / self.jacobian[i];
            nt[i] = tan_at[i] / self.jacobian[i];
        }
        let (sc, zc) = if let Some((c, z)) = self.surface.rotation_center_sz(az) {
            (c, z)
        } else {
            let s_min = s.iter().copied().fold(f64::INFINITY, f64::min);
            let s_max = s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let z_max = self.z_top.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            (
                0.5 * (s_min + s_max),
                z_max + 0.6 * (s_max - s_min).max(1.0),
            )
        };
        let zero = vec![0.0; n];
        let fx_a = if self.fx_active.len() == n {
            self.fx_active.clone()
        } else {
            zero.clone()
        };
        let fy_a = if self.fy_active.len() == n {
            self.fy_active.clone()
        } else {
            zero.clone()
        };
        let fx_p = if self.fx_passive.len() == n {
            self.fx_passive.clone()
        } else {
            zero.clone()
        };
        let fy_p = if self.fy_passive.len() == n {
            self.fy_passive.clone()
        } else {
            zero.clone()
        };
        let mut qs_a = vec![0.0; n];
        let mut qt_a = vec![0.0; n];
        let mut qs_p = vec![0.0; n];
        let mut qt_p = vec![0.0; n];
        let mut ms_a = vec![0.0; n];
        let mut ms_p = vec![0.0; n];
        for i in 0..n {
            qs_a[i] = fx_a[i] * sx + fy_a[i] * sy;
            qt_a[i] = fx_a[i] * tx + fy_a[i] * ty;
            qs_p[i] = fx_p[i] * sx + fy_p[i] * sy;
            qt_p[i] = fx_p[i] * tx + fy_p[i] * ty;
            ms_a[i] = (s[i] - sc) * self.qz_active[i] - (self.z_top[i] - zc) * qs_a[i];
            ms_p[i] = (s[i] - sc) * self.qz_passive[i] - (self.z_base[i] - zc) * qs_p[i];
        }
        let mut out = self.clone();
        out.azimuth_deg = az;
        out.s = s;
        out.t = t;
        out.sc = sc;
        out.zc = zc;
        out.tan_alpha_s = tan_as;
        out.tan_alpha_t = tan_at;
        out.alpha_s = alpha_s;
        out.sin_alpha_s = sin_as;
        out.cos_alpha_s = cos_as;
        out.ns = ns;
        out.nt = nt;
        out.qs_active = qs_a;
        out.qt_active = qt_a;
        out.qs_passive = qs_p;
        out.qt_passive = qt_p;
        out.ms_active = ms_a;
        out.ms_passive = ms_p;
        out.fx_active = fx_a;
        out.fy_active = fy_a;
        out.fx_passive = fx_p;
        out.fy_passive = fy_p;
        out
    }
}
