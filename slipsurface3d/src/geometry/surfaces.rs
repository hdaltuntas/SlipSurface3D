//! Three-dimensional slip surface representations.

use std::collections::HashMap;
use std::sync::OnceLock;

use serde::{Deserialize, Serialize};

use super::terrain::HorizonSurface;

pub const MAX_VERTICAL_HITS: usize = 8;
pub const NZ_FLOOR_MIN: f64 = 1e-3;

#[derive(Clone, Copy, Debug, Default)]
pub struct BaseSample {
    pub z: f64,
    pub dz_dx: f64,
    pub dz_dy: f64,
    pub normal: [f64; 3],
    pub n_hits: usize,
    pub jacobian: f64,
}

impl BaseSample {
    pub fn valid(&self) -> bool {
        self.z.is_finite() && self.jacobian.is_finite() && self.jacobian > 0.0
    }
}

/// Triangulated mesh used by the viewport and exporters.
#[derive(Clone, Debug, Default)]
pub struct MeshData {
    pub vertices: Vec<[f64; 3]>,
    pub triangles: Vec<[usize; 3]>,
}

/// A single planar discontinuity of a rock wedge.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WedgePlane3D {
    pub dip_deg: f64,
    pub dip_dir_deg: f64,
    #[serde(default)]
    pub x0: f64,
    #[serde(default)]
    pub y0: f64,
    #[serde(default)]
    pub z0: f64,
    #[serde(default = "default_joint_name")]
    pub name: String,
}

fn default_joint_name() -> String {
    "Joint".to_string()
}

impl WedgePlane3D {
    pub fn z_at(&self, x: f64, y: f64) -> f64 {
        let slope = self.dip_deg.to_radians().tan();
        let az = self.dip_dir_deg.to_radians();
        self.z0 - slope * ((x - self.x0) * az.cos() + (y - self.y0) * az.sin())
    }
    pub fn slope_xy(&self) -> (f64, f64) {
        let slope = self.dip_deg.to_radians().tan();
        let az = self.dip_dir_deg.to_radians();
        (-slope * az.cos(), -slope * az.sin())
    }
    pub fn upward_normal(&self) -> [f64; 3] {
        let a = self.dip_deg.to_radians();
        let b = self.dip_dir_deg.to_radians();
        [a.sin() * b.cos(), a.sin() * b.sin(), a.cos()]
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EllipsoidSurface {
    pub xc: f64,
    pub yc: f64,
    pub zc: f64,
    pub rx: f64,
    pub ry: f64,
    pub rz: f64,
    #[serde(default = "default_azimuth")]
    pub azimuth_deg: f64,
    #[serde(default = "default_sheet")]
    pub sheet: String,
}

fn default_azimuth() -> f64 {
    180.0
}
fn default_sheet() -> String {
    "lower".to_string()
}

impl EllipsoidSurface {
    pub fn new(xc: f64, yc: f64, zc: f64, rx: f64, ry: f64, rz: f64, azimuth_deg: f64) -> Self {
        assert!(
            rx > 0.0 && ry > 0.0 && rz > 0.0,
            "ellipsoid semi-axes must be positive"
        );
        Self {
            xc,
            yc,
            zc,
            rx,
            ry,
            rz,
            azimuth_deg,
            sheet: "lower".to_string(),
        }
    }

    fn local_uv(&self, x: f64, y: f64) -> (f64, f64, f64, f64) {
        let psi = self.azimuth_deg.to_radians();
        let (cp, sp) = (psi.cos(), psi.sin());
        let dx = x - self.xc;
        let dy = y - self.yc;
        (dx * cp + dy * sp, -dx * sp + dy * cp, cp, sp)
    }

    fn sheet_z(&self, x: f64, y: f64, lower: bool) -> f64 {
        let (u, v, _, _) = self.local_uv(x, y);
        let rho2 = (u / self.rx).powi(2) + (v / self.ry).powi(2);
        if rho2 >= 1.0 - 1e-12 {
            return f64::NAN;
        }
        let half = self.rz * (1.0 - rho2).max(0.0).sqrt();
        if lower {
            self.zc - half
        } else {
            self.zc + half
        }
    }

    pub fn z_at(&self, x: f64, y: f64) -> f64 {
        self.sheet_z(x, y, self.sheet != "upper")
    }

    pub fn gradients_at(&self, x: f64, y: f64) -> (f64, f64) {
        let (u, v, cp, sp) = self.local_uv(x, y);
        let rho2 = (u / self.rx).powi(2) + (v / self.ry).powi(2);
        if rho2 >= 1.0 - 1e-9 {
            return (f64::NAN, f64::NAN);
        }
        let rad = (1.0 - rho2).max(1e-12).sqrt();
        let dz_du = self.rz * u / (self.rx * self.rx * rad);
        let dz_dv = self.rz * v / (self.ry * self.ry * rad);
        let gx = dz_du * cp - dz_dv * sp;
        let gy = dz_du * sp + dz_dv * cp;
        if self.sheet == "upper" {
            (-gx, -gy)
        } else {
            (gx, gy)
        }
    }

    pub fn footprint_bounds(&self) -> (f64, f64, f64, f64) {
        let psi = self.azimuth_deg.to_radians();
        let (cp, sp) = (psi.cos().abs(), psi.sin().abs());
        let hx = ((self.rx * cp).powi(2) + (self.ry * sp).powi(2)).sqrt();
        let hy = ((self.rx * sp).powi(2) + (self.ry * cp).powi(2)).sqrt();
        (self.xc - hx, self.xc + hx, self.yc - hy, self.yc + hy)
    }

    pub fn rotation_center_sz(&self, azimuth_deg: f64) -> (f64, f64) {
        let psi = azimuth_deg.to_radians();
        (self.xc * psi.cos() + self.yc * psi.sin(), self.zc)
    }
}

/// Slip surface given by a triangle mesh, or by a point cloud that is
/// triangulated in plan. Where sheets overlap in plan, the lowest one is used.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MeshSurface {
    pub vertices: Vec<[f64; 3]>,
    #[serde(default)]
    pub faces: Option<Vec<[usize; 3]>>,
    #[serde(default = "default_true")]
    pub auto_orient: bool,
    #[serde(skip)]
    index: OnceLock<TriIndex>,
}

impl MeshSurface {
    pub fn new(vertices: Vec<[f64; 3]>, faces: Option<Vec<[usize; 3]>>) -> Self {
        Self {
            vertices,
            faces,
            auto_orient: true,
            index: OnceLock::new(),
        }
    }

    /// `(z, dz/dx, dz/dy)` at a plan position covered by the mesh.
    fn sample(&self, x: f64, y: f64) -> Option<(f64, f64, f64)> {
        let index = self
            .index
            .get_or_init(|| TriIndex::build(&self.vertices, self.faces.as_deref()));
        let mut best: Option<(f64, f64, f64)> = None;
        for &k in index.candidates(x, y) {
            let [a, b, c] = index.triangles[k].map(|i| self.vertices[i]);
            let (ux, uy, uz) = (b[0] - a[0], b[1] - a[1], b[2] - a[2]);
            let (vx, vy, vz) = (c[0] - a[0], c[1] - a[1], c[2] - a[2]);
            let det = ux * vy - vx * uy;
            let l1 = ((x - a[0]) * vy - vx * (y - a[1])) / det;
            let l2 = (ux * (y - a[1]) - (x - a[0]) * uy) / det;
            if l1 < -1e-9 || l2 < -1e-9 || l1 + l2 > 1.0 + 1e-9 {
                continue;
            }
            let z = a[2] + l1 * uz + l2 * vz;
            if best.is_none_or(|(lowest, _, _)| z < lowest) {
                best = Some((z, (uz * vy - vz * uy) / det, (ux * vz - vx * uz) / det));
            }
        }
        best
    }
}

/// Triangles bucketed on a regular plan grid for fast point location.
#[derive(Clone, Debug)]
struct TriIndex {
    triangles: Vec<[usize; 3]>,
    origin: [f64; 2],
    cell: [f64; 2],
    n: usize,
    cells: Vec<Vec<usize>>,
}

impl TriIndex {
    fn build(vertices: &[[f64; 3]], faces: Option<&[[usize; 3]]>) -> Self {
        let mut triangles = match faces {
            Some(f) => f.to_vec(),
            None => triangulate_plan(vertices),
        };
        // Keep triangles with valid indices and a non-zero plan area.
        triangles.retain(|t| {
            if t.iter()
                .any(|&i| i >= vertices.len() || vertices[i].iter().any(|v| !v.is_finite()))
            {
                return false;
            }
            let [a, b, c] = t.map(|i| vertices[i]);
            ((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])).abs() > 1e-12
        });
        let mut lo = [f64::INFINITY; 2];
        let mut hi = [f64::NEG_INFINITY; 2];
        for t in &triangles {
            for &i in t {
                for d in 0..2 {
                    lo[d] = lo[d].min(vertices[i][d]);
                    hi[d] = hi[d].max(vertices[i][d]);
                }
            }
        }
        let n = ((triangles.len() as f64).sqrt().ceil() as usize).clamp(1, 256);
        let cell = [0, 1].map(|d| ((hi[d] - lo[d]) / n as f64).max(1e-9));
        let mut index = Self {
            triangles,
            origin: lo,
            cell,
            n,
            cells: vec![Vec::new(); n * n],
        };
        for k in 0..index.triangles.len() {
            let pts = index.triangles[k].map(|i| vertices[i]);
            let span = |d: usize| {
                let lo = pts.iter().map(|p| p[d]).fold(f64::INFINITY, f64::min);
                let hi = pts.iter().map(|p| p[d]).fold(f64::NEG_INFINITY, f64::max);
                (index.bucket(lo - 1e-9, d), index.bucket(hi + 1e-9, d))
            };
            let ((i0, i1), (j0, j1)) = (span(0), span(1));
            for i in i0..=i1 {
                for j in j0..=j1 {
                    index.cells[i * n + j].push(k);
                }
            }
        }
        index
    }

    fn bucket(&self, v: f64, d: usize) -> usize {
        (((v - self.origin[d]) / self.cell[d]).max(0.0) as usize).min(self.n - 1)
    }

    fn candidates(&self, x: f64, y: f64) -> &[usize] {
        let inside = |v: f64, d: usize| {
            v >= self.origin[d] - 1e-9 && v <= self.origin[d] + self.cell[d] * self.n as f64 + 1e-9
        };
        if self.triangles.is_empty() || !inside(x, 0) || !inside(y, 1) {
            return &[];
        }
        &self.cells[self.bucket(x, 0) * self.n + self.bucket(y, 1)]
    }
}

/// Delaunay triangulation in plan; coincident positions keep the lowest point.
fn triangulate_plan(vertices: &[[f64; 3]]) -> Vec<[usize; 3]> {
    let mut unique: HashMap<(i64, i64), usize> = HashMap::new();
    let mut ids: Vec<usize> = Vec::new();
    for (i, v) in vertices.iter().enumerate() {
        if v.iter().any(|c| !c.is_finite()) {
            continue;
        }
        let key = ((v[0] * 1e6).round() as i64, (v[1] * 1e6).round() as i64);
        match unique.get(&key) {
            Some(&slot) if vertices[ids[slot]][2] > v[2] => ids[slot] = i,
            Some(_) => {}
            None => {
                unique.insert(key, ids.len());
                ids.push(i);
            }
        }
    }
    let points: Vec<delaunator::Point> = ids
        .iter()
        .map(|&i| delaunator::Point {
            x: vertices[i][0],
            y: vertices[i][1],
        })
        .collect();
    delaunator::triangulate(&points)
        .triangles
        .chunks_exact(3)
        .map(|t| [ids[t[0]], ids[t[1]], ids[t[2]]])
        .collect()
}

/// Deserializable/dispatchable slip surface.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SlipSurface {
    Ellipsoid(EllipsoidSurface),
    CompositeEllipsoidPlane {
        ellipsoid: EllipsoidSurface,
        #[serde(default)]
        plane_x0: f64,
        #[serde(default)]
        plane_y0: f64,
        #[serde(default)]
        plane_z0: f64,
        #[serde(default)]
        dip_deg: f64,
        #[serde(default = "default_azimuth")]
        dip_dir_deg: f64,
    },
    WeakLayerClipped {
        base: Box<SlipSurface>,
        #[serde(default)]
        layers: Vec<WeakLayer>,
        #[serde(default)]
        thicknesses: Vec<f64>,
    },
    SplinePatch {
        base: EllipsoidSurface,
        control_dz: Vec<Vec<f64>>,
    },
    MultiPlaneWedge {
        planes: Vec<WedgePlane3D>,
        #[serde(default = "default_wedge_bounds")]
        bounds: [f64; 4],
    },
    Mesh(MeshSurface),
}

fn default_true() -> bool {
    true
}
fn default_wedge_bounds() -> [f64; 4] {
    [-1.0e4, 1.0e4, -1.0e4, 1.0e4]
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WeakLayer {
    pub material: String,
    pub horizon: HorizonSurface,
}

impl SlipSurface {
    pub fn sphere(xc: f64, yc: f64, zc: f64, radius: f64) -> Self {
        SlipSurface::Ellipsoid(EllipsoidSurface::new(
            xc, yc, zc, radius, radius, radius, 180.0,
        ))
    }
    pub fn cylinder(xc: f64, zc: f64, radius: f64, y_center: f64, azimuth_deg: f64) -> Self {
        SlipSurface::Ellipsoid(EllipsoidSurface::new(
            xc,
            y_center,
            zc,
            radius,
            1.0e9,
            radius,
            azimuth_deg,
        ))
    }

    pub fn z_at(&self, x: f64, y: f64) -> f64 {
        match self {
            SlipSurface::Ellipsoid(e) => e.z_at(x, y),
            SlipSurface::CompositeEllipsoidPlane {
                ellipsoid,
                plane_x0,
                plane_y0,
                plane_z0,
                dip_deg,
                dip_dir_deg,
            } => {
                let ze = ellipsoid.z_at(x, y);
                if !ze.is_finite() {
                    return f64::NAN;
                }
                let az = dip_dir_deg.to_radians();
                let slope = dip_deg.to_radians().tan();
                let gx = -slope * az.cos();
                let gy = -slope * az.sin();
                let zp = plane_z0 + gx * (x - plane_x0) + gy * (y - plane_y0);
                ze.max(zp)
            }
            SlipSurface::WeakLayerClipped { base, layers, .. } => {
                let zb = base.z_at(x, y);
                if !zb.is_finite() {
                    return f64::NAN;
                }
                let mut z = zb;
                for wl in layers {
                    let zl = wl.horizon.z_at(x, y);
                    if zl.is_finite() {
                        z = z.max(zl);
                    }
                }
                z
            }
            SlipSurface::SplinePatch { base, control_dz } => {
                let zb = base.z_at(x, y);
                if !zb.is_finite() || control_dz.len() < 2 || control_dz[0].len() < 2 {
                    return zb;
                }
                let (u, v, _, _) = base.local_uv(x, y);
                let un = u / base.rx;
                let vn = v / base.ry;
                let rho2 = un * un + vn * vn;
                if rho2 >= 1.0 {
                    return zb;
                }
                zb + (1.0 - rho2) * bilinear(control_dz, un, vn)
            }
            SlipSurface::MultiPlaneWedge { planes, bounds } => {
                if x < bounds[0] || x > bounds[1] || y < bounds[2] || y > bounds[3] {
                    return f64::NAN;
                }
                planes
                    .iter()
                    .map(|p| p.z_at(x, y))
                    .fold(f64::NEG_INFINITY, f64::max)
            }
            SlipSurface::Mesh(mesh) => mesh.sample(x, y).map_or(f64::NAN, |s| s.0),
        }
    }

    pub fn z_many(&self, xs: &[f64], ys: &[f64]) -> Vec<f64> {
        xs.iter().zip(ys).map(|(&x, &y)| self.z_at(x, y)).collect()
    }

    pub fn gradients_at(&self, x: f64, y: f64) -> (f64, f64) {
        match self {
            SlipSurface::Ellipsoid(e) => e.gradients_at(x, y),
            SlipSurface::CompositeEllipsoidPlane {
                ellipsoid,
                plane_x0,
                plane_y0,
                plane_z0,
                dip_deg,
                dip_dir_deg,
            } => {
                let ze = ellipsoid.z_at(x, y);
                let (edx, edy) = ellipsoid.gradients_at(x, y);
                let az = dip_dir_deg.to_radians();
                let slope = dip_deg.to_radians().tan();
                let gx = -slope * az.cos();
                let gy = -slope * az.sin();
                let zp = plane_z0 + gx * (x - plane_x0) + gy * (y - plane_y0);
                if ze.is_finite() && zp > ze {
                    (gx, gy)
                } else {
                    (edx, edy)
                }
            }
            SlipSurface::MultiPlaneWedge { planes, bounds } => {
                if x < bounds[0] || x > bounds[1] || y < bounds[2] || y > bounds[3] {
                    return (f64::NAN, f64::NAN);
                }
                let mut best = f64::NEG_INFINITY;
                let mut g = (f64::NAN, f64::NAN);
                for p in planes {
                    let z = p.z_at(x, y);
                    if z > best {
                        best = z;
                        g = p.slope_xy();
                    }
                }
                g
            }
            SlipSurface::Mesh(mesh) => mesh
                .sample(x, y)
                .map_or((f64::NAN, f64::NAN), |s| (s.1, s.2)),
            _ => {
                let eps = 1e-5;
                let zxp = self.z_at(x + eps, y);
                let zxm = self.z_at(x - eps, y);
                let zyp = self.z_at(x, y + eps);
                let zym = self.z_at(x, y - eps);
                ((zxp - zxm) / (2.0 * eps), (zyp - zym) / (2.0 * eps))
            }
        }
    }

    pub fn footprint_bounds(&self) -> (f64, f64, f64, f64) {
        match self {
            SlipSurface::Ellipsoid(e) => e.footprint_bounds(),
            SlipSurface::CompositeEllipsoidPlane { ellipsoid, .. } => ellipsoid.footprint_bounds(),
            SlipSurface::WeakLayerClipped { base, .. } => base.footprint_bounds(),
            SlipSurface::SplinePatch { base, .. } => base.footprint_bounds(),
            SlipSurface::MultiPlaneWedge { bounds, .. } => {
                (bounds[0], bounds[1], bounds[2], bounds[3])
            }
            SlipSurface::Mesh(mesh) => {
                let (mut x0, mut x1, mut y0, mut y1) = (
                    f64::INFINITY,
                    f64::NEG_INFINITY,
                    f64::INFINITY,
                    f64::NEG_INFINITY,
                );
                for v in &mesh.vertices {
                    x0 = x0.min(v[0]);
                    x1 = x1.max(v[0]);
                    y0 = y0.min(v[1]);
                    y1 = y1.max(v[1]);
                }
                (x0, x1, y0, y1)
            }
        }
    }

    pub fn rotation_center_sz(&self, azimuth_deg: f64) -> Option<(f64, f64)> {
        match self {
            SlipSurface::Ellipsoid(e) => Some(e.rotation_center_sz(azimuth_deg)),
            SlipSurface::CompositeEllipsoidPlane { ellipsoid, .. } => {
                Some(ellipsoid.rotation_center_sz(azimuth_deg))
            }
            SlipSurface::WeakLayerClipped { base, .. } => base.rotation_center_sz(azimuth_deg),
            SlipSurface::SplinePatch { base, .. } => Some(base.rotation_center_sz(azimuth_deg)),
            _ => None,
        }
    }

    /// Index of the weak layer the surface follows, or None.
    pub fn strength_layer(&self, x: f64, y: f64) -> Option<usize> {
        if let SlipSurface::WeakLayerClipped {
            base,
            layers,
            thicknesses,
        } = self
        {
            let zb = base.z_at(x, y);
            if !zb.is_finite() {
                return None;
            }
            let mut z_top = f64::NEG_INFINITY;
            let mut idx: Option<usize> = None;
            for (k, wl) in layers.iter().enumerate() {
                let zl = wl.horizon.z_at(x, y);
                if zl.is_finite() && zl > z_top {
                    z_top = zl;
                    idx = Some(k);
                }
            }
            if z_top > zb {
                return idx;
            }
            let z_slip = self.z_at(x, y);
            for (k, wl) in layers.iter().enumerate() {
                let thick = thicknesses.get(k).copied().unwrap_or(0.0);
                if thick <= 0.0 {
                    continue;
                }
                let zl = wl.horizon.z_at(x, y);
                if zl.is_finite() && z_slip >= zl && z_slip <= zl + thick {
                    return Some(k);
                }
            }
            return None;
        }
        None
    }

    pub fn sample_base(&self, x: f64, y: f64, z_top: f64, z_min: f64) -> BaseSample {
        let z = self.z_at(x, y);
        let (dz_dx, dz_dy) = self.gradients_at(x, y);
        if !z.is_finite() || !dz_dx.is_finite() || !dz_dy.is_finite() {
            return BaseSample {
                z: f64::NAN,
                dz_dx,
                dz_dy,
                ..Default::default()
            };
        }
        let jac = (1.0 + dz_dx * dz_dx + dz_dy * dz_dy).sqrt();
        let nz = 1.0 / jac;
        if z < z_top - 1e-6 && z >= z_min - 1e-3 && nz > NZ_FLOOR_MIN {
            BaseSample {
                z,
                dz_dx,
                dz_dy,
                normal: [-dz_dx / jac, -dz_dy / jac, nz],
                n_hits: 1,
                jacobian: jac,
            }
        } else {
            BaseSample {
                z: f64::NAN,
                dz_dx,
                dz_dy,
                ..Default::default()
            }
        }
    }

    /// First intersection of segment a -> b with the surface, plus unit normal.
    pub fn intersect_segment(
        &self,
        a: [f64; 3],
        b: [f64; 3],
        n_samples: usize,
    ) -> Option<([f64; 3], [f64; 3])> {
        let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let total = (ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2]).sqrt();
        if total <= 1e-9 {
            return None;
        }
        let n = n_samples.max(8);
        let mut ts = Vec::with_capacity(n);
        let mut pts = Vec::with_capacity(n);
        let mut diffs = Vec::with_capacity(n);
        let z_top = a[2].max(b[2]) + 1.0;
        let z_min = a[2].min(b[2]) - 1.0;
        for k in 0..n {
            let t = k as f64 / (n - 1) as f64;
            let p = [a[0] + t * ab[0], a[1] + t * ab[1], a[2] + t * ab[2]];
            let s = self.sample_base(p[0], p[1], z_top, z_min);
            ts.push(t);
            pts.push(p);
            diffs.push(if s.valid() { p[2] - s.z } else { f64::NAN });
        }
        for k in 0..n - 1 {
            if diffs[k].is_finite()
                && diffs[k + 1].is_finite()
                && diffs[k] >= 0.0
                && diffs[k + 1] < 0.0
            {
                let denom = diffs[k] - diffs[k + 1];
                let frac = if denom.abs() > 1e-12 {
                    diffs[k] / denom
                } else {
                    0.5
                };
                let t_hit = ts[k] + frac * (ts[k + 1] - ts[k]);
                let xyz = [
                    a[0] + t_hit * ab[0],
                    a[1] + t_hit * ab[1],
                    a[2] + t_hit * ab[2],
                ];
                let s = self.sample_base(xyz[0], xyz[1], z_top, z_min);
                let mut nrm = s.normal;
                let len = (nrm[0] * nrm[0] + nrm[1] * nrm[1] + nrm[2] * nrm[2]).sqrt();
                if len < 1e-12 {
                    return None;
                }
                for v in nrm.iter_mut() {
                    *v /= len;
                }
                return Some((xyz, nrm));
            }
        }
        None
    }

    /// Build a surface mesh clipped to the ground (when supplied).
    pub fn to_mesh(
        &self,
        x_bounds: (f64, f64),
        y_bounds: (f64, f64),
        ground_fn: Option<&dyn Fn(f64, f64) -> f64>,
        nx: usize,
        ny: usize,
    ) -> MeshData {
        let (fx0, fx1, fy0, fy1) = self.footprint_bounds();
        let x0 = x_bounds.0.max(fx0);
        let x1 = x_bounds.1.min(fx1);
        let y0 = y_bounds.0.max(fy0);
        let y1 = y_bounds.1.min(fy1);
        if x1 <= x0 || y1 <= y0 {
            return MeshData::default();
        }
        let nx = nx.max(8);
        let ny = ny.max(8);
        let xs: Vec<f64> = (0..nx)
            .map(|i| x0 + (x1 - x0) * i as f64 / (nx - 1) as f64)
            .collect();
        let ys: Vec<f64> = (0..ny)
            .map(|i| y0 + (y1 - y0) * i as f64 / (ny - 1) as f64)
            .collect();
        let mut vertices = Vec::with_capacity(nx * ny);
        let mut valid = vec![false; nx * ny];
        let mut zsum = 0.0;
        let mut zcount = 0usize;
        for (j, &yv) in ys.iter().enumerate() {
            for (i, &xv) in xs.iter().enumerate() {
                let mut z = self.z_at(xv, yv);
                if let Some(g) = ground_fn {
                    let zg = g(xv, yv);
                    if z.is_finite() && z > zg + 1e-6 {
                        z = f64::NAN;
                    }
                }
                if z.is_finite() {
                    valid[j * nx + i] = true;
                    zsum += z;
                    zcount += 1;
                }
                vertices.push([xv, yv, z]);
            }
        }
        if zcount == 0 {
            return MeshData::default();
        }
        let fill = zsum / zcount as f64;
        for (k, v) in vertices.iter_mut().enumerate() {
            if !valid[k] {
                v[2] = fill;
            }
        }
        let mut triangles = Vec::new();
        for j in 0..ny - 1 {
            for i in 0..nx - 1 {
                let i00 = j * nx + i;
                let i10 = j * nx + i + 1;
                let i01 = (j + 1) * nx + i;
                let i11 = (j + 1) * nx + i + 1;
                if valid[i00] && valid[i10] && valid[i01] {
                    triangles.push([i00, i10, i01]);
                }
                if valid[i10] && valid[i11] && valid[i01] {
                    triangles.push([i10, i11, i01]);
                }
            }
        }
        MeshData {
            vertices,
            triangles,
        }
    }
}

fn bilinear(grid: &[Vec<f64>], u: f64, v: f64) -> f64 {
    let nu = grid.len();
    let nv = grid[0].len();
    if nu < 2 || nv < 2 {
        return grid[0][0];
    }
    let fu = ((u + 1.0) * 0.5 * (nu - 1) as f64).clamp(0.0, (nu - 1) as f64);
    let fv = ((v + 1.0) * 0.5 * (nv - 1) as f64).clamp(0.0, (nv - 1) as f64);
    let i = (fu.floor() as usize).min(nu - 2);
    let j = (fv.floor() as usize).min(nv - 2);
    let tx = fu - i as f64;
    let ty = fv - j as f64;
    (1.0 - tx) * (1.0 - ty) * grid[i][j]
        + tx * (1.0 - ty) * grid[i + 1][j]
        + (1.0 - tx) * ty * grid[i][j + 1]
        + tx * ty * grid[i + 1][j + 1]
}

pub fn surface_from_json(v: &serde_json::Value) -> Result<SlipSurface, String> {
    serde_json::from_value(v.clone()).map_err(|e| e.to_string())
}
