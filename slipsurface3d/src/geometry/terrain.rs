//! 3D terrain, stratigraphy, borehole interpolation, and 2D profile extrusion.
//!
//! World coordinates: X = primary section axis, Y = transverse axis,
//! Z = elevation (positive upward).

use serde::{Deserialize, Serialize};

/// A single-valued elevation surface `z = f(x, y)`.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum HorizonSurface {
    Extruded {
        #[serde(default = "default_horizon_name")]
        name: String,
        profile: Vec<[f64; 2]>,
    },
    Lofted {
        #[serde(default = "default_horizon_name")]
        name: String,
        y_sections: Vec<f64>,
        section_profiles: Vec<Vec<[f64; 2]>>,
    },
    Grid {
        #[serde(default = "default_horizon_name")]
        name: String,
        x_coords: Vec<f64>,
        y_coords: Vec<f64>,
        z_grid: Vec<Vec<f64>>,
    },
    Scattered {
        #[serde(default = "default_horizon_name")]
        name: String,
        points: Vec<[f64; 3]>,
    },
}

fn default_horizon_name() -> String {
    "Horizon".to_string()
}

#[inline]
fn interp_linear(x: f64, xs: &[f64], ys: &[f64]) -> f64 {
    if xs.is_empty() {
        return f64::NAN;
    }
    if xs.len() == 1 {
        return ys[0];
    }
    if x <= xs[0] {
        return ys[0];
    }
    if x >= xs[xs.len() - 1] {
        return ys[ys.len() - 1];
    }
    let mut lo = 0usize;
    let mut hi = xs.len() - 1;
    while hi - lo > 1 {
        let mid = (lo + hi) / 2;
        if xs[mid] <= x {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let t = (x - xs[lo]) / (xs[hi] - xs[lo]);
    ys[lo] + t * (ys[hi] - ys[lo])
}

impl HorizonSurface {
    pub fn name(&self) -> &str {
        match self {
            HorizonSurface::Extruded { name, .. }
            | HorizonSurface::Lofted { name, .. }
            | HorizonSurface::Grid { name, .. }
            | HorizonSurface::Scattered { name, .. } => name,
        }
    }

    pub fn from_extruded(profile: Vec<[f64; 2]>, name: impl Into<String>) -> Self {
        let mut profile = profile;
        profile.sort_by(|a, b| a[0].partial_cmp(&b[0]).unwrap_or(std::cmp::Ordering::Equal));
        HorizonSurface::Extruded {
            name: name.into(),
            profile,
        }
    }

    pub fn from_lofted(
        y_sections: Vec<f64>,
        mut profiles: Vec<Vec<[f64; 2]>>,
        name: impl Into<String>,
    ) -> Self {
        for p in profiles.iter_mut() {
            p.sort_by(|a, b| a[0].partial_cmp(&b[0]).unwrap_or(std::cmp::Ordering::Equal));
        }
        HorizonSurface::Lofted {
            name: name.into(),
            y_sections,
            section_profiles: profiles,
        }
    }

    pub fn from_grid(
        x_coords: Vec<f64>,
        y_coords: Vec<f64>,
        z_grid: Vec<Vec<f64>>,
        name: impl Into<String>,
    ) -> Self {
        HorizonSurface::Grid {
            name: name.into(),
            x_coords,
            y_coords,
            z_grid,
        }
    }

    pub fn from_scattered(points: Vec<[f64; 3]>, name: impl Into<String>) -> Self {
        HorizonSurface::Scattered {
            name: name.into(),
            points,
        }
    }

    pub fn from_plane(
        x_bounds: (f64, f64),
        y_bounds: (f64, f64),
        z0: f64,
        dip_deg: f64,
        dip_dir_deg: f64,
        name: impl Into<String>,
    ) -> Self {
        let xm = 0.5 * (x_bounds.0 + x_bounds.1);
        let ym = 0.5 * (y_bounds.0 + y_bounds.1);
        let xs: Vec<f64> = (0..5)
            .map(|i| x_bounds.0 + (x_bounds.1 - x_bounds.0) * i as f64 / 4.0)
            .collect();
        let ys: Vec<f64> = (0..5)
            .map(|i| y_bounds.0 + (y_bounds.1 - y_bounds.0) * i as f64 / 4.0)
            .collect();
        let az = dip_dir_deg.to_radians();
        let slope = dip_deg.to_radians().tan();
        let mut z = Vec::with_capacity(xs.len());
        for &xv in &xs {
            let mut row = Vec::with_capacity(ys.len());
            for &yv in &ys {
                row.push(z0 - slope * ((xv - xm) * az.cos() + (yv - ym) * az.sin()));
            }
            z.push(row);
        }
        HorizonSurface::from_grid(xs, ys, z, name)
    }

    /// Evaluate z(x, y). Outside a surface footprint returns NaN.
    pub fn z_at(&self, x: f64, y: f64) -> f64 {
        match self {
            HorizonSurface::Extruded { profile, .. } => {
                if profile.is_empty() {
                    return f64::NAN;
                }
                let xs: Vec<f64> = profile.iter().map(|p| p[0]).collect();
                let ys: Vec<f64> = profile.iter().map(|p| p[1]).collect();
                interp_linear(x, &xs, &ys)
            }
            HorizonSurface::Lofted {
                y_sections,
                section_profiles,
                ..
            } => {
                if y_sections.is_empty() || section_profiles.is_empty() {
                    return f64::NAN;
                }
                let yc = y.clamp(y_sections[0], *y_sections.last().unwrap());
                let mut idx = 0usize;
                while idx + 1 < y_sections.len() && y_sections[idx + 1] <= yc {
                    idx += 1;
                }
                let idx1 = (idx + 1).min(y_sections.len() - 1);
                let vals: Vec<f64> = section_profiles
                    .iter()
                    .map(|p| {
                        let xs: Vec<f64> = p.iter().map(|q| q[0]).collect();
                        let ys: Vec<f64> = p.iter().map(|q| q[1]).collect();
                        interp_linear(x, &xs, &ys)
                    })
                    .collect();
                if idx == idx1 {
                    return vals[idx];
                }
                let y0 = y_sections[idx];
                let y1 = y_sections[idx1];
                let w = if y1 > y0 { (yc - y0) / (y1 - y0) } else { 0.0 };
                (1.0 - w) * vals[idx] + w * vals[idx1]
            }
            HorizonSurface::Grid {
                x_coords,
                y_coords,
                z_grid,
                ..
            } => {
                if x_coords.len() < 2 || y_coords.len() < 2 {
                    return f64::NAN;
                }
                let xc = x.clamp(x_coords[0], *x_coords.last().unwrap());
                let yc = y.clamp(y_coords[0], *y_coords.last().unwrap());
                let mut i = 0usize;
                while i + 1 < x_coords.len() && x_coords[i + 1] <= xc {
                    i += 1;
                }
                let i1 = (i + 1).min(x_coords.len() - 1);
                let mut j = 0usize;
                while j + 1 < y_coords.len() && y_coords[j + 1] <= yc {
                    j += 1;
                }
                let j1 = (j + 1).min(y_coords.len() - 1);
                let tx = if i1 > i {
                    (xc - x_coords[i]) / (x_coords[i1] - x_coords[i])
                } else {
                    0.0
                };
                let ty = if j1 > j {
                    (yc - y_coords[j]) / (y_coords[j1] - y_coords[j])
                } else {
                    0.0
                };
                let z00 = z_grid[i][j];
                let z10 = z_grid[i1][j];
                let z01 = z_grid[i][j1];
                let z11 = z_grid[i1][j1];
                (1.0 - tx) * (1.0 - ty) * z00
                    + tx * (1.0 - ty) * z10
                    + (1.0 - tx) * ty * z01
                    + tx * ty * z11
            }
            HorizonSurface::Scattered { points, .. } => {
                if points.is_empty() {
                    return f64::NAN;
                }
                if points.len() == 1 {
                    return points[0][2];
                }
                // Inverse-distance weighting (exact at sample points).
                let mut num = 0.0;
                let mut den = 0.0;
                for p in points {
                    let dx = x - p[0];
                    let dy = y - p[1];
                    let d2 = dx * dx + dy * dy;
                    if d2 < 1e-14 {
                        return p[2];
                    }
                    let w = 1.0 / d2;
                    num += w * p[2];
                    den += w;
                }
                if den > 0.0 {
                    num / den
                } else {
                    f64::NAN
                }
            }
        }
    }

    pub fn z_many(&self, xs: &[f64], ys: &[f64]) -> Vec<f64> {
        xs.iter().zip(ys).map(|(&x, &y)| self.z_at(x, y)).collect()
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BoreholeLayer {
    pub material: String,
    pub z_top: f64,
    pub z_bottom: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BoreholeLog {
    #[serde(default = "default_bh_name")]
    pub name: String,
    pub x: f64,
    pub y: f64,
    pub collar_z: f64,
    #[serde(default)]
    pub layers: Vec<BoreholeLayer>,
    #[serde(default)]
    pub water_z: Option<f64>,
}

fn default_bh_name() -> String {
    "BH-1".to_string()
}

/// Materials from top to bottom, consistent with the order seen in every log.
/// Contradicting logs (repeated layers) fall back to order of first appearance.
fn stratigraphic_order(boreholes: &[BoreholeLog]) -> Vec<String> {
    let mut remaining: Vec<&str> = Vec::new();
    let mut above: Vec<(&str, &str)> = Vec::new();
    for bh in boreholes {
        let mut layers: Vec<&BoreholeLayer> = bh.layers.iter().collect();
        layers.sort_by(|a, b| b.z_top.total_cmp(&a.z_top));
        for lay in &layers {
            if !remaining.contains(&lay.material.as_str()) {
                remaining.push(&lay.material);
            }
        }
        above.extend(
            layers
                .windows(2)
                .filter(|w| w[0].material != w[1].material)
                .map(|w| (w[0].material.as_str(), w[1].material.as_str())),
        );
    }
    let mut ordered = Vec::new();
    while !remaining.is_empty() {
        let next = remaining
            .iter()
            .position(|m| {
                !above
                    .iter()
                    .any(|(a, b)| b == m && a != m && remaining.contains(a))
            })
            .unwrap_or(0);
        ordered.push(remaining.remove(next).to_string());
    }
    ordered
}

/// Interpolate ground, internal horizons, water table, and z_min from boreholes.
pub fn horizons_from_boreholes(
    boreholes: &[BoreholeLog],
) -> (
    HorizonSurface,
    Vec<(String, HorizonSurface)>,
    Option<HorizonSurface>,
    f64,
) {
    if boreholes.is_empty() {
        panic!("At least one borehole is required to interpolate horizons.");
    }
    let collar_pts: Vec<[f64; 3]> = boreholes.iter().map(|b| [b.x, b.y, b.collar_z]).collect();
    let ground = HorizonSurface::from_scattered(collar_pts.clone(), "Ground Surface");

    let ordered = stratigraphic_order(boreholes);
    let mut z_min = collar_pts
        .iter()
        .map(|p| p[2])
        .fold(f64::INFINITY, f64::min)
        - 10.0;

    let mut layer_horizons: Vec<(String, HorizonSurface)> = Vec::new();
    for (idx, mat) in ordered.iter().enumerate() {
        if idx == 0 {
            layer_horizons.push((mat.clone(), ground.clone()));
            for bh in boreholes {
                for lay in &bh.layers {
                    z_min = z_min.min(lay.z_bottom);
                }
            }
            continue;
        }
        let mut pts: Vec<[f64; 3]> = Vec::new();
        for bh in boreholes {
            for lay in &bh.layers {
                z_min = z_min.min(lay.z_bottom);
            }
            let logged = bh.layers.iter().find(|l| &l.material == mat);
            // A layer missing above deeper ones pinches out: it has zero
            // thickness on top of the next material below.
            let z_top = logged.map(|l| l.z_top).or_else(|| {
                bh.layers
                    .iter()
                    .filter(|l| ordered[idx + 1..].contains(&l.material))
                    .map(|l| l.z_top)
                    .reduce(f64::max)
            });
            if let Some(z) = z_top {
                pts.push([bh.x, bh.y, z]);
            }
        }
        if !pts.is_empty() {
            layer_horizons.push((
                mat.clone(),
                HorizonSurface::from_scattered(pts, format!("Top of {mat}")),
            ));
        }
    }

    let wt_pts: Vec<[f64; 3]> = boreholes
        .iter()
        .filter_map(|bh| bh.water_z.map(|w| [bh.x, bh.y, w]))
        .collect();
    let water = if wt_pts.is_empty() {
        None
    } else {
        Some(HorizonSurface::from_scattered(wt_pts, "Water Table"))
    };
    (ground, layer_horizons, water, z_min)
}

/// Closed 2D (X, Z) polygon extruded along Y.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ExtrudedProfileRegion {
    pub material: String,
    pub exterior: Vec<[f64; 2]>,
    #[serde(default)]
    pub holes: Vec<Vec<[f64; 2]>>,
}

impl ExtrudedProfileRegion {
    pub fn contains_xy(&self, x: f64, z: f64) -> bool {
        if !point_in_polygon(x, z, &self.exterior) {
            return false;
        }
        !self.holes.iter().any(|h| point_in_polygon(x, z, h))
    }

    pub fn to_dict(&self) -> serde_json::Value {
        serde_json::to_value(self).unwrap_or(serde_json::Value::Null)
    }
}

pub fn point_in_polygon(x: f64, y: f64, poly: &[[f64; 2]]) -> bool {
    if poly.len() < 3 {
        return false;
    }
    let mut inside = false;
    let mut j = poly.len() - 1;
    for i in 0..poly.len() {
        let (xi, yi) = (poly[i][0], poly[i][1]);
        let (xj, yj) = (poly[j][0], poly[j][1]);
        if ((yi > y) != (yj > y)) && (x < (xj - xi) * (y - yi) / (yj - yi) + xi) {
            inside = !inside;
        }
        j = i;
    }
    inside
}

/// Upper envelope z(x) of an (x, z) polygon as an x-increasing polyline.
pub fn upper_profile_xz(poly: &[[f64; 2]], n_x: usize) -> Vec<[f64; 2]> {
    if poly.is_empty() {
        return Vec::new();
    }
    let x0 = poly.iter().map(|p| p[0]).fold(f64::INFINITY, f64::min);
    let x1 = poly.iter().map(|p| p[0]).fold(f64::NEG_INFINITY, f64::max);
    let mut xs: Vec<f64> = poly.iter().map(|p| p[0]).collect();
    for i in 0..n_x.max(2) {
        xs.push(x0 + (x1 - x0) * i as f64 / (n_x.max(2) - 1) as f64);
    }
    xs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    xs.dedup_by(|a, b| (*a - *b).abs() < 1e-10);
    let mut out = Vec::new();
    for x in xs {
        let mut best = f64::NEG_INFINITY;
        for i in 0..poly.len() {
            let j = (i + 1) % poly.len();
            let (xa, za) = (poly[i][0], poly[i][1]);
            let (xb, zb) = (poly[j][0], poly[j][1]);
            if (xa - x).abs() < 1e-12 {
                best = best.max(za);
            } else if (xb - x).abs() < 1e-12 {
                best = best.max(zb);
            } else if (xa < x && x < xb) || (xb < x && x < xa) {
                let t = (x - xa) / (xb - xa);
                best = best.max(za + t * (zb - za));
            }
        }
        if best.is_finite() {
            out.push([x, best]);
        }
    }
    out
}

/// Build (ground profile, regions, z_min) from a 2D boundary and layered material boundaries.
///
/// The import is deliberately conservative: material boundaries are treated as layered
/// horizons across the domain, which reproduces the common layered `.slp.json` models.
pub fn build_2d_profile_regions(
    external: &[[f64; 2]],
    material_boundaries: &[Vec<[f64; 2]>],
    assignments: &[(f64, f64, String)],
    default_material: &str,
) -> (Vec<[f64; 2]>, Vec<ExtrudedProfileRegion>, f64) {
    assert!(
        external.len() >= 3,
        "external boundary needs at least 3 vertices"
    );
    let ground = upper_profile_xz(external, 81);
    let x0 = ground.first().map(|p| p[0]).unwrap_or(0.0);
    let x1 = ground.last().map(|p| p[0]).unwrap_or(1.0);
    let z_min = external.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min);

    let mut curves: Vec<Vec<[f64; 2]>> = material_boundaries.to_vec();
    curves.sort_by(|a, b| {
        let ma = a.iter().map(|p| p[1]).sum::<f64>() / a.len().max(1) as f64;
        let mb = b.iter().map(|p| p[1]).sum::<f64>() / b.len().max(1) as f64;
        mb.partial_cmp(&ma).unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut tops: Vec<Vec<[f64; 2]>> = vec![ground.clone()];
    tops.extend(curves.clone());

    let mut regions: Vec<ExtrudedProfileRegion> = Vec::new();
    let bottom_curve = vec![[x0, z_min], [x1, z_min]];
    for i in 0..tops.len() {
        let top = &tops[i];
        let bottom = if i + 1 < tops.len() {
            &tops[i + 1]
        } else {
            &bottom_curve
        };
        // Sample both curves on the same x positions.
        let top_xs: Vec<f64> = top.iter().map(|p| p[0]).collect();
        let top_zs: Vec<f64> = top.iter().map(|p| p[1]).collect();
        let bot_xs: Vec<f64> = bottom.iter().map(|p| p[0]).collect();
        let bot_zs: Vec<f64> = bottom.iter().map(|p| p[1]).collect();
        let mut xs: Vec<f64> = top_xs.iter().chain(bot_xs.iter()).copied().collect();
        xs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        xs.dedup_by(|a, b| (*a - *b).abs() < 1e-10);
        xs.retain(|&x| x >= x0 - 1e-9 && x <= x1 + 1e-9);
        if xs.len() < 2 {
            continue;
        }
        let mut poly: Vec<[f64; 2]> = Vec::new();
        for &x in &xs {
            poly.push([x, interp_linear(x, &top_xs, &top_zs)]);
        }
        for &x in xs.iter().rev() {
            poly.push([x, interp_linear(x, &bot_xs, &bot_zs)]);
        }
        let mut mat = default_material.to_string();
        for (ax, az, m) in assignments {
            if point_in_polygon(*ax, *az, &poly) {
                mat = m.clone();
            }
        }
        if poly.len() >= 3 {
            regions.push(ExtrudedProfileRegion {
                material: mat,
                exterior: poly,
                holes: Vec::new(),
            });
        }
    }
    if regions.is_empty() {
        regions.push(ExtrudedProfileRegion {
            material: default_material.to_string(),
            exterior: external.to_vec(),
            holes: Vec::new(),
        });
    }
    (ground, regions, z_min)
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WeakLayer3D {
    #[serde(default = "default_weak_name")]
    pub name: String,
    pub material: String,
    pub horizon: HorizonSurface,
    #[serde(default)]
    pub thickness: f64,
}

fn default_weak_name() -> String {
    "Weak Layer".to_string()
}

/// Three-dimensional slope geometry and stratigraphy.
#[derive(Clone, Debug)]
pub struct SlopeModel3D {
    pub x_min: f64,
    pub x_max: f64,
    pub y_min: f64,
    pub y_max: f64,
    pub z_min: f64,
    pub ground: HorizonSurface,
    pub layers: Vec<(String, HorizonSurface)>,
    pub profile_regions: Vec<ExtrudedProfileRegion>,
    pub water_table: Option<HorizonSurface>,
    pub name: String,
    pub weak_layers: Vec<WeakLayer3D>,
    pub piezo_surfaces: Vec<(String, HorizonSurface)>,
    pub fill_layers: Vec<(String, HorizonSurface)>,
}

impl SlopeModel3D {
    pub fn span_x(&self) -> f64 {
        self.x_max - self.x_min
    }
    pub fn span_y(&self) -> f64 {
        self.y_max - self.y_min
    }
    pub fn x_bounds(&self) -> (f64, f64) {
        (self.x_min, self.x_max)
    }
    pub fn y_bounds(&self) -> (f64, f64) {
        (self.y_min, self.y_max)
    }
    pub fn ground_z(&self, x: f64, y: f64) -> f64 {
        self.ground.z_at(x, y)
    }
    pub fn water_z(&self, x: f64, y: f64) -> Option<f64> {
        self.water_table.as_ref().map(|w| w.z_at(x, y))
    }
    pub fn piezo(&self, name: &str) -> Option<&HorizonSurface> {
        self.piezo_surfaces
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, h)| h)
    }

    /// Material index for a list of 3D sample points.
    pub fn material_indices_at(
        &self,
        x: &[f64],
        y: &[f64],
        z: &[f64],
        material_names: &[String],
    ) -> Vec<usize> {
        let idx_of = |name: &str| material_names.iter().position(|n| n == name).unwrap_or(0);
        let mut out = vec![0usize; x.len()];
        if !self.profile_regions.is_empty() {
            for reg in &self.profile_regions {
                let idx = idx_of(&reg.material);
                for i in 0..x.len() {
                    if reg.contains_xy(x[i], z[i]) {
                        out[i] = idx;
                    }
                }
            }
        } else if let Some((first, _)) = self.layers.first() {
            out.fill(idx_of(first));
            for (mat, horizon) in self.layers.iter().skip(1) {
                let idx = idx_of(mat);
                for i in 0..x.len() {
                    if z[i] <= horizon.z_at(x[i], y[i]) + 1e-9 {
                        out[i] = idx;
                    }
                }
            }
        }
        // Everything above the ground that preceded a fill belongs to that fill.
        for (mat, base) in &self.fill_layers {
            let idx = idx_of(mat);
            for i in 0..x.len() {
                if z[i] > base.z_at(x[i], y[i]) + 1e-9 {
                    out[i] = idx;
                }
            }
        }
        out
    }

    /// Material indices with `z_samples` shape (n_cols, n_sub), evaluated column-wise.
    pub fn material_indices_columns(
        &self,
        x_col: &[f64],
        y_col: &[f64],
        z_samples: &[Vec<f64>],
        material_names: &[String],
    ) -> Vec<Vec<usize>> {
        let n_cols = z_samples.len();
        if !self.profile_regions.is_empty() || self.layers.is_empty() {
            let mut out = vec![vec![0usize; 0]; n_cols];
            for i in 0..n_cols {
                let n_sub = z_samples[i].len();
                let xs = vec![x_col[i]; n_sub];
                let ys = vec![y_col[i]; n_sub];
                out[i] = self.material_indices_at(&xs, &ys, &z_samples[i], material_names);
            }
            return out;
        }
        let idx_of = |name: &str| material_names.iter().position(|n| n == name).unwrap_or(0);
        let mut out = vec![vec![0usize; 0]; n_cols];
        for i in 0..n_cols {
            let n_sub = z_samples[i].len();
            let mut row = vec![idx_of(&self.layers[0].0); n_sub];
            for (mat, horizon) in self.layers.iter().skip(1) {
                let idx = idx_of(mat);
                let z_top = horizon.z_at(x_col[i], y_col[i]);
                for k in 0..n_sub {
                    if z_samples[i][k] <= z_top + 1e-9 {
                        row[k] = idx;
                    }
                }
            }
            for (mat, base) in &self.fill_layers {
                let idx = idx_of(mat);
                let z_base = base.z_at(x_col[i], y_col[i]);
                for k in 0..n_sub {
                    if z_samples[i][k] > z_base + 1e-9 {
                        row[k] = idx;
                    }
                }
            }
            out[i] = row;
        }
        out
    }

    /// Return a copy with scattered horizons pre-baked onto a regular grid.
    pub fn bake_horizon_grids(&self, nx: usize, ny: usize) -> SlopeModel3D {
        let has_scattered = matches!(self.ground, HorizonSurface::Scattered { .. })
            || self
                .layers
                .iter()
                .any(|(_, h)| matches!(h, HorizonSurface::Scattered { .. }))
            || self
                .water_table
                .as_ref()
                .map(|h| matches!(h, HorizonSurface::Scattered { .. }))
                .unwrap_or(false)
            || self
                .weak_layers
                .iter()
                .any(|w| matches!(w.horizon, HorizonSurface::Scattered { .. }));
        if !has_scattered {
            return self.clone();
        }
        let xs: Vec<f64> = (0..nx.max(8))
            .map(|i| self.x_min + (self.x_max - self.x_min) * i as f64 / (nx.max(8) - 1) as f64)
            .collect();
        let ys: Vec<f64> = (0..ny.max(8))
            .map(|i| self.y_min + (self.y_max - self.y_min) * i as f64 / (ny.max(8) - 1) as f64)
            .collect();
        let bake = |h: &HorizonSurface| -> HorizonSurface {
            if !matches!(h, HorizonSurface::Scattered { .. }) {
                return h.clone();
            }
            let mut z = Vec::with_capacity(xs.len());
            for &xv in &xs {
                let mut row = Vec::with_capacity(ys.len());
                for &yv in &ys {
                    row.push(h.z_at(xv, yv));
                }
                z.push(row);
            }
            HorizonSurface::from_grid(xs.clone(), ys.clone(), z, h.name())
        };
        SlopeModel3D {
            x_min: self.x_min,
            x_max: self.x_max,
            y_min: self.y_min,
            y_max: self.y_max,
            z_min: self.z_min,
            ground: bake(&self.ground),
            layers: self
                .layers
                .iter()
                .map(|(m, h)| {
                    (
                        m.clone(),
                        if std::ptr::eq(h, &self.ground) {
                            bake(&self.ground)
                        } else {
                            bake(h)
                        },
                    )
                })
                .collect(),
            profile_regions: self.profile_regions.clone(),
            water_table: self.water_table.as_ref().map(bake),
            name: self.name.clone(),
            weak_layers: self
                .weak_layers
                .iter()
                .map(|w| WeakLayer3D {
                    name: w.name.clone(),
                    material: w.material.clone(),
                    horizon: bake(&w.horizon),
                    thickness: w.thickness,
                })
                .collect(),
            piezo_surfaces: self
                .piezo_surfaces
                .iter()
                .map(|(n, h)| (n.clone(), bake(h)))
                .collect(),
            fill_layers: self
                .fill_layers
                .iter()
                .map(|(m, h)| (m.clone(), bake(h)))
                .collect(),
        }
    }
}

/// Homogeneous 3D slope extruded along Y.
pub fn simple_3d_slope(
    height: f64,
    ratio_h_to_v: f64,
    toe_x: f64,
    left_bench: f64,
    right_bench: f64,
    depth_below_toe: f64,
    width_y: f64,
    material: &str,
    water_table_profile: Option<Vec<[f64; 2]>>,
    name: &str,
) -> SlopeModel3D {
    assert!(height > 0.0 && ratio_h_to_v > 0.0 && width_y > 0.0);
    let x0 = toe_x - left_bench;
    let crest_x = toe_x + ratio_h_to_v * height;
    let x1 = crest_x + right_bench;
    let profile = vec![[x0, 0.0], [toe_x, 0.0], [crest_x, height], [x1, height]];
    let ground = HorizonSurface::from_extruded(profile, "Ground Surface");
    let wt = water_table_profile.map(|p| HorizonSurface::from_extruded(p, "Water Table"));
    SlopeModel3D {
        x_min: x0,
        x_max: x1,
        y_min: 0.0,
        y_max: width_y,
        z_min: -depth_below_toe,
        ground: ground.clone(),
        layers: vec![(material.to_string(), ground)],
        profile_regions: Vec::new(),
        water_table: wt,
        name: name.to_string(),
        weak_layers: Vec::new(),
        piezo_surfaces: Vec::new(),
        fill_layers: Vec::new(),
    }
}
