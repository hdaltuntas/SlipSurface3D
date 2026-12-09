//! Slope-wide 3D minimum Factor-of-Safety hazard map projected onto the ground.

use crate::geometry::surfaces::SlipSurface;
use crate::geometry::terrain::SlopeModel3D;
use crate::lem::columns::clip_to_weak_layers;

pub const PENALTY_FOS: f64 = 1.0e6;

#[derive(Clone, Debug)]
pub struct SafetyMap3D {
    pub x_coords: Vec<f64>,
    pub y_coords: Vec<f64>,
    pub z_ground: Vec<Vec<f64>>,
    pub min_fos: Vec<Vec<f64>>,
    pub trial_count: Vec<Vec<i32>>,
}

pub fn compute_safety_map_3d(
    model: &SlopeModel3D,
    trials: &[(SlipSurface, f64)],
    critical_surface: Option<&SlipSurface>,
    critical_fos: Option<f64>,
    nx: usize,
    ny: usize,
    min_depth: f64,
) -> SafetyMap3D {
    let nx = nx.max(8);
    let ny = ny.max(8);
    let xs: Vec<f64> = (0..nx)
        .map(|i| model.x_min + (model.x_max - model.x_min) * i as f64 / (nx - 1) as f64)
        .collect();
    let ys: Vec<f64> = (0..ny)
        .map(|i| model.y_min + (model.y_max - model.y_min) * i as f64 / (ny - 1) as f64)
        .collect();
    let mut zg = vec![vec![0.0; ny]; nx];
    for i in 0..nx {
        for j in 0..ny {
            zg[i][j] = model.ground_z(xs[i], ys[j]);
        }
    }
    let mut min_fos = vec![vec![f64::NAN; ny]; nx];
    let mut counts = vec![vec![0i32; ny]; nx];
    let mut all: Vec<(SlipSurface, f64)> = trials
        .iter()
        .filter(|(_, f)| f.is_finite() && *f > 0.0 && *f < PENALTY_FOS)
        .cloned()
        .collect();
    if let (Some(s), Some(f)) = (critical_surface, critical_fos) {
        if f.is_finite() {
            all.push((s.clone(), f));
        }
    }
    if all.is_empty() {
        return SafetyMap3D {
            x_coords: xs,
            y_coords: ys,
            z_ground: zg,
            min_fos,
            trial_count: counts,
        };
    }
    all.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
    for (surf, fos) in all {
        let (fx0, fx1, fy0, fy1) = surf.footprint_bounds();
        let ix0 = xs.partition_point(|&x| x < fx0).saturating_sub(1);
        let ix1 = xs.partition_point(|&x| x <= fx1).min(xs.len());
        let iy0 = ys.partition_point(|&y| y < fy0).saturating_sub(1);
        let iy1 = ys.partition_point(|&y| y <= fy1).min(ys.len());
        if ix1 <= ix0 || iy1 <= iy0 {
            continue;
        }
        let clipped = clip_to_weak_layers(model, &surf);
        for i in ix0..ix1 {
            for j in iy0..iy1 {
                let zb = clipped.sample_base(xs[i], ys[j], zg[i][j], model.z_min).z;
                if zb.is_finite() && zg[i][j] - zb >= min_depth {
                    counts[i][j] += 1;
                    if !min_fos[i][j].is_finite() || fos < min_fos[i][j] {
                        min_fos[i][j] = fos;
                    }
                }
            }
        }
    }
    SafetyMap3D {
        x_coords: xs,
        y_coords: ys,
        z_ground: zg,
        min_fos,
        trial_count: counts,
    }
}
