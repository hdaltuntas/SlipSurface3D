//! Multi-modal 3D critical slip surface discovery.

use crate::geometry::surfaces::{EllipsoidSurface, SlipSurface};
use crate::geometry::terrain::SlopeModel3D;
use crate::lem::column_grid::ColumnGrid;
use crate::optimizer::numerics::nelder_mead;
use crate::optimizer::safety_map::PENALTY_FOS;

#[derive(Clone, Debug)]
pub struct LocalMinimum3D {
    pub surface: SlipSurface,
    pub fos: f64,
    pub volume: f64,
    pub azimuth_deg: f64,
    pub centroid_xy: (f64, f64),
    pub source_surface: Option<SlipSurface>,
}

pub fn plan_footprint(
    surface: &SlipSurface,
    xx: &[Vec<f64>],
    yy: &[Vec<f64>],
    zg: &[Vec<f64>],
    z_min: f64,
) -> Vec<Vec<bool>> {
    let nx = xx.len();
    let ny = xx[0].len();
    let mut mask = vec![vec![false; ny]; nx];
    for i in 0..nx {
        for j in 0..ny {
            let zb = surface.sample_base(xx[i][j], yy[i][j], zg[i][j], z_min).z;
            mask[i][j] = zb.is_finite() && zg[i][j] - zb > 1e-3;
        }
    }
    mask
}

pub fn footprint_overlap(a: &[Vec<bool>], b: &[Vec<bool>]) -> f64 {
    let ca = a.iter().flatten().filter(|&&v| v).count();
    let cb = b.iter().flatten().filter(|&&v| v).count();
    let smaller = ca.min(cb);
    if smaller == 0 {
        return 0.0;
    }
    let both = a
        .iter()
        .zip(b)
        .map(|(ra, rb)| ra.iter().zip(rb).filter(|(x, y)| **x && **y).count())
        .sum::<usize>();
    both as f64 / smaller as f64
}

pub fn encode_ellipsoid(
    surface: &EllipsoidSurface,
    base_kind: &str,
    optimize_az: bool,
) -> Vec<f64> {
    if base_kind == "sphere" {
        return vec![surface.xc, surface.yc, surface.zc, surface.rx];
    }
    let mut v = vec![
        surface.xc, surface.yc, surface.zc, surface.rx, surface.ry, surface.rz,
    ];
    if optimize_az {
        v.push(surface.azimuth_deg);
    }
    v
}

#[allow(clippy::too_many_arguments)]
pub fn find_local_minima<FE, FF>(
    fast_model: &SlopeModel3D,
    trials: &[(SlipSurface, f64)],
    critical_surface: &SlipSurface,
    critical_cols: &ColumnGrid,
    critical_fos: f64,
    n_wanted: usize,
    evaluate: FE,
    finalize: FF,
    lo: &[f64],
    hi: &[f64],
    optimize_azimuth: bool,
    base_kind: &str,
    nm_maxfev: usize,
) -> (Vec<LocalMinimum3D>, usize)
where
    FE: Fn(&[f64]) -> (Option<SlipSurface>, f64),
    FF: Fn(&SlipSurface) -> Option<(ColumnGrid, f64)>,
{
    let nx = 56usize;
    let ny = 56usize;
    let xs: Vec<f64> = (0..nx)
        .map(|i| {
            fast_model.x_min + (fast_model.x_max - fast_model.x_min) * i as f64 / (nx - 1) as f64
        })
        .collect();
    let ys: Vec<f64> = (0..ny)
        .map(|i| {
            fast_model.y_min + (fast_model.y_max - fast_model.y_min) * i as f64 / (ny - 1) as f64
        })
        .collect();
    let xx: Vec<Vec<f64>> = (0..nx).map(|i| vec![xs[i]; ny]).collect();
    let yy: Vec<Vec<f64>> = (0..nx).map(|_| ys.clone()).collect();
    let mut zg = vec![vec![0.0; ny]; nx];
    for i in 0..nx {
        for j in 0..ny {
            zg[i][j] = fast_model.ground_z(xx[i][j], yy[i][j]);
        }
    }
    let footprint = |s: &SlipSurface| plan_footprint(s, &xx, &yy, &zg, fast_model.z_min);
    let describe = |surface: &SlipSurface, cols: &ColumnGrid, fos: f64| {
        let total: f64 = cols.h.iter().zip(&cols.d_a).map(|(h, a)| h * a).sum();
        let cx: f64 = cols
            .h
            .iter()
            .zip(&cols.d_a)
            .zip(&cols.x)
            .map(|((h, a), x)| h * a * x)
            .sum::<f64>()
            / total.max(1e-9);
        let cy: f64 = cols
            .h
            .iter()
            .zip(&cols.d_a)
            .zip(&cols.y)
            .map(|((h, a), y)| h * a * y)
            .sum::<f64>()
            / total.max(1e-9);
        LocalMinimum3D {
            surface: cols.surface.clone(),
            fos,
            volume: cols.total_volume(),
            azimuth_deg: cols.azimuth_deg,
            centroid_xy: (cx, cy),
            source_surface: Some(surface.clone()),
        }
    };

    let mut kept_masks = vec![footprint(critical_surface)];
    let mut minima = vec![describe(critical_surface, critical_cols, critical_fos)];
    let mut evals = 0usize;
    let mut ellipsoids: Vec<(SlipSurface, f64)> = trials
        .iter()
        .filter(|(s, f)| matches!(s, SlipSurface::Ellipsoid(_)) && f.is_finite())
        .cloned()
        .collect();
    ellipsoids.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));

    for (surf, _) in ellipsoids.into_iter().take(600) {
        if minima.len() >= n_wanted {
            break;
        }
        let SlipSurface::Ellipsoid(e) = &surf else {
            continue;
        };
        let mask = footprint(&surf);
        if !mask.iter().flatten().any(|&v| v) {
            continue;
        }
        if kept_masks
            .iter()
            .any(|other| footprint_overlap(&mask, other) >= 0.5)
        {
            continue;
        }
        let vec0 = encode_ellipsoid(e, base_kind, optimize_azimuth);
        let span: Vec<f64> = (0..lo.len()).map(|j| (hi[j] - lo[j]).max(1e-6)).collect();
        let dim = vec0.len().min(lo.len());
        let u0: Vec<f64> = (0..dim)
            .map(|j| ((vec0[j] - lo[j]) / span[j]).clamp(0.0, 1.0))
            .collect();
        let mut best_surface: Option<SlipSurface> = None;
        let mut best_fos = PENALTY_FOS;
        let objective = |u: &[f64]| -> f64 {
            if u.iter().any(|&v| v < 0.0 || v > 1.0) {
                return PENALTY_FOS;
            }
            let v: Vec<f64> = (0..dim).map(|j| lo[j] + u[j] * span[j]).collect();
            let (cand_opt, fos) = evaluate(&v);
            let Some(cand) = cand_opt else {
                return PENALTY_FOS;
            };
            if fos >= PENALTY_FOS {
                return PENALTY_FOS;
            }
            let cm = footprint(&cand);
            if footprint_overlap(&cm, &mask) < 0.6 {
                return PENALTY_FOS;
            }
            if kept_masks
                .iter()
                .any(|other| footprint_overlap(&cm, other) >= 0.5)
            {
                return PENALTY_FOS;
            }
            fos
        };
        // Objective captures mutable best values: use a RefCell-free local mutability trick.
        // We evaluate after Nelder-Mead using the returned point instead.
        let mut simplex = vec![u0.clone()];
        for j in 0..dim {
            let mut p = u0.clone();
            p[j] += if p[j] + 0.06 <= 1.0 { 0.06 } else { -0.06 };
            simplex.push(p);
        }
        let (u_best, _) = nelder_mead(objective, simplex, nm_maxfev, 2e-3, 1e-3);
        evals += nm_maxfev;
        let v: Vec<f64> = (0..dim)
            .map(|j| lo[j] + u_best[j].clamp(0.0, 1.0) * span[j])
            .collect();
        let (cand_opt, fos) = evaluate(&v);
        if let Some(cand) = cand_opt {
            if fos < PENALTY_FOS {
                best_surface = Some(cand);
                best_fos = fos;
            }
        }
        if best_surface.is_none() {
            continue;
        }
        let polished = best_surface.unwrap();
        let Some(final_pair) = finalize(&polished) else {
            continue;
        };
        evals += 1;
        if final_pair.1 < best_fos {
            best_fos = final_pair.1;
        }
        kept_masks.push(footprint(&polished));
        minima.push(describe(&polished, &final_pair.0, best_fos));
    }
    (minima, evals)
}
