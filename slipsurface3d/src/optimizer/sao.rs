//! Multi-scale Surface Altering Optimization (SAO: 3x3 -> 5x5 spline refinement).

use crate::geometry::surfaces::{EllipsoidSurface, SlipSurface};
use crate::geometry::terrain::SlopeModel3D;
use crate::lem::column_grid::{ColumnDiscretizationError, ColumnOptions};
use crate::lem::columns::discretize_columns;
use crate::lem::solve_surface_3d;
use crate::materials::Material3D;
use crate::optimizer::numerics::nelder_mead;
use crate::optimizer::safety_map::PENALTY_FOS;

fn laplacian_penalty(ctrl: &[Vec<f64>], rz: f64) -> f64 {
    let mut pen = 0.0;
    let nu = ctrl.len();
    let nv = if nu > 0 { ctrl[0].len() } else { 0 };
    let sz = rz.max(1.0);
    if nu >= 3 {
        let mut sum = 0.0;
        let mut count = 0usize;
        for i in 0..nu - 2 {
            for j in 0..nv {
                let d = ctrl[i][j] - 2.0 * ctrl[i + 1][j] + ctrl[i + 2][j];
                sum += (d / sz).powi(2);
                count += 1;
            }
        }
        if count > 0 {
            pen += sum / count as f64;
        }
    }
    if nv >= 3 {
        let mut sum = 0.0;
        let mut count = 0usize;
        for i in 0..nu {
            for j in 0..nv - 2 {
                let d = ctrl[i][j] - 2.0 * ctrl[i][j + 1] + ctrl[i][j + 2];
                sum += (d / sz).powi(2);
                count += 1;
            }
        }
        if count > 0 {
            pen += sum / count as f64;
        }
    }
    2.5e-3 * pen
}

fn bilinear_grid(grid: &[Vec<f64>], u: f64, v: f64) -> f64 {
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

#[allow(clippy::too_many_arguments)]
pub fn run_sao_refinement(
    base_ellipsoid: &EllipsoidSurface,
    base_fos: f64,
    model: &SlopeModel3D,
    materials: &[Material3D],
    col_opts: &ColumnOptions,
    method: &str,
    gle_interslice: &str,
    solver_tolerance: f64,
    solver_max_iter: usize,
    check_admissibility: bool,
    m_alpha_min: f64,
    material_colors: Option<&[String]>,
    max_fev_coarse: usize,
    max_fev_fine: usize,
) -> (SlipSurface, f64, Vec<(SlipSurface, f64)>, usize) {
    let max_amp = 0.25 * base_ellipsoid.rz;
    let mut trials: Vec<(SlipSurface, f64)> = Vec::new();
    let mut evals = 0usize;
    let mut best_surf: SlipSurface = SlipSurface::Ellipsoid(base_ellipsoid.clone());
    let mut best_f = base_fos;

    let mut eval_ctrl = |ctrl: &[Vec<f64>], reg: bool| -> f64 {
        if ctrl.iter().flatten().any(|v| v.abs() > max_amp) {
            return PENALTY_FOS;
        }
        evals += 1;
        let surf = SlipSurface::SplinePatch {
            base: base_ellipsoid.clone(),
            control_dz: ctrl.to_vec(),
        };
        let cols = match discretize_columns(model, &surf, materials, col_opts, material_colors) {
            Ok(c) => c,
            Err(ColumnDiscretizationError(_)) => return PENALTY_FOS,
        };
        let res = solve_surface_3d(
            &cols,
            method,
            solver_tolerance,
            solver_max_iter,
            m_alpha_min,
            gle_interslice,
        );
        if !res.ok() || (check_admissibility && !res.admissible) {
            return PENALTY_FOS;
        }
        let raw = res.fos;
        trials.push((surf.clone(), raw));
        if raw < best_f - 1e-6 {
            best_f = raw;
            best_surf = surf;
        }
        if reg {
            raw + laplacian_penalty(ctrl, base_ellipsoid.rz)
        } else {
            raw
        }
    };

    // Stage 1: coarse 3x3 control grid (9 DOFs).
    let mut simplex: Vec<Vec<f64>> = vec![vec![0.0; 9]];
    let step3 = 0.05 * base_ellipsoid.rz;
    for j in 0..9 {
        let mut p = vec![0.0; 9];
        p[j] = step3;
        simplex.push(p);
    }
    let (x3, fun3) = nelder_mead(
        |v| {
            let ctrl: Vec<Vec<f64>> = (0..3)
                .map(|i| (0..3).map(|j| v[i * 3 + j]).collect())
                .collect();
            eval_ctrl(&ctrl, true)
        },
        simplex,
        max_fev_coarse.max(20),
        1e-3,
        4e-4,
    );
    let ctrl_3: Vec<Vec<f64>> = if fun3.is_finite() && fun3 < PENALTY_FOS {
        (0..3)
            .map(|i| {
                (0..3)
                    .map(|j| x3[i * 3 + j].clamp(-max_amp, max_amp))
                    .collect()
            })
            .collect()
    } else {
        vec![vec![0.0; 3]; 3]
    };

    // Stage 2: upsample 3x3 -> 5x5 and refine the interior 3x3 sub-block.
    let u5: Vec<f64> = (0..5).map(|i| -1.0 + 0.5 * i as f64).collect();
    let ctrl_5_base: Vec<Vec<f64>> = u5
        .iter()
        .map(|&u| {
            u5.iter()
                .map(|&v| bilinear_grid(&ctrl_3, u, v).clamp(-max_amp, max_amp))
                .collect()
        })
        .collect();
    let _ = eval_ctrl(&ctrl_5_base, false);

    let mut inner0 = Vec::with_capacity(9);
    let mut c5_flat = Vec::with_capacity(25);
    for i in 0..5 {
        for j in 0..5 {
            c5_flat.push(ctrl_5_base[i][j]);
            if (1..=3).contains(&i) && (1..=3).contains(&j) {
                inner0.push(ctrl_5_base[i][j]);
            }
        }
    }
    let step5 = 0.03 * base_ellipsoid.rz;
    let mut simplex5: Vec<Vec<f64>> = vec![inner0.clone()];
    for j in 0..9 {
        let mut p = inner0.clone();
        p[j] += step5;
        simplex5.push(p);
    }
    let _ = nelder_mead(
        |v| {
            let mut c5 = c5_flat.clone();
            let mut k = 0;
            for i in 1..=3 {
                for j in 1..=3 {
                    c5[i * 5 + j] = v[k];
                    k += 1;
                }
            }
            let ctrl: Vec<Vec<f64>> = (0..5).map(|i| c5[i * 5..i * 5 + 5].to_vec()).collect();
            eval_ctrl(&ctrl, true)
        },
        simplex5,
        max_fev_fine.max(20),
        1e-3,
        3e-4,
    );
    (best_surf, best_f, trials, evals)
}
