//! Global 3D critical slip surface search (Cuckoo Search / PSO + Nelder-Mead + SAO).

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rand_distr::StandardNormal;
use rayon::prelude::*;

use crate::geometry::surfaces::{EllipsoidSurface, SlipSurface};
use crate::geometry::terrain::SlopeModel3D;
use crate::lem::column_grid::{ColumnDiscretizationError, ColumnGrid, ColumnOptions};
use crate::lem::columns::discretize_columns;
use crate::lem::{solve_surface_3d, LEMResult3D};
use crate::materials::Material3D;
use crate::optimizer::multimodal::{find_local_minima, LocalMinimum3D};
use crate::optimizer::numerics::{levy_sigma, nelder_mead};
use crate::optimizer::safety_map::{compute_safety_map_3d, SafetyMap3D, PENALTY_FOS};
use crate::optimizer::sao::run_sao_refinement;

pub const EFFORT_PRESETS: &[(&str, (usize, usize, usize))] = &[
    ("fast", (12, 12, 35)),
    ("normal", (18, 20, 60)),
    ("fine", (26, 32, 95)),
];
pub const SEARCH_ALGORITHMS: &[(&str, &str)] =
    &[("cuckoo", "Cuckoo Search"), ("pso", "Particle Swarm")];
const PSO_INERTIA: f64 = 0.7298;
const PSO_ACCEL: f64 = 1.4962;
const NM_STARTS: usize = 3;
const NM_RESTARTS: usize = 2;
const NM_STEP: f64 = 0.06;

#[derive(Clone, Debug)]
pub struct SearchSettings3D {
    pub surface_kind: String,
    pub effort: String,
    pub primary_method: String,
    pub algorithm: String,
    pub optimize_azimuth: bool,
    pub sao_enabled: bool,
    pub n_workers: usize,
    pub gle_interslice: String,
    pub check_admissibility: bool,
    pub m_alpha_min: f64,
    pub seed: u64,
    pub search_limits: Option<(f64, f64, f64, f64)>,
    pub n_local_minima: usize,
    pub y_center_range: Option<(f64, f64)>,
    pub ry_bounds: Option<(f64, f64)>,
}

impl Default for SearchSettings3D {
    fn default() -> Self {
        Self {
            surface_kind: "ellipsoid".into(),
            effort: "normal".into(),
            primary_method: "bishop".into(),
            algorithm: "cuckoo".into(),
            optimize_azimuth: false,
            sao_enabled: false,
            n_workers: 1,
            gle_interslice: "half-sine".into(),
            check_admissibility: true,
            m_alpha_min: 0.2,
            seed: 42,
            search_limits: None,
            n_local_minima: 1,
            y_center_range: None,
            ry_bounds: None,
        }
    }
}

#[derive(Clone)]
pub struct SearchResult3D {
    pub critical_surface: SlipSurface,
    pub critical_columns: ColumnGrid,
    pub critical_result: LEMResult3D,
    pub trials: Vec<(SlipSurface, f64)>,
    pub local_minima: Vec<LocalMinimum3D>,
    pub evaluations: usize,
    pub cancelled: bool,
}

fn resolve_workers(n_workers: usize) -> usize {
    if n_workers == 0 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(2)
            .clamp(1, 6)
    } else {
        n_workers.max(1)
    }
}

fn parameter_bounds(
    model: &SlopeModel3D,
    settings: &SearchSettings3D,
    default_az: f64,
) -> (Vec<f64>, Vec<f64>) {
    let ym = 0.5 * (model.y_min + model.y_max);
    let xs: Vec<f64> = (0..81)
        .map(|i| model.x_min + (model.x_max - model.x_min) * i as f64 / 80.0)
        .collect();
    let zs: Vec<f64> = xs.iter().map(|&x| model.ground_z(x, ym)).collect();
    let z_low = zs.iter().copied().fold(f64::INFINITY, f64::min);
    let z_high = zs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let h_slope = (z_high - z_low).max(2.0);
    let span_x = model.span_x();
    let span_y = model.span_y();

    let mut xc_lo = model.x_min + 0.10 * span_x;
    let mut xc_hi = model.x_max - 0.10 * span_x;
    let ordered = |a: f64, b: f64| (a.min(b), a.max(b));
    let (mut yc_lo, mut yc_hi) = if let Some((a, b)) = settings.y_center_range {
        ordered(a, b)
    } else {
        let mut lo = model.y_min + 0.20 * span_y;
        let mut hi = model.y_max - 0.20 * span_y;
        if hi <= lo {
            lo = 0.5 * (model.y_min + model.y_max);
            hi = lo;
        }
        (lo, hi)
    };
    if let Some((ax, bx, ay, by)) = settings.search_limits {
        let ((lx0, lx1), (ly0, ly1)) = (ordered(ax, bx), ordered(ay, by));
        xc_lo = xc_lo.max(lx0);
        xc_hi = xc_hi.min(lx1);
        if xc_hi < xc_lo {
            let c = (0.5 * (lx0 + lx1)).clamp(model.x_min, model.x_max);
            xc_lo = c;
            xc_hi = c;
        }
        if settings.y_center_range.is_none() {
            yc_lo = yc_lo.max(ly0);
            yc_hi = yc_hi.min(ly1);
            if yc_hi < yc_lo {
                let c = (0.5 * (ly0 + ly1)).clamp(model.y_min, model.y_max);
                yc_lo = c;
                yc_hi = c;
            }
        }
    }
    let zc_lo = z_low + 0.4 * h_slope;
    let zc_hi = z_high + 2.8 * h_slope;
    let r_lo = (0.45 * h_slope).max(1.5);
    let r_hi = (0.85 * span_x).min(4.2 * h_slope).max(r_lo + 2.0);

    if settings.surface_kind == "sphere" {
        return (
            vec![xc_lo, yc_lo, zc_lo, r_lo],
            vec![xc_hi, yc_hi, zc_hi, r_hi],
        );
    }
    let (ry_lo, ry_hi) = if let Some((a, b)) = settings.ry_bounds {
        ordered(a, b)
    } else {
        let lo = (0.25 * span_y).min(0.5 * h_slope).max(1.5);
        (lo, (lo + 1.0).max(1.5 * span_y))
    };
    let rz_lo = (0.40 * h_slope).max(1.5);
    let rz_hi = (4.0 * h_slope).max(rz_lo + 2.0);
    if settings.optimize_azimuth {
        (
            vec![xc_lo, yc_lo, zc_lo, r_lo, ry_lo, rz_lo, default_az - 45.0],
            vec![xc_hi, yc_hi, zc_hi, r_hi, ry_hi, rz_hi, default_az + 45.0],
        )
    } else {
        (
            vec![xc_lo, yc_lo, zc_lo, r_lo, ry_lo, rz_lo],
            vec![xc_hi, yc_hi, zc_hi, r_hi, ry_hi, rz_hi],
        )
    }
}

fn decode_surface(vec: &[f64], kind: &str, default_az: f64, optimize_az: bool) -> SlipSurface {
    if kind == "sphere" {
        return SlipSurface::sphere(vec[0], vec[1], vec[2], vec[3]);
    }
    let az = if optimize_az && vec.len() >= 7 {
        vec[6]
    } else {
        default_az
    };
    SlipSurface::Ellipsoid(EllipsoidSurface::new(
        vec[0], vec[1], vec[2], vec[3], vec[4], vec[5], az,
    ))
}

fn within_limits(cols: &ColumnGrid, limits: Option<(f64, f64, f64, f64)>) -> bool {
    let Some((x0, x1, y0, y1)) = limits else {
        return true;
    };
    let x_min = cols.x.iter().copied().fold(f64::INFINITY, f64::min);
    let x_max = cols.x.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let y_min = cols.y.iter().copied().fold(f64::INFINITY, f64::min);
    let y_max = cols.y.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    x_min >= x0 && x_max <= x1 && y_min >= y0 && y_max <= y1
}

#[allow(clippy::too_many_arguments)]
fn eval_pure(
    model_use: &SlopeModel3D,
    materials: &[Material3D],
    opts_use: &ColumnOptions,
    settings: &SearchSettings3D,
    vec: &[f64],
    lo: &[f64],
    hi: &[f64],
    base_kind: &str,
    default_az: f64,
    solver_tolerance: f64,
    solver_max_iter: usize,
    colors: Option<&[String]>,
    fine: bool,
) -> (Option<SlipSurface>, f64) {
    if vec.iter().zip(lo).any(|(v, l)| v < l) || vec.iter().zip(hi).any(|(v, h)| v > h) {
        return (None, PENALTY_FOS);
    }
    let surf = decode_surface(vec, base_kind, default_az, settings.optimize_azimuth);
    let res_cols = discretize_columns(model_use, &surf, materials, opts_use, colors);
    let cols = match res_cols {
        Ok(c) => c,
        Err(ColumnDiscretizationError(_)) => return (None, PENALTY_FOS),
    };
    let res = solve_surface_3d(
        &cols,
        &settings.primary_method,
        if fine {
            solver_tolerance
        } else {
            solver_tolerance.max(5e-4)
        },
        solver_max_iter,
        settings.m_alpha_min,
        &settings.gle_interslice,
    );
    if !res.ok() {
        return (None, PENALTY_FOS);
    }
    if settings.check_admissibility && !res.admissible {
        return (None, PENALTY_FOS);
    }
    if !within_limits(&cols, settings.search_limits) {
        return (None, PENALTY_FOS);
    }
    (Some(surf), res.fos)
}

#[allow(clippy::too_many_arguments)]
pub fn search_critical_surface_3d(
    model: &SlopeModel3D,
    materials: &[Material3D],
    col_opts: &ColumnOptions,
    settings: &SearchSettings3D,
    solver_tolerance: f64,
    solver_max_iter: usize,
    material_colors: Option<&[String]>,
    progress_cb: Option<&dyn Fn(usize, usize, f64)>,
    best_surface_cb: Option<&dyn Fn(&SlipSurface, f64)>,
    cancel_check: Option<&dyn Fn() -> bool>,
) -> Result<SearchResult3D, String> {
    let (n_nests, n_gen, nm_fev) = EFFORT_PRESETS
        .iter()
        .find(|(k, _)| *k == settings.effort)
        .map(|(_, v)| *v)
        .unwrap_or((18, 20, 60));
    let mut rng = StdRng::seed_from_u64(settings.seed);
    let fast_model = model.bake_horizon_grids(141, 141);
    let ym = 0.5 * (fast_model.y_min + fast_model.y_max);
    let xs_p: Vec<f64> = (0..61)
        .map(|i| fast_model.x_min + (fast_model.x_max - fast_model.x_min) * i as f64 / 60.0)
        .collect();
    let zs_p: Vec<f64> = xs_p.iter().map(|&x| fast_model.ground_z(x, ym)).collect();
    let default_az = if col_opts.sliding_mode == "right_to_left" {
        180.0
    } else if col_opts.sliding_mode == "left_to_right" {
        0.0
    } else if col_opts.sliding_mode == "custom" {
        col_opts.azimuth_deg
    } else {
        let argmax = zs_p
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i)
            .unwrap_or(0);
        let argmin = zs_p
            .iter()
            .enumerate()
            .min_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i)
            .unwrap_or(0);
        if argmax >= argmin {
            180.0
        } else {
            0.0
        }
    };
    let base_kind = if settings.surface_kind == "sphere" {
        "sphere"
    } else {
        "ellipsoid"
    };
    let (lo, hi) = parameter_bounds(&fast_model, settings, default_az);
    let span: Vec<f64> = lo.iter().zip(&hi).map(|(l, h)| (h - l).max(1e-6)).collect();
    let dim = lo.len();

    let mut screen_opts = col_opts.clone();
    screen_opts.nx = col_opts.nx.clamp(12, 18);
    screen_opts.ny = col_opts.ny.clamp(10, 14);
    screen_opts.n_sub = col_opts.n_sub.clamp(8, 12);
    screen_opts.min_depth = col_opts.min_depth.max(0.25);

    let mut trials: Vec<(SlipSurface, f64)> = Vec::new();
    let eval_count = std::cell::Cell::new(0usize);
    let workers = resolve_workers(settings.n_workers);
    let pool = if workers > 1 {
        rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .ok()
    } else {
        None
    };

    // Sequential evaluation for the local Nelder-Mead objective.
    let eval_vec = |vec: &[f64], fine: bool| -> f64 {
        eval_count.set(eval_count.get() + 1);
        let (_surf, f) = eval_pure(
            if fine { model } else { &fast_model },
            materials,
            if fine { col_opts } else { &screen_opts },
            settings,
            vec,
            &lo,
            &hi,
            base_kind,
            default_az,
            solver_tolerance,
            solver_max_iter,
            material_colors,
            fine,
        );
        f
    };

    // Parallel batch evaluation: returns fitness values and admissible trials.
    let eval_many = |vecs: &[Vec<f64>], fine: bool| -> (Vec<f64>, Vec<(SlipSurface, f64)>) {
        let evaluate = |v: &Vec<f64>| {
            eval_pure(
                if fine { model } else { &fast_model },
                materials,
                if fine { col_opts } else { &screen_opts },
                settings,
                v,
                &lo,
                &hi,
                base_kind,
                default_az,
                solver_tolerance,
                solver_max_iter,
                material_colors,
                fine,
            )
        };
        let results: Vec<(Option<SlipSurface>, f64)> = if let Some(p) = &pool {
            p.install(|| vecs.par_iter().map(evaluate).collect())
        } else {
            vecs.iter().map(evaluate).collect()
        };
        let mut fits = Vec::with_capacity(results.len());
        let mut found = Vec::new();
        for (surf, f) in results {
            if let Some(s) = surf {
                if f < PENALTY_FOS {
                    found.push((s, f));
                }
            }
            fits.push(f);
        }
        (fits, found)
    };

    let x_mid_slope = xs_p[(argmax_min_index(&zs_p) + argmax_max_index(&zs_p)) / 2];
    let z_low = zs_p.iter().copied().fold(f64::INFINITY, f64::min);
    let z_high = zs_p.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let h_est = (z_high - z_low).max(2.0);
    let yc_mid = 0.5 * (lo[1] + hi[1]);
    let mut seeds: Vec<Vec<f64>> = Vec::new();
    for (z_mult, r_mult, x_shift) in [
        (1.2, 1.5, -0.25),
        (1.6, 1.9, -0.15),
        (1.0, 1.3, 0.0),
        (2.0, 2.3, -0.30),
    ] {
        let sgn = if default_az == 180.0 { -1.0 } else { 1.0 };
        let xc_s = (x_mid_slope + sgn * x_shift * h_est).clamp(lo[0], hi[0]);
        let zc_s = (z_low + z_mult * h_est).clamp(lo[2], hi[2]);
        let rx_s = (r_mult * h_est).clamp(lo[3], hi[3]);
        if base_kind == "sphere" {
            seeds.push(vec![xc_s, yc_mid, zc_s, rx_s]);
        } else {
            let ry_s = (0.55 * fast_model.span_y()).clamp(lo[4], hi[4]);
            let rz_s = (r_mult * h_est).clamp(lo[5], hi[5]);
            let mut v = vec![xc_s, yc_mid, zc_s, rx_s, ry_s, rz_s];
            if settings.optimize_azimuth {
                v.push(default_az);
            }
            seeds.push(v);
        }
    }
    let mut nests: Vec<Vec<f64>> = Vec::with_capacity(n_nests);
    for i in 0..n_nests {
        if i < seeds.len() {
            nests.push(seeds[i].clone());
        } else {
            nests.push(
                (0..dim)
                    .map(|j| lo[j] + rng.gen::<f64>() * span[j])
                    .collect(),
            );
        }
    }
    let (mut fit, found) = eval_many(&nests, false);
    eval_count.set(eval_count.get() + nests.len());
    trials.extend(found);
    if fit.iter().copied().fold(f64::INFINITY, f64::min) >= PENALTY_FOS {
        let cands: Vec<Vec<f64>> = (0..4 * n_nests)
            .map(|_| {
                (0..dim)
                    .map(|j| lo[j] + rng.gen::<f64>() * span[j])
                    .collect()
            })
            .collect();
        let (extra_fit, extra_found) = eval_many(&cands, false);
        eval_count.set(eval_count.get() + cands.len());
        trials.extend(extra_found);
        if let Some((i, &fc)) = extra_fit
            .iter()
            .enumerate()
            .find(|(_, f)| **f < PENALTY_FOS)
        {
            nests[0] = cands[i].clone();
            fit[0] = fc;
        }
    }
    let mut best_idx = 0usize;
    let mut best_fos = f64::INFINITY;
    for (i, &f) in fit.iter().enumerate() {
        if f < best_fos {
            best_fos = f;
            best_idx = i;
        }
    }
    let mut best_vec = nests[best_idx].clone();
    if let Some(cb) = best_surface_cb {
        if best_fos < PENALTY_FOS {
            cb(
                &decode_surface(&best_vec, base_kind, default_az, settings.optimize_azimuth),
                best_fos,
            );
        }
    }

    let use_pso = settings.algorithm == "pso";
    let mut pos = nests.clone();
    let mut vel: Vec<Vec<f64>> = (0..n_nests)
        .map(|_| {
            (0..dim)
                .map(|j| (rng.gen::<f64>() - 0.5) * 0.2 * span[j])
                .collect()
        })
        .collect();
    let v_max: Vec<f64> = span.iter().map(|s| 0.25 * s).collect();
    let mut cancelled = false;

    for gen in 0..n_gen {
        if let Some(c) = cancel_check {
            if c() {
                cancelled = true;
                break;
            }
        }
        if use_pso {
            let mut improved = false;
            for i in 0..n_nests {
                for j in 0..dim {
                    let r1: f64 = rng.gen();
                    let r2: f64 = rng.gen();
                    vel[i][j] = PSO_INERTIA * vel[i][j]
                        + PSO_ACCEL
                            * (r1 * (nests[i][j] - pos[i][j]) + r2 * (best_vec[j] - pos[i][j]));
                    vel[i][j] = vel[i][j].clamp(-v_max[j], v_max[j]);
                    pos[i][j] += vel[i][j];
                    if pos[i][j] < lo[j] {
                        pos[i][j] = 2.0 * lo[j] - pos[i][j];
                        vel[i][j] = -0.5 * vel[i][j];
                    } else if pos[i][j] > hi[j] {
                        pos[i][j] = 2.0 * hi[j] - pos[i][j];
                        vel[i][j] = -0.5 * vel[i][j];
                    }
                    pos[i][j] = pos[i][j].clamp(lo[j], hi[j]);
                }
            }
            let (pso_fits, found) = eval_many(&pos, false);
            eval_count.set(eval_count.get() + n_nests);
            trials.extend(found);
            for i in 0..n_nests {
                let f_c = pso_fits[i];
                if f_c < fit[i] {
                    nests[i] = pos[i].clone();
                    fit[i] = f_c;
                    if f_c < best_fos {
                        best_fos = f_c;
                        best_vec = pos[i].clone();
                        best_idx = i;
                        improved = true;
                    }
                }
            }
            for i in 0..n_nests {
                if fit[i] >= PENALTY_FOS {
                    pos[i] = (0..dim)
                        .map(|j| lo[j] + rng.gen::<f64>() * span[j])
                        .collect();
                    vel[i] = (0..dim)
                        .map(|j| (rng.gen::<f64>() - 0.5) * 0.2 * span[j])
                        .collect();
                }
            }
            if improved {
                if let Some(cb) = best_surface_cb {
                    if best_fos < PENALTY_FOS {
                        cb(
                            &decode_surface(
                                &best_vec,
                                base_kind,
                                default_az,
                                settings.optimize_azimuth,
                            ),
                            best_fos,
                        );
                    }
                }
            }
            if let Some(cb) = progress_cb {
                cb(gen + 1, n_gen, best_fos);
            }
            continue;
        }
        // Cuckoo search: LÃ©vy flights + abandonment of the worst nests.
        let sigma = levy_sigma(1.5);
        let mut improved = false;
        let mut levy_cands: Vec<Vec<f64>> = Vec::with_capacity(n_nests);
        let mut targets: Vec<usize> = Vec::with_capacity(n_nests);
        for i in 0..n_nests {
            let mut cand = vec![0.0; dim];
            for j in 0..dim {
                let u = rng.sample::<f64, _>(StandardNormal) * sigma;
                let v: f64 = rng.sample::<f64, _>(StandardNormal);
                let step_len = u / (v.abs().powf(1.0 / 1.5) + 1e-12);
                let mut step = 0.04 * span[j] * step_len;
                if i != best_idx {
                    step *= 0.5 + 0.5 * (nests[i][j] - best_vec[j]).abs() / span[j];
                }
                cand[j] = (nests[i][j] + step).clamp(lo[j], hi[j]);
            }
            levy_cands.push(cand);
            targets.push(rng.gen_range(0..n_nests));
        }
        let (levy_fits, found) = eval_many(&levy_cands, false);
        eval_count.set(eval_count.get() + levy_cands.len());
        trials.extend(found);
        for ((cand, &j), &f_c) in levy_cands.iter().zip(&targets).zip(&levy_fits) {
            if f_c < fit[j] {
                nests[j] = cand.clone();
                fit[j] = f_c;
                if f_c < best_fos {
                    best_fos = f_c;
                    best_vec = cand.clone();
                    best_idx = j;
                    improved = true;
                }
            }
        }
        let mut order: Vec<usize> = (0..n_nests).collect();
        order.sort_by(|&a, &b| {
            fit[b]
                .partial_cmp(&fit[a])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let n_abandon = ((0.25 * n_nests as f64) as usize).max(1);
        let ab_indices: Vec<usize> = order
            .iter()
            .take(n_abandon)
            .copied()
            .filter(|&k| k != best_idx)
            .collect();
        let mut ab_cands: Vec<Vec<f64>> = Vec::with_capacity(ab_indices.len());
        for &k in &ab_indices {
            let r1 = rng.gen_range(0..n_nests);
            let r2 = rng.gen_range(0..n_nests);
            let mut cand = vec![0.0; dim];
            for j in 0..dim {
                cand[j] = (nests[k][j] + rng.gen::<f64>() * (nests[r1][j] - nests[r2][j]))
                    .clamp(lo[j], hi[j]);
            }
            ab_cands.push(cand);
        }
        if !ab_cands.is_empty() {
            let (ab_fits, found) = eval_many(&ab_cands, false);
            eval_count.set(eval_count.get() + ab_cands.len());
            trials.extend(found);
            for ((&k, cand), &f_c) in ab_indices.iter().zip(&ab_cands).zip(&ab_fits) {
                if f_c < fit[k] {
                    nests[k] = cand.clone();
                    fit[k] = f_c;
                    if f_c < best_fos {
                        best_fos = f_c;
                        best_vec = cand.clone();
                        best_idx = k;
                        improved = true;
                    }
                }
            }
        }
        if improved {
            if let Some(cb) = best_surface_cb {
                if best_fos < PENALTY_FOS {
                    cb(
                        &decode_surface(
                            &best_vec,
                            base_kind,
                            default_az,
                            settings.optimize_azimuth,
                        ),
                        best_fos,
                    );
                }
            }
        }
        if let Some(cb) = progress_cb {
            cb(gen + 1, n_gen, best_fos);
        }
    }

    // Re-evaluate the best few nests on the full-resolution grid.
    let mut order: Vec<usize> = (0..n_nests).collect();
    order.sort_by(|&a, &b| {
        fit[a]
            .partial_cmp(&fit[b])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut fine_vecs: Vec<Vec<f64>> = vec![best_vec.clone()];
    for &idx in order.iter().take(4) {
        if fit[idx] < PENALTY_FOS {
            fine_vecs.push(nests[idx].clone());
        }
    }
    let (mut fine_fits, found) = eval_many(&fine_vecs, true);
    eval_count.set(eval_count.get() + fine_vecs.len());
    trials.extend(found);
    // If none of the best survives the fine grid, try the remaining nests.
    if fine_fits.iter().all(|&f| f >= PENALTY_FOS) {
        let rest: Vec<Vec<f64>> = order
            .iter()
            .skip(4)
            .filter(|&&i| fit[i] < PENALTY_FOS)
            .map(|&i| nests[i].clone())
            .collect();
        let (fits, found) = eval_many(&rest, true);
        eval_count.set(eval_count.get() + rest.len());
        trials.extend(found);
        fine_vecs.extend(rest);
        fine_fits.extend(fits);
    }
    let mut fine_best_i = 0usize;
    for (i, &f) in fine_fits.iter().enumerate() {
        if f < fine_fits[fine_best_i] {
            fine_best_i = i;
        }
    }
    let mut fine_best_vec = fine_vecs[fine_best_i].clone();
    let mut fine_best_fos = fine_fits[fine_best_i];

    // Nelder-Mead polish (several starts + restarts).
    if !cancelled && fine_best_fos < PENALTY_FOS {
        let mut starts: Vec<Vec<f64>> = Vec::new();
        let mut ranked: Vec<(f64, usize)> = fine_fits
            .iter()
            .enumerate()
            .filter(|(_, f)| f.is_finite() && **f < PENALTY_FOS)
            .map(|(i, f)| (*f, i))
            .collect();
        ranked.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        for (_, i) in &ranked {
            let u: Vec<f64> = (0..dim)
                .map(|j| ((fine_vecs[*i][j] - lo[j]) / span[j]).clamp(0.0, 1.0))
                .collect();
            if starts.iter().all(|u0| {
                u.iter()
                    .zip(u0)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0, f64::max)
                    > 0.02
            }) {
                starts.push(u);
            }
            if starts.len() >= NM_STARTS {
                break;
            }
        }
        let mut rounds: Vec<(Option<Vec<f64>>, f64)> =
            starts.into_iter().map(|u| (Some(u), NM_STEP)).collect();
        for _ in 0..NM_RESTARTS {
            rounds.push((None, NM_STEP / 2.0));
        }
        for (u_start, step) in rounds {
            if let Some(c) = cancel_check {
                if c() {
                    cancelled = true;
                    break;
                }
            }
            let u0 = u_start.unwrap_or_else(|| {
                (0..dim)
                    .map(|j| ((fine_best_vec[j] - lo[j]) / span[j]).clamp(0.0, 1.0))
                    .collect()
            });
            let mut simplex = vec![u0.clone()];
            for j in 0..dim {
                let mut p = u0.clone();
                p[j] += if p[j] + step <= 1.0 { step } else { -step };
                simplex.push(p);
            }
            let (u_best, f_best) = nelder_mead(
                |u: &[f64]| {
                    if u.iter().any(|&v| v < 0.0 || v > 1.0) {
                        return PENALTY_FOS;
                    }
                    let v: Vec<f64> = (0..dim).map(|j| lo[j] + u[j] * span[j]).collect();
                    eval_vec(&v, true)
                },
                simplex,
                nm_fev,
                1e-3,
                2e-4,
            );
            if f_best < fine_best_fos {
                fine_best_fos = f_best;
                fine_best_vec = (0..dim)
                    .map(|j| lo[j] + u_best[j].clamp(0.0, 1.0) * span[j])
                    .collect();
            }
        }
    }

    if fine_best_fos >= PENALTY_FOS {
        return Err(if cancelled {
            "Search stopped before an admissible slip surface was found.".into()
        } else {
            "The search found no admissible slip surface. Relax the search limits or the \
             admissibility check, or increase the effort."
                .into()
        });
    }

    let mut crit_surface = decode_surface(
        &fine_best_vec,
        base_kind,
        default_az,
        settings.optimize_azimuth,
    );
    if let Some(cb) = best_surface_cb {
        if fine_best_fos < PENALTY_FOS {
            cb(&crit_surface, fine_best_fos);
        }
    }
    let run_sao = (settings.surface_kind == "spline_patch" || settings.sao_enabled) && !cancelled;
    if run_sao && fine_best_fos < PENALTY_FOS {
        if let SlipSurface::Ellipsoid(e) = &crit_surface {
            let (sao_surf, sao_fos, sao_trials, sao_evals) = run_sao_refinement(
                e,
                fine_best_fos,
                model,
                materials,
                col_opts,
                &settings.primary_method,
                &settings.gle_interslice,
                solver_tolerance,
                solver_max_iter,
                settings.check_admissibility,
                settings.m_alpha_min,
                material_colors,
                (nm_fev / 2).max(25),
                ((2 * nm_fev) / 3).max(30),
            );
            eval_count.set(eval_count.get() + sao_evals);
            trials.extend(sao_trials);
            if sao_fos < fine_best_fos {
                crit_surface = sao_surf;
            }
        }
    }

    let crit_cols = discretize_columns(model, &crit_surface, materials, col_opts, material_colors)
        .map_err(|e| format!("Critical surface could not be discretised: {e}"))?;
    let crit_res = solve_surface_3d(
        &crit_cols,
        &settings.primary_method,
        solver_tolerance,
        solver_max_iter,
        settings.m_alpha_min,
        &settings.gle_interslice,
    );
    let mut local_minima: Vec<LocalMinimum3D> = Vec::new();
    if settings.n_local_minima > 1 && !cancelled && crit_res.ok() {
        let finalize = |surf: &SlipSurface| -> Option<(ColumnGrid, f64)> {
            let cols =
                discretize_columns(model, surf, materials, col_opts, material_colors).ok()?;
            let res = solve_surface_3d(
                &cols,
                &settings.primary_method,
                solver_tolerance,
                solver_max_iter,
                settings.m_alpha_min,
                &settings.gle_interslice,
            );
            if res.ok() {
                Some((cols, res.fos))
            } else {
                None
            }
        };
        let evaluate = |v: &[f64]| -> (Option<SlipSurface>, f64) {
            eval_pure(
                &fast_model,
                materials,
                &screen_opts,
                settings,
                v,
                &lo,
                &hi,
                base_kind,
                default_az,
                solver_tolerance,
                solver_max_iter,
                material_colors,
                false,
            )
        };
        let (mins, extra) = find_local_minima(
            &fast_model,
            &trials,
            &crit_surface,
            &crit_cols,
            crit_res.fos,
            settings.n_local_minima,
            evaluate,
            finalize,
            &lo,
            &hi,
            settings.optimize_azimuth,
            base_kind,
            (3 * nm_fev).max(90),
        );
        eval_count.set(eval_count.get() + extra);
        local_minima = mins;
    }

    Ok(SearchResult3D {
        critical_surface: crit_surface,
        critical_columns: crit_cols,
        critical_result: crit_res,
        trials,
        local_minima,
        evaluations: eval_count.get(),
        cancelled,
    })
}

fn argmax_min_index(v: &[f64]) -> usize {
    v.iter()
        .enumerate()
        .min_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i)
        .unwrap_or(0)
}
fn argmax_max_index(v: &[f64]) -> usize {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

pub fn compute_safety_map(
    model: &SlopeModel3D,
    trials: &[(SlipSurface, f64)],
    surface: &SlipSurface,
    fos: f64,
    min_depth: f64,
) -> SafetyMap3D {
    compute_safety_map_3d(model, trials, Some(surface), Some(fos), 64, 48, min_depth)
}
