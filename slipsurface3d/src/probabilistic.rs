//! 3D probabilistic slope stability (LHS / Monte Carlo) and tornado sensitivity.

use std::collections::BTreeMap;

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use crate::analysis::run_analysis_3d;
use crate::geometry::surfaces::SlipSurface;
use crate::lem::columns::discretize_columns;
use crate::lem::solve_surface_3d;
use crate::materials::apply_design_to_materials;
use crate::materials::MaterialSpec3D;
use crate::project_model::Project3D;

#[derive(Clone, Debug)]
pub struct RandomVarSpec3D {
    pub param: String,
    pub material_name: Option<String>,
    pub distribution: String,
    pub std: f64,
    pub cov: Option<f64>,
    pub min_val: Option<f64>,
    pub max_val: Option<f64>,
    pub mode_val: Option<f64>,
}

impl RandomVarSpec3D {
    pub fn label(&self) -> String {
        match &self.material_name {
            Some(m) => format!("{m}.{}", self.param),
            None => self.param.clone(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct ProbabilisticResult3D {
    pub deterministic_fos: f64,
    pub samples_fos: Vec<f64>,
    pub sample_inputs: BTreeMap<String, Vec<f64>>,
    pub mean_fos: f64,
    pub std_fos: f64,
    pub pf: f64,
    pub beta_normal: f64,
    pub beta_lognormal: f64,
    pub p5: f64,
    pub p50: f64,
    pub p95: f64,
    pub n_converged: usize,
    pub n_total: usize,
    pub sampling: String,
    pub fixed_surface: bool,
}

#[derive(Clone, Debug)]
pub struct SensitivityParamSpec3D {
    pub param: String,
    pub material_name: Option<String>,
    pub min_val: f64,
    pub max_val: f64,
}

impl SensitivityParamSpec3D {
    pub fn label(&self) -> String {
        match &self.material_name {
            Some(m) => format!("{m}.{}", self.param),
            None => self.param.clone(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct SensitivityCurve3D {
    pub label: String,
    pub param: String,
    pub material_name: Option<String>,
    pub base_value: f64,
    pub values: Vec<f64>,
    pub fos_values: Vec<f64>,
    pub min_fos: f64,
    pub max_fos: f64,
    pub delta_fos: f64,
}

fn get_base_value(
    project: &Project3D,
    param: &str,
    material_name: Option<&str>,
) -> Result<f64, String> {
    if let Some(name) = material_name {
        let m = project
            .materials
            .iter()
            .find(|m| m.name == name)
            .ok_or_else(|| format!("Unknown material {name:?} in variable specification."))?;
        return match param {
            "c" => Ok(m.c),
            "phi" => Ok(m.phi),
            "gamma" => Ok(m.gamma),
            "gamma_sat" => Ok(m.gamma_sat),
            "su" => Ok(m.su),
            _ => Err(format!(
                "Material {name:?} has no supported attribute {param:?}."
            )),
        };
    }
    match param {
        "ru" => Ok(project.analysis.ru),
        "kh" => Ok(project.analysis.kh),
        "kv" => Ok(project.analysis.kv),
        _ => Err(format!("Unknown global analysis parameter {param:?}.")),
    }
}

fn set_base_value(project: &mut Project3D, param: &str, material_name: Option<&str>, value: f64) {
    if let Some(name) = material_name {
        if let Some(m) = project.materials.iter_mut().find(|m| m.name == name) {
            match param {
                "c" => m.c = value,
                "phi" => m.phi = value,
                "gamma" => m.gamma = value,
                "gamma_sat" => m.gamma_sat = value,
                "su" => m.su = value,
                _ => {}
            }
        }
    } else {
        match param {
            "ru" => project.analysis.ru = value,
            "kh" => project.analysis.kh = value,
            "kv" => project.analysis.kv = value,
            _ => {}
        }
    }
}

fn inverse_normal_cdf(p: f64) -> f64 {
    // Peter Acklam's rational approximation.
    const A: [f64; 6] = [
        -3.969683028665376e+01,
        2.209460984245205e+02,
        -2.759285104469687e+02,
        1.383577518672690e+02,
        -3.066479806614716e+01,
        2.506628277459239e+00,
    ];
    const B: [f64; 5] = [
        -5.447609879822406e+01,
        1.615858368580409e+02,
        -1.556989798598866e+02,
        6.680131188771972e+01,
        -1.328068155288572e+01,
    ];
    const C: [f64; 6] = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e+00,
        -2.549732539343734e+00,
        4.374664141464968e+00,
        2.938163982698783e+00,
    ];
    const D: [f64; 4] = [
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e+00,
        3.754408661907416e+00,
    ];
    let plow = 0.02425;
    let phigh = 1.0 - plow;
    if p < plow {
        let q = (-2.0 * p.ln()).sqrt();
        return (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0);
    }
    if p > phigh {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        return -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0);
    }
    let q = p - 0.5;
    let r = q * q;
    (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
        / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
}

fn clamp_physical(param: &str, mut vals: Vec<f64>) -> Vec<f64> {
    for v in vals.iter_mut() {
        match param {
            "c" | "su" | "kh" => *v = v.max(0.0),
            "phi" => *v = v.clamp(0.0, 85.0),
            "gamma" | "gamma_sat" => *v = v.max(1.0),
            "ru" => *v = v.clamp(0.0, 0.99),
            "kv" => *v = v.clamp(-0.95, 0.95),
            _ => {}
        }
    }
    vals
}

fn inverse_cdf_column(u: &[f64], mean: f64, spec: &RandomVarSpec3D) -> Vec<f64> {
    let sigma = if spec.std > 0.0 {
        spec.std
    } else if let Some(cov) = spec.cov {
        mean.abs() * cov
    } else {
        0.1 * mean.abs()
    };
    let dist = spec.distribution.to_lowercase();
    let mut raw = Vec::with_capacity(u.len());
    for &ui in u {
        let u_safe = ui.clamp(1e-6, 1.0 - 1e-6);
        let val = match dist.as_str() {
            "normal" => mean + sigma * inverse_normal_cdf(u_safe),
            "lognormal" => {
                let mu = mean.max(1e-6);
                let cov_eff = (sigma / mu).max(1e-6);
                let zeta = (1.0 + cov_eff * cov_eff).ln().sqrt();
                let lam = mu.ln() - 0.5 * zeta * zeta;
                (lam + zeta * inverse_normal_cdf(u_safe)).exp()
            }
            "uniform" => {
                let mut lo = spec.min_val.unwrap_or(mean - 3f64.sqrt() * sigma);
                let mut hi = spec.max_val.unwrap_or(mean + 3f64.sqrt() * sigma);
                if hi < lo {
                    std::mem::swap(&mut lo, &mut hi);
                }
                lo + (hi - lo) * u_safe
            }
            "triangular" => {
                let lo = spec.min_val.unwrap_or(mean - 6f64.sqrt() * sigma);
                let mut hi = spec.max_val.unwrap_or(mean + 6f64.sqrt() * sigma);
                if hi <= lo {
                    hi = lo + 1e-6;
                }
                let c_mode = spec.mode_val.unwrap_or(0.5 * (lo + hi)).clamp(lo, hi);
                let fc = (c_mode - lo) / (hi - lo).max(1e-12);
                if u_safe < fc {
                    lo + (u_safe * (hi - lo) * (c_mode - lo).max(0.0)).sqrt()
                } else {
                    hi - ((1.0 - u_safe) * (hi - lo) * (hi - c_mode).max(0.0)).sqrt()
                }
            }
            _ => mean,
        };
        let mut v = val;
        if let Some(m) = spec.min_val {
            v = v.max(m);
        }
        if let Some(m) = spec.max_val {
            v = v.min(m);
        }
        raw.push(v);
    }
    clamp_physical(&spec.param, raw)
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let pos = (p / 100.0) * (sorted.len() as f64 - 1.0);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let t = pos - lo as f64;
    sorted[lo] * (1.0 - t) + sorted[hi.min(sorted.len() - 1)] * t
}

pub fn run_probabilistic_3d(
    project: &Project3D,
    var_specs: &[RandomVarSpec3D],
    n_samples: usize,
    sampling: &str,
    fixed_surface: bool,
    surface: Option<&SlipSurface>,
    method: Option<&str>,
    seed: u64,
) -> Result<ProbabilisticResult3D, String> {
    if n_samples < 4 {
        return Err("Require n_samples >= 4 for probabilistic analysis.".into());
    }
    if var_specs.is_empty() {
        return Err("Provide at least one RandomVarSpec3D.".into());
    }
    project.validate(true)?;
    let an = project.analysis.clone();
    let use_method = method.map(|s| s.to_string()).unwrap_or_else(|| {
        if an.methods.contains(&project.surface_config.primary_method) {
            project.surface_config.primary_method.clone()
        } else {
            an.methods
                .first()
                .cloned()
                .unwrap_or_else(|| "bishop".into())
        }
    });
    let (crit_surf, det_fos) = if let Some(s) = surface {
        let mdl = project.build_model()?;
        let cols = discretize_columns(
            &mdl,
            s,
            &project.build_materials(),
            &project.build_column_options(None)?,
            Some(&project.material_colors()),
        )
        .map_err(|e| e.to_string())?;
        let f = solve_surface_3d(
            &cols,
            &use_method,
            an.tolerance,
            an.max_iter,
            an.m_alpha_min,
            &an.gle_interslice,
        )
        .fos;
        (s.clone(), f)
    } else {
        let r = run_analysis_3d(project, None, None, None)?;
        let f = r
            .result_for(&use_method)
            .map(|r| r.fos)
            .unwrap_or(r.critical_fos());
        (r.critical_surface.clone(), f)
    };

    let mut rng = StdRng::seed_from_u64(seed);
    let dim = var_specs.len();
    let u_mat: Vec<Vec<f64>> = if sampling.eq_ignore_ascii_case("lhs") {
        let mut cols = vec![vec![0.0; dim]; n_samples];
        for j in 0..dim {
            let mut perm: Vec<usize> = (0..n_samples).collect();
            for i in (1..perm.len()).rev() {
                let k = rng.gen_range(0..=i);
                perm.swap(i, k);
            }
            for i in 0..n_samples {
                cols[i][j] = (perm[i] as f64 + rng.gen::<f64>()) / n_samples as f64;
            }
        }
        cols
    } else {
        (0..n_samples)
            .map(|_| (0..dim).map(|_| rng.gen::<f64>()).collect())
            .collect()
    };
    let mut sample_cols: Vec<Vec<f64>> = Vec::with_capacity(dim);
    let mut sample_inputs: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    for (j, spec) in var_specs.iter().enumerate() {
        let base = get_base_value(project, &spec.param, spec.material_name.as_deref())?;
        let u: Vec<f64> = (0..n_samples).map(|i| u_mat[i][j]).collect();
        let vals = inverse_cdf_column(&u, base, spec);
        sample_inputs.insert(spec.label(), vals.clone());
        sample_cols.push(vals);
    }

    let mut fos_arr = vec![f64::NAN; n_samples];
    if fixed_surface {
        let fast_model = project.build_model()?.bake_horizon_grids(121, 121);
        // Weights and pore pressures (ru) are column properties: rebuild them.
        let re_discretize = var_specs
            .iter()
            .any(|s| matches!(s.param.as_str(), "gamma" | "gamma_sat" | "ru"));
        let base_opts = project.build_column_options(None)?;
        let base_cols = discretize_columns(
            &fast_model,
            &crit_surf,
            &project.build_materials(),
            &base_opts,
            Some(&project.material_colors()),
        )
        .map_err(|e| e.to_string())?;
        for i in 0..n_samples {
            let mut m_specs = project.materials.clone();
            let mut kh_i = an.kh;
            let mut kv_i = an.kv;
            let mut ru_i = an.ru;
            for (j, spec) in var_specs.iter().enumerate() {
                let val = sample_cols[j][i];
                match &spec.material_name {
                    Some(name) => {
                        if let Some(m) = m_specs.iter_mut().find(|m| &m.name == name) {
                            match spec.param.as_str() {
                                "c" => m.c = val,
                                "phi" => m.phi = val,
                                "gamma" => m.gamma = val,
                                "gamma_sat" => m.gamma_sat = val,
                                "su" => m.su = val,
                                _ => {}
                            }
                        }
                    }
                    None => match spec.param.as_str() {
                        "kh" => kh_i = val,
                        "kv" => kv_i = val,
                        "ru" => ru_i = val,
                        _ => {}
                    },
                }
            }
            let mats_i: Vec<_> = apply_design_to_materials(
                m_specs
                    .iter()
                    .map(|m: &MaterialSpec3D| m.to_material())
                    .collect(),
                &project.design,
            );
            let cols_i = if re_discretize {
                let mut opts_i = base_opts.clone();
                opts_i.kh = kh_i;
                opts_i.kv = kv_i;
                opts_i.ru = ru_i;
                discretize_columns(
                    &fast_model,
                    &crit_surf,
                    &mats_i,
                    &opts_i,
                    Some(&project.material_colors()),
                )
                .map_err(|e| e.to_string())?
            } else {
                let mut c = base_cols.clone();
                c.materials = mats_i;
                c.kh = kh_i;
                c.kv = kv_i;
                c
            };
            let res = solve_surface_3d(
                &cols_i,
                &use_method,
                an.tolerance,
                an.max_iter,
                an.m_alpha_min,
                &an.gle_interslice,
            );
            if res.ok() {
                fos_arr[i] = res.fos;
            }
        }
    } else {
        for i in 0..n_samples {
            let mut p_i = project.clone();
            for (j, spec) in var_specs.iter().enumerate() {
                set_base_value(
                    &mut p_i,
                    &spec.param,
                    spec.material_name.as_deref(),
                    sample_cols[j][i],
                );
            }
            p_i.analysis.methods = vec![use_method.clone()];
            p_i.surface_config.primary_method = use_method.clone();
            if let Ok(res_full) = run_analysis_3d(&p_i, None, None, None) {
                if res_full.primary_result().ok() {
                    fos_arr[i] = res_full.critical_fos();
                }
            }
        }
    }

    let mut valid: Vec<f64> = fos_arr.iter().copied().filter(|v| v.is_finite()).collect();
    valid.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n_conv = valid.len();
    if n_conv == 0 {
        return Ok(ProbabilisticResult3D {
            deterministic_fos: det_fos,
            samples_fos: fos_arr,
            sample_inputs,
            mean_fos: f64::NAN,
            std_fos: f64::NAN,
            pf: f64::NAN,
            beta_normal: f64::NAN,
            beta_lognormal: f64::NAN,
            p5: f64::NAN,
            p50: f64::NAN,
            p95: f64::NAN,
            n_converged: 0,
            n_total: n_samples,
            sampling: sampling.to_string(),
            fixed_surface,
        });
    }
    let mean_f = valid.iter().sum::<f64>() / n_conv as f64;
    let std_f = if n_conv > 1 {
        (valid.iter().map(|v| (v - mean_f).powi(2)).sum::<f64>() / (n_conv - 1) as f64).sqrt()
    } else {
        0.0
    };
    let pf = valid.iter().filter(|&&v| v < 1.0).count() as f64 / n_conv as f64;
    let beta_norm = if std_f > 0.0 {
        (mean_f - 1.0) / std_f.max(1e-9)
    } else {
        f64::INFINITY
    };
    let beta_ln = if mean_f > 0.0 && std_f > 0.0 {
        let cov = std_f / mean_f;
        let denom = (1.0 + cov * cov).ln().sqrt();
        (mean_f / (1.0 + cov * cov).sqrt()).ln() / denom.max(1e-12)
    } else {
        f64::INFINITY
    };
    Ok(ProbabilisticResult3D {
        deterministic_fos: det_fos,
        samples_fos: fos_arr,
        sample_inputs,
        mean_fos: mean_f,
        std_fos: std_f,
        pf,
        beta_normal: beta_norm,
        beta_lognormal: beta_ln,
        p5: percentile(&valid, 5.0),
        p50: percentile(&valid, 50.0),
        p95: percentile(&valid, 95.0),
        n_converged: n_conv,
        n_total: n_samples,
        sampling: sampling.to_string(),
        fixed_surface,
    })
}

/// Uncertain variables proposed for a reliability run: the strength parameters
/// of each material, and `kh` only when the model already has a seismic load.
pub fn default_random_specs_3d(project: &Project3D) -> Vec<RandomVarSpec3D> {
    let normal =
        |param: &str, material: Option<&str>, cov: f64, max_val: Option<f64>| RandomVarSpec3D {
            param: param.into(),
            material_name: material.map(str::to_string),
            distribution: "normal".into(),
            std: 0.0,
            cov: Some(cov),
            min_val: Some(0.0),
            max_val,
            mode_val: None,
        };
    let mut specs = Vec::new();
    for m in &project.materials {
        let name = Some(m.name.as_str());
        if m.model == "MC" && m.c > 0.0 {
            specs.push(normal("c", name, 0.25, None));
        }
        if m.model == "MC" && m.phi > 0.0 {
            specs.push(normal("phi", name, 0.15, Some(60.0)));
        }
        if m.model == "UD" && m.su > 0.0 {
            specs.push(normal("su", name, 0.2, None));
        }
    }
    let kh = project.analysis.kh;
    if kh > 0.0 {
        specs.push(RandomVarSpec3D {
            std: 0.05,
            cov: None,
            ..normal("kh", None, 0.0, Some((2.0 * kh).max(0.5)))
        });
    }
    specs
}

pub fn default_sensitivity_specs_3d(
    project: &Project3D,
    rel_span: f64,
) -> Vec<SensitivityParamSpec3D> {
    let mut specs = Vec::new();
    for m in &project.materials {
        if ["MC", "AN"].contains(&m.model.as_str()) {
            if m.c > 0.0 {
                specs.push(SensitivityParamSpec3D {
                    param: "c".into(),
                    material_name: Some(m.name.clone()),
                    min_val: (m.c * (1.0 - rel_span)).max(0.0),
                    max_val: m.c * (1.0 + rel_span),
                });
            }
            if m.phi > 0.0 {
                specs.push(SensitivityParamSpec3D {
                    param: "phi".into(),
                    material_name: Some(m.name.clone()),
                    min_val: (m.phi * (1.0 - rel_span)).max(1.0),
                    max_val: (m.phi * (1.0 + rel_span)).min(75.0),
                });
            }
        } else if m.model == "UD" && m.su > 0.0 {
            specs.push(SensitivityParamSpec3D {
                param: "su".into(),
                material_name: Some(m.name.clone()),
                min_val: (m.su * (1.0 - rel_span)).max(1.0),
                max_val: m.su * (1.0 + rel_span),
            });
        }
        specs.push(SensitivityParamSpec3D {
            param: "gamma".into(),
            material_name: Some(m.name.clone()),
            min_val: (m.gamma * 0.88).max(10.0),
            max_val: m.gamma * 1.12,
        });
    }
    if project.analysis.pore_mode == "ru" {
        let r0 = project.analysis.ru;
        specs.push(SensitivityParamSpec3D {
            param: "ru".into(),
            material_name: None,
            min_val: 0.0,
            max_val: 0.6f64.max((r0 * 1.5).max(0.35)),
        });
    }
    specs.push(SensitivityParamSpec3D {
        param: "kh".into(),
        material_name: None,
        min_val: 0.0,
        max_val: (project.analysis.kh + 0.20).max(0.25),
    });
    specs
}

pub fn run_sensitivity_3d(
    project: &Project3D,
    specs: Option<&[SensitivityParamSpec3D]>,
    n_points: usize,
    surface: Option<&SlipSurface>,
    method: Option<&str>,
) -> Result<Vec<SensitivityCurve3D>, String> {
    project.validate(true)?;
    let owned_specs;
    let use_specs = if let Some(s) = specs {
        s
    } else {
        owned_specs = default_sensitivity_specs_3d(project, 0.25);
        &owned_specs
    };
    let n_pts = n_points.max(3);
    let an = project.analysis.clone();
    let use_method = method.map(|s| s.to_string()).unwrap_or_else(|| {
        if an.methods.contains(&project.surface_config.primary_method) {
            project.surface_config.primary_method.clone()
        } else {
            an.methods
                .first()
                .cloned()
                .unwrap_or_else(|| "bishop".into())
        }
    });
    let crit_surf = if let Some(s) = surface {
        s.clone()
    } else {
        run_analysis_3d(project, None, None, None)?.critical_surface
    };
    let fast_model = project.build_model()?.bake_horizon_grids(121, 121);
    let mut curves = Vec::new();
    for sp in use_specs {
        let base_v = get_base_value(project, &sp.param, sp.material_name.as_deref())?;
        let xs: Vec<f64> = (0..n_pts)
            .map(|i| sp.min_val + (sp.max_val - sp.min_val) * i as f64 / (n_pts - 1) as f64)
            .collect();
        let mut ys = vec![f64::NAN; n_pts];
        for (k, &x_val) in xs.iter().enumerate() {
            let mut p_loc = project.clone();
            set_base_value(&mut p_loc, &sp.param, sp.material_name.as_deref(), x_val);
            let cols_k = discretize_columns(
                &fast_model,
                &crit_surf,
                &p_loc.build_materials(),
                &p_loc.build_column_options(None)?,
                Some(&p_loc.material_colors()),
            )
            .map_err(|e| e.to_string())?;
            let res_k = solve_surface_3d(
                &cols_k,
                &use_method,
                an.tolerance,
                an.max_iter,
                an.m_alpha_min,
                &an.gle_interslice,
            );
            if res_k.ok() {
                ys[k] = res_k.fos;
            }
        }
        let valid: Vec<f64> = ys.iter().copied().filter(|v| v.is_finite()).collect();
        let min_f = valid.iter().copied().fold(f64::INFINITY, f64::min);
        let max_f = valid.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        curves.push(SensitivityCurve3D {
            label: sp.label(),
            param: sp.param.clone(),
            material_name: sp.material_name.clone(),
            base_value: base_v,
            values: xs,
            fos_values: ys,
            min_fos: if valid.is_empty() { f64::NAN } else { min_f },
            max_fos: if valid.is_empty() { f64::NAN } else { max_f },
            delta_fos: if valid.is_empty() {
                f64::NAN
            } else {
                max_f - min_f
            },
        });
    }
    curves.sort_by(|a, b| {
        b.delta_fos
            .partial_cmp(&a.delta_fos)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    Ok(curves)
}
