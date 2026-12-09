//! 3D pseudo-static critical yield acceleration (k_y) and Newmark displacement.

use crate::analysis::run_analysis_3d;
use crate::geometry::surfaces::SlipSurface;
use crate::lem::columns::discretize_columns;
use crate::lem::solve_surface_3d;
use crate::project_model::Project3D;

pub const G_ACCEL_MPS2: f64 = 9.80665;

#[derive(Clone, Debug)]
pub struct YieldAccelerationResult3D {
    pub ky_g: f64,
    pub static_fos: f64,
    pub fos_at_ky: f64,
    pub converged: bool,
    pub iterations: usize,
    pub method: String,
    pub message: String,
}

#[derive(Clone, Debug)]
pub struct NewmarkResult3D {
    pub ky_g: f64,
    pub pga_g: f64,
    pub mw: f64,
    pub jibson_2007_median_cm: f64,
    pub jibson_2007_p16_cm: f64,
    pub jibson_2007_p84_cm: f64,
    pub ambraseys_menu_cm: f64,
    pub time_history_cm: Option<f64>,
}

pub fn find_yield_acceleration_3d(
    project: &Project3D,
    surface: Option<&SlipSurface>,
    method: Option<&str>,
    kh_max: f64,
    tol: f64,
) -> Result<YieldAccelerationResult3D, String> {
    project.validate(true)?;
    let an = &project.analysis;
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
    let mut p_stat = project.clone();
    p_stat.analysis.kh = 0.0;
    let crit_surf = if let Some(s) = surface {
        s.clone()
    } else {
        run_analysis_3d(&p_stat, None, None, None)?.critical_surface
    };
    let mdl = p_stat.build_model()?;
    let materials = p_stat.build_materials();
    let opts = p_stat.build_column_options(Some(0.0))?;
    let base_cols = discretize_columns(
        &mdl,
        &crit_surf,
        &materials,
        &opts,
        Some(&p_stat.material_colors()),
    )
    .map_err(|e| e.to_string())?;
    let mut evals = 0usize;
    let mut fos_at = |kh_val: f64| -> f64 {
        evals += 1;
        let mut c_loc = base_cols.clone();
        c_loc.kh = kh_val;
        let res = solve_surface_3d(
            &c_loc,
            &use_method,
            an.tolerance.min(tol * 0.5),
            an.max_iter,
            an.m_alpha_min,
            &an.gle_interslice,
        );
        if res.ok() {
            res.fos
        } else {
            f64::NAN
        }
    };
    let f0 = fos_at(0.0);
    if !f0.is_finite() {
        return Ok(YieldAccelerationResult3D {
            ky_g: f64::NAN,
            static_fos: f64::NAN,
            fos_at_ky: f64::NAN,
            converged: false,
            iterations: evals,
            method: use_method,
            message: "Static (kh=0) 3D equilibrium did not converge.".into(),
        });
    }
    if f0 <= 1.0 {
        return Ok(YieldAccelerationResult3D {
            ky_g: 0.0,
            static_fos: f0,
            fos_at_ky: f0,
            converged: true,
            iterations: evals,
            method: use_method,
            message: "Slope is already at or below limit equilibrium under static conditions (FoS <= 1.0).".into(),
        });
    }
    let mut grid: Vec<f64> = (0..13).map(|i| 0.02 + 0.48 * i as f64 / 12.0).collect();
    grid.extend((0..10).map(|i| 0.60 + (kh_max - 0.60) * i as f64 / 9.0));
    let mut lo_kh = 0.0;
    let mut hi_kh: Option<f64> = None;
    let mut last_valid = 0.0;
    for kh_try in grid {
        let fk = fos_at(kh_try);
        if fk.is_finite() {
            if fk <= 1.0 {
                hi_kh = Some(kh_try);
                break;
            }
            lo_kh = kh_try;
            last_valid = kh_try;
        } else {
            for i in 1..12 {
                let sub = last_valid + (kh_try - last_valid) * i as f64 / 12.0;
                let f_sub = fos_at(sub);
                if f_sub.is_finite() {
                    if f_sub <= 1.0 {
                        hi_kh = Some(sub);
                        break;
                    }
                    lo_kh = sub;
                }
            }
            if hi_kh.is_some() {
                break;
            }
        }
    }
    let Some(hi) = hi_kh else {
        return Ok(YieldAccelerationResult3D {
            ky_g: f64::NAN,
            static_fos: f0,
            fos_at_ky: f64::NAN,
            converged: false,
            iterations: evals,
            method: use_method,
            message: format!(
                "FoS remained > 1.0 up to kh_max = {kh_max:.2} g (or solver stalled)."
            ),
        });
    };
    // Bisection on FoS(kh) - 1 = 0.
    let mut lo = lo_kh;
    let mut hi = hi;
    let mut flo = fos_at(lo) - 1.0;
    let mut fhi = fos_at(hi) - 1.0;
    let mut ky = 0.5 * (lo + hi);
    for _ in 0..50 {
        ky = 0.5 * (lo + hi);
        let fm = {
            let v = fos_at(ky);
            if v.is_finite() {
                v - 1.0
            } else {
                -0.25
            }
        };
        if fm.abs() <= tol || (hi - lo) < tol {
            break;
        }
        if flo * fm <= 0.0 {
            hi = ky;
            fhi = fm;
        } else {
            lo = ky;
            flo = fm;
        }
    }
    let f_star = fos_at(ky);
    let converged = f_star.is_finite() && (f_star - 1.0).abs() <= 5e-3;
    let _ = fhi;
    Ok(YieldAccelerationResult3D {
        ky_g: ky,
        static_fos: f0,
        fos_at_ky: f_star,
        converged,
        iterations: evals,
        method: use_method,
        message: if converged {
            "Converged.".into()
        } else {
            "Did not fully converge.".into()
        },
    })
}

pub fn integrate_newmark_accelerogram(
    time_s: &[f64],
    accel_g: &[f64],
    ky_g: f64,
    both_polarities: bool,
) -> Result<f64, String> {
    if time_s.len() != accel_g.len() || time_s.len() < 2 {
        return Err(
            "Accelerogram requires matching 1D time_s and accel_g arrays of length >= 2.".into(),
        );
    }
    if ky_g <= 0.0 {
        return Ok(f64::INFINITY);
    }
    let integrate_one = |acc_g: &[f64], sign: f64| -> f64 {
        let mut vel = 0.0f64;
        let mut disp = 0.0f64;
        for i in 0..time_s.len() - 1 {
            let dt = time_s[i + 1] - time_s[i];
            if dt <= 0.0 {
                continue;
            }
            let a0 = (sign * acc_g[i] - ky_g) * G_ACCEL_MPS2;
            let a1 = (sign * acc_g[i + 1] - ky_g) * G_ACCEL_MPS2;
            let a_avg = 0.5 * (a0 + a1);
            if vel <= 0.0 && a0 <= 0.0 && a1 <= 0.0 {
                continue;
            }
            let v_next = vel + a_avg * dt;
            if v_next > 0.0 {
                disp += (vel * dt + 0.5 * a_avg * dt * dt).max(0.0);
                vel = v_next;
            } else {
                if vel > 0.0 && a_avg < 0.0 {
                    let dt_stop = dt.min(-vel / a_avg);
                    disp += (0.5 * vel * dt_stop).max(0.0);
                }
                vel = 0.0;
            }
        }
        disp * 100.0
    };
    let d_pos = integrate_one(accel_g, 1.0);
    if !both_polarities {
        return Ok(d_pos);
    }
    Ok(d_pos.max(integrate_one(accel_g, -1.0)))
}

pub fn estimate_newmark_displacement_3d(
    ky_g: f64,
    pga_g: f64,
    mw: f64,
    accel_time_s: Option<&[f64]>,
    accel_g: Option<&[f64]>,
) -> Result<NewmarkResult3D, String> {
    if pga_g <= 0.0 {
        return Err("Require peak ground acceleration pga_g > 0.".into());
    }
    if ky_g <= 0.0 {
        return Ok(NewmarkResult3D {
            ky_g,
            pga_g,
            mw,
            jibson_2007_median_cm: f64::INFINITY,
            jibson_2007_p16_cm: f64::INFINITY,
            jibson_2007_p84_cm: f64::INFINITY,
            ambraseys_menu_cm: f64::INFINITY,
            time_history_cm: if accel_time_s.is_some() {
                Some(f64::INFINITY)
            } else {
                None
            },
        });
    }
    let th_cm = match (accel_time_s, accel_g) {
        (Some(t), Some(a)) => Some(integrate_newmark_accelerogram(t, a, ky_g, true)?),
        _ => None,
    };
    let ratio = ky_g / pga_g;
    if ratio >= 1.0 {
        return Ok(NewmarkResult3D {
            ky_g,
            pga_g,
            mw,
            jibson_2007_median_cm: 0.0,
            jibson_2007_p16_cm: 0.0,
            jibson_2007_p84_cm: 0.0,
            ambraseys_menu_cm: 0.0,
            time_history_cm: Some(th_cm.unwrap_or(0.0)),
        });
    }
    let log_jib = -2.710 + (((1.0 - ratio).powf(2.335)) * ratio.powf(-1.478)).log10() + 0.424 * mw;
    let sigma = 0.454;
    let jib_med = 10f64.powf(log_jib);
    let log_amb = 0.90 + (((1.0 - ratio).powf(2.53)) * ratio.powf(-1.09)).log10();
    Ok(NewmarkResult3D {
        ky_g,
        pga_g,
        mw,
        jibson_2007_median_cm: jib_med,
        jibson_2007_p16_cm: 10f64.powf(log_jib - sigma),
        jibson_2007_p84_cm: 10f64.powf(log_jib + sigma),
        ambraseys_menu_cm: 10f64.powf(log_amb),
        time_history_cm: th_cm,
    })
}
