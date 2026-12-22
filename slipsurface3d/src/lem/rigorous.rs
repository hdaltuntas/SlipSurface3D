//! Rigorous 3D Method of Columns solvers (Spencer, GLE/M-P, Cheng & Yip).

use crate::lem::column_grid::ColumnGrid;
use crate::lem::common::{
    check_admissibility, column_state, evaluate_strength, has_nonlinear_material, initial_sigma_n,
    newton2d, solve_1d_root, LEMResult3D,
};
use crate::lem::simplified::{bishop_3d, janbu_simplified_3d};

pub const INTERCOLUMN_FUNCTIONS: [&str; 4] =
    ["constant", "half-sine", "clipped-sine", "trapezoidal"];

pub fn intercolumn_function_3d(kind: &str, xi: &[f64], start: f64, end: f64) -> Vec<f64> {
    match kind {
        "constant" => vec![1.0; xi.len()],
        "half-sine" => xi
            .iter()
            .map(|&t| (std::f64::consts::PI * t).sin())
            .collect(),
        "clipped-sine" => {
            let a0 = start.clamp(0.0, 1.0).asin();
            let a1 = std::f64::consts::PI - end.clamp(0.0, 1.0).asin();
            xi.iter().map(|&t| (a0 + (a1 - a0) * t).sin()).collect()
        }
        "trapezoidal" => xi
            .iter()
            .map(|&t| (t.min(1.0 - t) / 0.25).clamp(0.0, 1.0))
            .collect(),
        _ => vec![1.0; xi.len()],
    }
}

pub fn transverse_force_residual(cols: &ColumnGrid, n_eff: &[f64], fos: f64) -> f64 {
    let scale = cols.total_weight().max(1e-9);
    let mut ft = cols.crack_water_force_t;
    for i in 0..cols.n() {
        let n_tot = n_eff[i] + cols.u[i] * cols.area_base[i];
        let qt_a = if cols.qt_active.len() == cols.n() {
            cols.qt_active[i]
        } else {
            0.0
        };
        let qt_p = if cols.qt_passive.len() == cols.n() {
            cols.qt_passive[i]
        } else {
            0.0
        };
        ft += n_tot * cols.nt[i] + qt_a + qt_p / fos.max(1e-6);
    }
    ft / scale
}

fn build_gle_strips(
    cols: &ColumnGrid,
    interslice: &str,
    f_start: f64,
    f_end: f64,
) -> (Vec<Vec<usize>>, Vec<f64>, Vec<f64>) {
    let psi = cols.azimuth_deg.to_radians();
    let (sx, sy) = (psi.cos().abs(), psi.sin().abs());
    let ds_col = (cols.dx * sx + cols.dy * sy).max(1e-6);
    let s_min = cols.s.iter().copied().fold(f64::INFINITY, f64::min);
    let s_max = cols.s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let s_up = s_min - 0.5 * ds_col;
    let s_dn = s_max + 0.5 * ds_col;
    let s_span = (s_dn - s_up).max(1e-6);
    let xi_l: Vec<f64> = cols
        .s
        .iter()
        .map(|&s| ((s - 0.5 * ds_col - s_up) / s_span).clamp(0.0, 1.0))
        .collect();
    let xi_r: Vec<f64> = cols
        .s
        .iter()
        .map(|&s| ((s + 0.5 * ds_col - s_up) / s_span).clamp(0.0, 1.0))
        .collect();
    let f_l = intercolumn_function_3d(interslice, &xi_l, f_start, f_end);
    let f_r = intercolumn_function_3d(interslice, &xi_r, f_start, f_end);

    let mut keys: Vec<i64> = Vec::with_capacity(cols.n());
    if sy < 1e-6 {
        keys.extend(cols.iy.iter().map(|&v| v as i64));
    } else if sx < 1e-6 {
        keys.extend(cols.ix.iter().map(|&v| v as i64));
    } else {
        let dt_bin = ((cols.dx * sy).powi(2) + (cols.dy * sx).powi(2))
            .sqrt()
            .max(1e-6);
        let t_min = cols.t.iter().copied().fold(f64::INFINITY, f64::min);
        keys.extend(
            cols.t
                .iter()
                .map(|&t| ((t - t_min) / dt_bin).round() as i64),
        );
    }
    let mut unique: Vec<i64> = keys.clone();
    unique.sort_unstable();
    unique.dedup();
    let mut strips = Vec::new();
    for key in unique {
        let mut idx: Vec<usize> = (0..cols.n()).filter(|&i| keys[i] == key).collect();
        idx.sort_by(|&a, &b| {
            cols.s[a]
                .partial_cmp(&cols.s[b])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        strips.push(idx);
    }
    (strips, f_l, f_r)
}

pub struct GleState {
    pub n_eff: Vec<f64>,
    pub s_mob: Vec<f64>,
    pub ma: Vec<f64>,
    pub sigma_n_eff: Vec<f64>,
    pub force_res: f64,
    pub moment_res: f64,
}

#[allow(clippy::too_many_arguments)]
fn gle_column_state(
    cols: &ColumnGrid,
    fos: f64,
    lam: f64,
    c_arr: &[f64],
    tp_arr: &[f64],
    strips: &[Vec<usize>],
    f_l: &[f64],
    f_r: &[f64],
) -> GleState {
    let n = cols.n();
    let inv_f = 1.0 / fos;
    let wv = cols.wv();
    let fh = cols.fh();
    let mut v_down = vec![0.0; n];
    let mut h_down = vec![0.0; n];
    let mut u_force = vec![0.0; n];
    let mut c_force = vec![0.0; n];
    let mut ma0 = vec![0.0; n];
    let mut a_l = vec![0.0; n];
    let mut a_r = vec![0.0; n];
    let mut ma_eff = vec![0.0; n];
    let mut k_fac = vec![0.0; n];
    let mut p0 = vec![0.0; n];
    let mut den = vec![0.0; n];
    let mut rec_a = vec![0.0; n];
    let mut rec_b = vec![0.0; n];
    for i in 0..n {
        v_down[i] = wv[i] - (cols.qz_active[i] + cols.qz_passive[i] * inv_f);
        h_down[i] = fh[i] + cols.qs_active[i] + cols.qs_passive[i] * inv_f;
        u_force[i] = cols.u[i] * cols.area_base[i];
        c_force[i] = c_arr[i] * cols.area_base[i];
        ma0[i] = cols.nz[i] + cols.sin_alpha_s[i] * tp_arr[i] * inv_f;
        a_l[i] = lam * f_l[i];
        a_r[i] = lam * f_r[i];
        ma_eff[i] = (cols.nz[i] - a_r[i] * cols.ns[i])
            + (cols.sin_alpha_s[i] + a_r[i] * cols.cos_alpha_s[i]) * tp_arr[i] * inv_f;
    }
    if ma0.iter().any(|v| v.abs() < 1e-9) || ma_eff.iter().any(|v| v.abs() < 1e-9) {
        return GleState {
            n_eff: vec![f64::NAN; n],
            s_mob: vec![f64::NAN; n],
            ma: ma_eff,
            sigma_n_eff: vec![f64::NAN; n],
            force_res: f64::NAN,
            moment_res: f64::NAN,
        };
    }
    for i in 0..n {
        k_fac[i] = tp_arr[i] * cols.cos_alpha_s[i] * inv_f - cols.ns[i];
        p0[i] = (v_down[i] - u_force[i] * cols.nz[i] - c_force[i] * cols.sin_alpha_s[i] * inv_f)
            / ma0[i];
        den[i] = 1.0 + k_fac[i] * a_r[i] / ma0[i];
    }
    if den.iter().any(|v| v.abs() < 1e-9) {
        return GleState {
            n_eff: vec![f64::NAN; n],
            s_mob: vec![f64::NAN; n],
            ma: ma_eff,
            sigma_n_eff: vec![f64::NAN; n],
            force_res: f64::NAN,
            moment_res: f64::NAN,
        };
    }
    for i in 0..n {
        rec_a[i] = (1.0 + k_fac[i] * a_l[i] / ma0[i]) / den[i];
        rec_b[i] = (c_force[i] * cols.cos_alpha_s[i] * inv_f - u_force[i] * cols.ns[i] - h_down[i]
            + k_fac[i] * p0[i])
            / den[i];
    }
    let mut n_eff = vec![0.0; n];
    let mut e_free_sum = 0.0;
    let n_strips = strips.len().max(1) as f64;
    let e_uphill = -cols.crack_water_force_s / n_strips;
    for strip in strips {
        let mut e_prev = e_uphill;
        for &idx in strip {
            let e_cur = rec_a[idx] * e_prev + rec_b[idx];
            n_eff[idx] = p0[idx] + (a_l[idx] * e_prev - a_r[idx] * e_cur) / ma0[idx];
            e_prev = e_cur;
        }
        e_free_sum += e_prev;
    }
    if n_eff.iter().any(|v| !v.is_finite()) {
        return GleState {
            n_eff: vec![f64::NAN; n],
            s_mob: vec![f64::NAN; n],
            ma: ma_eff,
            sigma_n_eff: vec![f64::NAN; n],
            force_res: f64::NAN,
            moment_res: f64::NAN,
        };
    }
    let mut s_mob = vec![0.0; n];
    let mut sigma_n_eff = vec![0.0; n];
    let mut s_avail = vec![0.0; n];
    let mut n_tot = vec![0.0; n];
    for i in 0..n {
        n_tot[i] = n_eff[i] + u_force[i];
        s_avail[i] = c_force[i] + n_eff[i] * tp_arr[i];
        s_mob[i] = s_avail[i] * inv_f;
        sigma_n_eff[i] = n_eff[i] / cols.area_base[i];
    }
    let scale_f = cols.total_weight().max(1e-9);
    let force_res = e_free_sum * (1.0 + lam * lam).sqrt() / scale_f;
    let mut m_resist = 0.0;
    let mut m_drive = 0.0;
    let mut r_abs = 0.0;
    for i in 0..n {
        let ds = cols.sc - cols.s[i];
        let dz = cols.zc - cols.z_base[i];
        let r_arm = dz * cols.cos_alpha_s[i] + ds * cols.sin_alpha_s[i];
        let e_norm = dz * cols.ns[i] - ds * cols.nz[i];
        m_resist += s_mob[i] * r_arm;
        m_drive += wv[i] * ds
            + fh[i] * (cols.zc - cols.z_cg[i])
            + cols.ms_active[i]
            + cols.ms_passive[i] * inv_f
            + n_tot[i] * e_norm;
        r_abs += r_arm.abs();
    }
    m_drive += cols.crack_water_moment;
    let s_min = cols.s.iter().copied().fold(f64::INFINITY, f64::min);
    let s_max = cols.s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let l_char = 1.0f64.max(s_max - s_min).max(r_abs / n as f64);
    let moment_res = (m_resist - m_drive) / (scale_f * l_char);
    GleState {
        n_eff,
        s_mob,
        ma: ma_eff,
        sigma_n_eff,
        force_res,
        moment_res,
    }
}

fn solve_coupled<F>(
    residual: F,
    f_seed: f64,
    lam_seeds: &[f64],
    res_tol: f64,
    lambda_limit: f64,
) -> (Option<(f64, f64)>, usize)
where
    F: Fn(f64, f64) -> (f64, f64),
{
    let mut iters = 0usize;
    for &lam_init in lam_seeds {
        if let Some(sol) = newton2d(&residual, [f_seed, lam_init], 1e-9, 60, lambda_limit) {
            iters += 30;
            let (fr, mr) = residual(sol[0], sol[1]);
            if sol[0] > 0.02
                && sol[1].abs() <= lambda_limit
                && fr.is_finite()
                && mr.is_finite()
                && fr.abs().max(mr.abs()) <= res_tol
            {
                return (Some((sol[0], sol[1])), iters);
            }
        }
    }
    (None, iters)
}

#[allow(clippy::too_many_arguments)]
pub fn spencer_3d(
    cols: &ColumnGrid,
    tolerance: f64,
    max_iter: usize,
    m_alpha_min: f64,
) -> LEMResult3D {
    let b_res = bishop_3d(cols, tolerance, max_iter, m_alpha_min);
    let j_res = janbu_simplified_3d(cols, tolerance, max_iter, m_alpha_min);
    let (f_seed, mut sigma_n) = if b_res.ok() && b_res.sigma_n_eff.is_some() {
        (b_res.fos, b_res.sigma_n_eff.clone().unwrap())
    } else if j_res.ok() && j_res.sigma_n_eff.is_some() {
        (j_res.fos, j_res.sigma_n_eff.clone().unwrap())
    } else {
        (1.2, initial_sigma_n(cols))
    };
    let nonlinear = has_nonlinear_material(cols);
    let n = cols.n();
    let mut fos = f_seed;
    let mut lam = 0.0;
    let mut total_iters = 0usize;
    let mut converged = false;
    let res_tol = (tolerance * 0.05).max(1e-6).min(1e-4);
    let mut c_arr = Vec::new();
    let mut tp_arr = Vec::new();
    let outer_max = if nonlinear { max_iter } else { 2 };
    for outer in 1..=outer_max {
        let ev = evaluate_strength(cols, &sigma_n);
        c_arr = ev.0;
        tp_arr = ev.1;
        let c_loc = c_arr.clone();
        let tp_loc = tp_arr.clone();
        let residual = |f_v: f64, l_v: f64| -> (f64, f64) {
            if f_v <= 0.02 || l_v.abs() > 2.5 {
                return (1e3, 1e3);
            }
            let st = column_state(cols, f_v, l_v, &c_loc, &tp_loc);
            if !st.force_res.is_finite()
                || !st.moment_res.is_finite()
                || st.ma.iter().copied().fold(f64::INFINITY, f64::min) <= 0.02
            {
                return (1e3, 1e3);
            }
            (st.force_res, st.moment_res)
        };
        let (mut solved, seed_iters) = solve_coupled(
            &residual,
            fos,
            &[lam, 0.08, -0.08, 0.20, -0.20, 0.40, -0.40],
            res_tol,
            2.0,
        );
        total_iters += seed_iters;

        if solved.is_none() {
            let lam_grid: Vec<f64> = (0..45).map(|i| -0.85 + 1.70 * i as f64 / 44.0).collect();
            let mut fm_vals = vec![f64::NAN; lam_grid.len()];
            let mut rf_vals = vec![f64::NAN; lam_grid.len()];
            for (idx, &l_try) in lam_grid.iter().enumerate() {
                let m_only = |f_try: f64| -> f64 {
                    let st = column_state(cols, f_try, l_try, &c_arr, &tp_arr);
                    if !st.moment_res.is_finite()
                        || st.ma.iter().copied().fold(f64::INFINITY, f64::min) <= 0.02
                    {
                        return f64::NAN;
                    }
                    st.moment_res
                };
                let (fm_k, it_k) = solve_1d_root(m_only, fos, 1e-5, None::<fn(f64) -> bool>);
                total_iters += it_k;
                if fm_k.is_finite() {
                    let st = column_state(cols, fm_k, l_try, &c_arr, &tp_arr);
                    if st.force_res.is_finite()
                        && st.ma.iter().copied().fold(f64::INFINITY, f64::min) > 0.02
                    {
                        fm_vals[idx] = fm_k;
                        rf_vals[idx] = st.force_res;
                    }
                }
            }
            let mut brackets: Vec<(f64, usize)> = Vec::new();
            for k in 0..lam_grid.len() - 1 {
                if rf_vals[k].is_finite()
                    && rf_vals[k + 1].is_finite()
                    && rf_vals[k] * rf_vals[k + 1] <= 0.0
                {
                    brackets.push((0.5 * (lam_grid[k] + lam_grid[k + 1]).abs(), k));
                }
            }
            brackets.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
            for (_, k) in brackets {
                let l_mid = 0.5 * (lam_grid[k] + lam_grid[k + 1]);
                let f_mid = 0.5 * (fm_vals[k] + fm_vals[k + 1]);
                if let Some(sol) = newton2d(&residual, [f_mid, l_mid], 1e-10, 80, 2.0) {
                    total_iters += 40;
                    let (fr, mr) = residual(sol[0], sol[1]);
                    if sol[0] > 0.02
                        && sol[1].abs() <= 2.0
                        && fr.is_finite()
                        && mr.is_finite()
                        && fr.abs().max(mr.abs()) <= res_tol
                    {
                        solved = Some((sol[0], sol[1]));
                        break;
                    }
                }
            }
        }
        let Some((f_new, l_new)) = solved else {
            return LEMResult3D::nan(
                "spencer",
                cols.azimuth_deg,
                "3D Spencer coupled force-moment equilibrium did not converge.",
            );
        };
        let st = column_state(cols, f_new, l_new, &c_arr, &tp_arr);
        let sn_pos: Vec<f64> = st.sigma_n_eff.iter().map(|v| v.max(0.0)).collect();
        let prev_fos = fos;
        fos = f_new;
        lam = l_new;
        let sn_mean = sn_pos.iter().sum::<f64>() / n as f64;
        let sn_tol = 1e-2f64.max(tolerance * sn_mean);
        let max_diff = (0..n)
            .map(|i| (sn_pos[i] - sigma_n[i]).abs())
            .fold(0.0, f64::max);
        if !nonlinear || (outer >= 2 && (fos - prev_fos).abs() <= tolerance && max_diff <= sn_tol) {
            converged = true;
            break;
        }
        for i in 0..n {
            sigma_n[i] = 0.5 * sigma_n[i] + 0.5 * sn_pos[i];
        }
    }
    if !converged {
        return LEMResult3D::nan(
            "spencer",
            cols.azimuth_deg,
            "3D Spencer nonlinear strength loop exceeded max_iter.",
        );
    }
    let st = column_state(cols, fos, lam, &c_arr, &tp_arr);
    let mut s_avail = vec![0.0; n];
    let mut tau = vec![0.0; n];
    let mut c_force = vec![0.0; n];
    for i in 0..n {
        s_avail[i] = c_arr[i] * cols.area_base[i] + st.n_eff[i] * tp_arr[i];
        tau[i] = st.s_mob[i] / cols.area_base[i];
        c_force[i] = c_arr[i] * cols.area_base[i];
    }
    let res = LEMResult3D {
        fos,
        method: "spencer".into(),
        converged: true,
        iterations: total_iters,
        azimuth_deg: cols.azimuth_deg,
        lam: -lam,
        force_residual: st.force_res,
        moment_residual: st.moment_res,
        transverse_residual: transverse_force_residual(cols, &st.n_eff, fos),
        base_normal_eff: Some(st.n_eff.clone()),
        sigma_n_eff: Some(st.sigma_n_eff.clone()),
        base_shear_mob: Some(st.s_mob.clone()),
        tau_mob: Some(tau),
        ..Default::default()
    };
    check_admissibility(
        res,
        cols,
        &st.ma,
        &s_avail,
        &st.n_eff,
        &c_force,
        m_alpha_min,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gle_mp_3d(
    cols: &ColumnGrid,
    tolerance: f64,
    max_iter: usize,
    m_alpha_min: f64,
    interslice: &str,
) -> LEMResult3D {
    if interslice == "constant" {
        let mut sp = spencer_3d(cols, tolerance, max_iter, m_alpha_min);
        sp.method = "gle_mp".into();
        sp.interslice_func = "constant".into();
        return sp;
    }
    let (strips, f_l, f_r) = build_gle_strips(cols, interslice, 0.5, 0.5);
    let b_res = bishop_3d(cols, tolerance, max_iter, m_alpha_min);
    let j_res = janbu_simplified_3d(cols, tolerance, max_iter, m_alpha_min);
    let (f_seed, mut sigma_n) = if b_res.ok() && b_res.sigma_n_eff.is_some() {
        (b_res.fos, b_res.sigma_n_eff.clone().unwrap())
    } else if j_res.ok() && j_res.sigma_n_eff.is_some() {
        (j_res.fos, j_res.sigma_n_eff.clone().unwrap())
    } else {
        (1.2, initial_sigma_n(cols))
    };
    let nonlinear = has_nonlinear_material(cols);
    let n = cols.n();
    let mut fos = f_seed;
    let mut lam = 0.0;
    let mut total_iters = 0usize;
    let mut converged = false;
    let res_tol = (tolerance * 0.05).max(1e-6).min(1e-4);
    let mut c_arr = Vec::new();
    let mut tp_arr = Vec::new();
    let outer_max = if nonlinear { max_iter } else { 2 };
    for outer in 1..=outer_max {
        let ev = evaluate_strength(cols, &sigma_n);
        c_arr = ev.0;
        tp_arr = ev.1;
        let c_loc = c_arr.clone();
        let tp_loc = tp_arr.clone();
        let residual = |f_v: f64, l_v: f64| -> (f64, f64) {
            if f_v <= 0.02 || l_v.abs() > 3.0 {
                return (1e3, 1e3);
            }
            let st = gle_column_state(cols, f_v, l_v, &c_loc, &tp_loc, &strips, &f_l, &f_r);
            if !st.force_res.is_finite()
                || !st.moment_res.is_finite()
                || st.ma.iter().copied().fold(f64::INFINITY, f64::min) <= 0.02
            {
                return (1e3, 1e3);
            }
            (st.force_res, st.moment_res)
        };
        let (mut solved, seed_iters) = solve_coupled(
            &residual,
            fos,
            &[lam, 0.10, -0.10, 0.25, -0.25, 0.50, -0.50],
            res_tol,
            2.5,
        );
        total_iters += seed_iters;
        if solved.is_none() {
            let lam_grid: Vec<f64> = (0..45).map(|i| -1.1 + 2.2 * i as f64 / 44.0).collect();
            let mut fm_vals = vec![f64::NAN; lam_grid.len()];
            let mut rf_vals = vec![f64::NAN; lam_grid.len()];
            for (idx, &l_try) in lam_grid.iter().enumerate() {
                let m_only = |f_try: f64| -> f64 {
                    let st =
                        gle_column_state(cols, f_try, l_try, &c_arr, &tp_arr, &strips, &f_l, &f_r);
                    if !st.moment_res.is_finite()
                        || st.ma.iter().copied().fold(f64::INFINITY, f64::min) <= 0.02
                    {
                        return f64::NAN;
                    }
                    st.moment_res
                };
                let (fm_k, it_k) = solve_1d_root(m_only, fos, 1e-5, None::<fn(f64) -> bool>);
                total_iters += it_k;
                if fm_k.is_finite() {
                    let st =
                        gle_column_state(cols, fm_k, l_try, &c_arr, &tp_arr, &strips, &f_l, &f_r);
                    if st.force_res.is_finite()
                        && st.ma.iter().copied().fold(f64::INFINITY, f64::min) > 0.02
                    {
                        fm_vals[idx] = fm_k;
                        rf_vals[idx] = st.force_res;
                    }
                }
            }
            let mut brackets: Vec<(f64, usize)> = Vec::new();
            for k in 0..lam_grid.len() - 1 {
                if rf_vals[k].is_finite()
                    && rf_vals[k + 1].is_finite()
                    && rf_vals[k] * rf_vals[k + 1] <= 0.0
                {
                    brackets.push((0.5 * (lam_grid[k] + lam_grid[k + 1]).abs(), k));
                }
            }
            brackets.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
            for (_, k) in brackets {
                let l_mid = 0.5 * (lam_grid[k] + lam_grid[k + 1]);
                let f_mid = 0.5 * (fm_vals[k] + fm_vals[k + 1]);
                if let Some(sol) = newton2d(&residual, [f_mid, l_mid], 1e-10, 80, 2.5) {
                    total_iters += 40;
                    let (fr, mr) = residual(sol[0], sol[1]);
                    if sol[0] > 0.02
                        && sol[1].abs() <= 2.5
                        && fr.is_finite()
                        && mr.is_finite()
                        && fr.abs().max(mr.abs()) <= res_tol
                    {
                        solved = Some((sol[0], sol[1]));
                        break;
                    }
                }
            }
        }
        let Some((f_new, l_new)) = solved else {
            return LEMResult3D::nan(
                "gle_mp",
                cols.azimuth_deg,
                &format!(
                    "3D GLE ({interslice}) coupled force-moment equilibrium did not converge."
                ),
            );
        };
        let st = gle_column_state(cols, f_new, l_new, &c_arr, &tp_arr, &strips, &f_l, &f_r);
        let sn_pos: Vec<f64> = st.sigma_n_eff.iter().map(|v| v.max(0.0)).collect();
        let prev_fos = fos;
        fos = f_new;
        lam = l_new;
        let sn_mean = sn_pos.iter().sum::<f64>() / n as f64;
        let sn_tol = 1e-2f64.max(tolerance * sn_mean);
        let max_diff = (0..n)
            .map(|i| (sn_pos[i] - sigma_n[i]).abs())
            .fold(0.0, f64::max);
        if !nonlinear || (outer >= 2 && (fos - prev_fos).abs() <= tolerance && max_diff <= sn_tol) {
            converged = true;
            break;
        }
        for i in 0..n {
            sigma_n[i] = 0.5 * sigma_n[i] + 0.5 * sn_pos[i];
        }
    }
    if !converged {
        return LEMResult3D::nan(
            "gle_mp",
            cols.azimuth_deg,
            &format!("3D GLE ({interslice}) nonlinear strength loop exceeded max_iter."),
        );
    }
    let st = gle_column_state(cols, fos, lam, &c_arr, &tp_arr, &strips, &f_l, &f_r);
    let mut s_avail = vec![0.0; n];
    let mut tau = vec![0.0; n];
    let mut c_force = vec![0.0; n];
    for i in 0..n {
        s_avail[i] = c_arr[i] * cols.area_base[i] + st.n_eff[i] * tp_arr[i];
        tau[i] = st.s_mob[i] / cols.area_base[i];
        c_force[i] = c_arr[i] * cols.area_base[i];
    }
    let res = LEMResult3D {
        fos,
        method: "gle_mp".into(),
        converged: true,
        iterations: total_iters,
        azimuth_deg: cols.azimuth_deg,
        lam: -lam,
        force_residual: st.force_res,
        moment_residual: st.moment_res,
        transverse_residual: transverse_force_residual(cols, &st.n_eff, fos),
        interslice_func: interslice.to_string(),
        base_normal_eff: Some(st.n_eff.clone()),
        sigma_n_eff: Some(st.sigma_n_eff.clone()),
        base_shear_mob: Some(st.s_mob.clone()),
        tau_mob: Some(tau),
        ..Default::default()
    };
    check_admissibility(
        res,
        cols,
        &st.ma,
        &s_avail,
        &st.n_eff,
        &c_force,
        m_alpha_min,
    )
}

pub fn cheng_yip_3d(
    cols: &ColumnGrid,
    tolerance: f64,
    max_iter: usize,
    m_alpha_min: f64,
    interslice: &str,
) -> LEMResult3D {
    let base_az = cols.azimuth_deg;
    let r0 = gle_mp_3d(cols, tolerance, max_iter, m_alpha_min, interslice);
    if r0.ok() && r0.transverse_residual.abs() <= tolerance.max(5e-4) {
        let mut r = r0;
        r.method = "cheng_yip".into();
        return r;
    }
    let total_iters = std::cell::Cell::new(r0.iterations);
    let mut best: Option<(f64, LEMResult3D)> = if r0.ok() {
        Some((r0.transverse_residual.abs(), r0))
    } else {
        None
    };
    let base_c = cols.clone();
    let mut eval_delta = |d_az: f64| -> f64 {
        let c_rot = if d_az.abs() < 1e-9 {
            base_c.clone()
        } else {
            base_c.reproject_azimuth(base_az + d_az)
        };
        let res_d = gle_mp_3d(&c_rot, tolerance, max_iter, m_alpha_min, interslice);
        total_iters.set(total_iters.get() + res_d.iterations.max(1));
        if !res_d.ok() {
            return f64::NAN;
        }
        let rt = res_d.transverse_residual;
        if best.as_ref().map(|(b, _)| rt.abs() < *b).unwrap_or(true) {
            let mut rr = res_d.clone();
            rr.method = "cheng_yip".into();
            best = Some((rt.abs(), rr));
        }
        rt
    };
    let deltas: Vec<f64> = (0..21).map(|i| -75.0 + 150.0 * i as f64 / 20.0).collect();
    let rt_vals: Vec<f64> = deltas.iter().map(|&d| eval_delta(d)).collect();
    let mut brackets: Vec<(f64, usize)> = Vec::new();
    for k in 0..deltas.len() - 1 {
        if rt_vals[k].is_finite()
            && rt_vals[k + 1].is_finite()
            && rt_vals[k] * rt_vals[k + 1] <= 0.0
        {
            brackets.push((0.5 * (deltas[k] + deltas[k + 1]).abs(), k));
        }
    }
    brackets.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    for (_, k) in brackets {
        let mut lo = deltas[k];
        let mut hi = deltas[k + 1];
        let mut flo = eval_delta(lo);
        let mut fhi = eval_delta(hi);
        if !flo.is_finite() || !fhi.is_finite() || flo * fhi > 0.0 {
            continue;
        }
        let mut d_star = 0.5 * (lo + hi);
        for _ in 0..25 {
            let mid = 0.5 * (lo + hi);
            let fm = eval_delta(mid);
            d_star = mid;
            if !fm.is_finite() {
                break;
            }
            if fm.abs() < 1e-6 {
                break;
            }
            if flo * fm <= 0.0 {
                hi = mid;
                fhi = fm;
            } else {
                lo = mid;
                flo = fm;
            }
        }
        let c_final = cols.reproject_azimuth(base_az + d_star);
        let mut r_final = gle_mp_3d(&c_final, tolerance, max_iter, m_alpha_min, interslice);
        r_final.method = "cheng_yip".into();
        r_final.iterations += total_iters.get();
        if r_final.ok() && r_final.transverse_residual.abs() <= 5e-3 {
            return r_final;
        }
    }
    if let Some((b, mut out)) = best {
        if b <= 1e-2 {
            out.method = "cheng_yip".into();
            out.iterations = total_iters.get();
            return out;
        }
    }
    LEMResult3D::nan(
        "cheng_yip",
        base_az,
        "3D Cheng & Yip transverse + longitudinal force-moment equilibrium did not converge.",
    )
}
