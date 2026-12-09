//! Simplified 3D Method of Columns solvers (Ordinary, Bishop, Janbu).

use crate::lem::column_grid::ColumnGrid;
use crate::lem::common::{
    check_admissibility, column_state, evaluate_strength, has_nonlinear_material, initial_sigma_n,
    solve_1d_root, LEMResult3D,
};

pub fn ordinary_3d(
    cols: &ColumnGrid,
    tolerance: f64,
    max_iter: usize,
    m_alpha_min: f64,
) -> LEMResult3D {
    let mut sigma_n = initial_sigma_n(cols);
    let nonlinear = has_nonlinear_material(cols);
    let n = cols.n();
    let mut ds = vec![0.0; n];
    let mut dz = vec![0.0; n];
    let mut r_arm = vec![0.0; n];
    let mut e_norm = vec![0.0; n];
    for i in 0..n {
        ds[i] = cols.sc - cols.s[i];
        dz[i] = cols.zc - cols.z_base[i];
        r_arm[i] = dz[i] * cols.cos_alpha_s[i] + ds[i] * cols.sin_alpha_s[i];
        e_norm[i] = dz[i] * cols.ns[i] - ds[i] * cols.nz[i];
    }
    let wv = cols.wv();
    let fh = cols.fh();
    let mut fos = 1.0;
    let mut iters = 0usize;
    let mut converged = false;
    let mut n_eff = vec![0.0; n];
    let mut c_arr = vec![0.0; n];
    let mut tp_arr = vec![0.0; n];
    let outer_max = if nonlinear { max_iter } else { 6 };
    for it in 1..=outer_max {
        iters = it;
        let ev = evaluate_strength(cols, &sigma_n);
        c_arr = ev.0;
        tp_arr = ev.1;
        let c_loc = c_arr.clone();
        let tp_loc = tp_arr.clone();
        let mom_res = |f_trial: f64| -> f64 {
            let inv_f = 1.0 / f_trial;
            let mut m_res = 0.0;
            let mut m_drv = 0.0;
            for i in 0..n {
                let v_down = wv[i] - (cols.qz_active[i] + cols.qz_passive[i] * inv_f);
                let h_down = fh[i] + cols.qs_active[i] + cols.qs_passive[i] * inv_f;
                let n_tot = v_down * cols.nz[i] - h_down * cols.ns[i];
                let n_eff_loc = (n_tot - cols.u[i] * cols.area_base[i]).max(0.0);
                let s_mob_loc = (c_loc[i] * cols.area_base[i] + n_eff_loc * tp_loc[i]) * inv_f;
                m_res += s_mob_loc * r_arm[i];
                m_drv += wv[i] * ds[i]
                    + fh[i] * (cols.zc - cols.z_cg[i])
                    + cols.ms_active[i]
                    + cols.ms_passive[i] * inv_f
                    + (n_eff_loc + cols.u[i] * cols.area_base[i]) * e_norm[i];
            }
            m_drv += cols.crack_water_moment;
            let r_mean = r_arm.iter().map(|v| v.abs()).sum::<f64>() / n as f64;
            let scale = cols.total_weight().max(1e-9) * 1.0f64.max(r_mean);
            (m_res - m_drv) / scale
        };
        let (f_new, sub_it) = solve_1d_root(
            mom_res,
            fos,
            (tolerance * 0.1).max(1e-6),
            None::<fn(f64) -> bool>,
        );
        iters += sub_it;
        if !f_new.is_finite() || f_new <= 0.0 {
            return LEMResult3D::nan(
                "ordinary",
                cols.azimuth_deg,
                "3D Ordinary moment balance did not converge to a positive root.",
            );
        }
        let inv_f = 1.0 / f_new;
        let mut sn_new = vec![0.0; n];
        for i in 0..n {
            let v_down = wv[i] - (cols.qz_active[i] + cols.qz_passive[i] * inv_f);
            let h_down = fh[i] + cols.qs_active[i] + cols.qs_passive[i] * inv_f;
            let n_tot = v_down * cols.nz[i] - h_down * cols.ns[i];
            n_eff[i] = (n_tot - cols.u[i] * cols.area_base[i]).max(0.0);
            sn_new[i] = n_eff[i] / cols.area_base[i];
        }
        fos = f_new;
        let sn_mean = sn_new.iter().sum::<f64>() / n as f64;
        let max_diff = (0..n)
            .map(|i| (sn_new[i] - sigma_n[i]).abs())
            .fold(0.0, f64::max);
        if !nonlinear || max_diff <= tolerance * sn_mean.max(1.0) {
            sigma_n = sn_new;
            converged = true;
            break;
        }
        for i in 0..n {
            sigma_n[i] = 0.5 * sigma_n[i] + 0.5 * sn_new[i];
        }
    }
    if !converged {
        return LEMResult3D::nan(
            "ordinary",
            cols.azimuth_deg,
            "Nonlinear strength iteration did not converge in 3D Ordinary.",
        );
    }
    let mut s_avail = vec![0.0; n];
    let mut s_mob = vec![0.0; n];
    let mut tau = vec![0.0; n];
    let mut c_force = vec![0.0; n];
    for i in 0..n {
        s_avail[i] = c_arr[i] * cols.area_base[i] + n_eff[i] * tp_arr[i];
        s_mob[i] = s_avail[i] / fos;
        tau[i] = s_mob[i] / cols.area_base[i];
        c_force[i] = c_arr[i] * cols.area_base[i];
    }
    let m_alpha_min_final = cols.nz.iter().copied().fold(f64::INFINITY, f64::min);
    let res = LEMResult3D {
        fos,
        method: "ordinary".into(),
        converged: true,
        iterations: iters,
        azimuth_deg: cols.azimuth_deg,
        m_alpha_min: m_alpha_min_final,
        lam: 0.0,
        moment_residual: 0.0,
        base_normal_eff: Some(n_eff.clone()),
        sigma_n_eff: Some(sigma_n),
        base_shear_mob: Some(s_mob),
        tau_mob: Some(tau),
        ..Default::default()
    };
    check_admissibility(
        res,
        cols,
        &cols.nz.clone(),
        &s_avail,
        &n_eff,
        &c_force,
        m_alpha_min,
    )
}

pub fn bishop_3d(
    cols: &ColumnGrid,
    tolerance: f64,
    max_iter: usize,
    m_alpha_min: f64,
) -> LEMResult3D {
    let ord_res = ordinary_3d(cols, tolerance, max_iter, m_alpha_min);
    let f_guess = if ord_res.ok() { ord_res.fos } else { 1.2 };
    let mut sigma_n = ord_res
        .sigma_n_eff
        .clone()
        .unwrap_or_else(|| initial_sigma_n(cols));
    let nonlinear = has_nonlinear_material(cols);
    let n = cols.n();
    let mut fos = f_guess;
    let mut total_iters = 0usize;
    let mut converged = false;
    let mut c_arr = Vec::new();
    let mut tp_arr = Vec::new();
    let outer_max = if nonlinear { max_iter } else { 2 };
    for outer in 1..=outer_max {
        let ev = evaluate_strength(cols, &sigma_n);
        c_arr = ev.0;
        tp_arr = ev.1;
        let c_loc = c_arr.clone();
        let tp_loc = tp_arr.clone();
        let mom_fn = |f_trial: f64| -> f64 {
            let st = column_state(cols, f_trial, 0.0, &c_loc, &tp_loc);
            if !st.moment_res.is_finite()
                || st.ma.iter().copied().fold(f64::INFINITY, f64::min) <= 0.02
            {
                return f64::NAN;
            }
            st.moment_res
        };
        let valid = |f_val: f64| -> bool {
            (0..n)
                .map(|i| cols.nz[i] + cols.sin_alpha_s[i] * tp_loc[i] / f_val)
                .fold(f64::INFINITY, f64::min)
                > 0.02
        };
        let (f_new, sub_it) = solve_1d_root(mom_fn, fos, (tolerance * 0.1).min(1e-5), Some(valid));
        total_iters += sub_it.max(1);
        if !f_new.is_finite() || f_new <= 0.0 {
            return LEMResult3D::nan(
                "bishop",
                cols.azimuth_deg,
                "3D Bishop moment equilibrium failed to converge.",
            );
        }
        let st = column_state(cols, f_new, 0.0, &c_arr, &tp_arr);
        let sn_pos: Vec<f64> = st.sigma_n_eff.iter().map(|v| v.max(0.0)).collect();
        let prev_fos = fos;
        fos = f_new;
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
            "bishop",
            cols.azimuth_deg,
            "3D Bishop nonlinear strength loop exceeded max_iter.",
        );
    }
    let st = column_state(cols, fos, 0.0, &c_arr, &tp_arr);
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
        method: "bishop".into(),
        converged: true,
        iterations: total_iters,
        azimuth_deg: cols.azimuth_deg,
        lam: 0.0,
        force_residual: st.force_res,
        moment_residual: st.moment_res,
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

pub fn janbu_simplified_3d(
    cols: &ColumnGrid,
    tolerance: f64,
    max_iter: usize,
    m_alpha_min: f64,
) -> LEMResult3D {
    let mut sigma_n = initial_sigma_n(cols);
    let nonlinear = has_nonlinear_material(cols);
    let n = cols.n();
    let mut fos = 1.2;
    let mut total_iters = 0usize;
    let mut converged = false;
    let mut c_arr = Vec::new();
    let mut tp_arr = Vec::new();
    let outer_max = if nonlinear { max_iter } else { 2 };
    for outer in 1..=outer_max {
        let ev = evaluate_strength(cols, &sigma_n);
        c_arr = ev.0;
        tp_arr = ev.1;
        let c_loc = c_arr.clone();
        let tp_loc = tp_arr.clone();
        let force_fn = |f_trial: f64| -> f64 {
            let st = column_state(cols, f_trial, 0.0, &c_loc, &tp_loc);
            if !st.force_res.is_finite()
                || st.ma.iter().copied().fold(f64::INFINITY, f64::min) <= 0.02
            {
                return f64::NAN;
            }
            st.force_res
        };
        let valid = |f_val: f64| -> bool {
            (0..n)
                .map(|i| cols.nz[i] + cols.sin_alpha_s[i] * tp_loc[i] / f_val)
                .fold(f64::INFINITY, f64::min)
                > 0.02
        };
        let (f_new, sub_it) =
            solve_1d_root(force_fn, fos, (tolerance * 0.1).min(1e-5), Some(valid));
        total_iters += sub_it.max(1);
        if !f_new.is_finite() || f_new <= 0.0 {
            return LEMResult3D::nan(
                "janbu_simplified",
                cols.azimuth_deg,
                "3D Janbu force equilibrium failed to converge.",
            );
        }
        let st = column_state(cols, f_new, 0.0, &c_arr, &tp_arr);
        let sn_pos: Vec<f64> = st.sigma_n_eff.iter().map(|v| v.max(0.0)).collect();
        let prev_fos = fos;
        fos = f_new;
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
            "janbu_simplified",
            cols.azimuth_deg,
            "3D Janbu nonlinear strength loop exceeded max_iter.",
        );
    }
    let st = column_state(cols, fos, 0.0, &c_arr, &tp_arr);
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
        method: "janbu_simplified".into(),
        converged: true,
        iterations: total_iters,
        azimuth_deg: cols.azimuth_deg,
        lam: 0.0,
        force_residual: st.force_res,
        moment_residual: st.moment_res,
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

fn janbu_f0_factor(cols: &ColumnGrid, c_arr: &[f64], tp_arr: &[f64]) -> f64 {
    let t_min = cols.t.iter().copied().fold(f64::INFINITY, f64::min);
    let t_max = cols.t.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let t_mid = 0.5 * (t_min + t_max);
    let mut strip: Vec<usize> = (0..cols.n())
        .filter(|&i| (cols.t[i] - t_mid).abs() <= (cols.dy * 0.75).max(1e-6))
        .collect();
    if strip.len() < 2 {
        strip = (0..cols.n()).collect();
    }
    strip.sort_by(|&a, &b| {
        cols.s[a]
            .partial_cmp(&cols.s[b])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    if strip.is_empty() {
        return 1.0;
    }
    let p0 = [cols.s[strip[0]] - 0.5 * cols.dx, cols.z_top[strip[0]]];
    let p1 = [
        cols.s[*strip.last().unwrap()] + 0.5 * cols.dx,
        cols.z_top[*strip.last().unwrap()],
    ];
    let chord = [p1[0] - p0[0], p1[1] - p0[1]];
    let length_l = (chord[0] * chord[0] + chord[1] * chord[1]).sqrt();
    if length_l <= 1e-6 {
        return 1.0;
    }
    let n_up = [-chord[1] / length_l, chord[0] / length_l];
    let mut d_max = 0.0f64;
    for &i in &strip {
        let d = ((cols.s[i] - p0[0]) * n_up[0] + (cols.z_base[i] - p0[1]) * n_up[1]).min(0.0);
        d_max = d_max.max(-d);
    }
    let ratio = (d_max / length_l).min(1.0 / 2.8);
    let has_c = c_arr.iter().any(|&c| c > 1e-6);
    let has_phi = tp_arr.iter().any(|&t| t > 1e-6);
    let b1 = if has_c && !has_phi {
        0.69
    } else if has_phi && !has_c {
        0.31
    } else {
        0.50
    };
    (1.0 + b1 * (ratio - 1.4 * ratio * ratio)).max(1.0)
}

pub fn janbu_corrected_3d(
    cols: &ColumnGrid,
    tolerance: f64,
    max_iter: usize,
    m_alpha_min: f64,
) -> LEMResult3D {
    let mut base = janbu_simplified_3d(cols, tolerance, max_iter, m_alpha_min);
    base.method = "janbu_corrected".into();
    let Some(sn) = base.sigma_n_eff.clone() else {
        return base;
    };
    let (c_arr, tp_arr) = evaluate_strength(cols, &sn);
    let f0 = janbu_f0_factor(cols, &c_arr, &tp_arr);
    base.janbu_f0 = f0;
    base.fos *= f0;
    if let Some(mut s) = base.base_shear_mob.take() {
        for v in s.iter_mut() {
            *v /= f0;
        }
        base.base_shear_mob = Some(s);
    }
    if let Some(mut t) = base.tau_mob.take() {
        for v in t.iter_mut() {
            *v /= f0;
        }
        base.tau_mob = Some(t);
    }
    base
}
