//! Shared 3D LEM result type and column-state helpers.

use crate::lem::column_grid::ColumnGrid;

pub const M_ALPHA_MIN_DEFAULT: f64 = 0.2;

#[derive(Clone, Debug, Default)]
pub struct LEMResult3D {
    pub fos: f64,
    pub method: String,
    pub converged: bool,
    pub iterations: usize,
    pub azimuth_deg: f64,
    pub m_alpha_min: f64,
    pub lam: f64,
    pub janbu_f0: f64,
    pub force_residual: f64,
    pub moment_residual: f64,
    pub transverse_residual: f64,
    pub interslice_func: String,
    pub admissible: bool,
    pub issue: String,
    pub message: String,
    pub base_normal_eff: Option<Vec<f64>>,
    pub sigma_n_eff: Option<Vec<f64>>,
    pub base_shear_mob: Option<Vec<f64>>,
    pub tau_mob: Option<Vec<f64>>,
}

impl LEMResult3D {
    pub fn nan(method: &str, azimuth_deg: f64, message: &str) -> Self {
        Self {
            fos: f64::NAN,
            method: method.to_string(),
            converged: false,
            azimuth_deg,
            admissible: false,
            lam: f64::NAN,
            m_alpha_min: f64::NAN,
            message: message.to_string(),
            ..Default::default()
        }
    }
    pub fn ok(&self) -> bool {
        self.converged && self.fos.is_finite() && self.fos > 0.0
    }
}

/// Evaluate equivalent `(c, tan_phi)` on each active column base.
pub fn evaluate_strength(cols: &ColumnGrid, sigma_n: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let n = cols.n();
    let mut c_arr = vec![0.0; n];
    let mut tp_arr = vec![0.0; n];
    let sn_clamped: Vec<f64> = sigma_n.iter().map(|v| v.max(0.0)).collect();
    for (idx, mat) in cols.materials.iter().enumerate() {
        let mask: Vec<usize> = (0..n).filter(|&i| cols.mat_idx[i] == idx).collect();
        if mask.is_empty() {
            continue;
        }
        let sn: Vec<f64> = mask.iter().map(|&i| sn_clamped[i]).collect();
        let z: Option<Vec<f64>> = if mat.uses_elevation() {
            Some(mask.iter().map(|&i| cols.z_base[i]).collect())
        } else {
            None
        };
        let sv: Option<Vec<f64>> = if mat.uses_vertical_stress() {
            Some(mask.iter().map(|&i| cols.sigma_v_eff[i]).collect())
        } else {
            None
        };
        let nv: Option<Vec<[f64; 3]>> = if mat.uses_normal_vector() {
            Some(mask.iter().map(|&i| cols.normal_xyz[i]).collect())
        } else {
            None
        };
        let (c_sub, tp_sub) = mat.strength(&sn, z.as_deref(), sv.as_deref(), nv.as_deref());
        for (k, &i) in mask.iter().enumerate() {
            c_arr[i] = c_sub[k] / mat.pf_c;
            tp_arr[i] = tp_sub[k] / mat.pf_tanphi;
        }
    }
    (c_arr, tp_arr)
}

pub fn has_nonlinear_material(cols: &ColumnGrid) -> bool {
    cols.mat_idx
        .iter()
        .any(|&i| cols.materials[i].is_nonlinear())
}

pub fn initial_sigma_n(cols: &ColumnGrid) -> Vec<f64> {
    let wv = cols.wv();
    (0..cols.n())
        .map(|i| ((wv[i] / cols.d_a[i]) - cols.u[i]).max(0.0) * cols.nz[i].powi(2))
        .collect()
}

pub fn check_admissibility(
    mut res: LEMResult3D,
    cols: &ColumnGrid,
    ma: &[f64],
    base_strength: &[f64],
    n_eff: &[f64],
    c_force: &[f64],
    m_alpha_min: f64,
) -> LEMResult3D {
    let mut issues: Vec<String> = Vec::new();
    let min_ma = ma.iter().copied().fold(f64::INFINITY, f64::min);
    res.m_alpha_min = min_ma;
    if min_ma.is_finite() && min_ma < m_alpha_min {
        issues.push(format!("m_alpha,min = {min_ma:.3} < {}", m_alpha_min));
    }
    let w_mean = if cols.n() > 0 {
        cols.w.iter().sum::<f64>() / cols.n() as f64
    } else {
        1.0
    };
    let bs_min = base_strength.iter().copied().fold(f64::INFINITY, f64::min);
    if bs_min < -1e-3 * w_mean {
        issues.push("negative basal shear resistance".into());
    }
    let tension_count = (0..cols.n())
        .filter(|&i| n_eff[i] < -0.5 * c_force[i].max(1e-6))
        .count();
    if tension_count >= 3.max(cols.n() / 10) {
        issues.push(format!(
            "basal tension on {tension_count}/{} columns",
            cols.n()
        ));
    }
    res.admissible = issues.is_empty();
    res.issue = issues.join("; ");
    res
}

pub struct ColumnState {
    pub n_eff: Vec<f64>,
    pub s_mob: Vec<f64>,
    pub ma: Vec<f64>,
    pub sigma_n_eff: Vec<f64>,
    pub force_res: f64,
    pub moment_res: f64,
}

pub fn column_state(
    cols: &ColumnGrid,
    fos: f64,
    lam: f64,
    c_arr: &[f64],
    tp_arr: &[f64],
) -> ColumnState {
    let n = cols.n();
    let inv_f = 1.0 / fos;
    let wv = cols.wv();
    let fh = cols.fh();
    let mut v_down = vec![0.0; n];
    let mut h_down = vec![0.0; n];
    let mut u_force = vec![0.0; n];
    let mut c_force = vec![0.0; n];
    let mut nz_lam = vec![0.0; n];
    let mut sa_lam = vec![0.0; n];
    let mut ma = vec![0.0; n];
    for i in 0..n {
        v_down[i] = wv[i] - (cols.qz_active[i] + cols.qz_passive[i] * inv_f);
        h_down[i] = fh[i] + cols.qs_active[i] + cols.qs_passive[i] * inv_f;
        u_force[i] = cols.u[i] * cols.area_base[i];
        c_force[i] = c_arr[i] * cols.area_base[i];
        nz_lam[i] = cols.nz[i] - lam * cols.ns[i];
        sa_lam[i] = cols.sin_alpha_s[i] + lam * cols.cos_alpha_s[i];
        ma[i] = nz_lam[i] + sa_lam[i] * tp_arr[i] * inv_f;
    }
    if ma.iter().any(|v| v.abs() < 1e-9) {
        return ColumnState {
            n_eff: vec![f64::NAN; n],
            s_mob: vec![f64::NAN; n],
            ma,
            sigma_n_eff: vec![f64::NAN; n],
            force_res: f64::NAN,
            moment_res: f64::NAN,
        };
    }
    let mut n_eff = vec![0.0; n];
    let mut n_tot = vec![0.0; n];
    let mut s_avail = vec![0.0; n];
    let mut s_mob = vec![0.0; n];
    let mut sigma_n_eff = vec![0.0; n];
    for i in 0..n {
        n_eff[i] =
            (v_down[i] + lam * h_down[i] - u_force[i] * nz_lam[i] - c_force[i] * sa_lam[i] * inv_f)
                / ma[i];
        n_tot[i] = n_eff[i] + u_force[i];
        s_avail[i] = c_force[i] + n_eff[i] * tp_arr[i];
        s_mob[i] = s_avail[i] * inv_f;
        sigma_n_eff[i] = n_eff[i] / cols.area_base[i];
    }
    let scale_f = cols.total_weight().max(1e-9);
    let mut e_net = 0.0;
    for i in 0..n {
        e_net += s_mob[i] * cols.cos_alpha_s[i] - n_tot[i] * cols.ns[i] - h_down[i];
    }
    e_net -= cols.crack_water_force_s;
    let force_res = e_net * (1.0 + lam * lam).sqrt() / scale_f;

    let mut m_resist = 0.0;
    let mut m_drive = 0.0;
    let mut r_abs_sum = 0.0;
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
        r_abs_sum += r_arm.abs();
    }
    m_drive += cols.crack_water_moment;
    let s_min = cols.s.iter().copied().fold(f64::INFINITY, f64::min);
    let s_max = cols.s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let l_char = 1.0f64.max(s_max - s_min).max(r_abs_sum / n as f64);
    let moment_res = (m_resist - m_drive) / (scale_f * l_char);
    ColumnState {
        n_eff,
        s_mob,
        ma,
        sigma_n_eff,
        force_res,
        moment_res,
    }
}

fn brentq<F: Fn(f64) -> f64>(
    f: &F,
    a_in: f64,
    b_in: f64,
    xtol: f64,
    maxiter: usize,
) -> Option<(f64, usize)> {
    let mut a = a_in;
    let mut b = b_in;
    let mut fa = f(a);
    let mut fb = f(b);
    if !fa.is_finite() || !fb.is_finite() || fa * fb > 0.0 {
        return None;
    }
    if fa.abs() < fb.abs() {
        std::mem::swap(&mut a, &mut b);
        std::mem::swap(&mut fa, &mut fb);
    }
    let mut c = a;
    let mut fc = fa;
    let mut mflag = true;
    let mut d = 0.0f64;
    for it in 0..maxiter {
        if fb == 0.0 || (b - a).abs() < xtol {
            return Some((b, it));
        }
        let s;
        if fa != fc && fb != fc {
            let s1 = a * fb * fc / ((fa - fb) * (fa - fc));
            let s2 = b * fa * fc / ((fb - fa) * (fb - fc));
            let s3 = c * fa * fb / ((fc - fa) * (fc - fb));
            let cand = s1 + s2 + s3;
            let lo = (3.0 * a + b) / 4.0;
            let in_bracket = (cand - lo) * (cand - b) < 0.0;
            let cond = if mflag {
                (cand - b).abs() >= (b - c).abs() / 2.0
            } else {
                (cand - b).abs() >= (c - d).abs() / 2.0
            };
            if !in_bracket || cond || !cand.is_finite() {
                s = (a + b) / 2.0;
                mflag = true;
            } else {
                s = cand;
                mflag = false;
            }
        } else {
            s = b - fb * (b - a) / (fb - fa);
        }
        let fs = f(s);
        if !fs.is_finite() {
            return None;
        }
        d = c;
        c = b;
        fc = fb;
        if fa * fs < 0.0 {
            b = s;
            fb = fs;
        } else {
            a = s;
            fa = fs;
        }
        if fa.abs() < fb.abs() {
            std::mem::swap(&mut a, &mut b);
            std::mem::swap(&mut fa, &mut fb);
        }
    }
    // Interpolation steps can stagnate; finish by bisection, which cannot.
    for it in 0..100 {
        let m = 0.5 * (a + b);
        let fm = f(m);
        if !fm.is_finite() {
            return None;
        }
        if fm == 0.0 || (b - a).abs() < xtol {
            return Some((m, maxiter + it));
        }
        if fa * fm < 0.0 {
            b = m;
        } else {
            a = m;
            fa = fm;
        }
    }
    None
}

/// Bracket and solve `residual(F) = 0` on a geometric grid around `f_guess`.
pub fn solve_1d_root<F, V>(residual: F, f_guess: f64, tol: f64, valid: Option<V>) -> (f64, usize)
where
    F: Fn(f64) -> f64,
    V: Fn(f64) -> bool,
{
    let g0 = if f_guess.is_finite() && f_guess > 0.0 {
        f_guess
    } else {
        1.2
    };
    let g0 = g0.clamp(0.05, 50.0);
    let mut grid: Vec<f64> = Vec::new();
    for k in 0..29 {
        let t = k as f64 / 28.0;
        grid.push(g0 * (0.15f64.ln() + t * (6.0f64 / 0.15).ln()).exp());
    }
    for k in 0..25 {
        let t = k as f64 / 24.0;
        grid.push((0.05f64.ln() + t * (40.0f64 / 0.05).ln()).exp());
    }
    grid.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    grid.dedup_by(|a, b| (*a - *b).abs() < 1e-14);
    let vals: Vec<f64> = grid.iter().map(|&g| residual(g)).collect();
    let mut candidates: Vec<(f64, f64, f64)> = Vec::new();
    for k in 0..grid.len() - 1 {
        let v0 = vals[k];
        let v1 = vals[k + 1];
        if v0.is_finite() && v0.abs() < tol {
            candidates.push(((grid[k] / g0).ln().abs(), grid[k], grid[k]));
        } else if v0.is_finite() && v1.is_finite() && v0 * v1 < 0.0 {
            let mid = (grid[k] * grid[k + 1]).sqrt();
            candidates.push(((mid / g0).ln().abs(), grid[k], grid[k + 1]));
        }
    }
    candidates.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    let mut total_iters = 0usize;
    for (_, a, b) in candidates {
        let (r, it) = if a == b {
            (a, 1)
        } else {
            match brentq(&residual, a, b, 1e-10, 80) {
                Some(v) => v,
                None => continue,
            }
        };
        total_iters += it;
        let rv = residual(r);
        if rv.is_finite()
            && rv.abs() <= tol.max(1e-5)
            && valid.as_ref().map(|v| v(r)).unwrap_or(true)
        {
            return (r, total_iters);
        }
    }
    (f64::NAN, total_iters)
}

/// Damped Newton solve of a 2x2 residual system, with optional bounds.
pub fn newton2d<F>(
    residual: &F,
    mut x: [f64; 2],
    tol: f64,
    max_iter: usize,
    lambda_limit: f64,
) -> Option<[f64; 2]>
where
    F: Fn(f64, f64) -> (f64, f64),
{
    let mut fx = residual(x[0], x[1]);
    for _ in 0..max_iter {
        if !fx.0.is_finite() || !fx.1.is_finite() {
            return None;
        }
        if fx.0.abs().max(fx.1.abs()) <= tol {
            return Some(x);
        }
        let h = 1e-6 * (x[0].abs().max(1.0));
        let hl = 1e-6 * (x[1].abs().max(1.0));
        let fpx = residual(x[0] + h, x[1]);
        let fpy = residual(x[0], x[1] + hl);
        let j11 = (fpx.0 - fx.0) / h;
        let j21 = (fpx.1 - fx.1) / h;
        let j12 = (fpy.0 - fx.0) / hl;
        let j22 = (fpy.1 - fx.1) / hl;
        let det = j11 * j22 - j12 * j21;
        if det.abs() < 1e-14 {
            return None;
        }
        let dx = (-fx.0 * j22 + fx.1 * j12) / det;
        let dl = (-fx.1 * j11 + fx.0 * j21) / det;
        let mut step = 1.0f64;
        let mut improved = false;
        for _ in 0..20 {
            let nx = x[0] + step * dx;
            let nl = x[1] + step * dl;
            if nx > 0.02 && nl.abs() <= lambda_limit {
                let nf = residual(nx, nl);
                if nf.0.is_finite()
                    && nf.1.is_finite()
                    && nf.0.abs().max(nf.1.abs()) < fx.0.abs().max(fx.1.abs())
                {
                    x = [nx, nl];
                    fx = nf;
                    improved = true;
                    break;
                }
            }
            step *= 0.5;
        }
        if !improved {
            return None;
        }
    }
    if fx.0.abs().max(fx.1.abs()) <= tol.max(1e-4) {
        Some(x)
    } else {
        None
    }
}
