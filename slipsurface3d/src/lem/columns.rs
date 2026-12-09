//! Three-dimensional Method of Columns discretisation engine.

use crate::geometry::surfaces::{SlipSurface, WeakLayer};
use crate::geometry::terrain::SlopeModel3D;
use crate::lem::column_grid::{ColumnDiscretizationError, ColumnGrid, ColumnOptions, SupportHit3D};
use crate::materials::Material3D;

pub struct LoadAccum {
    pub fx_a: Vec<f64>,
    pub fy_a: Vec<f64>,
    pub qs_a: Vec<f64>,
    pub qt_a: Vec<f64>,
    pub qz_a: Vec<f64>,
    pub ms_a: Vec<f64>,
    pub surcharge_qz_down: Vec<f64>,
}

pub fn clip_to_weak_layers(model: &SlopeModel3D, surface: &SlipSurface) -> SlipSurface {
    if model.weak_layers.is_empty() || matches!(surface, SlipSurface::WeakLayerClipped { .. }) {
        return surface.clone();
    }
    SlipSurface::WeakLayerClipped {
        base: Box::new(surface.clone()),
        layers: model
            .weak_layers
            .iter()
            .map(|wl| WeakLayer {
                material: wl.material.clone(),
                horizon: wl.horizon.clone(),
            })
            .collect(),
        thicknesses: model.weak_layers.iter().map(|wl| wl.thickness).collect(),
    }
}

fn tight_active_bounds(
    model: &SlopeModel3D,
    surface: &SlipSurface,
) -> Result<(f64, f64, f64, f64), ColumnDiscretizationError> {
    let (fx0, fx1, fy0, fy1) = surface.footprint_bounds();
    let x0 = model.x_min.max(fx0);
    let x1 = model.x_max.min(fx1);
    let y0 = model.y_min.max(fy0);
    let y1 = model.y_max.min(fy1);
    if x1 <= x0 || y1 <= y0 {
        return Err(ColumnDiscretizationError(
            "Slip surface footprint lies outside model XY domain.".into(),
        ));
    }
    let nx_p = 128usize;
    let ny_p = 128usize;
    let xs: Vec<f64> = (0..nx_p)
        .map(|i| x0 + (x1 - x0) * i as f64 / (nx_p - 1) as f64)
        .collect();
    let ys: Vec<f64> = (0..ny_p)
        .map(|i| y0 + (y1 - y0) * i as f64 / (ny_p - 1) as f64)
        .collect();
    let mut active = vec![vec![false; ny_p]; nx_p];
    for i in 0..nx_p {
        for j in 0..ny_p {
            let zg = model.ground_z(xs[i], ys[j]);
            let s = surface.sample_base(xs[i], ys[j], zg, model.z_min);
            if s.valid() && zg - s.z > 1e-5 && s.z >= model.z_min - 1e-3 {
                active[i][j] = true;
            }
        }
    }
    let act_x: Vec<bool> = (0..nx_p).map(|i| (0..ny_p).any(|j| active[i][j])).collect();
    let act_y: Vec<bool> = (0..ny_p).map(|j| (0..nx_p).any(|i| active[i][j])).collect();
    let ix_first = act_x.iter().position(|&a| a);
    let ix_last = act_x.iter().rposition(|&a| a);
    let iy_first = act_y.iter().position(|&a| a);
    let iy_last = act_y.iter().rposition(|&a| a);
    let (Some(ix0), Some(ix1), Some(iy0), Some(iy1)) = (ix_first, ix_last, iy_first, iy_last)
    else {
        return Err(ColumnDiscretizationError(
            "Slip surface does not intersect below ground surface.".into(),
        ));
    };
    let step_x = (x1 - x0) / (nx_p - 1) as f64;
    let step_y = (y1 - y0) / (ny_p - 1) as f64;
    let mut ax0 = x0.max(xs[ix0] - step_x);
    let mut ax1 = x1.min(xs[ix1] + step_x);
    let mut ay0 = y0.max(ys[iy0] - step_y);
    let mut ay1 = y1.min(ys[iy1] + step_y);

    let all_y = act_y.iter().all(|&a| a);
    let all_x = act_x.iter().all(|&a| a);
    if all_y && !all_x {
        let y_mid = 0.5 * (ay0 + ay1);
        let x_scan: Vec<f64> = (0..200)
            .map(|i| ax0 + (ax1 - ax0) * i as f64 / 199.0)
            .collect();
        let mut diff = Vec::with_capacity(x_scan.len());
        for &xv in &x_scan {
            let zg = model.ground_z(xv, y_mid);
            let zb = surface.sample_base(xv, y_mid, zg, model.z_min).z;
            diff.push(zg - zb);
        }
        let pos: Vec<usize> = (0..x_scan.len())
            .filter(|&k| diff[k].is_finite() && diff[k] > 0.0)
            .collect();
        if pos.len() >= 2 {
            let (i_left, i_right) = (pos[0], pos[pos.len() - 1]);
            if i_left > 0 && diff[i_left - 1].is_finite() {
                let (mut lo, mut hi) = (x_scan[i_left - 1], x_scan[i_left]);
                for _ in 0..22 {
                    let mid = 0.5 * (lo + hi);
                    let zg = model.ground_z(mid, y_mid);
                    let zb = surface.sample_base(mid, y_mid, zg, model.z_min).z;
                    let val = zg - zb;
                    if val.is_finite() && val > 0.0 {
                        hi = mid;
                    } else {
                        lo = mid;
                    }
                }
                ax0 = hi - 1e-7;
            }
            if i_right + 1 < x_scan.len() && diff[i_right + 1].is_finite() {
                let (mut lo, mut hi) = (x_scan[i_right], x_scan[i_right + 1]);
                for _ in 0..22 {
                    let mid = 0.5 * (lo + hi);
                    let zg = model.ground_z(mid, y_mid);
                    let zb = surface.sample_base(mid, y_mid, zg, model.z_min).z;
                    let val = zg - zb;
                    if val.is_finite() && val > 0.0 {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                ax1 = lo + 1e-7;
            }
        }
    } else if all_x && !all_y {
        let x_mid = 0.5 * (ax0 + ax1);
        let y_scan: Vec<f64> = (0..200)
            .map(|i| ay0 + (ay1 - ay0) * i as f64 / 199.0)
            .collect();
        let mut diff = Vec::with_capacity(y_scan.len());
        for &yv in &y_scan {
            let zg = model.ground_z(x_mid, yv);
            let zb = surface.sample_base(x_mid, yv, zg, model.z_min).z;
            diff.push(zg - zb);
        }
        let pos: Vec<usize> = (0..y_scan.len())
            .filter(|&k| diff[k].is_finite() && diff[k] > 0.0)
            .collect();
        if pos.len() >= 2 {
            let (i_left, i_right) = (pos[0], pos[pos.len() - 1]);
            if i_left > 0 && diff[i_left - 1].is_finite() {
                let (mut lo, mut hi) = (y_scan[i_left - 1], y_scan[i_left]);
                for _ in 0..22 {
                    let mid = 0.5 * (lo + hi);
                    let zg = model.ground_z(x_mid, mid);
                    let zb = surface.sample_base(x_mid, mid, zg, model.z_min).z;
                    let val = zg - zb;
                    if val.is_finite() && val > 0.0 {
                        hi = mid;
                    } else {
                        lo = mid;
                    }
                }
                ay0 = hi - 1e-7;
            }
            if i_right + 1 < y_scan.len() && diff[i_right + 1].is_finite() {
                let (mut lo, mut hi) = (y_scan[i_right], y_scan[i_right + 1]);
                for _ in 0..22 {
                    let mid = 0.5 * (lo + hi);
                    let zg = model.ground_z(x_mid, mid);
                    let zb = surface.sample_base(x_mid, mid, zg, model.z_min).z;
                    let val = zg - zb;
                    if val.is_finite() && val > 0.0 {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                ay1 = lo + 1e-7;
            }
        }
    }
    if ax1 - ax0 <= 1e-4 || ay1 - ay0 <= 1e-4 {
        return Err(ColumnDiscretizationError(
            "Active slip footprint has negligible horizontal extent.".into(),
        ));
    }
    Ok((ax0, ax1, ay0, ay1))
}

fn apply_tension_crack(
    active: &mut [Vec<bool>],
    s_grid: &[Vec<f64>],
    h_grid: &[Vec<f64>],
    zg_grid: &[Vec<f64>],
    nx: usize,
    ny: usize,
    dx: f64,
    dy: f64,
    sx: f64,
    sy: f64,
    opts: &ColumnOptions,
) -> Result<(f64, Vec<(f64, f64)>), ColumnDiscretizationError> {
    let crack = match opts.loads.as_ref().and_then(|l| l.tension_crack.as_ref()) {
        Some(c) if c.depth_m > 0.0 => c,
        _ => return Ok((0.0, Vec::new())),
    };
    let mut sum = 0.0;
    let mut count = 0usize;
    for i in 0..nx {
        for j in 0..ny {
            if active[i][j] {
                sum += s_grid[i][j];
                count += 1;
            }
        }
    }
    if count == 0 {
        return Ok((0.0, Vec::new()));
    }
    let s_mid = sum / count as f64;
    let mut truncated = vec![vec![false; ny]; nx];
    for i in 0..nx {
        for j in 0..ny {
            if active[i][j] && s_grid[i][j] < s_mid && h_grid[i][j] <= crack.depth_m {
                truncated[i][j] = true;
                active[i][j] = false;
            }
        }
    }
    let n_active = active.iter().flatten().filter(|&&a| a).count();
    if n_active < opts.min_columns {
        return Err(ColumnDiscretizationError(
            "Tension crack truncated nearly the entire slip mass.".into(),
        ));
    }
    let mut force = 0.0;
    let mut acts = Vec::new();
    if crack.water_fill_fraction > 0.0 {
        let hw = crack.water_fill_fraction * crack.depth_m;
        let step_ix = if sx >= 0.0 { -1i32 } else { 1i32 };
        let step_iy = if sy >= 0.0 { -1i32 } else { 1i32 };
        for i in 0..nx {
            for j in 0..ny {
                if !active[i][j] {
                    continue;
                }
                let nb_x = i as i32 + step_ix;
                let nb_y = j as i32 + step_iy;
                let exp_x =
                    sx.abs() > 1e-6 && nb_x >= 0 && nb_x < nx as i32 && truncated[nb_x as usize][j];
                let exp_y =
                    sy.abs() > 1e-6 && nb_y >= 0 && nb_y < ny as i32 && truncated[i][nb_y as usize];
                if exp_x || exp_y {
                    let w_perp = (if exp_x { dy * sx.abs() } else { 0.0 })
                        + (if exp_y { dx * sy.abs() } else { 0.0 });
                    let f_c = 0.5 * opts.gamma_w * hw * hw * w_perp;
                    force += f_c;
                    acts.push((f_c, zg_grid[i][j] - crack.depth_m + hw / 3.0));
                }
            }
        }
    }
    Ok((force, acts))
}

pub fn accumulate_surface_loads(
    x: &[f64],
    y: &[f64],
    zt: &[f64],
    s: &[f64],
    d_a: &[f64],
    _dx: f64,
    _dy: f64,
    sx: f64,
    sy: f64,
    tx: f64,
    ty: f64,
    sc: f64,
    zc: f64,
    opts: &ColumnOptions,
) -> LoadAccum {
    let n = x.len();
    let mut acc = LoadAccum {
        fx_a: vec![0.0; n],
        fy_a: vec![0.0; n],
        qs_a: vec![0.0; n],
        qt_a: vec![0.0; n],
        qz_a: vec![0.0; n],
        ms_a: vec![0.0; n],
        surcharge_qz_down: vec![0.0; n],
    };
    let Some(loads) = opts.loads.as_ref() else {
        return acc;
    };
    for pl in &loads.patch_loads {
        let mut any = false;
        let mut q = vec![0.0; n];
        for i in 0..n {
            q[i] = pl.pressure_at(x[i], y[i]);
            any |= q[i] != 0.0;
        }
        if !any {
            continue;
        }
        let u = pl.unit_direction_xyz();
        for i in 0..n {
            let f_mag = q[i] * d_a[i];
            let fx = f_mag * u[0];
            let fy = f_mag * u[1];
            let fs = fx * sx + fy * sy;
            let ft = fx * tx + fy * ty;
            let fz = f_mag * u[2];
            acc.fx_a[i] += fx;
            acc.fy_a[i] += fy;
            acc.qs_a[i] += fs;
            acc.qt_a[i] += ft;
            acc.qz_a[i] += fz;
            acc.ms_a[i] += (s[i] - sc) * fz - (zt[i] - zc) * fs;
            acc.surcharge_qz_down[i] += (-fz / d_a[i]).max(0.0);
        }
    }
    for ptl in &loads.point_loads {
        if n == 0 {
            continue;
        }
        let mut best = 0usize;
        let mut best_d2 = f64::INFINITY;
        for i in 0..n {
            let d2 = (x[i] - ptl.x).powi(2) + (y[i] - ptl.y).powi(2);
            if d2 < best_d2 {
                best_d2 = d2;
                best = i;
            }
        }
        let fxyz = ptl.force_xyz();
        let fs = fxyz[0] * sx + fxyz[1] * sy;
        let ft = fxyz[0] * tx + fxyz[1] * ty;
        let fz = fxyz[2];
        let sp = ptl.x * sx + ptl.y * sy;
        acc.fx_a[best] += fxyz[0];
        acc.fy_a[best] += fxyz[1];
        acc.qs_a[best] += fs;
        acc.qt_a[best] += ft;
        acc.qz_a[best] += fz;
        acc.ms_a[best] += (sp - sc) * fz - (ptl.z - zc) * fs;
    }
    acc
}

fn compute_basal_pore_pressure(
    model: &SlopeModel3D,
    materials: &[Material3D],
    x: &[f64],
    y: &[f64],
    zb: &[f64],
    z_wt: &[f64],
    mat_idx: &[usize],
    sigma_v_soil: &[f64],
    dsig_exc: &[f64],
    opts: &ColumnOptions,
) -> Vec<f64> {
    let n = x.len();
    let mut u_base = vec![0.0; n];
    if let Some(f) = &opts.pore_pressure_fn {
        if matches!(
            opts.pore_mode.as_str(),
            "seepage" | "seepage_grid" | "grid" | "water_table"
        ) {
            for i in 0..n {
                let u = f(x[i], y[i], zb[i]).max(0.0);
                let m = mat_idx[i];
                u_base[i] = if materials[m].use_water {
                    materials[m].hu * u
                } else {
                    0.0
                };
            }
            return u_base;
        }
    }
    if opts.pore_mode == "water_table" && (!z_wt.is_empty() || !model.piezo_surfaces.is_empty()) {
        let mut head = vec![0.0; n];
        if !z_wt.is_empty() {
            for i in 0..n {
                head[i] = (z_wt[i] - zb[i]).max(0.0);
            }
        }
        for (m_i, mat) in materials.iter().enumerate() {
            let Some(piezo) = model.piezo(&mat.piezo) else {
                continue;
            };
            for i in 0..n {
                if mat_idx[i] == m_i {
                    head[i] = (piezo.z_at(x[i], y[i]) - zb[i]).max(0.0);
                }
            }
        }
        for i in 0..n {
            let m = mat_idx[i];
            u_base[i] = if materials[m].use_water {
                materials[m].hu * opts.gamma_w * head[i]
            } else {
                0.0
            };
        }
        return u_base;
    }
    if opts.pore_mode == "ru" {
        for i in 0..n {
            let sigma_pre = (sigma_v_soil[i] - dsig_exc[i]).max(0.0);
            let m = mat_idx[i];
            u_base[i] = if materials[m].use_water {
                opts.ru * sigma_pre
            } else {
                0.0
            };
        }
    }
    u_base
}

fn intersect_bolts(
    surface: &SlipSurface,
    x: &[f64],
    y: &[f64],
    cos_as: &[f64],
    sin_as: &[f64],
    sx: f64,
    sy: f64,
    tx: f64,
    ty: f64,
    sc: f64,
    zc: f64,
    opts: &ColumnOptions,
    acc: &mut LoadAccum,
    qs_p: &mut [f64],
    qt_p: &mut [f64],
    qz_p: &mut [f64],
    ms_p: &mut [f64],
    fx_p: &mut [f64],
    fy_p: &mut [f64],
) -> Vec<SupportHit3D> {
    let mut hits = Vec::new();
    let Some(loads) = opts.loads.as_ref() else {
        return hits;
    };
    for bolt in &loads.bolts {
        let Some((hit_xyz, f_raw, cap)) = bolt.intersect_surface(surface, 65) else {
            continue;
        };
        if x.is_empty() {
            continue;
        }
        let mut k_col = 0usize;
        let mut best = f64::INFINITY;
        for i in 0..x.len() {
            let d2 = (x[i] - hit_xyz[0]).powi(2) + (y[i] - hit_xyz[1]).powi(2);
            if d2 < best {
                best = d2;
                k_col = i;
            }
        }
        let f_xyz = if bolt.support_type.kind == "micropile" {
            let ca = cos_as[k_col];
            let sa = sin_as[k_col];
            [-ca * sx * cap, -ca * sy * cap, sa * cap]
        } else {
            f_raw
        };
        let fs = f_xyz[0] * sx + f_xyz[1] * sy;
        let ft = f_xyz[0] * tx + f_xyz[1] * ty;
        let fz = f_xyz[2];
        let s_hit = hit_xyz[0] * sx + hit_xyz[1] * sy;
        let mom = (s_hit - sc) * fz - (hit_xyz[2] - zc) * fs;
        if bolt.support_type.application == "passive" {
            fx_p[k_col] += f_xyz[0];
            fy_p[k_col] += f_xyz[1];
            qs_p[k_col] += fs;
            qt_p[k_col] += ft;
            qz_p[k_col] += fz;
            ms_p[k_col] += mom;
        } else {
            acc.fx_a[k_col] += f_xyz[0];
            acc.fy_a[k_col] += f_xyz[1];
            acc.qs_a[k_col] += fs;
            acc.qt_a[k_col] += ft;
            acc.qz_a[k_col] += fz;
            acc.ms_a[k_col] += mom;
        }
        hits.push(SupportHit3D {
            label: bolt.label.clone(),
            hit_xyz,
            force_xyz_kn: f_xyz,
            capacity_kn: cap,
            application: bolt.support_type.application.clone(),
            kind: bolt.support_type.kind.clone(),
            col_idx: k_col,
        });
    }
    hits
}

#[allow(clippy::too_many_arguments)]
pub fn discretize_columns(
    model: &SlopeModel3D,
    surface: &SlipSurface,
    materials: &[Material3D],
    opts: &ColumnOptions,
    material_colors: Option<&[String]>,
) -> Result<ColumnGrid, ColumnDiscretizationError> {
    if materials.is_empty() {
        return Err(ColumnDiscretizationError(
            "At least one Material3D is required.".into(),
        ));
    }
    let mat_names: Vec<String> = materials.iter().map(|m| m.name.clone()).collect();
    let colors: Vec<String> = material_colors
        .map(|c| c.to_vec())
        .unwrap_or_else(|| vec!["#d9a441".to_string(); materials.len()]);
    let kinematic = match surface {
        SlipSurface::WeakLayerClipped { base, .. } => (**base).clone(),
        _ => surface.clone(),
    };
    let surface = clip_to_weak_layers(model, surface);

    let (ax0, ax1, ay0, ay1) = tight_active_bounds(model, &surface)?;
    let nx = opts.nx.max(2);
    let ny = opts.ny.max(1);
    let dx = (ax1 - ax0) / nx as f64;
    let dy = (ay1 - ay0) / ny as f64;
    let xs: Vec<f64> = (0..nx).map(|i| ax0 + (i as f64 + 0.5) * dx).collect();
    let ys: Vec<f64> = (0..ny).map(|i| ay0 + (i as f64 + 0.5) * dy).collect();

    let mut xx = vec![vec![0.0; ny]; nx];
    let mut yy = vec![vec![0.0; ny]; nx];
    let mut zg_grid = vec![vec![0.0; ny]; nx];
    let mut zb_grid = vec![vec![f64::NAN; ny]; nx];
    let mut dzdx_grid = vec![vec![f64::NAN; ny]; nx];
    let mut dzdy_grid = vec![vec![f64::NAN; ny]; nx];
    let mut h_grid = vec![vec![0.0; ny]; nx];
    let mut center_active = vec![vec![false; ny]; nx];
    let mut valid_zb = vec![vec![false; ny]; nx];
    for i in 0..nx {
        for j in 0..ny {
            xx[i][j] = xs[i];
            yy[i][j] = ys[j];
            let zg = model.ground_z(xs[i], ys[j]);
            let s = surface.sample_base(xs[i], ys[j], zg, model.z_min - 1.0e6);
            zg_grid[i][j] = zg;
            zb_grid[i][j] = s.z;
            dzdx_grid[i][j] = s.dz_dx;
            dzdy_grid[i][j] = s.dz_dy;
            h_grid[i][j] = zg - s.z;
            valid_zb[i][j] = s.valid() && s.dz_dx.is_finite() && s.dz_dy.is_finite();
            if valid_zb[i][j] && zb_grid[i][j] < zg && zb_grid[i][j] < model.z_min - 1e-4 {
                return Err(ColumnDiscretizationError(
                    "Slip surface extends below model base elevation z_min.".into(),
                ));
            }
            center_active[i][j] = valid_zb[i][j] && h_grid[i][j] > 1e-5;
        }
    }

    // Symmetric 4x4 sub-cell quadrature on partial daylight-rim cells.
    let xs_c: Vec<f64> = (0..=nx).map(|i| ax0 + i as f64 * dx).collect();
    let ys_c: Vec<f64> = (0..=ny).map(|j| ay0 + j as f64 * dy).collect();
    let mut act_c = vec![vec![false; ny + 1]; nx + 1];
    for i in 0..=nx {
        for j in 0..=ny {
            let zg = model.ground_z(xs_c[i], ys_c[j]);
            let s = surface.sample_base(xs_c[i], ys_c[j], zg, model.z_min);
            act_c[i][j] = s.valid() && (zg - s.z) > 1e-5;
        }
    }
    let mut frac = vec![vec![0.0; ny]; nx];
    let mut rim = vec![vec![false; ny]; nx];
    for i in 0..nx {
        for j in 0..ny {
            let n_act = act_c[i][j] as u8
                + act_c[i + 1][j] as u8
                + act_c[i][j + 1] as u8
                + act_c[i + 1][j + 1] as u8;
            if n_act == 4 && center_active[i][j] {
                frac[i][j] = 1.0;
            }
            rim[i][j] = (n_act > 0 && n_act < 4) || (center_active[i][j] && n_act < 4);
        }
    }
    let sub: [f64; 4] = [-0.375, -0.125, 0.125, 0.375];
    for i in 0..nx {
        for j in 0..ny {
            if !rim[i][j] {
                continue;
            }
            let mut count = 0usize;
            let mut sx_sum = 0.0;
            let mut sy_sum = 0.0;
            let mut h_sum = 0.0;
            for &su in &sub {
                for &sv in &sub {
                    let xv = xx[i][j] + su * dx;
                    let yv = yy[i][j] + sv * dy;
                    let zg = model.ground_z(xv, yv);
                    let s = surface.sample_base(xv, yv, zg, model.z_min - 1.0e6);
                    if s.valid() && zg - s.z > 1e-5 && s.z >= model.z_min - 1e-3 {
                        count += 1;
                        sx_sum += xv;
                        sy_sum += yv;
                        h_sum += zg - s.z;
                    }
                }
            }
            if count == 0 {
                continue;
            }
            if count == 16 && center_active[i][j] {
                frac[i][j] = 1.0;
                continue;
            }
            let xb = sx_sum / count as f64;
            let yb = sy_sum / count as f64;
            let zg = model.ground_z(xb, yb);
            let s = surface.sample_base(xb, yb, zg, model.z_min - 1.0e6);
            if s.valid() && s.z.is_finite() && h_sum / count as f64 > 1e-5 {
                if s.z < model.z_min - 1e-4 {
                    return Err(ColumnDiscretizationError(
                        "Slip surface extends below model base elevation z_min.".into(),
                    ));
                }
                xx[i][j] = xb;
                yy[i][j] = yb;
                zb_grid[i][j] = s.z;
                zg_grid[i][j] = zg;
                dzdx_grid[i][j] = s.dz_dx;
                dzdy_grid[i][j] = s.dz_dy;
                h_grid[i][j] = h_sum / count as f64;
                frac[i][j] = count as f64 / 16.0;
            }
        }
    }
    let active_count = frac.iter().flatten().filter(|&&f| f > 0.0).count();
    if active_count < opts.min_columns {
        return Err(ColumnDiscretizationError(format!(
            "Too few active columns ({active_count} < {}).",
            opts.min_columns
        )));
    }

    // Sliding azimuth.
    let az_deg = if opts.sliding_mode == "right_to_left" {
        180.0
    } else if opts.sliding_mode == "left_to_right" {
        0.0
    } else if opts.sliding_mode == "custom" {
        opts.azimuth_deg.rem_euclid(360.0)
    } else if let SlipSurface::MultiPlaneWedge { planes, .. } = &kinematic {
        if planes.len() >= 2 {
            let n1 = planes[0].upward_normal();
            let n2 = planes[1].upward_normal();
            let line = [
                n1[1] * n2[2] - n1[2] * n2[1],
                n1[2] * n2[0] - n1[0] * n2[2],
                n1[0] * n2[1] - n1[1] * n2[0],
            ];
            if (line[0].powi(2) + line[1].powi(2)).sqrt() < 1e-9 {
                planes[0].dip_dir_deg.rem_euclid(360.0)
            } else {
                line[1].atan2(line[0]).to_degrees().rem_euclid(360.0)
            }
        } else {
            planes
                .first()
                .map(|p| p.dip_dir_deg.rem_euclid(360.0))
                .unwrap_or(180.0)
        }
    } else {
        let mut gx = 0.0;
        let mut gy = 0.0;
        for i in 0..nx {
            for j in 0..ny {
                if frac[i][j] > 0.0 {
                    let w = h_grid[i][j];
                    gx -= w * dzdx_grid[i][j];
                    gy -= w * dzdy_grid[i][j];
                }
            }
        }
        if (gx * gx + gy * gy).sqrt() < 1e-9 {
            180.0
        } else {
            gy.atan2(gx).to_degrees().rem_euclid(360.0)
        }
    };
    let psi = az_deg.to_radians();
    let (sx, sy) = (psi.cos(), psi.sin());
    let (tx, ty) = (-sy, sx);
    let s_grid: Vec<Vec<f64>> = (0..nx)
        .map(|i| (0..ny).map(|j| xx[i][j] * sx + yy[i][j] * sy).collect())
        .collect();
    let mut active_mask: Vec<Vec<bool>> = (0..nx)
        .map(|i| (0..ny).map(|j| frac[i][j] > 0.0).collect())
        .collect();
    let (crack_force_s, crack_z_act) = apply_tension_crack(
        &mut active_mask,
        &s_grid,
        &h_grid,
        &zg_grid,
        nx,
        ny,
        dx,
        dy,
        sx,
        sy,
        opts,
    )?;
    let max_h = (0..nx)
        .flat_map(|i| (0..ny).map(move |j| (i, j)))
        .filter(|&(i, j)| active_mask[i][j])
        .map(|(i, j)| h_grid[i][j])
        .fold(0.0, f64::max);
    if max_h < opts.min_depth {
        return Err(ColumnDiscretizationError(format!(
            "Maximum slip depth {max_h:.3} m < min_depth {:.3} m.",
            opts.min_depth
        )));
    }

    let mut n_cols = 0usize;
    for i in 0..nx {
        for j in 0..ny {
            if active_mask[i][j] {
                n_cols += 1;
            }
        }
    }
    let mut col_ix = Vec::with_capacity(n_cols);
    let mut col_iy = Vec::with_capacity(n_cols);
    let mut col_x = Vec::with_capacity(n_cols);
    let mut col_y = Vec::with_capacity(n_cols);
    let mut col_zb = Vec::with_capacity(n_cols);
    let mut col_zt = Vec::with_capacity(n_cols);
    let mut col_h = Vec::with_capacity(n_cols);
    let mut col_dzdx = Vec::with_capacity(n_cols);
    let mut col_dzdy = Vec::with_capacity(n_cols);
    let mut col_da = Vec::with_capacity(n_cols);
    for i in 0..nx {
        for j in 0..ny {
            if active_mask[i][j] {
                col_ix.push(i);
                col_iy.push(j);
                col_x.push(xx[i][j]);
                col_y.push(yy[i][j]);
                col_zb.push(zb_grid[i][j]);
                col_zt.push(zg_grid[i][j]);
                col_h.push(h_grid[i][j]);
                col_dzdx.push(dzdx_grid[i][j]);
                col_dzdy.push(dzdy_grid[i][j]);
                col_da.push(frac[i][j] * dx * dy);
            }
        }
    }

    let mut s = vec![0.0; n_cols];
    let mut t = vec![0.0; n_cols];
    let mut tan_as = vec![0.0; n_cols];
    let mut tan_at = vec![0.0; n_cols];
    let mut alpha_s = vec![0.0; n_cols];
    let mut sin_as = vec![0.0; n_cols];
    let mut cos_as = vec![0.0; n_cols];
    let mut jac = vec![0.0; n_cols];
    let mut area_base = vec![0.0; n_cols];
    let mut ns = vec![0.0; n_cols];
    let mut nt = vec![0.0; n_cols];
    let mut nz = vec![0.0; n_cols];
    let mut normal_xyz = vec![[0.0; 3]; n_cols];
    for i in 0..n_cols {
        s[i] = col_x[i] * sx + col_y[i] * sy;
        t[i] = col_x[i] * tx + col_y[i] * ty;
        tan_as[i] = -(col_dzdx[i] * sx + col_dzdy[i] * sy);
        tan_at[i] = -(col_dzdx[i] * tx + col_dzdy[i] * ty);
        alpha_s[i] = tan_as[i].atan();
        sin_as[i] = alpha_s[i].sin();
        cos_as[i] = alpha_s[i].cos();
        jac[i] = (1.0 + tan_as[i] * tan_as[i] + tan_at[i] * tan_at[i]).sqrt();
        area_base[i] = col_da[i] * jac[i];
        ns[i] = tan_as[i] / jac[i];
        nt[i] = tan_at[i] / jac[i];
        nz[i] = 1.0 / jac[i];
        normal_xyz[i] = [-col_dzdx[i] / jac[i], -col_dzdy[i] / jac[i], nz[i]];
    }
    let (sc, zc) = if let Some((c, z)) = surface.rotation_center_sz(az_deg) {
        (c, z)
    } else {
        let s_min = s.iter().copied().fold(f64::INFINITY, f64::min);
        let s_max = s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let z_max = col_zt.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        (
            0.5 * (s_min + s_max),
            z_max + 0.6 * (s_max - s_min).max(1.0),
        )
    };

    // Vertical sub-sampling.
    let n_sub = opts.n_sub.max(4);
    let fracs: Vec<f64> = (0..n_sub)
        .map(|k| (k as f64 + 0.5) / n_sub as f64)
        .collect();
    let mut z_samples: Vec<Vec<f64>> = Vec::with_capacity(n_cols);
    for i in 0..n_cols {
        z_samples.push(fracs.iter().map(|f| col_zb[i] + col_h[i] * f).collect());
    }
    let mat_sub = model.material_indices_columns(&col_x, &col_y, &z_samples, &mat_names);

    let mut mat_idx = vec![0usize; n_cols];
    for i in 0..n_cols {
        let z_basal = col_zb[i] + (1e-4f64).min(0.02 * col_h[i]);
        mat_idx[i] = model.material_indices_at(&[col_x[i]], &[col_y[i]], &[z_basal], &mat_names)[0];
    }
    if let SlipSurface::WeakLayerClipped { layers, .. } = &surface {
        for i in 0..n_cols {
            if let Some(k) = surface.strength_layer(col_x[i], col_y[i]) {
                if let Some(layer) = layers.get(k) {
                    if let Some(pos) = mat_names.iter().position(|n| n == &layer.material) {
                        mat_idx[i] = pos;
                    }
                }
            }
        }
    }
    for i in 0..n_cols {
        if materials[mat_idx[i]].infinite_strength() {
            return Err(ColumnDiscretizationError(
                "Slip surface passes through an infinite-strength material.".into(),
            ));
        }
    }

    let z_wt: Vec<f64> = (0..n_cols)
        .map(|i| model.water_z(col_x[i], col_y[i]).unwrap_or(f64::NAN))
        .collect();
    let gamma_dry: Vec<f64> = materials.iter().map(|m| m.gamma).collect();
    let gamma_sat: Vec<f64> = materials.iter().map(|m| m.gamma_sat).collect();
    let excess_flags: Vec<bool> = materials.iter().map(|m| m.excess_load).collect();
    let _use_water: Vec<bool> = materials.iter().map(|m| m.use_water).collect();
    let _hu_arr: Vec<f64> = materials.iter().map(|m| m.hu).collect();
    let bbar_arr: Vec<f64> = materials.iter().map(|m| m.bbar).collect();
    let total_stress: Vec<bool> = materials.iter().map(|m| m.total_stress()).collect();

    let mut submerged: Option<Vec<Vec<bool>>> = None;
    let mut level_top: Option<Vec<f64>> = None;
    let mut h_pond_grid: Option<Vec<f64>> = None;
    if opts.pore_mode == "water_table"
        && (z_wt.iter().any(|z| z.is_finite()) || !model.piezo_surfaces.is_empty())
    {
        let mut level = vec![vec![f64::NEG_INFINITY; n_sub]; n_cols];
        if z_wt.iter().any(|z| z.is_finite()) {
            for i in 0..n_cols {
                for k in 0..n_sub {
                    level[i][k] = z_wt[i];
                }
            }
        }
        for (m_i, mat) in materials.iter().enumerate() {
            if let Some(piezo) = model.piezo(&mat.piezo) {
                for i in 0..n_cols {
                    let zl = piezo.z_at(col_x[i], col_y[i]);
                    for k in 0..n_sub {
                        if mat_sub[i][k] == m_i {
                            level[i][k] = zl;
                        }
                    }
                }
            }
        }
        let mut sub = vec![vec![false; n_sub]; n_cols];
        let mut top = vec![f64::NAN; n_cols];
        for i in 0..n_cols {
            for k in 0..n_sub {
                sub[i][k] = z_samples[i][k] <= level[i][k];
            }
            top[i] = level[i][n_sub - 1];
        }
        submerged = Some(sub);
        level_top = Some(top);
    } else if opts.pore_mode == "grid" {
        if let Some(f) = &opts.pore_pressure_fn {
            let mut sub = vec![vec![false; n_sub]; n_cols];
            let mut h_pond = vec![0.0; n_cols];
            for i in 0..n_cols {
                for k in 0..n_sub {
                    sub[i][k] = f(col_x[i], col_y[i], z_samples[i][k]) > 1e-6;
                }
                h_pond[i] = f(col_x[i], col_y[i], col_zt[i]).max(0.0) / opts.gamma_w;
            }
            submerged = Some(sub);
            h_pond_grid = Some(h_pond);
        }
    }

    let mut sigma_v_soil = vec![0.0; n_cols];
    let mut w_soil = vec![0.0; n_cols];
    let mut z_cg = vec![0.0; n_cols];
    let dh = 1.0 / n_sub as f64;
    for i in 0..n_cols {
        let mut sv = 0.0;
        let mut zsum = 0.0;
        for k in 0..n_sub {
            let m = mat_sub[i][k];
            let gam = match &submerged {
                Some(sm) if sm[i][k] => gamma_sat[m],
                _ => gamma_dry[m],
            };
            sv += gam;
            zsum += gam * z_samples[i][k];
        }
        sigma_v_soil[i] = sv * dh * col_h[i];
        w_soil[i] = sigma_v_soil[i] * col_da[i];
        z_cg[i] = if sigma_v_soil[i] > 1e-9 {
            zsum * dh * col_h[i] / sigma_v_soil[i]
        } else {
            col_zb[i] + 0.5 * col_h[i]
        };
    }
    let mut w_pond = vec![0.0; n_cols];
    if let Some(lt) = &level_top {
        for i in 0..n_cols {
            let h_pond = if lt[i].is_finite() {
                (lt[i] - col_zt[i]).max(0.0)
            } else {
                0.0
            };
            w_pond[i] = opts.gamma_w * h_pond * col_da[i];
        }
    } else if let Some(hp) = &h_pond_grid {
        for i in 0..n_cols {
            w_pond[i] = opts.gamma_w * hp[i] * col_da[i];
        }
    }
    let w: Vec<f64> = w_soil.iter().zip(&w_pond).map(|(a, b)| a + b).collect();

    let mut dsig_exc = vec![0.0; n_cols];
    if excess_flags.iter().any(|&e| e) {
        for i in 0..n_cols {
            let mut acc = 0.0;
            for k in 0..n_sub {
                let m = mat_sub[i][k];
                if !excess_flags[m] {
                    continue;
                }
                let mut gam = match &submerged {
                    Some(sm) if sm[i][k] => gamma_sat[m],
                    _ => gamma_dry[m],
                };
                if let Some(sm) = &submerged {
                    if sm[i][k] {
                        gam -= opts.gamma_w;
                    }
                }
                acc += gam.max(0.0);
            }
            dsig_exc[i] = acc * dh * col_h[i];
        }
    }

    let mut acc = accumulate_surface_loads(
        &col_x, &col_y, &col_zt, &s, &col_da, dx, dy, sx, sy, tx, ty, sc, zc, opts,
    );
    let mut qs_p = vec![0.0; n_cols];
    let mut qt_p = vec![0.0; n_cols];
    let mut qz_p = vec![0.0; n_cols];
    let mut ms_p = vec![0.0; n_cols];
    let mut fx_p = vec![0.0; n_cols];
    let mut fy_p = vec![0.0; n_cols];

    let u_base = compute_basal_pore_pressure(
        model,
        materials,
        &col_x,
        &col_y,
        &col_zb,
        &z_wt,
        &mat_idx,
        &sigma_v_soil,
        &dsig_exc,
        opts,
    );
    let mut u_excess = vec![0.0; n_cols];
    let mut u_raw = vec![0.0; n_cols];
    let mut sigma_v_eff = vec![0.0; n_cols];
    let mut u = vec![0.0; n_cols];
    for i in 0..n_cols {
        u_excess[i] = bbar_arr[mat_idx[i]] * (dsig_exc[i] + acc.surcharge_qz_down[i]);
        u_raw[i] = u_base[i] + u_excess[i];
        sigma_v_eff[i] = (w[i] / col_da[i] + acc.surcharge_qz_down[i] - u_raw[i]).max(0.0);
        u[i] = if total_stress[mat_idx[i]] {
            0.0
        } else {
            u_raw[i]
        };
    }
    let mut crack_moment = 0.0;
    for (f_c, z_act) in &crack_z_act {
        crack_moment += (zc - z_act) * f_c;
    }

    let support_hits = intersect_bolts(
        &surface, &col_x, &col_y, &cos_as, &sin_as, sx, sy, tx, ty, sc, zc, opts, &mut acc,
        &mut qs_p, &mut qt_p, &mut qz_p, &mut ms_p, &mut fx_p, &mut fy_p,
    );

    Ok(ColumnGrid {
        ix: col_ix,
        iy: col_iy,
        nx_grid: nx,
        ny_grid: ny,
        dx,
        dy,
        x: col_x,
        y: col_y,
        z_base: col_zb,
        z_top: col_zt,
        z_cg,
        h: col_h,
        d_a: col_da,
        area_base,
        azimuth_deg: az_deg,
        s,
        t,
        sc,
        zc,
        dz_dx: col_dzdx,
        dz_dy: col_dzdy,
        tan_alpha_s: tan_as,
        tan_alpha_t: tan_at,
        alpha_s,
        sin_alpha_s: sin_as,
        cos_alpha_s: cos_as,
        jacobian: jac,
        ns,
        nt,
        nz,
        normal_xyz,
        w,
        u,
        u_excess,
        sigma_v_eff,
        mat_idx,
        materials: materials.to_vec(),
        material_colors: colors,
        surface,
        kh: opts.kh,
        kv: opts.kv,
        qs_active: acc.qs_a,
        qt_active: acc.qt_a,
        qz_active: acc.qz_a,
        ms_active: acc.ms_a,
        qs_passive: qs_p,
        qt_passive: qt_p,
        qz_passive: qz_p,
        ms_passive: ms_p,
        fx_active: acc.fx_a,
        fy_active: acc.fy_a,
        fx_passive: fx_p,
        fy_passive: fy_p,
        crack_water_force_s: crack_force_s,
        crack_water_moment: crack_moment,
        support_hits,
    })
}
