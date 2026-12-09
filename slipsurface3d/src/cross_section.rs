//! 2D cross-section extraction, F_3D / F_2D end-effect analysis, and 2D exporter.

use serde_json::{json, Value};

use crate::analysis::{run_analysis_3d, AnalysisResults3D};
use crate::design::apply_design_to_loads;
use crate::geometry::surfaces::{EllipsoidSurface, SlipSurface};
use crate::geometry::terrain::{HorizonSurface, SlopeModel3D, WeakLayer3D};
use crate::lem::column_grid::ColumnOptions;
use crate::lem::columns::discretize_columns;
use crate::lem::solve_surface_3d;
use crate::loads::{LoadSet3D, PatchLoad3D};
use crate::project_model::Project3D;

#[derive(Clone, Debug)]
pub struct CrossSection2DResult {
    pub y0: f64,
    pub x_profile: Vec<f64>,
    pub z_ground: Vec<f64>,
    pub z_slip: Vec<f64>,
    pub z_water: Option<Vec<f64>>,
    pub fos_3d_by_method: Vec<(String, f64)>,
    pub fos_2d_by_method: Vec<(String, f64)>,
    pub end_effect_ratios: Vec<(String, f64)>,
    pub primary_method: String,
    pub primary_fos_3d: f64,
    pub primary_fos_2d: f64,
    pub primary_ratio_3d_2d: f64,
}

pub fn compare_2d_cross_section(
    project: &Project3D,
    results: Option<&AnalysisResults3D>,
    y0: Option<f64>,
    n_slices_2d: usize,
    n_profile_pts: usize,
) -> Result<CrossSection2DResult, String> {
    let owned;
    let res3d = if let Some(r) = results {
        r
    } else {
        owned = run_analysis_3d(project, None, None, None)?;
        &owned
    };
    let mdl3d = &res3d.model;
    let surf3d = &res3d.critical_surface;
    let an = &project.analysis;
    let y_sec = y0.unwrap_or_else(|| {
        let total = res3d.columns.total_weight().max(1e-9);
        res3d
            .columns
            .w
            .iter()
            .zip(&res3d.columns.y)
            .map(|(w, y)| w * y)
            .sum::<f64>()
            / total
    });
    let y_sec = y_sec.clamp(mdl3d.y_min, mdl3d.y_max);

    let mut xs: Vec<f64> = (0..n_profile_pts.max(21))
        .map(|i| {
            mdl3d.x_min
                + (mdl3d.x_max - mdl3d.x_min) * i as f64 / (n_profile_pts.max(21) - 1) as f64
        })
        .collect();
    let mut more = Vec::new();
    for (_, h) in &mdl3d.layers {
        if let HorizonSurface::Extruded { profile, .. } = h {
            more.extend(profile.iter().map(|p| p[0]));
        }
        if let HorizonSurface::Grid { x_coords, .. } = h {
            more.extend(x_coords.iter().copied());
        }
    }
    if let Some(h) = &mdl3d.water_table {
        if let HorizonSurface::Extruded { profile, .. } = h {
            more.extend(profile.iter().map(|p| p[0]));
        }
    }
    xs.extend(
        more.into_iter()
            .filter(|&x| x >= mdl3d.x_min - 1e-9 && x <= mdl3d.x_max + 1e-9),
    );
    xs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    xs.dedup_by(|a, b| (*a - *b).abs() < 1e-8);
    let zg: Vec<f64> = xs.iter().map(|&x| mdl3d.ground_z(x, y_sec)).collect();
    let zs: Vec<f64> = xs.iter().map(|&x| surf3d.z_at(x, y_sec)).collect();
    let zw: Option<Vec<f64>> = mdl3d.water_z(xs[0], y_sec).map(|_| {
        xs.iter()
            .map(|&x| mdl3d.water_z(x, y_sec).unwrap_or(f64::NAN))
            .collect()
    });

    let y_lo = y_sec - 0.5;
    let y_hi = y_sec + 0.5;
    let ground_2d = HorizonSurface::from_extruded(
        xs.iter().zip(&zg).map(|(&x, &z)| [x, z]).collect(),
        format!("2D Ground (y={y_sec:.2})"),
    );
    let mut layers_2d = Vec::new();
    for (mat, h_surf) in &mdl3d.layers {
        let prof: Vec<[f64; 2]> = xs.iter().map(|&x| [x, h_surf.z_at(x, y_sec)]).collect();
        layers_2d.push((
            mat.clone(),
            HorizonSurface::from_extruded(prof, h_surf.name()),
        ));
    }
    let wt_2d = zw.as_ref().map(|v| {
        HorizonSurface::from_extruded(
            xs.iter().zip(v).map(|(&x, &z)| [x, z]).collect(),
            "2D Water Table",
        )
    });
    let weak_2d: Vec<WeakLayer3D> = mdl3d
        .weak_layers
        .iter()
        .map(|wl| WeakLayer3D {
            name: wl.name.clone(),
            material: wl.material.clone(),
            horizon: HorizonSurface::from_extruded(
                xs.iter().map(|&x| [x, wl.horizon.z_at(x, y_sec)]).collect(),
                wl.horizon.name(),
            ),
            thickness: wl.thickness,
        })
        .collect();
    let piezo_2d: Vec<(String, HorizonSurface)> = mdl3d
        .piezo_surfaces
        .iter()
        .map(|(n, h)| {
            (
                n.clone(),
                HorizonSurface::from_extruded(
                    xs.iter().map(|&x| [x, h.z_at(x, y_sec)]).collect(),
                    h.name(),
                ),
            )
        })
        .collect();
    let fill_2d: Vec<(String, HorizonSurface)> = mdl3d
        .fill_layers
        .iter()
        .map(|(m, h)| {
            (
                m.clone(),
                HorizonSurface::from_extruded(
                    xs.iter().map(|&x| [x, h.z_at(x, y_sec)]).collect(),
                    h.name(),
                ),
            )
        })
        .collect();
    let mdl_2d = SlopeModel3D {
        x_min: mdl3d.x_min,
        x_max: mdl3d.x_max,
        y_min: y_lo,
        y_max: y_hi,
        z_min: mdl3d.z_min,
        ground: ground_2d,
        layers: layers_2d,
        profile_regions: mdl3d.profile_regions.clone(),
        water_table: wt_2d,
        name: format!("{} [2D Section y={y_sec:.2} m]", mdl3d.name),
        weak_layers: weak_2d,
        piezo_surfaces: piezo_2d,
        fill_layers: fill_2d,
    };

    let surf_2d = if let SlipSurface::Ellipsoid(e) = surf3d {
        if (e.azimuth_deg % 180.0).abs() < 1e-6 {
            let eta = (y_sec - e.yc) / e.ry.max(1e-9);
            if eta.abs() < 0.995 {
                let scale = (1.0 - eta * eta).max(1e-6).sqrt();
                SlipSurface::Ellipsoid(EllipsoidSurface::new(
                    e.xc,
                    y_sec,
                    e.zc,
                    e.rx * scale,
                    1.0e9,
                    e.rz * scale,
                    e.azimuth_deg,
                ))
            } else {
                extruded_mesh_section(surf3d, &mdl3d, y_sec, y_lo, y_hi)?
            }
        } else {
            extruded_mesh_section(surf3d, &mdl3d, y_sec, y_lo, y_hi)?
        }
    } else {
        extruded_mesh_section(surf3d, &mdl3d, y_sec, y_lo, y_hi)?
    };

    let mut patch_2d: Vec<PatchLoad3D> = Vec::new();
    for pl in &project.patch_loads {
        if pl.y1 <= y_sec && y_sec <= pl.y2 {
            patch_2d.push(PatchLoad3D {
                y1: y_lo,
                y2: y_hi,
                ..pl.clone()
            });
        }
    }
    let col_opts_3d = project.build_column_options(Some(res3d.governing_kv))?;
    let az_2d = if res3d.columns.azimuth_deg < 90.0 || res3d.columns.azimuth_deg > 270.0 {
        0.0
    } else {
        180.0
    };
    let opts_2d = ColumnOptions {
        nx: n_slices_2d.max(12),
        ny: 1,
        n_sub: col_opts_3d.n_sub,
        gamma_w: col_opts_3d.gamma_w,
        pore_mode: col_opts_3d.pore_mode.clone(),
        ru: col_opts_3d.ru,
        kh: col_opts_3d.kh,
        kv: col_opts_3d.kv,
        sliding_mode: "custom".into(),
        azimuth_deg: az_2d,
        min_depth: col_opts_3d.min_depth,
        min_columns: 4,
        loads: Some(apply_design_to_loads(
            LoadSet3D {
                patch_loads: patch_2d,
                point_loads: Vec::new(),
                bolts: Vec::new(),
                tension_crack: project.tension_crack.clone(),
            },
            &project.design,
        )),
        pore_pressure_fn: col_opts_3d.pore_pressure_fn.clone(),
    };
    let materials = project.build_materials();
    let cols_2d = discretize_columns(
        &mdl_2d,
        &surf_2d,
        &materials,
        &opts_2d,
        Some(&project.material_colors()),
    )
    .map_err(|e| e.to_string())?;

    let mut fos_3d = Vec::new();
    let mut fos_2d = Vec::new();
    let mut ratios = Vec::new();
    for (meth, mr3) in &res3d.method_results {
        fos_3d.push((meth.clone(), mr3.fos));
        let mr2 = solve_surface_3d(
            &cols_2d,
            meth,
            an.tolerance,
            an.max_iter,
            an.m_alpha_min,
            &an.gle_interslice,
        );
        let f2 = if mr2.ok() { mr2.fos } else { f64::NAN };
        fos_2d.push((meth.clone(), f2));
        let ratio = if mr3.fos.is_finite() && f2.is_finite() && f2 > 0.0 {
            mr3.fos / f2
        } else {
            f64::NAN
        };
        ratios.push((meth.clone(), ratio));
    }
    let prim = res3d.primary_method.clone();
    let f3 = fos_3d
        .iter()
        .find(|(k, _)| k == &prim)
        .map(|(_, f)| *f)
        .unwrap_or(res3d.critical_fos());
    let f2 = fos_2d
        .iter()
        .find(|(k, _)| k == &prim)
        .map(|(_, f)| *f)
        .unwrap_or(f64::NAN);
    let rat = ratios
        .iter()
        .find(|(k, _)| k == &prim)
        .map(|(_, r)| *r)
        .unwrap_or(f64::NAN);

    Ok(CrossSection2DResult {
        y0: y_sec,
        x_profile: xs,
        z_ground: zg,
        z_slip: zs,
        z_water: zw,
        fos_3d_by_method: fos_3d,
        fos_2d_by_method: fos_2d,
        end_effect_ratios: ratios,
        primary_method: prim,
        primary_fos_3d: f3,
        primary_fos_2d: f2,
        primary_ratio_3d_2d: rat,
    })
}

fn extruded_mesh_section(
    surf: &SlipSurface,
    mdl3d: &SlopeModel3D,
    y_sec: f64,
    y_lo: f64,
    y_hi: f64,
) -> Result<SlipSurface, String> {
    let (fx0, fx1, _, _) = surf.footprint_bounds();
    let x0 = mdl3d.x_min.max(fx0);
    let x1 = mdl3d.x_max.min(fx1);
    let dense: Vec<f64> = (0..401)
        .map(|i| x0 + (x1 - x0) * i as f64 / 400.0)
        .collect();
    let z: Vec<f64> = dense.iter().map(|&x| surf.z_at(x, y_sec)).collect();
    let valid: Vec<usize> = (0..dense.len()).filter(|&i| z[i].is_finite()).collect();
    if valid.len() < 5 {
        return Err(format!(
            "3D slip surface has insufficient active trace at section y={y_sec:.3} m."
        ));
    }
    let mut vertices = Vec::new();
    for &i in &valid {
        vertices.push([dense[i], y_lo, z[i]]);
    }
    for &i in &valid {
        vertices.push([dense[i], y_hi, z[i]]);
    }
    Ok(SlipSurface::Mesh {
        vertices,
        faces: None,
        auto_orient: true,
    })
}

pub fn build_2d_slp_dict(
    project: &Project3D,
    y0: Option<f64>,
    n_pts: usize,
) -> Result<Value, String> {
    let mdl = project.build_model()?;
    let y_sec = y0.unwrap_or(0.5 * (mdl.y_min + mdl.y_max));
    let xs: Vec<f64> = (0..n_pts.max(11))
        .map(|i| mdl.x_min + (mdl.x_max - mdl.x_min) * i as f64 / (n_pts.max(11) - 1) as f64)
        .collect();
    let zg: Vec<f64> = xs.iter().map(|&x| mdl.ground_z(x, y_sec)).collect();
    let top_chain: Vec<[f64; 2]> = xs.iter().zip(&zg).map(|(&x, &z)| [x, z]).collect();
    let mut external = vec![[mdl.x_min, mdl.z_min], [mdl.x_max, mdl.z_min]];
    external.extend(top_chain.iter().rev().cloned());
    let mut mat_bounds = Vec::new();
    let mut assignments = Vec::new();
    let xm = 0.5 * (mdl.x_min + mdl.x_max);
    for (idx, (mname, h)) in mdl.layers.iter().enumerate() {
        let zh: Vec<f64> = xs.iter().map(|&x| h.z_at(x, y_sec)).collect();
        if idx > 0 {
            mat_bounds.push(
                xs.iter()
                    .zip(&zh)
                    .map(|(&x, &z)| vec![x, z])
                    .collect::<Vec<_>>(),
            );
        }
        let z_top = h.z_at(xm, y_sec);
        let z_bot = if idx + 1 < mdl.layers.len() {
            mdl.layers[idx + 1].1.z_at(xm, y_sec)
        } else {
            mdl.z_min
        };
        if z_top > z_bot + 1e-3 {
            assignments.push(json!({
                "point": [xm, 0.5 * (z_top + z_bot)],
                "material": mname
            }));
        }
    }
    let zw: Option<Vec<Vec<f64>>> = mdl.water_z(xs[0], y_sec).map(|_| {
        xs.iter()
            .map(|&x| vec![x, mdl.water_z(x, y_sec).unwrap_or(f64::NAN)])
            .collect()
    });
    let an = &project.analysis;
    let fdir = if ["auto", "right_to_left", "left_to_right"].contains(&an.sliding_mode.as_str()) {
        an.sliding_mode.clone()
    } else if an.azimuth_deg < 90.0 || an.azimuth_deg > 270.0 {
        "left_to_right".into()
    } else {
        "right_to_left".into()
    };
    let allowed = [
        "ordinary",
        "bishop",
        "janbu_simplified",
        "janbu_corrected",
        "spencer",
        "gle_mp",
    ];
    let mut meths: Vec<String> = an
        .methods
        .iter()
        .filter(|m| allowed.contains(&m.as_str()))
        .cloned()
        .collect();
    if meths.is_empty() {
        meths = vec!["bishop".into(), "spencer".into()];
    }
    Ok(json!({
        "format": "slipsurface-le",
        "version": 2,
        "summary": {
            "title": format!("{} — 2D Section y={:.2} m", project.summary.title, y_sec),
            "author": project.summary.author,
            "company": project.summary.company,
            "comments": if project.summary.notes.is_empty() { Vec::<String>::new() } else { vec![project.summary.notes.clone()] }
        },
        "materials": project.materials,
        "geometry": {
            "external": external,
            "material_boundaries": mat_bounds,
            "assignments": assignments,
            "water_table": zw
        },
        "loads": [],
        "supports": [],
        "settings": {
            "general": {"failure_direction": fdir, "units": "metric"},
            "methods": {
                "methods": meths,
                "n_slices": an.nx,
                "tolerance": an.tolerance,
                "max_iter": an.max_iter,
                "interslice_function": an.gle_interslice
            },
            "groundwater": {
                "mode": if zw.is_some() { "water_table" } else if an.pore_mode == "ru" { "ru" } else { "none" },
                "gamma_w": an.gamma_w,
                "ru": an.ru
            },
            "seismic": {"kh": an.kh, "kv": an.kv},
            "advanced": {"m_alpha_min": an.m_alpha_min}
        }
    }))
}

pub fn export_2d_slp_json(
    path: &std::path::Path,
    project: &Project3D,
    y0: Option<f64>,
) -> Result<(), String> {
    let v = build_2d_slp_dict(project, y0, 41)?;
    let text = serde_json::to_string_pretty(&v).map_err(|e| e.to_string())?;
    std::fs::write(path, text).map_err(|e| e.to_string())
}
