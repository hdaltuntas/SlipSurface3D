//! Import a 2D SlipSurfaceIQ-LE (`.slp.json`) project and extrude it along Y.

use std::path::Path;

use serde_json::Value;

use crate::geometry::surfaces::SlipSurface;
use crate::geometry::terrain::{build_2d_profile_regions, HorizonSurface};
use crate::lem::column_grid::GAMMA_W;
use crate::loads::{PatchLoad3D, PointLoad3D, SupportType3D, TensionCrack3D};
use crate::materials::MaterialSpec3D;
use crate::optimizer::search::EFFORT_PRESETS;
use crate::project_model::{
    AnalysisSettings3D, BoltSpec, Project3D, ProjectSummary3D, SurfaceConfig3D, FORMAT_3D,
};

pub fn import_2d_project(
    source: &Path,
    y_min: f64,
    y_max: f64,
    extrude_surface_as_cylinder: bool,
) -> Result<Project3D, String> {
    let text = std::fs::read_to_string(source).map_err(|e| e.to_string())?;
    let v: Value = serde_json::from_str(&text).map_err(|e| e.to_string())?;
    import_2d_value(&v, y_min, y_max, extrude_surface_as_cylinder)
}

fn f(v: &Value, key: &str, default: f64) -> f64 {
    v.get(key).and_then(|x| x.as_f64()).unwrap_or(default)
}
fn s(v: &Value, key: &str, default: &str) -> String {
    v.get(key)
        .and_then(|x| x.as_str())
        .unwrap_or(default)
        .to_string()
}

pub fn import_2d_value(
    data: &Value,
    y_min: f64,
    y_max: f64,
    extrude_surface_as_cylinder: bool,
) -> Result<Project3D, String> {
    if y_max <= y_min {
        return Err("Extrusion span requires y_max > y_min.".into());
    }
    if data.get("format").and_then(|x| x.as_str()) == Some(FORMAT_3D) {
        return Project3D::from_json(data);
    }
    if let Some(fmt) = data.get("format").and_then(|x| x.as_str()) {
        if fmt != "slipsurface-le" {
            return Err(format!("Unrecognized 2D project format: {fmt:?}."));
        }
    }
    let sum2 = data.get("summary").cloned().unwrap_or(Value::Null);
    let comments: Vec<String> = sum2
        .get("comments")
        .and_then(|x| x.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|v| v.as_str().map(|s| s.to_string()))
                .collect()
        })
        .unwrap_or_default();
    let summary = ProjectSummary3D {
        title: format!("{} (3D Extruded)", s(&sum2, "title", "Imported 2D Project")),
        author: s(&sum2, "author", ""),
        company: s(&sum2, "company", ""),
        date_created: String::new(),
        notes: comments.join("\n"),
    };
    let mut mats: Vec<MaterialSpec3D> = match data.get("materials").and_then(|x| x.as_array()) {
        Some(arr) => arr
            .iter()
            .enumerate()
            .map(|(i, m)| {
                serde_json::from_value(m.clone())
                    .map_err(|e| format!("Invalid material {}: {e}", i + 1))
            })
            .collect::<Result<_, _>>()?,
        None => Vec::new(),
    };
    if mats.is_empty() {
        mats.push(MaterialSpec3D::default());
    }
    let geom2 = data.get("geometry").cloned().unwrap_or(Value::Null);
    let ext_val = geom2
        .get("external")
        .ok_or("2D project has no external boundary in geometry.external.")?;
    let external: Vec<[f64; 2]> = ext_val
        .as_array()
        .ok_or("geometry.external must be an array")?
        .iter()
        .filter_map(|p| {
            let a = p.as_array()?;
            Some([a.first()?.as_f64()?, a.get(1)?.as_f64()?])
        })
        .collect();
    let mut boundaries: Vec<Vec<[f64; 2]>> = Vec::new();
    if let Some(arr) = geom2.get("material_boundaries").and_then(|x| x.as_array()) {
        for b in arr {
            let line: Vec<[f64; 2]> = b
                .as_array()
                .map(|a| {
                    a.iter()
                        .filter_map(|p| {
                            let q = p.as_array()?;
                            Some([q.first()?.as_f64()?, q.get(1)?.as_f64()?])
                        })
                        .collect()
                })
                .unwrap_or_default();
            if line.len() >= 2 {
                boundaries.push(line);
            }
        }
    }
    let mut assignments: Vec<(f64, f64, String)> = Vec::new();
    if let Some(arr) = geom2.get("assignments").and_then(|x| x.as_array()) {
        for a in arr {
            let pt = a.get("point").and_then(|p| p.as_array());
            let mat = a
                .get("material")
                .and_then(|m| m.as_str())
                .unwrap_or("")
                .to_string();
            if let Some(p) = pt {
                if p.len() >= 2 {
                    if let (Some(x), Some(z)) = (p[0].as_f64(), p[1].as_f64()) {
                        // An unassigned point keeps the default material.
                        if !mat.is_empty() {
                            assignments.push((x, z, mat));
                        }
                    }
                }
            }
        }
    }
    let (ground_prof, regions, z_min) =
        build_2d_profile_regions(&external, &boundaries, &assignments, &mats[0].name);
    let x_min = ground_prof.first().map(|p| p[0]).unwrap_or(0.0);
    let x_max = ground_prof.last().map(|p| p[0]).unwrap_or(1.0);
    let ground = HorizonSurface::from_extruded(ground_prof.clone(), "Extruded Ground");
    let water = match geom2.get("water_table") {
        Some(Value::Null) | None => None,
        Some(w) => {
            let prof: Vec<[f64; 2]> = w
                .as_array()
                .map(|a| {
                    a.iter()
                        .filter_map(|p| {
                            let q = p.as_array()?;
                            Some([q.first()?.as_f64()?, q.get(1)?.as_f64()?])
                        })
                        .collect()
                })
                .unwrap_or_default();
            if prof.is_empty() {
                None
            } else {
                Some(HorizonSurface::from_extruded(prof, "Extruded Water Table"))
            }
        }
    };
    let st2 = data.get("settings").cloned().unwrap_or(Value::Null);
    let gen2 = st2.get("general").cloned().unwrap_or(Value::Null);
    let meth2 = st2.get("methods").cloned().unwrap_or(Value::Null);
    let gw2 = st2.get("groundwater").cloned().unwrap_or(Value::Null);
    let seis2 = st2.get("seismic").cloned().unwrap_or(Value::Null);
    let adv2 = st2.get("advanced").cloned().unwrap_or(Value::Null);
    let fdir = s(&gen2, "failure_direction", "right_to_left");
    let sliding_mode = if ["auto", "right_to_left", "left_to_right"].contains(&fdir.as_str()) {
        fdir.clone()
    } else {
        "auto".into()
    };
    let az_deg = if sliding_mode == "left_to_right" {
        0.0
    } else {
        180.0
    };
    let valid_methods = [
        "ordinary",
        "bishop",
        "janbu_simplified",
        "janbu_corrected",
        "spencer",
        "gle_mp",
        "cheng_yip",
    ];
    let mut methods_3d: Vec<String> = meth2
        .get("methods")
        .and_then(|x| x.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|v| v.as_str())
                .map(|s| s.to_string())
                .filter(|s| valid_methods.contains(&s.as_str()))
                .collect()
        })
        .unwrap_or_default();
    if methods_3d.is_empty() {
        methods_3d = vec!["bishop".into(), "janbu_simplified".into(), "spencer".into()];
    }
    let nx_3d = f(&meth2, "n_slices", 30.0).round().clamp(10.0, 80.0) as usize;
    let ny_3d = ((nx_3d as f64 * ((y_max - y_min) / (x_max - x_min).max(1.0)).min(1.0)).round()
        as usize)
        .max(12);

    let mut patch_loads = Vec::new();
    let mut point_loads = Vec::new();
    if let Some(arr) = data.get("loads").and_then(|x| x.as_array()) {
        for (idx, ld) in arr.iter().enumerate() {
            let kind = ld.get("kind").and_then(|x| x.as_str()).unwrap_or("");
            if kind == "distributed" {
                let pts = ld.get("points").and_then(|x| x.as_array());
                let q = ld.get("q").and_then(|x| x.as_array());
                if let (Some(pts), Some(q)) = (pts, q) {
                    if pts.len() >= 2 && q.len() >= 2 {
                        let p1 = pts[0].as_array();
                        let p2 = pts[1].as_array();
                        if let (Some(p1), Some(p2)) = (p1, p2) {
                            if p1.len() >= 2 && p2.len() >= 2 {
                                let (lx1, lz1, lx2, lz2) = (
                                    p1[0].as_f64().unwrap_or(0.0),
                                    p1[1].as_f64().unwrap_or(0.0),
                                    p2[0].as_f64().unwrap_or(0.0),
                                    p2[1].as_f64().unwrap_or(0.0),
                                );
                                let q1 = q[0].as_f64().unwrap_or(0.0);
                                let q2 = q[1].as_f64().unwrap_or(q1);
                                let mut plunge = 90.0;
                                let mut az_l = 180.0;
                                if s(ld, "orientation", "vertical") == "normal"
                                    && (lx2 - lx1).abs() > 1e-6
                                {
                                    let slope = (lz2 - lz1) / (lx2 - lx1);
                                    let nx_in = slope;
                                    let nz_in = -1.0;
                                    let norm = (nx_in * nx_in + nz_in * nz_in).sqrt();
                                    az_l = if nx_in >= 0.0 { 0.0 } else { 180.0 };
                                    plunge = (nz_in.abs() / norm).asin().to_degrees();
                                }
                                patch_loads.push(PatchLoad3D {
                                    x1: lx1,
                                    x2: lx2,
                                    y1: y_min,
                                    y2: y_max,
                                    q1,
                                    q2: Some(q2),
                                    azimuth_deg: az_l,
                                    plunge_deg: plunge,
                                    name: format!("2D Distributed Load {}", idx + 1),
                                    from_stage: 0,
                                });
                            }
                        }
                    }
                }
            } else if kind == "line" {
                let p = ld.get("point").and_then(|x| x.as_array());
                if let Some(p) = p {
                    if p.len() >= 2 {
                        let px = p[0].as_f64().unwrap_or(0.0);
                        let pz = p[1].as_f64().unwrap_or(0.0);
                        let mag = f(ld, "magnitude", 0.0);
                        let ang2d = f(ld, "angle", 270.0);
                        let fx_m = ang2d.to_radians().cos();
                        let fz_m = ang2d.to_radians().sin();
                        let az_pt = if fx_m >= 0.0 { 0.0 } else { 180.0 };
                        let plunge_pt = (-fz_m).atan2(fx_m.abs()).to_degrees();
                        let n_pts_y = (((y_max - y_min) / 2.5).round() as usize).max(4);
                        let dy = (y_max - y_min) / n_pts_y as f64;
                        for j in 0..n_pts_y {
                            point_loads.push(PointLoad3D {
                                x: px,
                                y: y_min + (j as f64 + 0.5) * dy,
                                z: pz,
                                magnitude_kn: mag * dy,
                                azimuth_deg: az_pt,
                                plunge_deg: plunge_pt,
                                name: format!("Line Load {}.{}", idx + 1, j + 1),
                                from_stage: 0,
                            });
                        }
                    }
                }
            }
        }
    }

    let mut support_types: Vec<SupportType3D> = Vec::new();
    let mut spacing_map: std::collections::HashMap<String, f64> = std::collections::HashMap::new();
    if let Some(arr) = data.get("support_types").and_then(|x| x.as_array()) {
        for st in arr {
            let name = s(st, "name", "Support 1");
            let sp_y = f(st, "spacing", 2.0).max(0.5);
            spacing_map.insert(name.clone(), sp_y);
            let kind2 = s(st, "kind", "grouted_tieback");
            let kind3 = if [
                "end_anchored",
                "grouted_tieback",
                "soil_nail",
                "micropile",
                "geotextile",
            ]
            .contains(&kind2.as_str())
            {
                kind2
            } else {
                "grouted_tieback".into()
            };
            support_types.push(SupportType3D {
                name,
                kind: kind3,
                tensile_kn: f(st, "tensile", 200.0),
                plate_kn: f(st, "plate", 150.0),
                bond_strength_kn_m: f(st, "bond_strength", f(st, "pullout", 60.0)),
                bond_length_m: f(st, "bond_length", 5.0),
                pile_shear_kn: f(st, "pile_shear", 100.0),
                application: s(st, "application", "active"),
                color: s(st, "color", "#d9534f"),
            });
        }
    }
    let mut bolts = Vec::new();
    if let Some(arr) = data.get("supports").and_then(|x| x.as_array()) {
        for (idx_s, sp) in arr.iter().enumerate() {
            let st_name = s(sp, "type", "");
            let sp_y = spacing_map.get(&st_name).copied().unwrap_or(2.0);
            let n_rows = (((y_max - y_min) / sp_y).floor() as usize).max(1);
            let ys: Vec<f64> = if n_rows > 1 {
                (0..n_rows)
                    .map(|i| {
                        y_min + 0.5 * sp_y + (y_max - y_min - sp_y) * i as f64 / (n_rows - 1) as f64
                    })
                    .collect()
            } else {
                vec![0.5 * (y_min + y_max)]
            };
            let a = sp.get("a").and_then(|x| x.as_array());
            let b = sp.get("b").and_then(|x| x.as_array());
            if let (Some(a), Some(b)) = (a, b) {
                if a.len() >= 2 && b.len() >= 2 {
                    let (ax, az) = (a[0].as_f64().unwrap_or(0.0), a[1].as_f64().unwrap_or(0.0));
                    let (bx, bz) = (b[0].as_f64().unwrap_or(0.0), b[1].as_f64().unwrap_or(0.0));
                    for (r_i, yb) in ys.iter().enumerate() {
                        bolts.push(BoltSpec {
                            head: [ax, *yb, az],
                            tip: [bx, *yb, bz],
                            kind: st_name.clone(),
                            label: Some(format!("Bolt {}.{}", idx_s + 1, r_i + 1)),
                            from_stage: 0,
                        });
                    }
                }
            }
        }
    }
    let tc = geom2
        .get("tension_crack")
        .and_then(|x| x.as_array())
        .and_then(|arr| {
            if arr.len() < 2 {
                return None;
            }
            let pts: Vec<[f64; 2]> = arr
                .iter()
                .filter_map(|p| {
                    let q = p.as_array()?;
                    Some([q.first()?.as_f64()?, q.get(1)?.as_f64()?])
                })
                .collect();
            let depth = pts
                .iter()
                .map(|p| (ground.z_at(p[0], 0.0) - p[1]).max(0.0))
                .fold(0.0, f64::max);
            if depth > 0.0 {
                Some(TensionCrack3D {
                    depth_m: depth,
                    water_fill_fraction: f(&gw2, "crack_water", 0.0).clamp(0.0, 1.0),
                })
            } else {
                None
            }
        });

    let surf2 = data.get("surfaces").cloned().unwrap_or(Value::Null);
    let mut mode = "search".to_string();
    let mut user_surface: Option<SlipSurface> = None;
    if let Some(uc) = surf2.get("user_circle").and_then(|x| x.as_array()) {
        if uc.len() == 3 {
            mode = "user".into();
            let cx = uc[0].as_f64().unwrap_or(0.0);
            let cz = uc[1].as_f64().unwrap_or(0.0);
            let cr = uc[2].as_f64().unwrap_or(1.0);
            user_surface = if extrude_surface_as_cylinder {
                Some(SlipSurface::cylinder(
                    cx,
                    cz,
                    cr,
                    0.5 * (y_min + y_max),
                    az_deg,
                ))
            } else {
                Some(SlipSurface::sphere(cx, 0.5 * (y_min + y_max), cz, cr))
            };
        }
    }
    let effort = {
        let e = s(&surf2, "effort", "normal");
        if EFFORT_PRESETS.iter().any(|(k, _)| *k == e) {
            e
        } else {
            "normal".into()
        }
    };
    let project = Project3D {
        summary,
        materials: mats,
        x_min,
        x_max,
        y_min,
        y_max,
        z_min,
        ground: Some(ground),
        layers: Vec::new(),
        profile_regions: regions,
        boreholes: Vec::new(),
        water_table: water,
        patch_loads,
        point_loads,
        support_types,
        bolts,
        tension_crack: tc,
        seepage_bc: None,
        analysis: AnalysisSettings3D {
            methods: methods_3d.clone(),
            nx: nx_3d,
            ny: ny_3d,
            n_sub: 20,
            tolerance: f(&meth2, "tolerance", 1e-4),
            max_iter: f(&meth2, "max_iter", 75.0) as usize,
            sliding_mode,
            azimuth_deg: az_deg,
            pore_mode: s(&gw2, "method", "water_table"),
            gamma_w: f(&gw2, "gamma_w", GAMMA_W),
            ru: f(&gw2, "ru", 0.0),
            kh: f(&seis2, "kh", 0.0),
            kv: f(&seis2, "kv", 0.0),
            both_kv_signs: seis2
                .get("both_vertical")
                .and_then(|x| x.as_bool())
                .unwrap_or(false),
            min_depth: f(&adv2, "min_depth", 0.05),
            m_alpha_min: f(
                &adv2,
                "m_alpha_min",
                crate::lem::common::M_ALPHA_MIN_DEFAULT,
            ),
            check_admissibility: adv2
                .get("check_admissibility")
                .and_then(|x| x.as_bool())
                .unwrap_or(true),
            gle_interslice: s(&meth2, "interslice_function", "half-sine"),
            n_workers: 1,
        },
        surface_config: SurfaceConfig3D {
            mode,
            surface_kind: "ellipsoid".into(),
            effort,
            primary_method: methods_3d[0].clone(),
            seed: f(&surf2, "seed", 42.0) as u64,
            user_surface,
            ..Default::default()
        },
        ..Default::default()
    };
    project.validate(true)?;
    Ok(project)
}
