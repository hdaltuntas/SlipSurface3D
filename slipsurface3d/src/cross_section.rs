//! 2D cross-section extraction, F_3D / F_2D end-effect analysis, and 2D exporter.

use serde_json::{json, Value};

use crate::analysis::{run_analysis_3d, AnalysisResults3D};
use crate::design::apply_design_to_loads;
use crate::geometry::surfaces::{EllipsoidSurface, MeshSurface, SlipSurface};
use crate::geometry::terrain::{upper_profile_xz, HorizonSurface, SlopeModel3D, WeakLayer3D};
use crate::lem::column_grid::ColumnOptions;
use crate::lem::columns::discretize_columns;
use crate::lem::solve_surface_3d;
use crate::loads::{Bolt3D, LoadSet3D, PatchLoad3D, PointLoad3D};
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

/// A set of identical actions repeated along y.
struct Row {
    /// Index of the first member.
    member: usize,
    /// Out-of-plane spacing: the 3D action per metre is `member / spacing`.
    spacing: f64,
    /// The y interval the row covers.
    span: (f64, f64),
}

/// Group `(section-plane geometry, y)` items into rows. A geometry that occurs
/// at a single y is spread over `isolated`, if it lies within that interval.
fn rows_along_y<K: PartialEq>(items: &[(K, f64)], isolated: (f64, f64)) -> Vec<Row> {
    let mut groups: Vec<(usize, Vec<f64>)> = Vec::new();
    for (i, (key, y)) in items.iter().enumerate() {
        match groups.iter_mut().find(|(first, _)| items[*first].0 == *key) {
            Some((_, ys)) => ys.push(*y),
            None => groups.push((i, vec![*y])),
        }
    }
    groups
        .into_iter()
        .filter_map(|(member, mut ys)| {
            let count = ys.len() as f64;
            ys.sort_by(f64::total_cmp);
            ys.dedup_by(|a, b| (*a - *b).abs() < 1e-6);
            let (lo, hi) = (ys[0], ys[ys.len() - 1]);
            let (spacing, span) = if ys.len() > 1 {
                let gap = (hi - lo) / (ys.len() - 1) as f64;
                (
                    gap * ys.len() as f64 / count,
                    (lo - 0.5 * gap, hi + 0.5 * gap),
                )
            } else {
                if lo < isolated.0 || lo > isolated.1 {
                    return None;
                }
                ((isolated.1 - isolated.0).max(1e-9) / count, isolated)
            };
            Some(Row {
                member,
                spacing,
                span,
            })
        })
        .collect()
}

fn covers(span: (f64, f64), y: f64) -> bool {
    y >= span.0.min(span.1) - 1e-9 && y <= span.0.max(span.1) + 1e-9
}

/// The 3D loads and supports met by the section at `y`, each with the spacing
/// that converts it to a value per metre of width.
struct SectionActions {
    patch_loads: Vec<PatchLoad3D>,
    point_loads: Vec<(PointLoad3D, f64)>,
    bolts: Vec<(Bolt3D, f64)>,
}

fn section_actions(loads: &LoadSet3D, y: f64, isolated: (f64, f64)) -> SectionActions {
    let key = |v: &[f64]| -> Vec<i64> { v.iter().map(|x| (x * 1e3).round() as i64).collect() };
    let points: Vec<_> = loads
        .point_loads
        .iter()
        .map(|p| {
            let k = key(&[p.x, p.z, p.magnitude_kn, p.azimuth_deg, p.plunge_deg]);
            (k, p.y)
        })
        .collect();
    let bolts: Vec<_> = loads
        .bolts
        .iter()
        .map(|b| {
            let st = &b.support_type;
            let k = key(&[
                b.head_xyz[0],
                b.head_xyz[2],
                b.tip_xyz[0],
                b.tip_xyz[2],
                st.tensile_kn,
                st.plate_kn,
                st.bond_strength_kn_m,
                st.bond_length_m,
                st.pile_shear_kn,
            ]);
            ((k, st.kind.clone(), st.application.clone()), b.head_xyz[1])
        })
        .collect();
    SectionActions {
        patch_loads: loads
            .patch_loads
            .iter()
            .filter(|p| covers((p.y1, p.y2), y))
            .cloned()
            .collect(),
        point_loads: rows_along_y(&points, isolated)
            .into_iter()
            .filter(|row| covers(row.span, y))
            .map(|row| (loads.point_loads[row.member].clone(), row.spacing))
            .collect(),
        bolts: rows_along_y(&bolts, isolated)
            .into_iter()
            .filter(|row| covers(row.span, y))
            .map(|row| (loads.bolts[row.member].clone(), row.spacing))
            .collect(),
    }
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

    let col_opts_3d = project.build_column_options(Some(res3d.governing_kv))?;
    let az_2d = if res3d.columns.azimuth_deg < 90.0 || res3d.columns.azimuth_deg > 270.0 {
        0.0
    } else {
        180.0
    };
    // Everything the 2D slab needs, per metre of width.
    let cols_3d = &res3d.columns;
    let y_min = cols_3d.y.iter().copied().fold(f64::INFINITY, f64::min);
    let y_max = cols_3d.y.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let loads_3d = project.characteristic_loads();
    let actions = section_actions(
        &loads_3d,
        y_sec,
        (y_min - 0.5 * cols_3d.dy, y_max + 0.5 * cols_3d.dy),
    );
    let loads_2d = LoadSet3D {
        patch_loads: actions
            .patch_loads
            .into_iter()
            .map(|pl| PatchLoad3D {
                y1: y_lo,
                y2: y_hi,
                ..pl
            })
            .collect(),
        point_loads: actions
            .point_loads
            .into_iter()
            .map(|(p, spacing)| PointLoad3D {
                y: y_sec,
                magnitude_kn: p.magnitude_kn / spacing,
                ..p
            })
            .collect(),
        bolts: actions
            .bolts
            .into_iter()
            .map(|(mut b, spacing)| {
                b.head_xyz[1] = y_sec;
                b.tip_xyz[1] = y_sec;
                let st = &mut b.support_type;
                st.tensile_kn /= spacing;
                st.plate_kn /= spacing;
                st.bond_strength_kn_m /= spacing;
                st.pile_shear_kn /= spacing;
                b
            })
            .collect(),
        tension_crack: loads_3d.tension_crack.clone(),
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
        loads: Some(apply_design_to_loads(loads_2d, &project.design)),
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
    let m = valid.len();
    let mut vertices = Vec::with_capacity(2 * m);
    for y in [y_lo, y_hi] {
        vertices.extend(valid.iter().map(|&i| [dense[i], y, z[i]]));
    }
    let mut faces = Vec::new();
    for k in 0..m - 1 {
        // Do not bridge gaps in the trace.
        if valid[k + 1] == valid[k] + 1 {
            faces.push([k, k + 1, m + k]);
            faces.push([k + 1, m + k + 1, m + k]);
        }
    }
    Ok(SlipSurface::Mesh(MeshSurface::new(vertices, Some(faces))))
}

/// Top curve of each material zone on section `y`, from the ground downwards.
fn section_zones(mdl: &SlopeModel3D, xs: &[f64], y: f64) -> Vec<(String, Vec<f64>)> {
    let sample = |h: &HorizonSurface| -> Vec<f64> { xs.iter().map(|&x| h.z_at(x, y)).collect() };
    let mut zones: Vec<(String, Vec<f64>)> = Vec::new();
    let mut ceiling = sample(&mdl.ground);
    // Each fill lies between the ceiling and the ground it was placed on.
    for (material, base) in mdl.fill_layers.iter().rev() {
        zones.push((material.clone(), ceiling.clone()));
        for (c, b) in ceiling.iter_mut().zip(sample(base)) {
            *c = c.min(b);
        }
    }
    let clip =
        |top: &[f64]| -> Vec<f64> { top.iter().zip(&ceiling).map(|(t, c)| t.min(*c)).collect() };
    if !mdl.profile_regions.is_empty() {
        let mut regions: Vec<(String, Vec<f64>)> = mdl
            .profile_regions
            .iter()
            .map(|r| {
                let top = HorizonSurface::from_extruded(upper_profile_xz(&r.exterior, 81), "");
                (r.material.clone(), clip(&sample(&top)))
            })
            .collect();
        let height = |z: &[f64]| z.iter().sum::<f64>();
        regions.sort_by(|a, b| height(&b.1).total_cmp(&height(&a.1)));
        zones.extend(regions);
    } else {
        // Later layers override earlier ones, so a zone's top is the highest
        // top among itself and the layers after it.
        let mut below = vec![f64::NEG_INFINITY; xs.len()];
        let mut stacked = Vec::new();
        for (i, (material, horizon)) in mdl.layers.iter().enumerate().rev() {
            for (acc, z) in below.iter_mut().zip(sample(horizon)) {
                *acc = acc.max(z);
            }
            let top = if i == 0 {
                ceiling.clone()
            } else {
                clip(&below)
            };
            stacked.push((material.clone(), top));
        }
        zones.extend(stacked.into_iter().rev());
    }
    zones
}

/// Loads and supports of the section in the 2D project's vocabulary.
fn section_loads_json(
    project: &Project3D,
    mdl: &SlopeModel3D,
    y: f64,
) -> (Vec<Value>, Vec<Value>, Vec<Value>) {
    let actions = section_actions(&project.characteristic_loads(), y, (mdl.y_min, mdl.y_max));
    let line = |x: f64, z: f64, force: [f64; 3]| {
        json!({
            "kind": "line",
            "point": [x, z],
            "magnitude": force[0].hypot(force[2]),
            "angle": force[2].atan2(force[0]).to_degrees().rem_euclid(360.0),
        })
    };
    let mut loads = Vec::new();
    for pl in &actions.patch_loads {
        let q2 = pl.q2.unwrap_or(pl.q1);
        if (pl.plunge_deg - 90.0).abs() < 1e-9 {
            loads.push(json!({
                "kind": "distributed",
                "points": [[pl.x1, mdl.ground_z(pl.x1, y)], [pl.x2, mdl.ground_z(pl.x2, y)]],
                "q": [pl.q1, q2],
                "orientation": "vertical",
            }));
        } else {
            // The 2D format has no inclined pressure: use equivalent line loads.
            let parts = 10;
            let dir = pl.unit_direction_xyz();
            let width = (pl.x2 - pl.x1).abs() / parts as f64;
            for k in 0..parts {
                let x = pl.x1.min(pl.x2) + (k as f64 + 0.5) * width;
                let f = pl.pressure_at(x, y) * width;
                loads.push(line(x, mdl.ground_z(x, y), dir.map(|d| d * f)));
            }
        }
    }
    for (p, spacing) in &actions.point_loads {
        loads.push(line(p.x, p.z, p.force_xyz().map(|f| f / spacing)));
    }

    let mut types: Vec<Value> = Vec::new();
    let mut supports = Vec::new();
    for (bolt, spacing) in &actions.bolts {
        let st = &bolt.support_type;
        // The 2D importer does not accept spacings below 0.5 m.
        let out_spacing = spacing.max(0.5);
        let k = out_spacing / spacing;
        let mut entry = json!({
            "name": st.name,
            "kind": st.kind,
            "spacing": out_spacing,
            "tensile": st.tensile_kn * k,
            "plate": st.plate_kn * k,
            "bond_strength": st.bond_strength_kn_m * k,
            "bond_length": st.bond_length_m,
            "pile_shear": st.pile_shear_kn * k,
            "application": st.application,
            "color": st.color,
        });
        // Reuse an identical type; otherwise make the name unique.
        let mut n = 1;
        let name = loop {
            let name = if n == 1 {
                st.name.clone()
            } else {
                format!("{} ({n})", st.name)
            };
            entry["name"] = json!(name);
            match types.iter().find(|t| t["name"] == entry["name"]) {
                Some(existing) if *existing != entry => n += 1,
                Some(_) => break name,
                None => {
                    types.push(entry);
                    break name;
                }
            }
        };
        supports.push(json!({
            "type": name,
            "a": [bolt.head_xyz[0], bolt.head_xyz[2]],
            "b": [bolt.tip_xyz[0], bolt.tip_xyz[2]],
        }));
    }
    (loads, types, supports)
}

pub fn build_2d_slp_dict(
    project: &Project3D,
    y0: Option<f64>,
    n_pts: usize,
) -> Result<Value, String> {
    let mdl = project.build_model()?;
    let y_sec = y0.unwrap_or(0.5 * (mdl.y_min + mdl.y_max));
    let mut xs: Vec<f64> = (0..n_pts.max(11))
        .map(|i| mdl.x_min + (mdl.x_max - mdl.x_min) * i as f64 / (n_pts.max(11) - 1) as f64)
        .collect();
    // Keep the kinks of extruded profiles and regions.
    for horizon in std::iter::once(&mdl.ground).chain(mdl.layers.iter().map(|l| &l.1)) {
        if let HorizonSurface::Extruded { profile, .. } = horizon {
            xs.extend(profile.iter().map(|p| p[0]));
        }
    }
    xs.extend(
        mdl.profile_regions
            .iter()
            .flat_map(|r| r.exterior.iter().map(|p| p[0])),
    );
    xs.retain(|&x| x >= mdl.x_min && x <= mdl.x_max);
    xs.sort_by(f64::total_cmp);
    xs.dedup_by(|a, b| (*a - *b).abs() < 1e-8);

    let zg: Vec<f64> = xs.iter().map(|&x| mdl.ground_z(x, y_sec)).collect();
    let top_chain: Vec<[f64; 2]> = xs.iter().zip(&zg).map(|(&x, &z)| [x, z]).collect();
    let mut external = vec![[mdl.x_min, mdl.z_min], [mdl.x_max, mdl.z_min]];
    external.extend(top_chain.iter().rev().cloned());

    let zones = section_zones(&mdl, &xs, y_sec);
    let mut mat_bounds = Vec::new();
    let mut assignments = Vec::new();
    for (idx, (material, top)) in zones.iter().enumerate() {
        if idx > 0 {
            mat_bounds.push(
                xs.iter()
                    .zip(top)
                    .map(|(&x, &z)| [x, z])
                    .collect::<Vec<_>>(),
            );
        }
        // Mark the zone where it is thickest.
        let bottom = |i: usize| zones.get(idx + 1).map_or(mdl.z_min, |z| z.1[i]);
        let thickest = (1..xs.len().saturating_sub(1))
            .map(|i| (top[i] - bottom(i), i))
            .max_by(|a, b| a.0.total_cmp(&b.0));
        if let Some((thickness, i)) = thickest {
            if thickness > 1e-3 {
                assignments.push(json!({
                    "point": [xs[i], top[i] - 0.5 * thickness],
                    "material": material
                }));
            }
        }
    }
    let zw: Option<Vec<Vec<f64>>> = mdl.water_z(xs[0], y_sec).map(|_| {
        xs.iter()
            .map(|&x| vec![x, mdl.water_z(x, y_sec).unwrap_or(f64::NAN)])
            .collect()
    });
    let (loads, support_types, supports) = section_loads_json(project, &mdl, y_sec);
    let crack = project.tension_crack.as_ref().filter(|c| c.depth_m > 0.0);
    let crack_line: Option<Vec<[f64; 2]>> =
        crack.map(|c| top_chain.iter().map(|p| [p[0], p[1] - c.depth_m]).collect());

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
            "water_table": zw,
            "tension_crack": crack_line
        },
        "loads": loads,
        "support_types": support_types,
        "supports": supports,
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
                "method": if zw.is_some() { "water_table" } else if an.pore_mode == "ru" { "ru" } else { "none" },
                "gamma_w": an.gamma_w,
                "ru": an.ru,
                "crack_water": crack.map_or(0.0, |c| c.water_fill_fraction)
            },
            "seismic": {"kh": an.kh, "kv": an.kv, "both_vertical": an.both_kv_signs},
            "advanced": {
                "m_alpha_min": an.m_alpha_min,
                "min_depth": an.min_depth,
                "check_admissibility": an.check_admissibility
            }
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
