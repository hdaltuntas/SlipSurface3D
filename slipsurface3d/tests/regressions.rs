//! One test per defect that produced wrong numbers, lost data or crashed.

use std::path::PathBuf;

use slipsurface3d::analysis::run_analysis_3d;
use slipsurface3d::cross_section::{build_2d_slp_dict, compare_2d_cross_section};
use slipsurface3d::design::{apply_design_to_loads, design_preset};
use slipsurface3d::exchange::{export_dxf_3d, import_dxf_3d_vertices, import_xyz_csv_horizon};
use slipsurface3d::geometry::surfaces::{EllipsoidSurface, MeshSurface, SlipSurface};
use slipsurface3d::geometry::terrain::{
    simple_3d_slope, BoreholeLayer, BoreholeLog, HorizonSurface,
};
use slipsurface3d::lem::{ColumnGrid, LEMResult3D};
use slipsurface3d::loads::{
    generate_bolt_pattern_3d, Bolt3D, BoltPatternSpec3D, GeotextileSheet3D, LoadSet3D, PatchLoad3D,
    PileRow3D, PointLoad3D, SupportType3D, TensionCrack3D,
};
use slipsurface3d::materials::MaterialSpec3D;
use slipsurface3d::probabilistic::{
    default_random_specs_3d, run_probabilistic_3d, RandomVarSpec3D,
};
use slipsurface3d::project_examples::rock_wedge_3d_project;
use slipsurface3d::project_import::import_2d_value;
use slipsurface3d::project_model::{discretize_user_surface, BoltSpec, Project3D, Stage3D};
use slipsurface3d::seepage::{solve_seepage_3d, SeepageBC3D};
use slipsurface3d::stages::stage_project;

fn soil(name: &str) -> MaterialSpec3D {
    MaterialSpec3D {
        name: name.into(),
        c: 10.0,
        phi: 25.0,
        gamma: 19.0,
        gamma_sat: 20.0,
        ..Default::default()
    }
}

fn ellipsoid() -> SlipSurface {
    SlipSurface::Ellipsoid(EllipsoidSurface::new(
        24.0, 20.0, 18.0, 17.0, 15.0, 17.0, 180.0,
    ))
}

/// A 10 m, 2H:1V slope (toe at x = 15), 40 m wide, with a user slip surface.
fn slope() -> Project3D {
    let model = simple_3d_slope(10.0, 2.0, 15.0, 15.0, 20.0, 10.0, 40.0, "Soil", None, "t");
    let mut p = Project3D {
        materials: vec![soil("Soil")],
        x_min: model.x_min,
        x_max: model.x_max,
        y_min: model.y_min,
        y_max: model.y_max,
        z_min: model.z_min,
        ground: Some(model.ground.clone()),
        layers: vec![("Soil".into(), model.ground)],
        ..Default::default()
    };
    p.analysis.methods = vec!["bishop".into()];
    p.analysis.nx = 40;
    p.analysis.ny = 20;
    p.analysis.pore_mode = "none".into();
    p.analysis.sliding_mode = "right_to_left".into();
    p.surface_config.mode = "user".into();
    p.surface_config.user_surface = Some(ellipsoid());
    p
}

fn columns(p: &Project3D) -> ColumnGrid {
    let surface = p.user_slip_surface().expect("user surface");
    discretize_user_surface(p, &surface).expect("columns")
}

fn bishop(p: &Project3D) -> f64 {
    run_analysis_3d(p, None, None, None)
        .expect("analysis")
        .result_for("bishop")
        .expect("bishop")
        .fos
}

fn flat(z: f64) -> HorizonSurface {
    HorizonSurface::from_extruded(vec![[-100.0, z], [100.0, z]], "flat")
}

fn temp(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("slp3d_{}_{name}", std::process::id()))
}

/// Tiebacks and a crest line load, repeated evenly along y.
fn add_rows(p: &mut Project3D) {
    p.support_types = vec![SupportType3D::default()];
    p.bolts = (0..10)
        .map(|i| {
            let y = 2.0 + 4.0 * i as f64;
            BoltSpec {
                head: [22.0, y, 3.5],
                tip: [36.0, y, -0.2],
                kind: SupportType3D::default().name,
                label: None,
                from_stage: 0,
            }
        })
        .collect();
    p.point_loads = (0..16)
        .map(|i| PointLoad3D {
            x: 38.0,
            y: 1.25 + 2.5 * i as f64,
            z: 10.0,
            magnitude_kn: 50.0,
            azimuth_deg: 180.0,
            plunge_deg: 90.0,
            name: "Line".into(),
            from_stage: 0,
        })
        .collect();
}

#[test]
fn an_unreadable_section_is_an_error_not_silently_empty() {
    let mut p = slope();
    p.patch_loads = vec![PatchLoad3D::new(30.0, 40.0, 0.0, 40.0, 10.0, None)];
    let mut json = p.to_json();
    assert!(Project3D::from_json(&json).is_ok());
    json["patch_loads"][0]["q1"] = serde_json::json!("ten");
    let error = Project3D::from_json(&json).unwrap_err();
    assert!(error.contains("patch_loads"), "{error}");
}

#[test]
fn seepage_saturates_the_soil_below_the_water() {
    let mut p = slope();
    p.analysis.pore_mode = "seepage".into();
    let heavy = columns(&p).total_weight();
    p.materials[0].gamma_sat = p.materials[0].gamma;
    assert!(heavy > columns(&p).total_weight() + 1.0);
}

#[test]
fn seepage_head_reaches_the_interior_from_either_side() {
    let mut model = slope().build_model().unwrap();
    model.ground = flat(10.0);
    for (left, right) in [(4.0, 8.0), (8.0, 4.0)] {
        let bc = SeepageBC3D {
            head_xmin: Some(left),
            head_xmax: Some(right),
            ..Default::default()
        };
        let grid = solve_seepage_3d(&model, Some(&bc), 9.81);
        let mid = 0.5 * (model.x_min + model.x_max);
        let head = grid.head_at(mid, 20.0, 0.0);
        assert!((head - 6.0).abs() < 0.05, "{left} -> {right}: {head}");
    }
}

#[test]
fn a_submerged_slope_equals_a_dry_one_with_buoyant_weight() {
    let mut wet = slope();
    wet.analysis.pore_mode = "water_table".into();
    wet.water_table = Some(flat(20.0));
    wet.analysis.methods = vec!["bishop".into(), "janbu_simplified".into()];
    let mut buoyant = slope();
    buoyant.analysis.methods = wet.analysis.methods.clone();
    buoyant.materials[0].gamma = 20.0 - 9.81;
    let a = run_analysis_3d(&wet, None, None, None).unwrap();
    let b = run_analysis_3d(&buoyant, None, None, None).unwrap();
    for method in ["bishop", "janbu_simplified"] {
        let (wet, dry) = (
            a.result_for(method).unwrap().fos,
            b.result_for(method).unwrap().fos,
        );
        assert!((wet / dry - 1.0).abs() < 0.01, "{method}: {wet} vs {dry}");
    }
}

#[test]
fn wedge_direction_does_not_depend_on_plane_order() {
    let p = rock_wedge_3d_project();
    let mut swapped = p.clone();
    if let Some(SlipSurface::MultiPlaneWedge { planes, .. }) =
        swapped.surface_config.user_surface.as_mut()
    {
        planes.reverse();
    }
    let (a, b) = (columns(&p), columns(&swapped));
    assert!((a.azimuth_deg - b.azimuth_deg).abs() < 1e-9);
}

#[test]
fn material_references_follow_rename_and_removal() {
    let mut p = slope();
    p.rename_material(0, "Clay").unwrap();
    assert_eq!(p.layers[0].0, "Clay");
    p.materials.push(soil("Sand"));
    assert!(p.rename_material(1, "Clay").is_err());
    assert_eq!(p.remove_material(0), Some("Sand".into()));
    assert_eq!(p.layers[0].0, "Sand");

    p.layers[0].0 = "Ghost".into();
    let error = p.validate(true).unwrap_err();
    assert!(error.contains("Ghost"), "{error}");
    // Still saveable while unfinished.
    assert!(p.validate(false).is_ok());
}

#[test]
fn rotating_the_frame_matches_discretising_at_that_azimuth() {
    let mut p = slope();
    add_rows(&mut p);
    p.bolts[0].head[1] = 18.0;
    p.pile_rows = vec![PileRow3D {
        x1: 20.0,
        x2: 20.0,
        y1: 10.0,
        y2: 30.0,
        application: "passive".into(),
        ..Default::default()
    }];
    let mut inclined = PatchLoad3D::new(30.0, 40.0, 10.0, 30.0, 10.0, None);
    (inclined.azimuth_deg, inclined.plunge_deg) = (30.0, 60.0);
    p.patch_loads = vec![inclined];
    p.analysis.sliding_mode = "custom".into();
    p.analysis.azimuth_deg = 205.0;
    let direct = columns(&p);
    p.analysis.azimuth_deg = 180.0;
    let rotated = columns(&p).reproject_azimuth(205.0);
    assert!(direct.support_hits.iter().any(|h| h.kind == "micropile"));
    for (a, b) in [
        (&direct.qs_active, &rotated.qs_active),
        (&direct.qt_active, &rotated.qt_active),
        (&direct.ms_active, &rotated.ms_active),
        (&direct.qs_passive, &rotated.qs_passive),
        (&direct.ms_passive, &rotated.ms_passive),
        (&direct.qz_passive, &rotated.qz_passive),
        (&direct.s, &rotated.s),
    ] {
        for (x, y) in a.iter().zip(b) {
            assert!((x - y).abs() < 1e-7, "{x} vs {y}");
        }
    }
}

#[test]
fn a_point_load_off_the_sliding_mass_does_nothing() {
    let mut p = slope();
    let before = bishop(&p);
    p.point_loads = vec![PointLoad3D {
        x: 54.0,
        y: 1.0,
        z: 10.0,
        magnitude_kn: 1.0e5,
        azimuth_deg: 180.0,
        plunge_deg: 90.0,
        name: "far".into(),
        from_stage: 0,
    }];
    assert_eq!(before, bishop(&p));
    (p.point_loads[0].x, p.point_loads[0].y) = (34.0, 20.0);
    assert!(bishop(&p) < before);
}

#[test]
fn random_variables_add_no_seismic_load_to_a_static_model() {
    let mut p = slope();
    let has_kh = |p: &Project3D| default_random_specs_3d(p).iter().any(|s| s.param == "kh");
    assert!(!has_kh(&p));
    p.analysis.kh = 0.1;
    assert!(has_kh(&p));
}

#[test]
fn a_uniform_extruded_model_has_equal_2d_and_3d_factors() {
    let mut p = slope();
    p.surface_config.user_surface = Some(SlipSurface::cylinder(24.0, 18.0, 17.0, 20.0, 180.0));
    let bare = bishop(&p);
    add_rows(&mut p);
    p.pile_rows = vec![PileRow3D {
        x1: 20.0,
        x2: 20.0,
        y1: 0.0,
        y2: 40.0,
        shear_kn: 60.0,
        ..Default::default()
    }];
    let cs = compare_2d_cross_section(&p, None, Some(20.0), 40, 121).unwrap();
    assert!((cs.primary_fos_3d / bare - 1.0).abs() > 0.05);
    assert!(
        (cs.primary_ratio_3d_2d - 1.0).abs() < 0.01,
        "3D {} vs 2D {}",
        cs.primary_fos_3d,
        cs.primary_fos_2d
    );
}

#[test]
fn mesh_surfaces_follow_their_triangles() {
    let plane = |x: f64, y: f64| 1.0 + 0.3 * x - 0.2 * y;
    let vertices: Vec<[f64; 3]> = (0..5)
        .flat_map(|i| (0..5).map(move |j| [i as f64, j as f64]))
        .map(|[x, y]| [x, y, plane(x, y)])
        .collect();
    let faces = vec![[0, 5, 1], [5, 6, 1]];
    for (faces, probe) in [(None, [2.0, 2.0]), (Some(faces), [0.5, 0.5])] {
        let mesh = SlipSurface::Mesh(MeshSurface::new(vertices.clone(), faces));
        let [x, y] = probe;
        assert!((mesh.z_at(x, y) - plane(x, y)).abs() < 1e-9);
        let (gx, gy) = mesh.gradients_at(x, y);
        assert!((gx - 0.3).abs() < 1e-9 && (gy + 0.2).abs() < 1e-9);
        assert!(mesh.z_at(9.0, 9.0).is_nan());
    }
}

#[test]
fn design_factors_keep_each_bolts_own_capacity() {
    let bolt = |tensile_kn: f64| Bolt3D {
        head_xyz: [0.0; 3],
        tip_xyz: [1.0; 3],
        support_type: SupportType3D {
            tensile_kn,
            ..Default::default()
        },
        label: "b".into(),
    };
    let loads = LoadSet3D {
        bolts: vec![bolt(110.0), bolt(220.0)],
        ..Default::default()
    };
    let out = apply_design_to_loads(loads, &design_preset("ec7_da1_c1"));
    assert!((out.bolts[0].support_type.tensile_kn - 100.0).abs() < 1e-9);
    assert!((out.bolts[1].support_type.tensile_kn - 200.0).abs() < 1e-9);
}

#[test]
fn imported_crack_depth_and_reversed_loads_are_read_correctly() {
    let data = serde_json::json!({
        "format": "slipsurface-le",
        "materials": [{"name": "Soil"}],
        "geometry": {
            "external": [[0.0, 0.0], [60.0, 0.0], [60.0, 10.0], [40.0, 10.0], [20.0, 0.0]],
            "tension_crack": [[45.0, 8.0], [50.0, 8.0]]
        },
        "loads": [{"kind": "distributed", "points": [[50.0, 10.0], [42.0, 10.0]], "q": [30.0, 10.0]}]
    });
    let p = import_2d_value(&data, 0.0, 30.0, false).unwrap();
    assert!((p.tension_crack.as_ref().unwrap().depth_m - 2.0).abs() < 1e-9);
    // q1 belongs to x = 50 and q2 to x = 42.
    assert!((p.patch_loads[0].pressure_at(48.0, 15.0) - 25.0).abs() < 1e-9);
}

#[test]
fn impossible_search_limits_report_an_error() {
    let mut p = slope();
    p.surface_config.mode = "search".into();
    p.surface_config.effort = "fast".into();
    p.surface_config.search_limits = Some([20.0, 21.0, 0.0, 40.0]);
    let error = run_analysis_3d(&p, None, None, None).err().expect("error");
    assert!(error.contains("no admissible"), "{error}");
}

#[test]
fn degenerate_inputs_are_rejected_without_hanging_or_panicking() {
    let spec = BoltPatternSpec3D {
        spacing_x: 0.0,
        ..Default::default()
    };
    assert!(generate_bolt_pattern_3d(&|_, _| 0.0, &spec).is_err());

    let mut p = slope();
    p.geotextiles = vec![GeotextileSheet3D {
        strip_spacing: 0.0,
        ..Default::default()
    }];
    assert!(p.geotextiles[0].strip_segments().is_empty());
    assert!(p.validate(true).is_err());

    p.geotextiles.clear();
    p.materials[0].model = "SN".into();
    p.materials[0].sn_table = vec![[0.0, 0.0]];
    assert!(run_analysis_3d(&p, None, None, None).is_err());
}

#[test]
fn dxf_terrain_import_reads_whole_faces_of_the_ground_layer_only() {
    let p = slope();
    let mut model = p.build_model().unwrap();
    model.water_table = Some(flat(-3.0));
    let path = temp("terrain.dxf");
    export_dxf_3d(&path, &model, None, 12, 9).unwrap();
    let pts = import_dxf_3d_vertices(&path, None).unwrap();
    std::fs::remove_file(&path).ok();
    assert_eq!(pts.len(), 12 * 9);
    assert!(pts.iter().all(|p| p[2] > -1e-9));
}

#[test]
fn gridding_dense_points_does_not_shift_the_terrain() {
    let plane = |x: f64, y: f64| 0.1 * x + 0.2 * y;
    let text: String = (0..=200)
        .flat_map(|i| (0..=200).map(move |j| (i as f64 * 0.5, j as f64 * 0.5)))
        .map(|(x, y)| format!("{x},{y},{}\n", plane(x, y)))
        .collect();
    let path = temp("points.csv");
    std::fs::write(&path, text).unwrap();
    let horizon = import_xyz_csv_horizon(&path, "g").unwrap();
    std::fs::remove_file(&path).ok();
    for (x, y) in [(10.0, 10.0), (50.0, 70.0), (99.0, 99.0)] {
        let error = horizon.z_at(x, y) - plane(x, y);
        assert!(error.abs() < 0.1, "({x}, {y}): {error}");
    }
}

fn borehole(x: f64, water_z: Option<f64>, layers: &[(&str, f64, f64)]) -> BoreholeLog {
    BoreholeLog {
        name: format!("BH{x}"),
        x,
        y: 10.0,
        collar_z: 10.0,
        layers: layers
            .iter()
            .map(|&(material, z_top, z_bottom)| BoreholeLayer {
                material: material.into(),
                z_top,
                z_bottom,
            })
            .collect(),
        water_z,
    }
}

fn borehole_project(boreholes: Vec<BoreholeLog>) -> Project3D {
    Project3D {
        materials: vec![soil("A"), soil("B"), soil("C")],
        x_max: 20.0,
        y_max: 20.0,
        boreholes,
        ..Default::default()
    }
}

#[test]
fn a_pinched_out_layer_keeps_the_stratigraphic_order() {
    let p = borehole_project(vec![
        borehole(0.0, None, &[("A", 10.0, 6.0), ("C", 6.0, 0.0)]),
        borehole(
            20.0,
            None,
            &[("A", 10.0, 7.0), ("B", 7.0, 4.0), ("C", 4.0, 0.0)],
        ),
    ]);
    let model = p.build_model().unwrap();
    let names = p.material_names();
    let at = |x: f64, z: f64| model.material_indices_at(&[x], &[10.0], &[z], &names)[0];
    assert_eq!([at(20.0, 8.0), at(20.0, 5.5), at(20.0, 2.0)], [0, 1, 2]);
    assert_eq!([at(0.0, 8.0), at(0.0, 5.0)], [0, 2]);
}

#[test]
fn borehole_water_levels_produce_pore_pressure() {
    let logs = [0.0, 10.0, 20.0]
        .map(|x| borehole(x, Some(9.0), &[("A", 10.0, 0.0)]))
        .to_vec();
    let mut p = borehole_project(logs);
    p.analysis.sliding_mode = "right_to_left".into();
    p.surface_config.user_surface = Some(SlipSurface::sphere(10.0, 10.0, 14.0, 8.0));
    assert!(columns(&p).u.iter().any(|&u| u > 1.0));
}

#[test]
fn a_fill_placed_in_an_excavation_has_the_fill_material() {
    let mut p = Project3D {
        materials: vec![soil("Top"), soil("Deep"), soil("Fill")],
        x_max: 20.0,
        y_max: 20.0,
        ground: Some(flat(10.0)),
        layers: vec![("Top".into(), flat(10.0)), ("Deep".into(), flat(5.0))],
        ..Default::default()
    };
    let stage = |kind: &str, level: f64, fill: &str| Stage3D {
        kind: kind.into(),
        x1: 5.0,
        x2: 15.0,
        y1: 5.0,
        y2: 15.0,
        level,
        batter: 0.0,
        fill_material: fill.into(),
        ..Default::default()
    };
    p.stages = vec![stage("excavation", 3.0, ""), stage("fill", 8.0, "Fill")];
    let model = stage_project(&p, 2).unwrap().build_model().unwrap();
    let names = p.material_names();
    let z = [2.0, 4.0, 7.0];
    let expected = vec![1, 2, 2];
    assert_eq!(
        model.material_indices_at(&[10.0; 3], &[10.0; 3], &z, &names),
        expected
    );
    assert_eq!(
        model.material_indices_columns(&[10.0], &[10.0], &[z.to_vec()], &names),
        vec![expected]
    );
}

#[test]
fn the_2d_export_keeps_loads_supports_crack_water_and_layers() {
    let mut p = slope();
    add_rows(&mut p);
    p.layers.push(("Deep".into(), flat(2.0)));
    p.materials.push(soil("Deep"));
    p.patch_loads = vec![PatchLoad3D::new(40.0, 50.0, 0.0, 40.0, 20.0, None)];
    p.tension_crack = Some(TensionCrack3D {
        depth_m: 1.5,
        water_fill_fraction: 0.5,
    });
    p.analysis.pore_mode = "ru".into();
    p.analysis.ru = 0.25;

    let first = build_2d_slp_dict(&p, Some(20.0), 41).unwrap();
    let once = import_2d_value(&first, 0.0, 40.0, false).unwrap();
    // A second trip goes through the extruded-region representation.
    let second = build_2d_slp_dict(&once, Some(20.0), 41).unwrap();
    let twice = import_2d_value(&second, 0.0, 40.0, false).unwrap();
    for q in [&once, &twice] {
        assert_eq!(q.analysis.pore_mode, "ru");
        assert_eq!(q.analysis.ru, 0.25);
        let crack = q.tension_crack.as_ref().unwrap();
        assert!((crack.depth_m - 1.5).abs() < 1e-6);
        assert_eq!(crack.water_fill_fraction, 0.5);
        assert!((q.patch_loads[0].pressure_at(45.0, 20.0) - 20.0).abs() < 1e-9);
        // 200 kN tiebacks every 4 m and 50 kN loads every 2.5 m, per metre.
        let anchors: f64 = q
            .bolts
            .iter()
            .map(|b| {
                q.support_types[0].tensile_kn * (b.kind == q.support_types[0].name) as u8 as f64
            })
            .sum();
        assert!((anchors / 40.0 - 200.0 / 4.0).abs() < 1.0, "{anchors}");
        let line: f64 = q.point_loads.iter().map(|l| l.magnitude_kn).sum();
        assert!((line / 40.0 - 50.0 / 2.5).abs() < 1e-6, "{line}");
        let model = q.build_model().unwrap();
        let names = q.material_names();
        let at =
            |z: f64| names[model.material_indices_at(&[40.0], &[0.0], &[z], &names)[0]].clone();
        assert_eq!([at(1.0), at(6.0)], ["Deep".to_string(), "Soil".to_string()]);
    }
}

#[test]
fn sampling_ru_respects_materials_that_ignore_water() {
    let mut p = slope();
    p.analysis.pore_mode = "ru".into();
    p.analysis.ru = 0.3;
    p.materials[0].use_water = false;
    let spec = RandomVarSpec3D {
        param: "ru".into(),
        material_name: None,
        distribution: "normal".into(),
        std: 0.1,
        cov: None,
        min_val: Some(0.0),
        max_val: None,
        mode_val: None,
    };
    let surface = ellipsoid();
    let r = run_probabilistic_3d(&p, &[spec], 8, "lhs", true, Some(&surface), None, 1).unwrap();
    assert!(r.std_fos < 1e-9, "{}", r.std_fos);
    assert!((r.mean_fos - r.deterministic_fos).abs() < 0.01);
}

#[test]
fn an_unsolved_method_reports_no_lambda() {
    let r = LEMResult3D::nan("spencer", 0.0, "x");
    assert!(r.lam.is_nan() && r.m_alpha_min.is_nan());
}

#[test]
fn shansep_su_min_is_a_floor_not_an_additive_offset() {
    let mat = MaterialSpec3D {
        model: "SH".into(),
        shansep_s: 0.25,
        shansep_m: 0.8,
        ocr: 2.0,
        ocr_bottom: 2.0,
        shansep_su_min: 15.0,
        ..soil("Clay")
    }
    .to_material();
    // S * OCR^m = 0.25 * 2^0.8 ≈ 0.435275
    // At σ'v = 10 kPa -> 4.35 kPa < 15 kPa (floor governs: 15.0)
    // At σ'v = 100 kPa -> 43.53 kPa > 15 kPa (SHANSEP governs: 43.5275, without +15)
    let sigma_v = [10.0, 100.0];
    let (c, tp) = mat.strength(&[50.0, 50.0], None, Some(&sigma_v), None);
    let expected_high = 0.25 * 2.0_f64.powf(0.8) * 100.0;
    assert!((c[0] - 15.0).abs() < 1e-12, "low-stress su = {}", c[0]);
    assert!(
        (c[1] - expected_high).abs() < 1e-12,
        "high-stress su = {} (expected {})",
        c[1],
        expected_high
    );
    assert_eq!(tp, vec![0.0, 0.0]);
}
