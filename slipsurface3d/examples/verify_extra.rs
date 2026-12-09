use slipsurface3d::analysis::run_analysis_3d;
use slipsurface3d::cross_section::compare_2d_cross_section;
use slipsurface3d::exchange::{export_esri_ascii_dem, export_obj_mesh, ground_mesh, horizon_mesh};
use slipsurface3d::probabilistic::{run_probabilistic_3d, run_sensitivity_3d, RandomVarSpec3D};
use slipsurface3d::project_examples::{
    extruded_acads_1a_project, zhang_1988_homog_ellipsoid_project,
};
use slipsurface3d::seismic::{estimate_newmark_displacement_3d, find_yield_acceleration_3d};
use slipsurface3d::stages::{run_staged_analysis_3d, stage_project};

fn main() {
    let project = zhang_1988_homog_ellipsoid_project();

    let res = run_analysis_3d(&project, None, None, None).expect("analysis");
    println!("Zhang bishop = {:.4}", res.critical_fos());

    // 2D cross-section
    let cs = compare_2d_cross_section(&project, Some(&res), None, 40, 81).expect("cross-section");
    println!(
        "Cross-section y={:.2}  F3D={:.4} F2D={:.4} ratio={:.4}",
        cs.y0, cs.primary_fos_3d, cs.primary_fos_2d, cs.primary_ratio_3d_2d
    );

    // Seismic
    let ky = find_yield_acceleration_3d(&project, Some(&res.critical_surface), None, 1.5, 1e-4)
        .expect("ky");
    println!("ky = {:.4} g (converged {})", ky.ky_g, ky.converged);
    if ky.ky_g.is_finite() && ky.ky_g > 0.0 {
        let nm = estimate_newmark_displacement_3d(ky.ky_g, 0.3, 6.5, None, None).expect("newmark");
        println!(
            "Newmark (Jibson median) = {:.2} cm",
            nm.jibson_2007_median_cm
        );
    }

    // Reliability with a small sample count
    let specs = vec![
        RandomVarSpec3D {
            param: "c".into(),
            material_name: Some(project.materials[0].name.clone()),
            distribution: "normal".into(),
            std: 0.0,
            cov: Some(0.25),
            min_val: Some(0.0),
            max_val: None,
            mode_val: None,
        },
        RandomVarSpec3D {
            param: "phi".into(),
            material_name: Some(project.materials[0].name.clone()),
            distribution: "normal".into(),
            std: 0.0,
            cov: Some(0.1),
            min_val: Some(0.0),
            max_val: Some(50.0),
            mode_val: None,
        },
    ];
    let prob = run_probabilistic_3d(
        &project,
        &specs,
        12,
        "lhs",
        true,
        Some(&res.critical_surface),
        None,
        7,
    )
    .expect("probabilistic");
    println!(
        "Reliability mean={:.3} std={:.3} Pf={:.3}",
        prob.mean_fos, prob.std_fos, prob.pf
    );
    let curves = run_sensitivity_3d(&project, None, 3, Some(&res.critical_surface), None)
        .expect("sensitivity");
    println!("Sensitivity curves = {}", curves.len());

    // Staged analysis: add an excavation stage
    let mut staged = project.clone();
    staged.stages.push(slipsurface3d::project_model::Stage3D {
        name: "Excavate crest".into(),
        kind: "excavation".into(),
        x1: 20.0,
        x2: 35.0,
        y1: 20.0,
        y2: 60.0,
        level: 5.0,
        batter: 1.5,
        fill_material: String::new(),
        water_level: None,
    });
    let st = stage_project(&staged, 1).expect("stage project");
    println!("Staged ground title = {}", st.summary.title);
    let stage_results = run_staged_analysis_3d(&staged, None, None).expect("staged analysis");
    for s in &stage_results {
        println!(
            "stage {} {} FoS={:?} err={}",
            s.index,
            s.name,
            s.fos(),
            s.error
        );
    }

    // Exchange round trip
    let tmp = std::env::temp_dir().join("slipsurface3d_rust_test");
    std::fs::create_dir_all(&tmp).unwrap();
    let obj = tmp.join("ground.obj");
    let dem = tmp.join("ground.asc");
    let model = project.build_model().unwrap();
    let gm = ground_mesh(&model, 20, 15);
    export_obj_mesh(&obj, &[("Ground", gm)]).unwrap();
    export_esri_ascii_dem(
        &dem,
        &model.ground,
        (model.x_min, model.x_max),
        (model.y_min, model.y_max),
        2.0,
        -9999.0,
    )
    .unwrap();
    println!("OBJ bytes = {}", std::fs::metadata(&obj).unwrap().len());
    println!("DEM bytes = {}", std::fs::metadata(&dem).unwrap().len());
    let _ = horizon_mesh(&model.ground, model.x_bounds(), model.y_bounds(), 10, 10);

    let _ = extruded_acads_1a_project();
    println!("extra verification complete");
}
