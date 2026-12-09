use serde_json::json;
use slipsurface3d::analysis::run_analysis_3d;
use slipsurface3d::project_import::import_2d_value;

#[test]
fn import_simple_2d_project() {
    let data = json!({
        "format": "slipsurface-le",
        "version": 2,
        "summary": {"title": "2D Test Slope", "author": "Test", "company": "Test"},
        "materials": [{
            "name": "Soil", "model": "MC", "gamma": 19.0, "gamma_sat": 20.0,
            "c": 10.0, "phi": 25.0, "color": "#e0b438"
        }],
        "geometry": {
            "external": [[0.0, 0.0], [60.0, 0.0], [60.0, 10.0], [40.0, 10.0], [20.0, 0.0]],
            "material_boundaries": [],
            "assignments": [{"point": [50.0, 5.0], "material": "Soil"}],
            "water_table": null
        },
        "loads": [],
        "supports": [],
        "settings": {
            "general": {"failure_direction": "right_to_left"},
            "methods": {"methods": ["bishop"], "n_slices": 30, "tolerance": 1e-4, "max_iter": 75},
            "groundwater": {"method": "none", "gamma_w": 9.81, "ru": 0.0},
            "seismic": {"kh": 0.0, "kv": 0.0},
            "advanced": {"min_depth": 0.05, "m_alpha_min": 0.2, "check_admissibility": true}
        }
    });
    let project = import_2d_value(&data, 0.0, 30.0, false).expect("2D import");
    assert!(project.has_geometry());
    assert!((project.x_min - 0.0).abs() < 1e-9);
    assert!((project.x_max - 60.0).abs() < 1e-9);
    let res = run_analysis_3d(&project, None, None, None).expect("analysis");
    assert!(res.critical_fos() > 0.2 && res.critical_fos() < 10.0);
}
