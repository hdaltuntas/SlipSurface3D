use slipsurface3d::analysis::run_analysis_3d;
use slipsurface3d::project_examples::{
    hungr_1987_hemisphere_project, rock_wedge_3d_project, zhang_1988_homog_ellipsoid_project,
};
use slipsurface3d::project_model::Project3D;

#[test]
fn hungr_1987_spherical_cap_matches_closed_form() {
    let project = hungr_1987_hemisphere_project();
    let res = run_analysis_3d(&project, None, None, None).expect("analysis");
    let bishop = res.result_for("bishop").expect("bishop").fos;
    assert!((bishop - 2.3161).abs() < 0.02, "bishop = {bishop}");
    let ordinary = res.result_for("ordinary").expect("ordinary").fos;
    assert!((ordinary - 2.3161).abs() < 0.02, "ordinary = {ordinary}");
    // The force-equilibrium root must be found, not lost to the iteration cap.
    let janbu = res.result_for("janbu_simplified").expect("janbu").fos;
    assert!((janbu - 2.3231).abs() < 0.001, "janbu = {janbu}");
}

#[test]
fn zhang_1988_ellipsoid_is_close_to_published() {
    let project = zhang_1988_homog_ellipsoid_project();
    let res = run_analysis_3d(&project, None, None, None).expect("analysis");
    let bishop = res.result_for("bishop").expect("bishop").fos;
    assert!((bishop - 2.122).abs() < 0.08, "bishop = {bishop}");
    let spencer = res.result_for("spencer").expect("spencer").fos;
    assert!((spencer - 2.122).abs() < 0.08, "spencer = {spencer}");
}

#[test]
fn rock_wedge_matches_hoek_bray() {
    let project = rock_wedge_3d_project();
    let res = run_analysis_3d(&project, None, None, None).expect("analysis");
    for method in ["janbu_simplified", "spencer", "gle_mp", "cheng_yip"] {
        if let Some(r) = res.result_for(method) {
            assert!((r.fos - 1.6520).abs() < 0.02, "{method} = {}", r.fos);
        }
    }
}

#[test]
fn project_round_trip_preserves_json() {
    let project = zhang_1988_homog_ellipsoid_project();
    let value = project.to_json();
    let text = serde_json::to_string(&value).unwrap();
    let parsed: serde_json::Value = serde_json::from_str(&text).unwrap();
    let restored = Project3D::from_json(&parsed).expect("restore");
    let res = run_analysis_3d(&restored, None, None, None).expect("analysis after restore");
    let bishop = res.result_for("bishop").expect("bishop").fos;
    assert!((bishop - 2.133).abs() < 0.08, "bishop = {bishop}");
}
