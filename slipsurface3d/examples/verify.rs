use slipsurface3d::analysis::{report_text_3d, run_analysis_3d};
use slipsurface3d::project_examples::{
    extruded_acads_1a_project, hungr_1987_hemisphere_project, rock_wedge_3d_project,
    zhang_1988_homog_ellipsoid_project,
};

fn main() {
    for (name, project) in [
        ("Hungr 1987", hungr_1987_hemisphere_project()),
        ("Zhang 1988 Ex.1", zhang_1988_homog_ellipsoid_project()),
        ("Hoek & Bray wedge", rock_wedge_3d_project()),
    ] {
        let t = std::time::Instant::now();
        match run_analysis_3d(&project, None, None, None) {
            Ok(res) => {
                println!("=== {name} === ({:.2}s)", t.elapsed().as_secs_f64());
                for (k, r) in &res.method_results {
                    println!(
                        "  {k:<18} FoS={:.4} conv={} adm={}",
                        r.fos, r.converged, r.admissible
                    );
                }
                println!("{}", report_text_3d(&project, &res));
            }
            Err(e) => println!("{name}: FAILED: {e}"),
        }
    }

    let mut acads = extruded_acads_1a_project();
    acads.surface_config.effort = "fast".into();
    acads.analysis.methods = vec!["bishop".into()];
    acads.surface_config.primary_method = "bishop".into();
    acads.analysis.n_workers = 0;
    let t = std::time::Instant::now();
    match run_analysis_3d(&acads, None, None, None) {
        Ok(res) => {
            println!(
                "=== ACADS 1(a) search === ({:.2}s)",
                t.elapsed().as_secs_f64()
            );
            println!(
                "FoS={:.4} evals={} az={:.1}",
                res.critical_fos(),
                res.evaluations,
                res.columns.azimuth_deg
            );
        }
        Err(e) => println!("ACADS search FAILED: {e}"),
    }
}
