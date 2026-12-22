//! High-level 3D analysis runner and plain-text engineering summary.

use crate::geometry::surfaces::SlipSurface;
use crate::geometry::terrain::SlopeModel3D;
use crate::lem::column_grid::ColumnGrid;
use crate::lem::columns::discretize_columns;
use crate::lem::{solve_surface_3d, LEMResult3D};
use crate::optimizer::multimodal::LocalMinimum3D;
use crate::optimizer::safety_map::{compute_safety_map_3d, SafetyMap3D};
use crate::optimizer::search::search_critical_surface_3d;
use crate::project_model::Project3D;

pub type ProgressCb<'a> = &'a dyn Fn(usize, usize, f64);
pub type SurfaceCb<'a> = &'a dyn Fn(&SlipSurface, f64);
pub type CancelCb<'a> = &'a dyn Fn() -> bool;

#[derive(Clone)]
pub struct AnalysisResults3D {
    pub model: SlopeModel3D,
    pub critical_surface: SlipSurface,
    pub columns: ColumnGrid,
    pub method_results: Vec<(String, LEMResult3D)>,
    pub primary_method: String,
    pub governing_kv: f64,
    pub trials: Vec<(SlipSurface, f64)>,
    pub safety_map: Option<SafetyMap3D>,
    pub local_minima: Vec<LocalMinimum3D>,
    pub result_label: String,
    pub design_summary: String,
    pub warnings: Vec<String>,
    pub evaluations: usize,
    pub elapsed_s: f64,
    pub cancelled: bool,
}

impl AnalysisResults3D {
    pub fn primary_result(&self) -> &LEMResult3D {
        self.method_results
            .iter()
            .find(|(k, _)| k == &self.primary_method)
            .map(|(_, r)| r)
            .or_else(|| self.method_results.first().map(|(_, r)| r))
            .expect("at least one method result")
    }
    pub fn result_for(&self, method: &str) -> Option<&LEMResult3D> {
        self.method_results
            .iter()
            .find(|(k, _)| k == method)
            .map(|(_, r)| r)
    }
    pub fn critical_fos(&self) -> f64 {
        self.primary_result().fos
    }
}

fn run_for_kv(
    project: &Project3D,
    kv_val: f64,
    progress_cb: Option<ProgressCb<'_>>,
    best_surface_cb: Option<SurfaceCb<'_>>,
    cancel_check: Option<CancelCb<'_>>,
) -> Result<AnalysisResults3D, String> {
    let t0 = std::time::Instant::now();
    let model = project.build_model()?;
    let materials = project.build_materials();
    let colors = project.material_colors();
    let col_opts = project.build_column_options(Some(kv_val))?;
    let an = &project.analysis;
    let sc = &project.surface_config;
    let primary = if an.methods.contains(&sc.primary_method) {
        sc.primary_method.clone()
    } else {
        an.methods
            .first()
            .cloned()
            .unwrap_or_else(|| "bishop".into())
    };

    let mut cancelled = false;
    let (_surf, cols, trials, local_minima, evals) = if sc.mode == "user" {
        let surf = project.user_slip_surface().ok_or("user surface missing")?;
        let cols = discretize_columns(&model, &surf, &materials, &col_opts, Some(&colors))
            .map_err(|e| e.to_string())?;
        (cols.surface.clone(), cols, Vec::new(), Vec::new(), 1usize)
    } else {
        let mut settings = project.build_search_settings();
        settings.primary_method = primary.clone();
        let sr = search_critical_surface_3d(
            &model,
            &materials,
            &col_opts,
            &settings,
            an.tolerance,
            an.max_iter,
            Some(&colors),
            progress_cb,
            best_surface_cb,
            cancel_check,
        )?;
        cancelled = sr.cancelled;
        (
            sr.critical_surface,
            sr.critical_columns,
            sr.trials,
            sr.local_minima,
            sr.evaluations,
        )
    };

    let surf = cols.surface.clone();
    let mut method_results = Vec::new();
    for meth in &an.methods {
        let r = solve_surface_3d(
            &cols,
            meth,
            an.tolerance,
            an.max_iter,
            an.m_alpha_min,
            &an.gle_interslice,
        );
        method_results.push((meth.clone(), r));
    }
    let prim_fos = method_results
        .iter()
        .find(|(k, _)| k == &primary)
        .map(|(_, r)| r.fos)
        .unwrap_or(f64::NAN);
    let safety_map = compute_safety_map_3d(
        &model,
        &trials,
        Some(&surf),
        Some(prim_fos),
        64,
        48,
        an.min_depth,
    );
    let mut warnings = Vec::new();
    if an.pore_mode == "grid" && !project.pore_grid.is_empty() {
        warnings.push(
            "Pore-pressure grid used: inverse-distance weighting of all samples, also outside the sample hull.".into(),
        );
    }
    let elapsed = t0.elapsed().as_secs_f64();
    Ok(AnalysisResults3D {
        model,
        critical_surface: surf,
        columns: cols,
        method_results,
        primary_method: primary,
        governing_kv: kv_val,
        trials,
        safety_map: Some(safety_map),
        local_minima,
        result_label: project.design.result_label().to_string(),
        design_summary: if project.design.active() {
            project.design.summary()
        } else {
            String::new()
        },
        warnings,
        evaluations: evals,
        elapsed_s: elapsed,
        cancelled,
    })
}

pub fn run_analysis_3d(
    project: &Project3D,
    progress_cb: Option<ProgressCb<'_>>,
    best_surface_cb: Option<SurfaceCb<'_>>,
    cancel_check: Option<CancelCb<'_>>,
) -> Result<AnalysisResults3D, String> {
    project.validate(true)?;
    let kv = project.analysis.kv;
    if project.analysis.both_kv_signs && kv.abs() > 1e-9 {
        let r_pos = run_for_kv(
            project,
            kv.abs(),
            progress_cb,
            best_surface_cb,
            cancel_check,
        )?;
        let r_neg = run_for_kv(
            project,
            -kv.abs(),
            progress_cb,
            best_surface_cb,
            cancel_check,
        )?;
        let f_pos = if r_pos.critical_fos().is_finite() {
            r_pos.critical_fos()
        } else {
            f64::INFINITY
        };
        let f_neg = if r_neg.critical_fos().is_finite() {
            r_neg.critical_fos()
        } else {
            f64::INFINITY
        };
        let (mut best, other) = if f_pos <= f_neg {
            (r_pos, r_neg)
        } else {
            (r_neg, r_pos)
        };
        best.elapsed_s = other.elapsed_s + best.elapsed_s;
        best.evaluations += other.evaluations;
        return Ok(best);
    }
    run_for_kv(project, kv, progress_cb, best_surface_cb, cancel_check)
}

pub fn report_text_3d(project: &Project3D, res: &AnalysisResults3D) -> String {
    let cols = &res.columns;
    let mut lines = vec![
        format!(
            "SlipSurfaceIQ-3D Engineering Summary — {}",
            project.summary.title
        ),
        "=".repeat(72),
        format!(
            "Domain X: [{:.2}, {:.2}] m | Y: [{:.2}, {:.2}] m | z_min: {:.2} m",
            project.x_min, project.x_max, project.y_min, project.y_max, project.z_min
        ),
        format!(
            "Active Columns: {} (grid {} x {}, dx={:.3} m, dy={:.3} m)",
            cols.n(),
            cols.nx_grid,
            cols.ny_grid,
            cols.dx,
            cols.dy
        ),
        format!(
            "Sliding Volume: {:.2} m^3 | Total Weight: {:.1} kN | Max Depth: {:.2} m",
            cols.total_volume(),
            cols.total_weight(),
            cols.max_depth()
        ),
        format!(
            "Sliding Azimuth: {:.1} deg | Seismic: kh={}, kv={}",
            cols.azimuth_deg, cols.kh, res.governing_kv
        ),
        format!(
            "Reinforcement Intersections: {} | Evaluations: {} ({:.2} s)",
            cols.support_hits.len(),
            res.evaluations,
            res.elapsed_s
        ),
    ];
    if !res.design_summary.is_empty() {
        lines.push(format!("Design Standard: {}", res.design_summary));
        lines.push(
            "Reported values are over-design factors (ODF >= 1.0 satisfies the limit state)."
                .into(),
        );
    }
    lines.push("-".repeat(72));
    lines.push(format!(
        "{:<26} {:>9} {:>6} {:>6} {:>9} {:>9}",
        "Method", res.result_label, "Conv", "Adm", "lambda", "m_a,min"
    ));
    lines.push("-".repeat(72));
    for (key, r) in &res.method_results {
        let label = crate::lem::method_label(key);
        let fos = if r.fos.is_finite() {
            format!("{:.4}", r.fos)
        } else {
            "N/A".into()
        };
        let lam = if r.lam.is_finite() {
            format!("{:.4}", r.lam)
        } else {
            "-".into()
        };
        let ma = if r.m_alpha_min.is_finite() {
            format!("{:.3}", r.m_alpha_min)
        } else {
            "-".into()
        };
        lines.push(format!(
            "{:<26} {:>9} {:>6} {:>6} {:>9} {:>9}",
            label, fos, r.converged, r.admissible, lam, ma
        ));
        if !r.issue.is_empty() {
            lines.push(format!("  * Admissibility note: {}", r.issue));
        }
        if !r.message.is_empty() {
            lines.push(format!("  * Solver message: {}", r.message));
        }
    }
    for w in &res.warnings {
        lines.push(format!("WARNING: {w}"));
    }
    if res.local_minima.len() > 1 {
        lines.push("-".repeat(72));
        lines.push(format!(
            "Distinct critical surfaces ({}):",
            crate::lem::method_label(&res.primary_method)
        ));
        lines.push(format!(
            "{:>3} {:>9} {:>14} {:>9}   Centroid (x, y) [m]",
            "#", res.result_label, "Volume [m^3]", "Azimuth"
        ));
        for (i, lm) in res.local_minima.iter().enumerate() {
            lines.push(format!(
                "{:>3} {:>9.4} {:>14.1} {:>8.1}°   ({:.2}, {:.2})",
                i + 1,
                lm.fos,
                lm.volume,
                lm.azimuth_deg,
                lm.centroid_xy.0,
                lm.centroid_xy.1
            ));
        }
    }
    lines.push("=".repeat(72));
    lines.join("\n")
}
