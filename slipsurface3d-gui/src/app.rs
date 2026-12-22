//! egui desktop application for SlipSurfaceIQ-3D.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender, TryRecvError};
use std::sync::Arc;
use std::time::Duration;

use eframe::egui;
use egui::{Color32, RichText};

use slipsurface3d::analysis::{report_text_3d, run_analysis_3d, AnalysisResults3D};
use slipsurface3d::cross_section::{
    compare_2d_cross_section, export_2d_slp_json, CrossSection2DResult,
};
use slipsurface3d::design::design_presets;
use slipsurface3d::exchange::{
    export_dxf_3d, export_esri_ascii_dem, export_obj_mesh, export_stl_mesh, import_horizon_file,
    import_obj_slip_surface, import_stl_slip_surface,
};
use slipsurface3d::geometry::surfaces::SlipSurface;
use slipsurface3d::geometry::terrain::{simple_3d_slope, HorizonSurface, WeakLayer3D};
use slipsurface3d::lem::methods_3d;
use slipsurface3d::loads::{
    generate_bolt_pattern_3d, BoltPatternSpec3D, GeotextileSheet3D, PatchLoad3D, PileRow3D,
    PointLoad3D, SupportType3D,
};
use slipsurface3d::materials::{model_labels, MaterialSpec3D};
use slipsurface3d::optimizer::search::EFFORT_PRESETS;
use slipsurface3d::probabilistic::{
    default_random_specs_3d, run_probabilistic_3d, run_sensitivity_3d, ProbabilisticResult3D,
    SensitivityCurve3D,
};
use slipsurface3d::project_examples::{example_projects, load_example};
use slipsurface3d::project_model::{Project3D, SurfaceConfig3D};
use slipsurface3d::report::export_pdf_report_3d;
use slipsurface3d::seismic::{
    estimate_newmark_displacement_3d, find_yield_acceleration_3d, NewmarkResult3D,
    YieldAccelerationResult3D,
};
use slipsurface3d::stages::{run_staged_analysis_3d, StageResult3D};

use crate::history::{History, Snapshot};
use crate::viewport::{ViewportState, SCALAR_FIELDS};

/// Stores a finished job's outcome in the application.
type Apply = Box<dyn FnOnce(&mut App) + Send>;

enum JobMsg {
    Progress(usize, usize, f64),
    Best(SlipSurface),
    Done(Apply),
}

/// The one analysis running in the background.
struct Job {
    name: &'static str,
    rx: Receiver<JobMsg>,
    cancel: Arc<AtomicBool>,
    /// Honours `cancel` and still delivers a result; otherwise Stop abandons it.
    stoppable: bool,
}

struct ParamForm {
    height: f64,
    ratio: f64,
    toe_x: f64,
    left_bench: f64,
    right_bench: f64,
    depth: f64,
    width_y: f64,
    c: f64,
    phi: f64,
    gamma: f64,
    water: bool,
}

impl Default for ParamForm {
    fn default() -> Self {
        Self {
            height: 12.0,
            ratio: 2.0,
            toe_x: 15.0,
            left_bench: 15.0,
            right_bench: 20.0,
            depth: 12.0,
            width_y: 40.0,
            c: 15.0,
            phi: 26.0,
            gamma: 19.0,
            water: false,
        }
    }
}

struct ProbForm {
    n_samples: usize,
    sampling: String,
    fixed_surface: bool,
    seed: u64,
    n_points: usize,
}

impl Default for ProbForm {
    fn default() -> Self {
        Self {
            n_samples: 200,
            sampling: "lhs".into(),
            fixed_surface: true,
            seed: 42,
            n_points: 9,
        }
    }
}

struct SeismicForm {
    kh_max: f64,
    pga_g: f64,
    mw: f64,
    method: String,
}

impl Default for SeismicForm {
    fn default() -> Self {
        Self {
            kh_max: 1.5,
            pga_g: 0.3,
            mw: 6.5,
            method: "bishop".into(),
        }
    }
}

pub struct App {
    project: Project3D,
    results: Option<AnalysisResults3D>,
    project_path: Option<PathBuf>,
    status: String,
    viewport: ViewportState,
    selected_method: String,
    history: History,
    /// Name field being typed in; applied when it loses focus.
    name_edit: Option<(egui::Id, String)>,

    job: Option<Job>,
    progress: (usize, usize, f64),
    preview_surface: Option<SlipSurface>,

    show_param: bool,
    show_materials: bool,
    show_analysis: bool,
    show_loads: bool,
    show_weak: bool,
    show_stages: bool,
    show_columns: bool,
    show_cross: bool,
    show_prob: bool,
    show_seismic: bool,
    show_about: bool,

    param: ParamForm,
    prob: ProbForm,
    seismic: SeismicForm,
    cross_result: Option<CrossSection2DResult>,
    prob_result: Option<ProbabilisticResult3D>,
    sensitivity: Vec<SensitivityCurve3D>,
    seismic_result: Option<(YieldAccelerationResult3D, Option<NewmarkResult3D>)>,
    stage_results: Vec<StageResult3D>,

    weak_material: String,
    weak_name: String,
    weak_z0: f64,
    weak_dip: f64,
    weak_dip_dir: f64,
    weak_thickness: f64,

    new_patch: PatchLoad3D,
    new_stage: slipsurface3d::project_model::Stage3D,
    bolt_pattern: BoltPatternSpec3D,
    new_geotextile: GeotextileSheet3D,
    new_pile: PileRow3D,
    piezo_name: String,
    piezo_z0: f64,
    piezo_dip: f64,
    piezo_dip_dir: f64,
}

impl App {
    pub fn new(_cc: &eframe::CreationContext<'_>) -> Self {
        Self::empty()
    }

    fn empty() -> Self {
        let project = Project3D::empty();
        Self {
            selected_method: project.surface_config.primary_method.clone(),
            history: History::new(&project),
            name_edit: None,
            project,
            results: None,
            project_path: None,
            status: "Ready — build or open a 3D slope model.".into(),
            viewport: ViewportState::default(),
            job: None,
            progress: (0, 0, f64::NAN),
            preview_surface: None,
            show_param: false,
            show_materials: false,
            show_analysis: false,
            show_loads: false,
            show_weak: false,
            show_stages: false,
            show_columns: false,
            show_cross: false,
            show_prob: false,
            show_seismic: false,
            show_about: false,
            param: ParamForm::default(),
            prob: ProbForm::default(),
            seismic: SeismicForm::default(),
            cross_result: None,
            prob_result: None,
            sensitivity: Vec::new(),
            seismic_result: None,
            stage_results: Vec::new(),
            weak_material: String::new(),
            weak_name: "Weak Layer 1".into(),
            weak_z0: 0.0,
            weak_dip: 0.0,
            weak_dip_dir: 180.0,
            weak_thickness: 0.0,
            new_patch: PatchLoad3D::new(20.0, 30.0, 10.0, 30.0, 25.0, Some(25.0)),
            new_stage: Default::default(),
            bolt_pattern: BoltPatternSpec3D::default(),
            new_geotextile: GeotextileSheet3D::default(),
            new_pile: PileRow3D::default(),
            piezo_name: "Piezometric 1".into(),
            piezo_z0: 0.0,
            piezo_dip: 0.0,
            piezo_dip_dir: 180.0,
        }
    }

    /// Turn whatever changed in the project into an undo step.
    fn sync_project(&mut self) {
        if self.history.record(&self.project, &self.project_path) {
            self.invalidate_results();
        }
    }

    /// Everything computed from the previous model is stale.
    fn invalidate_results(&mut self) {
        self.results = None;
        self.preview_surface = None;
        self.cross_result = None;
        self.prob_result = None;
        self.sensitivity.clear();
        self.seismic_result = None;
        self.stage_results.clear();
        self.viewport.selected_column = None;
        if let Some(job) = self.job.take() {
            job.cancel.store(true, Ordering::Relaxed);
            self.status = format!("Model changed: the running {} was discarded.", job.name);
        }
    }

    fn restore(&mut self, snapshot: Snapshot, status: &str) {
        (self.project, self.project_path) = snapshot;
        self.status = status.into();
        self.invalidate_results();
        self.viewport.initialized = false;
    }

    fn undo(&mut self) {
        self.sync_project();
        if let Some(snapshot) = self.history.undo() {
            self.restore(snapshot, "Undo.");
        }
    }

    fn redo(&mut self) {
        self.sync_project();
        if let Some(snapshot) = self.history.redo() {
            self.restore(snapshot, "Redo.");
        }
    }
    fn open_dialog(&mut self) {
        if let Some(path) = rfd::FileDialog::new()
            .add_filter("Slope Projects", &["json"])
            .pick_file()
        {
            self.open_path(path);
        }
    }

    pub fn open_path(&mut self, path: PathBuf) {
        match Project3D::load(&path) {
            Ok(p) => {
                self.project = p;
                self.project_path = Some(path.clone());
                self.viewport.initialized = false;
                self.selected_method = self
                    .project
                    .analysis
                    .methods
                    .first()
                    .cloned()
                    .unwrap_or_else(|| "bishop".into());
                self.status = format!("Opened {}", path.display());
            }
            Err(e) => self.status = format!("Open failed: {e}"),
        }
    }

    fn save_project(&mut self, save_as: bool) {
        let path = if save_as || self.project_path.is_none() {
            rfd::FileDialog::new()
                .add_filter("3D Slope Project", &["json"])
                .set_file_name("model.slp3d.json")
                .save_file()
        } else {
            self.project_path.clone()
        };
        let Some(path) = path else { return };
        match self.project.save(&path) {
            Ok(()) => {
                self.project_path = Some(path.clone());
                self.status = format!("Saved {}", path.display());
            }
            Err(e) => self.status = format!("Save failed: {e}"),
        }
    }

    /// Run `work` on a worker thread, one job at a time.
    fn spawn_job<F>(&mut self, name: &'static str, stoppable: bool, work: F)
    where
        F: FnOnce(&Sender<JobMsg>, &AtomicBool) -> Apply + Send + 'static,
    {
        self.sync_project();
        if self.job.is_some() {
            self.status = "Another analysis is still running.".into();
            return;
        }
        let (tx, rx) = channel();
        let cancel = Arc::new(AtomicBool::new(false));
        self.job = Some(Job {
            name,
            rx,
            cancel: cancel.clone(),
            stoppable,
        });
        self.progress = (0, 0, f64::NAN);
        self.status = format!("Running {name}…");
        std::thread::spawn(move || {
            let apply = work(&tx, &cancel);
            let _ = tx.send(JobMsg::Done(apply));
        });
    }

    fn stop_job(&mut self) {
        let Some(job) = &self.job else { return };
        job.cancel.store(true, Ordering::Relaxed);
        if !job.stoppable {
            self.status = format!("Cancelled the {}.", job.name);
            self.job = None;
        }
    }

    fn poll_job(&mut self, ctx: &egui::Context) {
        let mut msgs = Vec::new();
        let mut died = false;
        if let Some(job) = &self.job {
            loop {
                match job.rx.try_recv() {
                    Ok(m) => msgs.push(m),
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => {
                        died = true;
                        break;
                    }
                }
            }
        }
        for msg in msgs {
            match msg {
                JobMsg::Progress(gen, total, best) => {
                    self.progress = (gen, total, best);
                    if best < 1e5 {
                        self.status =
                            format!("Search generation {gen}/{total} — best FoS = {best:.4}");
                    }
                }
                JobMsg::Best(surf) => self.preview_surface = Some(surf),
                JobMsg::Done(apply) => {
                    died = false;
                    // An edit made while the job ran discards it here.
                    self.sync_project();
                    if self.job.take().is_some() {
                        self.preview_surface = None;
                        apply(self);
                    }
                }
            }
        }
        if died {
            if let Some(job) = self.job.take() {
                self.preview_surface = None;
                self.status = format!("The {} failed unexpectedly.", job.name);
            }
        }
        if self.job.is_some() {
            ctx.request_repaint_after(Duration::from_millis(100));
        }
    }

    fn start_compute(&mut self) {
        if !self.project.has_geometry() {
            self.status = "No 3D geometry defined. Create a slope or import a surface.".into();
            return;
        }
        if let Err(e) = self.project.validate(true) {
            self.status = format!("Validation failed: {e}");
            return;
        }
        let project = self.project.clone();
        self.spawn_job("3D analysis", true, move |tx, cancel| {
            let progress = |g: usize, n: usize, f: f64| {
                let _ = tx.send(JobMsg::Progress(g, n, f));
            };
            let best = |s: &SlipSurface, _f: f64| {
                let _ = tx.send(JobMsg::Best(s.clone()));
            };
            let cancelled = || cancel.load(Ordering::Relaxed);
            let res = run_analysis_3d(&project, Some(&progress), Some(&best), Some(&cancelled));
            Box::new(move |app: &mut App| match res {
                Ok(r) => {
                    app.status = format!(
                        "Analysis complete in {:.2} s — {} = {:.4}",
                        r.elapsed_s,
                        r.result_label,
                        r.critical_fos()
                    );
                    app.selected_method = r.primary_method.clone();
                    app.results = Some(r);
                }
                Err(e) => app.status = format!("Analysis failed: {e}"),
            })
        });
    }

    fn start_staged(&mut self) {
        let project = self.project.clone();
        self.spawn_job("staged analysis", true, move |_, cancel| {
            let cancelled = || cancel.load(Ordering::Relaxed);
            let res = run_staged_analysis_3d(&project, None, Some(&cancelled));
            Box::new(move |app: &mut App| match res {
                Ok(results) => {
                    app.stage_results = results;
                    app.status = "Staged analysis complete.".into();
                }
                Err(e) => app.status = format!("Staged analysis failed: {e}"),
            })
        });
    }

    fn start_cross_section(&mut self) {
        let project = self.project.clone();
        let results = self.results.clone();
        self.spawn_job("cross-section", false, move |_, _| {
            let res = compare_2d_cross_section(&project, results.as_ref(), None, 50, 121);
            Box::new(move |app: &mut App| match res {
                Ok(r) => {
                    app.status = format!("2D section at y = {:.2} m computed.", r.y0);
                    app.cross_result = Some(r);
                }
                Err(e) => app.status = format!("Cross-section failed: {e}"),
            })
        });
    }

    fn start_probabilistic(&mut self) {
        let project = self.project.clone();
        let surface = self.results.as_ref().map(|r| r.critical_surface.clone());
        let specs = default_random_specs_3d(&project);
        let (n, sampling, fixed, seed) = (
            self.prob.n_samples,
            self.prob.sampling.clone(),
            self.prob.fixed_surface,
            self.prob.seed,
        );
        self.spawn_job("probabilistic analysis", false, move |_, _| {
            let res = run_probabilistic_3d(
                &project,
                &specs,
                n,
                &sampling,
                fixed,
                surface.as_ref(),
                None,
                seed,
            );
            Box::new(move |app: &mut App| match res {
                Ok(r) => {
                    app.status = format!("Reliability: Pf = {:.4}, β = {:.3}", r.pf, r.beta_normal);
                    app.prob_result = Some(r);
                }
                Err(e) => app.status = format!("Probabilistic analysis failed: {e}"),
            })
        });
    }

    fn start_sensitivity(&mut self) {
        let project = self.project.clone();
        let surface = self.results.as_ref().map(|r| r.critical_surface.clone());
        let n_points = self.prob.n_points;
        self.spawn_job("sensitivity analysis", false, move |_, _| {
            let res = run_sensitivity_3d(&project, None, n_points, surface.as_ref(), None);
            Box::new(move |app: &mut App| match res {
                Ok(curves) => {
                    app.status = "Sensitivity analysis complete.".into();
                    app.sensitivity = curves;
                }
                Err(e) => app.status = format!("Sensitivity failed: {e}"),
            })
        });
    }

    fn start_seismic(&mut self) {
        let project = self.project.clone();
        let surface = self.results.as_ref().map(|r| r.critical_surface.clone());
        let method = self.seismic.method.clone();
        let (kh_max, pga_g, mw) = (self.seismic.kh_max, self.seismic.pga_g, self.seismic.mw);
        self.spawn_job("seismic analysis", false, move |_, _| {
            let res =
                find_yield_acceleration_3d(&project, surface.as_ref(), Some(&method), kh_max, 1e-4);
            Box::new(move |app: &mut App| match res {
                Ok(ky) => {
                    let newmark = if ky.converged && ky.ky_g > 0.0 {
                        estimate_newmark_displacement_3d(ky.ky_g, pga_g, mw, None, None).ok()
                    } else {
                        None
                    };
                    app.status = format!("ky = {:.4} g", ky.ky_g);
                    app.seismic_result = Some((ky, newmark));
                }
                Err(e) => app.status = format!("Seismic analysis failed: {e}"),
            })
        });
    }
    fn apply_parametric(&mut self) {
        let model = simple_3d_slope(
            self.param.height,
            self.param.ratio,
            self.param.toe_x,
            self.param.left_bench,
            self.param.right_bench,
            self.param.depth,
            self.param.width_y,
            "Slope Soil",
            if self.param.water {
                Some(vec![
                    [model_x0(&self.param), 0.0],
                    [model_x1(&self.param), self.param.height * 0.55],
                ])
            } else {
                None
            },
            "Parametric 3D Slope",
        );
        let mat = MaterialSpec3D {
            name: "Slope Soil".into(),
            model: "MC".into(),
            gamma: self.param.gamma,
            gamma_sat: self.param.gamma + 1.0,
            c: self.param.c,
            phi: self.param.phi,
            use_water: self.param.water,
            color: "#e0b438".into(),
            ..Default::default()
        };
        let mut analysis = slipsurface3d::project_model::AnalysisSettings3D::default();
        analysis.pore_mode = if self.param.water {
            "water_table".into()
        } else {
            "none".into()
        };
        self.project_path = None;
        self.project = Project3D {
            summary: slipsurface3d::project_model::ProjectSummary3D {
                title: "Parametric 3D Slope".into(),
                ..Default::default()
            },
            materials: vec![mat.clone()],
            x_min: model.x_min,
            x_max: model.x_max,
            y_min: model.y_min,
            y_max: model.y_max,
            z_min: model.z_min,
            ground: Some(model.ground.clone()),
            layers: vec![(mat.name.clone(), model.ground)],
            water_table: model.water_table,
            analysis,
            surface_config: SurfaceConfig3D {
                mode: "search".into(),
                surface_kind: "ellipsoid".into(),
                effort: "normal".into(),
                primary_method: "bishop".into(),
                ..Default::default()
            },
            ..Default::default()
        };
        self.viewport.initialized = false;
        self.show_param = false;
        self.status = "Created parametric 3D slope.".into();
    }

    fn load_example(&mut self, key: &str) {
        match load_example(key) {
            Ok(p) => {
                self.project = p;
                self.project_path = None;
                self.viewport.initialized = false;
                self.selected_method = self
                    .project
                    .analysis
                    .methods
                    .first()
                    .cloned()
                    .unwrap_or_else(|| "bishop".into());
                self.status = format!("Loaded example: {}", self.project.summary.title);
            }
            Err(e) => self.status = e,
        }
    }

    fn export_obj(&mut self) {
        let Some(path) = rfd::FileDialog::new()
            .add_filter("OBJ", &["obj"])
            .set_file_name("slope_3d.obj")
            .save_file()
        else {
            return;
        };
        let mut meshes = Vec::new();
        if let Some(g) = self.project.ground.as_ref() {
            meshes.push((
                "Ground_3D".to_string(),
                slipsurface3d::exchange::horizon_mesh(
                    g,
                    (self.project.x_min, self.project.x_max),
                    (self.project.y_min, self.project.y_max),
                    54,
                    42,
                ),
            ));
        }
        if let Some(r) = &self.results {
            let gz = |x: f64, y: f64| {
                self.project
                    .ground
                    .as_ref()
                    .map(|g| g.z_at(x, y))
                    .unwrap_or(f64::NAN)
            };
            meshes.push((
                "Critical_Slip_3D".to_string(),
                r.critical_surface.to_mesh(
                    (self.project.x_min, self.project.x_max),
                    (self.project.y_min, self.project.y_max),
                    Some(&gz),
                    48,
                    40,
                ),
            ));
        }
        let refs: Vec<(&str, slipsurface3d::geometry::surfaces::MeshData)> = meshes
            .iter()
            .map(|(n, m)| (n.as_str(), m.clone()))
            .collect();
        match export_obj_mesh(&path, &refs) {
            Ok(()) => self.status = format!("Exported OBJ to {}", path.display()),
            Err(e) => self.status = format!("OBJ export failed: {e}"),
        }
    }

    fn export_stl(&mut self) {
        let Some(path) = rfd::FileDialog::new()
            .add_filter("STL", &["stl"])
            .set_file_name("slope_3d.stl")
            .save_file()
        else {
            return;
        };
        let mut meshes = Vec::new();
        if let Some(g) = self.project.ground.as_ref() {
            meshes.push((
                "Ground_3D",
                slipsurface3d::exchange::horizon_mesh(
                    g,
                    (self.project.x_min, self.project.x_max),
                    (self.project.y_min, self.project.y_max),
                    54,
                    42,
                ),
            ));
        }
        if let Some(r) = &self.results {
            let gz = |x: f64, y: f64| {
                self.project
                    .ground
                    .as_ref()
                    .map(|g| g.z_at(x, y))
                    .unwrap_or(f64::NAN)
            };
            meshes.push((
                "Critical_Slip_3D",
                r.critical_surface.to_mesh(
                    (self.project.x_min, self.project.x_max),
                    (self.project.y_min, self.project.y_max),
                    Some(&gz),
                    48,
                    40,
                ),
            ));
        }
        match export_stl_mesh(&path, &meshes, true) {
            Ok(()) => self.status = format!("Exported STL to {}", path.display()),
            Err(e) => self.status = format!("STL export failed: {e}"),
        }
    }

    fn export_dxf(&mut self) {
        let Some(path) = rfd::FileDialog::new()
            .add_filter("DXF", &["dxf"])
            .set_file_name("slope_3d.dxf")
            .save_file()
        else {
            return;
        };
        let model = match self.project.build_model() {
            Ok(m) => m,
            Err(e) => {
                self.status = e;
                return;
            }
        };
        let crit = self.results.as_ref().map(|r| {
            let gz = |x: f64, y: f64| model.ground.z_at(x, y);
            r.critical_surface.to_mesh(
                (model.x_min, model.x_max),
                (model.y_min, model.y_max),
                Some(&gz),
                48,
                40,
            )
        });
        match export_dxf_3d(&path, &model, crit.as_ref(), 40, 30) {
            Ok(()) => self.status = format!("Exported DXF to {}", path.display()),
            Err(e) => self.status = format!("DXF export failed: {e}"),
        }
    }

    fn export_dem(&mut self) {
        let Some(path) = rfd::FileDialog::new()
            .add_filter("ESRI ASCII DEM", &["asc"])
            .set_file_name("terrain.asc")
            .save_file()
        else {
            return;
        };
        let Some(g) = &self.project.ground else {
            self.status = "No ground surface to export.".into();
            return;
        };
        match export_esri_ascii_dem(
            &path,
            g,
            (self.project.x_min, self.project.x_max),
            (self.project.y_min, self.project.y_max),
            1.0,
            -9999.0,
        ) {
            Ok(()) => self.status = format!("Exported DEM to {}", path.display()),
            Err(e) => self.status = format!("DEM export failed: {e}"),
        }
    }

    fn export_pdf(&mut self) {
        let Some(res) = &self.results else {
            self.status = "Compute 3D stability first.".into();
            return;
        };
        let Some(path) = rfd::FileDialog::new()
            .add_filter("PDF", &["pdf"])
            .set_file_name("report_3d.pdf")
            .save_file()
        else {
            return;
        };
        match export_pdf_report_3d(&path, &self.project, res) {
            Ok(()) => self.status = format!("Saved PDF report to {}", path.display()),
            Err(e) => self.status = format!("PDF export failed: {e}"),
        }
    }

    fn export_cross(&mut self) {
        let Some(path) = rfd::FileDialog::new()
            .add_filter("2D Project", &["json"])
            .set_file_name("section_2d.slp.json")
            .save_file()
        else {
            return;
        };
        match export_2d_slp_json(&path, &self.project, None) {
            Ok(()) => self.status = format!("Exported 2D section to {}", path.display()),
            Err(e) => self.status = format!("2D export failed: {e}"),
        }
    }

    fn import_terrain(&mut self) {
        let Some(path) = rfd::FileDialog::new()
            .add_filter("Terrain", &["obj", "stl", "asc", "csv", "xyz", "dxf"])
            .pick_file()
        else {
            return;
        };
        match import_horizon_file(&path, None) {
            Ok(h) => {
                let (x0, x1, y0, y1, zmin) = horizon_bounds(&h);
                self.project.x_min = x0;
                self.project.x_max = x1;
                self.project.y_min = y0;
                self.project.y_max = y1;
                self.project.z_min = zmin - 10.0;
                self.project.ground = Some(h.clone());
                self.project.layers = vec![(self.project.materials[0].name.clone(), h)];
                self.project.profile_regions.clear();
                self.viewport.initialized = false;
                self.status = format!("Imported terrain from {}", path.display());
            }
            Err(e) => self.status = format!("Terrain import failed: {e}"),
        }
    }

    fn import_slip(&mut self) {
        let Some(path) = rfd::FileDialog::new()
            .add_filter("Slip mesh", &["obj", "stl"])
            .pick_file()
        else {
            return;
        };
        let res = if path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .eq_ignore_ascii_case("stl")
        {
            import_stl_slip_surface(&path)
        } else {
            import_obj_slip_surface(&path)
        };
        match res {
            Ok(s) => {
                self.project.surface_config.mode = "user".into();
                self.project.surface_config.user_surface = Some(s);
                self.status = format!("Imported user slip surface from {}", path.display());
            }
            Err(e) => self.status = format!("Slip import failed: {e}"),
        }
    }

    fn draw_menu(&mut self, ctx: &egui::Context) {
        egui::TopBottomPanel::top("menu_bar").show(ctx, |ui| {
            egui::menu::bar(ui, |ui| {
                ui.menu_button("File", |ui| {
                    if ui.button("New Empty Project").clicked() {
                        self.project = Project3D::empty();
                        self.project_path = None;
                        self.viewport.initialized = false;
                        ui.close_menu();
                    }
                    if ui.button("New Parametric 3D Slope…").clicked() {
                        self.show_param = true;
                        ui.close_menu();
                    }
                    if ui.button("Open Project…").clicked() {
                        self.open_dialog();
                        ui.close_menu();
                    }
                    if ui.button("Import & Extrude 2D (.slp.json)…").clicked() {
                        if let Some(path) = rfd::FileDialog::new()
                            .add_filter("2D Project", &["json"])
                            .pick_file()
                        {
                            match slipsurface3d::project_import::import_2d_project(
                                &path, 0.0, 30.0, false,
                            ) {
                                Ok(p) => {
                                    self.project = p;
                                    self.project_path = None;
                                    self.viewport.initialized = false;
                                    self.status = "Imported and extruded 2D project.".into();
                                }
                                Err(e) => self.status = format!("2D import failed: {e}"),
                            }
                        }
                        ui.close_menu();
                    }
                    ui.menu_button("Built-in 3D Examples & Benchmarks", |ui| {
                        for (key, label) in example_projects() {
                            if ui.button(label).clicked() {
                                self.load_example(key);
                                ui.close_menu();
                            }
                        }
                    });
                    ui.separator();
                    if ui.button("Save Project").clicked() {
                        self.save_project(false);
                        ui.close_menu();
                    }
                    if ui.button("Save Project As…").clicked() {
                        self.save_project(true);
                        ui.close_menu();
                    }
                    ui.separator();
                    ui.menu_button("Export", |ui| {
                        if ui.button("Wavefront OBJ…").clicked() {
                            self.export_obj();
                            ui.close_menu();
                        }
                        if ui.button("Binary STL…").clicked() {
                            self.export_stl();
                            ui.close_menu();
                        }
                        if ui.button("3D DXF…").clicked() {
                            self.export_dxf();
                            ui.close_menu();
                        }
                        if ui.button("ESRI ASCII DEM…").clicked() {
                            self.export_dem();
                            ui.close_menu();
                        }
                        if ui.button("PDF Report…").clicked() {
                            self.export_pdf();
                            ui.close_menu();
                        }
                        if ui.button("2D Cross-Section (.slp.json)…").clicked() {
                            self.export_cross();
                            ui.close_menu();
                        }
                    });
                    ui.menu_button("Import", |ui| {
                        if ui
                            .button("Terrain Horizon (OBJ/STL/DEM/CSV/DXF)…")
                            .clicked()
                        {
                            self.import_terrain();
                            ui.close_menu();
                        }
                        if ui.button("User 3D Slip Surface (OBJ/STL)…").clicked() {
                            self.import_slip();
                            ui.close_menu();
                        }
                    });
                    ui.separator();
                    if ui.button("Exit").clicked() {
                        ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                    }
                });
                ui.menu_button("Edit", |ui| {
                    if ui.button("Undo").clicked() {
                        self.undo();
                        ui.close_menu();
                    }
                    if ui.button("Redo").clicked() {
                        self.redo();
                        ui.close_menu();
                    }
                });
                ui.menu_button("Model", |ui| {
                    if ui.button("Materials & Constitutive Models…").clicked() {
                        self.show_materials = true;
                        ui.close_menu();
                    }
                    if ui.button("Loads, Bolts & Tension Crack…").clicked() {
                        self.show_loads = true;
                        ui.close_menu();
                    }
                    if ui.button("Weak Layers & Piezometric Surfaces…").clicked() {
                        self.show_weak = true;
                        ui.close_menu();
                    }
                    if ui.button("Construction Stages…").clicked() {
                        self.show_stages = true;
                        ui.close_menu();
                    }
                    if ui.button("Analysis & Slip Surface Settings…").clicked() {
                        self.show_analysis = true;
                        ui.close_menu();
                    }
                });
                ui.menu_button("Analysis", |ui| {
                    if ui.button("Compute 3D Stability (F9)").clicked() {
                        self.start_compute();
                        ui.close_menu();
                    }
                    if ui.button("Stop Analysis").clicked() {
                        self.stop_job();
                        ui.close_menu();
                    }
                    ui.separator();
                    if ui.button("Inspect 3D Column Table…").clicked() {
                        self.show_columns = true;
                        ui.close_menu();
                    }
                    if ui
                        .button("2D Cross-Section & F3D/F2D Comparison…")
                        .clicked()
                    {
                        self.show_cross = true;
                        ui.close_menu();
                    }
                    if ui.button("Probabilistic & Tornado Sensitivity…").clicked() {
                        self.show_prob = true;
                        ui.close_menu();
                    }
                    if ui.button("Seismic ky & Newmark…").clicked() {
                        self.show_seismic = true;
                        ui.close_menu();
                    }
                });
                ui.menu_button("View", |ui| {
                    for (label, code) in [
                        ("Isometric 3D", "iso"),
                        ("Plan XY", "xy"),
                        ("Front XZ", "xz"),
                        ("Side YZ", "yz"),
                    ] {
                        if ui.button(label).clicked() {
                            self.viewport.reset_camera(&self.project, code);
                            ui.close_menu();
                        }
                    }
                });
                ui.menu_button("Help", |ui| {
                    if ui.button("About SlipSurfaceIQ-3D…").clicked() {
                        self.show_about = true;
                        ui.close_menu();
                    }
                });
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(RichText::new(slipsurface3d::APP_NAME).strong());
                });
            });
        });
    }

    fn draw_toolbar(&mut self, ctx: &egui::Context) {
        egui::TopBottomPanel::top("toolbar").show(ctx, |ui| {
            ui.horizontal_wrapped(|ui| {
                if ui.button("New Slope").clicked() {
                    self.show_param = true;
                }
                if ui.button("Open").clicked() {
                    self.open_dialog();
                }
                if ui.button("Save").clicked() {
                    self.save_project(false);
                }
                ui.separator();
                if ui.button("Materials").clicked() {
                    self.show_materials = true;
                }
                if ui.button("Loads").clicked() {
                    self.show_loads = true;
                }
                if ui.button("Settings").clicked() {
                    self.show_analysis = true;
                }
                ui.separator();
                let busy = self.job.is_some();
                if ui
                    .add_enabled(
                        !busy,
                        egui::Button::new(RichText::new("Compute 3D (F9)").strong()),
                    )
                    .clicked()
                {
                    self.start_compute();
                }
                if ui.add_enabled(busy, egui::Button::new("Stop")).clicked() {
                    self.stop_job();
                }
                ui.separator();
                ui.label("Design:");
                let current = self.project.design.key.clone();
                egui::ComboBox::from_id_salt("design_combo")
                    .selected_text(if current == "none" {
                        "None (FoS)".to_string()
                    } else {
                        current.clone()
                    })
                    .show_ui(ui, |ui| {
                        for d in design_presets() {
                            let label = if d.key == "none" {
                                "None (FoS)".to_string()
                            } else {
                                d.label.clone()
                            };
                            if ui.selectable_label(current == d.key, label).clicked() {
                                self.project.design = d;
                            }
                        }
                    });
                ui.separator();
                if ui.button("PDF Report").clicked() {
                    self.export_pdf();
                }
            });
        });
    }

    fn draw_left(&mut self, ctx: &egui::Context) {
        egui::SidePanel::left("controls")
            .resizable(true)
            .default_width(265.0)
            .show(ctx, |ui| {
                ui.heading("3D Scene Controls");
                ui.horizontal_wrapped(|ui| {
                    for (label, code) in [
                        ("Iso", "iso"),
                        ("Plan", "xy"),
                        ("Front", "xz"),
                        ("Side", "yz"),
                    ] {
                        if ui.button(label).clicked() {
                            self.viewport.reset_camera(&self.project, code);
                        }
                    }
                });
                ui.separator();
                ui.label(RichText::new("Layers & Contours").strong());
                ui.checkbox(&mut self.viewport.show_ground, "Ground surface");
                ui.checkbox(&mut self.viewport.show_columns, "Active 3D columns");
                ui.checkbox(&mut self.viewport.show_slip, "Critical slip surface");
                ui.checkbox(&mut self.viewport.show_water, "Water table");
                ui.checkbox(&mut self.viewport.show_safety_map, "Safety map");
                ui.checkbox(
                    &mut self.viewport.show_local_minima,
                    "Secondary critical surfaces",
                );
                ui.checkbox(&mut self.viewport.show_bolts, "Reinforcement bolts");
                ui.checkbox(&mut self.viewport.show_forces, "Picked column force arrows");
                ui.checkbox(&mut self.viewport.show_axes, "Axes & bounding box");
                ui.add(
                    egui::Slider::new(&mut self.viewport.strata_opacity, 0.05..=1.0)
                        .text("Strata opacity"),
                );
                ui.separator();
                ui.label("Column scalar map:");
                egui::ComboBox::from_id_salt("scalar_combo")
                    .selected_text(
                        SCALAR_FIELDS[self.viewport.scalar_field.min(SCALAR_FIELDS.len() - 1)],
                    )
                    .show_ui(ui, |ui| {
                        for (i, label) in SCALAR_FIELDS.iter().enumerate() {
                            ui.selectable_value(&mut self.viewport.scalar_field, i, *label);
                        }
                    });
                ui.separator();
                ui.label(RichText::new("Materials").strong());
                for m in &self.project.materials {
                    ui.horizontal(|ui| {
                        let color = parse_color(&m.color);
                        ui.colored_label(color, "■");
                        ui.label(format!("{} ({}, γ={})", m.name, m.model, m.gamma));
                    });
                }
                ui.separator();
                ui.label(RichText::new("Model").strong());
                ui.label(format!(
                    "X: {:.1} … {:.1} m",
                    self.project.x_min, self.project.x_max
                ));
                ui.label(format!(
                    "Y: {:.1} … {:.1} m",
                    self.project.y_min, self.project.y_max
                ));
                ui.label(format!("z_min: {:.1} m", self.project.z_min));
                ui.label(format!("Materials: {}", self.project.materials.len()));
                ui.label(format!("Methods: {}", self.project.analysis.methods.len()));
                ui.separator();
                if ui.button("Materials & Models…").clicked() {
                    self.show_materials = true;
                }
                if ui.button("Loads & Supports…").clicked() {
                    self.show_loads = true;
                }
                if ui.button("Analysis Settings…").clicked() {
                    self.show_analysis = true;
                }
            });
    }

    fn draw_right(&mut self, ctx: &egui::Context) {
        egui::SidePanel::right("results")
            .resizable(true)
            .default_width(365.0)
            .show(ctx, |ui| {
                ui.heading("3D Stability Results");
                if !self.project.has_geometry() {
                    ui.label("Empty project — create or open a slope model.");
                    return;
                }
                if let Some(res) = &self.results {
                    ui.label(
                        RichText::new(format!(
                            "Critical {} ({}) = {:.4}",
                            res.result_label,
                            crate::short_method(&res.primary_method),
                            res.critical_fos()
                        ))
                        .strong()
                        .size(16.0)
                        .color(Color32::from_rgb(120, 220, 150)),
                    );
                    ui.label(format!(
                        "Volume {:.1} m³ · Columns {} · Azimuth {:.1}° · {:.2} s",
                        res.columns.total_volume(),
                        res.columns.n(),
                        res.columns.azimuth_deg,
                        res.elapsed_s
                    ));
                    ui.separator();
                    ui.horizontal(|ui| {
                        ui.label("Active method:");
                        egui::ComboBox::from_id_salt("method_combo")
                            .selected_text(crate::short_method(&self.selected_method))
                            .show_ui(ui, |ui| {
                                for (key, _) in methods_3d() {
                                    if res.method_results.iter().any(|(k, _)| k == key) {
                                        ui.selectable_value(
                                            &mut self.selected_method,
                                            key.to_string(),
                                            crate::short_method(key),
                                        );
                                    }
                                }
                            });
                    });
                    egui::Grid::new("result_table")
                        .striped(true)
                        .show(ui, |ui| {
                            ui.label(RichText::new("Method").strong());
                            ui.label(RichText::new(res.result_label.clone()).strong());
                            ui.label(RichText::new("Adm").strong());
                            ui.label(RichText::new("λ").strong());
                            ui.label(RichText::new("mα,min").strong());
                            ui.end_row();
                            for (key, r) in &res.method_results {
                                ui.label(crate::short_method(key));
                                ui.label(if r.fos.is_finite() {
                                    format!("{:.4}", r.fos)
                                } else {
                                    "N/A".into()
                                });
                                ui.label(if r.admissible { "OK" } else { "Warn" });
                                ui.label(if r.lam.is_finite() {
                                    format!("{:.3}", r.lam)
                                } else {
                                    "—".into()
                                });
                                ui.label(if r.m_alpha_min.is_finite() {
                                    format!("{:.3}", r.m_alpha_min)
                                } else {
                                    "—".into()
                                });
                                ui.end_row();
                            }
                        });
                    if !res.design_summary.is_empty() {
                        ui.label(RichText::new(&res.design_summary).italics());
                    }
                    ui.separator();
                    if let Some(idx) = self.viewport.selected_column {
                        if idx < res.columns.n() {
                            ui.collapsing("Selected column", |ui| {
                                let c = &res.columns;
                                let mres = res
                                    .result_for(&self.selected_method)
                                    .unwrap_or_else(|| res.primary_result());
                                let sn = mres
                                    .sigma_n_eff
                                    .as_ref()
                                    .map(|v| v[idx])
                                    .unwrap_or(f64::NAN);
                                let tm = mres.tau_mob.as_ref().map(|v| v[idx]).unwrap_or(f64::NAN);
                                egui::Grid::new("col_grid").show(ui, |ui| {
                                    for (k, v) in [
                                        (
                                            "Plan (X, Y)",
                                            format!("({:.2}, {:.2}) m", c.x[idx], c.y[idx]),
                                        ),
                                        (
                                            "Base / Top",
                                            format!("{:.2} → {:.2} m", c.z_base[idx], c.z_top[idx]),
                                        ),
                                        ("Height", format!("{:.2} m", c.h[idx])),
                                        ("Base area", format!("{:.2} m²", c.area_base[idx])),
                                        (
                                            "Base dip",
                                            format!("{:.1}°", c.alpha_s[idx].to_degrees()),
                                        ),
                                        ("Weight", format!("{:.1} kN", c.w[idx])),
                                        ("Pore pressure", format!("{:.1} kPa", c.u[idx])),
                                        ("σ'n", format!("{:.1} kPa", sn)),
                                        ("τ_mob", format!("{:.1} kPa", tm)),
                                        ("Material", c.materials[c.mat_idx[idx]].name.clone()),
                                    ] {
                                        ui.label(k);
                                        ui.label(v);
                                        ui.end_row();
                                    }
                                });
                            });
                        }
                    }
                    ui.separator();
                    ui.collapsing("Engineering summary", |ui| {
                        egui::ScrollArea::vertical()
                            .max_height(250.0)
                            .show(ui, |ui| {
                                ui.monospace(report_text_3d(&self.project, res));
                            });
                    });
                } else {
                    ui.label("Model ready — press Compute 3D (F9).");
                }
                if self.job.as_ref().is_some_and(|j| j.name == "3D analysis") {
                    ui.separator();
                    let frac = if self.progress.1 > 0 {
                        self.progress.0 as f32 / self.progress.1 as f32
                    } else {
                        0.0
                    };
                    ui.add(egui::ProgressBar::new(frac).show_percentage().text(format!(
                        "Search {}/{} · best {}",
                        self.progress.0,
                        self.progress.1,
                        if self.progress.2 < 1e5 {
                            format!("{:.4}", self.progress.2)
                        } else {
                            "—".into()
                        }
                    )));
                }
            });
    }

    fn draw_status(&mut self, ctx: &egui::Context) {
        egui::TopBottomPanel::bottom("status").show(ctx, |ui| {
            ui.horizontal(|ui| {
                if self.job.is_some() {
                    ui.spinner();
                }
                ui.label(&self.status);
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if let Some(p) = &self.project_path {
                        ui.label(p.file_name().and_then(|s| s.to_str()).unwrap_or(""));
                    }
                    ui.label(format!(
                        "{} v{}",
                        slipsurface3d::APP_NAME,
                        slipsurface3d::VERSION
                    ));
                });
            });
        });
    }

    fn draw_windows(&mut self, ctx: &egui::Context) {
        self.draw_param_window(ctx);
        self.draw_materials_window(ctx);
        self.draw_analysis_window(ctx);
        self.draw_loads_window(ctx);
        self.draw_weak_window(ctx);
        self.draw_stages_window(ctx);
        self.draw_columns_window(ctx);
        self.draw_cross_window(ctx);
        self.draw_prob_window(ctx);
        self.draw_seismic_window(ctx);
        self.draw_about_window(ctx);
    }

    fn draw_param_window(&mut self, ctx: &egui::Context) {
        let mut open = self.show_param;
        egui::Window::new("New Parametric 3D Slope")
            .open(&mut open)
            .resizable(false)
            .show(ctx, |ui| {
                egui::Grid::new("param_grid").show(ui, |ui| {
                    ui.label("Height H [m]");
                    ui.add(
                        egui::DragValue::new(&mut self.param.height)
                            .speed(0.1)
                            .range(0.1..=1000.0),
                    );
                    ui.end_row();
                    ui.label("Slope ratio H:V");
                    ui.add(
                        egui::DragValue::new(&mut self.param.ratio)
                            .speed(0.05)
                            .range(0.05..=20.0),
                    );
                    ui.end_row();
                    ui.label("Toe X [m]");
                    ui.add(egui::DragValue::new(&mut self.param.toe_x).speed(0.1));
                    ui.end_row();
                    ui.label("Left bench [m]");
                    ui.add(
                        egui::DragValue::new(&mut self.param.left_bench)
                            .speed(0.1)
                            .range(0.0..=1.0e4),
                    );
                    ui.end_row();
                    ui.label("Right bench [m]");
                    ui.add(
                        egui::DragValue::new(&mut self.param.right_bench)
                            .speed(0.1)
                            .range(0.0..=1.0e4),
                    );
                    ui.end_row();
                    ui.label("Depth below toe [m]");
                    ui.add(
                        egui::DragValue::new(&mut self.param.depth)
                            .speed(0.1)
                            .range(0.0..=1000.0),
                    );
                    ui.end_row();
                    ui.label("Width Y [m]");
                    ui.add(
                        egui::DragValue::new(&mut self.param.width_y)
                            .speed(0.1)
                            .range(0.1..=1.0e4),
                    );
                    ui.end_row();
                    ui.label("Cohesion c' [kPa]");
                    ui.add(egui::DragValue::new(&mut self.param.c).speed(0.1));
                    ui.end_row();
                    ui.label("Friction φ' [deg]");
                    ui.add(egui::DragValue::new(&mut self.param.phi).speed(0.1));
                    ui.end_row();
                    ui.label("Unit weight γ [kN/m³]");
                    ui.add(egui::DragValue::new(&mut self.param.gamma).speed(0.1));
                    ui.end_row();
                    ui.label("Water table");
                    ui.checkbox(&mut self.param.water, "");
                    ui.end_row();
                });
                ui.separator();
                if ui.button("Create Slope").clicked() {
                    self.apply_parametric();
                }
            });
        self.show_param = open;
    }

    fn draw_materials_window(&mut self, ctx: &egui::Context) {
        let mut open = self.show_materials;
        egui::Window::new("Materials & Constitutive Models")
            .open(&mut open)
            .default_width(560.0)
            .show(ctx, |ui| {
                let piezo_names: Vec<String> = self
                    .project
                    .piezo_surfaces
                    .iter()
                    .map(|(n, _)| n.clone())
                    .collect();
                let mut remove = None;
                let mut rename = None;
                for (i, m) in self.project.materials.iter_mut().enumerate() {
                    egui::CollapsingHeader::new(format!("{} ({})", m.name, m.model))
                        .id_salt(("material", i))
                        .default_open(i == 0)
                        .show(ui, |ui| {
                            egui::Grid::new(format!("mat_grid_{i}")).show(ui, |ui| {
                                ui.label("Name");
                                let key = ("material_name", i);
                                if let Some(new) = name_field(ui, key, &m.name, &mut self.name_edit)
                                {
                                    rename = Some((i, new));
                                }
                                ui.end_row();
                                ui.label("Model");
                                egui::ComboBox::from_id_salt(format!("model_combo_{i}"))
                                    .selected_text(model_label(&m.model))
                                    .show_ui(ui, |ui| {
                                        for (code, label) in model_labels() {
                                            ui.selectable_value(
                                                &mut m.model,
                                                code.to_string(),
                                                label,
                                            );
                                        }
                                    });
                                ui.end_row();
                                ui.label("γ [kN/m³]");
                                ui.add(egui::DragValue::new(&mut m.gamma).speed(0.1));
                                ui.end_row();
                                ui.label("γ_sat [kN/m³]");
                                ui.add(egui::DragValue::new(&mut m.gamma_sat).speed(0.1));
                                ui.end_row();
                                ui.label("c' [kPa]");
                                ui.add(egui::DragValue::new(&mut m.c).speed(0.1));
                                ui.end_row();
                                ui.label("φ' [deg]");
                                ui.add(egui::DragValue::new(&mut m.phi).speed(0.1));
                                ui.end_row();
                                ui.label("su [kPa]");
                                ui.add(egui::DragValue::new(&mut m.su).speed(0.1));
                                ui.end_row();
                                ui.label("B-bar");
                                ui.add(egui::DragValue::new(&mut m.bbar).speed(0.01));
                                ui.end_row();
                                ui.label("Use water");
                                ui.checkbox(&mut m.use_water, "");
                                ui.end_row();
                                ui.label("Excess load");
                                ui.checkbox(&mut m.excess_load, "");
                                ui.end_row();
                                ui.label("Color");
                                ui.text_edit_singleline(&mut m.color);
                                ui.end_row();
                            });
                            ui.collapsing("Advanced / model-specific parameters", |ui| {
                                egui::Grid::new(format!("mat_adv_{i}")).show(ui, |ui| {
                                    ui.label("Water pressure factor hu");
                                    ui.add(
                                        egui::DragValue::new(&mut m.hu)
                                            .speed(0.01)
                                            .range(0.0..=1.5),
                                    );
                                    ui.end_row();
                                    ui.label("Piezo surface");
                                    egui::ComboBox::from_id_salt(format!("piezo_{i}"))
                                        .selected_text(if m.piezo.is_empty() {
                                            "(water table)".to_string()
                                        } else {
                                            m.piezo.clone()
                                        })
                                        .show_ui(ui, |ui| {
                                            ui.selectable_value(
                                                &mut m.piezo,
                                                String::new(),
                                                "(water table)",
                                            );
                                            for name in &piezo_names {
                                                ui.selectable_value(
                                                    &mut m.piezo,
                                                    name.clone(),
                                                    name,
                                                );
                                            }
                                        });
                                    ui.end_row();
                                    match m.model.as_str() {
                                        "UDG" => {
                                            ui.label("su top / bottom");
                                            ui.horizontal(|ui| {
                                                ui.add(egui::DragValue::new(&mut m.su_top));
                                                ui.add(egui::DragValue::new(&mut m.su_bottom));
                                            });
                                            ui.end_row();
                                            ui.label("z top / bottom");
                                            ui.horizontal(|ui| {
                                                ui.add(egui::DragValue::new(&mut m.z_top));
                                                ui.add(egui::DragValue::new(&mut m.z_bottom));
                                            });
                                            ui.end_row();
                                        }
                                        "HB" => {
                                            ui.label("σci / GSI / mi / D");
                                            ui.horizontal(|ui| {
                                                ui.add(egui::DragValue::new(&mut m.sigma_ci));
                                                ui.add(egui::DragValue::new(&mut m.gsi));
                                                ui.add(egui::DragValue::new(&mut m.mi));
                                                ui.add(egui::DragValue::new(&mut m.d));
                                            });
                                            ui.end_row();
                                        }
                                        "HBD" => {
                                            ui.label("σci / mb / s / a");
                                            ui.horizontal(|ui| {
                                                ui.add(egui::DragValue::new(&mut m.sigma_ci));
                                                ui.add(
                                                    egui::DragValue::new(&mut m.hb_mb).speed(0.01),
                                                );
                                                ui.add(
                                                    egui::DragValue::new(&mut m.hb_s).speed(0.001),
                                                );
                                                ui.add(
                                                    egui::DragValue::new(&mut m.hb_a).speed(0.001),
                                                );
                                            });
                                            ui.end_row();
                                        }
                                        "BB" => {
                                            ui.label("φr / JRC / JCS / L0 / Ln");
                                            ui.horizontal(|ui| {
                                                ui.add(egui::DragValue::new(&mut m.bb_phir));
                                                ui.add(egui::DragValue::new(&mut m.bb_jrc));
                                                ui.add(egui::DragValue::new(&mut m.bb_jcs));
                                                ui.add(
                                                    egui::DragValue::new(&mut m.bb_l0).speed(0.01),
                                                );
                                                ui.add(
                                                    egui::DragValue::new(&mut m.bb_ln).speed(0.01),
                                                );
                                            });
                                            ui.end_row();
                                        }
                                        "PC" => {
                                            ui.label("a / b / c / d / pa");
                                            ui.horizontal(|ui| {
                                                ui.add(
                                                    egui::DragValue::new(&mut m.pc_a).speed(0.01),
                                                );
                                                ui.add(
                                                    egui::DragValue::new(&mut m.pc_b).speed(0.01),
                                                );
                                                ui.add(
                                                    egui::DragValue::new(&mut m.pc_c).speed(0.01),
                                                );
                                                ui.add(
                                                    egui::DragValue::new(&mut m.pc_d).speed(0.01),
                                                );
                                                ui.add(egui::DragValue::new(
                                                    &mut m.reference_pressure,
                                                ));
                                            });
                                            ui.end_row();
                                        }
                                        "PL" => {
                                            ui.label("coefficient / exponent / pref");
                                            ui.horizontal(|ui| {
                                                ui.add(
                                                    egui::DragValue::new(&mut m.coefficient)
                                                        .speed(0.01),
                                                );
                                                ui.add(
                                                    egui::DragValue::new(&mut m.exponent)
                                                        .speed(0.01),
                                                );
                                                ui.add(egui::DragValue::new(
                                                    &mut m.reference_pressure,
                                                ));
                                            });
                                            ui.end_row();
                                        }
                                        "SH" => {
                                            ui.label("s / m / OCR / OCR bottom");
                                            ui.horizontal(|ui| {
                                                ui.add(
                                                    egui::DragValue::new(&mut m.shansep_s)
                                                        .speed(0.01),
                                                );
                                                ui.add(
                                                    egui::DragValue::new(&mut m.shansep_m)
                                                        .speed(0.01),
                                                );
                                                ui.add(
                                                    egui::DragValue::new(&mut m.ocr).speed(0.01),
                                                );
                                                ui.add(
                                                    egui::DragValue::new(&mut m.ocr_bottom)
                                                        .speed(0.01),
                                                );
                                            });
                                            ui.end_row();
                                            ui.label("su min / z top / z bottom");
                                            ui.horizontal(|ui| {
                                                ui.add(egui::DragValue::new(&mut m.shansep_su_min));
                                                ui.add(egui::DragValue::new(&mut m.z_top));
                                                ui.add(egui::DragValue::new(&mut m.z_bottom));
                                            });
                                            ui.end_row();
                                        }
                                        "ANISO3D" => {
                                            ui.label("c mass / φ mass / c bed / φ bed");
                                            ui.horizontal(|ui| {
                                                ui.add(egui::DragValue::new(&mut m.c_mass));
                                                ui.add(egui::DragValue::new(&mut m.phi_mass));
                                                ui.add(egui::DragValue::new(&mut m.c_bedding));
                                                ui.add(egui::DragValue::new(&mut m.phi_bedding));
                                            });
                                            ui.end_row();
                                            ui.label("dip / dip dir / transition");
                                            ui.horizontal(|ui| {
                                                ui.add(egui::DragValue::new(&mut m.dip_deg));
                                                ui.add(egui::DragValue::new(&mut m.dip_dir_deg));
                                                ui.add(egui::DragValue::new(&mut m.transition_deg));
                                            });
                                            ui.end_row();
                                        }
                                        "SN" => {
                                            ui.label("Shear / normal table [σn, τ]");
                                            ui.end_row();
                                            let mut del = None;
                                            for (k, pt) in m.sn_table.iter_mut().enumerate() {
                                                ui.horizontal(|ui| {
                                                    ui.add(egui::DragValue::new(&mut pt[0]));
                                                    ui.add(egui::DragValue::new(&mut pt[1]));
                                                    if ui.button("x").clicked() {
                                                        del = Some(k);
                                                    }
                                                });
                                                ui.end_row();
                                            }
                                            if let Some(k) = del {
                                                if m.sn_table.len() > 2 {
                                                    m.sn_table.remove(k);
                                                }
                                            }
                                            if ui.button("Add table point").clicked() {
                                                let z = m
                                                    .sn_table
                                                    .last()
                                                    .map(|p| [p[0] + 100.0, p[1] + 50.0])
                                                    .unwrap_or([0.0, 0.0]);
                                                m.sn_table.push(z);
                                            }
                                            ui.end_row();
                                        }
                                        _ => {}
                                    }
                                });
                            });
                            if ui.button("Remove material").clicked() {
                                remove = Some(i);
                            }
                        });
                }
                if let Some((i, new)) = rename {
                    if let Err(e) = self.project.rename_material(i, &new) {
                        self.status = e;
                    }
                }
                if let Some(i) = remove {
                    if let Some(to) = self.project.remove_material(i) {
                        self.status = format!("References to the removed material now use {to}.");
                    }
                }
                ui.separator();
                if ui.button("Add material").clicked() {
                    let names = self.project.material_names();
                    let mut m = MaterialSpec3D::default();
                    m.name = unused_name("Soil", &names);
                    self.project.materials.push(m);
                }
                if ui.button("Close").clicked() {
                    self.show_materials = false;
                }
            });
        self.show_materials = open;
    }

    fn draw_analysis_window(&mut self, ctx: &egui::Context) {
        let mut open = self.show_analysis;
        egui::Window::new("Solvers, Columns & Slip Surface Settings")
            .open(&mut open)
            .default_width(520.0)
            .show(ctx, |ui| {
                ui.heading("Analysis methods");
                egui::Grid::new("methods_grid").show(ui, |ui| {
                    for (key, label) in methods_3d() {
                        let mut on = self.project.analysis.methods.contains(&key.to_string());
                        if ui.checkbox(&mut on, label).changed() {
                            if on {
                                self.project.analysis.methods.push(key.to_string());
                            } else {
                                self.project.analysis.methods.retain(|m| m != key);
                            }
                        }
                    }
                });
                ui.separator();
                ui.heading("Column grid & solver");
                egui::Grid::new("grid_settings").show(ui, |ui| {
                    ui.label("nx");
                    ui.add(egui::DragValue::new(&mut self.project.analysis.nx).range(3..=120));
                    ui.end_row();
                    ui.label("ny");
                    ui.add(egui::DragValue::new(&mut self.project.analysis.ny).range(1..=120));
                    ui.end_row();
                    ui.label("n_sub");
                    ui.add(egui::DragValue::new(&mut self.project.analysis.n_sub).range(4..=40));
                    ui.end_row();
                    ui.label("tolerance");
                    ui.add(
                        egui::DragValue::new(&mut self.project.analysis.tolerance)
                            .speed(1e-5)
                            .range(1e-7..=1.0),
                    );
                    ui.end_row();
                    ui.label("max iter");
                    ui.add(
                        egui::DragValue::new(&mut self.project.analysis.max_iter).range(1..=500),
                    );
                    ui.end_row();
                    ui.label("Worker threads (0=auto)");
                    ui.add(
                        egui::DragValue::new(&mut self.project.analysis.n_workers).range(0..=64),
                    );
                    ui.end_row();
                    ui.label("min depth [m]");
                    ui.add(egui::DragValue::new(&mut self.project.analysis.min_depth).speed(0.01));
                    ui.end_row();
                    ui.label("m_alpha,min");
                    ui.add(
                        egui::DragValue::new(&mut self.project.analysis.m_alpha_min).speed(0.01),
                    );
                    ui.end_row();
                    ui.label("check admissibility");
                    ui.checkbox(&mut self.project.analysis.check_admissibility, "");
                    ui.end_row();
                });
                ui.separator();
                ui.heading("Sliding & groundwater");
                egui::Grid::new("sliding_settings").show(ui, |ui| {
                    ui.label("Sliding mode");
                    egui::ComboBox::from_id_salt("sliding_combo")
                        .selected_text(&self.project.analysis.sliding_mode)
                        .show_ui(ui, |ui| {
                            for v in ["auto", "right_to_left", "left_to_right", "custom"] {
                                ui.selectable_value(
                                    &mut self.project.analysis.sliding_mode,
                                    v.to_string(),
                                    v,
                                );
                            }
                        });
                    ui.end_row();
                    ui.label("Azimuth [deg]");
                    ui.add(egui::DragValue::new(&mut self.project.analysis.azimuth_deg).speed(0.5));
                    ui.end_row();
                    ui.label("Pore mode");
                    egui::ComboBox::from_id_salt("pore_combo")
                        .selected_text(&self.project.analysis.pore_mode)
                        .show_ui(ui, |ui| {
                            for v in ["water_table", "ru", "seepage", "grid", "none"] {
                                ui.selectable_value(
                                    &mut self.project.analysis.pore_mode,
                                    v.to_string(),
                                    v,
                                );
                            }
                        });
                    ui.end_row();
                    ui.label("γ_w [kN/m³]");
                    ui.add(egui::DragValue::new(&mut self.project.analysis.gamma_w).speed(0.01));
                    ui.end_row();
                    ui.label("ru");
                    ui.add(
                        egui::DragValue::new(&mut self.project.analysis.ru)
                            .speed(0.01)
                            .range(0.0..=1.0),
                    );
                    ui.end_row();
                    ui.label("kh");
                    ui.add(egui::DragValue::new(&mut self.project.analysis.kh).speed(0.01));
                    ui.end_row();
                    ui.label("kv");
                    ui.add(
                        egui::DragValue::new(&mut self.project.analysis.kv)
                            .speed(0.01)
                            .range(-0.99..=0.99),
                    );
                    ui.end_row();
                    ui.label("both kv signs");
                    ui.checkbox(&mut self.project.analysis.both_kv_signs, "");
                    ui.end_row();
                    ui.label("GLE interslice");
                    egui::ComboBox::from_id_salt("interslice_combo")
                        .selected_text(&self.project.analysis.gle_interslice)
                        .show_ui(ui, |ui| {
                            for v in ["constant", "half-sine", "clipped-sine", "trapezoidal"] {
                                ui.selectable_value(
                                    &mut self.project.analysis.gle_interslice,
                                    v.to_string(),
                                    v,
                                );
                            }
                        });
                    ui.end_row();
                });
                ui.separator();
                ui.heading("Slip surface search");
                egui::Grid::new("surface_settings").show(ui, |ui| {
                    ui.label("Mode");
                    egui::ComboBox::from_id_salt("surface_mode")
                        .selected_text(&self.project.surface_config.mode)
                        .show_ui(ui, |ui| {
                            for v in ["search", "user"] {
                                ui.selectable_value(
                                    &mut self.project.surface_config.mode,
                                    v.to_string(),
                                    v,
                                );
                            }
                        });
                    ui.end_row();
                    ui.label("Surface kind");
                    egui::ComboBox::from_id_salt("surface_kind")
                        .selected_text(&self.project.surface_config.surface_kind)
                        .show_ui(ui, |ui| {
                            for v in ["sphere", "ellipsoid", "spline_patch", "wedge"] {
                                ui.selectable_value(
                                    &mut self.project.surface_config.surface_kind,
                                    v.to_string(),
                                    v,
                                );
                            }
                        });
                    ui.end_row();
                    ui.label("Effort");
                    egui::ComboBox::from_id_salt("effort")
                        .selected_text(&self.project.surface_config.effort)
                        .show_ui(ui, |ui| {
                            for (k, _) in EFFORT_PRESETS {
                                ui.selectable_value(
                                    &mut self.project.surface_config.effort,
                                    k.to_string(),
                                    *k,
                                );
                            }
                        });
                    ui.end_row();
                    ui.label("Primary method");
                    egui::ComboBox::from_id_salt("primary_method")
                        .selected_text(crate::short_method(
                            &self.project.surface_config.primary_method,
                        ))
                        .show_ui(ui, |ui| {
                            for (k, label) in methods_3d() {
                                ui.selectable_value(
                                    &mut self.project.surface_config.primary_method,
                                    k.to_string(),
                                    label,
                                );
                            }
                        });
                    ui.end_row();
                    ui.label("Algorithm");
                    egui::ComboBox::from_id_salt("algorithm")
                        .selected_text(&self.project.surface_config.algorithm)
                        .show_ui(ui, |ui| {
                            for v in ["cuckoo", "pso"] {
                                ui.selectable_value(
                                    &mut self.project.surface_config.algorithm,
                                    v.to_string(),
                                    v,
                                );
                            }
                        });
                    ui.end_row();
                    ui.label("Optimize azimuth");
                    ui.checkbox(&mut self.project.surface_config.optimize_azimuth, "");
                    ui.end_row();
                    ui.label("SAO refinement");
                    ui.checkbox(&mut self.project.surface_config.sao_enabled, "");
                    ui.end_row();
                    ui.label("Seed");
                    ui.add(egui::DragValue::new(&mut self.project.surface_config.seed));
                    ui.end_row();
                    ui.label("Local minima");
                    ui.add(
                        egui::DragValue::new(&mut self.project.surface_config.n_local_minima)
                            .range(1..=12),
                    );
                    ui.end_row();
                });
                ui.horizontal(|ui| {
                    let mut limits_on = self.project.surface_config.search_limits.is_some();
                    if ui.checkbox(&mut limits_on, "Search limits").changed() {
                        self.project.surface_config.search_limits = if limits_on {
                            Some([
                                self.project.x_min,
                                self.project.x_max,
                                self.project.y_min,
                                self.project.y_max,
                            ])
                        } else {
                            None
                        };
                    }
                    if let Some(l) = self.project.surface_config.search_limits.as_mut() {
                        for v in l.iter_mut() {
                            ui.add(egui::DragValue::new(v).speed(0.5));
                        }
                    }
                });
                if ui.button("Close").clicked() {
                    self.show_analysis = false;
                }
            });
        self.show_analysis = open;
    }

    fn draw_loads_window(&mut self, ctx: &egui::Context) {
        let mut open = self.show_loads;
        egui::Window::new("Loads, Bolts & Tension Crack")
            .open(&mut open)
            .default_width(560.0)
            .show(ctx, |ui| {
                ui.heading("Patch loads");
                let mut remove = None;
                for (i, p) in self.project.patch_loads.iter_mut().enumerate() {
                    egui::CollapsingHeader::new(&p.name)
                        .id_salt(("patch", i))
                        .show(ui, |ui| {
                            egui::Grid::new(format!("patch_{i}")).show(ui, |ui| {
                                ui.label("x1");
                                ui.add(egui::DragValue::new(&mut p.x1));
                                ui.end_row();
                                ui.label("x2");
                                ui.add(egui::DragValue::new(&mut p.x2));
                                ui.end_row();
                                ui.label("y1");
                                ui.add(egui::DragValue::new(&mut p.y1));
                                ui.end_row();
                                ui.label("y2");
                                ui.add(egui::DragValue::new(&mut p.y2));
                                ui.end_row();
                                ui.label("q1 [kPa]");
                                ui.add(egui::DragValue::new(&mut p.q1));
                                ui.end_row();
                                let mut q2 = p.q2.unwrap_or(p.q1);
                                ui.label("q2 [kPa]");
                                if ui.add(egui::DragValue::new(&mut q2)).changed() {
                                    p.q2 = Some(q2);
                                }
                                ui.end_row();
                                ui.label("azimuth");
                                ui.add(egui::DragValue::new(&mut p.azimuth_deg));
                                ui.end_row();
                                ui.label("plunge");
                                ui.add(egui::DragValue::new(&mut p.plunge_deg));
                                ui.end_row();
                                ui.label("from stage");
                                ui.add(egui::DragValue::new(&mut p.from_stage));
                                ui.end_row();
                            });
                            if ui.button("Remove").clicked() {
                                remove = Some(i);
                            }
                        });
                }
                if let Some(i) = remove {
                    self.project.patch_loads.remove(i);
                }
                if ui.button("Add patch load").clicked() {
                    self.project.patch_loads.push(self.new_patch.clone());
                }
                ui.separator();
                ui.heading("Point loads");
                let mut remove_pt = None;
                for (i, p) in self.project.point_loads.iter_mut().enumerate() {
                    ui.horizontal(|ui| {
                        ui.label(&p.name);
                        ui.add(egui::DragValue::new(&mut p.magnitude_kn).prefix("Q="));
                        if ui.button("Remove").clicked() {
                            remove_pt = Some(i);
                        }
                    });
                }
                if let Some(i) = remove_pt {
                    self.project.point_loads.remove(i);
                }
                if ui.button("Add point load").clicked() {
                    self.project.point_loads.push(PointLoad3D {
                        x: 0.5 * (self.project.x_min + self.project.x_max),
                        y: 0.5 * (self.project.y_min + self.project.y_max),
                        z: 0.0,
                        magnitude_kn: 100.0,
                        azimuth_deg: 180.0,
                        plunge_deg: 90.0,
                        name: "Point Load".into(),
                        from_stage: 0,
                    });
                }
                ui.separator();
                ui.heading("Support types");
                let mut remove_st = None;
                let mut rename_st = None;
                for (i, st) in self.project.support_types.iter_mut().enumerate() {
                    let header = egui::CollapsingHeader::new(format!("{} ({})", st.name, st.kind))
                        .id_salt(("support", i));
                    header.show(ui, |ui| {
                        egui::Grid::new(format!("support_{i}")).show(ui, |ui| {
                            ui.label("Name");
                            let key = ("support_name", i);
                            if let Some(new) = name_field(ui, key, &st.name, &mut self.name_edit) {
                                rename_st = Some((i, new));
                            }
                            ui.end_row();
                            ui.label("Kind");
                            egui::ComboBox::from_id_salt(format!("kind_{i}"))
                                .selected_text(&st.kind)
                                .show_ui(ui, |ui| {
                                    for v in [
                                        "end_anchored",
                                        "grouted_tieback",
                                        "soil_nail",
                                        "micropile",
                                        "geotextile",
                                    ] {
                                        ui.selectable_value(&mut st.kind, v.to_string(), v);
                                    }
                                });
                            ui.end_row();
                            ui.label("Tensile [kN]");
                            ui.add(egui::DragValue::new(&mut st.tensile_kn));
                            ui.end_row();
                            ui.label("Plate [kN]");
                            ui.add(egui::DragValue::new(&mut st.plate_kn));
                            ui.end_row();
                            ui.label("Bond [kN/m]");
                            ui.add(egui::DragValue::new(&mut st.bond_strength_kn_m));
                            ui.end_row();
                            ui.label("Bond length [m]");
                            ui.add(egui::DragValue::new(&mut st.bond_length_m));
                            ui.end_row();
                            ui.label("Pile shear [kN]");
                            ui.add(egui::DragValue::new(&mut st.pile_shear_kn));
                            ui.end_row();
                            ui.label("Application");
                            egui::ComboBox::from_id_salt(format!("app_{i}"))
                                .selected_text(&st.application)
                                .show_ui(ui, |ui| {
                                    for v in ["active", "passive"] {
                                        ui.selectable_value(&mut st.application, v.to_string(), v);
                                    }
                                });
                            ui.end_row();
                        });
                        if ui.button("Remove").clicked() {
                            remove_st = Some(i);
                        }
                    });
                }
                if let Some((i, new)) = rename_st {
                    let old = self.project.support_types[i].name.clone();
                    match self.project.rename_support_type(i, &new) {
                        Ok(()) if self.bolt_pattern.support_type_name == old => {
                            self.bolt_pattern.support_type_name = new;
                        }
                        Ok(()) => {}
                        Err(e) => self.status = e,
                    }
                }
                if let Some(i) = remove_st {
                    let name = self.project.support_types[i].name.clone();
                    self.project.support_types.remove(i);
                    self.project.bolts.retain(|b| b.kind != name);
                }
                if ui.button("Add support type").clicked() {
                    let mut st = SupportType3D::default();
                    let names: Vec<String> = self
                        .project
                        .support_types
                        .iter()
                        .map(|s| s.name.clone())
                        .collect();
                    st.name = unused_name("Support", &names);
                    self.project.support_types.push(st);
                }
                ui.separator();
                ui.heading("Reinforcement bolts");
                let support_names: Vec<String> = self
                    .project
                    .support_types
                    .iter()
                    .map(|s| s.name.clone())
                    .collect();
                let mut remove_bolt = None;
                for (i, b) in self.project.bolts.iter_mut().enumerate() {
                    egui::CollapsingHeader::new(
                        b.label
                            .clone()
                            .unwrap_or_else(|| format!("Bolt #{}", i + 1)),
                    )
                    .id_salt(("bolt", i))
                    .show(ui, |ui| {
                        egui::Grid::new(format!("bolt_{i}")).show(ui, |ui| {
                            ui.label("Label");
                            let mut label = b.label.clone().unwrap_or_default();
                            if ui.text_edit_singleline(&mut label).changed() {
                                b.label = Some(label);
                            }
                            ui.end_row();
                            ui.label("Support type");
                            egui::ComboBox::from_id_salt(format!("bolt_type_{i}"))
                                .selected_text(&b.kind)
                                .show_ui(ui, |ui| {
                                    for name in &support_names {
                                        ui.selectable_value(&mut b.kind, name.clone(), name);
                                    }
                                });
                            ui.end_row();
                            ui.label("Head x / y / z");
                            ui.horizontal(|ui| {
                                ui.add(egui::DragValue::new(&mut b.head[0]));
                                ui.add(egui::DragValue::new(&mut b.head[1]));
                                ui.add(egui::DragValue::new(&mut b.head[2]));
                            });
                            ui.end_row();
                            ui.label("Tip x / y / z");
                            ui.horizontal(|ui| {
                                ui.add(egui::DragValue::new(&mut b.tip[0]));
                                ui.add(egui::DragValue::new(&mut b.tip[1]));
                                ui.add(egui::DragValue::new(&mut b.tip[2]));
                            });
                            ui.end_row();
                            ui.label("from stage");
                            ui.add(egui::DragValue::new(&mut b.from_stage));
                            ui.end_row();
                        });
                        if ui.button("Remove bolt").clicked() {
                            remove_bolt = Some(i);
                        }
                    });
                }
                if let Some(i) = remove_bolt {
                    self.project.bolts.remove(i);
                }
                ui.horizontal(|ui| {
                    if ui.button("Add bolt").clicked() {
                        let kind = support_names.first().cloned().unwrap_or_default();
                        let x = 0.5 * (self.project.x_min + self.project.x_max);
                        let y = 0.5 * (self.project.y_min + self.project.y_max);
                        let z = self
                            .project
                            .ground
                            .as_ref()
                            .map(|g| g.z_at(x, y))
                            .unwrap_or(0.0);
                        self.project
                            .bolts
                            .push(slipsurface3d::project_model::BoltSpec {
                                head: [x, y, z],
                                tip: [x + 8.0, y, z - 6.0],
                                kind,
                                label: Some(format!("Bolt {}", self.project.bolts.len() + 1)),
                                from_stage: 0,
                            });
                    }
                    if ui.button("Clear all bolts").clicked() {
                        self.project.bolts.clear();
                    }
                });
                ui.collapsing("Automatic bolt pattern", |ui| {
                    egui::Grid::new("bolt_pattern").show(ui, |ui| {
                        ui.label("X range");
                        ui.horizontal(|ui| {
                            ui.add(egui::DragValue::new(&mut self.bolt_pattern.x_min));
                            ui.add(egui::DragValue::new(&mut self.bolt_pattern.x_max));
                        });
                        ui.end_row();
                        ui.label("Y range");
                        ui.horizontal(|ui| {
                            ui.add(egui::DragValue::new(&mut self.bolt_pattern.y_min));
                            ui.add(egui::DragValue::new(&mut self.bolt_pattern.y_max));
                        });
                        ui.end_row();
                        ui.label("Spacing x / y");
                        ui.horizontal(|ui| {
                            for spacing in [
                                &mut self.bolt_pattern.spacing_x,
                                &mut self.bolt_pattern.spacing_y,
                            ] {
                                ui.add(egui::DragValue::new(spacing).range(0.1..=1.0e4));
                            }
                        });
                        ui.end_row();
                        ui.label("Length / plunge / trend");
                        ui.horizontal(|ui| {
                            ui.add(
                                egui::DragValue::new(&mut self.bolt_pattern.length_m)
                                    .range(0.1..=1000.0),
                            );
                            ui.add(egui::DragValue::new(&mut self.bolt_pattern.plunge_deg));
                            ui.add(egui::DragValue::new(
                                &mut self.bolt_pattern.trend_azimuth_deg,
                            ));
                        });
                        ui.end_row();
                        ui.label("Support type");
                        egui::ComboBox::from_id_salt("pattern_support")
                            .selected_text(&self.bolt_pattern.support_type_name)
                            .show_ui(ui, |ui| {
                                for name in &support_names {
                                    ui.selectable_value(
                                        &mut self.bolt_pattern.support_type_name,
                                        name.clone(),
                                        name,
                                    );
                                }
                            });
                        ui.end_row();
                        ui.label("Label prefix");
                        ui.text_edit_singleline(&mut self.bolt_pattern.label_prefix);
                        ui.end_row();
                        ui.label("Stagger rows");
                        ui.checkbox(&mut self.bolt_pattern.stagger_rows, "");
                        ui.end_row();
                    });
                    if ui.button("Generate bolt pattern").clicked() {
                        let st_name = self.bolt_pattern.support_type_name.clone();
                        let ground = self.project.ground.clone();
                        let gz =
                            |x: f64, y: f64| ground.as_ref().map(|g| g.z_at(x, y)).unwrap_or(0.0);
                        let generated = generate_bolt_pattern_3d(&gz, &self.bolt_pattern)
                            .unwrap_or_else(|e| {
                                self.status = e;
                                Vec::new()
                            });
                        let n = generated.len();
                        if n > 0 && !self.project.support_types.iter().any(|s| s.name == st_name) {
                            let mut st = SupportType3D::default();
                            st.name = st_name.clone();
                            self.project.support_types.push(st);
                        }
                        for b in generated {
                            self.project
                                .bolts
                                .push(slipsurface3d::project_model::BoltSpec {
                                    head: b.head_xyz,
                                    tip: b.tip_xyz,
                                    kind: b.support_type.name.clone(),
                                    label: Some(b.label),
                                    from_stage: 0,
                                });
                        }
                        if n > 0 {
                            self.status = format!("Generated {n} pattern bolts.");
                        }
                    }
                });
                ui.separator();
                ui.heading("Geotextile / geogrid sheets");
                let mut remove_geo = None;
                for (i, g) in self.project.geotextiles.iter_mut().enumerate() {
                    egui::CollapsingHeader::new(&g.name)
                        .id_salt(("sheet", i))
                        .show(ui, |ui| {
                            egui::Grid::new(format!("geo_{i}")).show(ui, |ui| {
                                ui.label("Name");
                                ui.text_edit_singleline(&mut g.name);
                                ui.end_row();
                                ui.label("x1 / x2");
                                ui.horizontal(|ui| {
                                    ui.add(egui::DragValue::new(&mut g.x1));
                                    ui.add(egui::DragValue::new(&mut g.x2));
                                });
                                ui.end_row();
                                ui.label("y1 / y2");
                                ui.horizontal(|ui| {
                                    ui.add(egui::DragValue::new(&mut g.y1));
                                    ui.add(egui::DragValue::new(&mut g.y2));
                                });
                                ui.end_row();
                                ui.label("z centre / dip / dip dir");
                                ui.horizontal(|ui| {
                                    ui.add(egui::DragValue::new(&mut g.z));
                                    ui.add(egui::DragValue::new(&mut g.dip_deg));
                                    ui.add(egui::DragValue::new(&mut g.dip_dir_deg));
                                });
                                ui.end_row();
                                ui.label("Tensile [kN/m] / pullout [kPa]");
                                ui.horizontal(|ui| {
                                    ui.add(egui::DragValue::new(&mut g.tensile_kn_m));
                                    ui.add(egui::DragValue::new(&mut g.pullout_kpa));
                                });
                                ui.end_row();
                                ui.label("Anchorage [kN/m]");
                                ui.add(egui::DragValue::new(&mut g.anchorage_kn_m));
                                ui.end_row();
                                ui.label("Tension azimuth / strip spacing");
                                ui.horizontal(|ui| {
                                    ui.add(egui::DragValue::new(&mut g.azimuth_deg));
                                    ui.add(
                                        egui::DragValue::new(&mut g.strip_spacing)
                                            .range(0.05..=1.0e4),
                                    );
                                });
                                ui.end_row();
                                ui.label("Application");
                                egui::ComboBox::from_id_salt(format!("geo_app_{i}"))
                                    .selected_text(&g.application)
                                    .show_ui(ui, |ui| {
                                        for v in ["active", "passive"] {
                                            ui.selectable_value(
                                                &mut g.application,
                                                v.to_string(),
                                                v,
                                            );
                                        }
                                    });
                                ui.end_row();
                                ui.label("from stage");
                                ui.add(egui::DragValue::new(&mut g.from_stage));
                                ui.end_row();
                            });
                            if ui.button("Remove sheet").clicked() {
                                remove_geo = Some(i);
                            }
                        });
                }
                if let Some(i) = remove_geo {
                    self.project.geotextiles.remove(i);
                }
                if ui.button("Add geotextile sheet").clicked() {
                    let mut g = self.new_geotextile.clone();
                    g.name = format!("Geotextile {}", self.project.geotextiles.len() + 1);
                    self.project.geotextiles.push(g);
                }
                ui.separator();
                ui.heading("Pile rows");
                let mut remove_pile = None;
                for (i, p) in self.project.pile_rows.iter_mut().enumerate() {
                    egui::CollapsingHeader::new(&p.name)
                        .id_salt(("pile_row", i))
                        .show(ui, |ui| {
                            egui::Grid::new(format!("pile_{i}")).show(ui, |ui| {
                                ui.label("Name");
                                ui.text_edit_singleline(&mut p.name);
                                ui.end_row();
                                ui.label("Start x / y");
                                ui.horizontal(|ui| {
                                    ui.add(egui::DragValue::new(&mut p.x1));
                                    ui.add(egui::DragValue::new(&mut p.y1));
                                });
                                ui.end_row();
                                ui.label("End x / y");
                                ui.horizontal(|ui| {
                                    ui.add(egui::DragValue::new(&mut p.x2));
                                    ui.add(egui::DragValue::new(&mut p.y2));
                                });
                                ui.end_row();
                                ui.label("Spacing / length");
                                ui.horizontal(|ui| {
                                    ui.add(egui::DragValue::new(&mut p.spacing).range(0.1..=1.0e4));
                                    ui.add(egui::DragValue::new(&mut p.length_m));
                                });
                                ui.end_row();
                                ui.label("Shear capacity [kN]");
                                ui.add(egui::DragValue::new(&mut p.shear_kn));
                                ui.end_row();
                                ui.label("Application");
                                egui::ComboBox::from_id_salt(format!("pile_app_{i}"))
                                    .selected_text(&p.application)
                                    .show_ui(ui, |ui| {
                                        for v in ["active", "passive"] {
                                            ui.selectable_value(
                                                &mut p.application,
                                                v.to_string(),
                                                v,
                                            );
                                        }
                                    });
                                ui.end_row();
                                ui.label("from stage");
                                ui.add(egui::DragValue::new(&mut p.from_stage));
                                ui.end_row();
                            });
                            if ui.button("Remove pile row").clicked() {
                                remove_pile = Some(i);
                            }
                        });
                }
                if let Some(i) = remove_pile {
                    self.project.pile_rows.remove(i);
                }
                if ui.button("Add pile row").clicked() {
                    let mut p = self.new_pile.clone();
                    p.name = format!("Pile Row {}", self.project.pile_rows.len() + 1);
                    self.project.pile_rows.push(p);
                }
                ui.separator();
                ui.heading("Tension crack");
                let mut has_crack = self.project.tension_crack.is_some();
                if ui
                    .checkbox(&mut has_crack, "Enable tension crack")
                    .changed()
                {
                    self.project.tension_crack = if has_crack {
                        Some(slipsurface3d::loads::TensionCrack3D::default())
                    } else {
                        None
                    };
                }
                if let Some(tc) = self.project.tension_crack.as_mut() {
                    egui::Grid::new("crack").show(ui, |ui| {
                        ui.label("Depth [m]");
                        ui.add(egui::DragValue::new(&mut tc.depth_m).speed(0.1));
                        ui.end_row();
                        ui.label("Water fraction");
                        ui.add(
                            egui::DragValue::new(&mut tc.water_fill_fraction)
                                .speed(0.01)
                                .range(0.0..=1.0),
                        );
                        ui.end_row();
                    });
                }
                ui.separator();
                if ui.button("Close").clicked() {
                    self.show_loads = false;
                }
            });
        self.show_loads = open;
    }

    fn draw_weak_window(&mut self, ctx: &egui::Context) {
        let mut open = self.show_weak;
        egui::Window::new("Weak Layers & Piezometric Surfaces")
            .open(&mut open)
            .default_width(480.0)
            .show(ctx, |ui| {
                ui.heading("Weak layers");
                let mut remove = None;
                for (i, wl) in self.project.weak_layers.iter().enumerate() {
                    ui.horizontal(|ui| {
                        ui.label(format!(
                            "{} → {} (thickness {} m)",
                            wl.name, wl.material, wl.thickness
                        ));
                        if ui.button("Remove").clicked() {
                            remove = Some(i);
                        }
                    });
                }
                if let Some(i) = remove {
                    self.project.weak_layers.remove(i);
                }
                ui.separator();
                if !self.project.material_names().contains(&self.weak_material) {
                    self.weak_material = self
                        .project
                        .materials
                        .first()
                        .map(|m| m.name.clone())
                        .unwrap_or_default();
                }
                egui::Grid::new("weak_form").show(ui, |ui| {
                    ui.label("Name");
                    ui.text_edit_singleline(&mut self.weak_name);
                    ui.end_row();
                    ui.label("Material");
                    egui::ComboBox::from_id_salt("weak_mat")
                        .selected_text(&self.weak_material)
                        .show_ui(ui, |ui| {
                            for m in &self.project.materials {
                                ui.selectable_value(
                                    &mut self.weak_material,
                                    m.name.clone(),
                                    &m.name,
                                );
                            }
                        });
                    ui.end_row();
                    ui.label("Elevation z0 [m]");
                    ui.add(egui::DragValue::new(&mut self.weak_z0).speed(0.1));
                    ui.end_row();
                    ui.label("Dip [deg]");
                    ui.add(egui::DragValue::new(&mut self.weak_dip).speed(0.5));
                    ui.end_row();
                    ui.label("Dip direction [deg]");
                    ui.add(egui::DragValue::new(&mut self.weak_dip_dir).speed(1.0));
                    ui.end_row();
                    ui.label("Thickness [m]");
                    ui.add(egui::DragValue::new(&mut self.weak_thickness).speed(0.05));
                    ui.end_row();
                });
                if ui.button("Add weak layer").clicked() {
                    let h = HorizonSurface::from_plane(
                        (self.project.x_min, self.project.x_max),
                        (self.project.y_min, self.project.y_max),
                        self.weak_z0,
                        self.weak_dip,
                        self.weak_dip_dir,
                        self.weak_name.clone(),
                    );
                    self.project.weak_layers.push(WeakLayer3D {
                        name: self.weak_name.clone(),
                        material: self.weak_material.clone(),
                        horizon: h,
                        thickness: self.weak_thickness,
                    });
                    self.weak_name = format!("Weak Layer {}", self.project.weak_layers.len() + 1);
                }
                ui.separator();
                ui.heading("Piezometric surfaces");
                let mut remove_piezo = None;
                for (i, (name, h)) in self.project.piezo_surfaces.iter().enumerate() {
                    ui.horizontal(|ui| {
                        ui.label(format!("{} ({})", name, h.name()));
                        if ui.button("Remove").clicked() {
                            remove_piezo = Some(i);
                        }
                    });
                }
                if let Some(i) = remove_piezo {
                    self.project.piezo_surfaces.remove(i);
                }
                egui::Grid::new("piezo_form").show(ui, |ui| {
                    ui.label("Name");
                    ui.text_edit_singleline(&mut self.piezo_name);
                    ui.end_row();
                    ui.label("Elevation z0 [m]");
                    ui.add(egui::DragValue::new(&mut self.piezo_z0).speed(0.1));
                    ui.end_row();
                    ui.label("Dip [deg]");
                    ui.add(egui::DragValue::new(&mut self.piezo_dip).speed(0.5));
                    ui.end_row();
                    ui.label("Dip direction [deg]");
                    ui.add(egui::DragValue::new(&mut self.piezo_dip_dir).speed(1.0));
                    ui.end_row();
                });
                if ui.button("Add piezometric surface").clicked() {
                    if !self.piezo_name.trim().is_empty()
                        && !self
                            .project
                            .piezo_surfaces
                            .iter()
                            .any(|(n, _)| n == &self.piezo_name)
                    {
                        let h = HorizonSurface::from_plane(
                            (self.project.x_min, self.project.x_max),
                            (self.project.y_min, self.project.y_max),
                            self.piezo_z0,
                            self.piezo_dip,
                            self.piezo_dip_dir,
                            self.piezo_name.clone(),
                        );
                        self.project
                            .piezo_surfaces
                            .push((self.piezo_name.clone(), h));
                        self.piezo_name =
                            format!("Piezometric {}", self.project.piezo_surfaces.len() + 1);
                    }
                }
                ui.separator();
                ui.heading("Pore-pressure grid");
                ui.label(format!(
                    "{} (x, y, z, u) samples",
                    self.project.pore_grid.len()
                ));
                if ui.button("Import pore-pressure CSV…").clicked() {
                    if let Some(path) = rfd::FileDialog::new()
                        .add_filter("CSV", &["csv", "txt"])
                        .pick_file()
                    {
                        match slipsurface3d::porewater::read_pore_pressure_csv(&path) {
                            Ok(rows) => {
                                self.project.pore_grid = rows;
                                self.status =
                                    format!("Imported pore-pressure grid from {}", path.display());
                            }
                            Err(e) => self.status = e,
                        }
                    }
                }
                if ui.button("Close").clicked() {
                    self.show_weak = false;
                }
            });
        self.show_weak = open;
    }

    fn draw_stages_window(&mut self, ctx: &egui::Context) {
        let mut open = self.show_stages;
        egui::Window::new("Construction Stages")
            .open(&mut open)
            .default_width(560.0)
            .show(ctx, |ui| {
                let mut remove = None;
                for (i, st) in self.project.stages.iter_mut().enumerate() {
                    let header = egui::CollapsingHeader::new(format!("{} ({})", st.name, st.kind))
                        .id_salt(("stage", i));
                    header.show(ui, |ui| {
                        egui::Grid::new(format!("stage_{i}")).show(ui, |ui| {
                            ui.label("Name");
                            ui.text_edit_singleline(&mut st.name);
                            ui.end_row();
                            ui.label("Kind");
                            egui::ComboBox::from_id_salt(format!("stage_kind_{i}"))
                                .selected_text(&st.kind)
                                .show_ui(ui, |ui| {
                                    for v in ["excavation", "fill"] {
                                        ui.selectable_value(&mut st.kind, v.to_string(), v);
                                    }
                                });
                            ui.end_row();
                            ui.label("x1");
                            ui.add(egui::DragValue::new(&mut st.x1));
                            ui.end_row();
                            ui.label("x2");
                            ui.add(egui::DragValue::new(&mut st.x2));
                            ui.end_row();
                            ui.label("y1");
                            ui.add(egui::DragValue::new(&mut st.y1));
                            ui.end_row();
                            ui.label("y2");
                            ui.add(egui::DragValue::new(&mut st.y2));
                            ui.end_row();
                            ui.label("Level [m]");
                            ui.add(egui::DragValue::new(&mut st.level));
                            ui.end_row();
                            ui.label("Batter H:V");
                            ui.add(egui::DragValue::new(&mut st.batter));
                            ui.end_row();
                            ui.label("Fill material");
                            ui.text_edit_singleline(&mut st.fill_material);
                            ui.end_row();
                        });
                        if ui.button("Remove").clicked() {
                            remove = Some(i);
                        }
                    });
                }
                if let Some(i) = remove {
                    self.project.stages.remove(i);
                }
                if ui.button("Add stage").clicked() {
                    let mut s = self.new_stage.clone();
                    s.name = format!("Stage {}", self.project.stages.len() + 1);
                    self.project.stages.push(s);
                }
                ui.separator();
                if ui
                    .add_enabled(
                        self.job.is_none() && !self.project.stages.is_empty(),
                        egui::Button::new("Run staged analysis"),
                    )
                    .clicked()
                {
                    self.start_staged();
                }
                if !self.stage_results.is_empty() {
                    egui::Grid::new("stage_results")
                        .striped(true)
                        .show(ui, |ui| {
                            ui.label(RichText::new("Stage").strong());
                            ui.label(RichText::new("FoS").strong());
                            ui.label(RichText::new("Status").strong());
                            ui.end_row();
                            for s in &self.stage_results {
                                ui.label(&s.name);
                                ui.label(if s.fos().is_finite() {
                                    format!("{:.4}", s.fos())
                                } else {
                                    "—".into()
                                });
                                ui.label(if s.error.is_empty() {
                                    "OK"
                                } else {
                                    s.error.as_str()
                                });
                                ui.end_row();
                            }
                        });
                }
                if ui.button("Close").clicked() {
                    self.show_stages = false;
                }
            });
        self.show_stages = open;
    }

    fn draw_columns_window(&mut self, ctx: &egui::Context) {
        let mut open = self.show_columns;
        egui::Window::new("3D Column Table")
            .open(&mut open)
            .default_width(700.0)
            .default_height(500.0)
            .show(ctx, |ui| {
                let Some(res) = &self.results else {
                    ui.label("Compute 3D analysis first (F9).");
                    return;
                };
                let cols = &res.columns;
                let mres = res
                    .result_for(&self.selected_method)
                    .unwrap_or_else(|| res.primary_result());
                ui.label(format!("{} active columns", cols.n()));
                egui::ScrollArea::both().show(ui, |ui| {
                    egui::Grid::new("columns_table")
                        .striped(true)
                        .show(ui, |ui| {
                            for h in ["#", "x", "y", "z_base", "h", "W", "u", "σ'n", "τ_mob"] {
                                ui.label(RichText::new(h).strong());
                            }
                            ui.end_row();
                            for i in 0..cols.n().min(800) {
                                ui.label(format!("{i}"));
                                ui.label(format!("{:.2}", cols.x[i]));
                                ui.label(format!("{:.2}", cols.y[i]));
                                ui.label(format!("{:.2}", cols.z_base[i]));
                                ui.label(format!("{:.2}", cols.h[i]));
                                ui.label(format!("{:.1}", cols.w[i]));
                                ui.label(format!("{:.1}", cols.u[i]));
                                let sn =
                                    mres.sigma_n_eff.as_ref().map(|v| v[i]).unwrap_or(f64::NAN);
                                let tm = mres.tau_mob.as_ref().map(|v| v[i]).unwrap_or(f64::NAN);
                                ui.label(format!("{sn:.1}"));
                                ui.label(format!("{tm:.1}"));
                                ui.end_row();
                            }
                        });
                });
                if ui.button("Close").clicked() {
                    self.show_columns = false;
                }
            });
        self.show_columns = open;
    }

    fn draw_cross_window(&mut self, ctx: &egui::Context) {
        let mut open = self.show_cross;
        egui::Window::new("2D Cross-Section & F3D / F2D Comparison")
            .open(&mut open)
            .default_width(520.0)
            .show(ctx, |ui| {
                let idle = self.job.is_none();
                if ui
                    .add_enabled(idle, egui::Button::new("Compute 2D cross-section"))
                    .clicked()
                {
                    self.start_cross_section();
                }
                if let Some(r) = &self.cross_result {
                    ui.label(format!("Section y = {:.2} m", r.y0));
                    egui::Grid::new("cross_table").striped(true).show(ui, |ui| {
                        for h in ["Method", "F3D", "F2D", "F3D/F2D"] {
                            ui.label(RichText::new(h).strong());
                        }
                        ui.end_row();
                        for ((k, f3), (_, f2)) in r.fos_3d_by_method.iter().zip(&r.fos_2d_by_method)
                        {
                            ui.label(crate::short_method(k));
                            ui.label(format!("{f3:.4}"));
                            ui.label(format!("{f2:.4}"));
                            let ratio = r
                                .end_effect_ratios
                                .iter()
                                .find(|(kk, _)| kk == k)
                                .map(|(_, v)| *v)
                                .unwrap_or(f64::NAN);
                            ui.label(format!("{ratio:.3}"));
                            ui.end_row();
                        }
                    });
                    if ui.button("Export 2D .slp.json").clicked() {
                        if let Some(path) = rfd::FileDialog::new()
                            .add_filter("2D Project", &["json"])
                            .set_file_name("section_2d.slp.json")
                            .save_file()
                        {
                            match export_2d_slp_json(&path, &self.project, Some(r.y0)) {
                                Ok(()) => {
                                    self.status =
                                        format!("Exported 2D section to {}", path.display())
                                }
                                Err(e) => self.status = format!("2D export failed: {e}"),
                            }
                        }
                    }
                }
                if ui.button("Close").clicked() {
                    self.show_cross = false;
                }
            });
        self.show_cross = open;
    }

    fn draw_prob_window(&mut self, ctx: &egui::Context) {
        let mut open = self.show_prob;
        egui::Window::new("Probabilistic Reliability & Tornado Sensitivity")
            .open(&mut open)
            .default_width(560.0)
            .show(ctx, |ui| {
                egui::Grid::new("prob_form").show(ui, |ui| {
                    ui.label("Samples");
                    ui.add(egui::DragValue::new(&mut self.prob.n_samples).range(4..=5000));
                    ui.end_row();
                    ui.label("Sampling");
                    egui::ComboBox::from_id_salt("sampling")
                        .selected_text(&self.prob.sampling)
                        .show_ui(ui, |ui| {
                            for v in ["lhs", "mc"] {
                                ui.selectable_value(&mut self.prob.sampling, v.to_string(), v);
                            }
                        });
                    ui.end_row();
                    ui.label("Fixed surface");
                    ui.checkbox(&mut self.prob.fixed_surface, "");
                    ui.end_row();
                    ui.label("Seed");
                    ui.add(egui::DragValue::new(&mut self.prob.seed));
                    ui.end_row();
                    ui.label("Sensitivity points");
                    ui.add(egui::DragValue::new(&mut self.prob.n_points).range(3..=51));
                    ui.end_row();
                });
                let idle = self.job.is_none();
                if ui
                    .add_enabled(idle, egui::Button::new("Run probabilistic analysis"))
                    .clicked()
                {
                    self.start_probabilistic();
                }
                if ui
                    .add_enabled(idle, egui::Button::new("Run tornado sensitivity"))
                    .clicked()
                {
                    self.start_sensitivity();
                }
                if let Some(r) = &self.prob_result {
                    ui.separator();
                    egui::Grid::new("prob_results")
                        .striped(true)
                        .show(ui, |ui| {
                            for (k, v) in [
                                ("Deterministic FoS", format!("{:.4}", r.deterministic_fos)),
                                ("Mean FoS", format!("{:.4}", r.mean_fos)),
                                ("Std. dev.", format!("{:.4}", r.std_fos)),
                                ("P_f", format!("{:.4}", r.pf)),
                                ("β (normal)", format!("{:.3}", r.beta_normal)),
                                ("β (lognormal)", format!("{:.3}", r.beta_lognormal)),
                                (
                                    "P5 / P50 / P95",
                                    format!("{:.3} / {:.3} / {:.3}", r.p5, r.p50, r.p95),
                                ),
                                ("Converged", format!("{} / {}", r.n_converged, r.n_total)),
                            ] {
                                ui.label(k);
                                ui.label(v);
                                ui.end_row();
                            }
                        });
                }
                if !self.sensitivity.is_empty() {
                    ui.separator();
                    ui.label(RichText::new("Tornado ranking").strong());
                    egui::Grid::new("tornado").striped(true).show(ui, |ui| {
                        ui.label("Parameter");
                        ui.label("min FoS");
                        ui.label("max FoS");
                        ui.label("ΔFoS");
                        ui.end_row();
                        for c in &self.sensitivity {
                            ui.label(&c.label);
                            ui.label(format!("{:.3}", c.min_fos));
                            ui.label(format!("{:.3}", c.max_fos));
                            ui.label(format!("{:.3}", c.delta_fos));
                            ui.end_row();
                        }
                    });
                }
                if ui.button("Close").clicked() {
                    self.show_prob = false;
                }
            });
        self.show_prob = open;
    }

    fn draw_seismic_window(&mut self, ctx: &egui::Context) {
        let mut open = self.show_seismic;
        egui::Window::new("Seismic Yield Acceleration & Newmark")
            .open(&mut open)
            .default_width(500.0)
            .show(ctx, |ui| {
                egui::Grid::new("seismic_form").show(ui, |ui| {
                    ui.label("kh max [g]");
                    ui.add(egui::DragValue::new(&mut self.seismic.kh_max).speed(0.01));
                    ui.end_row();
                    ui.label("PGA [g]");
                    ui.add(egui::DragValue::new(&mut self.seismic.pga_g).speed(0.01));
                    ui.end_row();
                    ui.label("Moment magnitude Mw");
                    ui.add(egui::DragValue::new(&mut self.seismic.mw).speed(0.1));
                    ui.end_row();
                    ui.label("Method");
                    egui::ComboBox::from_id_salt("seismic_method")
                        .selected_text(crate::short_method(&self.seismic.method))
                        .show_ui(ui, |ui| {
                            for (k, l) in methods_3d() {
                                ui.selectable_value(&mut self.seismic.method, k.to_string(), l);
                            }
                        });
                    ui.end_row();
                });
                let idle = self.job.is_none();
                if ui
                    .add_enabled(idle, egui::Button::new("Compute ky & Newmark"))
                    .clicked()
                {
                    self.start_seismic();
                }
                if let Some((ky, nm)) = &self.seismic_result {
                    ui.separator();
                    egui::Grid::new("seismic_results")
                        .striped(true)
                        .show(ui, |ui| {
                            for (k, v) in [
                                ("ky [g]", format!("{:.4}", ky.ky_g)),
                                ("Static FoS", format!("{:.4}", ky.static_fos)),
                                ("FoS at ky", format!("{:.4}", ky.fos_at_ky)),
                                ("Converged", format!("{}", ky.converged)),
                            ] {
                                ui.label(k);
                                ui.label(v);
                                ui.end_row();
                            }
                        });
                    if let Some(nm) = nm {
                        egui::Grid::new("newmark_results")
                            .striped(true)
                            .show(ui, |ui| {
                                for (k, v) in [
                                    (
                                        "Jibson (2007) median [cm]",
                                        format!("{:.2}", nm.jibson_2007_median_cm),
                                    ),
                                    ("Jibson p16 [cm]", format!("{:.2}", nm.jibson_2007_p16_cm)),
                                    ("Jibson p84 [cm]", format!("{:.2}", nm.jibson_2007_p84_cm)),
                                    (
                                        "Ambraseys & Menu [cm]",
                                        format!("{:.2}", nm.ambraseys_menu_cm),
                                    ),
                                ] {
                                    ui.label(k);
                                    ui.label(v);
                                    ui.end_row();
                                }
                            });
                    }
                }
                if ui.button("Close").clicked() {
                    self.show_seismic = false;
                }
            });
        self.show_seismic = open;
    }

    fn draw_about_window(&mut self, ctx: &egui::Context) {
        let mut open = self.show_about;
        egui::Window::new("About SlipSurfaceIQ-3D").open(&mut open).resizable(false).show(ctx, |ui| {
            ui.heading(format!("{} v{}", slipsurface3d::APP_NAME, slipsurface3d::VERSION));
            ui.label("Three-dimensional limit-equilibrium slope stability analysis (Method of Columns).");
            ui.label("Rust port of the original Python/SlipSurfaceIQ-3D codebase.");
            ui.separator();
            ui.label("Solvers: 3D Ordinary, Bishop, Janbu, Spencer, GLE/Morgenstern-Price, Cheng & Yip.");
            ui.label("Search: Cuckoo Search / PSO + Nelder-Mead + multi-scale SAO.");
            ui.label("Analyses: reliability, sensitivity, seismic ky/Newmark, staged construction, 2D cross-section.");
            ui.separator();
            ui.label("Copyright © 2026 Hasan Deniz Altuntaş — AGPL-3.0-or-later.");
            ui.label("Provided without warranty; verify all results with engineering judgement.");
        });
        self.show_about = open;
    }
}

impl eframe::App for App {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.frame(ctx);
    }
}

impl App {
    fn frame(&mut self, ctx: &egui::Context) {
        self.poll_job(ctx);
        if ctx.input(|i| i.key_pressed(egui::Key::F9)) {
            self.start_compute();
        }
        // A focused text field handles its own Ctrl+Z / Ctrl+Y.
        if !ctx.wants_keyboard_input() {
            if ctx.input(|i| i.key_pressed(egui::Key::Z) && i.modifiers.ctrl) {
                self.undo();
            }
            if ctx.input(|i| i.key_pressed(egui::Key::Y) && i.modifiers.ctrl) {
                self.redo();
            }
        }
        self.draw_menu(ctx);
        self.draw_toolbar(ctx);
        self.draw_left(ctx);
        self.draw_right(ctx);
        self.draw_status(ctx);
        egui::CentralPanel::default().show(ctx, |ui| {
            let picked = self.viewport.show(
                ui,
                &self.project,
                self.results.as_ref(),
                &self.selected_method,
                self.preview_surface.as_ref(),
            );
            if picked.is_some() {
                self.status = format!("Selected column #{}", picked.unwrap());
            }
        });
        self.draw_windows(ctx);
        // Record edits once the interaction is over, not on every drag frame.
        let acted = ctx.input(|i| {
            !i.pointer.any_down()
                && i.events.iter().any(|e| {
                    !matches!(
                        e,
                        egui::Event::PointerMoved(_)
                            | egui::Event::MouseMoved(_)
                            | egui::Event::PointerGone
                    )
                })
        });
        if acted && !ctx.wants_keyboard_input() {
            self.sync_project();
        }
    }
}

/// A single-line name editor that reports the new name when editing ends.
fn name_field(
    ui: &mut egui::Ui,
    key: impl std::hash::Hash,
    current: &str,
    edit: &mut Option<(egui::Id, String)>,
) -> Option<String> {
    let id = ui.make_persistent_id(key);
    let mut text = match edit {
        Some((editing, text)) if *editing == id => text.clone(),
        _ => current.to_string(),
    };
    let response = ui.add(egui::TextEdit::singleline(&mut text).id(id));
    if response.lost_focus() {
        *edit = None;
        return (text != current).then_some(text);
    }
    if response.has_focus() {
        *edit = Some((id, text));
    } else if edit.as_ref().is_some_and(|(editing, _)| *editing == id) {
        *edit = None;
    }
    None
}

/// `"{prefix} {n}"` for the first `n` not already taken.
fn unused_name(prefix: &str, taken: &[String]) -> String {
    (taken.len() + 1..)
        .map(|n| format!("{prefix} {n}"))
        .find(|name| !taken.contains(name))
        .expect("an unused number exists")
}

fn model_label(code: &str) -> String {
    model_labels()
        .into_iter()
        .find(|(c, _)| *c == code)
        .map(|(_, l)| l.to_string())
        .unwrap_or_else(|| code.to_string())
}

fn parse_color(hex: &str) -> Color32 {
    let h = hex.trim_start_matches('#');
    if h.len() >= 6 {
        let r = u8::from_str_radix(&h[0..2], 16).unwrap_or(200);
        let g = u8::from_str_radix(&h[2..4], 16).unwrap_or(200);
        let b = u8::from_str_radix(&h[4..6], 16).unwrap_or(200);
        Color32::from_rgb(r, g, b)
    } else {
        Color32::from_rgb(220, 180, 70)
    }
}

fn model_x0(p: &ParamForm) -> f64 {
    p.toe_x - p.left_bench
}
fn model_x1(p: &ParamForm) -> f64 {
    p.toe_x + p.ratio * p.height + p.right_bench
}

fn horizon_bounds(h: &HorizonSurface) -> (f64, f64, f64, f64, f64) {
    match h {
        HorizonSurface::Extruded { profile, .. } => {
            let x0 = profile.iter().map(|p| p[0]).fold(f64::INFINITY, f64::min);
            let x1 = profile
                .iter()
                .map(|p| p[0])
                .fold(f64::NEG_INFINITY, f64::max);
            let z0 = profile.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min);
            (x0, x1, 0.0, 1.0, z0)
        }
        HorizonSurface::Lofted {
            y_sections,
            section_profiles,
            ..
        } => {
            let x0 = section_profiles
                .iter()
                .flat_map(|p| p.iter().map(|q| q[0]))
                .fold(f64::INFINITY, f64::min);
            let x1 = section_profiles
                .iter()
                .flat_map(|p| p.iter().map(|q| q[0]))
                .fold(f64::NEG_INFINITY, f64::max);
            let z0 = section_profiles
                .iter()
                .flat_map(|p| p.iter().map(|q| q[1]))
                .fold(f64::INFINITY, f64::min);
            (x0, x1, y_sections[0], *y_sections.last().unwrap(), z0)
        }
        HorizonSurface::Grid {
            x_coords,
            y_coords,
            z_grid,
            ..
        } => (
            x_coords[0],
            *x_coords.last().unwrap(),
            y_coords[0],
            *y_coords.last().unwrap(),
            z_grid
                .iter()
                .flatten()
                .fold(f64::INFINITY, |a, &b| a.min(b)),
        ),
        HorizonSurface::Scattered { points, .. } => {
            let x0 = points.iter().map(|p| p[0]).fold(f64::INFINITY, f64::min);
            let x1 = points
                .iter()
                .map(|p| p[0])
                .fold(f64::NEG_INFINITY, f64::max);
            let y0 = points.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min);
            let y1 = points
                .iter()
                .map(|p| p[1])
                .fold(f64::NEG_INFINITY, f64::max);
            let z0 = points.iter().map(|p| p[2]).fold(f64::INFINITY, f64::min);
            (x0, x1, y0, y1, z0)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    /// Run one UI frame, as after a key release (which records pending edits).
    fn frame(app: &mut App, ctx: &egui::Context) {
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(1600.0, 1000.0),
            )),
            events: vec![egui::Event::Key {
                key: egui::Key::F1,
                physical_key: None,
                pressed: false,
                repeat: false,
                modifiers: Default::default(),
            }],
            ..Default::default()
        };
        let _ = ctx.run(input, |ctx| app.frame(ctx));
    }

    fn finish_job(app: &mut App, ctx: &egui::Context) {
        let start = Instant::now();
        while app.job.is_some() {
            assert!(start.elapsed() < Duration::from_secs(120), "{}", app.status);
            std::thread::sleep(Duration::from_millis(5));
            frame(app, ctx);
        }
    }

    fn open_all_windows(app: &mut App) {
        for flag in [
            &mut app.show_param,
            &mut app.show_materials,
            &mut app.show_analysis,
            &mut app.show_loads,
            &mut app.show_weak,
            &mut app.show_stages,
            &mut app.show_columns,
            &mut app.show_cross,
            &mut app.show_prob,
            &mut app.show_seismic,
            &mut app.show_about,
        ] {
            *flag = true;
        }
    }

    #[test]
    fn windows_leave_the_model_alone_and_jobs_deliver_until_it_changes() {
        let ctx = egui::Context::default();
        let mut app = App::empty();
        app.load_example("reinforced_valley_3d");
        app.project.stages.push(Default::default());
        app.prob.n_samples = 8;
        app.prob.n_points = 3;
        open_all_windows(&mut app);
        frame(&mut app, &ctx);
        let drawn = app.project.to_json();

        app.start_compute();
        finish_job(&mut app, &ctx);
        assert!(app.results.is_some(), "{}", app.status);
        app.start_cross_section();
        finish_job(&mut app, &ctx);
        assert!(app.cross_result.is_some(), "{}", app.status);
        app.start_probabilistic();
        finish_job(&mut app, &ctx);
        assert!(app.prob_result.is_some(), "{}", app.status);
        app.start_sensitivity();
        finish_job(&mut app, &ctx);
        assert!(!app.sensitivity.is_empty(), "{}", app.status);
        app.start_seismic();
        finish_job(&mut app, &ctx);
        assert!(app.seismic_result.is_some(), "{}", app.status);
        app.start_staged();
        finish_job(&mut app, &ctx);
        assert_eq!(app.stage_results.len(), 2, "{}", app.status);
        // Drawing every window neither edits the model nor drops results.
        assert_eq!(drawn, app.project.to_json());
        assert!(app.results.is_some());

        // An edit invalidates results, including those of a running job.
        app.start_compute();
        app.project.materials[0].c += 1.0;
        frame(&mut app, &ctx);
        assert!(app.job.is_none() && app.results.is_none() && app.prob_result.is_none());
        app.undo();
        assert_eq!(drawn, app.project.to_json());
    }
}
