//! Construction stages: box excavations and fills applied cumulatively.

use crate::analysis::{run_analysis_3d, AnalysisResults3D};
use crate::geometry::terrain::HorizonSurface;
use crate::project_model::{Project3D, Stage3D};

const STAGE_GRID_MAX: usize = 241;

fn stage_grid(project: &Project3D) -> (Vec<f64>, Vec<f64>) {
    let nx =
        (((project.x_max - project.x_min) / 0.5).round() as usize + 1).clamp(61, STAGE_GRID_MAX);
    let ny =
        (((project.y_max - project.y_min) / 0.5).round() as usize + 1).clamp(61, STAGE_GRID_MAX);
    (
        (0..nx)
            .map(|i| project.x_min + (project.x_max - project.x_min) * i as f64 / (nx - 1) as f64)
            .collect(),
        (0..ny)
            .map(|i| project.y_min + (project.y_max - project.y_min) * i as f64 / (ny - 1) as f64)
            .collect(),
    )
}

pub fn stage_project(project: &Project3D, n_stages: usize) -> Result<Project3D, String> {
    if n_stages > project.stages.len() {
        return Err(format!(
            "Stage count must be between 0 and {}.",
            project.stages.len()
        ));
    }
    let mut staged = project.clone();
    staged.stages.clear();
    staged.active_stage = n_stages as i32;
    if n_stages == 0 {
        return Ok(staged);
    }
    if staged.ground.is_none() {
        let model = staged.build_model()?;
        staged.ground = Some(model.ground);
        staged.layers = model.layers;
    }
    let ground_h = staged.ground.clone().ok_or("stage project has no ground")?;
    let (xs, ys) = stage_grid(project);
    let nx = xs.len();
    let ny = ys.len();
    let mut ground = vec![vec![0.0; ny]; nx];
    for i in 0..nx {
        for j in 0..ny {
            ground[i][j] = ground_h.z_at(xs[i], ys[j]);
        }
    }
    let mut layers = staged.layers.clone();
    for stage in project.stages.iter().take(n_stages) {
        let mut target = vec![vec![0.0; ny]; nx];
        for i in 0..nx {
            for j in 0..ny {
                target[i][j] = stage.target_z(xs[i], ys[j]);
            }
        }
        if stage.kind == "fill" {
            let mut new_ground = ground.clone();
            for i in 0..nx {
                for j in 0..ny {
                    new_ground[i][j] = ground[i][j].max(target[i][j]);
                }
            }
            let old_top = HorizonSurface::from_grid(
                xs.clone(),
                ys.clone(),
                ground.clone(),
                format!("Ground before {}", stage.name),
            );
            if !staged.profile_regions.is_empty() {
                let fill_material = if stage.fill_material.is_empty() {
                    staged
                        .materials
                        .first()
                        .map(|m| m.name.clone())
                        .unwrap_or_default()
                } else {
                    stage.fill_material.clone()
                };
                staged.stage_fills.push((fill_material, old_top));
            } else {
                if layers.is_empty() {
                    return Err(format!("Stage '{}': the model has no layers.", stage.name));
                }
                let new_top = HorizonSurface::from_grid(
                    xs.clone(),
                    ys.clone(),
                    new_ground.clone(),
                    format!("{} top", stage.name),
                );
                let fill_material = if stage.fill_material.is_empty() {
                    layers[0].0.clone()
                } else {
                    stage.fill_material.clone()
                };
                let base_mat = layers[0].0.clone();
                let mut new_layers = vec![(fill_material, new_top), (base_mat, old_top)];
                new_layers.extend(layers.iter().skip(1).cloned());
                layers = new_layers;
            }
            ground = new_ground;
        } else {
            for i in 0..nx {
                for j in 0..ny {
                    ground[i][j] = ground[i][j].min(target[i][j]);
                }
            }
        }
        if let Some(wl) = stage.water_level {
            staged.water_table = Some(HorizonSurface::from_plane(
                (project.x_min, project.x_max),
                (project.y_min, project.y_max),
                wl,
                0.0,
                180.0,
                format!("Water level from {}", stage.name),
            ));
        }
    }
    let final_ground =
        HorizonSurface::from_grid(xs, ys, ground, format!("Ground after stage {n_stages}"));
    staged.ground = Some(final_ground.clone());
    if !layers.is_empty() {
        layers[0].1 = final_ground;
    }
    staged.layers = layers;
    if let Some(last) = project.stages.get(n_stages - 1) {
        staged.summary.title = format!("{} — {}", project.summary.title, last.name);
    }
    Ok(staged)
}

pub struct StageResult3D {
    pub index: usize,
    pub name: String,
    pub project: Project3D,
    pub results: Option<AnalysisResults3D>,
    pub error: String,
}

impl StageResult3D {
    pub fn fos(&self) -> f64 {
        self.results
            .as_ref()
            .map(|r| r.critical_fos())
            .unwrap_or(f64::NAN)
    }
}

pub fn run_staged_analysis_3d(
    project: &Project3D,
    progress_cb: Option<&dyn Fn(usize, usize, &str)>,
    cancel_check: Option<&dyn Fn() -> bool>,
) -> Result<Vec<StageResult3D>, String> {
    project.validate(true)?;
    let mut names = vec!["Initial ground".to_string()];
    names.extend(project.stages.iter().map(|s| s.name.clone()));
    let mut out = Vec::new();
    for (k, name) in names.iter().enumerate() {
        if let Some(c) = cancel_check {
            if c() {
                break;
            }
        }
        if let Some(cb) = progress_cb {
            cb(k, names.len(), name);
        }
        let staged = stage_project(project, k)?;
        match run_analysis_3d(&staged, None, None, cancel_check) {
            Ok(res) => out.push(StageResult3D {
                index: k,
                name: name.clone(),
                project: staged,
                results: Some(res),
                error: String::new(),
            }),
            Err(e) => out.push(StageResult3D {
                index: k,
                name: name.clone(),
                project: staged,
                results: None,
                error: e,
            }),
        }
    }
    Ok(out)
}

pub fn stage_names(project: &Project3D) -> Vec<String> {
    let mut names = vec!["Initial ground".to_string()];
    names.extend(project.stages.iter().map(|s: &Stage3D| s.name.clone()));
    names
}
