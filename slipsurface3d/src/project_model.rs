//! 3D project model (`.slp3d.json`), validation, and builders.

use std::path::Path;
use std::sync::Arc;

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::design::{apply_design_to_loads, DesignFactors};
use crate::geometry::surfaces::SlipSurface;
use crate::geometry::terrain::{
    horizons_from_boreholes, BoreholeLog, ExtrudedProfileRegion, HorizonSurface, SlopeModel3D,
    WeakLayer3D,
};
use crate::lem::column_grid::{ColumnOptions, GAMMA_W};
use crate::lem::columns::discretize_columns;
use crate::lem::method_label;
use crate::loads::{
    Bolt3D, GeotextileSheet3D, LoadSet3D, PatchLoad3D, PileRow3D, PointLoad3D, SupportType3D,
    TensionCrack3D,
};
use crate::materials::{apply_design_to_materials, Material3D, MaterialSpec3D};
use crate::optimizer::search::{SearchSettings3D, EFFORT_PRESETS};
use crate::porewater::PorePressureGrid3D;
use crate::seepage::{solve_seepage_3d, SeepageBC3D};

pub const FORMAT_3D: &str = "slipsurface-3d";
pub const VERSION_3D: u32 = 1;

pub const PALETTE_3D: [&str; 8] = [
    "#e0b438", "#4ea86f", "#e57c44", "#6c82d6", "#9b7ec8", "#57a8bd", "#c99b72", "#8cb84b",
];

fn now_str() -> String {
    // Minimal ISO-like local timestamp; formatting is not critical for analysis.
    use std::time::{SystemTime, UNIX_EPOCH};
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    format!("{secs}")
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ProjectSummary3D {
    #[serde(default = "default_title")]
    pub title: String,
    #[serde(default)]
    pub author: String,
    #[serde(default)]
    pub company: String,
    #[serde(default = "now_str")]
    pub date_created: String,
    #[serde(default)]
    pub notes: String,
}

fn default_title() -> String {
    "New 3D Slope Project".to_string()
}

impl Default for ProjectSummary3D {
    fn default() -> Self {
        Self {
            title: default_title(),
            author: String::new(),
            company: String::new(),
            date_created: now_str(),
            notes: String::new(),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AnalysisSettings3D {
    #[serde(default = "default_methods")]
    pub methods: Vec<String>,
    #[serde(default = "default_nx")]
    pub nx: usize,
    #[serde(default = "default_ny")]
    pub ny: usize,
    #[serde(default = "default_n_sub")]
    pub n_sub: usize,
    #[serde(default = "default_tol")]
    pub tolerance: f64,
    #[serde(default = "default_max_iter")]
    pub max_iter: usize,
    #[serde(default = "default_sliding_mode")]
    pub sliding_mode: String,
    #[serde(default = "default_azimuth")]
    pub azimuth_deg: f64,
    #[serde(default = "default_pore_mode")]
    pub pore_mode: String,
    #[serde(default = "default_gamma_w")]
    pub gamma_w: f64,
    #[serde(default)]
    pub ru: f64,
    #[serde(default)]
    pub kh: f64,
    #[serde(default)]
    pub kv: f64,
    #[serde(default)]
    pub both_kv_signs: bool,
    #[serde(default = "default_min_depth")]
    pub min_depth: f64,
    #[serde(default = "default_ma")]
    pub m_alpha_min: f64,
    #[serde(default = "default_true")]
    pub check_admissibility: bool,
    #[serde(default = "default_interslice")]
    pub gle_interslice: String,
    #[serde(default = "default_workers")]
    pub n_workers: usize,
}

fn default_methods() -> Vec<String> {
    vec!["bishop".into(), "janbu_simplified".into(), "spencer".into()]
}
fn default_nx() -> usize {
    28
}
fn default_ny() -> usize {
    24
}
fn default_n_sub() -> usize {
    20
}
fn default_tol() -> f64 {
    1e-4
}
fn default_max_iter() -> usize {
    75
}
fn default_sliding_mode() -> String {
    "auto".into()
}
fn default_azimuth() -> f64 {
    180.0
}
fn default_pore_mode() -> String {
    "water_table".into()
}
fn default_gamma_w() -> f64 {
    GAMMA_W
}
fn default_min_depth() -> f64 {
    0.1
}
fn default_ma() -> f64 {
    0.2
}
fn default_interslice() -> String {
    "half-sine".into()
}
fn default_workers() -> usize {
    0
}
fn default_true() -> bool {
    true
}

impl Default for AnalysisSettings3D {
    fn default() -> Self {
        Self {
            methods: default_methods(),
            nx: 28,
            ny: 24,
            n_sub: 20,
            tolerance: 1e-4,
            max_iter: 75,
            sliding_mode: default_sliding_mode(),
            azimuth_deg: 180.0,
            pore_mode: default_pore_mode(),
            gamma_w: GAMMA_W,
            ru: 0.0,
            kh: 0.0,
            kv: 0.0,
            both_kv_signs: false,
            min_depth: 0.1,
            m_alpha_min: 0.2,
            check_admissibility: true,
            gle_interslice: default_interslice(),
            n_workers: 0,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SurfaceConfig3D {
    #[serde(default = "default_search")]
    pub mode: String,
    #[serde(default = "default_surface_kind")]
    pub surface_kind: String,
    #[serde(default = "default_effort")]
    pub effort: String,
    #[serde(default = "default_primary")]
    pub primary_method: String,
    #[serde(default = "default_algorithm")]
    pub algorithm: String,
    #[serde(default)]
    pub optimize_azimuth: bool,
    #[serde(default)]
    pub sao_enabled: bool,
    #[serde(default = "default_seed")]
    pub seed: u64,
    #[serde(default)]
    pub user_surface: Option<SlipSurface>,
    #[serde(default)]
    pub y_center_range: Option<[f64; 2]>,
    #[serde(default)]
    pub ry_bounds: Option<[f64; 2]>,
    #[serde(default = "default_one")]
    pub n_local_minima: usize,
    #[serde(default)]
    pub search_limits: Option<[f64; 4]>,
}

fn default_search() -> String {
    "search".into()
}
fn default_surface_kind() -> String {
    "ellipsoid".into()
}
fn default_effort() -> String {
    "normal".into()
}
fn default_primary() -> String {
    "bishop".into()
}
fn default_algorithm() -> String {
    "cuckoo".into()
}
fn default_seed() -> u64 {
    42
}
fn default_one() -> usize {
    1
}

impl Default for SurfaceConfig3D {
    fn default() -> Self {
        Self {
            mode: default_search(),
            surface_kind: default_surface_kind(),
            effort: default_effort(),
            primary_method: default_primary(),
            algorithm: default_algorithm(),
            optimize_azimuth: false,
            sao_enabled: false,
            seed: 42,
            user_surface: None,
            y_center_range: None,
            ry_bounds: None,
            n_local_minima: 1,
            search_limits: None,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Stage3D {
    #[serde(default = "default_stage_name")]
    pub name: String,
    #[serde(default = "default_stage_kind")]
    pub kind: String,
    #[serde(default)]
    pub x1: f64,
    #[serde(default = "default_ten")]
    pub x2: f64,
    #[serde(default)]
    pub y1: f64,
    #[serde(default = "default_ten")]
    pub y2: f64,
    #[serde(default)]
    pub level: f64,
    #[serde(default = "default_batter")]
    pub batter: f64,
    #[serde(default)]
    pub fill_material: String,
    #[serde(default)]
    pub water_level: Option<f64>,
}

fn default_stage_name() -> String {
    "Stage 1".into()
}
fn default_stage_kind() -> String {
    "excavation".into()
}
fn default_ten() -> f64 {
    10.0
}
fn default_batter() -> f64 {
    1.5
}

impl Default for Stage3D {
    fn default() -> Self {
        Self {
            name: default_stage_name(),
            kind: default_stage_kind(),
            x1: 0.0,
            x2: 10.0,
            y1: 0.0,
            y2: 10.0,
            level: 0.0,
            batter: 1.5,
            fill_material: String::new(),
            water_level: None,
        }
    }
}

impl Stage3D {
    pub fn target_z(&self, x: f64, y: f64) -> f64 {
        let dx = (self.x1 - x).max(x - self.x2).max(0.0);
        let dy = (self.y1 - y).max(y - self.y2).max(0.0);
        let dist = (dx * dx + dy * dy).sqrt();
        let rise = if self.batter > 1e-9 {
            dist / self.batter
        } else if dist > 0.0 {
            f64::INFINITY
        } else {
            0.0
        };
        if self.kind == "excavation" {
            self.level + rise
        } else {
            self.level - rise
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BoltSpec {
    pub head: [f64; 3],
    pub tip: [f64; 3],
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(default)]
    pub label: Option<String>,
    #[serde(default)]
    pub from_stage: i32,
}

#[derive(Clone, Debug)]
pub struct Project3D {
    pub summary: ProjectSummary3D,
    pub materials: Vec<MaterialSpec3D>,
    pub x_min: f64,
    pub x_max: f64,
    pub y_min: f64,
    pub y_max: f64,
    pub z_min: f64,
    pub ground: Option<HorizonSurface>,
    pub layers: Vec<(String, HorizonSurface)>,
    pub profile_regions: Vec<ExtrudedProfileRegion>,
    pub boreholes: Vec<BoreholeLog>,
    pub water_table: Option<HorizonSurface>,
    pub patch_loads: Vec<PatchLoad3D>,
    pub point_loads: Vec<PointLoad3D>,
    pub support_types: Vec<SupportType3D>,
    pub bolts: Vec<BoltSpec>,
    pub tension_crack: Option<TensionCrack3D>,
    pub seepage_bc: Option<SeepageBC3D>,
    pub analysis: AnalysisSettings3D,
    pub surface_config: SurfaceConfig3D,
    pub design: DesignFactors,
    pub weak_layers: Vec<WeakLayer3D>,
    pub piezo_surfaces: Vec<(String, HorizonSurface)>,
    pub pore_grid: Vec<[f64; 4]>,
    pub geotextiles: Vec<GeotextileSheet3D>,
    pub pile_rows: Vec<PileRow3D>,
    pub stages: Vec<Stage3D>,
    pub active_stage: i32,
    pub stage_fills: Vec<(String, HorizonSurface)>,
}

impl Default for Project3D {
    fn default() -> Self {
        Self {
            summary: ProjectSummary3D::default(),
            materials: vec![MaterialSpec3D::default()],
            x_min: 0.0,
            x_max: 55.0,
            y_min: 0.0,
            y_max: 40.0,
            z_min: -10.0,
            ground: None,
            layers: Vec::new(),
            profile_regions: Vec::new(),
            boreholes: Vec::new(),
            water_table: None,
            patch_loads: Vec::new(),
            point_loads: Vec::new(),
            support_types: Vec::new(),
            bolts: Vec::new(),
            tension_crack: None,
            seepage_bc: None,
            analysis: AnalysisSettings3D::default(),
            surface_config: SurfaceConfig3D::default(),
            design: DesignFactors::default(),
            weak_layers: Vec::new(),
            piezo_surfaces: Vec::new(),
            pore_grid: Vec::new(),
            geotextiles: Vec::new(),
            pile_rows: Vec::new(),
            stages: Vec::new(),
            active_stage: 0,
            stage_fills: Vec::new(),
        }
    }
}

impl Project3D {
    pub fn empty() -> Self {
        Self {
            summary: ProjectSummary3D {
                title: "Untitled 3D Project".into(),
                ..Default::default()
            },
            ..Default::default()
        }
    }

    pub fn material_names(&self) -> Vec<String> {
        self.materials.iter().map(|m| m.name.clone()).collect()
    }
    pub fn material_colors(&self) -> Vec<String> {
        self.materials.iter().map(|m| m.color.clone()).collect()
    }
    pub fn has_geometry(&self) -> bool {
        self.ground.is_some() || !self.boreholes.is_empty()
    }

    pub fn rebuild_from_boreholes(&mut self) {
        if self.boreholes.is_empty() {
            return;
        }
        let (ground, layers, water, z_min) = horizons_from_boreholes(&self.boreholes);
        self.ground = Some(ground);
        self.layers = layers;
        if water.is_some() {
            self.water_table = water;
        }
        self.z_min = self.z_min.min(z_min);
        self.profile_regions.clear();
    }

    /// Every place that refers to a material by name, with a description of it.
    fn material_refs_mut(&mut self) -> Vec<(String, &mut String)> {
        let mut refs: Vec<(String, &mut String)> = Vec::new();
        for (name, _) in &mut self.layers {
            refs.push(("A layer".into(), name));
        }
        for region in &mut self.profile_regions {
            refs.push(("An extruded region".into(), &mut region.material));
        }
        for bh in &mut self.boreholes {
            for layer in &mut bh.layers {
                refs.push((format!("Borehole {}", bh.name), &mut layer.material));
            }
        }
        for wl in &mut self.weak_layers {
            refs.push((format!("Weak layer {}", wl.name), &mut wl.material));
        }
        for stage in &mut self.stages {
            if !stage.fill_material.is_empty() {
                refs.push((format!("Stage {}", stage.name), &mut stage.fill_material));
            }
        }
        for (name, _) in &mut self.stage_fills {
            refs.push(("A stage fill".into(), name));
        }
        refs
    }

    fn repoint_material(&mut self, old: &str, new: &str) -> usize {
        let mut moved = 0;
        for (_, name) in self.material_refs_mut() {
            if name == old {
                *name = new.to_string();
                moved += 1;
            }
        }
        moved
    }

    /// Rename a material together with every reference to it.
    pub fn rename_material(&mut self, index: usize, new_name: &str) -> Result<(), String> {
        if new_name.trim().is_empty() {
            return Err("A material needs a name.".into());
        }
        if self
            .materials
            .iter()
            .enumerate()
            .any(|(i, m)| i != index && m.name == new_name)
        {
            return Err(format!("A material named {new_name:?} already exists."));
        }
        let old = std::mem::replace(&mut self.materials[index].name, new_name.to_string());
        self.repoint_material(&old, new_name);
        Ok(())
    }

    /// Remove a material. References to it move to the first remaining
    /// material, whose name is returned when that happened.
    pub fn remove_material(&mut self, index: usize) -> Option<String> {
        if self.materials.len() <= 1 || index >= self.materials.len() {
            return None;
        }
        let old = self.materials.remove(index).name;
        let new = self.materials[0].name.clone();
        (self.repoint_material(&old, &new) > 0).then_some(new)
    }

    /// Rename a support type together with the bolts that use it.
    pub fn rename_support_type(&mut self, index: usize, new_name: &str) -> Result<(), String> {
        if new_name.trim().is_empty() {
            return Err("A support type needs a name.".into());
        }
        if self
            .support_types
            .iter()
            .enumerate()
            .any(|(i, s)| i != index && s.name == new_name)
        {
            return Err(format!("A support type named {new_name:?} already exists."));
        }
        let old = std::mem::replace(&mut self.support_types[index].name, new_name.to_string());
        for bolt in self.bolts.iter_mut().filter(|b| b.kind == old) {
            bolt.kind = new_name.to_string();
        }
        Ok(())
    }

    /// Checks that only matter once the project is analysed, so that an
    /// unfinished model can still be saved and reopened.
    fn validate_for_analysis(&self) -> Result<(), String> {
        let names = self.material_names();
        for (owner, name) in self.clone().material_refs_mut() {
            if !names.contains(name) {
                return Err(format!("{owner} uses the unknown material {name:?}."));
            }
        }
        for m in self.materials.iter().filter(|m| m.model == "SN") {
            let mut sn: Vec<f64> = m.sn_table.iter().map(|p| p[0]).collect();
            sn.sort_by(f64::total_cmp);
            if sn.len() < 2 || sn.windows(2).any(|w| w[1] <= w[0]) {
                return Err(format!(
                    "Material {:?}: the shear/normal table needs at least two points with distinct σn.",
                    m.name
                ));
            }
        }
        let positive = |v: f64| v > 0.0;
        if !self.geotextiles.iter().all(|g| positive(g.strip_spacing)) {
            return Err("Geotextile strip spacing must be positive.".into());
        }
        if !self.pile_rows.iter().all(|p| positive(p.spacing)) {
            return Err("Pile row spacing must be positive.".into());
        }
        let sc = &self.surface_config;
        if sc.mode == "search" && sc.surface_kind == "wedge" {
            return Err(
                "Wedge surfaces cannot be searched: define the planes and use mode 'user'.".into(),
            );
        }
        Ok(())
    }

    pub fn validate(&self, require_geometry: bool) -> Result<(), String> {
        if self.x_max <= self.x_min || self.y_max <= self.y_min {
            return Err("Model domain bounds require x_max > x_min and y_max > y_min.".into());
        }
        if self.materials.is_empty() {
            return Err("Define at least one material.".into());
        }
        let mut names: Vec<&String> = self.materials.iter().map(|m| &m.name).collect();
        names.sort();
        names.dedup();
        if names.len() != self.materials.len() {
            return Err("Material names must be unique.".into());
        }
        if require_geometry || self.has_geometry() {
            if !self.has_geometry() {
                return Err("Project3D requires a ground surface or borehole logs.".into());
            }
            if self.layers.is_empty()
                && self.profile_regions.is_empty()
                && self.boreholes.is_empty()
            {
                return Err(
                    "Project3D requires at least one stratigraphic layer or extruded region."
                        .into(),
                );
            }
        }
        let a = &self.analysis;
        if a.methods.is_empty() {
            return Err("Select at least one 3D LEM analysis method.".into());
        }
        let valid_methods: Vec<&str> = crate::lem::methods_3d()
            .into_iter()
            .map(|(k, _)| k)
            .collect();
        for m in &a.methods {
            if !valid_methods.contains(&m.as_str()) {
                return Err(format!("Unknown 3D LEM method: {m:?}."));
            }
        }
        if a.nx < 3 || a.ny < 1 || a.n_sub < 4 {
            return Err("Column grid requires nx >= 3, ny >= 1, n_sub >= 4.".into());
        }
        if a.tolerance <= 0.0 || a.max_iter < 1 {
            return Err("Solver tolerance > 0 and max_iter >= 1 required.".into());
        }
        let allowed_pore = ["water_table", "ru", "seepage", "grid", "none"];
        if !allowed_pore.contains(&a.pore_mode.as_str()) {
            return Err(format!("Unknown pore_mode: {:?}.", a.pore_mode));
        }
        if a.pore_mode == "grid" && self.pore_grid.is_empty() {
            return Err("pore_mode='grid' requires imported pore-pressure samples.".into());
        }
        if !["auto", "right_to_left", "left_to_right", "custom"].contains(&a.sliding_mode.as_str())
        {
            return Err(format!("Unknown sliding_mode: {:?}.", a.sliding_mode));
        }
        if !crate::lem::rigorous::INTERCOLUMN_FUNCTIONS.contains(&a.gle_interslice.as_str()) {
            return Err(format!("Unknown gle_interslice: {:?}.", a.gle_interslice));
        }
        let sc = &self.surface_config;
        if !["search", "user"].contains(&sc.mode.as_str()) {
            return Err("surface_config.mode must be 'search' or 'user'.".into());
        }
        if !["sphere", "ellipsoid", "spline_patch", "wedge"].contains(&sc.surface_kind.as_str()) {
            return Err(format!("Unknown surface_kind: {:?}.", sc.surface_kind));
        }
        if !EFFORT_PRESETS.iter().any(|(k, _)| *k == sc.effort) {
            return Err(format!("Unknown search effort: {:?}.", sc.effort));
        }
        if !["cuckoo", "pso"].contains(&sc.algorithm.as_str()) {
            return Err(format!("Unknown search algorithm: {:?}.", sc.algorithm));
        }
        if !valid_methods.contains(&sc.primary_method.as_str()) {
            return Err(format!(
                "Unknown primary search method: {:?}.",
                sc.primary_method
            ));
        }
        if sc.mode == "user" && sc.user_surface.is_none() {
            return Err("surface_config.mode='user' requires user_surface definition.".into());
        }
        let support_names: Vec<&String> = self.support_types.iter().map(|s| &s.name).collect();
        for (i, b) in self.bolts.iter().enumerate() {
            if !support_names.contains(&&b.kind) {
                return Err(format!(
                    "Bolt {}: support type {:?} is not defined.",
                    i + 1,
                    b.kind
                ));
            }
            let d = ((b.tip[0] - b.head[0]).powi(2)
                + (b.tip[1] - b.head[1]).powi(2)
                + (b.tip[2] - b.head[2]).powi(2))
            .sqrt();
            if d <= 1e-6 {
                return Err(format!(
                    "Bolt {}: distinct 3D head and tip coordinates are required.",
                    i + 1
                ));
            }
        }
        if require_geometry {
            self.validate_for_analysis()?;
        }
        Ok(())
    }

    pub fn build_model(&self) -> Result<SlopeModel3D, String> {
        let mut ground = self.ground.clone();
        if ground.is_none() && !self.boreholes.is_empty() {
            let (g, layers, water, z_min) = horizons_from_boreholes(&self.boreholes);
            ground = Some(g);
            let mut model_layers = layers;
            let mut model_water = water;
            let model_z = self.z_min.min(z_min);
            if model_water.is_none() {
                model_water = self.water_table.clone();
            }
            return Ok(SlopeModel3D {
                x_min: self.x_min,
                x_max: self.x_max,
                y_min: self.y_min,
                y_max: self.y_max,
                z_min: model_z,
                ground: ground.unwrap(),
                layers: std::mem::take(&mut model_layers),
                profile_regions: self.profile_regions.clone(),
                water_table: model_water,
                name: self.summary.title.clone(),
                weak_layers: self.weak_layers.clone(),
                piezo_surfaces: self.piezo_surfaces.clone(),
                fill_layers: self.stage_fills.clone(),
            });
        }
        let ground = ground.ok_or("Project3D requires a ground surface.")?;
        Ok(SlopeModel3D {
            x_min: self.x_min,
            x_max: self.x_max,
            y_min: self.y_min,
            y_max: self.y_max,
            z_min: self.z_min,
            ground,
            layers: self.layers.clone(),
            profile_regions: self.profile_regions.clone(),
            water_table: self.water_table.clone(),
            name: self.summary.title.clone(),
            weak_layers: self.weak_layers.clone(),
            piezo_surfaces: self.piezo_surfaces.clone(),
            fill_layers: self.stage_fills.clone(),
        })
    }

    pub fn build_materials(&self) -> Vec<Material3D> {
        let mats = self.materials.iter().map(|m| m.to_material()).collect();
        apply_design_to_materials(mats, &self.design)
    }

    /// Loads and supports of the active stage with design factors applied.
    pub fn build_loads(&self) -> LoadSet3D {
        apply_design_to_loads(self.characteristic_loads(), &self.design)
    }

    /// Loads and supports of the active stage as entered (unfactored).
    pub fn characteristic_loads(&self) -> LoadSet3D {
        let stage = self.active_stage;
        let type_map: std::collections::HashMap<&str, &SupportType3D> = self
            .support_types
            .iter()
            .map(|s| (s.name.as_str(), s))
            .collect();
        let mut bolts: Vec<Bolt3D> = Vec::new();
        for (i, b) in self.bolts.iter().enumerate() {
            if b.from_stage > stage {
                continue;
            }
            if let Some(st) = type_map.get(b.kind.as_str()) {
                bolts.push(Bolt3D {
                    head_xyz: b.head,
                    tip_xyz: b.tip,
                    support_type: (*st).clone(),
                    label: b.label.clone().unwrap_or_else(|| format!("Bolt {}", i + 1)),
                });
            }
        }
        if !self.geotextiles.is_empty() || !self.pile_rows.is_empty() {
            let ground = if let Some(g) = &self.ground {
                g.clone()
            } else if !self.boreholes.is_empty() {
                horizons_from_boreholes(&self.boreholes).0
            } else {
                return LoadSet3D::default();
            };
            let gz = |x: f64, y: f64| ground.z_at(x, y);
            for sheet in &self.geotextiles {
                if sheet.from_stage <= stage {
                    bolts.extend(sheet.to_bolts(&gz));
                }
            }
            for row in &self.pile_rows {
                if row.from_stage <= stage {
                    bolts.extend(row.to_bolts(&gz));
                }
            }
        }
        LoadSet3D {
            patch_loads: self
                .patch_loads
                .iter()
                .filter(|p| p.from_stage <= stage)
                .cloned()
                .collect(),
            point_loads: self
                .point_loads
                .iter()
                .filter(|p| p.from_stage <= stage)
                .cloned()
                .collect(),
            bolts,
            tension_crack: self.tension_crack.clone(),
        }
    }

    pub fn build_column_options(&self, kv_override: Option<f64>) -> Result<ColumnOptions, String> {
        let a = &self.analysis;
        let mut pore = a.pore_mode.clone();
        let mut pore_fn = None;
        // Borehole water levels count while the model is built from the boreholes.
        let borehole_water =
            self.ground.is_none() && self.boreholes.iter().any(|b| b.water_z.is_some());
        if pore == "water_table"
            && self.water_table.is_none()
            && self.piezo_surfaces.is_empty()
            && !borehole_water
        {
            pore = "none".into();
        } else if pore == "grid" {
            let grid = PorePressureGrid3D::new(&self.pore_grid, a.gamma_w)?;
            let grid = Arc::new(grid);
            pore_fn = Some(
                Arc::new(move |x: f64, y: f64, z: f64| grid.pressure_at(x, y, z))
                    as crate::lem::column_grid::PoreFn,
            );
        } else if pore == "seepage" {
            let model = self.build_model()?;
            let seep = solve_seepage_3d(&model, self.seepage_bc.as_ref(), a.gamma_w);
            let grid = Arc::new(seep);
            let g2 = grid.clone();
            pore_fn = Some(
                Arc::new(move |x: f64, y: f64, z: f64| g2.pore_pressure_at(x, y, z))
                    as crate::lem::column_grid::PoreFn,
            );
        }
        Ok(ColumnOptions {
            nx: a.nx,
            ny: a.ny,
            n_sub: a.n_sub,
            gamma_w: a.gamma_w,
            pore_mode: pore,
            ru: a.ru,
            kh: a.kh,
            kv: kv_override.unwrap_or(a.kv),
            sliding_mode: a.sliding_mode.clone(),
            azimuth_deg: a.azimuth_deg,
            min_depth: a.min_depth,
            min_columns: 6,
            loads: Some(self.build_loads()),
            pore_pressure_fn: pore_fn,
        })
    }

    pub fn build_search_settings(&self) -> SearchSettings3D {
        let sc = &self.surface_config;
        SearchSettings3D {
            surface_kind: sc.surface_kind.clone(),
            effort: sc.effort.clone(),
            primary_method: sc.primary_method.clone(),
            algorithm: sc.algorithm.clone(),
            optimize_azimuth: sc.optimize_azimuth,
            sao_enabled: sc.sao_enabled,
            n_workers: self.analysis.n_workers,
            gle_interslice: self.analysis.gle_interslice.clone(),
            check_admissibility: self.analysis.check_admissibility,
            m_alpha_min: self.analysis.m_alpha_min,
            seed: sc.seed,
            search_limits: sc.search_limits.map(|l| (l[0], l[1], l[2], l[3])),
            n_local_minima: sc.n_local_minima,
            y_center_range: sc.y_center_range.map(|v| (v[0], v[1])),
            ry_bounds: sc.ry_bounds.map(|v| (v[0], v[1])),
        }
    }

    pub fn user_slip_surface(&self) -> Option<SlipSurface> {
        self.surface_config.user_surface.clone()
    }

    pub fn to_json(&self) -> Value {
        let layers: Vec<Value> = self
            .layers
            .iter()
            .map(|(m, h)| json!({"material": m, "horizon": horizon_json(h)}))
            .collect();
        let piezo: Vec<Value> = self
            .piezo_surfaces
            .iter()
            .map(|(n, h)| json!({"name": n, "horizon": horizon_json(h)}))
            .collect();
        json!({
            "format": FORMAT_3D,
            "version": VERSION_3D,
            "summary": self.summary,
            "materials": self.materials,
            "domain": {
                "x_min": self.x_min, "x_max": self.x_max,
                "y_min": self.y_min, "y_max": self.y_max, "z_min": self.z_min
            },
            "ground": self.ground.as_ref().map(horizon_json),
            "layers": layers,
            "profile_regions": self.profile_regions,
            "boreholes": self.boreholes,
            "water_table": self.water_table.as_ref().map(horizon_json),
            "patch_loads": self.patch_loads,
            "point_loads": self.point_loads,
            "support_types": self.support_types,
            "bolts": self.bolts,
            "tension_crack": self.tension_crack,
            "seepage_bc": self.seepage_bc,
            "analysis": self.analysis,
            "surface_config": self.surface_config,
            "design": self.design,
            "weak_layers": self.weak_layers,
            "piezo_surfaces": piezo,
            "pore_grid": self.pore_grid,
            "geotextiles": self.geotextiles,
            "pile_rows": self.pile_rows,
            "stages": self.stages,
        })
    }

    pub fn from_json(v: &Value) -> Result<Project3D, String> {
        let fmt = v.get("format").and_then(|x| x.as_str());
        if fmt == Some("slipsurface-le") {
            return crate::project_import::import_2d_value(v, 0.0, 30.0, false);
        }
        if fmt != Some(FORMAT_3D) {
            return Err(format!(
                "Unsupported project format {fmt:?} (expected {FORMAT_3D:?})."
            ));
        }
        let get = |key: &str| v.get(key).cloned().unwrap_or(Value::Null);
        let domain = get("domain");
        let num = |obj: &Value, key: &str, default: f64| match obj.get(key) {
            None | Some(Value::Null) => Ok(default),
            Some(x) => x
                .as_f64()
                .ok_or_else(|| format!("Invalid number for domain.{key}.")),
        };
        let ground = match get("ground") {
            Value::Null => None,
            g => Some(horizon_from_value(&g)?),
        };
        let mut layers = Vec::new();
        for item in &section::<Vec<Value>>(v, "layers")? {
            let mat = item
                .get("material")
                .and_then(|x| x.as_str())
                .unwrap_or("")
                .to_string();
            let h = item.get("horizon").ok_or("layer missing horizon")?;
            layers.push((mat, horizon_from_value(h)?));
        }
        let water_table = match get("water_table") {
            Value::Null => None,
            w => Some(horizon_from_value(&w)?),
        };
        let mut piezo = Vec::new();
        for item in &section::<Vec<Value>>(v, "piezo_surfaces")? {
            let n = item
                .get("name")
                .and_then(|x| x.as_str())
                .unwrap_or("")
                .to_string();
            let h = item.get("horizon").ok_or("piezo missing horizon")?;
            piezo.push((n, horizon_from_value(h)?));
        }
        // A section that is present but unreadable is an error: replacing it
        // with defaults would lose the data on the next save.
        let p = Project3D {
            summary: section(v, "summary")?,
            materials: section::<Option<Vec<MaterialSpec3D>>>(v, "materials")?
                .unwrap_or_else(|| vec![MaterialSpec3D::default()]),
            x_min: num(&domain, "x_min", 0.0)?,
            x_max: num(&domain, "x_max", 55.0)?,
            y_min: num(&domain, "y_min", 0.0)?,
            y_max: num(&domain, "y_max", 40.0)?,
            z_min: num(&domain, "z_min", -10.0)?,
            ground,
            layers,
            profile_regions: section(v, "profile_regions")?,
            boreholes: section(v, "boreholes")?,
            water_table,
            patch_loads: section(v, "patch_loads")?,
            point_loads: section(v, "point_loads")?,
            support_types: section(v, "support_types")?,
            bolts: section(v, "bolts")?,
            tension_crack: section(v, "tension_crack")?,
            seepage_bc: section(v, "seepage_bc")?,
            analysis: section(v, "analysis")?,
            surface_config: section(v, "surface_config")?,
            design: section(v, "design")?,
            weak_layers: section(v, "weak_layers")?,
            piezo_surfaces: piezo,
            pore_grid: section(v, "pore_grid")?,
            geotextiles: section(v, "geotextiles")?,
            pile_rows: section(v, "pile_rows")?,
            stages: section(v, "stages")?,
            active_stage: 0,
            stage_fills: Vec::new(),
        };
        p.validate(false)?;
        Ok(p)
    }

    pub fn save(&self, path: &Path) -> Result<(), String> {
        self.validate(false)?;
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        let text = serde_json::to_string_pretty(&self.to_json()).map_err(|e| e.to_string())?;
        std::fs::write(path, text).map_err(|e| e.to_string())
    }

    pub fn load(path: &Path) -> Result<Project3D, String> {
        let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
        let v: Value = serde_json::from_str(&text).map_err(|e| e.to_string())?;
        Project3D::from_json(&v)
    }

    pub fn label_for(&self, key: &str) -> &'static str {
        method_label(key)
    }
}

/// Deserialize a project section; missing or null means default.
fn section<T: DeserializeOwned + Default>(v: &Value, key: &str) -> Result<T, String> {
    match v.get(key) {
        None | Some(Value::Null) => Ok(T::default()),
        Some(x) => {
            serde_json::from_value(x.clone()).map_err(|e| format!("Invalid '{key}' section: {e}"))
        }
    }
}

pub fn horizon_json(h: &HorizonSurface) -> Value {
    serde_json::to_value(h).unwrap_or(Value::Null)
}

pub fn horizon_from_value(v: &Value) -> Result<HorizonSurface, String> {
    serde_json::from_value(v.clone()).map_err(|e| e.to_string())
}

/// Convenience: validate and run a 3D analysis (re-exported for the GUI).
pub fn analyze(project: &Project3D) -> Result<crate::analysis::AnalysisResults3D, String> {
    project.validate(true)?;
    crate::analysis::run_analysis_3d(project, None, None, None)
}

/// Validate a project and discretise a user surface (used by the GUI).
pub fn discretize_user_surface(
    project: &Project3D,
    surface: &SlipSurface,
) -> Result<crate::lem::ColumnGrid, String> {
    let model = project.build_model()?;
    let materials = project.build_materials();
    let opts = project.build_column_options(None)?;
    discretize_columns(
        &model,
        surface,
        &materials,
        &opts,
        Some(&project.material_colors()),
    )
    .map_err(|e| e.to_string())
}

pub fn apply_design_to_material_specs(materials: &mut [MaterialSpec3D], design: &DesignFactors) {
    if !design.active() {
        return;
    }
    for m in materials.iter_mut() {
        m.gamma *= design.permanent_action;
        m.gamma_sat *= design.permanent_action;
    }
}

pub fn default_material_color(index: usize) -> String {
    PALETTE_3D[index % PALETTE_3D.len()].to_string()
}
