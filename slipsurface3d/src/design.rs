//! Design standards: partial factors on actions, strengths and resistances.

use serde::{Deserialize, Serialize};

use crate::loads::{LoadSet3D, PatchLoad3D, PointLoad3D, SupportType3D};
use crate::materials::Material3D;

pub const FACTOR_FIELDS: [&str; 7] = [
    "permanent_action",
    "variable_action",
    "cohesion",
    "friction",
    "undrained",
    "support_resistance",
    "earth_resistance",
];

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DesignFactors {
    #[serde(default = "default_key")]
    pub key: String,
    #[serde(default = "default_label")]
    pub label: String,
    #[serde(default = "one")]
    pub permanent_action: f64,
    #[serde(default = "one")]
    pub variable_action: f64,
    #[serde(default = "one")]
    pub cohesion: f64,
    #[serde(default = "one")]
    pub friction: f64,
    #[serde(default = "one")]
    pub undrained: f64,
    #[serde(default = "one")]
    pub support_resistance: f64,
    #[serde(default = "one")]
    pub earth_resistance: f64,
}

fn one() -> f64 {
    1.0
}
fn default_key() -> String {
    "none".to_string()
}
fn default_label() -> String {
    "None (characteristic values, global FoS)".to_string()
}

impl Default for DesignFactors {
    fn default() -> Self {
        Self {
            key: default_key(),
            label: default_label(),
            permanent_action: 1.0,
            variable_action: 1.0,
            cohesion: 1.0,
            friction: 1.0,
            undrained: 1.0,
            support_resistance: 1.0,
            earth_resistance: 1.0,
        }
    }
}

impl DesignFactors {
    pub fn active(&self) -> bool {
        [
            self.permanent_action,
            self.variable_action,
            self.cohesion,
            self.friction,
            self.undrained,
            self.support_resistance,
            self.earth_resistance,
        ]
        .iter()
        .any(|v| (*v - 1.0).abs() > 1e-12)
    }

    pub fn result_label(&self) -> &'static str {
        if self.active() {
            "ODF"
        } else {
            "FoS"
        }
    }

    pub fn summary(&self) -> String {
        format!(
            "{}: γG={}, γQ={}, γc'={}, γφ'={}, γcu={}, γa={}, γR;e={}",
            self.label,
            self.permanent_action,
            self.variable_action,
            self.cohesion,
            self.friction,
            self.undrained,
            self.support_resistance,
            self.earth_resistance
        )
    }
}

pub fn design_presets() -> Vec<DesignFactors> {
    vec![
        DesignFactors::default(),
        DesignFactors {
            key: "ec7_da1_c1".into(),
            label: "Eurocode 7 — DA1 Combination 1 (A1 + M1 + R1)".into(),
            permanent_action: 1.35,
            variable_action: 1.5,
            support_resistance: 1.1,
            ..Default::default()
        },
        DesignFactors {
            key: "ec7_da1_c2".into(),
            label: "Eurocode 7 — DA1 Combination 2 (A2 + M2 + R1)".into(),
            variable_action: 1.3,
            cohesion: 1.25,
            friction: 1.25,
            undrained: 1.4,
            support_resistance: 1.1,
            ..Default::default()
        },
        DesignFactors {
            key: "ec7_da2".into(),
            label: "Eurocode 7 — DA2 (A1 + M1 + R2)".into(),
            permanent_action: 1.35,
            variable_action: 1.5,
            support_resistance: 1.1,
            earth_resistance: 1.1,
            ..Default::default()
        },
        DesignFactors {
            key: "ec7_da3".into(),
            label: "Eurocode 7 — DA3 (A2 + M2 + R3)".into(),
            variable_action: 1.3,
            cohesion: 1.25,
            friction: 1.25,
            undrained: 1.4,
            ..Default::default()
        },
    ]
}

pub fn design_preset(key: &str) -> DesignFactors {
    if key == "user" {
        return DesignFactors {
            key: "user".into(),
            label: "User-defined partial factors".into(),
            ..Default::default()
        };
    }
    design_presets()
        .into_iter()
        .find(|d| d.key == key)
        .unwrap_or_default()
}

pub fn apply_design_to_loads(loads: LoadSet3D, design: &DesignFactors) -> LoadSet3D {
    if !design.active() {
        return loads;
    }
    let gq = design.variable_action;
    let ga = design.support_resistance;
    let patch_loads = loads
        .patch_loads
        .iter()
        .map(|pl| PatchLoad3D {
            q1: pl.q1 * gq,
            q2: pl.q2.map(|q| q * gq),
            ..pl.clone()
        })
        .collect();
    let point_loads = loads
        .point_loads
        .iter()
        .map(|pt| PointLoad3D {
            magnitude_kn: pt.magnitude_kn * gq,
            ..pt.clone()
        })
        .collect();
    let mut factored: Vec<SupportType3D> = Vec::new();
    let mut bolts = loads.bolts.clone();
    for bolt in bolts.iter_mut() {
        let pos = factored
            .iter()
            .position(|s| s.name == bolt.support_type.name);
        let idx = if let Some(i) = pos {
            i
        } else {
            let mut st = bolt.support_type.clone();
            st.tensile_kn /= ga;
            st.plate_kn /= ga;
            st.bond_strength_kn_m /= ga;
            st.pile_shear_kn /= ga;
            factored.push(st);
            factored.len() - 1
        };
        bolt.support_type = factored[idx].clone();
    }
    LoadSet3D {
        patch_loads,
        point_loads,
        bolts,
        tension_crack: loads.tension_crack,
    }
}

pub fn material_is_total_stress(mat: &Material3D) -> bool {
    mat.total_stress()
}
