//! Constitutive strength models for 3D limit-equilibrium analysis.
//!
//! Every model evaluates instantaneous tangent parameters `(c_eq, tan_phi_eq)`
//! at the column-base effective normal stress, so that
//! `tau_f(sigma_n) = c_eq + sigma_n * tan_phi_eq`.

use serde::{Deserialize, Serialize};

use crate::design::DesignFactors;

pub fn model_labels() -> Vec<(&'static str, &'static str)> {
    vec![
        ("MC", "Mohr-Coulomb"),
        ("UD", "Undrained (phi = 0)"),
        ("UDG", "Undrained Depth-Dependent su(z)"),
        ("HB", "Generalized Hoek-Brown (GSI, mi, D)"),
        ("HBD", "Generalized Hoek-Brown (mb, s, a)"),
        ("BB", "Barton-Bandis Joint"),
        ("PC", "Power Curve"),
        ("PL", "Power Law"),
        ("SH", "SHANSEP"),
        ("ANISO3D", "3D Anisotropic Bedding (Dip / Dip-Direction)"),
        ("SN", "Shear / Normal Function (tabulated)"),
        ("INF", "Infinite Strength (excluded from sliding)"),
    ]
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "model", rename_all = "UPPERCASE")]
pub enum MaterialKind {
    #[serde(rename = "MC")]
    MohrCoulomb { c: f64, phi: f64 },
    #[serde(rename = "UD")]
    Undrained { su: f64 },
    #[serde(rename = "UDG")]
    UndrainedDepth {
        su_top: f64,
        su_bottom: f64,
        z_top: f64,
        z_bottom: f64,
    },
    #[serde(rename = "HB")]
    HoekBrown {
        sigma_ci: f64,
        gsi: f64,
        mi: f64,
        d: f64,
    },
    #[serde(rename = "HBD")]
    HoekBrownDirect {
        sigma_ci: f64,
        mb: f64,
        s: f64,
        a: f64,
    },
    #[serde(rename = "BB")]
    BartonBandis {
        phi_r: f64,
        jrc: f64,
        jcs: f64,
        l0: f64,
        ln: f64,
    },
    #[serde(rename = "PC")]
    PowerCurve {
        pc_a: f64,
        pc_b: f64,
        pc_c: f64,
        pc_d: f64,
        pa: f64,
    },
    #[serde(rename = "PL")]
    PowerLaw {
        coefficient: f64,
        exponent: f64,
        reference_pressure: f64,
    },
    #[serde(rename = "SH")]
    Shansep {
        s_ratio: f64,
        m_exp: f64,
        ocr: f64,
        su_min: f64,
        ocr_bottom: f64,
        z_top: f64,
        z_bottom: f64,
    },
    #[serde(rename = "ANISO3D")]
    AnisotropicBedding {
        c_mass: f64,
        phi_mass: f64,
        c_bedding: f64,
        phi_bedding: f64,
        dip_deg: f64,
        dip_dir_deg: f64,
        transition_deg: f64,
    },
    #[serde(rename = "SN")]
    ShearNormal { table: Vec<[f64; 2]> },
    #[serde(rename = "INF")]
    InfiniteStrength,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Material3D {
    pub name: String,
    pub kind: MaterialKind,
    pub gamma: f64,
    pub gamma_sat: f64,
    #[serde(default = "default_true")]
    pub use_water: bool,
    #[serde(default = "default_one")]
    pub hu: f64,
    #[serde(default)]
    pub bbar: f64,
    #[serde(default)]
    pub excess_load: bool,
    #[serde(default)]
    pub piezo: String,
    #[serde(default = "default_one")]
    pub pf_c: f64,
    #[serde(default = "default_one")]
    pub pf_tanphi: f64,
}

fn default_true() -> bool {
    true
}
fn default_one() -> f64 {
    1.0
}

impl Material3D {
    pub fn total_stress(&self) -> bool {
        matches!(
            self.kind,
            MaterialKind::Undrained { .. }
                | MaterialKind::UndrainedDepth { .. }
                | MaterialKind::Shansep { .. }
                | MaterialKind::InfiniteStrength
        )
    }
    pub fn uses_elevation(&self) -> bool {
        matches!(
            self.kind,
            MaterialKind::UndrainedDepth { .. } | MaterialKind::Shansep { .. }
        )
    }
    pub fn uses_vertical_stress(&self) -> bool {
        matches!(self.kind, MaterialKind::Shansep { .. })
    }
    pub fn uses_normal_vector(&self) -> bool {
        matches!(self.kind, MaterialKind::AnisotropicBedding { .. })
    }
    pub fn infinite_strength(&self) -> bool {
        matches!(self.kind, MaterialKind::InfiniteStrength)
    }
    pub fn is_nonlinear(&self) -> bool {
        matches!(
            self.kind,
            MaterialKind::HoekBrown { .. }
                | MaterialKind::HoekBrownDirect { .. }
                | MaterialKind::BartonBandis { .. }
                | MaterialKind::PowerCurve { .. }
                | MaterialKind::PowerLaw { .. }
                | MaterialKind::ShearNormal { .. }
        )
    }

    /// Return `(c_eq, tan_phi_eq)` arrays matching `sigma_n`.
    pub fn strength(
        &self,
        sigma_n: &[f64],
        z: Option<&[f64]>,
        sigma_v: Option<&[f64]>,
        normal: Option<&[[f64; 3]]>,
    ) -> (Vec<f64>, Vec<f64>) {
        let n = sigma_n.len();
        let mut c = vec![0.0; n];
        let mut tp = vec![0.0; n];
        match &self.kind {
            MaterialKind::MohrCoulomb { c: cc, phi } => {
                let t = phi.to_radians().tan();
                c.fill(*cc);
                tp.fill(t);
            }
            MaterialKind::Undrained { su } => {
                c.fill(*su);
            }
            MaterialKind::UndrainedDepth {
                su_top,
                su_bottom,
                z_top,
                z_bottom,
            } => {
                if z.is_none() || (z_top - z_bottom).abs() < 1e-9 {
                    c.fill(*su_top);
                } else {
                    let za = z.unwrap();
                    for i in 0..n {
                        let t = ((z_top - za[i]) / (z_top - z_bottom)).clamp(0.0, 1.0);
                        c[i] = su_top + t * (su_bottom - su_top);
                    }
                }
            }
            MaterialKind::HoekBrown {
                sigma_ci,
                gsi,
                mi,
                d,
            } => {
                let denom = 28.0 - 14.0 * d;
                let mb = mi * ((gsi - 100.0) / denom).exp();
                let s = ((gsi - 100.0) / (9.0 - 3.0 * d)).exp();
                let a = 0.5 + ((-gsi / 15.0).exp() - (-20.0f64 / 3.0).exp()) / 6.0;
                for i in 0..n {
                    let (ci, ti) = hoek_brown_tangent(sigma_n[i], *sigma_ci, mb, s, a);
                    c[i] = ci;
                    tp[i] = ti;
                }
            }
            MaterialKind::HoekBrownDirect { sigma_ci, mb, s, a } => {
                for i in 0..n {
                    let (ci, ti) = hoek_brown_tangent(sigma_n[i], *sigma_ci, *mb, *s, *a);
                    c[i] = ci;
                    tp[i] = ti;
                }
            }
            MaterialKind::BartonBandis {
                phi_r,
                jrc,
                jcs,
                l0,
                ln,
            } => {
                let ratio = ln / l0;
                let jrc_n = jrc * ratio.powf(-0.02 * jrc);
                let jcs_n = jcs * ratio.powf(-0.03 * jrc);
                let tau_fn = |sn: f64| -> f64 {
                    let s_eff = sn.clamp(1e-4, jcs_n);
                    let ang = (phi_r + jrc_n * (jcs_n / s_eff).log10()).clamp(0.0, 70.0);
                    sn * ang.to_radians().tan()
                };
                for i in 0..n {
                    let sn = sigma_n[i].max(1e-3);
                    let ds = (1e-4 * sn).max(1e-5);
                    let tau0 = tau_fn(sn);
                    let ti = ((tau_fn(sn + ds) - tau0) / ds).max(0.0);
                    tp[i] = ti;
                    c[i] = (tau0 - sn * ti).max(0.0);
                }
            }
            MaterialKind::PowerCurve {
                pc_a,
                pc_b,
                pc_c,
                pc_d,
                pa,
            } => {
                for i in 0..n {
                    let sn = sigma_n[i].max(1e-4);
                    let shifted = ((sn + pc_d) / pa).max(1e-8);
                    let tau = pc_c + pc_a * pa * shifted.powf(*pc_b);
                    let ti = pc_a * pc_b * shifted.powf(pc_b - 1.0);
                    tp[i] = ti;
                    c[i] = (tau - sn * ti).max(0.0);
                }
            }
            MaterialKind::PowerLaw {
                coefficient,
                exponent,
                reference_pressure,
            } => {
                let p = *reference_pressure;
                for i in 0..n {
                    let sn = sigma_n[i].max(1e-4);
                    let tau = coefficient * p * (sn / p).powf(*exponent);
                    let ti = coefficient * exponent * (sn / p).powf(exponent - 1.0);
                    tp[i] = ti;
                    c[i] = (tau - sn * ti).max(0.0);
                }
            }
            MaterialKind::Shansep {
                s_ratio,
                m_exp,
                ocr,
                su_min,
                ocr_bottom,
                z_top,
                z_bottom,
            } => {
                for i in 0..n {
                    let sv = sigma_v
                        .map(|v| v[i].max(0.0))
                        .unwrap_or(sigma_n[i].max(0.0));
                    let ocr_loc = if let Some(za) = z {
                        if (z_top - z_bottom).abs() > 1e-9 {
                            let t = ((z_top - za[i]) / (z_top - z_bottom)).clamp(0.0, 1.0);
                            ocr + t * (ocr_bottom - ocr)
                        } else {
                            *ocr
                        }
                    } else {
                        *ocr
                    };
                    let shansep = if ocr_loc > 0.0 {
                        s_ratio * ocr_loc.powf(*m_exp) * sv
                    } else {
                        0.0
                    };
                    c[i] = shansep.max(*su_min).max(0.0);
                }
            }
            MaterialKind::AnisotropicBedding {
                c_mass,
                phi_mass,
                c_bedding,
                phi_bedding,
                dip_deg,
                dip_dir_deg,
                transition_deg,
            } => {
                let tp_mass = phi_mass.to_radians().tan();
                let tp_bed = phi_bedding.to_radians().tan();
                if let Some(nv) = normal {
                    let dip = dip_deg.to_radians();
                    let az = dip_dir_deg.to_radians();
                    let pole = [dip.sin() * az.cos(), dip.sin() * az.sin(), dip.cos()];
                    for i in 0..n {
                        let dot = (nv[i][0] * pole[0] + nv[i][1] * pole[1] + nv[i][2] * pole[2])
                            .abs()
                            .clamp(0.0, 1.0);
                        let ang = dot.acos().to_degrees();
                        let ratio = (ang / transition_deg).clamp(0.0, 1.0);
                        let w = 0.5 * (1.0 - (std::f64::consts::PI * ratio).cos());
                        c[i] = c_bedding + w * (c_mass - c_bedding);
                        tp[i] = tp_bed + w * (tp_mass - tp_bed);
                    }
                } else {
                    c.fill(*c_mass);
                    tp.fill(tp_mass);
                }
            }
            MaterialKind::ShearNormal { table } => {
                let mut pts = table.clone();
                pts.sort_by(|a, b| a[0].partial_cmp(&b[0]).unwrap_or(std::cmp::Ordering::Equal));
                let slopes: Vec<f64> = pts
                    .windows(2)
                    .map(|w| (w[1][1] - w[0][1]) / (w[1][0] - w[0][0]))
                    .collect();
                // `Project3D::validate` rejects tables with fewer than two points.
                let rows = if slopes.is_empty() { 0 } else { n };
                for i in 0..rows {
                    let sn = sigma_n[i].max(0.0);
                    let mut seg = 0usize;
                    while seg + 1 < pts.len() && pts[seg + 1][0] <= sn {
                        seg += 1;
                    }
                    if sn < pts[0][0] {
                        c[i] = 0.0;
                        tp[i] = 0.0;
                    } else {
                        let sl = slopes[seg.min(slopes.len() - 1)];
                        let tau = pts[seg][1] + (sn - pts[seg][0]) * sl;
                        tp[i] = sl;
                        c[i] = (tau - sn * sl).max(0.0);
                    }
                }
            }
            MaterialKind::InfiniteStrength => {
                c.fill(1.0e9);
            }
        }
        (c, tp)
    }
}

fn hoek_brown_tangent(sigma_n: f64, sigma_ci: f64, mb: f64, s: f64, a: f64) -> (f64, f64) {
    let sn = sigma_n.max(1e-6);
    let mut x = (mb * sn / sigma_ci + s).max(s.max(1e-9) + 1e-9);
    for _ in 0..14 {
        let xa = x.powf(a);
        let xam1 = x.powf(a - 1.0);
        let denom = 2.0 + a * mb * xam1;
        let s3 = (x - s) * sigma_ci / mb;
        let sn_est = s3 + sigma_ci * xa / denom;
        let dnum_dx = a * xam1;
        let dden_dx = a * (a - 1.0) * mb * x.powf(a - 2.0);
        let dsn_dx = sigma_ci / mb + sigma_ci * (dnum_dx * denom - xa * dden_dx) / (denom * denom);
        let step = (sn_est - sn) / dsn_dx.max(1e-12);
        x = (x - step).max(s.max(0.0) + 1e-11);
        if (sn_est - sn).abs() < 1e-7 * sigma_ci {
            break;
        }
    }
    let xa = x.powf(a);
    let xam1 = x.powf(a - 1.0);
    let denom = 2.0 + a * mb * xam1;
    let s3 = (x - s) * sigma_ci / mb;
    let sn_exact = s3 + sigma_ci * xa / denom;
    let tau = (sn_exact - s3) * (1.0 + a * mb * xam1).sqrt();
    let h = a * mb * xam1;
    let sin_phi = h / (2.0 + h);
    let cos_phi = (1.0 - sin_phi * sin_phi).max(1e-12).sqrt();
    let tan_phi = sin_phi / cos_phi;
    let c_eq = (tau - sn_exact * tan_phi).max(0.0);
    (c_eq, tan_phi)
}

/// Serialized project material specification (all model-specific fields).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MaterialSpec3D {
    #[serde(default = "default_soil_name")]
    pub name: String,
    #[serde(default = "default_mc")]
    pub model: String,
    #[serde(default = "default_gamma")]
    pub gamma: f64,
    #[serde(default = "default_gamma_sat")]
    pub gamma_sat: f64,
    #[serde(default = "default_true")]
    pub use_sat: bool,
    #[serde(default = "default_true")]
    pub use_water: bool,
    #[serde(default = "default_one")]
    pub hu: f64,
    #[serde(default)]
    pub bbar: f64,
    #[serde(default)]
    pub excess_load: bool,
    #[serde(default)]
    pub piezo: String,
    #[serde(default = "default_color")]
    pub color: String,
    #[serde(default = "default_c")]
    pub c: f64,
    #[serde(default = "default_phi")]
    pub phi: f64,
    #[serde(default = "default_su")]
    pub su: f64,
    #[serde(default = "default_su_top")]
    pub su_top: f64,
    #[serde(default = "default_su_bottom")]
    pub su_bottom: f64,
    #[serde(default = "default_z_top", alias = "su_y_top", alias = "ocr_y_top")]
    pub z_top: f64,
    #[serde(default, alias = "su_y_bottom", alias = "ocr_y_bottom")]
    pub z_bottom: f64,
    #[serde(default = "default_sigma_ci")]
    pub sigma_ci: f64,
    #[serde(default = "default_gsi")]
    pub gsi: f64,
    #[serde(default = "default_mi")]
    pub mi: f64,
    #[serde(default)]
    pub d: f64,
    #[serde(default = "default_mb")]
    pub hb_mb: f64,
    #[serde(default = "default_hb_s")]
    pub hb_s: f64,
    #[serde(default = "default_hb_a")]
    pub hb_a: f64,
    #[serde(default = "default_bb_phir")]
    pub bb_phir: f64,
    #[serde(default = "default_bb_jrc")]
    pub bb_jrc: f64,
    #[serde(default = "default_bb_jcs")]
    pub bb_jcs: f64,
    #[serde(default = "default_bb_l0")]
    pub bb_l0: f64,
    #[serde(default = "default_bb_ln")]
    pub bb_ln: f64,
    #[serde(default = "default_pc_a")]
    pub pc_a: f64,
    #[serde(default = "default_pc_b")]
    pub pc_b: f64,
    #[serde(default)]
    pub pc_c: f64,
    #[serde(default)]
    pub pc_d: f64,
    #[serde(default = "default_coefficient")]
    pub coefficient: f64,
    #[serde(default = "default_exponent")]
    pub exponent: f64,
    #[serde(default = "default_pa")]
    pub reference_pressure: f64,
    #[serde(default = "default_shansep_s")]
    pub shansep_s: f64,
    #[serde(default = "default_shansep_m")]
    pub shansep_m: f64,
    #[serde(default = "default_one")]
    pub ocr: f64,
    #[serde(default)]
    pub shansep_su_min: f64,
    #[serde(default = "default_one")]
    pub ocr_bottom: f64,
    #[serde(default = "default_c_mass")]
    pub c_mass: f64,
    #[serde(default = "default_phi_mass")]
    pub phi_mass: f64,
    #[serde(default = "default_c_bedding")]
    pub c_bedding: f64,
    #[serde(default = "default_phi_bedding")]
    pub phi_bedding: f64,
    #[serde(default = "default_dip")]
    pub dip_deg: f64,
    #[serde(default = "default_azimuth")]
    pub dip_dir_deg: f64,
    #[serde(default = "default_transition")]
    pub transition_deg: f64,
    #[serde(default = "default_sn_table")]
    pub sn_table: Vec<[f64; 2]>,
}

fn default_soil_name() -> String {
    "Soil 1".to_string()
}
fn default_mc() -> String {
    "MC".to_string()
}
fn default_gamma() -> f64 {
    19.0
}
fn default_gamma_sat() -> f64 {
    20.0
}
fn default_color() -> String {
    "#e0b438".to_string()
}
fn default_c() -> f64 {
    10.0
}
fn default_phi() -> f64 {
    30.0
}
fn default_su() -> f64 {
    40.0
}
fn default_su_top() -> f64 {
    25.0
}
fn default_su_bottom() -> f64 {
    55.0
}
fn default_z_top() -> f64 {
    10.0
}
fn default_sigma_ci() -> f64 {
    25_000.0
}
fn default_gsi() -> f64 {
    50.0
}
fn default_mi() -> f64 {
    10.0
}
fn default_mb() -> f64 {
    1.5
}
fn default_hb_s() -> f64 {
    0.004
}
fn default_hb_a() -> f64 {
    0.506
}
fn default_bb_phir() -> f64 {
    25.0
}
fn default_bb_jrc() -> f64 {
    10.0
}
fn default_bb_jcs() -> f64 {
    50_000.0
}
fn default_bb_l0() -> f64 {
    0.1
}
fn default_bb_ln() -> f64 {
    0.1
}
fn default_pc_a() -> f64 {
    1.5
}
fn default_pc_b() -> f64 {
    0.8
}
fn default_coefficient() -> f64 {
    0.5
}
fn default_exponent() -> f64 {
    0.8
}
fn default_pa() -> f64 {
    100.0
}
fn default_shansep_s() -> f64 {
    0.22
}
fn default_shansep_m() -> f64 {
    0.8
}
fn default_c_mass() -> f64 {
    40.0
}
fn default_phi_mass() -> f64 {
    35.0
}
fn default_c_bedding() -> f64 {
    5.0
}
fn default_phi_bedding() -> f64 {
    18.0
}
fn default_dip() -> f64 {
    20.0
}
fn default_azimuth() -> f64 {
    180.0
}
fn default_transition() -> f64 {
    20.0
}
fn default_sn_table() -> Vec<[f64; 2]> {
    vec![[0.0, 0.0], [100.0, 60.0], [300.0, 150.0]]
}

impl Default for MaterialSpec3D {
    fn default() -> Self {
        Self {
            name: default_soil_name(),
            model: default_mc(),
            gamma: 19.0,
            gamma_sat: 20.0,
            use_sat: true,
            use_water: true,
            hu: 1.0,
            bbar: 0.0,
            excess_load: false,
            piezo: String::new(),
            color: default_color(),
            c: 10.0,
            phi: 30.0,
            su: 40.0,
            su_top: 25.0,
            su_bottom: 55.0,
            z_top: 10.0,
            z_bottom: 0.0,
            sigma_ci: 25_000.0,
            gsi: 50.0,
            mi: 10.0,
            d: 0.0,
            hb_mb: 1.5,
            hb_s: 0.004,
            hb_a: 0.506,
            bb_phir: 25.0,
            bb_jrc: 10.0,
            bb_jcs: 50_000.0,
            bb_l0: 0.1,
            bb_ln: 0.1,
            pc_a: 1.5,
            pc_b: 0.8,
            pc_c: 0.0,
            pc_d: 0.0,
            coefficient: 0.5,
            exponent: 0.8,
            reference_pressure: 100.0,
            shansep_s: 0.22,
            shansep_m: 0.8,
            ocr: 1.0,
            shansep_su_min: 0.0,
            ocr_bottom: 1.0,
            c_mass: 40.0,
            phi_mass: 35.0,
            c_bedding: 5.0,
            phi_bedding: 18.0,
            dip_deg: 20.0,
            dip_dir_deg: 180.0,
            transition_deg: 20.0,
            sn_table: default_sn_table(),
        }
    }
}

impl MaterialSpec3D {
    pub fn to_material(&self) -> Material3D {
        let model = self.model.as_str();
        let kind = match model {
            "MC" | "HS" => MaterialKind::MohrCoulomb {
                c: self.c,
                phi: self.phi,
            },
            "UD" => MaterialKind::Undrained { su: self.su },
            "UDG" => MaterialKind::UndrainedDepth {
                su_top: self.su_top,
                su_bottom: self.su_bottom,
                z_top: self.z_top,
                z_bottom: self.z_bottom,
            },
            "HB" => MaterialKind::HoekBrown {
                sigma_ci: self.sigma_ci,
                gsi: self.gsi,
                mi: self.mi,
                d: self.d,
            },
            "HBD" => MaterialKind::HoekBrownDirect {
                sigma_ci: self.sigma_ci,
                mb: self.hb_mb,
                s: self.hb_s,
                a: self.hb_a,
            },
            "BB" => MaterialKind::BartonBandis {
                phi_r: self.bb_phir,
                jrc: self.bb_jrc,
                jcs: self.bb_jcs,
                l0: self.bb_l0,
                ln: self.bb_ln,
            },
            "PC" => MaterialKind::PowerCurve {
                pc_a: self.pc_a,
                pc_b: self.pc_b,
                pc_c: self.pc_c,
                pc_d: self.pc_d,
                pa: self.reference_pressure,
            },
            "PL" => MaterialKind::PowerLaw {
                coefficient: self.coefficient,
                exponent: self.exponent,
                reference_pressure: self.reference_pressure,
            },
            "SH" => MaterialKind::Shansep {
                s_ratio: self.shansep_s,
                m_exp: self.shansep_m,
                ocr: self.ocr,
                su_min: self.shansep_su_min,
                ocr_bottom: self.ocr_bottom,
                z_top: self.z_top,
                z_bottom: self.z_bottom,
            },
            "ANISO3D" => MaterialKind::AnisotropicBedding {
                c_mass: self.c_mass,
                phi_mass: self.phi_mass,
                c_bedding: self.c_bedding,
                phi_bedding: self.phi_bedding,
                dip_deg: self.dip_deg,
                dip_dir_deg: self.dip_dir_deg,
                transition_deg: self.transition_deg,
            },
            "SN" => MaterialKind::ShearNormal {
                table: self.sn_table.clone(),
            },
            "INF" => MaterialKind::InfiniteStrength,
            "CN" => {
                // Nonlinear rock-mass curve mapped to a power curve.
                let sc: f64 = 10_000.0;
                let ca: f64 = 0.6;
                let cn: f64 = 0.75;
                MaterialKind::PowerCurve {
                    pc_a: ca * (sc / 100.0).powf(1.0 - cn),
                    pc_b: cn,
                    pc_c: 0.0,
                    pc_d: 100.0,
                    pa: 100.0,
                }
            }
            "SS" => {
                let mc: f64 = 1.25;
                let sin_phi = 3.0 * mc / (6.0 + mc);
                let phi_cs = sin_phi.clamp(0.0, 0.98).asin().to_degrees();
                MaterialKind::MohrCoulomb {
                    c: 0.0,
                    phi: phi_cs,
                }
            }
            _ => MaterialKind::MohrCoulomb {
                c: self.c,
                phi: self.phi,
            },
        };
        Material3D {
            name: self.name.clone(),
            kind,
            gamma: self.gamma,
            gamma_sat: if self.use_sat {
                self.gamma_sat
            } else {
                self.gamma
            },
            use_water: self.use_water,
            hu: self.hu,
            bbar: self.bbar,
            excess_load: self.excess_load,
            piezo: self.piezo.clone(),
            pf_c: 1.0,
            pf_tanphi: 1.0,
        }
    }
}

pub fn apply_design_to_materials(
    mut materials: Vec<Material3D>,
    design: &DesignFactors,
) -> Vec<Material3D> {
    if !design.active() {
        return materials;
    }
    for mat in materials.iter_mut() {
        mat.gamma *= design.permanent_action;
        mat.gamma_sat *= design.permanent_action;
        let strength_factor = if mat.total_stress() {
            design.undrained
        } else {
            design.cohesion
        };
        mat.pf_c = strength_factor * design.earth_resistance;
        mat.pf_tanphi = design.friction * design.earth_resistance;
    }
    materials
}
