//! Pore-pressure grids: scattered (x, y, z, u) samples interpolated to column bases.

use std::path::Path;

/// Interpolator over scattered pore-pressure samples `(x, y, z, u) [m, m, m, kPa]`.
#[derive(Clone, Debug)]
pub struct PorePressureGrid3D {
    pub samples: Vec<[f64; 4]>,
    pub gamma_w: f64,
    pub n_restored: usize,
    x_range: (f64, f64),
    y_range: (f64, f64),
    z_range: (f64, f64),
}

impl PorePressureGrid3D {
    pub fn new(samples: &[[f64; 4]], gamma_w: f64) -> Result<Self, String> {
        if samples.is_empty() {
            return Err("Pore-pressure grid needs at least one (x, y, z, u) sample.".into());
        }
        if samples.iter().any(|s| s.iter().any(|v| !v.is_finite())) {
            return Err("Pore-pressure grid needs finite rows of (x, y, z, u).".into());
        }
        let mut x_range = (f64::INFINITY, f64::NEG_INFINITY);
        let mut y_range = (f64::INFINITY, f64::NEG_INFINITY);
        let mut z_range = (f64::INFINITY, f64::NEG_INFINITY);
        for s in samples {
            x_range.0 = x_range.0.min(s[0]);
            x_range.1 = x_range.1.max(s[0]);
            y_range.0 = y_range.0.min(s[1]);
            y_range.1 = y_range.1.max(s[1]);
            z_range.0 = z_range.0.min(s[2]);
            z_range.1 = z_range.1.max(s[2]);
        }
        Ok(Self {
            samples: samples.to_vec(),
            gamma_w,
            n_restored: 0,
            x_range,
            y_range,
            z_range,
        })
    }

    pub fn pressure_at(&self, x: f64, y: f64, z: f64) -> f64 {
        let mut num = 0.0;
        let mut den = 0.0;
        for s in &self.samples {
            let d2 = (x - s[0]).powi(2) + (y - s[1]).powi(2) + (z - s[2]).powi(2);
            if d2 < 1e-14 {
                return s[3].max(0.0);
            }
            let w = 1.0 / d2;
            num += w * s[3];
            den += w;
        }
        if den > 0.0 {
            (num / den).max(0.0)
        } else {
            0.0
        }
    }

    pub fn coverage(&self, n: usize, inside: usize) -> f64 {
        if n == 0 {
            return 1.0;
        }
        inside as f64 / n as f64
    }

    pub fn contains(&self, x: f64, y: f64, z: f64) -> bool {
        x >= self.x_range.0
            && x <= self.x_range.1
            && y >= self.y_range.0
            && y <= self.y_range.1
            && z >= self.z_range.0
            && z <= self.z_range.1
    }

    pub fn to_list(&self) -> Vec<[f64; 4]> {
        self.samples.clone()
    }
}

/// Read `x, y, z, u` rows from a CSV / whitespace file, skipping headers and comments.
pub fn read_pore_pressure_csv(path: &Path) -> Result<Vec<[f64; 4]>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
    let mut rows = Vec::new();
    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = line
            .split(|c: char| c == ',' || c == ';' || c == '\t' || c.is_whitespace())
            .filter(|s| !s.is_empty())
            .collect();
        if parts.len() < 4 {
            continue;
        }
        let parsed: Option<Vec<f64>> = parts[..4]
            .iter()
            .map(|s| s.trim().parse::<f64>().ok())
            .collect();
        if let Some(v) = parsed {
            rows.push([v[0], v[1], v[2], v[3]]);
        }
    }
    if rows.is_empty() {
        return Err(format!(
            "'{path:?}' contains no rows of the form x, y, z, u."
        ));
    }
    Ok(rows)
}
