//! 3D steady-state anisotropic seepage solver (Laplace head field).

use serde::{Deserialize, Serialize};

use crate::geometry::terrain::{HorizonSurface, SlopeModel3D};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SeepageBC3D {
    #[serde(default)]
    pub head_xmin: Option<f64>,
    #[serde(default)]
    pub head_xmax: Option<f64>,
    #[serde(default = "one")]
    pub kx: f64,
    #[serde(default = "one")]
    pub ky: f64,
    #[serde(default = "one")]
    pub kz: f64,
    #[serde(default = "default_nx")]
    pub nx: usize,
    #[serde(default = "default_ny")]
    pub ny: usize,
    #[serde(default = "default_nz")]
    pub nz: usize,
}

fn one() -> f64 {
    1.0
}
fn default_nx() -> usize {
    30
}
fn default_ny() -> usize {
    22
}
fn default_nz() -> usize {
    18
}

impl Default for SeepageBC3D {
    fn default() -> Self {
        Self {
            head_xmin: None,
            head_xmax: None,
            kx: 1.0,
            ky: 1.0,
            kz: 1.0,
            nx: 30,
            ny: 22,
            nz: 18,
        }
    }
}

#[derive(Clone, Debug)]
pub struct SeepageGrid3D {
    pub x_coords: Vec<f64>,
    pub y_coords: Vec<f64>,
    pub z_coords: Vec<f64>,
    /// total_head[i][j][k]
    pub total_head: Vec<Vec<Vec<f64>>>,
    pub gamma_w: f64,
}

impl SeepageGrid3D {
    pub fn head_at(&self, x: f64, y: f64, z: f64) -> f64 {
        let nx = self.x_coords.len();
        let ny = self.y_coords.len();
        let nz = self.z_coords.len();
        if nx < 2 || ny < 2 || nz < 2 {
            return f64::NAN;
        }
        let xc = x.clamp(self.x_coords[0], self.x_coords[nx - 1]);
        let yc = y.clamp(self.y_coords[0], self.y_coords[ny - 1]);
        let zc = z.clamp(self.z_coords[0], self.z_coords[nz - 1]);
        let mut i = 0usize;
        while i + 1 < nx && self.x_coords[i + 1] <= xc {
            i += 1;
        }
        let i1 = (i + 1).min(nx - 1);
        let mut j = 0usize;
        while j + 1 < ny && self.y_coords[j + 1] <= yc {
            j += 1;
        }
        let j1 = (j + 1).min(ny - 1);
        let mut k = 0usize;
        while k + 1 < nz && self.z_coords[k + 1] <= zc {
            k += 1;
        }
        let k1 = (k + 1).min(nz - 1);
        let tx = if i1 > i {
            (xc - self.x_coords[i]) / (self.x_coords[i1] - self.x_coords[i])
        } else {
            0.0
        };
        let ty = if j1 > j {
            (yc - self.y_coords[j]) / (self.y_coords[j1] - self.y_coords[j])
        } else {
            0.0
        };
        let tz = if k1 > k {
            (zc - self.z_coords[k]) / (self.z_coords[k1] - self.z_coords[k])
        } else {
            0.0
        };
        let mut value = 0.0;
        for (di, wi) in [(0usize, 1.0 - tx), (1, tx)] {
            for (dj, wj) in [(0usize, 1.0 - ty), (1, ty)] {
                for (dk, wk) in [(0usize, 1.0 - tz), (1, tz)] {
                    value += wi
                        * wj
                        * wk
                        * self.total_head[(i + di).min(nx - 1)][(j + dj).min(ny - 1)]
                            [(k + dk).min(nz - 1)];
                }
            }
        }
        value
    }

    pub fn pore_pressure_at(&self, x: f64, y: f64, z: f64) -> f64 {
        let h = self.head_at(x, y, z);
        self.gamma_w * (h - z).max(0.0)
    }

    pub fn phreatic_horizon(&self, name: &str) -> HorizonSurface {
        let nx = self.x_coords.len();
        let ny = self.y_coords.len();
        let nz = self.z_coords.len();
        let mut z_wt = vec![vec![0.0; ny]; nx];
        for i in 0..nx {
            for j in 0..ny {
                let p_head: Vec<f64> = (0..nz)
                    .map(|k| self.total_head[i][j][k] - self.z_coords[k])
                    .collect();
                let mut z_cross = self.z_coords[0];
                if p_head[0] > 0.0 {
                    if p_head[nz - 1] >= 0.0 {
                        z_cross = self.z_coords[nz - 1];
                    } else {
                        for k in 0..nz - 1 {
                            if p_head[k] >= 0.0 && p_head[k + 1] < 0.0 {
                                let denom = p_head[k] - p_head[k + 1];
                                let frac = if denom.abs() > 1e-12 {
                                    p_head[k] / denom
                                } else {
                                    0.5
                                };
                                z_cross = self.z_coords[k]
                                    + frac * (self.z_coords[k + 1] - self.z_coords[k]);
                            }
                        }
                    }
                }
                z_wt[i][j] = z_cross;
            }
        }
        HorizonSurface::from_grid(self.x_coords.clone(), self.y_coords.clone(), z_wt, name)
    }
}

/// Solve the anisotropic steady-state Laplace equation with an atmospheric seepage face.
pub fn solve_seepage_3d(
    model: &SlopeModel3D,
    bc: Option<&SeepageBC3D>,
    gamma_w: f64,
) -> SeepageGrid3D {
    let cfg = bc.cloned().unwrap_or_default();
    let nx = cfg.nx.max(6);
    let ny = cfg.ny.max(4);
    let nz = cfg.nz.max(6);
    let kx = cfg.kx.max(1e-9);
    let ky = cfg.ky.max(1e-9);
    let kz = cfg.kz.max(1e-9);

    let xs: Vec<f64> = (0..nx)
        .map(|i| model.x_min + (model.x_max - model.x_min) * i as f64 / (nx - 1) as f64)
        .collect();
    let ys: Vec<f64> = (0..ny)
        .map(|i| model.y_min + (model.y_max - model.y_min) * i as f64 / (ny - 1) as f64)
        .collect();
    let mut zg = vec![vec![0.0; ny]; nx];
    let mut z_top_max = f64::NEG_INFINITY;
    for i in 0..nx {
        for j in 0..ny {
            zg[i][j] = model.ground_z(xs[i], ys[j]);
            z_top_max = z_top_max.max(zg[i][j]);
        }
    }
    let zs: Vec<f64> = (0..nz)
        .map(|i| model.z_min + (z_top_max - model.z_min) * i as f64 / (nz - 1) as f64)
        .collect();

    let dx = (xs[1] - xs[0]).max(1e-6);
    let dy = if ny > 1 {
        (ys[1] - ys[0]).max(1e-6)
    } else {
        1.0
    };
    let dz = (zs[1] - zs[0]).max(1e-6);
    let wx = kx / (dx * dx);
    let wy = if ny > 1 { ky / (dy * dy) } else { 0.0 };
    let wz = kz / (dz * dz);

    let mut h_xmin = cfg.head_xmin;
    let mut h_xmax = cfg.head_xmax;
    if h_xmin.is_none() && h_xmax.is_none() {
        let z_left = zg[0].iter().sum::<f64>() / ny as f64;
        let z_right = zg[nx - 1].iter().sum::<f64>() / ny as f64;
        if z_right >= z_left {
            h_xmin = Some(z_left);
            h_xmax = Some(z_left + 0.80 * (z_right - z_left));
        } else {
            h_xmax = Some(z_right);
            h_xmin = Some(z_right + 0.80 * (z_left - z_right));
        }
    }

    let mut k_top = vec![vec![0usize; ny]; nx];
    for i in 0..nx {
        for j in 0..ny {
            let mut last = 0usize;
            for k in 0..nz {
                if zs[k] <= zg[i][j] + 1e-6 {
                    last = k;
                }
            }
            k_top[i][j] = last;
        }
    }
    let _nid = |i: usize, j: usize, k: usize| (i * ny + j) * nz + k;
    let _n_nodes = nx * ny * nz;
    let mut seep_clamped = vec![vec![false; ny]; nx];
    let mut head = vec![vec![vec![0.0; nz]; ny]; nx];

    // Start from a head varying linearly between the two end conditions.
    let left = h_xmin.or(h_xmax).unwrap_or(model.z_min);
    let right = h_xmax.or(h_xmin).unwrap_or(model.z_min);
    for i in 0..nx {
        for j in 0..ny {
            let guess = left + (right - left) * i as f64 / (nx - 1) as f64;
            head[i][j].fill(guess.min(zg[i][j]));
        }
    }

    // Gauss-Seidel SOR on the 7-point stencil.
    for _outer in 0..5 {
        let mut h = head.clone();
        for _sweep in 0..5000 {
            let mut max_delta = 0.0f64;
            for i in 0..nx {
                for j in 0..ny {
                    let kt = k_top[i][j];
                    for k in 0..nz {
                        if k > kt {
                            h[i][j][k] = h[i][j][kt];
                            continue;
                        }
                        // Fixed heads. Their first assignment counts as a change,
                        // or a sweep that only imposed them would look converged.
                        let fixed = if i == 0 && h_xmin.is_some() {
                            h_xmin.map(|hb| hb.min(zg[i][j]))
                        } else if i == nx - 1 && h_xmax.is_some() {
                            h_xmax.map(|hb| hb.min(zg[i][j]))
                        } else {
                            (k == kt && seep_clamped[i][j]).then_some(zg[i][j])
                        };
                        if let Some(value) = fixed {
                            max_delta = max_delta.max((value - h[i][j][k]).abs());
                            h[i][j][k] = value;
                            continue;
                        }
                        let mut diag = 0.0;
                        let mut sum = 0.0;
                        for ni in [i.wrapping_sub(1), i + 1] {
                            if ni < nx && k <= k_top[ni][j] {
                                sum += wx * h[ni][j][k];
                                diag += wx;
                            }
                        }
                        if ny > 1 {
                            for nj in [j.wrapping_sub(1), j + 1] {
                                if nj < ny && k <= k_top[i][nj] {
                                    sum += wy * h[i][nj][k];
                                    diag += wy;
                                }
                            }
                        }
                        if k > 0 {
                            sum += wz * h[i][j][k - 1];
                            diag += wz;
                        }
                        if k < kt {
                            sum += wz * h[i][j][k + 1];
                            diag += wz;
                        }
                        let new_val = if diag <= 0.0 { zg[i][j] } else { sum / diag };
                        let old = h[i][j][k];
                        h[i][j][k] = old + 1.6 * (new_val - old);
                        max_delta = max_delta.max((h[i][j][k] - old).abs());
                    }
                }
            }
            if max_delta < 1e-7 {
                break;
            }
        }
        head = h;
        let mut newly = false;
        for i in 1..nx - 1 {
            for j in 0..ny {
                let kt = k_top[i][j];
                if !seep_clamped[i][j] && head[i][j][kt] > zg[i][j] + 1e-3 {
                    seep_clamped[i][j] = true;
                    newly = true;
                }
            }
        }
        if !newly {
            break;
        }
    }

    SeepageGrid3D {
        x_coords: xs,
        y_coords: ys,
        z_coords: zs,
        total_head: head,
        gamma_w,
    }
}
