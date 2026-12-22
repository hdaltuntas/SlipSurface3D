//! 3D CAD, GIS and mesh exchange: OBJ, STL, ESRI ASCII DEM, XYZ/CSV, and DXF.

use std::collections::HashMap;
use std::path::Path;

use crate::geometry::surfaces::{MeshData, MeshSurface, SlipSurface};
use crate::geometry::terrain::{HorizonSurface, SlopeModel3D};

fn triangles_of(mesh: &MeshData) -> Vec<[[f64; 3]; 3]> {
    mesh.triangles
        .iter()
        .filter_map(|t| {
            if t[0] < mesh.vertices.len()
                && t[1] < mesh.vertices.len()
                && t[2] < mesh.vertices.len()
            {
                Some([
                    mesh.vertices[t[0]],
                    mesh.vertices[t[1]],
                    mesh.vertices[t[2]],
                ])
            } else {
                None
            }
        })
        .collect()
}

pub fn export_obj_mesh(path: &Path, meshes: &[(&str, MeshData)]) -> Result<(), String> {
    let mut lines = vec!["# SlipSurfaceIQ-3D Wavefront OBJ Export".to_string()];
    let mut offset = 1usize;
    for (name, mesh) in meshes {
        if mesh.vertices.is_empty() || mesh.triangles.is_empty() {
            continue;
        }
        let safe: String = name
            .chars()
            .map(|c| {
                if c.is_alphanumeric() || c == '_' || c == '-' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        lines.push(format!("g {safe}"));
        for v in &mesh.vertices {
            lines.push(format!("v {:.6} {:.6} {:.6}", v[0], v[1], v[2]));
        }
        for t in &mesh.triangles {
            lines.push(format!(
                "f {} {} {}",
                t[0] + offset,
                t[1] + offset,
                t[2] + offset
            ));
        }
        offset += mesh.vertices.len();
    }
    std::fs::write(path, lines.join("\n") + "\n").map_err(|e| e.to_string())
}

pub fn import_obj_vertices(path: &Path) -> Result<Vec<[f64; 3]>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
    let mut pts = Vec::new();
    for raw in text.lines() {
        let line = raw.trim();
        if let Some(rest) = line.strip_prefix("v ") {
            let parts: Vec<&str> = rest.split_whitespace().collect();
            if parts.len() >= 3 {
                if let (Ok(x), Ok(y), Ok(z)) = (
                    parts[0].parse::<f64>(),
                    parts[1].parse::<f64>(),
                    parts[2].parse::<f64>(),
                ) {
                    pts.push([x, y, z]);
                }
            }
        }
    }
    if pts.len() < 3 {
        return Err(format!(
            "OBJ file '{path:?}' contains fewer than 3 vertices."
        ));
    }
    Ok(pts)
}

pub fn import_obj_horizon(path: &Path, name: &str) -> Result<HorizonSurface, String> {
    Ok(HorizonSurface::from_scattered(
        import_obj_vertices(path)?,
        name,
    ))
}

pub fn import_obj_slip_surface(path: &Path) -> Result<SlipSurface, String> {
    let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
    let mut verts = Vec::new();
    let mut faces: Vec<[usize; 3]> = Vec::new();
    for raw in text.lines() {
        let line = raw.trim();
        if let Some(rest) = line.strip_prefix("v ") {
            let parts: Vec<&str> = rest.split_whitespace().collect();
            if parts.len() >= 3 {
                if let (Ok(x), Ok(y), Ok(z)) = (
                    parts[0].parse::<f64>(),
                    parts[1].parse::<f64>(),
                    parts[2].parse::<f64>(),
                ) {
                    verts.push([x, y, z]);
                }
            }
        } else if let Some(rest) = line.strip_prefix("f ") {
            let idx: Vec<usize> = rest
                .split_whitespace()
                .filter_map(|p| p.split('/').next().and_then(|s| s.parse::<i64>().ok()))
                .filter_map(|v| if v > 0 { Some((v - 1) as usize) } else { None })
                .collect();
            if idx.len() >= 3 {
                for k in 1..idx.len() - 1 {
                    faces.push([idx[0], idx[k], idx[k + 1]]);
                }
            }
        }
    }
    if verts.len() < 3 {
        return Err(format!(
            "OBJ file '{path:?}' contains fewer than 3 vertices."
        ));
    }
    Ok(SlipSurface::Mesh(MeshSurface::new(
        verts,
        if faces.is_empty() { None } else { Some(faces) },
    )))
}

pub fn export_stl_mesh(
    path: &Path,
    meshes: &[(&str, MeshData)],
    binary: bool,
) -> Result<(), String> {
    let mut tris: Vec<[[f64; 3]; 3]> = Vec::new();
    for (_, mesh) in meshes {
        tris.extend(triangles_of(mesh));
    }
    if binary {
        let mut out = Vec::with_capacity(84 + 50 * tris.len());
        let header = b"SlipSurfaceIQ-3D Binary STL Export";
        let mut hdr = [0u8; 80];
        hdr[..header.len()].copy_from_slice(header);
        out.extend_from_slice(&hdr);
        out.extend_from_slice(&(tris.len() as u32).to_le_bytes());
        for tri in &tris {
            let e1 = [
                tri[1][0] - tri[0][0],
                tri[1][1] - tri[0][1],
                tri[1][2] - tri[0][2],
            ];
            let e2 = [
                tri[2][0] - tri[0][0],
                tri[2][1] - tri[0][1],
                tri[2][2] - tri[0][2],
            ];
            let mut n = [
                e1[1] * e2[2] - e1[2] * e2[1],
                e1[2] * e2[0] - e1[0] * e2[2],
                e1[0] * e2[1] - e1[1] * e2[0],
            ];
            let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            if len > 1e-12 {
                for v in n.iter_mut() {
                    *v /= len;
                }
            }
            for v in &n {
                out.extend_from_slice(&(*v as f32).to_le_bytes());
            }
            for v in tri {
                for c in v {
                    out.extend_from_slice(&(*c as f32).to_le_bytes());
                }
            }
            out.extend_from_slice(&0u16.to_le_bytes());
        }
        std::fs::write(path, out).map_err(|e| e.to_string())
    } else {
        let mut lines = vec!["solid SlipSurface3D".to_string()];
        for tri in &tris {
            let e1 = [
                tri[1][0] - tri[0][0],
                tri[1][1] - tri[0][1],
                tri[1][2] - tri[0][2],
            ];
            let e2 = [
                tri[2][0] - tri[0][0],
                tri[2][1] - tri[0][1],
                tri[2][2] - tri[0][2],
            ];
            let n = [
                e1[1] * e2[2] - e1[2] * e2[1],
                e1[2] * e2[0] - e1[0] * e2[2],
                e1[0] * e2[1] - e1[1] * e2[0],
            ];
            let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-12);
            lines.push(format!(
                "  facet normal {:.6e} {:.6e} {:.6e}",
                n[0] / len,
                n[1] / len,
                n[2] / len
            ));
            lines.push("    outer loop".into());
            for v in tri {
                lines.push(format!(
                    "      vertex {:.6e} {:.6e} {:.6e}",
                    v[0], v[1], v[2]
                ));
            }
            lines.push("    endloop".into());
            lines.push("  endfacet".into());
        }
        lines.push("endsolid SlipSurface3D".into());
        std::fs::write(path, lines.join("\n") + "\n").map_err(|e| e.to_string())
    }
}

pub fn import_stl_vertices(path: &Path) -> Result<Vec<[f64; 3]>, String> {
    let raw = std::fs::read(path).map_err(|e| e.to_string())?;
    if raw.len() >= 84 {
        let n = u32::from_le_bytes([raw[80], raw[81], raw[82], raw[83]]) as usize;
        let expected = 84 + 50 * n;
        let is_ascii = raw.len() >= 5
            && raw[..5].eq_ignore_ascii_case(b"solid")
            && raw[..raw.len().min(512)]
                .windows(5)
                .any(|w| w.eq_ignore_ascii_case(b"facet"));
        if raw.len() == expected && n > 0 && !is_ascii {
            let mut pts = Vec::with_capacity(3 * n);
            for k in 0..n {
                let off = 84 + 50 * k + 12;
                for v in 0..3 {
                    let o = off + v * 12;
                    let x = f32::from_le_bytes([raw[o], raw[o + 1], raw[o + 2], raw[o + 3]]) as f64;
                    let y =
                        f32::from_le_bytes([raw[o + 4], raw[o + 5], raw[o + 6], raw[o + 7]]) as f64;
                    let z = f32::from_le_bytes([raw[o + 8], raw[o + 9], raw[o + 10], raw[o + 11]])
                        as f64;
                    pts.push([x, y, z]);
                }
            }
            let mut uniq: HashMap<(i64, i64, i64), [f64; 3]> = HashMap::new();
            for p in pts {
                uniq.entry((
                    (p[0] * 1e6).round() as i64,
                    (p[1] * 1e6).round() as i64,
                    (p[2] * 1e6).round() as i64,
                ))
                .or_insert(p);
            }
            let mut out: Vec<[f64; 3]> = uniq.into_values().collect();
            out.sort_by(|a, b| {
                a[0].partial_cmp(&b[0])
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then(a[1].partial_cmp(&b[1]).unwrap_or(std::cmp::Ordering::Equal))
                    .then(a[2].partial_cmp(&b[2]).unwrap_or(std::cmp::Ordering::Equal))
            });
            if out.len() < 3 {
                return Err(format!(
                    "Binary STL '{path:?}' contains fewer than 3 unique vertices."
                ));
            }
            return Ok(out);
        }
    }
    let text = String::from_utf8_lossy(&raw);
    let mut pts = Vec::new();
    for line in text.lines() {
        let s = line.trim();
        if s.to_ascii_lowercase().starts_with("vertex") {
            let parts: Vec<&str> = s.split_whitespace().collect();
            if parts.len() >= 4 {
                if let (Ok(x), Ok(y), Ok(z)) = (
                    parts[1].parse::<f64>(),
                    parts[2].parse::<f64>(),
                    parts[3].parse::<f64>(),
                ) {
                    pts.push([x, y, z]);
                }
            }
        }
    }
    if pts.len() < 3 {
        return Err(format!(
            "STL file '{path:?}' contains fewer than 3 vertices."
        ));
    }
    Ok(pts)
}

pub fn import_stl_slip_surface(path: &Path) -> Result<SlipSurface, String> {
    let raw = std::fs::read(path).map_err(|e| e.to_string())?;
    let mut verts = Vec::new();
    let mut faces = Vec::new();
    if raw.len() >= 84 {
        let n = u32::from_le_bytes([raw[80], raw[81], raw[82], raw[83]]) as usize;
        if raw.len() == 84 + 50 * n && n > 0 {
            let mut map: HashMap<(i64, i64, i64), usize> = HashMap::new();
            for k in 0..n {
                let off = 84 + 50 * k + 12;
                let mut idx = [0usize; 3];
                for v in 0..3 {
                    let o = off + v * 12;
                    let p = [
                        f32::from_le_bytes([raw[o], raw[o + 1], raw[o + 2], raw[o + 3]]) as f64,
                        f32::from_le_bytes([raw[o + 4], raw[o + 5], raw[o + 6], raw[o + 7]]) as f64,
                        f32::from_le_bytes([raw[o + 8], raw[o + 9], raw[o + 10], raw[o + 11]])
                            as f64,
                    ];
                    let key = (
                        (p[0] * 1e6).round() as i64,
                        (p[1] * 1e6).round() as i64,
                        (p[2] * 1e6).round() as i64,
                    );
                    let next = verts.len();
                    let id = *map.entry(key).or_insert(next);
                    if id == next {
                        verts.push(p);
                    }
                    idx[v] = id;
                }
                faces.push(idx);
            }
            return Ok(SlipSurface::Mesh(MeshSurface::new(verts, Some(faces))));
        }
    }
    let text = String::from_utf8_lossy(&raw);
    let mut current: Vec<[f64; 3]> = Vec::new();
    for line in text.lines() {
        let s = line.trim();
        if s.to_ascii_lowercase().starts_with("vertex") {
            let parts: Vec<&str> = s.split_whitespace().collect();
            if parts.len() >= 4 {
                if let (Ok(x), Ok(y), Ok(z)) = (
                    parts[1].parse::<f64>(),
                    parts[2].parse::<f64>(),
                    parts[3].parse::<f64>(),
                ) {
                    current.push([x, y, z]);
                }
            }
        } else if s.to_ascii_lowercase().starts_with("endfacet") {
            if current.len() == 3 {
                verts.extend_from_slice(&current);
                let n = verts.len();
                faces.push([n - 3, n - 2, n - 1]);
            }
            current.clear();
        }
    }
    if verts.is_empty() {
        return Err(format!("STL file '{path:?}' contains no triangles."));
    }
    Ok(SlipSurface::Mesh(MeshSurface::new(verts, Some(faces))))
}

fn points_to_horizon(pts: &[[f64; 3]], name: &str, max_rbf_pts: usize) -> HorizonSurface {
    if pts.len() <= max_rbf_pts {
        return HorizonSurface::from_scattered(pts.to_vec(), name);
    }
    let x0 = pts.iter().map(|p| p[0]).fold(f64::INFINITY, f64::min);
    let x1 = pts.iter().map(|p| p[0]).fold(f64::NEG_INFINITY, f64::max);
    let y0 = pts.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min);
    let y1 = pts.iter().map(|p| p[1]).fold(f64::NEG_INFINITY, f64::max);
    let nx = 64usize;
    let ny = 64usize;
    let xs: Vec<f64> = (0..nx)
        .map(|i| x0 + (x1 - x0) * i as f64 / (nx - 1) as f64)
        .collect();
    let ys: Vec<f64> = (0..ny)
        .map(|i| y0 + (y1 - y0) * i as f64 / (ny - 1) as f64)
        .collect();
    // Each point belongs to its nearest grid node.
    let node = |v: f64, lo: f64, hi: f64, n: usize| {
        (((v - lo) / (hi - lo).max(1e-12) * (n - 1) as f64).round() as usize).min(n - 1)
    };
    let mut sum = vec![vec![[0.0; 3]; ny]; nx];
    let mut cnt = vec![vec![0usize; ny]; nx];
    for p in pts {
        let ix = node(p[0], x0, x1, nx);
        let iy = node(p[1], y0, y1, ny);
        for d in 0..3 {
            sum[ix][iy][d] += p[d];
        }
        cnt[ix][iy] += 1;
    }
    let populated = cnt.iter().flatten().filter(|&&c| c > 0).count();
    if populated == nx * ny {
        let z: Vec<Vec<f64>> = (0..nx)
            .map(|i| (0..ny).map(|j| sum[i][j][2] / cnt[i][j] as f64).collect())
            .collect();
        return HorizonSurface::from_grid(xs, ys, z, name);
    }
    // Sparse data: keep the mean position of each bin, not the node position.
    let mut sub = Vec::new();
    for i in 0..nx {
        for j in 0..ny {
            if cnt[i][j] > 0 {
                sub.push(sum[i][j].map(|v| v / cnt[i][j] as f64));
            }
        }
    }
    HorizonSurface::from_scattered(sub, name)
}

pub fn import_stl_horizon(path: &Path, name: &str) -> Result<HorizonSurface, String> {
    Ok(points_to_horizon(&import_stl_vertices(path)?, name, 800))
}

pub fn export_esri_ascii_dem(
    path: &Path,
    horizon: &HorizonSurface,
    x_bounds: (f64, f64),
    y_bounds: (f64, f64),
    cellsize: f64,
    nodata: f64,
) -> Result<(), String> {
    if cellsize <= 0.0 {
        return Err("DEM cellsize must be strictly positive.".into());
    }
    let ncols = (((x_bounds.1 - x_bounds.0) / cellsize).round() as usize + 1).max(2);
    let nrows = (((y_bounds.1 - y_bounds.0) / cellsize).round() as usize + 1).max(2);
    let xs: Vec<f64> = (0..ncols)
        .map(|i| x_bounds.0 + i as f64 * cellsize)
        .collect();
    let ys: Vec<f64> = (0..nrows)
        .map(|i| y_bounds.0 + i as f64 * cellsize)
        .collect();
    let mut lines = vec![
        format!("ncols         {ncols}"),
        format!("nrows         {nrows}"),
        format!("xllcenter     {:.6}", x_bounds.0),
        format!("yllcenter     {:.6}", y_bounds.0),
        format!("cellsize      {:.6}", cellsize),
        format!("NODATA_value  {:.6}", nodata),
    ];
    for r in (0..nrows).rev() {
        let row: Vec<String> = (0..ncols)
            .map(|c| {
                let z = horizon.z_at(xs[c], ys[r]);
                format!("{:.4}", if z.is_finite() { z } else { nodata })
            })
            .collect();
        lines.push(row.join(" "));
    }
    std::fs::write(path, lines.join("\n") + "\n").map_err(|e| e.to_string())
}

pub fn import_esri_ascii_dem(path: &Path, name: &str) -> Result<HorizonSurface, String> {
    let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
    let lines: Vec<&str> = text
        .lines()
        .map(|l| l.trim())
        .filter(|l| !l.is_empty())
        .collect();
    let mut header: HashMap<String, f64> = HashMap::new();
    let mut idx = 0usize;
    while idx < lines.len() {
        let parts: Vec<&str> = lines[idx].split_whitespace().collect();
        if parts.len() == 2 {
            let key = parts[0].to_lowercase();
            if [
                "ncols",
                "nrows",
                "xllcorner",
                "yllcorner",
                "xllcenter",
                "yllcenter",
                "cellsize",
                "dx",
                "dy",
                "nodata_value",
            ]
            .contains(&key.as_str())
            {
                if let Ok(v) = parts[1].parse::<f64>() {
                    header.insert(key, v);
                    idx += 1;
                    continue;
                }
            }
        }
        break;
    }
    let ncols = header.get("ncols").copied().unwrap_or(0.0) as usize;
    let nrows = header.get("nrows").copied().unwrap_or(0.0) as usize;
    if ncols < 2 || nrows < 2 {
        return Err(format!("Invalid ESRI ASCII DEM header in '{path:?}'."));
    }
    let cellsize = header
        .get("cellsize")
        .or_else(|| header.get("dx"))
        .copied()
        .unwrap_or(1.0);
    let nodata = header.get("nodata_value").copied().unwrap_or(-9999.0);
    let x0 = if let Some(v) = header.get("xllcenter") {
        *v
    } else {
        header.get("xllcorner").copied().unwrap_or(0.0) + 0.5 * cellsize
    };
    let y0 = if let Some(v) = header.get("yllcenter") {
        *v
    } else {
        header.get("yllcorner").copied().unwrap_or(0.0) + 0.5 * cellsize
    };
    let vals: Vec<f64> = lines[idx..]
        .iter()
        .flat_map(|l| l.split_whitespace())
        .filter_map(|s| s.parse::<f64>().ok())
        .collect();
    if vals.len() < ncols * nrows {
        return Err(format!(
            "ESRI ASCII DEM '{path:?}' has fewer data values than ncols * nrows."
        ));
    }
    let mut z = vec![vec![0.0; nrows]; ncols];
    for r in 0..nrows {
        for c in 0..ncols {
            let v = vals[r * ncols + c];
            z[c][nrows - 1 - r] = v;
        }
    }
    let mask: Vec<Vec<bool>> = z
        .iter()
        .map(|row| {
            row.iter()
                .map(|v| (*v - nodata).abs() < 1e-6 || !v.is_finite())
                .collect()
        })
        .collect();
    let mut valid_sum = 0.0;
    for i in 0..z.len() {
        for j in 0..z[i].len() {
            if !mask[i][j] {
                valid_sum += z[i][j];
            }
        }
    }
    let valid_count = mask.iter().flatten().filter(|&&m| !m).count().max(1);
    let fill = valid_sum / valid_count as f64;
    for i in 0..ncols {
        for j in 0..nrows {
            if mask[i][j] {
                z[i][j] = fill;
            }
        }
    }
    let xs: Vec<f64> = (0..ncols).map(|i| x0 + i as f64 * cellsize).collect();
    let ys: Vec<f64> = (0..nrows).map(|i| y0 + i as f64 * cellsize).collect();
    Ok(HorizonSurface::from_grid(xs, ys, z, name))
}

pub fn export_xyz_csv_horizon(
    path: &Path,
    horizon: &HorizonSurface,
    x_bounds: (f64, f64),
    y_bounds: (f64, f64),
    nx: usize,
    ny: usize,
) -> Result<(), String> {
    let xs: Vec<f64> = (0..nx.max(2))
        .map(|i| x_bounds.0 + (x_bounds.1 - x_bounds.0) * i as f64 / (nx.max(2) - 1) as f64)
        .collect();
    let ys: Vec<f64> = (0..ny.max(2))
        .map(|i| y_bounds.0 + (y_bounds.1 - y_bounds.0) * i as f64 / (ny.max(2) - 1) as f64)
        .collect();
    let mut lines = vec!["x,y,z".to_string()];
    for &x in &xs {
        for &y in &ys {
            let z = horizon.z_at(x, y);
            if z.is_finite() {
                lines.push(format!("{x:.6},{y:.6},{z:.6}"));
            }
        }
    }
    std::fs::write(path, lines.join("\n") + "\n").map_err(|e| e.to_string())
}

pub fn import_xyz_csv_vertices(path: &Path) -> Result<Vec<[f64; 3]>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
    let mut pts = Vec::new();
    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = line
            .split(|c: char| c == ',' || c == ';' || c.is_whitespace())
            .filter(|s| !s.is_empty())
            .collect();
        if parts.len() < 3 {
            continue;
        }
        if let (Ok(x), Ok(y), Ok(z)) = (
            parts[0].parse::<f64>(),
            parts[1].parse::<f64>(),
            parts[2].parse::<f64>(),
        ) {
            pts.push([x, y, z]);
        }
    }
    if pts.len() < 3 {
        return Err(format!(
            "XYZ/CSV file '{path:?}' contains fewer than 3 valid (x, y, z) points."
        ));
    }
    Ok(pts)
}

pub fn import_xyz_csv_horizon(path: &Path, name: &str) -> Result<HorizonSurface, String> {
    Ok(points_to_horizon(
        &import_xyz_csv_vertices(path)?,
        name,
        800,
    ))
}

pub fn import_xyz_csv_slip_surface(path: &Path) -> Result<SlipSurface, String> {
    Ok(SlipSurface::Mesh(MeshSurface::new(
        import_xyz_csv_vertices(path)?,
        None,
    )))
}

pub fn import_horizon_file(path: &Path, name: Option<&str>) -> Result<HorizonSurface, String> {
    let label = name.map(|s| s.to_string()).unwrap_or_else(|| {
        path.file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("Horizon")
            .to_string()
    });
    match path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_lowercase()
        .as_str()
    {
        "obj" => import_obj_horizon(path, &label),
        "stl" => import_stl_horizon(path, &label),
        "asc" => import_esri_ascii_dem(path, &label),
        "csv" | "xyz" | "txt" => import_xyz_csv_horizon(path, &label),
        "dxf" => Ok(points_to_horizon(
            &import_dxf_3d_vertices(path, None)?,
            &label,
            800,
        )),
        ext => Err(format!("Unsupported surface file type '{ext}'.")),
    }
}

pub fn export_dxf_3d(
    path: &Path,
    model: &SlopeModel3D,
    critical_mesh: Option<&MeshData>,
    nx: usize,
    ny: usize,
) -> Result<(), String> {
    let ground = ground_mesh(model, nx, ny);
    let water = model
        .water_table
        .as_ref()
        .map(|w| horizon_mesh(w, model.x_bounds(), model.y_bounds(), nx / 2, ny / 2));
    let mut out = String::new();
    let put = |out: &mut String, code: i32, value: &str| {
        out.push_str(&format!("{code}\n{value}\n"));
    };
    put(&mut out, 0, "SECTION");
    put(&mut out, 2, "ENTITIES");
    let add = |mesh: &MeshData, layer: &str, out: &mut String| {
        for t in triangles_of(mesh) {
            put(out, 0, "3DFACE");
            put(out, 8, layer);
            for (vi, v) in t.iter().enumerate() {
                let base = 10 + vi as i32;
                put(out, base, &format!("{:.6}", v[0]));
                put(out, base + 10, &format!("{:.6}", v[1]));
                put(out, base + 20, &format!("{:.6}", v[2]));
            }
        }
    };
    add(&ground, "GROUND_3D", &mut out);
    if let Some(w) = &water {
        add(w, "WATER_3D", &mut out);
    }
    if let Some(c) = critical_mesh {
        add(c, "CRITICAL_SLIP_3D", &mut out);
    }
    put(&mut out, 0, "ENDSEC");
    put(&mut out, 0, "EOF");
    std::fs::write(path, out).map_err(|e| e.to_string())
}

/// Unique 3D points of the 3DFACE, LINE, POINT and VERTEX entities.
///
/// Without an explicit `layer`, a file holding our `GROUND_3D` export layer
/// yields that layer only, so water and slip meshes do not mix into terrain.
pub fn import_dxf_3d_vertices(path: &Path, layer: Option<&str>) -> Result<Vec<[f64; 3]>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
    let lines: Vec<&str> = text.lines().collect();
    let groups: Vec<(i32, &str)> = lines
        .chunks_exact(2)
        .map(|c| (c[0].trim().parse().unwrap_or(-1), c[1].trim()))
        .collect();

    let mut found: Vec<(&str, [f64; 3])> = Vec::new();
    let mut i = 0usize;
    while i < groups.len() {
        let (code, kind) = groups[i];
        i += 1;
        let corners = match (code, kind) {
            (0, "3DFACE") => 4,
            (0, "LINE") => 2,
            (0, "POINT") | (0, "VERTEX") => 1,
            _ => continue,
        };
        let mut name = "";
        let mut flags = 0i32;
        let mut xyz = [[f64::NAN; 3]; 4];
        while i < groups.len() && groups[i].0 != 0 {
            let (code, value) = groups[i];
            i += 1;
            match code {
                8 => name = value,
                70 => flags = value.parse().unwrap_or(0),
                10..=13 | 20..=23 | 30..=33 => {
                    let corner = (code % 10) as usize;
                    let axis = (code / 10 - 1) as usize;
                    xyz[corner][axis] = value.parse().unwrap_or(f64::NAN);
                }
                _ => {}
            }
        }
        // Polyface face records (flag 128 without 64) carry no coordinates.
        if kind == "VERTEX" && flags & 192 == 128 {
            continue;
        }
        for p in xyz.iter().take(corners) {
            if p.iter().all(|v| v.is_finite()) {
                found.push((name, *p));
            }
        }
    }

    let wanted = layer.or_else(|| {
        found
            .iter()
            .any(|(name, _)| *name == "GROUND_3D")
            .then_some("GROUND_3D")
    });
    let mut seen = std::collections::HashSet::new();
    let pts: Vec<[f64; 3]> = found
        .into_iter()
        .filter(|(name, _)| wanted.is_none_or(|w| *name == w))
        .map(|(_, p)| p)
        .filter(|p| seen.insert(p.map(|v| (v * 1e6).round() as i64)))
        .collect();
    if pts.len() < 3 {
        return Err(format!(
            "DXF file '{path:?}' contains fewer than 3 3D points."
        ));
    }
    Ok(pts)
}

pub fn ground_mesh(model: &SlopeModel3D, nx: usize, ny: usize) -> MeshData {
    horizon_mesh(&model.ground, model.x_bounds(), model.y_bounds(), nx, ny)
}

pub fn horizon_mesh(
    horizon: &HorizonSurface,
    x_bounds: (f64, f64),
    y_bounds: (f64, f64),
    nx: usize,
    ny: usize,
) -> MeshData {
    let nx = nx.max(2);
    let ny = ny.max(2);
    let xs: Vec<f64> = (0..nx)
        .map(|i| x_bounds.0 + (x_bounds.1 - x_bounds.0) * i as f64 / (nx - 1) as f64)
        .collect();
    let ys: Vec<f64> = (0..ny)
        .map(|i| y_bounds.0 + (y_bounds.1 - y_bounds.0) * i as f64 / (ny - 1) as f64)
        .collect();
    let mut vertices = Vec::with_capacity(nx * ny);
    for &y in &ys {
        for &x in &xs {
            vertices.push([x, y, horizon.z_at(x, y)]);
        }
    }
    let mut triangles = Vec::new();
    for j in 0..ny - 1 {
        for i in 0..nx - 1 {
            let i00 = j * nx + i;
            let i10 = j * nx + i + 1;
            let i01 = (j + 1) * nx + i;
            let i11 = (j + 1) * nx + i + 1;
            triangles.push([i00, i10, i01]);
            triangles.push([i10, i11, i01]);
        }
    }
    MeshData {
        vertices,
        triangles,
    }
}
