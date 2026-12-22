# SlipSurfaceIQ-3D

**Three-Dimensional Limit-Equilibrium Slope Stability Analysis — Rust + egui**

`SlipSurfaceIQ-3D` is a 3D companion for rotational, ellipsoidal, multi-plane rock-wedge,
composite weak-seam and SAO spline-bowl slope stability analysis. This repository contains the
Rust port of the original Python/PyVista/PySide6 application, with a native `egui` desktop UI.

## Key capabilities

- **Seven Method-of-Columns solvers (`slipsurface3d/src/lem/`)**
  - 3D Ordinary / Fellenius (Hovland 1977; Hungr 1987)
  - 3D Simplified Bishop (Hungr 1987; Hungr et al. 1989)
  - 3D Simplified Janbu and Corrected Janbu
  - 3D Rigorous Spencer (Lam & Fredlund 1993)
  - 3D GLE / Morgenstern-Price with `constant`, `half-sine`, `clipped-sine` and
    `trapezoidal` intercolumn functions
  - 3D Cheng & Yip (2007) asymmetric equilibrium with oblique sliding azimuth
- **Global search (`slipsurface3d/src/optimizer/`)**
  - Parallel Cuckoo Search or Particle Swarm, followed by Nelder-Mead polish
  - Multi-scale Surface Altering Optimization (SAO: `3x3 → 5x5` spline refinement)
  - Multi-modal search reporting distinct failure modes ranked by FoS
  - Slope-wide 3D safety map and plan search limits
- **Materials and design standards**
  - 12 strength models: Mohr-Coulomb, undrained, depth-dependent `su`, Hoek-Brown,
    Barton-Bandis, power curve, power law, SHANSEP, anisotropic bedding, tabulated
    shear/normal, infinite strength, plus 2D `CN`/`SS` mappings
  - Eurocode 7 partial-factor presets (DA1-C1, DA1-C2, DA2, DA3) and user-defined factors,
    reported as over-design factors (ODF)
- **Geometry and loads**
  - Extruded, lofted, grid, scattered and borehole-interpolated horizons
  - Ellipsoid, sphere, composite ellipsoid + weak plane, weak-layer-clipped,
    spline-patch, multi-plane wedge and mesh slip surfaces
  - Patch loads, point loads, tension crack, bolts, geotextile/geogrid sheets and pile rows
  - Weak layers, per-material piezometric surfaces and scattered pore-pressure grids
- **Advanced analyses**
  - Latin Hypercube / Monte Carlo reliability (`Pf`, `β_N`, `β_LN`) and tornado sensitivity
  - Critical yield acceleration `ky` and Newmark permanent displacement
  - 3D steady-state anisotropic seepage with atmospheric seepage face
  - Staged excavations and fills, with a factor of safety per stage
  - 2D cross-section extraction and `F3D/F2D` end-effect comparison
- **Exchange and reporting**
  - OBJ, binary/ASCII STL, ESRI ASCII DEM, XYZ/CSV and compact DXF 3DFACE exchange
  - Project files in the original `.slp3d.json` format, 2D `.slp.json` import/export
  - Plain-text engineering summary and one-page PDF report

## Quick start

```bash
# Build and launch the desktop application
cargo run --release -p slipsurface3d-gui

# Headless benchmark verification
cargo run --release -p slipsurface3d-gui -- --check

# Open a project directly
cargo run --release -p slipsurface3d-gui -- model.slp3d.json

# Tests (closed-form and published benchmarks, regressions, GUI smoke test)
cargo test --release --workspace

# Print benchmark results from the core library
cargo run --release -p slipsurface3d --example verify
```

The desktop application starts with an empty project. Build a model with **File → New
Parametric 3D Slope**, import a 2D `.slp.json` or a terrain surface, or load a built-in
verification case under **File → Built-in 3D Examples & Benchmarks**.

Interactive searches default to a `28 × 24` column grid. Published verification cases use
`64–72` columns per axis; raise `nx` / `ny` under **Analysis → Solvers, Columns & Slip Surface
Settings** when comparing against published factors of safety.

## Verification

The Rust core reproduces the analytical and published benchmarks used by the original project:

| Benchmark | Published / exact | Rust |
|---|---:|---:|
| Hungr (1987) / Baligh & Azzouz (1975) spherical cap, φ = 0 | 2.3161 | **2.3152** |
| Zhang (1988) Ex. 1, 3D Bishop | 2.122 | **2.1330** |
| Zhang (1988) Ex. 1, 3D Spencer | 2.122 | **2.1285** |
| Hoek & Bray (1981) symmetric rock wedge | 1.651984 | **1.6520** |

The full benchmark and formula documentation is in [`docs/VERIFICATION_3D.md`](docs/VERIFICATION_3D.md).

## Architecture

| Path | Contents |
|---|---|
| `slipsurface3d/src/geometry/` | Terrain, horizons, slip surfaces, sampling |
| `slipsurface3d/src/materials.rs` | Constitutive strength models |
| `slipsurface3d/src/loads.rs` | Loads, reinforcement, tension crack |
| `slipsurface3d/src/lem/` | Column discretisation and 3D LEM solvers |
| `slipsurface3d/src/optimizer/` | Search, SAO, multi-modal discovery, safety map |
| `slipsurface3d/src/probabilistic.rs` | Reliability and sensitivity |
| `slipsurface3d/src/seismic.rs` | `ky` and Newmark displacement |
| `slipsurface3d/src/stages.rs` | Construction stages |
| `slipsurface3d/src/cross_section.rs` | 2D section comparison/export |
| `slipsurface3d/src/exchange.rs` | OBJ/STL/DEM/CSV/DXF exchange |
| `slipsurface3d/src/project_model.rs` | Project model and `.slp3d.json` format |
| `slipsurface3d-gui/` | `egui`/`eframe` desktop application and 3D viewport |

## Known simplifications relative to the original Python code

- Scattered horizons use inverse-distance weighting rather than a thin-plate RBF.
- The pore-pressure grid uses 3D inverse-distance/nearest interpolation rather than Delaunay
  linear interpolation.
- DXF support is a compact ASCII reader (3DFACE, LINE, POINT, VERTEX) and 3DFACE writer rather
  than the full `ezdxf` feature set.
- The software 3D viewport replaces PyVista/VTK; some Qt dialogs are intentionally leaner.
- The mesh slip surface is a heightfield over its triangles (point clouds are triangulated in
  plan); where sheets overlap the lowest one is used, without full triangle ray casting.

The numerical core is a direct port; the engineering formulas and benchmark behaviour follow the
original implementation.

## Engineering disclaimer

Results depend entirely on the input geometry, strength parameters, groundwater and loads.
Always review and verify them with engineering judgement and, where it matters, with independent
calculations or software. The program is provided without warranty.

## License

Copyright © 2026 Hasan Deniz Altuntaş.

SlipSurfaceIQ-3D is free software: you can redistribute it and/or modify it under the terms of the
[GNU Affero General Public License](LICENSE) as published by the Free Software Foundation, either
version 3 of the License, or (at your option) any later version. If you modify the program and make
it available to users over a network (for example as a server or web service), the AGPL requires you
to offer them the corresponding source code.

The program is distributed in the hope that it will be useful, but **without any warranty**;
without even the implied warranty of merchantability or fitness for a particular purpose.

Rust dependencies include `eframe`/`egui` (MIT/Apache-2.0), `serde`/`serde_json` (MIT/Apache-2.0),
`rand`/`rand_distr` (MIT/Apache-2.0), `rayon` (MIT/Apache-2.0), `delaunator` (ISC) and `rfd`
(MIT).
