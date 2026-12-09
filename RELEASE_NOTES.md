# Release Notes

## 0.1.0 — Rust / egui port

- Complete Rust port of the SlipSurfaceIQ-3D core:
  - Method of Columns discretisation and seven 3D LEM solvers
  - 12 material models, Eurocode 7 design factors, loads, reinforcement and weak layers
  - Ellipsoid, sphere, composite weak-plane, weak-layer-clipped, spline-patch, rock-wedge and
    mesh slip surfaces
  - Parallel Cuckoo/PSO search, Nelder-Mead polish, multi-scale SAO, multi-modal discovery and
    safety maps
  - Reliability, sensitivity, seismic `ky`/Newmark, staged analysis, seepage and 2D section
    comparison
  - OBJ/STL/DEM/XYZ/CSV/DXF exchange and `.slp3d.json` project compatibility
- New native `egui`/`eframe` desktop application:
  - Interactive software-rendered 3D viewport with orbit, zoom and column picking
  - Material, load, reinforcement, weak-layer, stage, analysis and design editors
  - Live search preview, cancellable background analysis and result/report panels
- Added benchmark tests reproducing Hungr (1987), Zhang (1988) and Hoek & Bray (1981).
- Added headless `--check` verification and a `verify` example.
