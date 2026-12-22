# Release Notes

## 0.1.1 — Bug fixes & SlipSurface3D rename

Results change for models that use any of the following; re-run them:

- **Seepage pore mode:** the head solver stopped before solving when the higher head was at
  `x_max`, giving no pore pressure. Saturated unit weight and ponded water now also apply.
- **Ponded water** now pushes horizontally on the submerged ground, not only downwards.
- **Cheng & Yip** azimuth rotation, **wedge** sliding direction (independent of plane order),
  **mesh** slip surfaces (true triangles), point loads and bolts off the sliding mass (ignored),
  design factors on supports sharing a name, borehole pinch-outs and borehole water levels,
  fills placed in excavations, F3D/F2D (2D section includes supports and point loads), 2D import
  of tension cracks and right-to-left distributed loads, DXF and dense-point terrain import.
- **SHANSEP `su_min`** is now a lower bound (`max(su_min, S·OCR^m·σ'v)`) rather than an additive
  offset.
- **Reliability** no longer adds a random `kh` to static models.

Other fixes:

- Renamed the application and report/export headers to **SlipSurface3D**.
- Project files with an unreadable section, and references to unknown materials, are reported
  instead of silently replaced; renaming or removing a material updates its references.
- Undo covers every edit; stale results are cleared; Save no longer targets a previous file.
- Long analyses run in the background; searches that find nothing admissible report it.
- Multi-page PDF with Turkish and Greek characters; several crashes and hangs on zero inputs.

## 0.1.0 — Rust / egui port

- Complete Rust port of the SlipSurface3D core:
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
