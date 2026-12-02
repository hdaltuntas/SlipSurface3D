"""Project file open/save and 3D CAD/GIS/PDF import-export handlers for MainWindow3D."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from PySide6.QtWidgets import QFileDialog, QMessageBox

from slipsurface3d.exchange import (
    export_dxf_3d,
    export_esri_ascii_dem,
    export_obj_mesh,
    export_stl_mesh,
    import_horizon_file,
    import_obj_slip_surface,
    import_stl_slip_surface,
)
from slipsurface3d.project import Project3D, import_2d_project
from slipsurface3d.report.pdf import export_pdf_report_3d
from slipsurface3d.ui.dialogs import Import2DExtrusionDialog
from slipsurface3d.ui.preferences import push_recent_file

if TYPE_CHECKING:
    from slipsurface3d.ui.main_window import MainWindow3D


def open_project_dialog(win: MainWindow3D) -> None:
    fn, _ = QFileDialog.getOpenFileName(
        win,
        "Open 3D or 2D Slope Project",
        "",
        "Slope Projects (*.slp3d.json *.slp.json *.json);;All Files (*)",
    )
    if fn:
        open_file(win, fn)


def open_file(win: MainWindow3D, path: str | Path) -> None:
    try:
        proj = Project3D.load(path)
    except Exception as exc:
        QMessageBox.critical(win, "Open Project Failed", str(exc))
        return
    win._push_undo()
    win.project = proj
    win.results = None
    p = Path(path)
    win.project_path = p if p.name.endswith(".slp3d.json") else None
    push_recent_file(str(p))
    win._refresh_all(reset_camera=True)
    win.statusBar().showMessage(f"Opened {p.name}")


def import_2d_dialog(win: MainWindow3D) -> None:
    dlg = Import2DExtrusionDialog(parent=win)
    if dlg.exec():
        try:
            proj = import_2d_project(
                dlg.path_edit.text().strip(),
                y_min=dlg.ymin_sp.value(),
                y_max=dlg.ymax_sp.value(),
                extrude_surface_as_cylinder=dlg.cyl_chk.isChecked(),
            )
        except Exception as exc:
            QMessageBox.critical(win, "2D Import Failed", str(exc))
            return
        win._push_undo()
        win.project = proj
        win.results = None
        win.project_path = None
        win._refresh_all(reset_camera=True)
        win.statusBar().showMessage("Imported & extruded 2D project into 3D.")


def save_project(win: MainWindow3D) -> None:
    if win.project_path is None:
        save_project_as(win)
        return
    try:
        win.project.save(win.project_path)
        push_recent_file(str(win.project_path))
        win.statusBar().showMessage(f"Saved {win.project_path}")
    except Exception as exc:
        QMessageBox.critical(win, "Save Failed", str(exc))


def save_project_as(win: MainWindow3D) -> None:
    fn, _ = QFileDialog.getSaveFileName(
        win,
        "Save 3D Project",
        "model.slp3d.json",
        "3D Slope Projects (*.slp3d.json);;JSON Files (*.json)",
    )
    if not fn:
        return
    if not fn.endswith(".json"):
        fn += ".slp3d.json"
    win.project_path = Path(fn)
    save_project(win)


def export_dxf_dialog(win: MainWindow3D) -> None:
    if not win._require_geometry("Export 3D DXF"):
        return
    fn, _ = QFileDialog.getSaveFileName(win, "Export 3D DXF", "slope_3d.dxf", "DXF Files (*.dxf)")
    if not fn:
        return
    model = win.results.model if win.results is not None else win.project.build_model()
    crit_mesh = (
        win.results.critical_surface.to_mesh(
            model.x_bounds, model.y_bounds, ground_fn=model.ground_z
        )
        if win.results is not None
        else None
    )
    export_dxf_3d(fn, model, critical_mesh=crit_mesh)
    win.statusBar().showMessage(f"Exported 3D DXF to {fn}")


def export_obj_dialog(win: MainWindow3D) -> None:
    if not win._require_geometry("Export Wavefront OBJ"):
        return
    fn, _ = QFileDialog.getSaveFileName(
        win, "Export Wavefront OBJ", "slope_3d.obj", "OBJ Files (*.obj)"
    )
    if not fn:
        return
    model = win.results.model if win.results is not None else win.project.build_model()
    meshes: list[tuple[str, Any]] = [("Ground_3D", model.ground_mesh())]
    if win.results is not None:
        meshes.append(
            (
                "Critical_Slip_3D",
                win.results.critical_surface.to_mesh(
                    model.x_bounds, model.y_bounds, ground_fn=model.ground_z
                ),
            )
        )
    export_obj_mesh(fn, meshes)
    win.statusBar().showMessage(f"Exported OBJ mesh to {fn}")


def export_stl_dialog(win: MainWindow3D) -> None:
    if not win._require_geometry("Export Binary STL"):
        return
    fn, _ = QFileDialog.getSaveFileName(
        win, "Export Binary STL", "slope_3d.stl", "STL Files (*.stl)"
    )
    if not fn:
        return
    model = win.results.model if win.results is not None else win.project.build_model()
    meshes: list[tuple[str, Any]] = [("Ground_3D", model.ground_mesh())]
    if win.results is not None:
        meshes.append(
            (
                "Critical_Slip_3D",
                win.results.critical_surface.to_mesh(
                    model.x_bounds, model.y_bounds, ground_fn=model.ground_z
                ),
            )
        )
    export_stl_mesh(fn, meshes, binary=True)
    win.statusBar().showMessage(f"Exported Binary STL mesh to {fn}")


def export_dem_dialog(win: MainWindow3D) -> None:
    if not win._require_geometry("Export ESRI ASCII DEM"):
        return
    fn, _ = QFileDialog.getSaveFileName(
        win, "Export ESRI ASCII DEM", "terrain.asc", "ESRI ASCII Grid (*.asc)"
    )
    if not fn:
        return
    model = win.results.model if win.results is not None else win.project.build_model()
    export_esri_ascii_dem(fn, model.ground, model.x_bounds, model.y_bounds, cellsize=1.0)
    win.statusBar().showMessage(f"Exported ESRI ASCII DEM to {fn}")


def import_terrain_mesh_dialog(win: MainWindow3D) -> None:
    fn, _ = QFileDialog.getOpenFileName(
        win,
        "Import 3D Terrain Horizon",
        "",
        "3D Terrain / GIS (*.obj *.dxf *.stl *.asc *.csv *.xyz)",
    )
    if not fn:
        return
    try:
        hor = import_horizon_file(fn)

        if hor.x_coords is not None and hor.y_coords is not None and hor.z_grid is not None:
            x0, x1 = float(hor.x_coords[0]), float(hor.x_coords[-1])
            y0, y1 = float(hor.y_coords[0]), float(hor.y_coords[-1])
            zmin = float(np.min(hor.z_grid)) - 10.0
        else:
            assert hor.points is not None
            x0, x1 = float(np.min(hor.points[:, 0])), float(np.max(hor.points[:, 0]))
            y0, y1 = float(np.min(hor.points[:, 1])), float(np.max(hor.points[:, 1]))
            zmin = float(np.min(hor.points[:, 2])) - 10.0

        win._push_undo()
        win.project.x_min = x0
        win.project.x_max = x1
        win.project.y_min = y0
        win.project.y_max = y1
        win.project.z_min = zmin
        win.project.ground = hor
        win.project.layers = [(win.project.materials[0].name, hor)]
        win.project.profile_regions = []
        win.results = None
        win._refresh_all(reset_camera=True)
    except Exception as exc:
        QMessageBox.critical(win, "Import Terrain Failed", str(exc))


def import_slip_obj_dialog(win: MainWindow3D) -> None:
    fn, _ = QFileDialog.getOpenFileName(
        win,
        "Import User 3D Slip Surface",
        "",
        "3D Mesh Files (*.obj *.stl)",
    )
    if not fn:
        return
    try:
        p = Path(fn)
        surf = (
            import_stl_slip_surface(p) if p.suffix.lower() == ".stl" else import_obj_slip_surface(p)
        )
        win._push_undo()
        win.project.surface_config.mode = "user"
        win.project.surface_config.user_surface = surf.to_dict()
        win.results = None
        win._refresh_all(reset_camera=False)
    except Exception as exc:
        QMessageBox.critical(win, "Import Slip Surface Failed", str(exc))


def export_pdf_dialog(win: MainWindow3D) -> None:
    if win.results is None:
        QMessageBox.information(win, "Export PDF Report", "Compute 3D stability first (F9).")
        return
    fn, _ = QFileDialog.getSaveFileName(
        win, "Export 3D Engineering PDF Report", "report_3d.pdf", "PDF Files (*.pdf)"
    )
    if not fn:
        return
    try:
        export_pdf_report_3d(fn, win.project, win.results)
        win.statusBar().showMessage(f"Saved PDF report to {fn}")
    except Exception as exc:
        QMessageBox.critical(win, "PDF Export Failed", str(exc))


def export_screenshot_dialog(win: MainWindow3D) -> None:
    fn, _ = QFileDialog.getSaveFileName(
        win, "Save 3D Screenshot", "viewport_3d.png", "PNG Images (*.png)"
    )
    if fn:
        win.viewport.export_screenshot(fn)
        win.statusBar().showMessage(f"Saved screenshot to {fn}")
