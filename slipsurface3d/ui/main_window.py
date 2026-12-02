"""Main 3D Modeler & Interpret Desktop Window for SlipSurfaceIQ-3D."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

os.environ.setdefault("QT_API", "pyside6")

import numpy as np
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QSlider,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QWidget,
)

from slipsurface3d import APP_NAME, __version__
from slipsurface3d.analysis import AnalysisResults3D, report_text_3d, run_analysis_3d
from slipsurface3d.lem.solvers import METHODS_3D
from slipsurface3d.project import (
    EXAMPLE_PROJECTS_3D,
    MaterialSpec3D,
    Project3D,
    ProjectSummary3D,
)
from slipsurface3d.ui import main_window_chrome as _chrome
from slipsurface3d.ui import main_window_io as _io
from slipsurface3d.ui.dialogs import (
    AnalysisSurfaceDialog,
    BoreholesDialog,
    ColumnDataDialog,
    CrossSectionComparisonDialog,
    LoadsSupports3DDialog,
    Materials3DDialog,
    ParametricSlopeDialog,
    ProbabilisticSensitivity3DDialog,
    SeismicNewmark3DDialog,
    StagedAnalysisDialog,
    SupportsStagesDialog,
    WeakLayersPiezoDialog,
)
from slipsurface3d.ui.main_window_chrome import _safe_icon
from slipsurface3d.ui.preferences import ABOUT_HTML, apply_theme, current_theme
from slipsurface3d.ui.viewport3d import Viewport3D


class _ComputeWorker3D(QThread):
    progress = Signal(int, int, float)
    best_surface = Signal(object, float)
    finished_ok = Signal(object)
    failed = Signal(str)

    def __init__(self, project: Project3D, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._project = project.copy()
        self._cancelled = False

    def request_cancel(self) -> None:
        self._cancelled = True

    def run(self) -> None:
        try:
            res = run_analysis_3d(
                self._project,
                progress_cb=lambda g, n, f: self.progress.emit(g, n, f),
                best_surface_cb=lambda s, f: self.best_surface.emit(s, f),
                cancel_check=lambda: self._cancelled,
            )
            self.finished_ok.emit(res)
        except Exception as exc:
            self.failed.emit(str(exc))


class MainWindow3D(QMainWindow):
    """Unified 3D Modeler + Interpret Main Window."""

    # Chrome widgets/actions populated by main_window_chrome builders
    act_new_empty: QAction
    act_new: QAction
    act_open: QAction
    act_import2d: QAction
    act_save: QAction
    act_save_as: QAction
    act_pdf: QAction
    act_undo: QAction
    act_redo: QAction
    act_materials: QAction
    act_boreholes: QAction
    act_loads: QAction
    act_layers: QAction
    act_supports_stages: QAction
    act_settings: QAction
    act_compute: QAction
    act_cancel: QAction
    act_col_table: QAction
    act_prob: QAction
    act_seismic: QAction
    act_stages: QAction
    act_section2d: QAction
    act_theme: QAction
    act_about: QAction
    method_combo: QComboBox
    scalar_combo: QComboBox
    opacity_slider: QSlider
    chk_cols: QCheckBox
    chk_slip: QCheckBox
    chk_water: QCheckBox
    chk_clip: QCheckBox
    chk_safety_map: QCheckBox
    chk_local_minima: QCheckBox
    chk_forces: QCheckBox
    mat_summary_lbl: QLabel
    fos_banner: QLabel
    res_table: QTableWidget
    col_info: QTextEdit
    progress_bar: QProgressBar

    @staticmethod
    def _empty_project() -> Project3D:
        return Project3D(
            summary=ProjectSummary3D(title="Untitled 3D Project"),
            materials=[MaterialSpec3D()],
        )

    def _has_geometry(self) -> bool:
        return self.project.has_geometry

    def _require_geometry(self, title: str) -> bool:
        if self._has_geometry():
            return True
        QMessageBox.information(
            self,
            title,
            "No 3D geometry is defined yet. Create a parametric slope, define boreholes, "
            "or import a 2D/3D surface first.",
        )
        return False

    def __init__(self, project: Project3D | None = None) -> None:
        super().__init__()
        self.project: Project3D = project if project is not None else self._empty_project()
        self.results: AnalysisResults3D | None = None
        self.project_path: Path | None = None
        self._undo_stack: list[dict[str, Any]] = []
        self._redo_stack: list[dict[str, Any]] = []
        self._worker: _ComputeWorker3D | None = None

        self.setWindowTitle(f"{APP_NAME} {__version__} — {self.project.summary.title}")
        self.resize(1380, 860)

        # Central 3D PyVista/VTK viewport
        self.viewport = Viewport3D(self)
        self.viewport.set_theme(current_theme())
        self.viewport.columnSelected.connect(self._on_column_picked)
        self.setCentralWidget(self.viewport)

        self._build_actions_and_menus()
        self._build_toolbar()
        self._build_docks()
        self._build_statusbar()

        self._refresh_all(reset_camera=True)

    # --------------------------------------------------------- UI Construction
    def _icon_fg(self) -> str:
        return "#e2e8f0" if current_theme() == "dark" else "#1e293b"

    def _build_actions_and_menus(self) -> None:
        _chrome.build_actions_and_menus(self)

    def _build_toolbar(self) -> None:
        _chrome.build_toolbar(self)

    def _build_docks(self) -> None:
        _chrome.build_docks(self)

    def _build_statusbar(self) -> None:
        _chrome.build_statusbar(self)

    # ------------------------------------------------------- Undo / State Sync
    def _push_undo(self) -> None:
        self._undo_stack.append(self.project.to_dict())
        if len(self._undo_stack) > 30:
            self._undo_stack.pop(0)
        self._redo_stack.clear()

    def undo(self) -> None:
        if not self._undo_stack:
            return
        self._redo_stack.append(self.project.to_dict())
        prev = self._undo_stack.pop()
        self.project = Project3D.from_dict(prev)
        self.results = None
        self._refresh_all(reset_camera=False)

    def redo(self) -> None:
        if not self._redo_stack:
            return
        self._undo_stack.append(self.project.to_dict())
        nxt = self._redo_stack.pop()
        self.project = Project3D.from_dict(nxt)
        self.results = None
        self._refresh_all(reset_camera=False)

    def _refresh_all(self, reset_camera: bool = False) -> None:
        self.setWindowTitle(f"{APP_NAME} {__version__} — {self.project.summary.title}")
        lines = []
        for m in self.project.materials:
            lines.append(
                f"<span style='color:{m.color};'>&#9632;</span> <b>{m.name}</b> ({m.model}, γ={m.gamma:g} kN/m³)"
            )
        self.mat_summary_lbl.setText("<br>".join(lines))

        self.method_combo.blockSignals(True)
        self.method_combo.clear()
        for meth in self.project.analysis.methods:
            self.method_combo.addItem(METHODS_3D[meth][0], meth)
        self.method_combo.blockSignals(False)

        self._populate_results_panel()
        active_m = str(self.method_combo.currentData() or self.project.analysis.methods[0])
        self.viewport.set_scene_data(
            self.project, self.results, active_method=active_m, reset_camera=reset_camera
        )

    def _populate_results_panel(self) -> None:
        self.res_table.setRowCount(0)
        if not self._has_geometry():
            self.fos_banner.setText(
                "Empty project — create a slope, import a surface, or open a project."
            )
            self.col_info.setPlainText(
                "No 3D geometry loaded yet.\n"
                "Use File → New Parametric 3D Slope, Import 2D/STL/DEM/CSV, or Boreholes."
            )
            return
        if self.results is None:
            self.fos_banner.setText("Model ready — press F9 to compute 3D FoS.")
            self.col_info.setPlainText("Run 3D stability analysis to inspect active columns.")
            return

        prim = self.results.primary_result
        fos_txt = f"{prim.fos:.4f}" if np.isfinite(prim.fos) else "N/A (Not Converged)"
        self.fos_banner.setText(
            f"Critical {self.results.result_label} "
            f"({METHODS_3D[self.results.primary_method][0]}): {fos_txt}\n"
            f"Volume: {self.results.columns.total_volume:.1f} m³ | "
            f"Columns: {self.results.columns.n} | Azimuth: {self.results.columns.azimuth_deg:.1f}°"
        )

        for r_idx, (key, res) in enumerate(self.results.method_results.items()):
            self.res_table.insertRow(r_idx)
            vals = [
                METHODS_3D[key][0],
                f"{res.fos:.4f}" if np.isfinite(res.fos) else "N/A",
                "OK" if res.admissible else "Warn",
                f"{res.lam:.3f}" if np.isfinite(res.lam) else "—",
                f"{res.m_alpha_min:.3f}" if np.isfinite(res.m_alpha_min) else "—",
            ]
            for c_idx, txt in enumerate(vals):
                self.res_table.setItem(r_idx, c_idx, QTableWidgetItem(txt))

        self.col_info.setPlainText(report_text_3d(self.project, self.results))

    def _on_method_combo_changed(self, _idx: int) -> None:
        meth = self.method_combo.currentData()
        if meth:
            self.viewport.set_active_method(str(meth))

    def _on_scalar_combo_changed(self, _idx: int) -> None:
        sc = self.scalar_combo.currentData()
        if sc:
            self.viewport.set_scalar_field(str(sc))

    def _on_column_picked(self, col_idx: int) -> None:
        if self.results is None or not (0 <= col_idx < self.results.columns.n):
            return
        cols = self.results.columns
        meth = str(self.method_combo.currentData() or self.results.primary_method)
        mres = self.results.method_results.get(meth, self.results.primary_result)
        sn = float(mres.sigma_n_eff[col_idx]) if mres.sigma_n_eff is not None else np.nan
        tm = float(mres.tau_mob[col_idx]) if mres.tau_mob is not None else np.nan
        mat = cols.materials[int(cols.mat_idx[col_idx])].name
        self.col_info.setPlainText(
            f"Selected Column #{col_idx}\n"
            f"------------------------------\n"
            f"Plan Centre (X, Y) : ({cols.x[col_idx]:.3f}, {cols.y[col_idx]:.3f}) m\n"
            f"Elevation Base/Top : {cols.z_base[col_idx]:.3f} -> {cols.z_top[col_idx]:.3f} m\n"
            f"Column Height h    : {cols.h[col_idx]:.3f} m\n"
            f"3D Base Area A_b   : {cols.area_base[col_idx]:.3f} m² (dA = {cols.dA[col_idx]:.3f} m²)\n"
            f"Base Dip α_s       : {np.degrees(cols.alpha_s[col_idx]):.2f}°\n"
            f"Base Material      : {mat}\n"
            f"Column Weight W    : {cols.W[col_idx]:.2f} kN\n"
            f"Pore Pressure u    : {cols.u[col_idx]:.2f} kPa\n"
            f"Eff. Normal σ'n    : {sn:.2f} kPa\n"
            f"Mobilized τ_mob    : {tm:.2f} kPa\n"
        )

    # ------------------------------------------------------- Actions & Dialogs
    def new_empty_project(self) -> None:
        self._push_undo()
        self.project = self._empty_project()
        self.project_path = None
        self.results = None
        self._refresh_all(reset_camera=True)
        self.statusBar().showMessage("Created new empty 3D project.")

    def new_parametric_slope(self) -> None:
        dlg = ParametricSlopeDialog(self.project, self)
        if dlg.exec():
            self._push_undo()
            dlg.apply_to_project(self.project)
            self.results = None
            self.project_path = None
            self._refresh_all(reset_camera=True)

    def load_builtin_example(self, key: str) -> None:
        if key not in EXAMPLE_PROJECTS_3D:
            return
        self._push_undo()
        _, factory = EXAMPLE_PROJECTS_3D[key]
        self.project = factory()
        self.results = None
        self.project_path = None
        self._refresh_all(reset_camera=True)
        self.statusBar().showMessage(f"Loaded 3D example: {self.project.summary.title}")

    def open_project_dialog(self) -> None:
        _io.open_project_dialog(self)

    def open_file(self, path: str | Path) -> None:
        _io.open_file(self, path)

    def import_2d_dialog(self) -> None:
        _io.import_2d_dialog(self)

    def save_project(self) -> None:
        _io.save_project(self)

    def save_project_as(self) -> None:
        _io.save_project_as(self)

    def edit_materials(self) -> None:
        dlg = Materials3DDialog(self.project.materials, self)
        if dlg.exec():
            self._push_undo()
            old_first = self.project.materials[0].name
            self.project.materials = dlg.materials
            new_first = self.project.materials[0].name
            valid_set = set(self.project.material_names())
            self.project.layers = [
                (m if m in valid_set else new_first, h) for m, h in self.project.layers
            ]
            for reg in self.project.profile_regions:
                if reg.material not in valid_set:
                    reg.material = new_first if old_first not in valid_set else reg.material
            self.results = None
            self._refresh_all(reset_camera=False)

    def edit_boreholes(self) -> None:
        dlg = BoreholesDialog(self.project, self)
        if dlg.exec() and dlg.boreholes:
            self._push_undo()
            self.project.boreholes = dlg.boreholes
            self.project.rebuild_from_boreholes()
            self.results = None
            self._refresh_all(reset_camera=True)

    def edit_loads_supports(self) -> None:
        dlg = LoadsSupports3DDialog(self.project, self)
        if dlg.exec():
            self._push_undo()
            self.project.patch_loads = dlg.patch_loads
            self.project.support_types = dlg.support_types
            self.project.bolts = dlg.bolts
            self.project.tension_crack = dlg.tension_crack
            self.results = None
            self._refresh_all(reset_camera=False)

    def edit_weak_layers_piezo(self) -> None:
        dlg = WeakLayersPiezoDialog(self.project, self)
        if dlg.exec():
            self._push_undo()
            dlg.apply_to_project(self.project)
            if not self.project.pore_grid and self.project.analysis.pore_mode == "grid":
                self.project.analysis.pore_mode = "water_table"
            self.results = None
            self._refresh_all(reset_camera=False)

    def edit_supports_stages(self) -> None:
        dlg = SupportsStagesDialog(self.project, self)
        if dlg.exec():
            self._push_undo()
            dlg.apply_to_project(self.project)
            self.results = None
            self._refresh_all(reset_camera=False)

    def open_staged_analysis_dialog(self) -> None:
        if not self.project.stages:
            QMessageBox.information(
                self,
                "Construction Stages",
                "Define stages first under Model → Geotextiles, Pile Rows & Construction Stages.",
            )
            return
        dlg = StagedAnalysisDialog(self.project, self)
        if dlg.exec() and dlg.selected is not None:
            self.show_stage_result(dlg.selected)

    def show_stage_result(self, stage: Any) -> None:
        """Display one stage's geometry and results; the project itself is not changed."""
        self.results = stage.results
        self._refresh_all(reset_camera=False)
        self.statusBar().showMessage(
            f"Showing stage '{stage.name}'. Recompute (F9) to return to the initial ground."
        )

    def edit_analysis_settings(self) -> None:
        dlg = AnalysisSurfaceDialog(self.project, self)
        if dlg.exec():
            self._push_undo()
            self.results = None
            self._refresh_all(reset_camera=False)

    def compute_analysis(self, synchronous: bool = False) -> None:
        if not self._has_geometry():
            if synchronous:
                raise ValueError("Cannot compute: project has no 3D geometry defined.")
            self._require_geometry("Compute 3D Analysis")
            return
        if synchronous:
            self.results = run_analysis_3d(self.project)
            self._refresh_all(reset_camera=False)
            return

        if self._worker is not None and self._worker.isRunning():
            return
        self.act_compute.setEnabled(False)
        self.act_cancel.setEnabled(True)
        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, 0)
        self.statusBar().showMessage("Computing 3D Limit Equilibrium analysis...")

        worker = _ComputeWorker3D(self.project, self)
        worker.progress.connect(self._on_worker_progress)
        worker.best_surface.connect(self._on_worker_best_surface)
        worker.finished_ok.connect(self._on_worker_done)
        worker.failed.connect(self._on_worker_failed)
        self._worker = worker
        worker.start()

    def cancel_analysis(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.request_cancel()
            self.statusBar().showMessage("Stopping 3D search after current evaluation...")

    def _on_worker_best_surface(self, surf_obj: Any, best_fos: float) -> None:
        if self.results is None:
            self.viewport.preview_trial_surface(surf_obj)
            self.statusBar().showMessage(f"Live 3D search best trial FoS = {best_fos:.4f}")

    def _on_worker_progress(self, gen: int, total: int, best_fos: float) -> None:
        self.progress_bar.setRange(0, total)
        self.progress_bar.setValue(gen)
        if best_fos < 1e5:
            self.statusBar().showMessage(
                f"3D Cuckoo Search generation {gen}/{total} — current min FoS = {best_fos:.4f}"
            )

    def _on_worker_done(self, res_obj: Any) -> None:
        self.act_compute.setEnabled(True)
        self.act_cancel.setEnabled(False)
        self.progress_bar.setVisible(False)
        self.results = res_obj
        self._refresh_all(reset_camera=False)
        assert self.results is not None
        tag = " (Stopped early)" if self.results.cancelled else ""
        self.statusBar().showMessage(
            f"3D Analysis complete{tag} in {self.results.elapsed_s:.2f} s — "
            f"Critical FoS = {self.results.critical_fos:.4f}"
        )

    def _on_worker_failed(self, err_msg: str) -> None:
        self.act_compute.setEnabled(True)
        self.act_cancel.setEnabled(False)
        self.progress_bar.setVisible(False)
        self.viewport.preview_trial_surface(None)
        self.statusBar().showMessage("3D Analysis failed.")
        QMessageBox.critical(self, "3D Analysis Error", err_msg)

    def open_column_table(self) -> None:
        if self.results is None:
            QMessageBox.information(self, "Column Data", "Compute 3D analysis first (F9).")
            return
        meth = str(self.method_combo.currentData() or self.results.primary_method)
        dlg = ColumnDataDialog(self.results, meth, self)
        dlg.exec()

    def open_probabilistic_dialog(self) -> None:
        if not self._require_geometry("Probabilistic & Sensitivity Analysis"):
            return
        dlg = ProbabilisticSensitivity3DDialog(self.project, self.results, self)
        dlg.exec()

    def open_seismic_dialog(self) -> None:
        if not self._require_geometry("Seismic Yield Acceleration & Newmark"):
            return
        dlg = SeismicNewmark3DDialog(self.project, self.results, self)
        dlg.exec()

    def open_cross_section_dialog(self) -> None:
        if not self._require_geometry("2D Cross-Section Comparison"):
            return
        dlg = CrossSectionComparisonDialog(self.project, self.results, self)
        dlg.exec()

    # ------------------------------------------------------- Exports / Imports
    def export_dxf_dialog(self) -> None:
        _io.export_dxf_dialog(self)

    def export_obj_dialog(self) -> None:
        _io.export_obj_dialog(self)

    def export_stl_dialog(self) -> None:
        _io.export_stl_dialog(self)

    def export_dem_dialog(self) -> None:
        _io.export_dem_dialog(self)

    def import_terrain_mesh_dialog(self) -> None:
        _io.import_terrain_mesh_dialog(self)

    def import_slip_obj_dialog(self) -> None:
        _io.import_slip_obj_dialog(self)

    def export_pdf_dialog(self) -> None:
        _io.export_pdf_dialog(self)

    def export_screenshot_dialog(self) -> None:
        _io.export_screenshot_dialog(self)

    def show_about(self) -> None:
        box = QMessageBox(self)
        box.setWindowTitle(f"About {APP_NAME}")
        box.setTextFormat(Qt.TextFormat.RichText)
        box.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
        box.setText(ABOUT_HTML)
        box.setStandardButtons(QMessageBox.StandardButton.Close)
        box.exec()

    def toggle_theme(self) -> None:
        app = QApplication.instance()
        if isinstance(app, QApplication):
            nxt = "light" if current_theme() == "dark" else "dark"
            apply_theme(app, nxt)

    def on_theme_changed(self, theme: str) -> None:
        self.viewport.set_theme(theme)

    def closeEvent(self, event: Any) -> None:  # noqa: N802
        if self._worker is not None and self._worker.isRunning():
            self._worker.wait(2000)
        self.viewport.cleanup()
        super().closeEvent(event)


__all__ = ["MainWindow3D", "_ComputeWorker3D", "_safe_icon"]
