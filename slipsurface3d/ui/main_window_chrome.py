"""Menu bar, toolbar, docks, and status bar builders for MainWindow3D."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QIcon, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDockWidget,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QProgressBar,
    QPushButton,
    QSlider,
    QTableWidget,
    QTextEdit,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from slipsurface3d import APP_NAME
from slipsurface3d.project import EXAMPLE_PROJECTS_3D
from slipsurface3d.ui.viewport3d import SCALAR_FIELD_OPTIONS

if TYPE_CHECKING:
    from slipsurface3d.ui.main_window import MainWindow3D

_log = logging.getLogger(__name__)


def _safe_icon(name: str, color: str) -> QIcon | None:
    if QApplication.instance() is None:
        return None
    try:
        import qtawesome as qta

        ic = qta.icon(name, color=color)
        return ic if isinstance(ic, QIcon) else None
    except Exception:
        _log.debug("Icon %r unavailable", name, exc_info=True)
        return None


def build_actions_and_menus(win: MainWindow3D) -> None:
    """Populate the menu bar and QAction attributes on ``win``."""
    fg = win._icon_fg()
    mb = win.menuBar()

    # File Menu
    file_m = mb.addMenu("&File")
    win.act_new_empty = QAction("New Empty Project", win)
    win.act_new_empty.triggered.connect(win.new_empty_project)
    file_m.addAction(win.act_new_empty)

    win.act_new = QAction("New Parametric 3D Slope...", win)
    win.act_new.setShortcut(QKeySequence.StandardKey.New)
    win.act_new.triggered.connect(win.new_parametric_slope)
    file_m.addAction(win.act_new)

    win.act_open = QAction("Open 3D / 2D Project...", win)
    win.act_open.setShortcut(QKeySequence.StandardKey.Open)
    win.act_open.triggered.connect(win.open_project_dialog)
    file_m.addAction(win.act_open)

    win.act_import2d = QAction("Import & Extrude 2D (.slp.json)...", win)
    win.act_import2d.triggered.connect(win.import_2d_dialog)
    file_m.addAction(win.act_import2d)

    ex_menu = file_m.addMenu("Built-in 3D Examples & Benchmarks")
    for key, (label, _) in EXAMPLE_PROJECTS_3D.items():
        act = QAction(label, win)
        act.triggered.connect(lambda _chk=False, k=key: win.load_builtin_example(k))
        ex_menu.addAction(act)

    file_m.addSeparator()
    win.act_save = QAction("Save Project", win)
    win.act_save.setShortcut(QKeySequence.StandardKey.Save)
    win.act_save.triggered.connect(win.save_project)
    file_m.addAction(win.act_save)

    win.act_save_as = QAction("Save Project As...", win)
    win.act_save_as.setShortcut(QKeySequence.StandardKey.SaveAs)
    win.act_save_as.triggered.connect(win.save_project_as)
    file_m.addAction(win.act_save_as)

    file_m.addSeparator()
    cad_m = file_m.addMenu("3D CAD / GIS / Mesh Exchange")
    act_exp_dxf = QAction("Export 3D DXF (3DFACE)...", win)
    act_exp_dxf.triggered.connect(win.export_dxf_dialog)
    cad_m.addAction(act_exp_dxf)

    act_exp_obj = QAction("Export Wavefront OBJ Mesh...", win)
    act_exp_obj.triggered.connect(win.export_obj_dialog)
    cad_m.addAction(act_exp_obj)

    act_exp_stl = QAction("Export Binary STL Mesh...", win)
    act_exp_stl.triggered.connect(win.export_stl_dialog)
    cad_m.addAction(act_exp_stl)

    act_exp_dem = QAction("Export Ground ESRI ASCII DEM (.asc)...", win)
    act_exp_dem.triggered.connect(win.export_dem_dialog)
    cad_m.addAction(act_exp_dem)

    cad_m.addSeparator()
    act_imp_terr = QAction("Import Terrain Horizon (DXF / OBJ / STL / DEM / CSV)...", win)
    act_imp_terr.triggered.connect(win.import_terrain_mesh_dialog)
    cad_m.addAction(act_imp_terr)

    act_imp_slip = QAction("Import User 3D Slip Surface (OBJ / STL)...", win)
    act_imp_slip.triggered.connect(win.import_slip_obj_dialog)
    cad_m.addAction(act_imp_slip)

    file_m.addSeparator()
    win.act_pdf = QAction("Export Engineering PDF Report...", win)
    win.act_pdf.triggered.connect(win.export_pdf_dialog)
    file_m.addAction(win.act_pdf)

    act_shot = QAction("Save 3D Viewport Screenshot (PNG)...", win)
    act_shot.triggered.connect(win.export_screenshot_dialog)
    file_m.addAction(act_shot)

    file_m.addSeparator()
    act_quit = QAction("Exit", win)
    act_quit.setShortcut(QKeySequence.StandardKey.Quit)
    act_quit.triggered.connect(win.close)
    file_m.addAction(act_quit)

    # Edit Menu
    edit_m = mb.addMenu("&Edit")
    win.act_undo = QAction("Undo", win)
    win.act_undo.setShortcut(QKeySequence.StandardKey.Undo)
    win.act_undo.triggered.connect(win.undo)
    edit_m.addAction(win.act_undo)

    win.act_redo = QAction("Redo", win)
    win.act_redo.setShortcut(QKeySequence.StandardKey.Redo)
    win.act_redo.triggered.connect(win.redo)
    edit_m.addAction(win.act_redo)

    # Model Menu
    mod_m = mb.addMenu("&Model")
    win.act_materials = QAction("Materials & Constitutive Models...", win)
    win.act_materials.triggered.connect(win.edit_materials)
    mod_m.addAction(win.act_materials)

    win.act_boreholes = QAction("3D Boreholes & RBF Horizons...", win)
    win.act_boreholes.triggered.connect(win.edit_boreholes)
    mod_m.addAction(win.act_boreholes)

    win.act_loads = QAction("3D Loads, Reinforcement Bolts & Crack...", win)
    win.act_loads.triggered.connect(win.edit_loads_supports)
    mod_m.addAction(win.act_loads)

    win.act_layers = QAction("Weak Layers, Piezometric Surfaces & Pore Pressure Grid...", win)
    win.act_layers.triggered.connect(win.edit_weak_layers_piezo)
    mod_m.addAction(win.act_layers)

    win.act_supports_stages = QAction("Geotextiles, Pile Rows & Construction Stages...", win)
    win.act_supports_stages.triggered.connect(win.edit_supports_stages)
    mod_m.addAction(win.act_supports_stages)

    # Analysis Menu
    an_m = mb.addMenu("&Analysis")
    win.act_settings = QAction("Solvers, Columns & Slip Surface Settings...", win)
    win.act_settings.triggered.connect(win.edit_analysis_settings)
    an_m.addAction(win.act_settings)

    win.act_compute = QAction("Compute 3D Stability (F9)", win)
    win.act_compute.setShortcut(Qt.Key.Key_F9)
    ic_play = _safe_icon("fa5s.play", "#22c55e")
    if ic_play is not None:
        win.act_compute.setIcon(ic_play)
    win.act_compute.triggered.connect(win.compute_analysis)
    an_m.addAction(win.act_compute)

    win.act_cancel = QAction("Stop Search", win)
    win.act_cancel.setEnabled(False)
    ic_stop = _safe_icon("fa5s.stop", "#ef4444")
    if ic_stop is not None:
        win.act_cancel.setIcon(ic_stop)
    win.act_cancel.triggered.connect(win.cancel_analysis)
    an_m.addAction(win.act_cancel)

    win.act_col_table = QAction("Inspect 3D Column Table...", win)
    win.act_col_table.triggered.connect(win.open_column_table)
    an_m.addAction(win.act_col_table)

    an_m.addSeparator()
    win.act_prob = QAction("Probabilistic & Tornado Sensitivity...", win)
    win.act_prob.triggered.connect(win.open_probabilistic_dialog)
    an_m.addAction(win.act_prob)

    win.act_seismic = QAction("Seismic ky & Newmark Displacement...", win)
    win.act_seismic.triggered.connect(win.open_seismic_dialog)
    an_m.addAction(win.act_seismic)

    win.act_stages = QAction("Run Construction Stages...", win)
    win.act_stages.triggered.connect(win.open_staged_analysis_dialog)
    an_m.addAction(win.act_stages)

    win.act_section2d = QAction("2D Cross-Section & F3D/F2D Comparison...", win)
    win.act_section2d.triggered.connect(win.open_cross_section_dialog)
    an_m.addAction(win.act_section2d)

    # View Menu
    view_m = mb.addMenu("&View")
    for label, preset in (
        ("Isometric 3D View", "iso"),
        ("Plan View (XY)", "xy"),
        ("Front Section View (XZ)", "xz"),
        ("Side View (YZ)", "yz"),
    ):
        act_v = QAction(label, win)
        act_v.triggered.connect(lambda _c=False, pr=preset: win.viewport.set_camera_view(pr))
        view_m.addAction(act_v)

    view_m.addSeparator()
    win.act_theme = QAction("Toggle Dark / Light Theme", win)
    win.act_theme.triggered.connect(win.toggle_theme)
    view_m.addAction(win.act_theme)

    help_m = mb.addMenu("&Help")
    win.act_about = QAction(f"About {APP_NAME}...", win)
    win.act_about.triggered.connect(win.show_about)
    help_m.addAction(win.act_about)

    # Assign subtle toolbar icons
    for act, ic_name in (
        (win.act_new, "fa5s.cube"),
        (win.act_open, "fa5s.folder-open"),
        (win.act_import2d, "fa5s.layer-group"),
        (win.act_save, "fa5s.save"),
        (win.act_materials, "fa5s.sliders-h"),
        (win.act_boreholes, "fa5s.map-marker-alt"),
        (win.act_loads, "fa5s.Compress-arrows-alt".lower()),
        (win.act_settings, "fa5s.cogs"),
        (win.act_pdf, "fa5s.file-pdf"),
    ):
        ic = _safe_icon(ic_name, fg)
        if ic is not None:
            act.setIcon(ic)


def build_toolbar(win: MainWindow3D) -> None:
    """Create the main top toolbar on ``win``."""
    tb = QToolBar("Main 3D Toolbar", win)
    tb.setMovable(False)
    tb.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
    win.addToolBar(Qt.ToolBarArea.TopToolBarArea, tb)

    tb.addAction(win.act_new)
    tb.addAction(win.act_open)
    tb.addAction(win.act_import2d)
    tb.addAction(win.act_save)
    tb.addSeparator()
    tb.addAction(win.act_materials)
    tb.addAction(win.act_boreholes)
    tb.addAction(win.act_loads)
    tb.addAction(win.act_settings)
    tb.addSeparator()
    tb.addAction(win.act_compute)
    tb.addAction(win.act_cancel)
    tb.addSeparator()
    tb.addAction(win.act_prob)
    tb.addAction(win.act_seismic)
    tb.addAction(win.act_section2d)
    tb.addSeparator()
    tb.addAction(win.act_pdf)


def build_docks(win: MainWindow3D) -> None:
    """Create left display-controls dock and right results/inspector dock on ``win``."""
    # Left Dock: 3D Scene & Display Controls
    ctrl_dock = QDockWidget("3D Scene & Display Controls", win)
    ctrl_dock.setAllowedAreas(
        Qt.DockWidgetArea.LeftDockWidgetArea | Qt.DockWidgetArea.RightDockWidgetArea
    )
    w_ctrl = QWidget()
    vc = QVBoxLayout(w_ctrl)

    cam_box = QGroupBox("Camera Presets")
    cam_row = QHBoxLayout(cam_box)
    for txt, code in (("Iso", "iso"), ("Plan XY", "xy"), ("Front XZ", "xz"), ("Side YZ", "yz")):
        b = QPushButton(txt)
        b.clicked.connect(lambda _c=False, cd=code: win.viewport.set_camera_view(cd))
        cam_row.addWidget(b)
    vc.addWidget(cam_box)

    vis_box = QGroupBox("3D Layers & Contours")
    fvis = QFormLayout(vis_box)
    win.method_combo = QComboBox()
    win.method_combo.currentIndexChanged.connect(win._on_method_combo_changed)
    fvis.addRow("Active LEM Method:", win.method_combo)

    win.scalar_combo = QComboBox()
    for code, label in SCALAR_FIELD_OPTIONS:
        win.scalar_combo.addItem(label, code)
    win.scalar_combo.currentIndexChanged.connect(win._on_scalar_combo_changed)
    fvis.addRow("Column Scalar Map:", win.scalar_combo)

    win.opacity_slider = QSlider(Qt.Orientation.Horizontal)
    win.opacity_slider.setRange(10, 100)
    win.opacity_slider.setValue(45)
    win.opacity_slider.valueChanged.connect(
        lambda val: win.viewport.set_strata_opacity(val / 100.0)
    )
    fvis.addRow("Strata Opacity:", win.opacity_slider)

    win.chk_cols = QCheckBox("Show 3D Active Columns")
    win.chk_cols.setChecked(True)
    win.chk_cols.toggled.connect(lambda v: win.viewport.set_layer_visibility(columns=v))
    fvis.addRow("", win.chk_cols)

    win.chk_slip = QCheckBox("Show Critical Slip Surface")
    win.chk_slip.setChecked(True)
    win.chk_slip.toggled.connect(lambda v: win.viewport.set_layer_visibility(slip_surface=v))
    fvis.addRow("", win.chk_slip)

    win.chk_water = QCheckBox("Show Water Table Surface")
    win.chk_water.setChecked(True)
    win.chk_water.toggled.connect(lambda v: win.viewport.set_layer_visibility(water=v))
    fvis.addRow("", win.chk_water)

    win.chk_clip = QCheckBox("Section Cut at Mid-Y (y = y_mid)")
    win.chk_clip.setChecked(False)
    win.chk_clip.toggled.connect(lambda v: win.viewport.set_layer_visibility(clip_mid_y=v))
    fvis.addRow("", win.chk_clip)

    win.chk_safety_map = QCheckBox("Show 3D Slope Safety Map")
    win.chk_safety_map.setChecked(False)
    win.chk_safety_map.toggled.connect(lambda v: win.viewport.set_layer_visibility(safety_map=v))
    fvis.addRow("", win.chk_safety_map)

    win.chk_local_minima = QCheckBox("Show Secondary Critical Surfaces")
    win.chk_local_minima.setChecked(True)
    win.chk_local_minima.toggled.connect(
        lambda v: win.viewport.set_layer_visibility(local_minima=v)
    )
    fvis.addRow("", win.chk_local_minima)

    win.chk_forces = QCheckBox("Show Picked Column 3D Force Arrows")
    win.chk_forces.setChecked(True)
    win.chk_forces.toggled.connect(lambda v: win.viewport.set_layer_visibility(force_vectors=v))
    fvis.addRow("", win.chk_forces)

    vc.addWidget(vis_box)

    mat_box = QGroupBox("Project Materials")
    vm = QVBoxLayout(mat_box)
    win.mat_summary_lbl = QLabel()
    win.mat_summary_lbl.setWordWrap(True)
    vm.addWidget(win.mat_summary_lbl)
    vc.addWidget(mat_box)
    vc.addStretch(1)

    ctrl_dock.setWidget(w_ctrl)
    win.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, ctrl_dock)

    # Right Dock: 3D Results & Picked Column Inspector
    res_dock = QDockWidget("3D Stability Results & Column Inspector", win)
    res_dock.setAllowedAreas(
        Qt.DockWidgetArea.RightDockWidgetArea | Qt.DockWidgetArea.LeftDockWidgetArea
    )
    w_res = QWidget()
    vr = QVBoxLayout(w_res)

    win.fos_banner = QLabel("Click 'Compute 3D Stability (F9)' to solve.")
    win.fos_banner.setWordWrap(True)
    win.fos_banner.setStyleSheet("font-size: 14px; font-weight: bold; padding: 6px;")
    vr.addWidget(win.fos_banner)

    win.res_table = QTableWidget(0, 5)
    win.res_table.setHorizontalHeaderLabels(["Method", "FoS", "Adm", "λ", "m_α,min"])
    win.res_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
    win.res_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
    win.res_table.setMaximumHeight(195)
    vr.addWidget(win.res_table)

    col_box = QGroupBox("Selected 3D Column Details")
    vcol = QVBoxLayout(col_box)
    win.col_info = QTextEdit()
    win.col_info.setReadOnly(True)
    vcol.addWidget(win.col_info)
    btn_tbl = QPushButton("Open Full 3D Column Table...")
    btn_tbl.clicked.connect(win.open_column_table)
    vcol.addWidget(btn_tbl)
    vr.addWidget(col_box, 1)

    res_dock.setWidget(w_res)
    win.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, res_dock)


def build_statusbar(win: MainWindow3D) -> None:
    """Attach the progress bar and ready message to ``win``'s status bar."""
    sb = win.statusBar()
    win.progress_bar = QProgressBar()
    win.progress_bar.setMaximumWidth(220)
    win.progress_bar.setVisible(False)
    sb.addPermanentWidget(win.progress_bar)
    sb.showMessage("Ready — 3D Limit Equilibrium Modeler & Interpret")
