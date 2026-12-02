"""Modeler dialogs: parametric slope, 2D import, boreholes (plus re-exports of materials & loads)."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from slipsurface3d.geometry.terrain import (
    BoreholeLayer,
    BoreholeLog,
    simple_3d_slope,
)
from slipsurface3d.project import Project3D
from slipsurface3d.ui.dialogs_loads import LoadsSupports3DDialog
from slipsurface3d.ui.dialogs_materials import Materials3DDialog
from slipsurface3d.ui.forms import _cell_text, _dspin


class ParametricSlopeDialog(QDialog):
    """Build a clean parametric 3D slope extruded along Y."""

    def __init__(self, project: Project3D, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Parametric 3D Slope Builder")
        self.resize(420, 340)
        self._project = project

        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.height_sp = _dspin(1.0, 500.0, 10.0, 2, 1.0, "m")
        self.ratio_sp = _dspin(0.2, 10.0, 2.0, 2, 0.25, "H:1V")
        self.toe_sp = _dspin(-500.0, 500.0, 15.0, 2, 1.0, "m")
        self.left_sp = _dspin(2.0, 500.0, 15.0, 2, 1.0, "m")
        self.right_sp = _dspin(2.0, 500.0, 20.0, 2, 1.0, "m")
        self.depth_sp = _dspin(2.0, 500.0, 10.0, 2, 1.0, "m")
        self.width_y_sp = _dspin(4.0, 2000.0, max(10.0, project.y_max - project.y_min), 2, 5.0, "m")
        self.wt_chk = QCheckBox("Include Water Table")
        self.wt_crest_depth_sp = _dspin(0.0, 200.0, 2.5, 2, 0.5, "m below crest")

        form.addRow("Slope Height H:", self.height_sp)
        form.addRow("Slope Ratio (H:1V):", self.ratio_sp)
        form.addRow("Toe X Coordinate:", self.toe_sp)
        form.addRow("Toe Bench Length:", self.left_sp)
        form.addRow("Crest Bench Length:", self.right_sp)
        form.addRow("Foundation Depth:", self.depth_sp)
        form.addRow("3D Transverse Width Y:", self.width_y_sp)
        form.addRow(self.wt_chk, self.wt_crest_depth_sp)
        layout.addLayout(form)

        btns = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        layout.addWidget(btns)

    def apply_to_project(self, project: Project3D) -> None:
        h = self.height_sp.value()
        ratio = self.ratio_sp.value()
        toe = self.toe_sp.value()
        mat_name = project.materials[0].name if project.materials else "Soil 1"
        wt_prof = None
        if self.wt_chk.isChecked():
            crest_x = toe + ratio * h
            x0 = toe - self.left_sp.value()
            x1 = crest_x + self.right_sp.value()
            zw_crest = max(0.0, h - self.wt_crest_depth_sp.value())
            wt_prof = [[x0, 0.0], [toe, 0.0], [crest_x, zw_crest], [x1, zw_crest]]

        m3d = simple_3d_slope(
            height=h,
            ratio_h_to_v=ratio,
            toe_x=toe,
            left_bench=self.left_sp.value(),
            right_bench=self.right_sp.value(),
            depth_below_toe=self.depth_sp.value(),
            width_y=self.width_y_sp.value(),
            material=mat_name,
            water_table_profile=wt_prof,
        )
        project.x_min, project.x_max = m3d.x_min, m3d.x_max
        project.y_min, project.y_max = m3d.y_min, m3d.y_max
        project.z_min = m3d.z_min
        project.ground = m3d.ground
        project.layers = m3d.layers
        project.profile_regions = []
        project.boreholes = []
        project.water_table = m3d.water_table
        if wt_prof is not None:
            project.analysis.pore_mode = "water_table"


class Import2DExtrusionDialog(QDialog):
    """Select a 2D SlipSurfaceIQ-LE (.slp.json) file and extrude into 3D."""

    def __init__(self, initial_path: str = "", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Import & Extrude 2D Project (.slp.json)")
        self.resize(480, 220)

        layout = QVBoxLayout(self)
        path_row = QHBoxLayout()
        self.path_edit = QLineEdit(initial_path)
        browse_btn = QPushButton("Browse...")
        browse_btn.clicked.connect(self._browse)
        path_row.addWidget(self.path_edit, 1)
        path_row.addWidget(browse_btn)
        layout.addLayout(path_row)

        form = QFormLayout()
        self.ymin_sp = _dspin(-1000.0, 1000.0, 0.0, 2, 5.0, "m")
        self.ymax_sp = _dspin(-1000.0, 5000.0, 40.0, 2, 5.0, "m")
        self.cyl_chk = QCheckBox("Extrude fixed 2D circle as infinite cylinder (2D parity check)")
        form.addRow("Extrusion Y Min:", self.ymin_sp)
        form.addRow("Extrusion Y Max:", self.ymax_sp)
        form.addRow("", self.cyl_chk)
        layout.addLayout(form)

        btns = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        btns.accepted.connect(self._validate_and_accept)
        btns.rejected.connect(self.reject)
        layout.addWidget(btns)

    def _browse(self) -> None:
        fn, _ = QFileDialog.getOpenFileName(
            self,
            "Select 2D SlipSurfaceIQ-LE Project",
            self.path_edit.text(),
            "2D Slope Projects (*.slp.json *.json);;All Files (*)",
        )
        if fn:
            self.path_edit.setText(fn)

    def _validate_and_accept(self) -> None:
        p = Path(self.path_edit.text().strip())
        if not p.is_file():
            QMessageBox.warning(
                self, "Import 2D Project", "Please select an existing .slp.json file."
            )
            return
        if self.ymax_sp.value() <= self.ymin_sp.value():
            QMessageBox.warning(self, "Import 2D Project", "Y Max must be greater than Y Min.")
            return
        self.accept()


class BoreholesDialog(QDialog):
    """Define or edit 3D borehole collar coordinates & layer contacts for RBF horizon interpolation."""

    def __init__(self, project: Project3D, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("3D Borehole Stratigraphy Editor")
        self.resize(720, 420)
        self._mat_names = project.material_names()
        self.boreholes: list[BoreholeLog] = [
            BoreholeLog.from_dict(b.to_dict()) for b in project.boreholes
        ]

        layout = QVBoxLayout(self)
        layout.addWidget(
            QLabel(
                "Define 3D boreholes (X, Y, Collar Z, Water Z, Primary Layer Bottom Z). "
                "Accepting interpolates smooth 3D RBF horizons across the model domain."
            )
        )
        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(
            [
                "Name",
                "X [m]",
                "Y [m]",
                "Collar Z [m]",
                "Water Z (opt)",
                "Upper Mat",
                "Contact Z (opt)",
            ]
        )
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self.table, 1)

        row_btns = QHBoxLayout()
        add_btn = QPushButton("+ Add Borehole")
        seed_btn = QPushButton("Generate 4 Sample Boreholes")
        del_btn = QPushButton("− Delete Selected")
        add_btn.clicked.connect(self._add_row)
        seed_btn.clicked.connect(lambda: self._seed_four(project))
        del_btn.clicked.connect(self._del_row)
        row_btns.addWidget(add_btn)
        row_btns.addWidget(seed_btn)
        row_btns.addWidget(del_btn)
        row_btns.addStretch(1)
        layout.addLayout(row_btns)

        btns = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        btns.accepted.connect(self._on_accept)
        btns.rejected.connect(self.reject)
        layout.addWidget(btns)

        for bh in self.boreholes:
            m0 = bh.layers[0].material if bh.layers else self._mat_names[0]
            zc = f"{bh.layers[0].z_bottom:.2f}" if len(bh.layers) >= 2 else ""
            wz = "" if bh.water_z is None else f"{bh.water_z:.2f}"
            self._append_row_values(bh.name, bh.x, bh.y, bh.collar_z, wz, m0, zc)

    def _append_row_values(
        self, name: str, x: float, y: float, cz: float, wz: str, mat: str, contact_z: str
    ) -> None:
        r = self.table.rowCount()
        self.table.insertRow(r)
        vals = [name, f"{x:.2f}", f"{y:.2f}", f"{cz:.2f}", wz, mat, contact_z]
        for c, txt in enumerate(vals):
            self.table.setItem(r, c, QTableWidgetItem(txt))

    def _add_row(self) -> None:
        r = self.table.rowCount() + 1
        self._append_row_values(f"BH-{r}", 10.0 * r, 15.0, 8.0, "", self._mat_names[0], "")

    def _seed_four(self, proj: Project3D) -> None:
        self.table.setRowCount(0)
        m0 = self._mat_names[0]
        c_z = "2.0" if len(self._mat_names) >= 2 else ""
        pts = [
            ("BH-1", proj.x_min + 5.0, proj.y_min + 5.0, 0.5, "0.0"),
            ("BH-2", proj.x_min + 5.0, proj.y_max - 5.0, 0.8, "0.2"),
            ("BH-3", proj.x_max - 5.0, proj.y_min + 5.0, 11.5, "7.0"),
            ("BH-4", proj.x_max - 5.0, proj.y_max - 5.0, 12.2, "7.5"),
        ]
        for nm, x, y, cz, wz in pts:
            self._append_row_values(nm, x, y, cz, wz, m0, c_z)

    def _del_row(self) -> None:
        r = self.table.currentRow()
        if r >= 0:
            self.table.removeRow(r)

    def _on_accept(self) -> None:
        out: list[BoreholeLog] = []
        try:
            for r in range(self.table.rowCount()):
                nm = _cell_text(self.table, r, 0).strip() or f"BH-{r + 1}"
                x = float(_cell_text(self.table, r, 1))
                y = float(_cell_text(self.table, r, 2))
                cz = float(_cell_text(self.table, r, 3))
                wz_txt = _cell_text(self.table, r, 4).strip()
                wz = float(wz_txt) if wz_txt else None
                m0 = _cell_text(self.table, r, 5).strip() or self._mat_names[0]
                if m0 not in self._mat_names:
                    m0 = self._mat_names[0]
                cz_txt = _cell_text(self.table, r, 6).strip()
                layers: list[BoreholeLayer] = []
                if cz_txt and len(self._mat_names) >= 2:
                    z_int = float(cz_txt)
                    layers.append(BoreholeLayer(material=m0, z_top=cz, z_bottom=z_int))
                    m1 = self._mat_names[1] if self._mat_names[0] == m0 else self._mat_names[0]
                    layers.append(BoreholeLayer(material=m1, z_top=z_int, z_bottom=z_int - 12.0))
                else:
                    layers.append(BoreholeLayer(material=m0, z_top=cz, z_bottom=cz - 15.0))
                out.append(BoreholeLog(name=nm, x=x, y=y, collar_z=cz, layers=layers, water_z=wz))
        except (ValueError, AttributeError) as exc:
            QMessageBox.warning(self, "Boreholes", f"Invalid numeric entry: {exc}")
            return
        self.boreholes = out
        self.accept()


__all__ = [
    "BoreholesDialog",
    "Import2DExtrusionDialog",
    "LoadsSupports3DDialog",
    "Materials3DDialog",
    "ParametricSlopeDialog",
]
