"""3D loads, reinforcement bolts, and tension-crack dialog."""

from __future__ import annotations

from typing import Any

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from slipsurface3d.loads.supports import (
    SUPPORT_KINDS_3D,
    BoltPatternSpec3D,
    PatchLoad3D,
    SupportType3D,
    TensionCrack3D,
    generate_bolt_pattern_3d,
)
from slipsurface3d.project import Project3D
from slipsurface3d.ui.forms import _cell_text, _dspin


class LoadsSupports3DDialog(QDialog):
    """Manage 3D patch loads, point loads, reinforcement bolts, and tension cracks."""

    def __init__(self, project: Project3D, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("3D Loads, Reinforcement Bolts & Tension Crack")
        self.resize(740, 460)
        self._proj_copy = project.copy()

        layout = QVBoxLayout(self)
        tabs = QTabWidget()

        # Tab 1: Patch Loads
        w_patch = QWidget()
        vp = QVBoxLayout(w_patch)
        self.patch_tbl = QTableWidget(0, 7)
        self.patch_tbl.setHorizontalHeaderLabels(
            ["Name", "X1 [m]", "X2 [m]", "Y1 [m]", "Y2 [m]", "q [kPa]", "From Stage"]
        )
        self.patch_tbl.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        vp.addWidget(self.patch_tbl, 1)
        pb_row = QHBoxLayout()
        b_add_p = QPushButton("+ Add Patch Load")
        b_del_p = QPushButton("− Remove")
        b_add_p.clicked.connect(self._add_patch)
        b_del_p.clicked.connect(lambda: self.patch_tbl.removeRow(self.patch_tbl.currentRow()))
        pb_row.addWidget(b_add_p)
        pb_row.addWidget(b_del_p)
        pb_row.addStretch(1)
        vp.addLayout(pb_row)
        tabs.addTab(w_patch, "Patch Surcharges")

        # Tab 2: 3D Bolts
        w_bolt = QWidget()
        vb = QVBoxLayout(w_bolt)
        st_box = QGroupBox("Default Support Type")
        st_form = QFormLayout(st_box)
        st0 = self._proj_copy.support_types[0] if self._proj_copy.support_types else SupportType3D()
        self.st_kind_cb = QComboBox()
        for k in SUPPORT_KINDS_3D:
            self.st_kind_cb.addItem(k, k)
        self.st_kind_cb.setCurrentIndex(max(0, self.st_kind_cb.findData(st0.kind)))
        self.st_ten_sp = _dspin(1.0, 10_000.0, st0.tensile_kn, 1, 25.0, "kN")
        self.st_bond_sp = _dspin(1.0, 5_000.0, st0.bond_strength_kn_m, 1, 10.0, "kN/m")
        self.st_app_cb = QComboBox()
        self.st_app_cb.addItems(["active", "passive"])
        self.st_app_cb.setCurrentText(st0.application)
        st_form.addRow("Support Kind:", self.st_kind_cb)
        st_form.addRow("Tensile Capacity:", self.st_ten_sp)
        st_form.addRow("Bond Pullout Strength:", self.st_bond_sp)
        st_form.addRow("Force Application:", self.st_app_cb)
        vb.addWidget(st_box)

        self.bolt_tbl = QTableWidget(0, 8)
        self.bolt_tbl.setHorizontalHeaderLabels(
            ["Label", "Head X", "Head Y", "Head Z", "Tip X", "Tip Y", "Tip Z", "From Stage"]
        )
        self.bolt_tbl.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        vb.addWidget(self.bolt_tbl, 1)
        bb_row = QHBoxLayout()
        b_add_b = QPushButton("+ Add 3D Bolt")
        b_pat_b = QPushButton("⊞ Generate Bolt Pattern...")
        b_del_b = QPushButton("− Remove")
        b_add_b.clicked.connect(self._add_bolt)
        b_pat_b.clicked.connect(self._generate_pattern_dialog)
        b_del_b.clicked.connect(lambda: self.bolt_tbl.removeRow(self.bolt_tbl.currentRow()))
        bb_row.addWidget(b_add_b)
        bb_row.addWidget(b_pat_b)
        bb_row.addWidget(b_del_b)
        bb_row.addStretch(1)
        vb.addLayout(bb_row)
        tabs.addTab(w_bolt, "3D Reinforcement Bolts")

        # Tab 3: Tension Crack
        w_tc = QWidget()
        ftc = QFormLayout(w_tc)
        tc0 = self._proj_copy.tension_crack or TensionCrack3D(0.0, 0.0)
        self.tc_depth_sp = _dspin(0.0, 50.0, tc0.depth_m, 2, 0.25, "m")
        self.tc_water_sp = _dspin(0.0, 1.0, tc0.water_fill_fraction, 2, 0.1)
        ftc.addRow("Tension Crack Depth (0 = none):", self.tc_depth_sp)
        ftc.addRow("Water-Filled Fraction [0..1]:", self.tc_water_sp)
        tabs.addTab(w_tc, "Tension Crack")

        layout.addWidget(tabs, 1)
        btns = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        btns.accepted.connect(self._on_accept)
        btns.rejected.connect(self.reject)
        layout.addWidget(btns)

        self.patch_loads: list[PatchLoad3D] = []
        self.support_types: list[SupportType3D] = []
        self.bolts: list[dict[str, Any]] = []
        self.tension_crack: TensionCrack3D | None = None

        for pl in self._proj_copy.patch_loads:
            self._insert_patch_row(pl.name, pl.x1, pl.x2, pl.y1, pl.y2, pl.q1, pl.from_stage)
        for b in self._proj_copy.bolts:
            hd, tp = b["head"], b["tip"]
            self._insert_bolt_row(
                b.get("label", "Bolt"),
                hd[0],
                hd[1],
                hd[2],
                tp[0],
                tp[1],
                tp[2],
                int(b.get("from_stage", 0)),
            )

    def _insert_patch_row(
        self, nm: str, x1: float, x2: float, y1: float, y2: float, q: float, stage: int = 0
    ) -> None:
        r = self.patch_tbl.rowCount()
        self.patch_tbl.insertRow(r)
        for c, v in enumerate(
            [nm, f"{x1:.2f}", f"{x2:.2f}", f"{y1:.2f}", f"{y2:.2f}", f"{q:.2f}", str(stage)]
        ):
            self.patch_tbl.setItem(r, c, QTableWidgetItem(v))

    def _add_patch(self) -> None:
        p = self._proj_copy
        ym = 0.5 * (p.y_min + p.y_max)
        self._insert_patch_row(
            "Crest Surcharge", p.x_max - 15.0, p.x_max - 5.0, ym - 8.0, ym + 8.0, 20.0
        )

    def _insert_bolt_row(
        self,
        lbl: str,
        hx: float,
        hy: float,
        hz: float,
        tx: float,
        ty: float,
        tz: float,
        stage: int = 0,
    ) -> None:
        r = self.bolt_tbl.rowCount()
        self.bolt_tbl.insertRow(r)
        for c, v in enumerate(
            [
                lbl,
                f"{hx:.2f}",
                f"{hy:.2f}",
                f"{hz:.2f}",
                f"{tx:.2f}",
                f"{ty:.2f}",
                f"{tz:.2f}",
                str(stage),
            ]
        ):
            self.bolt_tbl.setItem(r, c, QTableWidgetItem(v))

    def _add_bolt(self) -> None:
        p = self._proj_copy
        ym = 0.5 * (p.y_min + p.y_max)
        xm = 0.5 * (p.x_min + p.x_max)
        self._insert_bolt_row(
            f"Bolt {self.bolt_tbl.rowCount() + 1}", xm, ym, 5.0, xm + 12.0, ym, 1.5
        )

    def _generate_pattern_dialog(self) -> None:
        p = self._proj_copy
        mdl = p.build_model()
        sub = QDialog(self)
        sub.setWindowTitle("Generate 3D Bolt Pattern")
        fl = QFormLayout(sub)
        x0_sp = _dspin(p.x_min, p.x_max, p.x_min + 0.30 * (p.x_max - p.x_min), 2, 1.0, "m")
        x1_sp = _dspin(p.x_min, p.x_max, p.x_min + 0.60 * (p.x_max - p.x_min), 2, 1.0, "m")
        y0_sp = _dspin(p.y_min, p.y_max, p.y_min + 0.20 * (p.y_max - p.y_min), 2, 1.0, "m")
        y1_sp = _dspin(p.y_min, p.y_max, p.y_max - 0.20 * (p.y_max - p.y_min), 2, 1.0, "m")
        sx_sp = _dspin(0.5, 50.0, 4.0, 2, 0.5, "m")
        sy_sp = _dspin(0.5, 50.0, 4.0, 2, 0.5, "m")
        len_sp = _dspin(1.0, 80.0, 14.0, 2, 1.0, "m")
        plg_sp = _dspin(0.0, 85.0, 15.0, 1, 2.5, "deg")
        az_sp = _dspin(0.0, 360.0, 0.0, 1, 15.0, "deg")
        stag_chk = QCheckBox("Stagger alternate rows")
        fl.addRow("Patch X min:", x0_sp)
        fl.addRow("Patch X max:", x1_sp)
        fl.addRow("Patch Y min:", y0_sp)
        fl.addRow("Patch Y max:", y1_sp)
        fl.addRow("Spacing ΔX:", sx_sp)
        fl.addRow("Spacing ΔY:", sy_sp)
        fl.addRow("Bolt Length:", len_sp)
        fl.addRow("Plunge Angle:", plg_sp)
        fl.addRow("Trend Azimuth:", az_sp)
        fl.addRow("", stag_chk)
        bb = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        bb.accepted.connect(sub.accept)
        bb.rejected.connect(sub.reject)
        fl.addRow(bb)
        if not sub.exec():
            return
        spec = BoltPatternSpec3D(
            x_min=x0_sp.value(),
            x_max=x1_sp.value(),
            y_min=y0_sp.value(),
            y_max=y1_sp.value(),
            spacing_x=sx_sp.value(),
            spacing_y=sy_sp.value(),
            length_m=len_sp.value(),
            plunge_deg=plg_sp.value(),
            trend_azimuth_deg=az_sp.value(),
            stagger_rows=stag_chk.isChecked(),
        )
        for b in generate_bolt_pattern_3d(mdl.ground_z, spec):
            hd, tp = b["head"], b["tip"]
            self._insert_bolt_row(b["label"], hd[0], hd[1], hd[2], tp[0], tp[1], tp[2])

    def _on_accept(self) -> None:
        try:
            patches: list[PatchLoad3D] = []
            for r in range(self.patch_tbl.rowCount()):
                nm = _cell_text(self.patch_tbl, r, 0).strip() or f"Patch {r + 1}"
                x1 = float(_cell_text(self.patch_tbl, r, 1))
                x2 = float(_cell_text(self.patch_tbl, r, 2))
                y1 = float(_cell_text(self.patch_tbl, r, 3))
                y2 = float(_cell_text(self.patch_tbl, r, 4))
                q = float(_cell_text(self.patch_tbl, r, 5))
                p_stage = max(0, int(float(_cell_text(self.patch_tbl, r, 6))))
                patches.append(
                    PatchLoad3D(x1=x1, x2=x2, y1=y1, y2=y2, q1=q, q2=q, name=nm, from_stage=p_stage)
                )

            st = SupportType3D(
                name="Primary Support",
                kind=str(self.st_kind_cb.currentData()),
                tensile_kn=self.st_ten_sp.value(),
                plate_kn=self.st_ten_sp.value(),
                bond_strength_kn_m=self.st_bond_sp.value(),
                application=self.st_app_cb.currentText(),
            )
            bolts: list[dict[str, Any]] = []
            for r in range(self.bolt_tbl.rowCount()):
                lbl = _cell_text(self.bolt_tbl, r, 0).strip() or f"Bolt {r + 1}"
                hx = float(_cell_text(self.bolt_tbl, r, 1))
                hy = float(_cell_text(self.bolt_tbl, r, 2))
                hz = float(_cell_text(self.bolt_tbl, r, 3))
                tx = float(_cell_text(self.bolt_tbl, r, 4))
                ty = float(_cell_text(self.bolt_tbl, r, 5))
                tz = float(_cell_text(self.bolt_tbl, r, 6))
                b_stage = max(0, int(float(_cell_text(self.bolt_tbl, r, 7))))
                bolts.append(
                    {
                        "head": [hx, hy, hz],
                        "tip": [tx, ty, tz],
                        "type": st.name,
                        "label": lbl,
                        "from_stage": b_stage,
                    }
                )

            self.patch_loads = patches
            self.support_types = [st] if bolts else []
            self.bolts = bolts
            self.tension_crack = (
                TensionCrack3D(self.tc_depth_sp.value(), self.tc_water_sp.value())
                if self.tc_depth_sp.value() > 0.0
                else None
            )
        except (ValueError, AttributeError) as exc:
            QMessageBox.warning(self, "3D Loads & Bolts", f"Invalid entry: {exc}")
            return
        self.accept()
