"""3D geotechnical materials and constitutive model editor dialog."""

from __future__ import annotations

from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from slipsurface3d.materials.models import MODEL_LABELS
from slipsurface3d.project import PALETTE_3D, MaterialSpec3D
from slipsurface3d.ui.forms import _dspin

# Editable parameters of the constitutive models that share a generic form page:
# (MaterialSpec3D attribute, label, min, max, decimals, step, unit suffix)
_GENERIC_MODEL_FIELDS: dict[str, list[tuple[str, str, float, float, int, float, str]]] = {
    "HBD": [
        ("sigma_ci", "Intact UCS σ_ci:", 10.0, 500_000.0, 1, 1000.0, "kPa"),
        ("hb_mb", "mb:", 0.001, 50.0, 4, 0.1, ""),
        ("hb_s", "s:", 0.0, 1.0, 6, 0.001, ""),
        ("hb_a", "a:", 0.5, 0.67, 4, 0.005, ""),
    ],
    "BB": [
        ("bb_phir", "Residual Friction φr:", 0.0, 85.0, 2, 1.0, "deg"),
        ("bb_jrc", "Joint Roughness JRC:", 0.0, 20.0, 2, 1.0, ""),
        ("bb_jcs", "Joint Wall Strength JCS:", 1.0, 1_000_000.0, 1, 1000.0, "kPa"),
        ("bb_l0", "Lab Joint Length L0:", 0.001, 100.0, 3, 0.05, "m"),
        ("bb_ln", "Field Joint Length Ln:", 0.001, 1000.0, 3, 0.5, "m"),
    ],
    "PC": [
        ("pc_a", "Coefficient a:", 0.0001, 1000.0, 4, 0.1, ""),
        ("pc_b", "Exponent b:", 0.01, 1.0, 4, 0.05, ""),
        ("pc_c", "Cohesive Intercept c:", 0.0, 100_000.0, 2, 1.0, "kPa"),
        ("pc_d", "Tensile Shift d:", 0.0, 100_000.0, 2, 1.0, "kPa"),
    ],
    "PL": [
        ("coefficient", "Coefficient:", 0.0001, 1000.0, 4, 0.05, ""),
        ("exponent", "Exponent:", 0.01, 1.0, 4, 0.05, ""),
        ("reference_pressure", "Reference Pressure:", 0.01, 100_000.0, 2, 10.0, "kPa"),
    ],
    "SH": [
        ("shansep_s", "Normally Consolidated Ratio S:", 0.01, 2.0, 3, 0.01, ""),
        ("shansep_m", "OCR Exponent m:", 0.0, 2.0, 3, 0.05, ""),
        ("ocr", "OCR at Top:", 1.0, 100.0, 2, 0.5, ""),
        ("ocr_bottom", "OCR at Bottom:", 1.0, 100.0, 2, 0.5, ""),
        ("z_top", "Top Elevation z_top:", -500.0, 1000.0, 2, 1.0, "m"),
        ("z_bottom", "Bottom Elevation z_bot:", -500.0, 1000.0, 2, 1.0, "m"),
        ("shansep_su_min", "Minimum su:", 0.0, 10_000.0, 2, 1.0, "kPa"),
    ],
}


class Materials3DDialog(QDialog):
    """Create, edit, recolor, and configure 3D constitutive material models."""

    def __init__(self, materials: list[MaterialSpec3D], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("3D Geotechnical Materials")
        self.resize(700, 460)
        self.materials: list[MaterialSpec3D] = [
            MaterialSpec3D.from_dict(m.__dict__.copy()) for m in materials
        ]
        self._idx = 0
        self._updating = False

        root = QHBoxLayout(self)
        left = QVBoxLayout()
        self.list_w = QListWidget()
        self.list_w.currentRowChanged.connect(self._on_row_changed)
        left.addWidget(self.list_w, 1)

        btn_row = QHBoxLayout()
        add_btn = QPushButton("+ Add")
        del_btn = QPushButton("− Remove")
        add_btn.clicked.connect(self._add_mat)
        del_btn.clicked.connect(self._del_mat)
        btn_row.addWidget(add_btn)
        btn_row.addWidget(del_btn)
        left.addLayout(btn_row)
        root.addLayout(left, 1)

        right = QVBoxLayout()
        common_box = QGroupBox("General & Unit Weights")
        cform = QFormLayout(common_box)
        self.name_ed = QLineEdit()
        self.model_cb = QComboBox()
        for code, label in MODEL_LABELS.items():
            self.model_cb.addItem(f"{label} ({code})", code)
        self.gamma_sp = _dspin(1.0, 50.0, 19.0, 2, 0.5, "kN/m³")
        self.gsat_sp = _dspin(1.0, 50.0, 20.0, 2, 0.5, "kN/m³")
        self.water_chk = QCheckBox("Pore pressure acts on base")
        self.hu_sp = _dspin(0.0, 1.5, 1.0, 2, 0.1)
        self.bbar_sp = _dspin(0.0, 1.0, 0.0, 2, 0.05)
        self.color_btn = QPushButton("Pick Color")
        self.color_btn.clicked.connect(self._pick_color)

        cform.addRow("Name:", self.name_ed)
        cform.addRow("Constitutive Model:", self.model_cb)
        cform.addRow("Unsaturated γ:", self.gamma_sp)
        cform.addRow("Saturated γ_sat:", self.gsat_sp)
        cform.addRow("", self.water_chk)
        cform.addRow("Water Factor Hu:", self.hu_sp)
        cform.addRow("Excess Pore B-bar:", self.bbar_sp)
        cform.addRow("Display Color:", self.color_btn)
        right.addWidget(common_box)

        # Stacked constitutive pages
        self.stack = QStackedWidget()
        self._model_codes = list(MODEL_LABELS.keys())

        # 0: MC
        w_mc = QGroupBox("Mohr-Coulomb Parameters")
        f_mc = QFormLayout(w_mc)
        self.c_sp = _dspin(0.0, 10_000.0, 10.0, 2, 1.0, "kPa")
        self.phi_sp = _dspin(0.0, 85.0, 30.0, 2, 1.0, "deg")
        f_mc.addRow("Cohesion c':", self.c_sp)
        f_mc.addRow("Friction Angle φ':", self.phi_sp)
        self.stack.addWidget(w_mc)

        # 1: UD
        w_ud = QGroupBox("Undrained (φ = 0)")
        f_ud = QFormLayout(w_ud)
        self.su_sp = _dspin(0.0, 10_000.0, 40.0, 2, 2.0, "kPa")
        f_ud.addRow("Undrained Shear Strength su:", self.su_sp)
        self.stack.addWidget(w_ud)

        # 2: UDG
        w_udg = QGroupBox("Depth-Linear Undrained su(z)")
        f_udg = QFormLayout(w_udg)
        self.sut_sp = _dspin(0.0, 10_000.0, 25.0, 2, 2.0, "kPa")
        self.sub_sp = _dspin(0.0, 10_000.0, 55.0, 2, 2.0, "kPa")
        self.zt_sp = _dspin(-500.0, 1000.0, 10.0, 2, 1.0, "m")
        self.zb_sp = _dspin(-500.0, 1000.0, 0.0, 2, 1.0, "m")
        f_udg.addRow("su at Top:", self.sut_sp)
        f_udg.addRow("su at Bottom:", self.sub_sp)
        f_udg.addRow("Top Elevation z_top:", self.zt_sp)
        f_udg.addRow("Bottom Elevation z_bot:", self.zb_sp)
        self.stack.addWidget(w_udg)

        # 3: HB
        w_hb = QGroupBox("Generalized Hoek-Brown (GSI, mi, D)")
        f_hb = QFormLayout(w_hb)
        self.sci_sp = _dspin(10.0, 500_000.0, 25_000.0, 1, 1000.0, "kPa")
        self.gsi_sp = _dspin(1.0, 100.0, 50.0, 1, 5.0)
        self.mi_sp = _dspin(1.0, 50.0, 10.0, 1, 1.0)
        self.d_sp = _dspin(0.0, 1.0, 0.0, 2, 0.1)
        f_hb.addRow("Intact UCS σ_ci:", self.sci_sp)
        f_hb.addRow("GSI:", self.gsi_sp)
        f_hb.addRow("mi:", self.mi_sp)
        f_hb.addRow("Disturbance D:", self.d_sp)
        self.stack.addWidget(w_hb)

        # 4..8: HBD, BB, PC, PL, SH compact generic pages + 9: ANISO3D
        self._generic_spins: dict[str, list[tuple[str, QDoubleSpinBox]]] = {}
        for code in ("HBD", "BB", "PC", "PL", "SH"):
            w_gen = QGroupBox(f"{MODEL_LABELS[code]} Parameters")
            fl = QFormLayout(w_gen)
            spins: list[tuple[str, QDoubleSpinBox]] = []
            for attr, label, lo, hi, dec, step, unit in _GENERIC_MODEL_FIELDS[code]:
                sp = _dspin(lo, hi, lo, dec, step, unit)
                fl.addRow(label, sp)
                spins.append((attr, sp))
            self._generic_spins[code] = spins
            self.stack.addWidget(w_gen)

        w_an = QGroupBox("3D Anisotropic Bedding (Dip / Dip-Direction)")
        f_an = QFormLayout(w_an)
        self.cmass_sp = _dspin(0.0, 10_000.0, 40.0, 2, 2.0, "kPa")
        self.phimass_sp = _dspin(0.0, 85.0, 35.0, 2, 1.0, "deg")
        self.cbed_sp = _dspin(0.0, 10_000.0, 5.0, 2, 1.0, "kPa")
        self.phibed_sp = _dspin(0.0, 85.0, 18.0, 2, 1.0, "deg")
        self.dip_sp = _dspin(0.0, 89.0, 20.0, 1, 2.0, "deg")
        self.dipdir_sp = _dspin(0.0, 360.0, 180.0, 1, 5.0, "deg")
        f_an.addRow("Rock Mass c':", self.cmass_sp)
        f_an.addRow("Rock Mass φ':", self.phimass_sp)
        f_an.addRow("Bedding Joint c'_j:", self.cbed_sp)
        f_an.addRow("Bedding Joint φ'_j:", self.phibed_sp)
        f_an.addRow("Bedding Dip:", self.dip_sp)
        f_an.addRow("Bedding Dip-Direction:", self.dipdir_sp)
        self.stack.addWidget(w_an)

        # Shear / Normal function (tabulated envelope)
        w_sn = QGroupBox("Shear / Normal Function")
        f_sn = QVBoxLayout(w_sn)
        f_sn.addWidget(
            QLabel(
                "One point per line: σn, τ  [kPa]. Piecewise linear; the last segment's "
                "slope continues beyond the final point."
            )
        )
        self.sn_edit = QPlainTextEdit()
        self.sn_edit.setPlaceholderText("0, 0\n100, 60\n300, 150")
        f_sn.addWidget(self.sn_edit, 1)
        self.stack.addWidget(w_sn)

        # Infinite strength
        w_inf = QGroupBox("Infinite Strength")
        f_inf = QVBoxLayout(w_inf)
        inf_lbl = QLabel(
            "No slip surface may pass through this material (bedrock, mass concrete). "
            "Trial surfaces whose base enters it are rejected; its weight still loads "
            "the columns above a slip surface."
        )
        inf_lbl.setWordWrap(True)
        f_inf.addWidget(inf_lbl)
        f_inf.addStretch(1)
        self.stack.addWidget(w_inf)

        if self.stack.count() != len(self._model_codes):
            raise RuntimeError("Material dialog pages are out of sync with MODEL_LABELS.")

        right.addWidget(self.stack)

        btns = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        btns.accepted.connect(self._on_accept)
        btns.rejected.connect(self.reject)
        right.addWidget(btns)
        root.addLayout(right, 2)

        self.model_cb.currentIndexChanged.connect(self._on_model_combo)
        self._refresh_list()
        self.list_w.setCurrentRow(0)

    def _refresh_list(self) -> None:
        self._updating = True
        self.list_w.clear()
        for m in self.materials:
            self.list_w.addItem(f"{m.name} [{m.model}]")
        self._updating = False

    def _save_current(self) -> None:
        if self._updating or not (0 <= self._idx < len(self.materials)):
            return
        m = self.materials[self._idx]
        m.name = self.name_ed.text().strip() or f"Material {self._idx + 1}"
        m.model = str(self.model_cb.currentData())
        m.gamma = self.gamma_sp.value()
        m.gamma_sat = self.gsat_sp.value()
        m.use_water = self.water_chk.isChecked()
        m.hu = self.hu_sp.value()
        m.bbar = self.bbar_sp.value()
        m.c = self.c_sp.value()
        m.phi = self.phi_sp.value()
        m.su = self.su_sp.value()
        m.su_top = self.sut_sp.value()
        m.su_bottom = self.sub_sp.value()
        m.z_top = self.zt_sp.value()
        m.z_bottom = self.zb_sp.value()
        m.sigma_ci = self.sci_sp.value()
        m.gsi = self.gsi_sp.value()
        m.mi = self.mi_sp.value()
        m.d = self.d_sp.value()
        m.c_mass = self.cmass_sp.value()
        m.phi_mass = self.phimass_sp.value()
        m.c_bedding = self.cbed_sp.value()
        m.phi_bedding = self.phibed_sp.value()
        m.dip_deg = self.dip_sp.value()
        m.dip_dir_deg = self.dipdir_sp.value()
        # Generic pages share some attributes with the fixed pages (sigma_ci, z_top...),
        # so only the page of the selected model is written back.
        for attr, sp in self._generic_spins.get(m.model, []):
            setattr(m, attr, sp.value())
        table = self._parse_sn_table()
        if table is not None:
            m.sn_table = table

    def _parse_sn_table(self) -> list[list[float]] | None:
        """Parse the shear/normal editor; ``None`` when the text is not a valid table."""
        rows: list[list[float]] = []
        for line in self.sn_edit.toPlainText().splitlines():
            parts = line.replace(";", ",").replace("\t", ",").split(",")
            parts = [p.strip() for p in parts if p.strip()]
            if not parts:
                continue
            if len(parts) != 2:
                return None
            try:
                rows.append([float(parts[0]), float(parts[1])])
            except ValueError:
                return None
        return rows if len(rows) >= 2 else None

    def _load_current(self) -> None:
        if not (0 <= self._idx < len(self.materials)):
            return
        self._updating = True
        m = self.materials[self._idx]
        self.name_ed.setText(m.name)
        idx_c = max(0, self.model_cb.findData(m.model))
        self.model_cb.setCurrentIndex(idx_c)
        self.stack.setCurrentIndex(idx_c)
        self.gamma_sp.setValue(m.gamma)
        self.gsat_sp.setValue(m.gamma_sat)
        self.water_chk.setChecked(m.use_water)
        self.hu_sp.setValue(m.hu)
        self.bbar_sp.setValue(m.bbar)
        self.color_btn.setStyleSheet(
            f"background-color: {m.color}; color: #0f172a; font-weight: bold;"
        )
        self.c_sp.setValue(m.c)
        self.phi_sp.setValue(m.phi)
        self.su_sp.setValue(m.su)
        self.sut_sp.setValue(m.su_top)
        self.sub_sp.setValue(m.su_bottom)
        self.zt_sp.setValue(m.z_top)
        self.zb_sp.setValue(m.z_bottom)
        self.sci_sp.setValue(m.sigma_ci)
        self.gsi_sp.setValue(m.gsi)
        self.mi_sp.setValue(m.mi)
        self.d_sp.setValue(m.d)
        self.cmass_sp.setValue(m.c_mass)
        self.phimass_sp.setValue(m.phi_mass)
        self.cbed_sp.setValue(m.c_bedding)
        self.phibed_sp.setValue(m.phi_bedding)
        self.dip_sp.setValue(m.dip_deg)
        self.dipdir_sp.setValue(m.dip_dir_deg)
        for spins in self._generic_spins.values():
            for attr, sp in spins:
                sp.setValue(float(getattr(m, attr)))
        self.sn_edit.setPlainText("\n".join(f"{a:g}, {b:g}" for a, b in m.sn_table))
        self._updating = False

    def _on_row_changed(self, row: int) -> None:
        if self._updating or row < 0:
            return
        self._save_current()
        self._idx = row
        self._load_current()

    def _on_model_combo(self, idx: int) -> None:
        if idx >= 0:
            self.stack.setCurrentIndex(idx)

    def _pick_color(self) -> None:
        m = self.materials[self._idx]
        col = QColorDialog.getColor(QColor(m.color), self, "Select Material Color")
        if col.isValid():
            m.color = col.name()
            self.color_btn.setStyleSheet(
                f"background-color: {m.color}; color: #0f172a; font-weight: bold;"
            )

    def _add_mat(self) -> None:
        self._save_current()
        k = len(self.materials) + 1
        col = PALETTE_3D[(k - 1) % len(PALETTE_3D)]
        self.materials.append(MaterialSpec3D(name=f"Soil {k}", color=col))
        self._refresh_list()
        self.list_w.setCurrentRow(len(self.materials) - 1)

    def _del_mat(self) -> None:
        if len(self.materials) <= 1:
            QMessageBox.information(self, "Materials", "At least one material must remain.")
            return
        del self.materials[self._idx]
        self._idx = max(0, self._idx - 1)
        self._refresh_list()
        self.list_w.setCurrentRow(self._idx)
        self._load_current()

    def _on_accept(self) -> None:
        self._save_current()
        names = [m.name for m in self.materials]
        if len(set(names)) != len(names):
            QMessageBox.warning(self, "Materials", "Material names must be unique.")
            return
        if (
            0 <= self._idx < len(self.materials)
            and self.materials[self._idx].model == "SN"
            and self._parse_sn_table() is None
        ):
            QMessageBox.warning(
                self,
                "Materials",
                "The shear / normal function needs at least two lines of the form 'σn, τ'.",
            )
            return
        for m in self.materials:
            try:
                m.to_material()
            except ValueError as exc:
                QMessageBox.warning(self, "Materials", str(exc))
                return
        self.accept()
