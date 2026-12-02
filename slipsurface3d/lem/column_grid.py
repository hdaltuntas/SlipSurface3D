"""3D Method of Columns data structures: options, support hits, and ColumnGrid."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pyvista as pv

from slipsurface3d.geometry.surfaces import SlipSurface3D
from slipsurface3d.loads.supports import LoadSet3D
from slipsurface3d.materials.models import Material3D

GAMMA_W = 9.81  # kN/m^3


class ColumnDiscretizationError(ValueError):
    """Raised when a trial 3D slip surface produces no valid/admissible column set."""


@dataclass
class ColumnOptions:
    nx: int = 28
    ny: int = 24
    n_sub: int = 20
    gamma_w: float = GAMMA_W
    pore_mode: str = "water_table"  # water_table | ru | none
    ru: float = 0.0
    kh: float = 0.0
    kv: float = 0.0  # positive upward: Wv = (1 - kv) * W
    sliding_mode: str = "auto"  # auto | right_to_left | left_to_right | custom
    azimuth_deg: float = 180.0
    min_depth: float = 0.05
    min_columns: int = 6
    loads: LoadSet3D | None = None
    pore_pressure_fn: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray] | None = None


@dataclass
class SupportHit3D:
    """Record of a 3D reinforcement bolt intersecting the basal slip surface."""

    label: str
    hit_xyz: np.ndarray
    force_xyz_kn: np.ndarray  # force vector [kN] exerted BY bolt ON sliding mass
    capacity_kn: float
    application: str  # active | passive
    kind: str
    col_idx: int


@dataclass
class ColumnGrid:
    """Active 3D columns for a given slip surface and sliding azimuth."""

    # Plan coordinates & cell geometry (length = n_cols)
    ix: np.ndarray
    iy: np.ndarray
    nx_grid: int
    ny_grid: int
    dx: float
    dy: float
    x: np.ndarray
    y: np.ndarray
    z_base: np.ndarray
    z_top: np.ndarray
    z_cg: np.ndarray
    h: np.ndarray
    dA: np.ndarray  # dx * dy [m^2]
    area_base: np.ndarray  # true inclined 3D base area dA * J [m^2]

    # Sliding frame (azimuth_deg: +s = sliding direction, +t = transverse, +z = upward)
    azimuth_deg: float
    s: np.ndarray
    t: np.ndarray
    sc: float  # moment axis s-coordinate
    zc: float  # moment axis z-coordinate
    dz_dx: np.ndarray
    dz_dy: np.ndarray
    tan_alpha_s: np.ndarray  # -dz_b / ds (positive dipping downhill in +s)
    tan_alpha_t: np.ndarray  # -dz_b / dt
    alpha_s: np.ndarray  # arctan(tan_alpha_s) [rad]
    sin_alpha_s: np.ndarray
    cos_alpha_s: np.ndarray
    jacobian: np.ndarray  # sqrt(1 + tan^2(alpha_s) + tan^2(alpha_t))

    # Upward unit normal of column base in sliding frame (ns, nt, nz) and world frame (nx, ny, nz)
    ns: np.ndarray
    nt: np.ndarray
    nz: np.ndarray
    normal_xyz: np.ndarray  # (n_cols, 3)

    # Weights, pore pressures, materials
    W: np.ndarray  # total column weight [kN]
    u: np.ndarray  # basal pore-water pressure [kPa]
    u_excess: np.ndarray  # B-bar excess pore pressure [kPa]
    sigma_v_eff: np.ndarray  # effective vertical stress at base [kPa]
    mat_idx: np.ndarray  # index into `materials`
    materials: list[Material3D]
    material_colors: list[str]
    surface: SlipSurface3D

    # Seismic & external loads in sliding frame (+s downhill, +t transverse, +z upward)
    kh: float = 0.0
    kv: float = 0.0
    Qs_active: np.ndarray = field(default_factory=lambda: np.zeros(0))
    Qt_active: np.ndarray = field(default_factory=lambda: np.zeros(0))
    Qz_active: np.ndarray = field(default_factory=lambda: np.zeros(0))
    Ms_active: np.ndarray = field(
        default_factory=lambda: np.zeros(0)
    )  # CCW driving moment about (sc, zc)
    Qs_passive: np.ndarray = field(default_factory=lambda: np.zeros(0))
    Qt_passive: np.ndarray = field(default_factory=lambda: np.zeros(0))
    Qz_passive: np.ndarray = field(default_factory=lambda: np.zeros(0))
    Ms_passive: np.ndarray = field(default_factory=lambda: np.zeros(0))
    Fx_active: np.ndarray = field(default_factory=lambda: np.zeros(0))
    Fy_active: np.ndarray = field(default_factory=lambda: np.zeros(0))
    Fx_passive: np.ndarray = field(default_factory=lambda: np.zeros(0))
    Fy_passive: np.ndarray = field(default_factory=lambda: np.zeros(0))
    crack_water_force_s: float = 0.0
    crack_water_moment: float = 0.0
    support_hits: list[SupportHit3D] = field(default_factory=list)

    def reproject_azimuth(self, new_azimuth_deg: float) -> ColumnGrid:
        """Re-orient sliding-frame projections ``(s, t, alpha_s, ns, nt, Qs, Qt, Ms)`` to ``new_azimuth_deg``."""
        az = float(new_azimuth_deg) % 360.0
        psi = float(np.radians(az))
        sx, sy = float(np.cos(psi)), float(np.sin(psi))
        tx, ty = -sy, sx

        s = self.x * sx + self.y * sy
        t = self.x * tx + self.y * ty
        tan_as = -(self.dz_dx * sx + self.dz_dy * sy)
        tan_at = -(self.dz_dx * tx + self.dz_dy * ty)
        alpha_s = np.arctan(tan_as)
        sin_as = np.sin(alpha_s)
        cos_as = np.cos(alpha_s)
        ns = tan_as / self.jacobian
        nt = tan_at / self.jacobian

        rot = self.surface.rotation_center_sz(az)
        if rot is not None:
            sc, zc = rot
        else:
            sc = float(0.5 * (np.min(s) + np.max(s)))
            zc = float(np.max(self.z_top) + 0.6 * max(1.0, float(np.max(s) - np.min(s))))

        fx_a = self.Fx_active if len(self.Fx_active) == self.n else np.zeros(self.n)
        fy_a = self.Fy_active if len(self.Fy_active) == self.n else np.zeros(self.n)
        fx_p = self.Fx_passive if len(self.Fx_passive) == self.n else np.zeros(self.n)
        fy_p = self.Fy_passive if len(self.Fy_passive) == self.n else np.zeros(self.n)

        qs_a = fx_a * sx + fy_a * sy
        qt_a = fx_a * tx + fy_a * ty
        qs_p = fx_p * sx + fy_p * sy
        qt_p = fx_p * tx + fy_p * ty
        ms_a = (s - sc) * self.Qz_active - (self.z_top - zc) * qs_a
        ms_p = (s - sc) * self.Qz_passive - (self.z_base - zc) * qs_p

        return ColumnGrid(
            ix=self.ix,
            iy=self.iy,
            nx_grid=self.nx_grid,
            ny_grid=self.ny_grid,
            dx=self.dx,
            dy=self.dy,
            x=self.x,
            y=self.y,
            z_base=self.z_base,
            z_top=self.z_top,
            z_cg=self.z_cg,
            h=self.h,
            dA=self.dA,
            area_base=self.area_base,
            azimuth_deg=az,
            s=s,
            t=t,
            sc=sc,
            zc=zc,
            dz_dx=self.dz_dx,
            dz_dy=self.dz_dy,
            tan_alpha_s=tan_as,
            tan_alpha_t=tan_at,
            alpha_s=alpha_s,
            sin_alpha_s=sin_as,
            cos_alpha_s=cos_as,
            jacobian=self.jacobian,
            ns=ns,
            nt=nt,
            nz=self.nz,
            normal_xyz=self.normal_xyz,
            W=self.W,
            u=self.u,
            u_excess=self.u_excess,
            sigma_v_eff=self.sigma_v_eff,
            mat_idx=self.mat_idx,
            materials=self.materials,
            material_colors=self.material_colors,
            surface=self.surface,
            kh=self.kh,
            kv=self.kv,
            Qs_active=qs_a,
            Qt_active=qt_a,
            Qz_active=self.Qz_active,
            Ms_active=ms_a,
            Qs_passive=qs_p,
            Qt_passive=qt_p,
            Qz_passive=self.Qz_passive,
            Ms_passive=ms_p,
            Fx_active=fx_a,
            Fy_active=fy_a,
            Fx_passive=fx_p,
            Fy_passive=fy_p,
            crack_water_force_s=self.crack_water_force_s,
            crack_water_moment=self.crack_water_moment,
            support_hits=self.support_hits,
        )

    @property
    def n(self) -> int:
        return int(len(self.x))

    @property
    def total_volume(self) -> float:
        return float(np.sum(self.h * self.dA))

    @property
    def total_weight(self) -> float:
        return float(np.sum(self.W))

    @property
    def max_depth(self) -> float:
        return float(np.max(self.h)) if self.n > 0 else 0.0

    @property
    def Wv(self) -> np.ndarray:
        """Downward vertical gravity-seismic force (1 - kv) * W [kN]."""
        return self.W * (1.0 - self.kv)

    @property
    def Fh(self) -> np.ndarray:
        """Horizontal pseudo-static force kh * W [kN] in +s sliding direction."""
        return self.W * self.kh

    def to_hex_mesh(
        self,
        sigma_n_eff: np.ndarray | None = None,
        tau_mob: np.ndarray | None = None,
    ) -> pv.UnstructuredGrid:
        """Build a 3D hexahedral PyVista UnstructuredGrid of all active columns."""
        n = self.n
        if n == 0:
            return pv.UnstructuredGrid()

        hx = 0.5 * self.dx
        hy = 0.5 * self.dy
        # 8 corner points per column (VTK_HEXAHEDRON = cell type 12)
        # Bottom face (0..3) sloped lightly with dz_dx, dz_dy; top face (4..7) at z_top
        cx = np.array([-hx, +hx, +hx, -hx, -hx, +hx, +hx, -hx], dtype=float)
        cy = np.array([-hy, -hy, +hy, +hy, -hy, -hy, +hy, +hy], dtype=float)

        px = self.x[:, None] + cx[None, :]
        py = self.y[:, None] + cy[None, :]

        zb_corners = (
            self.z_base[:, None]
            + self.dz_dx[:, None] * cx[None, :4]
            + self.dz_dy[:, None] * cy[None, :4]
        )
        zt_corners = np.broadcast_to(self.z_top[:, None], (n, 4)).copy()
        zb_corners = np.minimum(zb_corners, zt_corners - 1e-4)
        pz = np.concatenate([zb_corners, zt_corners], axis=1)

        points = np.column_stack([px.ravel(), py.ravel(), pz.ravel()])
        conn = np.arange(8 * n, dtype=np.int64).reshape(n, 8)
        cells = np.hstack([np.full((n, 1), 8, dtype=np.int64), conn]).ravel()
        celltypes = np.full(n, 12, dtype=np.uint8)  # 12 == VTK_HEXAHEDRON

        ugrid = pv.UnstructuredGrid(cells, celltypes, points)
        ugrid.cell_data["ColumnIndex"] = np.arange(n, dtype=np.int32)
        ugrid.cell_data["MaterialID"] = self.mat_idx.astype(np.int32)
        ugrid.cell_data["Height_m"] = self.h
        ugrid.cell_data["Weight_kN"] = self.W
        ugrid.cell_data["PorePressure_kPa"] = self.u
        ugrid.cell_data["SigmaV_Eff_kPa"] = self.sigma_v_eff
        ugrid.cell_data["BaseDip_deg"] = np.degrees(self.alpha_s)
        if sigma_n_eff is not None and len(sigma_n_eff) == n:
            ugrid.cell_data["SigmaN_Eff_kPa"] = np.asarray(sigma_n_eff, dtype=float)
        if tau_mob is not None and len(tau_mob) == n:
            ugrid.cell_data["TauMob_kPa"] = np.asarray(tau_mob, dtype=float)
        return ugrid
