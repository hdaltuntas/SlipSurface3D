"""Non-ellipsoidal 3D slip surfaces: spline patches, meshes, implicit manifolds, and rock wedges."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pyvista as pv
from scipy.interpolate import LinearNDInterpolator, RectBivariateSpline

from slipsurface3d.geometry.intersection import (
    MAX_VERTICAL_HITS,
    VerticalMeshIndex,
    empty_hit_buffers,
    graph_hits_from_z,
    orient_triangles,
    ray_triangle_hits,
)
from slipsurface3d.geometry.surfaces_base import EllipsoidSurface, SlipSurface3D


@dataclass
class SplinePatchSurface(SlipSurface3D):
    """Non-ellipsoidal 3D slip surface parameterized by a tensor-product control grid.

    ``control_dz`` has shape ``(nu, nv)`` over normalized coordinates ``(u/rx, v/ry) in [-1, 1]^2``
    and perturbs ``base`` smoothly via ``z = z_base + (1 - rho^2) * S(u/rx, v/ry)``.
    """

    base: EllipsoidSurface
    control_dz: np.ndarray
    _spline: RectBivariateSpline = field(init=False, repr=False)

    def __post_init__(self) -> None:
        arr = np.asarray(self.control_dz, dtype=float)
        if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 2 or not np.all(np.isfinite(arr)):
            raise ValueError("control_dz must be a finite 2D array with shape (nu>=2, nv>=2).")
        self.control_dz = arr
        ug = np.linspace(-1.0, 1.0, arr.shape[0])
        vg = np.linspace(-1.0, 1.0, arr.shape[1])
        kx = min(3, arr.shape[0] - 1)
        ky = min(3, arr.shape[1] - 1)
        self._spline = RectBivariateSpline(ug, vg, arr, kx=kx, ky=ky)

    def z(self, x: Any, y: Any) -> np.ndarray:
        xa, ya = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        zb = self.base.z(xa, ya)
        inside = np.isfinite(zb)
        if not np.any(inside):
            return zb
        u, v, _, _ = self.base._local_uv(xa[inside], ya[inside])
        un = u / self.base.rx
        vn = v / self.base.ry
        rho2 = un * un + vn * vn
        dz = self._spline.ev(un, vn) * np.maximum(1.0 - rho2, 0.0)
        out = zb.copy()
        out[inside] = zb[inside] + dz
        return out

    def gradients(self, x: Any, y: Any, eps: float = 1e-5) -> tuple[np.ndarray, np.ndarray]:
        xa, ya = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        zb = self.base.z(xa, ya)
        bdz_dx, bdz_dy = self.base.gradients(xa, ya, eps=eps)
        inside = np.isfinite(zb) & np.isfinite(bdz_dx) & np.isfinite(bdz_dy)
        if not np.any(inside):
            return bdz_dx, bdz_dy
        u, v, ca, sa = self.base._local_uv(xa[inside], ya[inside])
        un = u / self.base.rx
        vn = v / self.base.ry
        rho2 = un * un + vn * vn
        taper = np.maximum(1.0 - rho2, 0.0)
        s_val = self._spline.ev(un, vn)
        su = self._spline.ev(un, vn, dx=1, dy=0)
        sv = self._spline.ev(un, vn, dx=0, dy=1)
        active_taper = rho2 < 1.0
        d_du = np.where(active_taper, (su * taper - 2.0 * un * s_val) / self.base.rx, 0.0)
        d_dv = np.where(active_taper, (sv * taper - 2.0 * vn * s_val) / self.base.ry, 0.0)
        ddx = d_du * ca - d_dv * sa
        ddy = d_du * sa + d_dv * ca
        out_x = bdz_dx.copy()
        out_y = bdz_dy.copy()
        out_x[inside] = bdz_dx[inside] + ddx
        out_y[inside] = bdz_dy[inside] + ddy
        return out_x, out_y

    def rotation_center_sz(self, azimuth_deg: float) -> tuple[float, float]:
        return self.base.rotation_center_sz(azimuth_deg)

    def footprint_bounds(self) -> tuple[float, float, float, float]:
        return self.base.footprint_bounds()

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "spline_patch",
            "base": self.base.to_dict(),
            "control_dz": self.control_dz.tolist(),
        }


@dataclass
class MeshSlipSurface(SlipSurface3D):
    """User-defined 3D slip surface from scattered vertices, optionally with triangles.

    Without ``faces`` the surface is a heightfield interpolated over ``(x, y)``.
    With ``faces`` a vertical ray may intersect several sheets (overhangs, folds, closed bowls).

    Triangle winding decides which hits are floors (``n_z > 0``) and which are roofs, and
    imported files have no reliable convention, so ``auto_orient`` rewinds the triangles
    (see ``orient_triangles``): closed meshes inward, open meshes to a net upward normal.
    Set ``auto_orient=False`` to keep the supplied winding verbatim.
    """

    vertices: np.ndarray
    faces: np.ndarray | None = None
    auto_orient: bool = True
    _interp: LinearNDInterpolator = field(init=False, repr=False)
    _z_ray: float = field(init=False, repr=False)
    _index: VerticalMeshIndex | None = field(init=False, repr=False, default=None)

    def __post_init__(self) -> None:
        pts = np.asarray(self.vertices, dtype=float)
        if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 3 or not np.all(np.isfinite(pts)):
            raise ValueError("MeshSlipSurface requires at least 3 finite (x, y, z) vertices.")
        self.vertices = pts
        self._z_ray = float(np.max(pts[:, 2]) + max(1.0, 0.05 * np.ptp(pts[:, 2])))
        if self.faces is not None:
            faces = np.asarray(self.faces, dtype=np.int64)
            if faces.ndim != 2 or faces.shape[1] != 3 or len(faces) < 1:
                raise ValueError("MeshSlipSurface.faces must be an (M, 3) triangle index array.")
            if int(np.min(faces)) < 0 or int(np.max(faces)) >= len(pts):
                raise ValueError("MeshSlipSurface.faces indexes a missing vertex.")
            self.faces = orient_triangles(pts, faces) if self.auto_orient else faces
            self._index = VerticalMeshIndex(pts, self.faces)
        self._interp = LinearNDInterpolator(pts[:, :2], pts[:, 2], fill_value=np.nan)

    @property
    def graph_valued(self) -> bool:  # type: ignore[override]
        return self.faces is None

    @classmethod
    def from_polydata(cls, mesh: pv.DataSet) -> MeshSlipSurface:
        surf = mesh.extract_surface(algorithm="dataset_surface").triangulate().clean()
        pts = np.asarray(surf.points, dtype=float)
        if surf.n_cells == 0 or len(pts) < 3:
            raise ValueError("PolyData slip surface has no triangles.")
        faces_raw = np.asarray(surf.faces, dtype=np.int64).reshape(-1, 4)
        return cls(vertices=pts, faces=faces_raw[:, 1:4])

    def z(self, x: Any, y: Any) -> np.ndarray:
        xa, ya = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        if self.faces is None:
            vals = self._interp(xa.ravel(), ya.ravel())
            return np.asarray(vals, dtype=float).reshape(xa.shape)
        z_min = float(np.min(self.vertices[:, 2]) - 1.0)
        return self.sample_base(xa, ya, self._z_ray, z_min).z

    def vertical_hits(
        self, x: Any, y: Any, *, max_hits: int = MAX_VERTICAL_HITS
    ) -> tuple[np.ndarray, np.ndarray]:
        xa, ya = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        if self.faces is None:
            zb = np.asarray(self._interp(xa.ravel(), ya.ravel()), dtype=float).reshape(xa.shape)
            dz_dx, dz_dy = super().gradients(xa, ya)
            return graph_hits_from_z(zb, dz_dx, dz_dy, max_hits=max_hits)
        assert self._index is not None
        return self._index.hits(xa, ya, max_hits=max_hits)

    def intersect_segment(
        self,
        a: np.ndarray,
        b: np.ndarray,
        n_samples: int = 65,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        if self.faces is None:
            return super().intersect_segment(a, b, n_samples=n_samples)
        a = np.asarray(a, dtype=float).reshape(3)
        b = np.asarray(b, dtype=float).reshape(3)
        ab = b - a
        length = float(np.linalg.norm(ab))
        if length <= 1e-9:
            return None
        direction = ab / length
        xyz, nrm = ray_triangle_hits(
            a.reshape(1, 3), direction, self.vertices, self.faces, t_min=1e-9, t_max=length
        )
        if not np.isfinite(xyz[0, 0, 0]):
            return None
        n = nrm[0, 0]
        n_len = float(np.linalg.norm(n))
        if n_len < 1e-12:
            return None
        if n[2] < 0.0:
            n = -n
            n_len = float(np.linalg.norm(n))
        return xyz[0, 0], n / n_len

    def to_mesh(
        self,
        x_bounds: tuple[float, float],
        y_bounds: tuple[float, float],
        ground_fn: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
        nx: int = 72,
        ny: int = 72,
    ) -> pv.PolyData:
        if self.faces is None:
            return super().to_mesh(x_bounds, y_bounds, ground_fn=ground_fn, nx=nx, ny=ny)
        n = len(self.faces)
        faces = np.hstack([np.full((n, 1), 3, dtype=np.int64), self.faces]).ravel()
        poly = pv.PolyData(self.vertices, faces)
        x0, x1 = x_bounds
        y0, y1 = y_bounds
        in_xy = (
            (self.vertices[:, 0] >= x0)
            & (self.vertices[:, 0] <= x1)
            & (self.vertices[:, 1] >= y0)
            & (self.vertices[:, 1] <= y1)
        )
        if not np.any(in_xy):
            return pv.PolyData()
        return poly

    def footprint_bounds(self) -> tuple[float, float, float, float]:
        return (
            float(np.min(self.vertices[:, 0])),
            float(np.max(self.vertices[:, 0])),
            float(np.min(self.vertices[:, 1])),
            float(np.max(self.vertices[:, 1])),
        )

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "kind": "mesh",
            "vertices": self.vertices.tolist(),
        }
        if self.faces is not None:
            payload["faces"] = self.faces.tolist()
            payload["auto_orient"] = bool(self.auto_orient)
        return payload


@dataclass
class ImplicitSlipSurface(SlipSurface3D):
    """General F(x, y, z) = 0 slip manifold sampled by vertical line search.

    ``F < 0`` is treated as the interior / sliding-mass side, so ``n = -∇F / |∇F|``.

    Scripting-only: ``fn`` and ``grad_fn`` are Python callables, so ``to_dict`` records
    only the name and bounds and ``surface_from_dict`` refuses to rebuild the surface. A
    project using one cannot be reopened from its ``.slp3d.json``; export the surface as
    a triangle mesh (``MeshSlipSurface``) when it has to be saved.
    """

    fn: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]
    grad_fn: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]
    bounds: tuple[float, float, float, float, float, float]
    n_z_scan: int = 48
    name: str = "implicit"
    graph_valued: bool = False

    def footprint_bounds(self) -> tuple[float, float, float, float]:
        return (
            float(self.bounds[0]),
            float(self.bounds[1]),
            float(self.bounds[2]),
            float(self.bounds[3]),
        )

    def z(self, x: Any, y: Any) -> np.ndarray:
        xa, ya = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        return self.sample_base(xa, ya, self.bounds[5], self.bounds[4]).z

    def vertical_hits(
        self, x: Any, y: Any, *, max_hits: int = MAX_VERTICAL_HITS
    ) -> tuple[np.ndarray, np.ndarray]:
        xa, ya = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        x0, x1, y0, y1, z0, z1 = (float(v) for v in self.bounds)
        inside = (xa >= x0) & (xa <= x1) & (ya >= y0) & (ya <= y1)
        zs = np.linspace(z1, z0, max(8, int(self.n_z_scan)))
        layers = [np.asarray(self.fn(xa, ya, np.full(xa.shape, zc)), dtype=float) for zc in zs]
        f_stack = np.stack(layers, axis=-1)
        z_hits, normals = empty_hit_buffers(xa.shape, max_hits=max_hits)
        slot = np.zeros(xa.shape, dtype=int)
        for k in range(len(zs) - 1):
            f0 = f_stack[..., k]
            f1 = f_stack[..., k + 1]
            crossed = (
                inside
                & np.isfinite(f0)
                & np.isfinite(f1)
                & (f0 * f1 <= 0.0)
                & (np.abs(f1 - f0) > 1e-14)
            )
            if not np.any(crossed):
                continue
            z_root = zs[k] - f0 * (zs[k + 1] - zs[k]) / (f1 - f0)
            g = np.asarray(self.grad_fn(xa, ya, z_root), dtype=float)
            if g.shape == xa.shape + (3,):
                grad = g
            else:
                raise ValueError(
                    "ImplicitSlipSurface.grad_fn must return an array of shape (..., 3)."
                )
            ln = np.linalg.norm(grad, axis=-1, keepdims=True)
            n_into = np.where(ln > 1e-14, -grad / np.maximum(ln, 1e-14), np.nan)
            use = crossed & (slot < max_hits)
            if not np.any(use):
                continue
            # Write into the current slot per-point (slots may differ)
            for s in range(max_hits):
                here = use & (slot == s)
                if not np.any(here):
                    continue
                z_hits[..., s] = np.where(here, z_root, z_hits[..., s])
                normals[..., s, :] = np.where(here[..., None], n_into, normals[..., s, :])
            slot = slot + use.astype(int)
        return z_hits, normals

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "implicit",
            "name": self.name,
            "bounds": [float(v) for v in self.bounds],
            "n_z_scan": int(self.n_z_scan),
        }


@dataclass
class WedgePlane3D:
    """Single planar geological discontinuity (joint, bedding, fault, or tension-crack plane)."""

    dip_deg: float
    dip_dir_deg: float
    x0: float = 0.0
    y0: float = 0.0
    z0: float = 0.0
    name: str = "Joint"

    def __post_init__(self) -> None:
        if not 0.0 <= float(self.dip_deg) < 89.9:
            raise ValueError("WedgePlane3D dip_deg must lie in [0, 89.9) degrees.")

    def z(self, x: Any, y: Any) -> np.ndarray:
        xa, ya = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        slope = float(np.tan(np.radians(self.dip_deg)))
        az = float(np.radians(self.dip_dir_deg))
        return self.z0 - slope * ((xa - self.x0) * np.cos(az) + (ya - self.y0) * np.sin(az))

    def slope_xy(self) -> tuple[float, float]:
        slope = float(np.tan(np.radians(self.dip_deg)))
        az = float(np.radians(self.dip_dir_deg))
        return -slope * float(np.cos(az)), -slope * float(np.sin(az))

    def upward_normal(self) -> np.ndarray:
        a = float(np.radians(self.dip_deg))
        b = float(np.radians(self.dip_dir_deg))
        return np.array([np.sin(a) * np.cos(b), np.sin(a) * np.sin(b), np.cos(a)], dtype=float)

    def to_dict(self) -> dict[str, Any]:
        return {
            "dip_deg": float(self.dip_deg),
            "dip_dir_deg": float(self.dip_dir_deg),
            "x0": float(self.x0),
            "y0": float(self.y0),
            "z0": float(self.z0),
            "name": self.name,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> WedgePlane3D:
        return cls(
            dip_deg=float(d["dip_deg"]),
            dip_dir_deg=float(d["dip_dir_deg"]),
            x0=float(d.get("x0", 0.0)),
            y0=float(d.get("y0", 0.0)),
            z0=float(d.get("z0", 0.0)),
            name=str(d.get("name", "Joint")),
        )


@dataclass
class MultiPlaneWedgeSurface(SlipSurface3D):
    """3D rock wedge / fault-controlled slip surface formed by the upper envelope of >= 2 planes.

    Evaluates ``z_b(x, y) = max_k z_k(x, y)`` inside ``bounds = (x_min, x_max, y_min, y_max)``
    with exact piecewise-planar analytic gradients and kinematic intersection-line azimuth.
    """

    planes: list[WedgePlane3D]
    bounds: tuple[float, float, float, float] = (-1.0e4, 1.0e4, -1.0e4, 1.0e4)

    def __post_init__(self) -> None:
        if len(self.planes) < 1:
            raise ValueError("MultiPlaneWedgeSurface requires at least 1 WedgePlane3D.")

    def z(self, x: Any, y: Any) -> np.ndarray:
        xa, ya = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        x0, x1, y0, y1 = self.bounds
        inside = (xa >= x0) & (xa <= x1) & (ya >= y0) & (ya <= y1)
        z_env = np.full(xa.shape, -np.inf, dtype=float)
        for pl in self.planes:
            z_env = np.maximum(z_env, pl.z(xa, ya))
        return np.where(inside, z_env, np.nan)

    def gradients(self, x: Any, y: Any, eps: float = 1e-5) -> tuple[np.ndarray, np.ndarray]:
        del eps
        xa, ya = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        x0, x1, y0, y1 = self.bounds
        inside = (xa >= x0) & (xa <= x1) & (ya >= y0) & (ya <= y1)
        z_best = np.full(xa.shape, -np.inf, dtype=float)
        gx = np.full(xa.shape, np.nan, dtype=float)
        gy = np.full(xa.shape, np.nan, dtype=float)
        for pl in self.planes:
            zp = pl.z(xa, ya)
            sx, sy = pl.slope_xy()
            win = zp > z_best
            z_best = np.where(win, zp, z_best)
            gx = np.where(win, sx, gx)
            gy = np.where(win, sy, gy)
        return np.where(inside, gx, np.nan), np.where(inside, gy, np.nan)

    def kinematic_azimuth_deg(self) -> float:
        """Downhill plunge azimuth [deg] of the primary two-plane intersection line (or single dip_dir)."""
        if len(self.planes) == 1:
            return float(self.planes[0].dip_dir_deg) % 360.0
        n1 = self.planes[0].upward_normal()
        n2 = self.planes[1].upward_normal()
        line = np.cross(n1, n2)
        horiz = float(np.hypot(line[0], line[1]))
        if horiz < 1e-9:
            return float(self.planes[0].dip_dir_deg) % 360.0
        if line[2] > 0.0:
            line = -line
        elif abs(line[2]) <= 1e-12:
            # Horizontal intersection line: orient along mean dip direction
            d_mean = 0.5 * (n1[:2] + n2[:2])
            if float(np.dot(line[:2], d_mean)) < 0.0:
                line = -line
        return float(np.degrees(np.arctan2(line[1], line[0])) % 360.0)

    def intersection_plunge_deg(self) -> float:
        """Plunge angle [deg] below horizontal of the primary two-plane intersection line."""
        if len(self.planes) == 1:
            return float(self.planes[0].dip_deg)
        n1 = self.planes[0].upward_normal()
        n2 = self.planes[1].upward_normal()
        line = np.cross(n1, n2)
        norm_l = float(np.linalg.norm(line))
        if norm_l < 1e-12:
            return float(self.planes[0].dip_deg)
        if line[2] > 0.0:
            line = -line
        return float(np.degrees(np.arcsin(np.clip(-line[2] / norm_l, 0.0, 1.0))))

    def footprint_bounds(self) -> tuple[float, float, float, float]:
        return (
            float(self.bounds[0]),
            float(self.bounds[1]),
            float(self.bounds[2]),
            float(self.bounds[3]),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "multi_plane_wedge",
            "planes": [p.to_dict() for p in self.planes],
            "bounds": [float(v) for v in self.bounds],
        }
