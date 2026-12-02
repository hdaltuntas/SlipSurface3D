"""Base 3D slip surface ABC, ellipsoids, composite planes, and weak-layer clipping."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pyvista as pv

from slipsurface3d.geometry.intersection import (
    MAX_VERTICAL_HITS,
    NZ_FLOOR_MIN,
    BaseSample,
    graph_hits_from_z,
    pack_hits,
    pick_floor,
)


class SlipSurface3D(ABC):
    """3D basal slip surface: a heightfield, a closed manifold, or a folded triangle mesh.

    ``z(x, y)`` returns the floor sheet used as the Method-of-Columns base when no ground
    elevation is supplied (the highest intersection with positive ``n_z``). Column
    discretisation should call ``sample_base`` so roof-like hits (overhangs) are skipped.
    """

    graph_valued: bool = True

    @abstractmethod
    def z(self, x: Any, y: Any) -> np.ndarray:
        """Return floor-sheet elevation z_b(x, y), or NaN outside the surface footprint."""

    def gradients(self, x: Any, y: Any, eps: float = 1e-5) -> tuple[np.ndarray, np.ndarray]:
        """Return partial derivatives (dz_dx, dz_dy) of the floor sheet at (x, y)."""
        xa, ya = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        dz_dx = (self.z(xa + eps, ya) - self.z(xa - eps, ya)) / (2.0 * eps)
        dz_dy = (self.z(xa, ya + eps) - self.z(xa, ya - eps)) / (2.0 * eps)
        return dz_dx, dz_dy

    def vertical_hits(
        self, x: Any, y: Any, *, max_hits: int = MAX_VERTICAL_HITS
    ) -> tuple[np.ndarray, np.ndarray]:
        """All vertical-line intersections at (x, y).

        Returns ``(z_hits, normals)`` with ``z_hits`` shape ``(..., max_hits)`` sorted
        descending and NaN-padded, and ``normals`` shape ``(..., max_hits, 3)`` pointing
        into the sliding mass (``n_z > 0`` on a floor, ``n_z < 0`` on a roof).
        """
        xa, ya = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        zb = self.z(xa, ya)
        dz_dx, dz_dy = self.gradients(xa, ya)
        return graph_hits_from_z(zb, dz_dx, dz_dy, max_hits=max_hits)

    def sample_base(
        self,
        x: Any,
        y: Any,
        z_top: Any,
        z_min: Any,
        *,
        nz_min: float = NZ_FLOOR_MIN,
    ) -> BaseSample:
        """Basal hit of a downward ray from ``z_top``, skipping roof-like intersections."""
        xa, ya = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        zt = np.broadcast_to(np.asarray(z_top, dtype=float), xa.shape)
        zm = np.broadcast_to(np.asarray(z_min, dtype=float), xa.shape)
        z_hits, normals = self.vertical_hits(xa, ya)
        return pick_floor(z_hits, normals, zt, zm, nz_min=nz_min)

    def intersect_segment(
        self,
        a: np.ndarray,
        b: np.ndarray,
        n_samples: int = 65,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """First intersection of segment ``a -> b`` with the surface, plus the unit normal."""
        a = np.asarray(a, dtype=float).reshape(3)
        b = np.asarray(b, dtype=float).reshape(3)
        ab = b - a
        total = float(np.linalg.norm(ab))
        if total <= 1e-9:
            return None
        ts = np.linspace(0.0, 1.0, max(8, int(n_samples)))
        pts = a[None, :] + ts[:, None] * ab[None, :]
        z_top = float(np.max(pts[:, 2]) + 1.0)
        z_min = float(np.min(pts[:, 2]) - 1.0)
        samp = self.sample_base(pts[:, 0], pts[:, 1], z_top, z_min)
        diff = pts[:, 2] - samp.z
        valid = np.isfinite(diff)
        if int(np.count_nonzero(valid)) < 2:
            return None
        for k in range(len(ts) - 1):
            if valid[k] and valid[k + 1] and diff[k] >= 0.0 and diff[k + 1] < 0.0:
                denom = diff[k] - diff[k + 1]
                frac = float(diff[k] / denom) if abs(denom) > 1e-12 else 0.5
                t_hit = float(ts[k] + frac * (ts[k + 1] - ts[k]))
                xyz = a + t_hit * ab
                nrm = samp.normal_xyz[k]
                if not np.all(np.isfinite(nrm)):
                    nrm = samp.normal_xyz[k + 1]
                n_len = float(np.linalg.norm(nrm))
                if n_len < 1e-12:
                    return None
                return xyz, nrm / n_len
        return None

    def rotation_center_sz(self, azimuth_deg: float) -> tuple[float, float] | None:
        """Optional moment-equilibrium axis (s_c, z_c) in the sliding frame."""
        return None

    @abstractmethod
    def footprint_bounds(self) -> tuple[float, float, float, float]:
        """Bounding box (x_min, x_max, y_min, y_max) of the slip surface projection."""

    @abstractmethod
    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dictionary."""

    def to_mesh(
        self,
        x_bounds: tuple[float, float],
        y_bounds: tuple[float, float],
        ground_fn: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
        nx: int = 72,
        ny: int = 72,
    ) -> pv.PolyData:
        """Generate a clipped PyVista PolyData surface mesh of the active slip bowl."""
        fx0, fx1, fy0, fy1 = self.footprint_bounds()
        x0 = max(x_bounds[0], fx0)
        x1 = min(x_bounds[1], fx1)
        y0 = max(y_bounds[0], fy0)
        y1 = min(y_bounds[1], fy1)
        if x1 <= x0 or y1 <= y0:
            return pv.PolyData()

        xs = np.linspace(x0, x1, max(8, nx))
        ys = np.linspace(y0, y1, max(8, ny))
        xx, yy = np.meshgrid(xs, ys, indexing="ij")
        zz = self.z(xx, yy)

        if ground_fn is not None:
            zg = ground_fn(xx, yy)
            valid = np.isfinite(zz) & (zz <= zg + 1e-6)
            zz_clip = np.where(valid, np.minimum(zz, zg), np.nan)
        else:
            valid = np.isfinite(zz)
            zz_clip = zz

        if not np.any(valid):
            return pv.PolyData()

        zz_filled = np.where(np.isfinite(zz_clip), zz_clip, float(np.nanmean(zz_clip)))
        grid = pv.StructuredGrid(xx, yy, zz_filled)
        grid["valid_mask"] = valid.ravel(order="F").astype(float)
        grid["Elevation"] = zz_filled.ravel(order="F")
        surf = grid.extract_surface(algorithm="dataset_surface")
        clipped = surf.threshold(0.5, scalars="valid_mask", preference="point")
        return clipped.extract_surface(algorithm="dataset_surface")


@dataclass
class EllipsoidSurface(SlipSurface3D):
    """Lower half of a tri-axial 3D ellipsoid centred at ``(xc, yc, zc)``.

    Principal semi-axes:
    * ``rx`` : semi-axis along ``azimuth_deg`` in the horizontal plane [m]
    * ``ry`` : semi-axis transverse to ``azimuth_deg`` in the horizontal plane [m]
    * ``rz`` : vertical semi-axis [m]
    """

    xc: float
    yc: float
    zc: float
    rx: float
    ry: float
    rz: float
    azimuth_deg: float = 180.0
    sheet: str = "lower"  # lower | upper | both

    def __post_init__(self) -> None:
        if self.rx <= 0 or self.ry <= 0 or self.rz <= 0:
            raise ValueError("Ellipsoid semi-axes rx, ry, rz must all be strictly positive.")
        if self.sheet not in ("lower", "upper", "both"):
            raise ValueError("EllipsoidSurface.sheet must be 'lower', 'upper', or 'both'.")

    @property
    def graph_valued(self) -> bool:  # type: ignore[override]
        return self.sheet != "both"

    @property
    def is_spherical(self) -> bool:
        return bool(np.allclose([self.rx, self.ry], self.rz, rtol=1e-6, atol=1e-8))

    def _local_uv(
        self, x: np.ndarray, y: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, float, float]:
        psi = float(np.radians(self.azimuth_deg))
        cp, sp = float(np.cos(psi)), float(np.sin(psi))
        dx = x - self.xc
        dy = y - self.yc
        u = dx * cp + dy * sp
        v = -dx * sp + dy * cp
        return u, v, cp, sp

    def _sheet_z(self, xa: np.ndarray, ya: np.ndarray, lower: bool) -> np.ndarray:
        u, v, _, _ = self._local_uv(xa, ya)
        rho2 = (u / self.rx) ** 2 + (v / self.ry) ** 2
        inside = rho2 < 1.0 - 1e-12
        out = np.full(xa.shape, np.nan, dtype=float)
        if np.any(inside):
            half = self.rz * np.sqrt(np.maximum(1.0 - rho2[inside], 0.0))
            out[inside] = self.zc - half if lower else self.zc + half
        return out

    def z(self, x: Any, y: Any) -> np.ndarray:
        xa, ya = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        return self._sheet_z(xa, ya, lower=self.sheet != "upper")

    def _implicit_normal(self, xa: np.ndarray, ya: np.ndarray, za: np.ndarray) -> np.ndarray:
        """Unit normal pointing into the ellipsoid interior (sliding mass of a scoop)."""
        u, v, cp, sp = self._local_uv(xa, ya)
        dF_du = 2.0 * u / (self.rx * self.rx)
        dF_dv = 2.0 * v / (self.ry * self.ry)
        dF_dz = 2.0 * (za - self.zc) / (self.rz * self.rz)
        dF_dx = dF_du * cp - dF_dv * sp
        dF_dy = dF_du * sp + dF_dv * cp
        g = np.stack([dF_dx, dF_dy, dF_dz], axis=-1)
        # F < 0 inside; -∇F points into the interior
        n = -g
        ln = np.linalg.norm(n, axis=-1, keepdims=True)
        return np.where(ln > 1e-14, n / np.maximum(ln, 1e-14), np.nan)

    def vertical_hits(
        self, x: Any, y: Any, *, max_hits: int = MAX_VERTICAL_HITS
    ) -> tuple[np.ndarray, np.ndarray]:
        xa, ya = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        z_lo = self._sheet_z(xa, ya, lower=True)
        z_hi = self._sheet_z(xa, ya, lower=False)
        if self.sheet == "lower":
            n_lo = self._implicit_normal(xa, ya, z_lo)
            return pack_hits([z_lo], [n_lo], xa.shape, max_hits=max_hits)
        if self.sheet == "upper":
            n_hi = self._implicit_normal(xa, ya, z_hi)
            return pack_hits([z_hi], [n_hi], xa.shape, max_hits=max_hits)
        n_lo = self._implicit_normal(xa, ya, z_lo)
        n_hi = self._implicit_normal(xa, ya, z_hi)
        return pack_hits([z_hi, z_lo], [n_hi, n_lo], xa.shape, max_hits=max_hits)

    def gradients(self, x: Any, y: Any, eps: float = 1e-5) -> tuple[np.ndarray, np.ndarray]:
        xa, ya = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        u, v, cp, sp = self._local_uv(xa, ya)
        rho2 = (u / self.rx) ** 2 + (v / self.ry) ** 2
        inside = rho2 < 1.0 - 1e-9
        dz_dx = np.full(xa.shape, np.nan, dtype=float)
        dz_dy = np.full(xa.shape, np.nan, dtype=float)
        if np.any(inside):
            rad = np.sqrt(np.maximum(1.0 - rho2[inside], 1e-12))
            dz_du = self.rz * u[inside] / (self.rx * self.rx * rad)
            dz_dv = self.rz * v[inside] / (self.ry * self.ry * rad)
            dz_dx[inside] = dz_du * cp - dz_dv * sp
            dz_dy[inside] = dz_du * sp + dz_dv * cp
        if self.sheet == "upper":
            return -dz_dx, -dz_dy
        return dz_dx, dz_dy

    def rotation_center_sz(self, azimuth_deg: float) -> tuple[float, float]:
        psi = float(np.radians(azimuth_deg))
        sc = self.xc * float(np.cos(psi)) + self.yc * float(np.sin(psi))
        return (sc, float(self.zc))

    def footprint_bounds(self) -> tuple[float, float, float, float]:
        psi = float(np.radians(self.azimuth_deg))
        cp, sp = abs(float(np.cos(psi))), abs(float(np.sin(psi)))
        # Exact axis-aligned bounding half-extents of rotated ellipse
        hx = float(np.hypot(self.rx * cp, self.ry * sp))
        hy = float(np.hypot(self.rx * sp, self.ry * cp))
        return (self.xc - hx, self.xc + hx, self.yc - hy, self.yc + hy)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "ellipsoid",
            "xc": float(self.xc),
            "yc": float(self.yc),
            "zc": float(self.zc),
            "rx": float(self.rx),
            "ry": float(self.ry),
            "rz": float(self.rz),
            "azimuth_deg": float(self.azimuth_deg),
            "sheet": self.sheet,
        }


def sphere_surface(xc: float, yc: float, zc: float, radius: float) -> EllipsoidSurface:
    """Create an exact 3D spherical slip surface of radius R centred at (xc, yc, zc)."""
    return EllipsoidSurface(xc=xc, yc=yc, zc=zc, rx=radius, ry=radius, rz=radius, azimuth_deg=180.0)


def cylindrical_surface(
    xc: float, zc: float, radius: float, y_center: float = 0.0, azimuth_deg: float = 180.0
) -> EllipsoidSurface:
    """Create a 2D circular cylinder extruded along the transverse axis (ry -> infinity)."""
    return EllipsoidSurface(
        xc=xc,
        yc=y_center,
        zc=zc,
        rx=radius,
        ry=1.0e9,
        rz=radius,
        azimuth_deg=azimuth_deg,
    )


@dataclass
class CompositeEllipsoidPlaneSurface(SlipSurface3D):
    """Ellipsoid truncated from below by a weak geological plane z_plane(x, y).

    Where the ellipsoid dips below the weak plane, the sliding surface follows the weak plane:
    ``z_b(x, y) = max(z_ellipsoid(x, y), z_plane(x, y))`` inside the ellipsoid footprint.
    Used in classic 3D slope benchmarks (Zhang 1988; Hungr et al. 1989).
    """

    ellipsoid: EllipsoidSurface
    plane_x0: float = 0.0
    plane_y0: float = 0.0
    plane_z0: float = 0.0
    dip_deg: float = 0.0
    dip_dir_deg: float = 180.0

    def _plane_z_and_grad(self, xa: np.ndarray, ya: np.ndarray) -> tuple[np.ndarray, float, float]:
        az = float(np.radians(self.dip_dir_deg))
        slope = float(np.tan(np.radians(self.dip_deg)))
        gx = -slope * float(np.cos(az))
        gy = -slope * float(np.sin(az))
        zp = self.plane_z0 + gx * (xa - self.plane_x0) + gy * (ya - self.plane_y0)
        return zp, gx, gy

    def z(self, x: Any, y: Any) -> np.ndarray:
        xa, ya = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        ze = self.ellipsoid.z(xa, ya)
        zp, _, _ = self._plane_z_and_grad(xa, ya)
        return np.where(np.isfinite(ze), np.maximum(ze, zp), np.nan)

    def gradients(self, x: Any, y: Any, eps: float = 1e-5) -> tuple[np.ndarray, np.ndarray]:
        xa, ya = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        ze = self.ellipsoid.z(xa, ya)
        edz_dx, edz_dy = self.ellipsoid.gradients(xa, ya, eps=eps)
        zp, gx, gy = self._plane_z_and_grad(xa, ya)
        on_plane = np.isfinite(ze) & (zp > ze)
        dz_dx = np.where(on_plane, gx, edz_dx)
        dz_dy = np.where(on_plane, gy, edz_dy)
        return dz_dx, dz_dy

    def rotation_center_sz(self, azimuth_deg: float) -> tuple[float, float]:
        return self.ellipsoid.rotation_center_sz(azimuth_deg)

    def footprint_bounds(self) -> tuple[float, float, float, float]:
        return self.ellipsoid.footprint_bounds()

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "composite_ellipsoid_plane",
            "ellipsoid": self.ellipsoid.to_dict(),
            "plane_x0": float(self.plane_x0),
            "plane_y0": float(self.plane_y0),
            "plane_z0": float(self.plane_z0),
            "dip_deg": float(self.dip_deg),
            "dip_dir_deg": float(self.dip_dir_deg),
        }


@dataclass
class WeakLayerClippedSurface(SlipSurface3D):
    """A slip surface clipped so it never dips below a set of weak-layer surfaces.

    ``z_b(x, y) = max(z_base(x, y), z_layer_1(x, y), ...)`` inside the base footprint: where
    the base surface would pass under a weak layer, the slip surface runs along the layer
    instead. ``layers`` holds ``(material_name, horizon)`` pairs; ``governing_layer`` tells
    which one, if any, carries each point so the column base can take that layer's strength.
    """

    base: SlipSurface3D
    layers: list[tuple[str, Any]] = field(default_factory=list)
    gradient_step: float = 0.02
    # Seam thickness above each layer surface (same order as ``layers``; missing = 0)
    thicknesses: list[float] = field(default_factory=list)

    def _stack(self, xa: np.ndarray, ya: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (z_base, highest layer z, index of that layer or -1)."""
        zb = self.base.z(xa, ya)
        z_top = np.full(xa.shape, -np.inf, dtype=float)
        idx = np.full(xa.shape, -1, dtype=int)
        for k, (_mat, horizon) in enumerate(self.layers):
            zl = np.asarray(horizon.z(xa, ya), dtype=float)
            higher = np.isfinite(zl) & (zl > z_top)
            z_top = np.where(higher, zl, z_top)
            idx = np.where(higher, k, idx)
        return zb, z_top, idx

    def z(self, x: Any, y: Any) -> np.ndarray:
        xa, ya = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        zb, z_top, _ = self._stack(xa, ya)
        return np.where(np.isfinite(zb), np.maximum(zb, z_top), np.nan)

    def governing_layer(self, x: Any, y: Any) -> np.ndarray:
        """Index into ``layers`` of the weak layer the surface follows at (x, y), else -1."""
        xa, ya = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        zb, z_top, idx = self._stack(xa, ya)
        return np.where(np.isfinite(zb) & (z_top > zb), idx, -1)

    def strength_layer(self, x: Any, y: Any) -> np.ndarray:
        """Index of the weak layer whose strength applies at the slip surface, else -1.

        That is the layer the surface runs along, or failing that a layer whose seam band
        ``[z_layer, z_layer + thickness]`` contains the slip surface.
        """
        xa, ya = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        out = self.governing_layer(xa, ya)
        z_slip = self.z(xa, ya)
        for k, (_mat, horizon) in enumerate(self.layers):
            thick = float(self.thicknesses[k]) if k < len(self.thicknesses) else 0.0
            if thick <= 0.0:
                continue
            zl = np.asarray(horizon.z(xa, ya), dtype=float)
            in_band = (out < 0) & np.isfinite(zl) & (z_slip >= zl) & (z_slip <= zl + thick)
            out = np.where(in_band, k, out)
        return out

    def gradients(self, x: Any, y: Any, eps: float = 1e-5) -> tuple[np.ndarray, np.ndarray]:
        xa, ya = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        dz_dx, dz_dy = self.base.gradients(xa, ya, eps=eps)
        gov = self.governing_layer(xa, ya)
        h = self.gradient_step
        for k, (_mat, horizon) in enumerate(self.layers):
            on_k = gov == k
            if not np.any(on_k):
                continue
            xk, yk = xa[on_k], ya[on_k]
            gx = (horizon.z(xk + h, yk) - horizon.z(xk - h, yk)) / (2.0 * h)
            gy = (horizon.z(xk, yk + h) - horizon.z(xk, yk - h)) / (2.0 * h)
            dz_dx = np.array(dz_dx, dtype=float, copy=True)
            dz_dy = np.array(dz_dy, dtype=float, copy=True)
            dz_dx[on_k] = gx
            dz_dy[on_k] = gy
        return dz_dx, dz_dy

    def rotation_center_sz(self, azimuth_deg: float) -> tuple[float, float] | None:
        return self.base.rotation_center_sz(azimuth_deg)

    def footprint_bounds(self) -> tuple[float, float, float, float]:
        return self.base.footprint_bounds()

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "weak_layer_clipped",
            "base": self.base.to_dict(),
            "layers": [{"material": mat, "horizon": hor.to_dict()} for mat, hor in self.layers],
            "thicknesses": [float(t) for t in self.thicknesses],
        }
