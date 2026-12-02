"""Slope-wide 3D minimum Factor-of-Safety hazard map projected onto ground topography."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pyvista as pv

from slipsurface3d.geometry.surfaces import SlipSurface3D
from slipsurface3d.geometry.terrain import SlopeModel3D
from slipsurface3d.lem.columns import clip_to_weak_layers

PENALTY_FOS = 1.0e6


@dataclass
class SafetyMap3D:
    """Slope-wide 3D minimum Factor-of-Safety hazard map projected onto ground topography."""

    x_coords: np.ndarray
    y_coords: np.ndarray
    z_ground: np.ndarray
    min_fos: np.ndarray
    trial_count: np.ndarray

    def to_mesh(self, z_offset: float = 0.04) -> pv.PolyData:
        """Build a clipped PyVista surface mesh over the covered ground cells colored by ``MinFoS``."""
        xx, yy = np.meshgrid(self.x_coords, self.y_coords, indexing="ij")
        zz = self.z_ground + float(z_offset)
        valid = np.isfinite(self.min_fos)
        if not np.any(valid):
            return pv.PolyData()
        fill_v = float(np.nanmax(self.min_fos))
        fos_filled = np.where(valid, self.min_fos, fill_v)
        grid = pv.StructuredGrid(xx, yy, zz)
        grid["MinFoS"] = fos_filled.ravel(order="F")
        grid["TrialCount"] = self.trial_count.ravel(order="F").astype(float)
        grid["CoveredMask"] = valid.ravel(order="F").astype(float)
        surf = grid.extract_surface(algorithm="dataset_surface")
        return surf.threshold(0.5, scalars="CoveredMask", preference="point").extract_surface(
            algorithm="dataset_surface"
        )


def compute_safety_map_3d(
    model: SlopeModel3D,
    trials: list[tuple[SlipSurface3D, float]],
    critical_surface: SlipSurface3D | None = None,
    critical_fos: float | None = None,
    nx: int = 64,
    ny: int = 48,
    min_depth: float = 0.05,
) -> SafetyMap3D:
    """Project all admissible 3D trial slip bowls onto ``(x, y)`` ground grid to map minimum FoS."""
    xs = np.linspace(model.x_min, model.x_max, max(8, nx))
    ys = np.linspace(model.y_min, model.y_max, max(8, ny))
    xx, yy = np.meshgrid(xs, ys, indexing="ij")
    zg = model.ground_z(xx, yy)

    min_fos = np.full((len(xs), len(ys)), np.nan, dtype=float)
    counts = np.zeros((len(xs), len(ys)), dtype=int)

    all_trials: list[tuple[SlipSurface3D, float]] = [
        (s, float(f)) for s, f in trials if np.isfinite(f) and 0.0 < f < PENALTY_FOS
    ]
    if critical_surface is not None and critical_fos is not None and np.isfinite(critical_fos):
        all_trials.append((critical_surface, float(critical_fos)))

    if not all_trials:
        return SafetyMap3D(
            x_coords=xs, y_coords=ys, z_ground=zg, min_fos=min_fos, trial_count=counts
        )

    all_trials.sort(key=lambda item: item[1])

    for surf, fos_val in all_trials:
        fx0, fx1, fy0, fy1 = surf.footprint_bounds()
        ix0 = max(0, int(np.searchsorted(xs, fx0, side="left")) - 1)
        ix1 = min(len(xs), int(np.searchsorted(xs, fx1, side="right")) + 1)
        iy0 = max(0, int(np.searchsorted(ys, fy0, side="left")) - 1)
        iy1 = min(len(ys), int(np.searchsorted(ys, fy1, side="right")) + 1)
        if ix1 <= ix0 or iy1 <= iy0:
            continue
        sub_x = xx[ix0:ix1, iy0:iy1]
        sub_y = yy[ix0:ix1, iy0:iy1]
        sub_zg = zg[ix0:ix1, iy0:iy1]
        zb = clip_to_weak_layers(model, surf).sample_base(sub_x, sub_y, sub_zg, model.z_min).z
        active = np.isfinite(zb) & ((sub_zg - zb) >= min_depth)
        if not np.any(active):
            continue
        sub_cnt = counts[ix0:ix1, iy0:iy1]
        sub_cnt[active] += 1
        sub_min = min_fos[ix0:ix1, iy0:iy1]
        upd = active & (~np.isfinite(sub_min) | (fos_val < sub_min))
        sub_min[upd] = fos_val

    return SafetyMap3D(
        x_coords=xs,
        y_coords=ys,
        z_ground=zg,
        min_fos=min_fos,
        trial_count=counts,
    )
