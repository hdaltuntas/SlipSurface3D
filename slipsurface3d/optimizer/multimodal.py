"""Multi-modal 3D critical slip surface discovery and footprint-confined local polish."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from slipsurface3d.geometry.surfaces import EllipsoidSurface, SlipSurface3D
from slipsurface3d.geometry.terrain import SlopeModel3D
from slipsurface3d.lem.columns import ColumnGrid
from slipsurface3d.optimizer.safety_map import PENALTY_FOS


@dataclass
class LocalMinimum3D:
    """One of several distinct critical surfaces found by the multi-modal search."""

    surface: SlipSurface3D  # as analysed (clipped to weak layers when the model has any)
    fos: float
    volume: float
    azimuth_deg: float
    centroid_xy: tuple[float, float]
    source_surface: SlipSurface3D | None = None  # the search surface before clipping


def _plan_footprint(
    surface: SlipSurface3D, xx: np.ndarray, yy: np.ndarray, zg: np.ndarray, z_min: float
) -> np.ndarray:
    """Boolean plan mask of where the slip surface lies below ground."""
    zb = surface.sample_base(xx, yy, zg, z_min).z
    return np.isfinite(zb) & ((zg - zb) > 1e-3)


def _footprint_overlap(a: np.ndarray, b: np.ndarray) -> float:
    """Overlap of two plan masks as a fraction of the smaller one (1 = one inside the other)."""
    smaller = min(int(np.count_nonzero(a)), int(np.count_nonzero(b)))
    if smaller == 0:
        return 0.0
    return float(np.count_nonzero(a & b)) / smaller


def _encode_ellipsoid(surface: EllipsoidSurface, base_kind: str, optimize_az: bool) -> np.ndarray:
    if base_kind == "sphere":
        return np.array([surface.xc, surface.yc, surface.zc, surface.rx], dtype=float)
    vec = [surface.xc, surface.yc, surface.zc, surface.rx, surface.ry, surface.rz]
    if optimize_az:
        vec.append(surface.azimuth_deg)
    return np.array(vec, dtype=float)


def _polish_mode(
    vec0: np.ndarray,
    seed_mask: np.ndarray,
    kept_masks: list[np.ndarray],
    footprint: Callable[[SlipSurface3D], np.ndarray],
    evaluate: Callable[[np.ndarray], tuple[SlipSurface3D | None, float]],
    bounds: tuple[np.ndarray, np.ndarray],
    nm_maxfev: int,
    max_overlap: float,
    cancel_check: Callable[[], bool] | None,
) -> tuple[SlipSurface3D | None, float, int]:
    """Short Nelder-Mead refinement of one failure mode, confined to its own footprint."""
    lo, hi = bounds
    span = np.maximum(hi - lo, 1e-6)
    best_surface: SlipSurface3D | None = None
    best_fos = PENALTY_FOS
    evals = 0

    def objective(u_norm: np.ndarray) -> float:
        nonlocal best_surface, best_fos, evals
        if cancel_check is not None and cancel_check():
            return PENALTY_FOS
        if np.any(u_norm < 0.0) or np.any(u_norm > 1.0):
            return PENALTY_FOS
        evals += 1
        cand, fos = evaluate(lo + u_norm * span)
        if cand is None or fos >= PENALTY_FOS:
            return PENALTY_FOS
        # Stay in this mode: mostly inside the seed footprint, clear of the kept ones.
        cand_mask = footprint(cand)
        if _footprint_overlap(cand_mask, seed_mask) < 0.6:
            return PENALTY_FOS
        if any(_footprint_overlap(cand_mask, other) >= max_overlap for other in kept_masks):
            return PENALTY_FOS
        if fos < best_fos:
            best_fos = fos
            best_surface = cand
        return fos

    minimize(
        objective,
        np.clip((vec0 - lo) / span, 0.0, 1.0),
        method="Nelder-Mead",
        options={"maxfev": nm_maxfev, "xatol": 2e-3, "fatol": 1e-3},
    )
    return best_surface, best_fos, evals


def _find_local_minima(
    *,
    fast_model: SlopeModel3D,
    trials: list[tuple[SlipSurface3D, float]],
    critical: tuple[SlipSurface3D, ColumnGrid, float],
    n_wanted: int,
    evaluate: Callable[[np.ndarray], tuple[SlipSurface3D | None, float]],
    finalize: Callable[[SlipSurface3D], tuple[ColumnGrid, float] | None],
    bounds: tuple[np.ndarray, np.ndarray],
    optimize_azimuth: bool,
    base_kind: str,
    nm_maxfev: int,
    cancel_check: Callable[[], bool] | None,
    max_overlap: float = 0.5,
    max_candidates: int = 600,
) -> tuple[list[LocalMinimum3D], int]:
    """Pick distinct low-FoS failure modes from the search history and polish each one.

    Trial surfaces are visited from lowest FoS upward. One is a new mode when its plan
    footprint overlaps every mode already kept by less than ``max_overlap`` of the smaller
    footprint. Each new mode is then refined by a short Nelder-Mead run that is confined to
    its own footprint so it cannot slide back into the global minimum. The refinement runs
    on the coarse screening grid; the reported FoS is a final full-resolution solution.

    The global search concentrates its samples around the global minimum, so secondary
    modes are explored less densely: their FoS is an upper bound on the local minimum.
    """
    xs = np.linspace(fast_model.x_min, fast_model.x_max, 56)
    ys = np.linspace(fast_model.y_min, fast_model.y_max, 56)
    xx, yy = np.meshgrid(xs, ys, indexing="ij")
    zg = fast_model.ground_z(xx, yy)

    def footprint(surface: SlipSurface3D) -> np.ndarray:
        return _plan_footprint(surface, xx, yy, zg, fast_model.z_min)

    def describe(surface: SlipSurface3D, cols: ColumnGrid, fos: float) -> LocalMinimum3D:
        weights = cols.h * cols.dA
        total = float(np.sum(weights))
        return LocalMinimum3D(
            surface=cols.surface,
            source_surface=surface,
            fos=fos,
            volume=cols.total_volume,
            azimuth_deg=cols.azimuth_deg,
            centroid_xy=(
                float(np.sum(weights * cols.x) / total),
                float(np.sum(weights * cols.y) / total),
            ),
        )

    crit_surface, crit_cols, crit_fos = critical
    kept_masks = [footprint(crit_surface)]
    minima = [describe(crit_surface, crit_cols, crit_fos)]
    evals = 0

    ellipsoids = [(s, f) for s, f in trials if isinstance(s, EllipsoidSurface) and np.isfinite(f)]
    ellipsoids.sort(key=lambda item: item[1])
    for surf, _screen_fos in ellipsoids[:max_candidates]:
        if len(minima) >= n_wanted or (cancel_check is not None and cancel_check()):
            break
        mask = footprint(surf)
        if not np.any(mask):
            continue
        if any(_footprint_overlap(mask, other) >= max_overlap for other in kept_masks):
            continue
        polished, _fos, n_ev = _polish_mode(
            _encode_ellipsoid(surf, base_kind, optimize_azimuth),
            mask,
            kept_masks,
            footprint,
            evaluate,
            bounds,
            nm_maxfev,
            max_overlap,
            cancel_check,
        )
        evals += n_ev
        if polished is None:
            continue
        final = finalize(polished)
        evals += 1
        if final is None:
            continue
        kept_masks.append(footprint(polished))
        minima.append(describe(polished, final[0], final[1]))

    return minima, evals
