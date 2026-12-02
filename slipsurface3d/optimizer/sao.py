"""Multi-scale Surface Altering Optimization (SAO: 3x3 -> 5x5 bicubic spline refinement)."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.interpolate import RectBivariateSpline
from scipy.optimize import minimize

from slipsurface3d.geometry.surfaces import EllipsoidSurface, SlipSurface3D, SplinePatchSurface
from slipsurface3d.geometry.terrain import SlopeModel3D
from slipsurface3d.lem.columns import (
    ColumnDiscretizationError,
    ColumnOptions,
    discretize_columns,
)
from slipsurface3d.lem.solvers import M_ALPHA_MIN_DEFAULT, solve_surface_3d
from slipsurface3d.materials.models import Material3D
from slipsurface3d.optimizer.safety_map import PENALTY_FOS


def _laplacian_penalty(ctrl: np.ndarray, rz: float) -> float:
    """Discrete second-difference roughness regularization on a (nu, nv) control grid."""
    pen = 0.0
    if ctrl.shape[0] >= 3:
        d2u = ctrl[:-2, :] - 2.0 * ctrl[1:-1, :] + ctrl[2:, :]
        pen += float(np.mean((d2u / max(rz, 1.0)) ** 2))
    if ctrl.shape[1] >= 3:
        d2v = ctrl[:, :-2] - 2.0 * ctrl[:, 1:-1] + ctrl[:, 2:]
        pen += float(np.mean((d2v / max(rz, 1.0)) ** 2))
    return 2.5e-3 * pen


def run_sao_refinement(
    base_ellipsoid: EllipsoidSurface,
    base_fos: float,
    model: SlopeModel3D,
    materials: list[Material3D],
    col_opts: ColumnOptions,
    method: str = "bishop",
    gle_interslice: str = "half-sine",
    solver_tolerance: float = 1e-4,
    solver_max_iter: int = 60,
    check_admissibility: bool = True,
    m_alpha_min: float = M_ALPHA_MIN_DEFAULT,
    material_colors: list[str] | None = None,
    max_fev_coarse: int = 45,
    max_fev_fine: int = 55,
    cancel_check: Callable[[], bool] | None = None,
    best_surface_cb: Callable[[SlipSurface3D, float], None] | None = None,
) -> tuple[SlipSurface3D, float, list[tuple[SlipSurface3D, float]], int]:
    """Multi-scale Surface Altering Optimization (SAO): 3x3 coarse -> 5x5 fine spline bowl."""
    max_amp = 0.25 * base_ellipsoid.rz
    sao_trials: list[tuple[SlipSurface3D, float]] = []
    evals = 0
    best_surf: SlipSurface3D = base_ellipsoid
    best_f = float(base_fos)

    def eval_ctrl(ctrl_2d: np.ndarray, reg: bool = True) -> float:
        nonlocal evals, best_surf, best_f
        if cancel_check is not None and cancel_check():
            return PENALTY_FOS
        if np.any(np.abs(ctrl_2d) > max_amp):
            return PENALTY_FOS
        evals += 1
        sp_surf = SplinePatchSurface(base=base_ellipsoid, control_dz=ctrl_2d)
        try:
            cols_s = discretize_columns(
                model, sp_surf, materials, opts=col_opts, material_colors=material_colors
            )
            res_s = solve_surface_3d(
                cols_s,
                method=method,
                tolerance=solver_tolerance,
                max_iter=solver_max_iter,
                m_alpha_min=m_alpha_min,
                interslice=gle_interslice,
            )
        except ColumnDiscretizationError:
            return PENALTY_FOS
        if not res_s.ok or (check_admissibility and not res_s.admissible):
            return PENALTY_FOS
        raw_fos = float(res_s.fos)
        sao_trials.append((sp_surf, raw_fos))
        if raw_fos < best_f - 1e-6:
            best_f = raw_fos
            best_surf = sp_surf
            if best_surface_cb is not None:
                best_surface_cb(best_surf, best_f)
        return raw_fos + (_laplacian_penalty(ctrl_2d, base_ellipsoid.rz) if reg else 0.0)

    # Stage 1: Coarse 3x3 control grid (9 DOFs)
    z0_3 = np.zeros(9, dtype=float)
    step_3 = 0.05 * base_ellipsoid.rz
    simplex_3 = np.vstack([z0_3, z0_3 + np.eye(9) * step_3])
    nm_3 = minimize(
        lambda v: eval_ctrl(np.asarray(v, dtype=float).reshape(3, 3), reg=True),
        z0_3,
        method="Nelder-Mead",
        options={"initial_simplex": simplex_3, "maxfev": max(20, max_fev_coarse), "fatol": 4e-4},
    )
    ctrl_3 = (
        np.clip(np.asarray(nm_3.x, dtype=float).reshape(3, 3), -max_amp, max_amp)
        if np.isfinite(nm_3.fun) and nm_3.fun < PENALTY_FOS
        else np.zeros((3, 3), dtype=float)
    )

    if cancel_check is not None and cancel_check():
        return best_surf, best_f, sao_trials, evals

    # Stage 2: Upsample 3x3 -> 5x5 and refine interior 3x3 sub-block (9 localized DOFs on 5x5 patch)
    u3 = np.linspace(-1.0, 1.0, 3)
    u5 = np.linspace(-1.0, 1.0, 5)
    up_sp = RectBivariateSpline(u3, u3, ctrl_3, kx=2, ky=2)
    ctrl_5_base = np.clip(up_sp(u5, u5), -max_amp, max_amp)
    eval_ctrl(ctrl_5_base, reg=False)

    inner_0 = ctrl_5_base[1:4, 1:4].ravel().copy()
    step_5 = 0.03 * base_ellipsoid.rz
    simplex_5 = np.vstack([inner_0, inner_0 + np.eye(9) * step_5])

    def obj_5(inner_vec: np.ndarray) -> float:
        c5 = ctrl_5_base.copy()
        c5[1:4, 1:4] = np.asarray(inner_vec, dtype=float).reshape(3, 3)
        return eval_ctrl(c5, reg=True)

    minimize(
        obj_5,
        inner_0,
        method="Nelder-Mead",
        options={"initial_simplex": simplex_5, "maxfev": max(20, max_fev_fine), "fatol": 3e-4},
    )
    return best_surf, best_f, sao_trials, evals
