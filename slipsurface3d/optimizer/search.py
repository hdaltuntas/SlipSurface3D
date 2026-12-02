"""Global 3D critical slip surface search (Parallel Cuckoo Search / PSO + Nelder-Mead + SAO).

Supports searching over:
* ``"sphere"``       : 4-parameter spherical slip surfaces ``(xc, yc, zc, r)``
* ``"ellipsoid"``    : 6/7-parameter tri-axial ellipsoids ``(xc, yc, zc, rx, ry, rz[, azimuth])``
* ``"spline_patch"`` : Non-ellipsoidal 3D spline bowls perturbing the critical ellipsoid
* Multi-scale **Surface Altering Optimization (SAO)**: ``3x3 -> 5x5`` Laplacian-regularized
  local ``SplinePatchSurface`` deformation refining any critical sphere or ellipsoid.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize

from slipsurface3d.geometry.surfaces import (
    EllipsoidSurface,
    SlipSurface3D,
    sphere_surface,
)
from slipsurface3d.geometry.terrain import SlopeModel3D
from slipsurface3d.lem.columns import (
    ColumnDiscretizationError,
    ColumnGrid,
    ColumnOptions,
    discretize_columns,
)
from slipsurface3d.lem.solvers import M_ALPHA_MIN_DEFAULT, LEMResult3D, solve_surface_3d
from slipsurface3d.materials.models import Material3D
from slipsurface3d.optimizer.multimodal import (
    LocalMinimum3D,
    _find_local_minima,
    _footprint_overlap,
    _plan_footprint,
)
from slipsurface3d.optimizer.safety_map import PENALTY_FOS, SafetyMap3D, compute_safety_map_3d
from slipsurface3d.optimizer.sao import run_sao_refinement

EFFORT_PRESETS: dict[str, tuple[int, int, int]] = {
    # (n_nests, n_generations, nm_maxfev)
    "fast": (12, 12, 35),
    "normal": (18, 20, 60),
    "fine": (26, 32, 95),
}

SEARCH_ALGORITHMS: dict[str, str] = {
    "cuckoo": "Cuckoo Search",
    "pso": "Particle Swarm",
}
# Clerc & Kennedy (2002) constriction coefficients
PSO_INERTIA = 0.7298
PSO_ACCEL = 1.4962

# Local polish: Nelder-Mead starts, restarts from the incumbent, and simplex size
# (fraction of each parameter's search range).
NM_STARTS = 3
NM_RESTARTS = 2
NM_STEP = 0.06


@dataclass
class SearchSettings3D:
    surface_kind: str = "ellipsoid"  # sphere | ellipsoid | spline_patch | user
    effort: str = "normal"  # fast | normal | fine
    primary_method: str = "bishop"
    algorithm: str = "cuckoo"  # cuckoo | pso (global stage; both end with Nelder-Mead polish)
    optimize_azimuth: bool = False
    sao_enabled: bool = False
    n_workers: int = 1  # 1 = serial, 0 = auto multi-core, >=2 = explicit worker threads
    gle_interslice: str = "half-sine"
    check_admissibility: bool = True
    m_alpha_min: float = M_ALPHA_MIN_DEFAULT
    seed: int = 42
    # Plan box (x_min, x_max, y_min, y_max) every sliding column must lie inside.
    search_limits: tuple[float, float, float, float] | None = None
    # Number of distinct critical surfaces to report (1 = global minimum only).
    n_local_minima: int = 1
    y_center_range: tuple[float, float] | None = None
    ry_bounds: tuple[float, float] | None = None


@dataclass
class SearchResult3D:
    critical_surface: SlipSurface3D
    critical_columns: ColumnGrid
    critical_result: LEMResult3D
    trials: list[tuple[SlipSurface3D, float]] = field(default_factory=list)
    local_minima: list[LocalMinimum3D] = field(default_factory=list)
    evaluations: int = 0
    cancelled: bool = False


def _resolve_workers(n_workers: int) -> int:
    if n_workers == 0:
        return max(1, min(os.cpu_count() or 2, 6))
    return max(1, int(n_workers))


def _parameter_bounds(
    model: SlopeModel3D,
    settings: SearchSettings3D,
    default_az: float,
) -> tuple[np.ndarray, np.ndarray]:
    ym = 0.5 * (model.y_min + model.y_max)
    xs = np.linspace(model.x_min, model.x_max, 81)
    zs = model.ground_z(xs, np.full_like(xs, ym))
    z_low = float(np.min(zs))
    z_high = float(np.max(zs))
    h_slope = max(2.0, z_high - z_low)
    span_x = model.span_x
    span_y = model.span_y

    xc_lo = model.x_min + 0.10 * span_x
    xc_hi = model.x_max - 0.10 * span_x
    if settings.y_center_range is not None:
        yc_lo, yc_hi = settings.y_center_range
    else:
        yc_lo = model.y_min + 0.20 * span_y
        yc_hi = model.y_max - 0.20 * span_y
        if yc_hi <= yc_lo:
            yc_lo = yc_hi = 0.5 * (model.y_min + model.y_max)
    if settings.search_limits is not None:
        # The slip mass lies below the centre, so the centre must sit inside the limits.
        lx0, lx1, ly0, ly1 = settings.search_limits
        xc_lo, xc_hi = max(xc_lo, lx0), min(xc_hi, lx1)
        if settings.y_center_range is None:
            yc_lo, yc_hi = max(yc_lo, ly0), min(yc_hi, ly1)
            if yc_hi < yc_lo:
                # Limits lie in the edge band the default range avoids: use their centre.
                yc_lo = yc_hi = float(np.clip(0.5 * (ly0 + ly1), model.y_min, model.y_max))
        if xc_hi <= xc_lo:
            raise ValueError("Search limits leave no room for a slip surface inside the model.")

    zc_lo = z_low + 0.4 * h_slope
    zc_hi = z_high + 2.8 * h_slope
    r_lo = max(1.5, 0.45 * h_slope)
    r_hi = max(r_lo + 2.0, min(0.85 * span_x, 4.2 * h_slope))

    if settings.surface_kind == "sphere":
        lo = np.array([xc_lo, yc_lo, zc_lo, r_lo], dtype=float)
        hi = np.array([xc_hi, yc_hi, zc_hi, r_hi], dtype=float)
        return lo, hi

    if settings.ry_bounds is not None:
        ry_lo, ry_hi = settings.ry_bounds
    else:
        ry_lo = max(1.5, min(0.25 * span_y, 0.5 * h_slope))
        ry_hi = max(ry_lo + 1.0, 1.5 * span_y)

    rz_lo = max(1.5, 0.40 * h_slope)
    rz_hi = max(rz_lo + 2.0, 4.0 * h_slope)

    if settings.optimize_azimuth:
        lo = np.array([xc_lo, yc_lo, zc_lo, r_lo, ry_lo, rz_lo, default_az - 45.0], dtype=float)
        hi = np.array([xc_hi, yc_hi, zc_hi, r_hi, ry_hi, rz_hi, default_az + 45.0], dtype=float)
    else:
        lo = np.array([xc_lo, yc_lo, zc_lo, r_lo, ry_lo, rz_lo], dtype=float)
        hi = np.array([xc_hi, yc_hi, zc_hi, r_hi, ry_hi, rz_hi], dtype=float)
    return lo, hi


def _decode_surface(
    vec: np.ndarray, kind: str, default_az: float, optimize_az: bool
) -> EllipsoidSurface:
    if kind == "sphere":
        return sphere_surface(float(vec[0]), float(vec[1]), float(vec[2]), float(vec[3]))
    az = float(vec[6]) if optimize_az and len(vec) >= 7 else default_az
    return EllipsoidSurface(
        xc=float(vec[0]),
        yc=float(vec[1]),
        zc=float(vec[2]),
        rx=float(vec[3]),
        ry=float(vec[4]),
        rz=float(vec[5]),
        azimuth_deg=az,
    )


def _within_limits(cols: ColumnGrid, limits: tuple[float, float, float, float] | None) -> bool:
    """True when every active column centre lies inside the plan search limits."""
    if limits is None:
        return True
    x0, x1, y0, y1 = limits
    return bool(
        float(np.min(cols.x)) >= x0
        and float(np.max(cols.x)) <= x1
        and float(np.min(cols.y)) >= y0
        and float(np.max(cols.y)) <= y1
    )


def _initial_simplex(u0: np.ndarray, step: float) -> np.ndarray:
    """Nelder-Mead simplex around ``u0`` in the unit box, stepping inward near the walls."""
    dim = len(u0)
    simplex = np.tile(u0, (dim + 1, 1))
    for k in range(dim):
        simplex[k + 1, k] = u0[k] + step if u0[k] + step <= 1.0 else u0[k] - step
    return simplex


def _levy_step(rng: np.random.Generator, dim: int, beta: float = 1.5) -> np.ndarray:
    from math import gamma, pi, sin

    num = gamma(1.0 + beta) * sin(pi * beta / 2.0)
    den = gamma((1.0 + beta) / 2.0) * beta * (2.0 ** ((beta - 1.0) / 2.0))
    sigma_u = (num / den) ** (1.0 / beta)
    u = rng.normal(0.0, sigma_u, size=dim)
    v = rng.normal(0.0, 1.0, size=dim)
    return u / (np.abs(v) ** (1.0 / beta) + 1e-12)


def search_critical_surface_3d(
    model: SlopeModel3D,
    materials: list[Material3D],
    col_opts: ColumnOptions,
    settings: SearchSettings3D | None = None,
    solver_tolerance: float = 1e-4,
    solver_max_iter: int = 60,
    material_colors: list[str] | None = None,
    progress_cb: Callable[[int, int, float], None] | None = None,
    best_surface_cb: Callable[[SlipSurface3D, float], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> SearchResult3D:
    """Locate the global minimum-FoS 3D slip surface via Parallel Cuckoo Search / PSO + NM + SAO."""
    settings = settings or SearchSettings3D()
    n_nests, n_gen, nm_fev = EFFORT_PRESETS.get(settings.effort, EFFORT_PRESETS["normal"])
    rng = np.random.default_rng(settings.seed)
    workers = _resolve_workers(settings.n_workers)

    # Pre-bake scattered RBF horizons onto a dense regular grid for fast exploration
    fast_model = model.bake_horizon_grids(nx=141, ny=141)

    # Determine natural downhill azimuth
    ym = 0.5 * (fast_model.y_min + fast_model.y_max)
    xs_p = np.linspace(fast_model.x_min, fast_model.x_max, 61)
    zs_p = fast_model.ground_z(xs_p, np.full_like(xs_p, ym))
    if col_opts.sliding_mode == "right_to_left":
        default_az = 180.0
    elif col_opts.sliding_mode == "left_to_right":
        default_az = 0.0
    elif col_opts.sliding_mode == "custom":
        default_az = col_opts.azimuth_deg
    else:
        default_az = 180.0 if int(np.argmax(zs_p)) >= int(np.argmin(zs_p)) else 0.0

    base_kind = "sphere" if settings.surface_kind == "sphere" else "ellipsoid"
    lo, hi = _parameter_bounds(fast_model, settings, default_az)
    span = np.maximum(hi - lo, 1e-6)
    dim = len(lo)

    screen_opts = ColumnOptions(
        nx=max(12, min(col_opts.nx, 18)),
        ny=max(10, min(col_opts.ny, 14)),
        n_sub=max(8, min(col_opts.n_sub, 12)),
        gamma_w=col_opts.gamma_w,
        pore_mode=col_opts.pore_mode,
        ru=col_opts.ru,
        kh=col_opts.kh,
        kv=col_opts.kv,
        sliding_mode=col_opts.sliding_mode,
        azimuth_deg=col_opts.azimuth_deg,
        min_depth=max(col_opts.min_depth, 0.25),
        min_columns=col_opts.min_columns,
        loads=col_opts.loads,
        pore_pressure_fn=col_opts.pore_pressure_fn,
    )

    trials: list[tuple[SlipSurface3D, float]] = []
    eval_count = 0

    def _eval_pure(vec: np.ndarray, fine: bool = False) -> tuple[SlipSurface3D | None, float]:
        if np.any(vec < lo) or np.any(vec > hi):
            return None, PENALTY_FOS
        surf = _decode_surface(vec, base_kind, default_az, settings.optimize_azimuth)
        opts_use = col_opts if fine else screen_opts
        mdl_use = model if fine else fast_model
        try:
            cols = discretize_columns(
                mdl_use, surf, materials, opts=opts_use, material_colors=material_colors
            )
            res = solve_surface_3d(
                cols,
                method=settings.primary_method,
                tolerance=solver_tolerance if fine else max(solver_tolerance, 5e-4),
                max_iter=solver_max_iter,
                m_alpha_min=settings.m_alpha_min,
                interslice=settings.gle_interslice,
            )
        except ColumnDiscretizationError:
            return None, PENALTY_FOS
        if not res.ok:
            return None, PENALTY_FOS
        if settings.check_admissibility and not res.admissible:
            return None, PENALTY_FOS
        if not _within_limits(cols, settings.search_limits):
            return None, PENALTY_FOS
        return surf, float(res.fos)

    def eval_vec(vec: np.ndarray, fine: bool = False) -> float:
        nonlocal eval_count
        eval_count += 1
        surf, f_val = _eval_pure(vec, fine=fine)
        if surf is not None and f_val < PENALTY_FOS:
            trials.append((surf, f_val))
        return f_val

    def eval_batch(
        vecs: list[np.ndarray],
        fine: bool = False,
        pool: ThreadPoolExecutor | None = None,
    ) -> list[float]:
        nonlocal eval_count
        eval_count += len(vecs)
        if pool is not None and len(vecs) > 1:
            results = list(pool.map(lambda v: _eval_pure(v, fine=fine), vecs))
        else:
            results = [_eval_pure(v, fine=fine) for v in vecs]
        out_f: list[float] = []
        for surf, f_val in results:
            if surf is not None and f_val < PENALTY_FOS:
                trials.append((surf, f_val))
            out_f.append(f_val)
        return out_f

    # Seed population: heuristic mid-slope spheres/ellipsoids + uniform random samples
    nests = np.empty((n_nests, dim), dtype=float)
    fit = np.full(n_nests, PENALTY_FOS, dtype=float)

    x_mid_slope = float(xs_p[int(0.5 * (np.argmin(zs_p) + np.argmax(zs_p)))])
    z_low, z_high = float(np.min(zs_p)), float(np.max(zs_p))
    h_est = max(2.0, z_high - z_low)
    yc_mid = 0.5 * (lo[1] + hi[1])

    seed_vecs: list[np.ndarray] = []
    for z_mult, r_mult, x_shift in (
        (1.2, 1.5, -0.25),
        (1.6, 1.9, -0.15),
        (1.0, 1.3, 0.0),
        (2.0, 2.3, -0.30),
    ):
        sgn = -1.0 if default_az == 180.0 else 1.0
        xc_s = np.clip(x_mid_slope + sgn * x_shift * h_est, lo[0], hi[0])
        zc_s = np.clip(z_low + z_mult * h_est, lo[2], hi[2])
        rx_s = np.clip(r_mult * h_est, lo[3], hi[3])
        if base_kind == "sphere":
            seed_vecs.append(np.array([xc_s, yc_mid, zc_s, rx_s]))
        else:
            ry_s = np.clip(0.55 * fast_model.span_y, lo[4], hi[4])
            rz_s = np.clip(r_mult * h_est, lo[5], hi[5])
            v = [xc_s, yc_mid, zc_s, rx_s, ry_s, rz_s]
            if settings.optimize_azimuth:
                v.append(default_az)
            seed_vecs.append(np.array(v, dtype=float))

    for i in range(n_nests):
        if i < len(seed_vecs):
            nests[i] = seed_vecs[i]
        else:
            nests[i] = lo + rng.random(dim) * span

    cancelled = False
    pool_ctx = ThreadPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        fit[:] = eval_batch([nests[i] for i in range(n_nests)], fine=False, pool=pool_ctx)

        if float(np.min(fit)) >= PENALTY_FOS:
            extra_cands = [lo + rng.random(dim) * span for _ in range(4 * n_nests)]
            extra_fits = eval_batch(extra_cands, fine=False, pool=pool_ctx)
            for cand, f_c in zip(extra_cands, extra_fits, strict=False):
                if f_c < PENALTY_FOS:
                    nests[0] = cand
                    fit[0] = f_c
                    break

        pa = 0.25
        best_idx = int(np.argmin(fit))
        best_vec = nests[best_idx].copy()
        best_fos = float(fit[best_idx])
        if best_surface_cb is not None and best_fos < PENALTY_FOS:
            best_surface_cb(
                _decode_surface(best_vec, base_kind, default_az, settings.optimize_azimuth),
                best_fos,
            )

        # Particle Swarm state (Clerc-Kennedy constriction): nests double as personal bests
        use_pso = settings.algorithm == "pso"
        pos = nests.copy()
        vel = (rng.random((n_nests, dim)) - 0.5) * 0.2 * span
        v_max = 0.25 * span

        for gen in range(n_gen):
            if cancel_check is not None and cancel_check():
                cancelled = True
                break

            if use_pso:
                r1 = rng.random((n_nests, dim))
                r2 = rng.random((n_nests, dim))
                vel = PSO_INERTIA * vel + PSO_ACCEL * (
                    r1 * (nests - pos) + r2 * (best_vec[None, :] - pos)
                )
                vel = np.clip(vel, -v_max, v_max)
                pos = pos + vel
                # Reflect at the bounds so particles do not pile up on the walls
                below, above = pos < lo, pos > hi
                pos = np.where(below, 2.0 * lo - pos, np.where(above, 2.0 * hi - pos, pos))
                pos = np.clip(pos, lo, hi)
                vel = np.where(below | above, -0.5 * vel, vel)
                pso_fits = eval_batch([pos[i] for i in range(n_nests)], fine=False, pool=pool_ctx)
                improved_pso = False
                for i, f_c in enumerate(pso_fits):
                    if f_c < fit[i]:
                        nests[i] = pos[i]
                        fit[i] = f_c
                        if f_c < best_fos:
                            best_fos = f_c
                            best_vec = pos[i].copy()
                            best_idx = i
                            improved_pso = True
                # Re-seed particles that have never found a valid surface
                for i in range(n_nests):
                    if fit[i] >= PENALTY_FOS:
                        pos[i] = lo + rng.random(dim) * span
                        vel[i] = (rng.random(dim) - 0.5) * 0.2 * span
                if improved_pso and best_surface_cb is not None and best_fos < PENALTY_FOS:
                    best_surface_cb(
                        _decode_surface(best_vec, base_kind, default_az, settings.optimize_azimuth),
                        best_fos,
                    )
                if progress_cb is not None:
                    progress_cb(gen + 1, n_gen, best_fos)
                continue

            # Lévy flights evaluated in parallel batch
            levy_cands: list[np.ndarray] = []
            levy_targets: list[int] = []
            for i in range(n_nests):
                step = 0.04 * span * _levy_step(rng, dim)
                if i != best_idx:
                    step = step * (0.5 + 0.5 * np.abs(nests[i] - best_vec) / span)
                levy_cands.append(np.clip(nests[i] + step, lo, hi))
                levy_targets.append(int(rng.integers(0, n_nests)))

            levy_fits = eval_batch(levy_cands, fine=False, pool=pool_ctx)
            improved_gen = False
            for cand, j, f_c in zip(levy_cands, levy_targets, levy_fits, strict=False):
                if f_c < fit[j]:
                    nests[j] = cand
                    fit[j] = f_c
                    if f_c < best_fos:
                        best_fos = f_c
                        best_vec = cand.copy()
                        best_idx = j
                        improved_gen = True

            # Abandon fraction pa of worst nests via differential random walk in parallel batch
            worst_order = np.argsort(fit)[::-1]
            n_abandon = max(1, int(pa * n_nests))
            ab_indices = [int(k_idx) for k_idx in worst_order[:n_abandon] if int(k_idx) != best_idx]
            ab_cands: list[np.ndarray] = []
            for k_idx in ab_indices:
                r1, r2 = rng.integers(0, n_nests, size=2)
                ab_cands.append(
                    np.clip(nests[k_idx] + rng.random(dim) * (nests[r1] - nests[r2]), lo, hi)
                )
            if ab_cands:
                ab_fits = eval_batch(ab_cands, fine=False, pool=pool_ctx)
                for k_idx, cand, f_c in zip(ab_indices, ab_cands, ab_fits, strict=False):
                    if f_c < fit[k_idx]:
                        nests[k_idx] = cand
                        fit[k_idx] = f_c
                        if f_c < best_fos:
                            best_fos = f_c
                            best_vec = cand.copy()
                            best_idx = k_idx
                            improved_gen = True

            if improved_gen and best_surface_cb is not None and best_fos < PENALTY_FOS:
                best_surface_cb(
                    _decode_surface(best_vec, base_kind, default_az, settings.optimize_azimuth),
                    best_fos,
                )
            if progress_cb is not None:
                progress_cb(gen + 1, n_gen, best_fos)

        # Re-evaluate top 4 distinct nests on full-resolution column grid
        top_indices = [
            int(idx) for idx in np.argsort(fit)[: min(4, n_nests)] if fit[idx] < PENALTY_FOS
        ]
        fine_vecs = [best_vec.copy()] + [nests[idx].copy() for idx in top_indices]
        fine_fits = eval_batch(fine_vecs, fine=True, pool=pool_ctx)
        best_fine_i = int(np.argmin(fine_fits))
        fine_best_vec = fine_vecs[best_fine_i].copy()
        fine_best_fos = float(fine_fits[best_fine_i])
    finally:
        if pool_ctx is not None:
            pool_ctx.shutdown(wait=True)

    if not cancelled and fine_best_fos < PENALTY_FOS:

        def nm_obj(u_norm: np.ndarray) -> float:
            if cancel_check is not None and cancel_check():
                return PENALTY_FOS
            if np.any(u_norm < 0.0) or np.any(u_norm > 1.0):
                return PENALTY_FOS
            return eval_vec(lo + u_norm * span, fine=True)

        # Local polish: Nelder-Mead from the best full-resolution candidates, then restarts
        # from the incumbent with a fresh, smaller simplex. The FoS valley around the critical
        # surface is flat and slightly noisy (column discretisation), so a single short run
        # stalls at a seed-dependent point; several starts and restarts reduce that scatter.
        ranked = sorted(
            (f, i) for i, f in enumerate(fine_fits) if f < PENALTY_FOS and np.isfinite(f)
        )
        starts: list[np.ndarray] = []
        for _f, i in ranked:
            u_i = np.clip((fine_vecs[i] - lo) / span, 0.0, 1.0)
            if all(float(np.max(np.abs(u_i - u_j))) > 0.02 for u_j in starts):
                starts.append(u_i)
            if len(starts) >= NM_STARTS:
                break
        rounds = [(u_s, NM_STEP) for u_s in starts] + [(None, NM_STEP / 2.0)] * NM_RESTARTS
        for u_start, step in rounds:
            if cancel_check is not None and cancel_check():
                break
            if u_start is None:
                u_start = np.clip((fine_best_vec - lo) / span, 0.0, 1.0)
            nm = minimize(
                nm_obj,
                u_start,
                method="Nelder-Mead",
                options={
                    "maxfev": nm_fev,
                    "xatol": 1e-3,
                    "fatol": 2e-4,
                    "initial_simplex": _initial_simplex(u_start, step),
                },
            )
            if float(nm.fun) < fine_best_fos:
                fine_best_fos = float(nm.fun)
                fine_best_vec = lo + np.clip(nm.x, 0.0, 1.0) * span

    crit_surface: SlipSurface3D = _decode_surface(
        fine_best_vec, base_kind, default_az, settings.optimize_azimuth
    )
    if best_surface_cb is not None and fine_best_fos < PENALTY_FOS:
        best_surface_cb(crit_surface, fine_best_fos)

    # Multi-scale Surface Altering Optimization (SAO: 3x3 -> 5x5) when spline_patch or sao_enabled
    run_sao = (settings.surface_kind == "spline_patch" or settings.sao_enabled) and not cancelled
    if run_sao and fine_best_fos < PENALTY_FOS:
        assert isinstance(crit_surface, EllipsoidSurface)
        sao_surf, sao_fos, sao_trials, sao_evals = run_sao_refinement(
            base_ellipsoid=crit_surface,
            base_fos=fine_best_fos,
            model=model,
            materials=materials,
            col_opts=col_opts,
            method=settings.primary_method,
            gle_interslice=settings.gle_interslice,
            solver_tolerance=solver_tolerance,
            solver_max_iter=solver_max_iter,
            check_admissibility=settings.check_admissibility,
            m_alpha_min=settings.m_alpha_min,
            material_colors=material_colors,
            max_fev_coarse=max(25, nm_fev // 2),
            max_fev_fine=max(30, (2 * nm_fev) // 3),
            cancel_check=cancel_check,
            best_surface_cb=best_surface_cb,
        )
        eval_count += sao_evals
        trials.extend(sao_trials)
        if sao_fos < fine_best_fos:
            crit_surface = sao_surf
            fine_best_fos = sao_fos

    crit_cols = discretize_columns(
        model, crit_surface, materials, opts=col_opts, material_colors=material_colors
    )
    crit_res = solve_surface_3d(
        crit_cols,
        method=settings.primary_method,
        tolerance=solver_tolerance,
        max_iter=solver_max_iter,
        m_alpha_min=settings.m_alpha_min,
        interslice=settings.gle_interslice,
    )
    local_minima: list[LocalMinimum3D] = []
    still_running = not (cancelled or bool(cancel_check is not None and cancel_check()))
    if settings.n_local_minima > 1 and still_running and crit_res.ok:

        def _finalize(surf: SlipSurface3D) -> tuple[ColumnGrid, float] | None:
            try:
                f_cols = discretize_columns(
                    model, surf, materials, opts=col_opts, material_colors=material_colors
                )
            except ColumnDiscretizationError:
                return None
            f_res = solve_surface_3d(
                f_cols,
                method=settings.primary_method,
                tolerance=solver_tolerance,
                max_iter=solver_max_iter,
                m_alpha_min=settings.m_alpha_min,
                interslice=settings.gle_interslice,
            )
            return (f_cols, float(f_res.fos)) if f_res.ok else None

        local_minima, extra_evals = _find_local_minima(
            fast_model=fast_model,
            trials=list(trials),
            critical=(crit_surface, crit_cols, float(crit_res.fos)),
            n_wanted=int(settings.n_local_minima),
            evaluate=lambda v: _eval_pure(v, fine=False),
            finalize=_finalize,
            bounds=(lo, hi),
            optimize_azimuth=settings.optimize_azimuth,
            base_kind=base_kind,
            nm_maxfev=max(90, 3 * nm_fev),
            cancel_check=cancel_check,
        )
        eval_count += extra_evals
        # A refined secondary mode can undercut the main search: promote it to critical.
        local_minima.sort(key=lambda m: m.fos)
        top_source = local_minima[0].source_surface
        if top_source is not None and top_source is not crit_surface:
            promoted = _finalize(top_source)
            if promoted is not None:
                crit_surface = top_source
                crit_cols = promoted[0]
                local_minima[0].surface = crit_cols.surface
                crit_res = solve_surface_3d(
                    crit_cols,
                    method=settings.primary_method,
                    tolerance=solver_tolerance,
                    max_iter=solver_max_iter,
                    m_alpha_min=settings.m_alpha_min,
                    interslice=settings.gle_interslice,
                )

    return SearchResult3D(
        critical_surface=crit_surface,
        critical_columns=crit_cols,
        critical_result=crit_res,
        trials=trials,
        local_minima=local_minima,
        evaluations=eval_count,
        cancelled=cancelled or bool(cancel_check is not None and cancel_check()),
    )


__all__ = [
    "EFFORT_PRESETS",
    "PENALTY_FOS",
    "SEARCH_ALGORITHMS",
    "LocalMinimum3D",
    "SafetyMap3D",
    "SearchResult3D",
    "SearchSettings3D",
    "_footprint_overlap",
    "_plan_footprint",
    "compute_safety_map_3d",
    "run_sao_refinement",
    "search_critical_surface_3d",
]
