"""Load, tension-crack, pore-water pressure, and reinforcement helpers for 3D columns."""

from __future__ import annotations

import numpy as np

from slipsurface3d.geometry.surfaces import SlipSurface3D
from slipsurface3d.geometry.terrain import SlopeModel3D
from slipsurface3d.lem.column_grid import ColumnDiscretizationError, ColumnOptions, SupportHit3D
from slipsurface3d.materials.models import Material3D


def fxyz_s_helper(f_xyz: np.ndarray, sy: float) -> float:
    return float(f_xyz[1] * sy)


def _apply_tension_crack(
    active_mask: np.ndarray,
    s_grid: np.ndarray,
    h_grid: np.ndarray,
    zg_grid: np.ndarray,
    nx: int,
    ny: int,
    dx: float,
    dy: float,
    sx: float,
    sy: float,
    opts: ColumnOptions,
) -> tuple[np.ndarray, float, list[tuple[float, float]]]:
    """Truncate uphill columns shallower than tension crack depth and compute crack water thrusts."""
    crack = opts.loads.tension_crack if opts.loads is not None else None
    crack_force_s = 0.0
    crack_z_act: list[tuple[float, float]] = []
    if crack is None or crack.depth_m <= 0.0:
        return active_mask, crack_force_s, crack_z_act

    s_mid = float(np.mean(s_grid[active_mask]))
    truncated = active_mask & (s_grid < s_mid) & (h_grid <= crack.depth_m)
    active_mask = active_mask & (~truncated)
    if int(np.count_nonzero(active_mask)) < opts.min_columns:
        raise ColumnDiscretizationError("Tension crack truncated nearly the entire slip mass.")

    if crack.water_fill_fraction > 0.0:
        hw = crack.water_fill_fraction * crack.depth_m
        # Projected width transverse to sliding along exposed rear columns:
        # identify active columns whose uphill neighbour in X or Y was truncated
        step_ix = -1 if sx >= 0 else 1
        step_iy = -1 if sy >= 0 else 1
        for i_c in range(nx):
            for j_c in range(ny):
                if not active_mask[i_c, j_c]:
                    continue
                nb_x = i_c + step_ix
                nb_y = j_c + step_iy
                exp_x = abs(sx) > 1e-6 and (0 <= nb_x < nx) and truncated[nb_x, j_c]
                exp_y = abs(sy) > 1e-6 and (0 <= nb_y < ny) and truncated[i_c, nb_y]
                if exp_x or exp_y:
                    w_perp = (dy * abs(sx) if exp_x else 0.0) + (dx * abs(sy) if exp_y else 0.0)
                    f_c = 0.5 * opts.gamma_w * hw * hw * w_perp
                    crack_force_s += f_c
                    z_act = float(zg_grid[i_c, j_c] - crack.depth_m + hw / 3.0)
                    crack_z_act.append((f_c, z_act))
    return active_mask, crack_force_s, crack_z_act


def _accumulate_surface_loads(
    x: np.ndarray,
    y: np.ndarray,
    zt: np.ndarray,
    s: np.ndarray,
    dA: np.ndarray,
    dx: float,
    dy: float,
    sx: float,
    sy: float,
    tx: float,
    ty: float,
    sc: float,
    zc: float,
    opts: ColumnOptions,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Accumulate active external patch and point loads into sliding-frame force/moment arrays."""
    n_cols = len(x)
    Qs_a = np.zeros(n_cols, dtype=float)
    Qt_a = np.zeros(n_cols, dtype=float)
    Qz_a = np.zeros(n_cols, dtype=float)
    Ms_a = np.zeros(n_cols, dtype=float)
    Fx_a = np.zeros(n_cols, dtype=float)
    Fy_a = np.zeros(n_cols, dtype=float)
    surcharge_qz_down = np.zeros(n_cols, dtype=float)

    if opts.loads is None:
        return Fx_a, Fy_a, Qs_a, Qt_a, Qz_a, Ms_a, surcharge_qz_down

    for pl in opts.loads.patch_loads:
        q_val = pl.pressure_at(x, y)
        if not np.any(q_val != 0.0):
            continue
        uvec = pl.unit_direction_xyz()
        f_mag = q_val * dA  # [kN]
        fx_pl = f_mag * uvec[0]
        fy_pl = f_mag * uvec[1]
        fs = fx_pl * sx + fy_pl * sy
        ft = fx_pl * tx + fy_pl * ty
        fz = f_mag * uvec[2]  # negative for downward load
        Fx_a += fx_pl
        Fy_a += fy_pl
        Qs_a += fs
        Qt_a += ft
        Qz_a += fz
        # CCW driving torque about (sc, zc) applied at ground surface (s_i, z_top_i):
        # tau_ccw = (s_i - s_c) * F_z - (z_app - z_c) * F_s
        Ms_a += (s - sc) * fz - (zt - zc) * fs
        surcharge_qz_down += np.maximum(-fz / dA, 0.0)

    for ptl in opts.loads.point_loads:
        # Assign point load to nearest active column within 1.5 cell widths, or closest column
        dist2 = (x - ptl.x) ** 2 + (y - ptl.y) ** 2
        k_near = int(np.argmin(dist2))
        if dist2[k_near] <= (max(dx, dy) * 2.0) ** 2 or n_cols > 0:
            fxyz = ptl.force_xyz()
            fs_pt = float(fxyz[0] * sx + fxyz[1] * sy)
            ft_pt = float(fxyz[0] * tx + fxyz[1] * ty)
            fz_pt = float(fxyz[2])
            sp_pt = ptl.x * sx + ptl.y * sy
            Fx_a[k_near] += float(fxyz[0])
            Fy_a[k_near] += float(fxyz[1])
            Qs_a[k_near] += fs_pt
            Qt_a[k_near] += ft_pt
            Qz_a[k_near] += fz_pt
            Ms_a[k_near] += (sp_pt - sc) * fz_pt - (ptl.z - zc) * fs_pt

    return Fx_a, Fy_a, Qs_a, Qt_a, Qz_a, Ms_a, surcharge_qz_down


def _compute_basal_pore_pressure(
    model: SlopeModel3D,
    materials: list[Material3D],
    x: np.ndarray,
    y: np.ndarray,
    zb: np.ndarray,
    z_wt: np.ndarray | None,
    mat_idx: np.ndarray,
    sigma_v_soil: np.ndarray,
    dsig_exc: np.ndarray,
    use_water: np.ndarray,
    hu_arr: np.ndarray,
    opts: ColumnOptions,
) -> np.ndarray:
    """Evaluate basal pore-water pressure u_base [kPa] according to ``opts.pore_mode``."""
    n_cols = len(x)
    u_base = np.zeros(n_cols, dtype=float)
    if opts.pore_pressure_fn is not None and opts.pore_mode in (
        "seepage",
        "seepage_grid",
        "grid",
        "water_table",
    ):
        u_eval = np.maximum(np.asarray(opts.pore_pressure_fn(x, y, zb), dtype=float), 0.0)
        return np.where(use_water[mat_idx], hu_arr[mat_idx] * u_eval, 0.0)
    if opts.pore_mode == "water_table" and (z_wt is not None or model.piezo_surfaces):
        head = np.maximum(z_wt - zb, 0.0) if z_wt is not None else np.zeros(n_cols, dtype=float)
        # Materials assigned their own piezometric surface use it instead of the water table
        for m_i, mat in enumerate(materials):
            piezo = model.piezo_surfaces.get(mat.piezo) if mat.piezo else None
            if piezo is None:
                continue
            own = mat_idx == m_i
            if np.any(own):
                head = np.where(own, np.maximum(piezo.z(x, y) - zb, 0.0), head)
        return np.where(use_water[mat_idx], hu_arr[mat_idx] * opts.gamma_w * head, 0.0)
    if opts.pore_mode == "ru":
        sigma_pre = np.maximum(sigma_v_soil - dsig_exc, 0.0)
        return np.where(use_water[mat_idx], opts.ru * sigma_pre, 0.0)
    return u_base


def _intersect_bolts(
    surface: SlipSurface3D,
    x: np.ndarray,
    y: np.ndarray,
    cos_as: np.ndarray,
    sin_as: np.ndarray,
    sx: float,
    sy: float,
    tx: float,
    ty: float,
    sc: float,
    zc: float,
    opts: ColumnOptions,
    Fx_a: np.ndarray,
    Fy_a: np.ndarray,
    Qs_a: np.ndarray,
    Qt_a: np.ndarray,
    Qz_a: np.ndarray,
    Ms_a: np.ndarray,
    Fx_p: np.ndarray,
    Fy_p: np.ndarray,
    Qs_p: np.ndarray,
    Qt_p: np.ndarray,
    Qz_p: np.ndarray,
    Ms_p: np.ndarray,
) -> list[SupportHit3D]:
    """Intersect 3D discrete reinforcements with ``surface`` and add active/passive forces."""
    support_hits: list[SupportHit3D] = []
    if opts.loads is None or not opts.loads.bolts:
        return support_hits

    for bolt in opts.loads.bolts:
        hit = bolt.intersect_surface(surface)
        if hit is None:
            continue
        hit_xyz, f_xyz_raw, cap_kn = hit
        dist2 = (x - hit_xyz[0]) ** 2 + (y - hit_xyz[1]) ** 2
        k_col = int(np.argmin(dist2))
        if bolt.support_type.kind == "micropile":
            # Mobilized shear opposes +s translation along column base tangent (-cos_as * s_hat + sin_as * z_hat)
            ca = float(cos_as[k_col])
            sa = float(sin_as[k_col])
            f_xyz = cap_kn * np.array([-ca * sx, -ca * sy, sa], dtype=float)
        else:
            f_xyz = f_xyz_raw

        fs_b = float(f_xyz[0] * sx + fxyz_s_helper(f_xyz, sy))
        ft_b = float(f_xyz[0] * tx + f_xyz[1] * ty)
        fz_b = float(f_xyz[2])
        s_hit = float(hit_xyz[0] * sx + hit_xyz[1] * sy)
        z_hit = float(hit_xyz[2])
        mom_b = (s_hit - sc) * fz_b - (z_hit - zc) * fs_b

        if bolt.support_type.application == "passive":
            Fx_p[k_col] += float(f_xyz[0])
            Fy_p[k_col] += float(f_xyz[1])
            Qs_p[k_col] += fs_b
            Qt_p[k_col] += ft_b
            Qz_p[k_col] += fz_b
            Ms_p[k_col] += mom_b
        else:
            Fx_a[k_col] += float(f_xyz[0])
            Fy_a[k_col] += float(f_xyz[1])
            Qs_a[k_col] += fs_b
            Qt_a[k_col] += ft_b
            Qz_a[k_col] += fz_b
            Ms_a[k_col] += mom_b

        support_hits.append(
            SupportHit3D(
                label=bolt.label,
                hit_xyz=hit_xyz,
                force_xyz_kn=f_xyz,
                capacity_kn=cap_kn,
                application=bolt.support_type.application,
                kind=bolt.support_type.kind,
                col_idx=k_col,
            )
        )
    return support_hits
