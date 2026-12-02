"""Three-dimensional Method of Columns discretization engine.

Discretizes the 3D sliding volume bounded above by ``SlopeModel3D.ground`` and
below by ``SlipSurface3D`` into an active grid of vertical prismatic columns,
computing exact 3D basal areas, unit normals, weights, pore pressures, seismic
loads, external surface/point loads, and 3D reinforcement intersections.
"""

from __future__ import annotations

import numpy as np

from slipsurface3d.geometry.surfaces import (
    MultiPlaneWedgeSurface,
    SlipSurface3D,
    WeakLayerClippedSurface,
)
from slipsurface3d.geometry.terrain import SlopeModel3D
from slipsurface3d.lem.column_grid import (
    GAMMA_W,
    ColumnDiscretizationError,
    ColumnGrid,
    ColumnOptions,
    SupportHit3D,
)
from slipsurface3d.lem.column_loads import (
    _accumulate_surface_loads,
    _apply_tension_crack,
    _compute_basal_pore_pressure,
    _intersect_bolts,
    fxyz_s_helper,
)
from slipsurface3d.materials.models import Material3D


def _tight_active_bounds(
    model: SlopeModel3D, surface: SlipSurface3D
) -> tuple[float, float, float, float]:
    """Find tight plan bounding box [x0, x1] x [y0, y1] where z_base < z_ground."""
    fx0, fx1, fy0, fy1 = surface.footprint_bounds()
    x0 = max(model.x_min, fx0)
    x1 = min(model.x_max, fx1)
    y0 = max(model.y_min, fy0)
    y1 = min(model.y_max, fy1)
    if x1 <= x0 or y1 <= y0:
        raise ColumnDiscretizationError("Slip surface footprint lies outside model XY domain.")

    # Coarse-to-fine symmetric probe grid to isolate the daylighting bowl
    nx_p, ny_p = 128, 128
    xs = np.linspace(x0, x1, nx_p)
    ys = np.linspace(y0, y1, ny_p)
    xx, yy = np.meshgrid(xs, ys, indexing="ij")
    zg = model.ground_z(xx, yy)
    samp = surface.sample_base(xx, yy, zg, model.z_min)
    zb = samp.z
    active = samp.valid & (zg - zb > 1e-5) & (zb >= model.z_min - 1e-3)
    if not np.any(active):
        raise ColumnDiscretizationError("Slip surface does not intersect below ground surface.")

    act_x = np.any(active, axis=1)
    act_y = np.any(active, axis=0)
    ix_idx = np.flatnonzero(act_x)
    iy_idx = np.flatnonzero(act_y)
    step_x = (x1 - x0) / (nx_p - 1)
    step_y = (y1 - y0) / (ny_p - 1)

    ax0 = max(x0, float(xs[ix_idx[0]]) - step_x)
    ax1 = min(x1, float(xs[ix_idx[-1]]) + step_x)
    ay0 = max(y0, float(ys[iy_idx[0]]) - step_y)
    ay1 = min(y1, float(ys[iy_idx[-1]]) + step_y)

    # Refine exit/entry by 1D bisection along central active section for full-width extruded slopes
    if np.all(act_y) and not np.all(act_x):
        y_mid = 0.5 * (ay0 + ay1)
        x_scan = np.linspace(ax0, ax1, 200)
        y_scan = np.full_like(x_scan, y_mid)
        zg_scan = model.ground_z(x_scan, y_scan)
        zb_scan = surface.sample_base(x_scan, y_scan, zg_scan, model.z_min).z
        diff_scan = zg_scan - zb_scan
        pos = np.flatnonzero(np.isfinite(diff_scan) & (diff_scan > 0.0))
        if len(pos) >= 2:
            i_left, i_right = int(pos[0]), int(pos[-1])
            if i_left > 0 and np.isfinite(diff_scan[i_left - 1]):
                lo, hi = float(x_scan[i_left - 1]), float(x_scan[i_left])
                for _ in range(22):
                    mid = 0.5 * (lo + hi)
                    zg_m = float(model.ground_z(mid, y_mid))
                    zb_m = float(surface.sample_base(mid, y_mid, zg_m, model.z_min).z)
                    val = zg_m - zb_m
                    if np.isfinite(val) and val > 0.0:
                        hi = mid
                    else:
                        lo = mid
                ax0 = hi - 1e-7
            if i_right < len(x_scan) - 1 and np.isfinite(diff_scan[i_right + 1]):
                lo, hi = float(x_scan[i_right]), float(x_scan[i_right + 1])
                for _ in range(22):
                    mid = 0.5 * (lo + hi)
                    zg_m = float(model.ground_z(mid, y_mid))
                    zb_m = float(surface.sample_base(mid, y_mid, zg_m, model.z_min).z)
                    val = zg_m - zb_m
                    if np.isfinite(val) and val > 0.0:
                        lo = mid
                    else:
                        hi = mid
                ax1 = lo + 1e-7
    elif np.all(act_x) and not np.all(act_y):
        x_mid = 0.5 * (ax0 + ax1)
        y_scan = np.linspace(ay0, ay1, 200)
        x_scan = np.full_like(y_scan, x_mid)
        zg_scan = model.ground_z(x_scan, y_scan)
        zb_scan = surface.sample_base(x_scan, y_scan, zg_scan, model.z_min).z
        diff_scan = zg_scan - zb_scan
        pos = np.flatnonzero(np.isfinite(diff_scan) & (diff_scan > 0.0))
        if len(pos) >= 2:
            i_left, i_right = int(pos[0]), int(pos[-1])
            if i_left > 0 and np.isfinite(diff_scan[i_left - 1]):
                lo, hi = float(y_scan[i_left - 1]), float(y_scan[i_left])
                for _ in range(22):
                    mid = 0.5 * (lo + hi)
                    zg_m = float(model.ground_z(x_mid, mid))
                    zb_m = float(surface.sample_base(x_mid, mid, zg_m, model.z_min).z)
                    val = zg_m - zb_m
                    if np.isfinite(val) and val > 0.0:
                        hi = mid
                    else:
                        lo = mid
                ay0 = hi - 1e-7
            if i_right < len(y_scan) - 1 and np.isfinite(diff_scan[i_right + 1]):
                lo, hi = float(y_scan[i_right]), float(y_scan[i_right + 1])
                for _ in range(22):
                    mid = 0.5 * (lo + hi)
                    zg_m = float(model.ground_z(x_mid, mid))
                    zb_m = float(surface.sample_base(x_mid, mid, zg_m, model.z_min).z)
                    val = zg_m - zb_m
                    if np.isfinite(val) and val > 0.0:
                        lo = mid
                    else:
                        hi = mid
                ay1 = lo + 1e-7

    if ax1 - ax0 <= 1e-4 or ay1 - ay0 <= 1e-4:
        raise ColumnDiscretizationError("Active slip footprint has negligible horizontal extent.")
    return ax0, ax1, ay0, ay1


def clip_to_weak_layers(model: SlopeModel3D, surface: SlipSurface3D) -> SlipSurface3D:
    """Wrap ``surface`` so it follows the model's weak layers where it would pass below them."""
    if not model.weak_layers or isinstance(surface, WeakLayerClippedSurface):
        return surface
    return WeakLayerClippedSurface(
        base=surface,
        layers=[(wl.material, wl.horizon) for wl in model.weak_layers],
        thicknesses=[wl.thickness for wl in model.weak_layers],
    )


def discretize_columns(
    model: SlopeModel3D,
    surface: SlipSurface3D,
    materials: list[Material3D],
    opts: ColumnOptions | None = None,
    material_colors: list[str] | None = None,
) -> ColumnGrid:
    """Discretize ``(model, surface)`` into an active ``ColumnGrid``."""
    opts = opts or ColumnOptions()
    if not materials:
        raise ValueError("At least one Material3D is required.")
    mat_names = [m.name for m in materials]
    colors = material_colors or ["#d9a441"] * len(materials)
    kinematic_surface = surface.base if isinstance(surface, WeakLayerClippedSurface) else surface
    surface = clip_to_weak_layers(model, surface)

    ax0, ax1, ay0, ay1 = _tight_active_bounds(model, surface)
    nx = max(2, int(opts.nx))
    ny = max(1, int(opts.ny))
    dx = (ax1 - ax0) / nx
    dy = (ay1 - ay0) / ny
    xs_1d = ax0 + (np.arange(nx) + 0.5) * dx
    ys_1d = ay0 + (np.arange(ny) + 0.5) * dy

    ix_grid, iy_grid = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    xx, yy = np.meshgrid(xs_1d, ys_1d, indexing="ij")

    zg_grid = model.ground_z(xx, yy)
    # Sample without clipping at z_min so a scoop that cuts the model base is rejected whole,
    # matching the original heightfield discretisation.
    samp_grid = surface.sample_base(xx, yy, zg_grid, model.z_min - 1.0e6)
    zb_grid = samp_grid.z
    dz_dx_grid = samp_grid.dz_dx
    dz_dy_grid = samp_grid.dz_dy

    # Reject if slip surface cuts below the bottom of the geological model domain
    valid_zb = samp_grid.valid & np.isfinite(dz_dx_grid) & np.isfinite(dz_dy_grid)
    below_domain = valid_zb & (zb_grid < zg_grid) & (zb_grid < model.z_min - 1e-4)
    if np.any(below_domain):
        raise ColumnDiscretizationError("Slip surface extends below model base elevation z_min.")

    h_grid = zg_grid - zb_grid
    center_active = valid_zb & (h_grid > 1e-5)

    # Symmetric 4x4 sub-cell quadrature on partial daylight-rim cells (preserves 2D parity & 90-deg symmetry)
    xs_c = ax0 + np.arange(nx + 1) * dx
    ys_c = ay0 + np.arange(ny + 1) * dy
    xx_c, yy_c = np.meshgrid(xs_c, ys_c, indexing="ij")
    zg_c = model.ground_z(xx_c, yy_c)
    samp_c = surface.sample_base(xx_c, yy_c, zg_c, model.z_min)
    zb_c = samp_c.z
    act_c = samp_c.valid & ((zg_c - zb_c) > 1e-5)
    n_act_c = (
        act_c[:-1, :-1].astype(int)
        + act_c[1:, :-1].astype(int)
        + act_c[:-1, 1:].astype(int)
        + act_c[1:, 1:].astype(int)
    )

    frac_grid = np.where((n_act_c == 4) & center_active, 1.0, 0.0)
    rim_cand = ((n_act_c > 0) & (n_act_c < 4)) | (center_active & (n_act_c < 4))
    if np.any(rim_cand):
        sub_1d = (np.arange(4) + 0.5) / 4.0 - 0.5
        sx_off, sy_off = np.meshgrid(sub_1d * dx, sub_1d * dy, indexing="ij")
        rc_x = xx[rim_cand]
        rc_y = yy[rim_cand]
        n_rc = len(rc_x)
        x_sub = (rc_x[:, None, None] + sx_off[None, :, :]).ravel()
        y_sub = (rc_y[:, None, None] + sy_off[None, :, :]).ravel()
        zg_sub = model.ground_z(x_sub, y_sub).reshape(n_rc, 4, 4)
        samp_sub = surface.sample_base(x_sub, y_sub, zg_sub.ravel(), model.z_min - 1.0e6)
        zb_sub = samp_sub.z.reshape(n_rc, 4, 4)
        h_sub = zg_sub - zb_sub
        act_sub = (
            samp_sub.valid.reshape(n_rc, 4, 4) & (h_sub > 1e-5) & (zb_sub >= model.z_min - 1e-3)
        )
        cnt = np.sum(act_sub, axis=(1, 2))
        has_sub = cnt > 0
        if np.any(has_sub):
            rc_indices = np.argwhere(rim_cand)
            for loc_i in np.flatnonzero(has_sub):
                gi, gj = int(rc_indices[loc_i, 0]), int(rc_indices[loc_i, 1])
                c_num = int(cnt[loc_i])
                if c_num == 16 and center_active[gi, gj]:
                    frac_grid[gi, gj] = 1.0
                else:
                    m_loc = act_sub[loc_i]
                    xb_c = float(np.mean(rc_x[loc_i] + sx_off[m_loc]))
                    yb_c = float(np.mean(rc_y[loc_i] + sy_off[m_loc]))
                    zg_pt = float(np.asarray(model.ground_z(xb_c, yb_c)).reshape(-1)[0])
                    samp_pt = surface.sample_base(xb_c, yb_c, zg_pt, model.z_min - 1.0e6)
                    zb_pt = float(np.asarray(samp_pt.z).reshape(-1)[0])
                    dzx_pt = float(np.asarray(samp_pt.dz_dx).reshape(-1)[0])
                    dzy_pt = float(np.asarray(samp_pt.dz_dy).reshape(-1)[0])
                    h_mean = float(np.mean(h_sub[loc_i][m_loc]))
                    if (
                        np.isfinite(zb_pt)
                        and np.isfinite(dzx_pt)
                        and np.isfinite(dzy_pt)
                        and h_mean > 1e-5
                    ):
                        if zb_pt < model.z_min - 1e-4:
                            raise ColumnDiscretizationError(
                                "Slip surface extends below model base elevation z_min."
                            )
                        xx[gi, gj] = xb_c
                        yy[gi, gj] = yb_c
                        zb_grid[gi, gj] = zb_pt
                        zg_grid[gi, gj] = zg_pt
                        dz_dx_grid[gi, gj] = dzx_pt
                        dz_dy_grid[gi, gj] = dzy_pt
                        h_grid[gi, gj] = h_mean
                        frac_grid[gi, gj] = c_num / 16.0

    active_mask = frac_grid > 0.0
    if int(np.count_nonzero(active_mask)) < opts.min_columns:
        raise ColumnDiscretizationError(
            f"Too few active columns ({int(np.count_nonzero(active_mask))} < {opts.min_columns})."
        )

    # Resolve sliding azimuth first so tension-crack uphill truncation knows +s
    if opts.sliding_mode == "right_to_left":
        az_deg = 180.0
    elif opts.sliding_mode == "left_to_right":
        az_deg = 0.0
    elif opts.sliding_mode == "custom":
        az_deg = float(opts.azimuth_deg) % 360.0
    elif isinstance(kinematic_surface, MultiPlaneWedgeSurface) and (
        len(kinematic_surface.planes) >= 2
    ):
        az_deg = kinematic_surface.kinematic_azimuth_deg()
    else:
        # Auto: area/height-weighted downhill basal gradient -sum(h * grad(z_b))
        w_tmp = h_grid[active_mask]
        gx = -float(np.sum(w_tmp * dz_dx_grid[active_mask]))
        gy = -float(np.sum(w_tmp * dz_dy_grid[active_mask]))
        if np.hypot(gx, gy) < 1e-9:
            az_deg = 180.0
        else:
            az_deg = float(np.degrees(np.arctan2(gy, gx))) % 360.0

    psi = float(np.radians(az_deg))
    sx, sy = float(np.cos(psi)), float(np.sin(psi))
    tx, ty = -sy, sx
    s_grid = xx * sx + yy * sy

    active_mask, crack_force_s, crack_z_act = _apply_tension_crack(
        active_mask, s_grid, h_grid, zg_grid, nx, ny, dx, dy, sx, sy, opts
    )

    if float(np.max(h_grid[active_mask])) < opts.min_depth:
        raise ColumnDiscretizationError(
            f"Maximum slip depth {float(np.max(h_grid[active_mask])):.3f} m < min_depth {opts.min_depth:.3f} m."
        )

    # Extract active 1D arrays
    ix = ix_grid[active_mask]
    iy = iy_grid[active_mask]
    x = xx[active_mask]
    y = yy[active_mask]
    zb = zb_grid[active_mask]
    zt = zg_grid[active_mask]
    h = h_grid[active_mask]
    dz_dx = dz_dx_grid[active_mask]
    dz_dy = dz_dy_grid[active_mask]
    n_cols = len(x)
    dA = frac_grid[active_mask] * (dx * dy)

    # Sliding-frame coordinates & inclinations
    s = x * sx + y * sy
    t = x * tx + y * ty
    tan_as = -(dz_dx * sx + dz_dy * sy)
    tan_at = -(dz_dx * tx + dz_dy * ty)
    alpha_s = np.arctan(tan_as)
    sin_as = np.sin(alpha_s)
    cos_as = np.cos(alpha_s)
    jac = np.sqrt(1.0 + tan_as * tan_as + tan_at * tan_at)
    area_base = dA * jac

    ns = tan_as / jac
    nt = tan_at / jac
    nz = 1.0 / jac
    normal_xyz = np.column_stack([-dz_dx / jac, -dz_dy / jac, nz])

    # Rotation axis (sc, zc) in (s, z) plane
    rot = surface.rotation_center_sz(az_deg)
    if rot is not None:
        sc, zc = rot
    else:
        sc = float(0.5 * (np.min(s) + np.max(s)))
        zc = float(np.max(zt) + 0.6 * max(1.0, float(np.max(s) - np.min(s))))

    # Vertical sub-sampling for exact layered/extruded unit weights & B-bar overburden
    n_sub = max(4, int(opts.n_sub))
    fracs = (np.arange(n_sub) + 0.5) / n_sub
    z_samples = zb[:, None] + h[:, None] * fracs[None, :]  # (n_cols, n_sub)
    mat_sub = model.material_indices_columns(x, y, z_samples, mat_names)

    # Basal material index (just inside the column above z_base)
    mat_idx = model.material_indices_at(x, y, zb + np.minimum(1e-4, 0.02 * h), mat_names)

    # Column bases riding on a weak layer take that layer's strength material
    if isinstance(surface, WeakLayerClippedSurface):
        governing = surface.strength_layer(x, y)
        for k_layer, (layer_mat, _horizon) in enumerate(surface.layers):
            if layer_mat in mat_names:
                mat_idx = np.where(governing == k_layer, mat_names.index(layer_mat), mat_idx)

    infinite = np.array([m.infinite_strength for m in materials], dtype=bool)
    if np.any(infinite[mat_idx]):
        raise ColumnDiscretizationError(
            "Slip surface passes through an infinite-strength material."
        )

    z_wt = model.water_z(x, y)
    gamma_dry = np.array([m.gamma for m in materials], dtype=float)
    gamma_sat = np.array([m.gamma_sat for m in materials], dtype=float)
    excess_flags = np.array([m.excess_load for m in materials], dtype=bool)
    use_water = np.array([m.use_water for m in materials], dtype=bool)
    hu_arr = np.array([m.hu for m in materials], dtype=float)
    bbar_arr = np.array([m.bbar for m in materials], dtype=float)
    total_stress_arr = np.array([m.total_stress for m in materials], dtype=bool)

    # Which column sub-samples are below water, and the water level above each column top.
    # A material with its own piezometric surface uses it; the others use the water table.
    submerged: np.ndarray | None = None
    level_top: np.ndarray | None = None
    h_pond_grid: np.ndarray | None = None
    if opts.pore_mode == "water_table" and (z_wt is not None or model.piezo_surfaces):
        level = np.full(z_samples.shape, -np.inf, dtype=float)
        if z_wt is not None:
            level[:] = z_wt[:, None]
        for m_i, mat in enumerate(materials):
            piezo = model.piezo_surfaces.get(mat.piezo) if mat.piezo else None
            if piezo is not None:
                level = np.where(mat_sub == m_i, np.asarray(piezo.z(x, y))[:, None], level)
        submerged = z_samples <= level
        level_top = level[:, -1]
    elif opts.pore_mode == "grid" and opts.pore_pressure_fn is not None:
        # Saturated wherever the supplied pore-pressure field is positive
        x_b = np.broadcast_to(x[:, None], z_samples.shape)
        y_b = np.broadcast_to(y[:, None], z_samples.shape)
        # (small tolerance: interpolation round-off leaves ~1e-13 kPa above the water level)
        submerged = np.asarray(opts.pore_pressure_fn(x_b, y_b, z_samples), dtype=float) > 1e-6
        # A positive pressure at the ground surface is water standing on it
        u_ground = np.maximum(np.asarray(opts.pore_pressure_fn(x, y, zt), dtype=float), 0.0)
        h_pond_grid = u_ground / opts.gamma_w

    if submerged is not None:
        gam_samples = np.where(submerged, gamma_sat[mat_sub], gamma_dry[mat_sub])
    else:
        gam_samples = gamma_dry[mat_sub]

    dh = h / n_sub
    sigma_v_soil = np.sum(gam_samples, axis=1) * dh  # [kPa]
    W_soil = sigma_v_soil * dA  # [kN]

    # Column centre of gravity z_cg
    z_cg = np.sum(gam_samples * z_samples, axis=1) * dh / np.maximum(sigma_v_soil, 1e-9)

    # Ponded water above ground surface (when water_table mode & z_wt > z_top)
    W_pond = np.zeros(n_cols, dtype=float)
    if level_top is not None:
        h_pond = np.where(np.isfinite(level_top), np.maximum(level_top - zt, 0.0), 0.0)
        W_pond = opts.gamma_w * h_pond * dA
    elif h_pond_grid is not None:
        W_pond = opts.gamma_w * h_pond_grid * dA

    W = W_soil + W_pond

    # Excess vertical stress from overlying excess_load materials (for B-bar)
    if np.any(excess_flags):
        is_exc = excess_flags[mat_sub]
        if submerged is not None:
            gam_eff_exc = np.where(submerged, gam_samples - opts.gamma_w, gam_samples)
        else:
            gam_eff_exc = gam_samples
        dsig_exc = np.sum(np.where(is_exc, np.maximum(gam_eff_exc, 0.0), 0.0), axis=1) * dh
    else:
        dsig_exc = np.zeros(n_cols, dtype=float)

    Fx_a, Fy_a, Qs_a, Qt_a, Qz_a, Ms_a, surcharge_qz_down = _accumulate_surface_loads(
        x, y, zt, s, dA, dx, dy, sx, sy, tx, ty, sc, zc, opts
    )
    Qs_p = np.zeros(n_cols, dtype=float)
    Qt_p = np.zeros(n_cols, dtype=float)
    Qz_p = np.zeros(n_cols, dtype=float)
    Ms_p = np.zeros(n_cols, dtype=float)
    Fx_p = np.zeros(n_cols, dtype=float)
    Fy_p = np.zeros(n_cols, dtype=float)

    u_base = _compute_basal_pore_pressure(
        model, materials, x, y, zb, z_wt, mat_idx, sigma_v_soil, dsig_exc, use_water, hu_arr, opts
    )
    u_excess = bbar_arr[mat_idx] * (dsig_exc + surcharge_qz_down)
    u_raw = u_base + u_excess
    sigma_v_eff = np.maximum(W / dA + surcharge_qz_down - u_raw, 0.0)
    u = np.where(total_stress_arr[mat_idx], 0.0, u_raw)

    # Tension crack water driving moment about (sc, zc)
    crack_moment = 0.0
    for f_c, z_act in crack_z_act:
        crack_moment += (zc - z_act) * f_c

    support_hits = _intersect_bolts(
        surface,
        x,
        y,
        cos_as,
        sin_as,
        sx,
        sy,
        tx,
        ty,
        sc,
        zc,
        opts,
        Fx_a,
        Fy_a,
        Qs_a,
        Qt_a,
        Qz_a,
        Ms_a,
        Fx_p,
        Fy_p,
        Qs_p,
        Qt_p,
        Qz_p,
        Ms_p,
    )

    return ColumnGrid(
        ix=ix,
        iy=iy,
        nx_grid=nx,
        ny_grid=ny,
        dx=dx,
        dy=dy,
        x=x,
        y=y,
        z_base=zb,
        z_top=zt,
        z_cg=z_cg,
        h=h,
        dA=dA,
        area_base=area_base,
        azimuth_deg=az_deg,
        s=s,
        t=t,
        sc=sc,
        zc=zc,
        dz_dx=dz_dx,
        dz_dy=dz_dy,
        tan_alpha_s=tan_as,
        tan_alpha_t=tan_at,
        alpha_s=alpha_s,
        sin_alpha_s=sin_as,
        cos_alpha_s=cos_as,
        jacobian=jac,
        ns=ns,
        nt=nt,
        nz=nz,
        normal_xyz=normal_xyz,
        W=W,
        u=u,
        u_excess=u_excess,
        sigma_v_eff=sigma_v_eff,
        mat_idx=mat_idx,
        materials=materials,
        material_colors=colors,
        surface=surface,
        kh=opts.kh,
        kv=opts.kv,
        Qs_active=Qs_a,
        Qt_active=Qt_a,
        Qz_active=Qz_a,
        Ms_active=Ms_a,
        Qs_passive=Qs_p,
        Qt_passive=Qt_p,
        Qz_passive=Qz_p,
        Ms_passive=Ms_p,
        Fx_active=Fx_a,
        Fy_active=Fy_a,
        Fx_passive=Fx_p,
        Fy_passive=Fy_p,
        crack_water_force_s=crack_force_s,
        crack_water_moment=crack_moment,
        support_hits=support_hits,
    )


__all__ = [
    "GAMMA_W",
    "ColumnDiscretizationError",
    "ColumnGrid",
    "ColumnOptions",
    "SupportHit3D",
    "clip_to_weak_layers",
    "discretize_columns",
    "fxyz_s_helper",
]
