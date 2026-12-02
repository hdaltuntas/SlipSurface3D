"""Three-dimensional slip surface representations.

Supported 3D slip surfaces:
* ``EllipsoidSurface``              : General tri-axial 3D ellipsoid (covers spheres when
                                      ``rx == ry == rz`` and 2D circular cylinders when ``ry`` is large).
                                      Both sheets of the closed ellipsoid are available via
                                      ``vertical_hits``; ``z(x, y)`` remains the lower (floor) sheet.
* ``CompositeEllipsoidPlaneSurface``: Ellipsoid truncated by a weak geological plane (e.g. Zhang 1988
                                      and Hungr et al. 1989 weak-seam benchmark).
* ``WeakLayerClippedSurface``       : Any slip surface clipped against weak geological layers.
* ``SplinePatchSurface``            : Smooth non-ellipsoidal 3D bowl formed by a tensor-product
                                      elevation perturbation over an ``EllipsoidSurface``.
* ``MeshSlipSurface``               : Triangulated 3D slip surface (optional faces). With faces, a
                                      vertical ray may hit multiple sheets (overhangs / folds);
                                      without faces the vertices are interpolated as a heightfield.
* ``ImplicitSlipSurface``           : General F(x, y, z) = 0 manifold sampled by vertical line search.
* ``MultiPlaneWedgeSurface``        : 3D multi-plane rock wedge formed by ``WedgePlane3D`` upper envelope.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from slipsurface3d.geometry.surfaces_base import (
    CompositeEllipsoidPlaneSurface,
    EllipsoidSurface,
    SlipSurface3D,
    WeakLayerClippedSurface,
    cylindrical_surface,
    sphere_surface,
)
from slipsurface3d.geometry.surfaces_general import (
    ImplicitSlipSurface,
    MeshSlipSurface,
    MultiPlaneWedgeSurface,
    SplinePatchSurface,
    WedgePlane3D,
)


def surface_from_dict(d: dict[str, Any]) -> SlipSurface3D:
    """Deserialize a SlipSurface3D instance from a dictionary."""
    kind = str(d.get("kind", "ellipsoid"))
    if kind == "ellipsoid":
        return EllipsoidSurface(
            xc=float(d["xc"]),
            yc=float(d["yc"]),
            zc=float(d["zc"]),
            rx=float(d["rx"]),
            ry=float(d["ry"]),
            rz=float(d["rz"]),
            azimuth_deg=float(d.get("azimuth_deg", 180.0)),
            sheet=str(d.get("sheet", "lower")),
        )
    if kind == "composite_ellipsoid_plane":
        return CompositeEllipsoidPlaneSurface(
            ellipsoid=surface_from_dict(d["ellipsoid"]),  # type: ignore[arg-type]
            plane_x0=float(d.get("plane_x0", 0.0)),
            plane_y0=float(d.get("plane_y0", 0.0)),
            plane_z0=float(d.get("plane_z0", 0.0)),
            dip_deg=float(d.get("dip_deg", 0.0)),
            dip_dir_deg=float(d.get("dip_dir_deg", 180.0)),
        )
    if kind == "weak_layer_clipped":
        from slipsurface3d.geometry.terrain import HorizonSurface

        return WeakLayerClippedSurface(
            base=surface_from_dict(d["base"]),
            layers=[
                (str(item["material"]), HorizonSurface.from_dict(item["horizon"]))
                for item in d.get("layers", [])
            ],
            thicknesses=[float(t) for t in d.get("thicknesses", [])],
        )
    if kind == "spline_patch":
        return SplinePatchSurface(
            base=surface_from_dict(d["base"]),  # type: ignore[arg-type]
            control_dz=np.asarray(d["control_dz"], dtype=float),
        )
    if kind == "multi_plane_wedge":
        b_raw = d.get("bounds", [-1.0e4, 1.0e4, -1.0e4, 1.0e4])
        return MultiPlaneWedgeSurface(
            planes=[WedgePlane3D.from_dict(p) for p in d["planes"]],
            bounds=(float(b_raw[0]), float(b_raw[1]), float(b_raw[2]), float(b_raw[3])),
        )
    if kind == "mesh":
        faces = d.get("faces")
        return MeshSlipSurface(
            vertices=np.asarray(d["vertices"], dtype=float),
            faces=None if faces is None else np.asarray(faces, dtype=np.int64),
            auto_orient=bool(d.get("auto_orient", True)),
        )
    if kind == "implicit":
        raise ValueError("ImplicitSlipSurface cannot be deserialized from JSON (callable F).")
    raise ValueError(f"Unknown 3D slip surface kind: {kind!r}")


__all__ = [
    "CompositeEllipsoidPlaneSurface",
    "EllipsoidSurface",
    "ImplicitSlipSurface",
    "MeshSlipSurface",
    "MultiPlaneWedgeSurface",
    "SlipSurface3D",
    "SplinePatchSurface",
    "WeakLayerClippedSurface",
    "WedgePlane3D",
    "cylindrical_surface",
    "sphere_surface",
    "surface_from_dict",
]
