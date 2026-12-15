"""Host-side staggered metrics for the LICOM cubed-sphere viscosity stencil."""

import numpy as np


_RADIUS = 6_371_200.0  # metres, lib_grid.F90


def _dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def _xyz(lonlat):
    lon, lat = lonlat[..., 0], lonlat[..., 1]
    return np.stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)), axis=-1)


def _crossing(a, b, c, d):
    """Intersection of the A-A and B-B great circles, choosing the near pole."""
    # Subtract first to avoid cancellation in cross products on fine grids.
    axis = np.cross(np.cross(a, b - a), np.cross(c, d - c))
    length = np.sqrt(_dot(axis, axis))
    if not np.all(length > 0):
        raise ValueError("Degenerate A/B great-circle intersection in viscosity grid")
    return axis / np.copysign(length, _dot(axis, a))[..., None]


def _distance(a, b):
    normal = np.cross(a, b - a)
    return _RADIUS * np.arctan2(np.sqrt(_dot(normal, normal)), _dot(a, b))


def _inverse_area(points):
    """Same spherical quadrilateral as lib_4pt_area, via two solid angles."""
    def angle(a, b, c):
        # This form avoids subtracting 2*pi from a nearly equal angle sum.
        triple = _dot(a, np.cross(b - a, c - a))
        return 2 * np.arctan2(triple, 1 + _dot(a, b) + _dot(b, c) + _dot(c, a))

    sw, se = points[:-1, :-1], points[1:, :-1]
    ne, nw = points[1:, 1:], points[:-1, 1:]
    area = (angle(sw, se, ne) + angle(sw, ne, nw)) * _RADIUS**2
    if not np.all(area > 0):
        raise ValueError("Nonpositive staggered control volume in viscosity grid")
    return 1.0 / area


def _face_metrics(a, b, missing):
    # Three halo cells. Include the A points just beyond each tile edge
    # and both bounding faces. C volumes have D vertices, D volumes C.
    if "rdc" in missing or "b_dx" in missing:
        d = _crossing(a[2:-2, 2:-3], a[2:-2, 3:-2], b[2:-2, 3:-2], b[3:-1, 3:-2])
        if "rdc" in missing:
            yield "rdc", _inverse_area(d)
        if "b_dx" in missing:
            yield "b_dx", _distance(d[:-1], d[1:])
    if "rdd" in missing or "b_dy" in missing:
        c = _crossing(a[2:-3, 2:-2], a[3:-2, 2:-2], b[3:-2, 2:-2], b[3:-2, 3:-1])
        if "rdd" in missing:
            yield "rdd", _inverse_area(c)
        if "b_dy" in missing:
            yield "b_dy", _distance(c[:, :-1], c[:, 1:])


def viscosity_metrics(data):
    """Return FP64 [tile,i,j] fields for a three-halo LICOM grid.

    Accept either a raw NPZ mapping or a dict. Prefer supplied metrics.
    Derive missing C/D areas and B lengths from the native great-circle
    mesh in radians, never from cell-centre averages. Only the unused
    outer halo of reconstructed metrics is filled by edge replication.
    """
    def get(name):
        return np.asarray(data[name], dtype=np.float64)

    result = {}
    for axis in ("x", "y"):
        key = "a_d" + axis
        result[key] = get(key) if key in data else 1.0 / get("rd" + axis)
    shape = result["a_dx"].shape
    if len(shape) != 3 or min(shape[1:]) <= 6 or shape[0] == 0:
        raise ValueError("Expected A-grid metrics with [tile,i,j] and three halo cells")
    if "a_cosa" in data:
        result["a_cosa"] = get("a_cosa")
    else:
        metric = get("a_gct")
        result["a_cosa"] = -metric[..., 0, 1] / metric[..., 0, 0]

    ni, nj = shape[1:]
    missing = set()
    for key in ("b_dx", "b_dy", "rdc", "rdd"):
        if key in data:
            result[key] = get(key)[:, :ni, :nj]
        else:
            missing.add(key)
            result[key] = np.empty(shape, dtype=np.float64)
    if missing:
        if "a_pt" not in data or "b_pt" not in data:
            raise ValueError("Viscosity needs A/B coordinates. Regenerate the grid NPZ with "
                             "src/initial_field/main.py to include a_pt and b_pt.")
        a, b = get("a_pt"), get("b_pt")[:, :ni, :nj]
        if a.shape != shape + (2,) or b.shape != a.shape:
            raise ValueError("Expected A/B lon-lat coordinates with [tile,i,j,2]")
        for tile in range(shape[0]):
            for key, values in _face_metrics(_xyz(a[tile]), _xyz(b[tile]), missing):
                pads = ((3, 3 if key == "rdd" else 2), (3, 3 if key == "rdc" else 2))
                result[key][tile] = np.pad(values, pads, mode="edge")

    for key, values in result.items():
        if values.shape != shape or not np.isfinite(values).all():
            raise ValueError(f"Invalid viscosity metric {key} for A-grid shape {shape}")
        if key == "a_cosa":
            if np.any(np.abs(values) >= 1):
                raise ValueError("Degenerate A-grid basis")
        else:
            # A file may only define the fields at the faces used by the stencil.
            if key == "rdc":
                active = values[:, 3:-2, 3:-3]
            elif key == "rdd":
                active = values[:, 3:-3, 3:-2]
            elif key in ("b_dx", "b_dy"):
                active = values[:, 3:-2, 3:-2]
            else:
                active = values
            if np.any(active <= 0):
                raise ValueError(f"Nonpositive viscosity metric {key}")
        result[key] = np.ascontiguousarray(values)
    return result
