"""
File: cube.py
Description: Pure functions for cubed-sphere grid operations, including boundary remapping
    and vector transformations. All functions are pure — no singleton data access.
    Grid data is stored in Dg; Cube only provides static computation methods.

Author: Chtholly <mengleshan@mail.iap.ac.cn>
Created: 2026-03-15
Updated: 2026-04-13

REVISION HISTORY:
    15/03/2026 - Initial implementation
    11/04/2026 - Pre-compiled constants/slices, eliminated try/except, removed unused params
    13/04/2026 - Converted to pure functions; data moved to Dg
"""

# Third-party imports
import jax
import jax.numpy as jnp

from .communication import Communication

# ==========================================
# Pre-compiled Constants (module-level, compiled once at import)
# ==========================================
_NG = 3  # Number of ghost/halo points for remapping

# Pre-compiled slice objects for edges
_SL_W = jnp.s_[..., _NG:-_NG, :_NG]
_SL_E = jnp.s_[..., _NG:-_NG, -_NG:]
_SL_S = jnp.s_[..., :_NG, _NG:-_NG]
_SL_N = jnp.s_[..., -_NG:, _NG:-_NG]


# ==========================================
# Pure Functions (no singleton access)
# ==========================================


def _wet_pair(lo, hi, m0, m1, weights):
    """Keep the original linear interpolant or use the only wet donor.

    Support 0/1/2 denotes missing, one-sided and complete source stencils.
    Never multiply a dry source by zero: land fill values can be NaN.
    """
    w0, w1 = weights[..., 0], weights[..., 1]
    use0, use1 = (m0 > 0) & (w0 > 0), (m1 > 0) & (w1 > 0)
    lo, hi = jnp.where(use0, lo, 0), jnp.where(use1, hi, 0)
    value = jnp.where(use0 & use1, w0 * lo + w1 * hi, lo + hi)
    return value, use0.astype(jnp.uint8) + use1.astype(jnp.uint8)


def _remap_corners(raw, field, coef, loc_i, loc_j, corners, ix, iy, px, py,
                   wet_mask=None, support=None):
    """Apply the two stages of LICOM4 cube_rmp to the four physical vertices."""
    h = _NG
    faces, ni, nj = field.shape
    tile = jnp.arange(faces)[:, None, None]
    k = jnp.arange(2 * h)

    def boundary(size, partition, count):
        # Table indices 0:3 and 3:6 represent Fortran -2:0 and 1:3.
        index = jnp.where(k < h, k, size - 2 * h + k)
        active = jnp.where(k < h, partition == 0, partition == count - 1)
        return index, active

    rows, on_i = boundary(ni, iy, py)
    cols, on_j = boundary(nj, ix, px)
    active = on_i[:, None] & on_j[None, :]
    i, j = rows[:, None], cols[None, :]
    distance = jnp.where(k < h, h - k, k - h + 1)
    along_i = distance[:, None] < distance[None, :]
    diagonal = distance[:, None] == distance[None, :]

    # Off-diagonal points read the unmodified exchange buffer (var_kik).
    # LICOM4 uses unmasked two-point interpolation here even for tracers.
    lo = jnp.where(along_i, jnp.asarray(loc_i)[:, i, j], jnp.asarray(loc_j)[:, i, j])
    lo = jnp.where(active & ~diagonal, lo, 0)
    weights = jnp.asarray(coef)[:, i, j]

    def sample(a, index):
        return a[tile, jnp.where(along_i, index, i), jnp.where(along_i, j, index)]

    left, right = sample(raw, lo), sample(raw, lo + 1)
    if wet_mask is None:
        values = weights[..., 0] * left + weights[..., 1] * right
    else:
        values, count = _wet_pair(left, right, sample(wet_mask, lo),
                                  sample(wet_mask, lo + 1), weights)
        support = support.at[:, i, j].set(jnp.where(active & ~diagonal, count, 0))
    values = jnp.where(diagonal, 0, values)
    field = field.at[:, i, j].set(jnp.where(active, values, field[:, i, j]))

    # Both diagonals of this 6x6 patch sample the newly interpolated strips
    # and off-diagonal points. Only the twelve diagonal stencils are defined.
    ic = jnp.concatenate((k, k))
    jc = jnp.concatenate((k, k[::-1]))
    i, j = rows[ic], cols[jc]
    active = active[ic, jc]
    loc_x, loc_y, wx, wy = (jnp.asarray(a)[:, ic, jc] for a in corners)
    # Fortran uses global interior coordinates starting at 1 on each face.
    li = jnp.where(active[:, None], loc_x + h - 1 - iy * (ni - 2 * h), 0)
    lj = jnp.where(active[:, None], loc_y + h - 1 - ix * (nj - 2 * h), 0)
    x, y = field[tile, li, j[:, None]], field[tile, i[:, None], lj]
    terms = (x * wx + y * wy) * 0.5
    values = sum(terms[..., n] for n in range(4))
    if wet_mask is not None:
        # A fourth-order corner extrapolation has large signed weights.
        # If either line lacks any donor, use only adjacent wet samples.
        # Skipping over an unsupported point could connect separate basins.
        sx, sy = support[tile, li, j[:, None]], support[tile, i[:, None], lj]
        complete = jnp.all((sx == 2) & (sy == 2), axis=-1)
        mx = (sx != 0) & (jnp.abs(li - i[:, None]) == 1)
        my = (sy != 0) & (jnp.abs(lj - j[:, None]) == 1)
        count = jnp.sum(mx, axis=-1) + jnp.sum(my, axis=-1)
        total = jnp.sum(jnp.where(mx, x, 0) + jnp.where(my, y, 0), axis=-1)
        values = jnp.where(complete, values, total / jnp.maximum(count, 1))
    return field.at[:, i, j].set(jnp.where(active, values, field[:, i, j]))


def _expand_after_tile(array, ndim):
    """Keep the tile axis aligned across any packed tracer and level axes."""
    return array.reshape(array.shape[:1] + (1,) * (ndim - array.ndim) + array.shape[1:])


def cube_rmp(var, coef, loc_i_local, loc_j_local, px, py, mask=None, corners=None,
             wet_mask=None, corner_mask=None):
    """Remap an exchanged (tile, ..., i, j) field at physical face boundaries.

    Mask arguments expect already exchanged halos and may omit packed
    tracer axes. Use mask for the original LICOM4 scalar scheme or wet_mask
    for binary ocean masks, including at the physical cube vertices.
    corner_mask selects the same wet vertex reconstruction for full rollback,
    while retaining the original masked or unmasked straight edges.
    The optional corner tuple holds k2e_loc_corner_x,
    k2e_loc_corner_y, k2e_coef_corner_x and k2e_coef_corner_y, each shaped
    (tile, 6, 6, 4), with global Fortran integer locations. Without this
    tuple the W92 nearest-row vertex extension is retained.
    """
    if wet_mask is not None and (mask is not None or corner_mask is not None):
        raise ValueError("wet_mask cannot be combined with mask or corner_mask")
    if corner_mask is not None and corners is None:
        raise ValueError("corner_mask requires physical vertex tables")
    # Axis 0 holds the local faces; any packed field axes follow it.
    if var.ndim > 3:
        if mask is not None:
            mask = jnp.broadcast_to(_expand_after_tile(mask, var.ndim), var.shape)
        if wet_mask is not None:
            wet_mask = jnp.broadcast_to(_expand_after_tile(wet_mask, var.ndim), var.shape)
        if corner_mask is not None:
            corner_mask = jnp.broadcast_to(_expand_after_tile(corner_mask, var.ndim), var.shape)
        axes = (1, None, None, None, None, None, 1 if mask is not None else None,
                None, 1 if wet_mask is not None else None, 1 if corner_mask is not None else None)
        return jax.vmap(cube_rmp, in_axes=axes, out_axes=1)(
            var, coef, loc_i_local, loc_j_local, px, py, mask, corners, wet_mask, corner_mask
        )

    ix = jax.lax.axis_index("x")
    iy = jax.lax.axis_index("y")
    h = _NG

    def edge_inputs(field, strip, region, indices):
        return field[strip], indices[region], coef[region + (slice(None),)]

    def interpolate(data, index, weights, axis, strip):
        lo = jnp.take_along_axis(data, index, axis=axis)
        hi = jnp.take_along_axis(data, index + 1, axis=axis)
        w0, w1 = weights[..., 0], weights[..., 1]
        if wet_mask is not None or corner_mask is not None:
            wet = (corner_mask if corner_mask is not None else wet_mask)[strip]
            pair = _wet_pair(lo, hi, jnp.take_along_axis(wet, index, axis=axis),
                            jnp.take_along_axis(wet, index + 1, axis=axis), weights)
            if wet_mask is not None:
                return pair
        original = legacy_edge(lo, hi, w0, w1, index, axis, strip)
        return (original, *pair) if corner_mask is not None else original

    def legacy_edge(lo, hi, w0, w1, index, axis, strip):
        if mask is None:
            return w0 * lo + w1 * hi
        wet = mask[strip]
        m0 = jnp.take_along_axis(wet, index, axis=axis)
        m1 = jnp.take_along_axis(wet, index + 1, axis=axis)
        numerator = lo * w0 * m0 + hi * w1 * m1
        denominator = w0 * m0 + w1 * m1
        dry = denominator < 1.0e-10
        return jnp.where(dry, 0, numerator / jnp.where(dry, 1, denominator))

    edges = (
        (jnp.s_[..., :, :h], _SL_W, loc_i_local, -2, ix == 0),
        (jnp.s_[..., :, -h:], _SL_E, loc_i_local, -2, ix == px - 1),
        (jnp.s_[..., :h, :], _SL_S, loc_j_local, -1, iy == 0),
        (jnp.s_[..., -h:, :], _SL_N, loc_j_local, -1, iy == py - 1),
    )
    # Keep the W92 three-face fast path. Assemble ocean strips out of place
    # for every layout, including one complete face per rank. In-place scatter
    # lowering can otherwise reuse an already remapped source at the end of
    # a strip when the last two targets share their lower source index.
    if ((px == py == 1 and var.shape[0] == 3) or corners is not None or
            mask is not None or wet_mask is not None):
        def complete_edge(strip, region, indices, axis, active):
            data, index, weights = edge_inputs(var, strip, region, indices)
            original = jax.lax.slice_in_dim(data, h, data.shape[axis] - h, axis=axis)
            if corner_mask is not None:
                original = original, original, jnp.zeros(original.shape, jnp.uint8)
            elif wet_mask is not None:
                # Only a physical vertex consumes the extra support data.
                original = original, jnp.zeros(original.shape, jnp.uint8)
            return jax.lax.cond(
                active, lambda: interpolate(data, index, weights, axis, strip), lambda: original
            )

        strips = tuple(complete_edge(*edge) for edge in edges)

        def side_column(edge, original, x_boundary):
            if corners is not None:
                return jnp.concatenate((original[..., :h, :], edge, original[..., -h:, :]), axis=-2)
            # Cube vertices repeat the nearest row of the remapped west or east edge.
            low = jnp.where(x_boundary & (iy == 0), edge[..., :1, :], original[..., :h, :])
            high = jnp.where(
                x_boundary & (iy == py - 1), edge[..., -1:, :], original[..., -h:, :]
            )
            return jnp.concatenate((low, edge, high), axis=-2)

        def assemble(a, west, east, south, north):
            left = side_column(west, a[..., :, :h], ix == 0)
            middle = jnp.concatenate((south, a[..., h:-h, h:-h], north), axis=-2)
            right = side_column(east, a[..., :, -h:], ix == px - 1)
            return jnp.concatenate((left, middle, right), axis=-1)

        support = None
        if corner_mask is not None:
            # Even an unmasked cold start needs wet edge samples to construct
            # its vertices. Keep the historical strips for the final assembly.
            original, strips, counts = zip(*strips)
        elif wet_mask is not None:
            strips, counts = zip(*strips)
        vertex_mask = corner_mask if corner_mask is not None else wet_mask
        if vertex_mask is not None and corners is not None:
            support = assemble(jnp.zeros(var.shape, jnp.uint8), *counts)
        field = assemble(var, *strips)
        if corners is not None:
            field = _remap_corners(
                var, field, coef, loc_i_local, loc_j_local, corners, ix, iy, px, py,
                vertex_mask, support
            )
        return assemble(field, *original) if corner_mask is not None else field

    def write_region(field, region, values, active):
        return jax.lax.cond(active, lambda v: v.at[region].set(values), lambda v: v, field)

    for strip, region, indices, axis, active in edges:
        data, index, weights = edge_inputs(var, strip, region, indices)
        var = write_region(var, region, interpolate(data, index, weights, axis, strip), active)

    extensions = (
        (jnp.s_[..., :h, :h], var[..., h, :h], (iy == 0) & (ix == 0)),
        (jnp.s_[..., :h, -h:], var[..., h, -h:], (iy == 0) & (ix == px - 1)),
        (jnp.s_[..., -h:, :h], var[..., -h - 1, :h], (iy == py - 1) & (ix == 0)),
        (jnp.s_[..., -h:, -h:], var[..., -h - 1, -h:], (iy == py - 1) & (ix == px - 1)),
    )
    for region, row, active in extensions:
        extended = jnp.expand_dims(row, axis=-2)
        var = write_region(var, region, extended, active)
    return var


def _relay_remapped_corners(field, mesh_axis, axis):
    """Copy remapped face edges across cuts between shards of the same face.

    At an edge/cut intersection the initial exchange supplied raw ghost
    values. GM90's transverse density gradient needs the remapped diagonal.
    Pack both end strips so each neighbor receives just 2*h*h values per
    level. Nonperiodic shifts leave the physical cube vertices intact.
    """
    h = _NG
    across = -2 if axis == -1 else -1
    n = field.shape[across]

    def part(a, start, stop):
        return jax.lax.slice_in_dim(a, start, stop, axis=across)

    ends = jnp.concatenate((part(field, 0, h), part(field, n-h, n)), axis=across)
    ends = Communication._exchange_internal_halo(ends, mesh_axis, axis)
    return jnp.concatenate((part(ends, 0, h), part(field, h, n-h), part(ends, h, 2*h)),
                           axis=across)


def ext_scalar(var, coef, loc_i_local, loc_j_local, px, py, mask=None, corners=None,
               *, wet_mask=None, corner_mask=None):
    """Exchange and remap scalars, then relay ocean edges on split faces."""
    var = Communication.update_domain(var)
    var = cube_rmp(var, coef, loc_i_local, loc_j_local, px, py, mask, corners, wet_mask,
                   corner_mask)
    if corners is not None or mask is not None or wet_mask is not None:
        if px > 1:
            var = _relay_remapped_corners(var, "x", -1)
        if py > 1:
            var = _relay_remapped_corners(var, "y", -2)
    return var


def ext_vector(u, v, coef, loc_i_local, loc_j_local, a_c2l, a_l2c, inner, outer, px, py,
               corners=None, *, wet_mask=None):
    """Rotate and exchange all levels of a (tile, ..., i, j) vector pair."""
    a_c2l = _expand_after_tile(a_c2l, u.ndim + 2)
    a_l2c = _expand_after_tile(a_l2c, u.ndim + 2)
    inner = _expand_after_tile(inner, u.ndim)
    outer = _expand_after_tile(outer, u.ndim)
    ull = (a_c2l[..., 0, 0] * u + a_c2l[..., 0, 1] * v) * inner
    vll = (a_c2l[..., 1, 0] * u + a_c2l[..., 1, 1] * v) * inner

    # Package the two variables together into a single array for simultaneous communication.
    # We stack on axis 1 ensuring 'vtile' rigorously remains the very first axis (axis 0).
    packed = jnp.stack([ull, vll], axis=1)
    split_ocean = (corners is not None or wet_mask is not None) and (px > 1 or py > 1)
    if split_ocean:
        # Defer the same-face corner relay until after the inverse rotation.
        packed = Communication.update_domain(packed)
        packed = cube_rmp(packed, coef, loc_i_local, loc_j_local, px, py,
                          corners=corners, wet_mask=wet_mask)
    else:
        packed = ext_scalar(packed, coef, loc_i_local, loc_j_local, px, py,
                            corners=corners, wet_mask=wet_mask)

    ull_new = (a_l2c[..., 0, 0] * packed[:, 0] + a_l2c[..., 0, 1] * packed[:, 1]) * outer
    vll_new = (a_l2c[..., 1, 0] * packed[:, 0] + a_l2c[..., 1, 1] * packed[:, 1]) * outer

    if split_ocean:
        # Neighboring blocks on the same face share a basis. Copy their
        # original components exactly, avoiding roundoff from c2l -> l2c.
        # Including the remapped end strips also fills edge/cut intersections.
        uv = jnp.stack((jnp.where(inner, u, ull_new), jnp.where(inner, v, vll_new)), axis=1)
        if px > 1:
            uv = Communication._exchange_internal_halo(uv, "x", -1)
        if py > 1:
            uv = Communication._exchange_internal_halo(uv, "y", -2)
        return uv[:, 0], uv[:, 1]

    if wet_mask is not None:
        # Avoid reintroducing a stale fill value through NaN * 0.
        return jnp.where(inner, u, ull_new), jnp.where(inner, v, vll_new)
    u_new = ull_new + u * inner
    v_new = vll_new + v * inner

    return u_new, v_new


# ==========================================
# Cube Class (configure-time only, no hot-path data)
# ==========================================
class Cube:
    """
    Cube configuration utility.
    Builds pre-computed local indices at configure() time and stores them into Dg.
    No data is stored on Cube itself — all grid data lives in Dg.
    """

    @staticmethod
    def build_local_indices(loc_i, loc_j, nx_local, ny_local):
        """Translate the global remapping indices on each owning device."""
        from jax.experimental.shard_map import shard_map
        from licom.kernel.g2l import Global2Local

        def local_indices(i, j):
            i = i.astype(jnp.int32) - jax.lax.axis_index("y") * ny_local
            j = j.astype(jnp.int32) - jax.lax.axis_index("x") * nx_local
            return i, j

        specs = (loc_i.sharding.spec, loc_j.sharding.spec)
        build = shard_map(
            local_indices, mesh=Global2Local.mesh, in_specs=specs,
            out_specs=specs, check_rep=False,
        )
        return jax.jit(build)(loc_i, loc_j)
