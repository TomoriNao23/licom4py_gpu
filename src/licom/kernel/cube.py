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


def cube_rmp(var, coef, loc_i_local, loc_j_local, px, py):
    """Interpolate the exterior halo strips and extend them into cube vertices."""
    # Axis 0 holds the local faces; any packed field axes follow it.
    if var.ndim > 3:
        return jax.vmap(cube_rmp, in_axes=(1, None, None, None, None, None), out_axes=1)(
            var, coef, loc_i_local, loc_j_local, px, py
        )

    ix = jax.lax.axis_index("x")
    iy = jax.lax.axis_index("y")
    h = _NG

    def edge_inputs(field, strip, region, indices):
        return field[strip], indices[region], coef[region + (slice(None),)]

    def interpolate(data, index, weights, axis):
        lo = jnp.take_along_axis(data, index, axis=axis)
        hi = jnp.take_along_axis(data, index + 1, axis=axis)
        return weights[..., 0] * lo + weights[..., 1] * hi

    edges = (
        (jnp.s_[..., :, :h], _SL_W, loc_i_local, -2, ix == 0),
        (jnp.s_[..., :, -h:], _SL_E, loc_i_local, -2, ix == px - 1),
        (jnp.s_[..., :h, :], _SL_S, loc_j_local, -1, iy == 0),
        (jnp.s_[..., -h:, :], _SL_N, loc_j_local, -1, iy == py - 1),
    )
    # Two tile devices each own three complete cubed-sphere faces.
    if px == py == 1 and var.shape[0] == 3:
        def complete_edge(strip, region, indices, axis, active):
            data, index, weights = edge_inputs(var, strip, region, indices)
            original = jax.lax.slice_in_dim(data, h, data.shape[axis] - h, axis=axis)
            return jax.lax.cond(
                active, lambda: interpolate(data, index, weights, axis), lambda: original
            )

        west, east, south, north = (complete_edge(*edge) for edge in edges)

        def side_column(edge, original, x_boundary):
            # Cube vertices repeat the nearest row of the remapped west or east edge.
            low = jnp.where(x_boundary & (iy == 0), edge[..., :1, :], original[..., :h, :])
            high = jnp.where(
                x_boundary & (iy == py - 1), edge[..., -1:, :], original[..., -h:, :]
            )
            return jnp.concatenate((low, edge, high), axis=-2)

        left = side_column(west, var[..., :, :h], ix == 0)
        middle = jnp.concatenate((south, var[..., h:-h, h:-h], north), axis=-2)
        right = side_column(east, var[..., :, -h:], ix == px - 1)
        return jnp.concatenate((left, middle, right), axis=-1)

    def write_region(field, region, values, active):
        return jax.lax.cond(active, lambda v: v.at[region].set(values), lambda v: v, field)

    for strip, region, indices, axis, active in edges:
        data, index, weights = edge_inputs(var, strip, region, indices)
        var = write_region(var, region, interpolate(data, index, weights, axis), active)

    corners = (
        (jnp.s_[..., :h, :h], var[..., h, :h], (iy == 0) & (ix == 0)),
        (jnp.s_[..., :h, -h:], var[..., h, -h:], (iy == 0) & (ix == px - 1)),
        (jnp.s_[..., -h:, :h], var[..., -h - 1, :h], (iy == py - 1) & (ix == 0)),
        (jnp.s_[..., -h:, -h:], var[..., -h - 1, -h:], (iy == py - 1) & (ix == px - 1)),
    )
    for region, row, active in corners:
        extended = jnp.expand_dims(row, axis=-2)
        var = write_region(var, region, extended, active)
    return var


def ext_scalar(var, coef, loc_i_local, loc_j_local, px, py):
    """Exchange scalar values across domain boundaries (pure function)."""
    var = Communication.update_domain(var)
    var = cube_rmp(var, coef, loc_i_local, loc_j_local, px, py)
    return var


def ext_vector(u, v, coef, loc_i_local, loc_j_local, a_c2l, a_l2c, inner, outer, px, py):
    """Exchange vector values across domain boundaries (pure function)."""
    ull = (a_c2l[..., 0, 0] * u + a_c2l[..., 0, 1] * v) * inner
    vll = (a_c2l[..., 1, 0] * u + a_c2l[..., 1, 1] * v) * inner

    # Package the two variables together into a single array for simultaneous communication.
    # We stack on axis 1 ensuring 'vtile' rigorously remains the very first axis (axis 0).
    packed = jnp.stack([ull, vll], axis=1)
    packed = ext_scalar(packed, coef, loc_i_local, loc_j_local, px, py)

    ull_new = (a_l2c[..., 0, 0] * packed[:, 0] + a_l2c[..., 0, 1] * packed[:, 1]) * outer
    vll_new = (a_l2c[..., 1, 0] * packed[:, 0] + a_l2c[..., 1, 1] * packed[:, 1]) * outer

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
