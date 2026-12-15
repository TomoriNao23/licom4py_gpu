"""
File: w92_field.py
Description: Velocity field transformation functions for converting between
    spherical (lat-lon) coordinates and cubed-sphere grid coordinates.

Author: Chtholly <mengleshan@mail.iap.ac.cn>
Created: 2025-09-22
Updated: 2026-12-15

REVISION HISTORY:
    22/09/2025 - Initial implementation of velocity transformation
    19/03/2026 - Consolidate typing imports; refactor imports to package-level paths
    14/05/2026 - Move initialization to CPU Host
"""

import math

import jax.numpy as jnp

from licom.constants import EARTH_OMEGA, EARTH_RADIUS, GRAVITY
from licom.datatype.momentum_data import barotropic_state
from licom.duogrid import Dg


def initialize_w92(test_case="w92case2", *, viscosity=False):
    """Build the named state and read-only grid used by each W92 substep."""
    if test_case == "w92case2":
        lon = Dg.a_pt[..., 0]
        lat = Dg.a_pt[..., 1]
        a_l2c_padded = Dg.a_l2c

        ubar = 1.0
        alpha = 0.0
        sin_rotation_lat = (
            -jnp.cos(lon) * jnp.cos(lat) * math.sin(alpha)
            + jnp.sin(lat) * math.cos(alpha)
        )
        # W92 prescribes its own Coriolis field, including for previously generated grids.
        Dg.a_f = 2.0 * EARTH_OMEGA * sin_rotation_lat

        u_rll_lon = ubar * (
            math.cos(alpha) * jnp.cos(lat)
            + math.sin(alpha) * jnp.cos(lon) * jnp.sin(lat)
        )
        u_rll_lat = -ubar * math.sin(alpha) * jnp.sin(lon)

        u_cubed = (
            a_l2c_padded[..., 0, 0] * u_rll_lon + a_l2c_padded[..., 0, 1] * u_rll_lat
        )
        v_cubed = (
            a_l2c_padded[..., 1, 0] * u_rll_lon + a_l2c_padded[..., 1, 1] * u_rll_lat
        )

        h0_int = -(EARTH_RADIUS * EARTH_OMEGA * ubar + ubar**2 / 2.0) * (
            sin_rotation_lat**2 - 1.0 / 3.0
        ) / GRAVITY

        state = barotropic_state(ub=u_cubed, vb=v_cubed, h0=h0_int)
    else:
        state = barotropic_state()

    # Take the grid view after applying the analytical Coriolis field above.
    grid = {name: getattr(Dg, name) for name in (
        "dzph_x", "dzph_y", "rdx", "rdy", "a_f", "k2e_coef", "loc_i_local",
        "loc_j_local", "a_c2l", "a_l2c", "inner", "outer", "a_gct", "a_sina",
        "rda", "c_dy", "d_dx", "dzph",
    )}
    if viscosity:
        for name in ("a_cosa", "a_dx", "a_dy", "b_dx", "b_dy", "rdc", "rdd"):
            grid[name] = getattr(Dg, name)
    return state, grid
