"""
File: w92_field.py
Description: Velocity field transformation functions for converting between
    spherical (lat-lon) coordinates and cubed-sphere grid coordinates.

Author: Chtholly <mengleshan@mail.iap.ac.cn>
Created: 2025-09-22
Updated: 2026-05-14

REVISION HISTORY:
    22/09/2025 - Initial implementation of velocity transformation
    19/03/2026 - Consolidate typing imports; refactor imports to package-level paths
    14/05/2026 - Move initialization to CPU Host
"""

import math

import jax.numpy as jnp

from licom.duogrid import Dg


def initialize_test_velocity_field(momentum=None, test_case: str = "w92case2") -> None:
    """
    Initialize the analytical test fields on the already halo-padded mesh shards.
    """
    if test_case == "w92case2":
        lon = Dg.a_pt[..., 0]
        lat = Dg.a_pt[..., 1]
        a_l2c_padded = Dg.a_l2c

        ubar = 1.0
        alpha = 0.0
        radius = 6.371e6
        omega = 7.292e-5
        grav = 9.80
        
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
        
        h0_int = (
            -(radius * omega * ubar + ubar**2 / 2.0)
            * (
                (
                    -jnp.cos(lon) * jnp.cos(lat) * math.sin(alpha)
                    + jnp.sin(lat) * math.cos(alpha)
                )
                ** 2
                - 1.0 / 3.0
            )
            / grav
        )
        
        momentum.ub = u_cubed
        momentum.vb = v_cubed
        momentum.h0 = h0_int

    # ubp, vbp, h0p
    momentum.ubp = momentum.ub
    momentum.vbp = momentum.vb
    momentum.h0p = momentum.h0
