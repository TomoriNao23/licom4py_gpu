"""Historical daily forcing, mixed-layer criterion and tracer integration.

The archived run had GM off. With GM on, retain both halves of the GM
vertical coefficient and the GM fluxes in each stage. The background
vertical diffusivity still has the historical implicit half only.
"""

import jax.numpy as jnp

from .initial import ocean_driver
from .initial.ocean import _salinity_anomaly


def archive_weights(month, day):
    """Forcing_base.F90:374-418, zero-based indices and unnormalized weights."""
    lengths = jnp.asarray((31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31), jnp.int32)
    mid = jnp.asarray((15, 14, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15), jnp.int32)
    m = jnp.asarray(month, jnp.int32) - 1
    d = jnp.asarray(day, jnp.int32)
    delta = d - mid[m]
    left = jnp.where(delta < 0, (m - 1) % 12, m)
    right = (left + 1) % 12
    # Keep the original jump after midmonth and fixed climatology lengths.
    a = jnp.where(delta < 0, mid[left], jnp.where(delta == 0, 1, delta))
    b = jnp.where(delta < 0, d, jnp.where(delta == 0, 0, lengths[m] - d + mid[right]))
    return left, right, a, b


def daily_forcing(monthly, vit, month, day):
    """Adapt already-rotated monthly forcing. Inputs use one-based calendar dates."""
    left, right, a, b = archive_weights(month, day)
    wet = vit[:, 0]
    inverse = jnp.asarray(1., dtype=monthly['sss'].dtype) / (a + b)
    out = {k: (v[:, left] * a + v[:, right] * b) * wet * inverse
           for k, v in monthly.items()}
    out['sss'] = _salinity_anomaly(out['sss'], wet)
    out['psa'] = out['ustar'] = jnp.zeros_like(wet)
    return out


def historical_mixing(state, rt, forcing, topo, vertical, grid):
    """READYC:185 takes nine consecutive FP64 values beginning at C(1,9)."""
    table = vertical['c']
    if table.shape != (30, 9):
        raise ValueError('Historical MLD expects C(30,9)')
    # Only vertical_mixing reads row zero for the MLD criterion. The separate
    # READYT, static stability and convection calls still use the real table.
    replay = jnp.concatenate((table[:9, 8][None, :], table[1:]), axis=0)
    return ocean_driver.mixing_step(state, rt, forcing, topo, {**vertical, 'c': replay}, grid)


def tracer_step(state, mixing, forcing, topo, vertical, grid, *, gm=False,
                dts=1200., gamma=1. / (10 * 86400.), iso_ldd97=True, iso_bf=True,
                ahisop=1000., gm_bf_scale=2000., gm_constant=500.):
    """Use the archive advection and diffusion rules with optional GM90."""
    from .tracer.ocean_ts import tracer_ts

    scalar, _ = ocean_driver.exchanges(grid, topo=topo, wet_corners=True)
    options = {}
    if gm:
        from . import isopyc
        iso = isopyc.isopyc_mixing(
            state['tb'], state['sb'], mixing.amld, state['rict'], topo, vertical, grid,
            iso_ldd97=iso_ldd97, iso_bf=iso_bf, ahisop=ahisop,
            bf_scale=gm_bf_scale, constant=gm_constant)
        options = dict(gm_vertical=iso['gm_vertical'],
                       isoflux=lambda t, s, tf, n: isopyc.isoflux(
                           iso, t, s, tf, n, topo, vertical, grid))
    fields = ocean_driver.pick(state, 't s tb sb ist uu_tracer vv_tracer h0_tracer')
    return tracer_ts(**fields, akt_t=mixing.akt_t, akt_s=mixing.akt_s, forcing=forcing,
                     topo=topo, vertical=vertical, grid=grid, dts=dts, gamma=gamma,
                     ext_scalar=scalar, historical=True, **options)
