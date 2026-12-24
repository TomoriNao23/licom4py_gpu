"""Initialization kernels for offline LICOM4. Call inside the configured shard_map.

2026-12-15: Reject partial restarts and share the midnight history rules.
"""
import jax.numpy as jnp

from licom.initial.ocean_files import restart_shapes
from licom.initial.topography import build_topography
from licom.kernel import Communication
from licom.ocean_step import midnight
from licom.kernel.cube import ext_scalar, ext_vector
from licom.operators.ocean_remap import initial_transports, vinteg


def pad_tiles(field):
    return jnp.pad(field, [(0, 0)] * (field.ndim - 2) + [(3, 3), (3, 3)])


def exchanges(grid, px=1, py=1, *, topo=None, surface=False, wet_corners=False):
    """Use physical corner tables and the configured face communication backend."""
    common = grid['k2e_coef'], grid['k2e_loc_i'], grid['k2e_loc_j']
    corners = tuple(grid['k2e_' + key + '_corner_' + axis]
                    for key in ('loc', 'coef') for axis in ('x', 'y'))
    inner = jnp.zeros_like(grid['a_sina']).at[:, 3:-3, 3:-3].set(1)

    def masks(field):
        # Monthly forcing is stacked on the same axis as the ocean levels.
        raw, target = topo['mask'], topo['vit']
        if field.ndim == 3:
            return raw[:, 0], target[:, 0] > 0
        if surface:
            return raw[:, 0], target[:, :1] > 0
        return raw, target > 0

    active = topo is not None and 'open_x' in topo

    def scalar(field, mask=None, *, wet_mask=None):
        if not active:
            # Scalar vertices only. In particular do not enable coastal
            # pressure, velocity or topography changes for full rollback.
            raw = masks(field)[0] if wet_corners else None
            return ext_scalar(field, *common, px, py, mask=mask, corners=corners,
                              wet_mask=wet_mask, corner_mask=raw)
        raw, wet = masks(field)
        result = ext_scalar(jnp.where(wet, field, 0), *common, px, py,
                            corners=corners, wet_mask=raw)
        return jnp.where(wet, result, 0)

    def vector(u, v):
        raw = None
        if active:
            raw, wet = masks(u)
            u, v = jnp.where(wet, u, 0), jnp.where(wet, v, 0)
        u, v = ext_vector(u, v, *common, grid['a_c2l'], grid['a_l2c'],
                          inner, 1 - inner, px, py, corners=corners, wet_mask=raw)
        if active:
            return jnp.where(wet, u, 0), jnp.where(wet, v, 0)
        return u, v

    return scalar, vector


def ocean_topography(kmt, vertical, grid, *, wet_boundaries=False):
    scalar, _ = exchanges(grid)
    return build_topography(pad_tiles(kmt), vertical['dzp'], grid['c_dx'], grid['d_dy'],
                            Communication.update_domain, scalar, wet_boundaries=wet_boundaries)


def _salinity_anomaly(salinity, wet):
    """Convert practical salinity to LICOM units and zero dry cells."""
    return (salinity - 35.) * 0.001 * wet


def initial_state(fields, topo, scalar, vector, *, diagnostics=True, dzp=None):
    """Cold-start SS is in psu. Restart SS is already (S - 35) / 1000."""
    # Validate keys and static shapes before any exchange, including under jit.
    if fields['TT'].ndim != 4 or fields['SS'].shape != fields['TT'].shape:
        raise ValueError('TT and SS must share shape (tile, level, i, j)')
    restart = restart_shapes(fields['TT'].shape)
    t, s = pad_tiles(fields['TT']), pad_tiles(fields['SS'])
    if any(key in fields for key in restart):
        for key, shape in restart.items():
            if key not in fields or fields[key].shape != shape:
                raise ValueError(f'restart requires {key} with shape {shape}')
        u, v = pad_tiles(fields['uo']), pad_tiles(fields['vo'])
        ub, vb = pad_tiles(fields['ub']), pad_tiles(fields['vb'])
        if 'open_x' in topo:
            # Shoaling removes restart levels. Preserve the surviving shear
            # and the supplied barotropic mean before constructing transports.
            def project(a, bar):
                wet = topo['vit']
                a = jnp.where(wet, a, 0)
                mean = vinteg(a, dzp, topo['ohbt'], wet)
                return jnp.where(wet, a + (bar - mean)[:, None], 0)
            u, v = project(u, ub), project(v, vb)
        u, v = vector(u, v)
        ub, vb = vector(ub, vb)
        h0 = scalar(pad_tiles(fields['h0']), topo['mask'][:, 0])
        t, s = scalar(t, topo['mask']), scalar(s, topo['mask'])
    else:
        u = v = jnp.zeros_like(t)
        ub = vb = h0 = jnp.zeros_like(t[:, 0])
        t, s = scalar(t), scalar(_salinity_anomaly(s, topo['vit']))
    state = midnight(dict(t=t, s=s, u=u, v=v, h0=h0, ub=ub, vb=vb), jnp.int32(0))
    if diagnostics:
        state['ws'] = jnp.zeros((t.shape[0], t.shape[1] + 1, *t.shape[2:]), dtype=t.dtype)
    return state


def initialize(fields, topo, vertical, grid, *, diagnostics=True, wet_corners=False):
    """Expose all restart intermediates for verification, or just the integration state."""
    state = initial_state(fields, topo, *exchanges(grid, topo=topo, wet_corners=wet_corners),
                          diagnostics=diagnostics, dzp=vertical['dzp'])
    transport = initial_transports(state['ub'], state['vb'], state['h0'], state['u'], state['v'],
                                   grid['a_gct'], grid['a_sina'], vertical['dzp'], topo)
    if diagnostics:
        return {**state, **transport}
    # READYC reconstructs ws. Only the two edge transports persist into READYT.
    return dict(state, utf=transport['utf'], vtf=transport['vtf'])


def rotate_monthly(monthly, topo, a_l2c, scalar, vector):
    """Rotate geographical wind stress before halo exchange, as in forcing_init."""
    su, sv = pad_tiles(monthly['su']), pad_tiles(monthly['sv'])
    wet = topo['vit'][:, :1]
    def rotate(d):
        return (a_l2c[:, None, ..., d, 0] * su + a_l2c[:, None, ..., d, 1] * sv) * wet
    su, sv = vector(rotate(0), rotate(1))
    out = {k: scalar(pad_tiles(monthly[k]), topo['mask'][:, 0])
           for k in ('sst', 'sss', 'swv', 'nswv', 'seaice')}
    return dict(su=su, sv=sv, **out)


def prepare_forcing(monthly, topo, grid, *, wet_corners=False):
    exchange = exchanges(grid, topo=topo, surface=True, wet_corners=wet_corners)
    return rotate_monthly(monthly, topo, grid['a_l2c'], *exchange)


def daily_forcing(monthly, vit, month, day):
    """Evaluate only when isc == 0. Month and day follow the outer-step clock.

    LICOM4 uses fixed climatology lengths even on February 29.
    """
    days = jnp.asarray((31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31), jnp.int32)
    month = jnp.asarray(month, jnp.int32) - 1
    delta = jnp.asarray(day, jnp.int32) - jnp.where(month == 1, 14, 15)
    left = jnp.where(delta >= 0, month, (month - 1) % 12)
    right = (left + 1) % 12
    a = jnp.where(delta >= 0, delta, days[left] + delta)
    b = days[left] - a
    wet = vit[:, 0]
    # Match the Intel reference's one rounded reciprocal per month.
    inv_days = jnp.asarray(1., dtype=monthly['sss'].dtype) / (a + b)
    out = {k: (v[:, left] * b + v[:, right] * a) * wet * inv_days
           for k, v in monthly.items()}
    out['sss'] = _salinity_anomaly(out['sss'], wet)
    out['psa'] = out['ustar'] = jnp.zeros_like(wet)
    return out
