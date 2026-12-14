"""Initialization kernels for offline LICOM4. Call inside the configured shard_map.

2026-12-14: Keep partial restarts out of the cold-start salinity conversion.
"""
import jax.numpy as jnp

from licom.initial.ocean_files import restart_shapes
from licom.initial.topography import build_topography
from licom.kernel import Communication
from licom.kernel.cube import ext_scalar, ext_vector
from licom.operators.ocean_remap import initial_transports


def pad_tiles(field):
    return jnp.pad(field, [(0, 0)] * (field.ndim - 2) + [(3, 3), (3, 3)])


def exchanges(grid, px=1, py=1):
    """Use physical corner tables and the configured face communication backend."""
    common = grid['k2e_coef'], grid['k2e_loc_i'], grid['k2e_loc_j']
    corners = tuple(grid['k2e_' + key + '_corner_' + axis]
                    for key in ('loc', 'coef') for axis in ('x', 'y'))
    inner = jnp.zeros_like(grid['a_sina']).at[:, 3:-3, 3:-3].set(1)

    def scalar(field, mask=None):
        return ext_scalar(field, *common, px, py, mask=mask, corners=corners)

    def vector(u, v):
        return ext_vector(u, v, *common, grid['a_c2l'], grid['a_l2c'],
                          inner, 1 - inner, px, py, corners=corners)

    return scalar, vector


def ocean_topography(kmt, vertical, grid):
    scalar, _ = exchanges(grid)
    return build_topography(pad_tiles(kmt), vertical['dzp'], grid['c_dx'], grid['d_dy'],
                            Communication.update_domain, scalar)


def _salinity_anomaly(salinity, wet):
    """Convert practical salinity to LICOM units and zero dry cells."""
    return (salinity - 35.) * 0.001 * wet


def initial_state(fields, topo, scalar, vector):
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
        u, v = vector(pad_tiles(fields['uo']), pad_tiles(fields['vo']))
        ub, vb = vector(pad_tiles(fields['ub']), pad_tiles(fields['vb']))
        h0 = scalar(pad_tiles(fields['h0']), topo['mask'][:, 0])
        t, s = scalar(t, topo['mask']), scalar(s, topo['mask'])
    else:
        u = v = jnp.zeros_like(t)
        ub = vb = h0 = jnp.zeros_like(t[:, 0])
        t, s = scalar(t), scalar(_salinity_anomaly(s, topo['vit']))
    return dict(t=t, s=s, tb=t, sb=s, u=u, v=v, up=u, vp=v, h0=h0, h0p=h0, h0f=h0,
                h0bf=h0, ub=ub, vb=vb, ubp=ub, vbp=vb,
                ws=jnp.zeros((t.shape[0], t.shape[1] + 1, *t.shape[2:]), dtype=t.dtype),
                isb=jnp.int32(0), isc=jnp.int32(0), ist=jnp.int32(0))


def initialize(fields, topo, vertical, grid):
    state = initial_state(fields, topo, *exchanges(grid))
    transport = initial_transports(state['ub'], state['vb'], state['h0'], state['u'], state['v'],
                                   grid['a_gct'], grid['a_sina'], vertical['dzp'], topo)
    return {**state, **transport}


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


def prepare_forcing(monthly, topo, grid):
    return rotate_monthly(monthly, topo, grid['a_l2c'], *exchanges(grid))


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
