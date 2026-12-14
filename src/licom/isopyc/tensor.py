"""LICOM4 isopycnal slopes on the east, north and bottom faces of T cells.

Horizontal arrays use (tile, i, j), with levels immediately after tile.
K1 and K2 contain only component 3. K3 uses (tile, component, k, i, j).
All three preserve the Fortran 0:npz interface indexing.
"""
import jax
import jax.numpy as jnp

from licom.constants import EARTH_OMEGA
from licom.operators.eos import dens


_EPS = 1.e-25
_SCALE = 1.e10


def isopyc_init(topo, vertical, grid, *, iso_bf=True, ahisop=1000.):
    """Reference pressure classes, interface spacing and deformation radii."""
    dzp = jnp.asarray(vertical["dzp"])
    zt = jnp.abs(vertical["zkt"])
    if dzp.size < 2:
        raise ValueError("the LICOM4 surface extrapolation requires at least two levels")
    # isopyc_base accumulates zdzk without initializing it. Start at zero.
    depth = jax.lax.fori_loop(0, dzp.size, lambda k, total: total + dzp[k],
                              jnp.zeros((), dzp.dtype))
    dzw = jnp.concatenate((zt[:1], jnp.diff(zt), depth - zt[-1:]))
    limits = jnp.array([0, 1000, 2000, 3000, 4000, depth], dtype=dzp.dtype)
    mid = 0.5 * (limits[1:] + limits[:-1])
    # Keep both tables one-based. A tie selects the deeper reference level.
    krplin = zt.size - jnp.argmin(jnp.abs(zt[::-1, None] - mid), axis=0)
    kisrpl = 1 + jnp.sum(zt[:, None] > limits[None, 1:5], axis=1)
    wet = topo["vit"]
    ni, nj = wet.shape[-2:]

    def radius(pt):
        lat = pt[:, :ni, :nj, 1]
        freq = jnp.abs(2 * EARTH_OMEGA * jnp.sin(lat))
        value = jnp.where(freq == 0, 100000., 2 / jnp.where(freq == 0, 1, freq))
        return jnp.clip(value, 15000., 100000.)

    # LICOM4 F3 uses the first A-grid coordinate, while rrd1 uses the second.
    longitude = jnp.abs(grid["a_pt"][:, :ni, :nj, 0]) * (180. / jnp.pi)
    return dict(
        zt=zt, dzw=dzw, dzwr=1 / dzw, dzr=vertical["odzp"], tmask=wet,
        kisrpl=kisrpl.astype(jnp.int32), krplin=krplin.astype(jnp.int32),
        dptlim=limits, fzisop=jnp.ones_like(zt),
        f3=jnp.clip((70. - longitude) * 0.1, 0., 1.),
        rrd1=radius(grid["a_pt"]), rrd2=radius(grid["b_pt"]),
        ahisop=jnp.full_like(wet[:, 0], ahisop), athkdf=jnp.full_like(wet, 1000.),
        iso_bf=iso_bf,
    )


def _densities(tb, sb, iso, vertical):
    """Evaluate levels k-1, k and k+1 at the same reference pressure m(k)."""
    ref = iso["krplin"][iso["kisrpl"] - 1] - 1
    tref = jnp.asarray(vertical["to"])[ref, None, None]
    sref = jnp.asarray(vertical["so"])[ref, None, None]
    c = jnp.asarray(vertical["c"])[ref]
    # Retain only the three required slices of the five-reference rhoi table.
    rho = dens(tb - tref, sb - sref, c)
    above = dens(tb[:, :-1] - tref[1:], sb[:, :-1] - sref[1:], c[1:])
    below = dens(tb[:, 1:] - tref[:-1], sb[:, 1:] - sref[:-1], c[:-1])
    zero = jnp.zeros_like(rho[:, :1])
    return rho, jnp.concatenate((zero, above), 1), jnp.concatenate((below, zero), 1)


def _cell(a, di=0, dj=0):
    """Data at a stencil offset from isd+1:ied-1, jsd+1:jed-1."""
    return a[..., 1+di:a.shape[-2]-1+di, 1+dj:a.shape[-1]-1+dj]


def _limit(x, y, z, depth, radius, iso_ldd97, *, vertical=False):
    """Limit the slope to 0.01 and apply the optional LDD97 taper."""
    norm = jnp.sqrt(x**2 + y**2)
    z = jnp.minimum(z, -norm * 100.)
    slope = norm / jnp.abs(z + _EPS)
    f1 = 0.5 * (1 + jnp.tanh((0.004 - slope) / 0.001))
    offset = _EPS if vertical else 5.e-3
    r = depth[:, None, None] / (_cell(radius)[:, None] * (slope + offset))
    f2 = jnp.where(r >= 1, 1, 0.5 * (1 + jnp.sin(jnp.pi * (r - 0.5))))
    return z, jnp.where(iso_ldd97, f1, 1), jnp.where(iso_ldd97, f2, 1)


def _vertical_gradient(rho, above, below, kmt, offset, iso):
    """Vertical gradient at a lateral face, including both extrapolations."""
    dzw, dzwr, dzr = (iso[name][:, None, None] for name in ("dzw", "dzwr", "dzr"))
    here = 0.5 * (_cell(rho) + _cell(rho, *offset))
    upper = 0.5 * (_cell(above) + _cell(above, *offset))
    lower = 0.5 * (_cell(below[:, 0]) + _cell(below[:, 0], *offset))
    mid = (_SCALE * 0.25 * dzr[1:-1]
           * (_cell(above[:, 1:-1]) - _cell(below[:, 1:-1])
              + _cell(above[:, 1:-1], *offset) - _cell(below[:, 1:-1], *offset)))
    surface = dzwr[1] * (here[:, 0] * (dzw[0] + dzw[1]) - lower * dzw[0])
    top = _SCALE * dzr[0] * (surface - 0.5 * (lower + here[:, 0]))
    gradient = jnp.concatenate((top[:, None], mid, jnp.zeros_like(top[:, None])), axis=1)

    # The bottom calculation follows the surface calculation in Fortran. In
    # one-level columns it overwrites the surface with the k=0 density zero.
    last = jnp.minimum(_cell(kmt), _cell(kmt, *offset))
    bottom = dzwr[:-1] * (here * (dzw[:-1] + dzw[1:]) - upper * dzw[1:])
    bottom = dzr * _SCALE * (0.5 * (upper + here) - bottom)
    levels = jnp.arange(1, rho.shape[1] + 1)[:, None, None]
    return jnp.where(levels == last[:, None], bottom, gradient)


def _lateral_tensor(rho, above, below, iso, kmt, grid, iso_ldd97, *, east):
    """K1_3 and K2_3 have different metric denominators and coastal masks."""
    mask = iso["tmask"]
    if east:
        z = _vertical_gradient(rho, above, below, kmt, (1, 0), iso)
        normal = (_cell(mask) * _cell(mask, 1) / _cell(grid["b_dx"], 1)
                  * _SCALE * (_cell(rho, 1) - _cell(rho)))
        span = _cell(grid["b_dy"], 1, -1) + _cell(grid["b_dy"], 1)
        cross = 0.5 * _SCALE / span * (
            _cell(rho, 0, 1) - _cell(rho, 0, -1) + _cell(rho, 1, 1) - _cell(rho, 1, -1)
        )
        wet = (_cell(mask, 0, -1) * _cell(mask, 0, 1)
               * _cell(mask, 1, -1) * _cell(mask, 1, 1))
        radius = iso["rrd1"]
    else:
        z = _vertical_gradient(rho, above, below, kmt, (0, 1), iso)
        normal = (_cell(mask) * _cell(mask, 0, 1) / _cell(grid["d_dy"], 0, 1)
                  * _SCALE * (_cell(rho, 0, 1) - _cell(rho)))
        span = _cell(grid["b_dx"]) + _cell(grid["b_dx"], 1)
        cross = 0.5 * _SCALE / span * (
            _cell(rho, 1, 1) - _cell(rho, -1, 1) + _cell(rho, 1) - _cell(rho, -1)
        )
        wet = (_cell(mask, -1, 1) * _cell(mask, 1, 1)
               * _cell(mask, -1) * _cell(mask, 1))
        radius = iso["rrd2"]
    cross = jnp.where(wet < 1, 0, cross)
    z, f1, f2 = _limit(normal, cross, z, iso["zt"], radius, iso_ldd97)
    k = -normal * z * f1 * f2 / (z**2 + _EPS)
    return jnp.pad(k, ((0, 0), (1, 0), (1, 1), (1, 1)))


def _bottom_tensor(rho, above, iso, vertical, grid, iso_ldd97):
    """K3_123 at interfaces 1:npz-1 uses the deeper cell's pressure class."""
    upper, lower = above[:, 1:], rho[:, 1:]
    wet_above, wet_below = iso["tmask"][:, :-1], iso["tmask"][:, 1:]

    def horizontal(di, dj, metric):
        def slopes(a, wet):
            left = (_cell(wet, -di, -dj) * _cell(wet)
                    * (_cell(a) - _cell(a, -di, -dj)) / _cell(metric))
            right = (_cell(wet) * _cell(wet, di, dj)
                     * (_cell(a, di, dj) - _cell(a)) / _cell(metric, di, dj))
            return left, right

        a, b = slopes(upper, wet_above)
        c, d = slopes(lower, wet_below)
        return 0.25 * _SCALE * (a + b + c + d)

    x = horizontal(1, 0, grid["c_dx"])
    y = horizontal(0, 1, grid["d_dy"])
    z = (iso["dzwr"][1:-1, None, None] * _cell(wet_above) * _cell(wet_below)
         * _SCALE * (_cell(upper) - _cell(lower)))
    # ZKP is one-based in the Fortran grid, unlike the zero-based K3.
    z, f1, f2 = _limit(x, y, z, -vertical["zkp"][:-2], iso["rrd1"], iso_ldd97,
                       vertical=True)
    scale = 1 / (z**2 + _EPS) * f1 * f2
    k = jnp.stack((-z * x * scale, -z * y * scale, (x**2 + y**2) * scale), axis=1)
    return jnp.pad(k, ((0, 0), (0, 0), (1, 1), (1, 1), (1, 1)))


def mixing_tensor(tb, sb, topo, vertical, grid, *, iso_ldd97=True, iso_bf=True, ahisop=1000.):
    """Build the isopycnal mixing tensor once per outer tracer step."""
    iso = isopyc_init(topo, vertical, grid, iso_bf=iso_bf, ahisop=ahisop)
    rho, above, below = _densities(tb, sb, iso, vertical)
    ni, nj = tb.shape[-2:]
    metrics = {k: grid[k][:, None, :ni, :nj] for k in ("b_dx", "b_dy", "c_dx", "d_dy")}
    args = (rho, above, below, iso, topo["kmt"], metrics, iso_ldd97)
    k2 = _lateral_tensor(*args, east=False)
    k1 = _lateral_tensor(*args, east=True)
    k3 = _bottom_tensor(rho, above, iso, vertical, metrics, iso_ldd97)
    return dict(**iso, k1=k1, k2=k2, k3=k3,
                gm_vertical=iso["ahisop"][:, None] * k3[:, 2, 1:])
