"""LICOM4 GM bolus velocities and isopycnal tracer fluxes on a padded tile."""

import jax
import jax.numpy as jnp

from licom.kernel import Communication


def _interior(x, width):
    core = x[..., width:-width, width:-width]
    return jnp.pad(core, ((0, 0), (0, 0), (width, width), (width, width)))


def _metric(grid, name, field):
    return grid[name][:, None, :field.shape[-2], :field.shape[-1]]


def _gm_diffusivity(iso, amld, rict, topo, zkp, *, bf_scale=2000., constant=500.):
    """Choose the first interface below the mixed layer, or level 14 if absent."""
    depth = jnp.abs(zkp[1:-1])[None, :, None, None]
    mixed = amld[:, None]
    below = depth > mixed
    index = jnp.where(below.any(axis=1), below.argmax(axis=1), min(13, rict.shape[1]-1))
    reference = jnp.take_along_axis(rict, index[:, None], axis=1)
    fraction = jnp.clip(rict / jnp.maximum(reference, 1.e-4), 0.25, 1.)
    factor = jnp.where(topo["vit"][:, 1:] > 0.5, jnp.where(depth < mixed, 1., fraction), 0.)
    factor = jnp.where(topo["kmt"][:, None] < 6, 1., factor)
    # ISOADV leaves the last diffusivity at its value from isopyc_init.
    diffusivity = jnp.concatenate(
        (factor * iso["tmask"][:, 1:] * bf_scale, iso["athkdf"][:, -1:]), axis=1
    )
    return jnp.where(iso["iso_bf"], diffusivity, constant), jnp.pad(
        factor, ((0, 0), (0, 1), (0, 0), (0, 0))
    )


def _bolus(slope, dzr, coeff, mask, kmt, sine, axis):
    """Evaluate the surface, interior and common bottom of each adjacent pair."""
    wet = mask * jnp.roll(mask, -1, axis)
    bottom = jnp.minimum(kmt, jnp.roll(kmt, -1, axis))
    at_bottom = jnp.arange(1, mask.shape[1]+1)[:, None, None] == bottom[:, None]
    neighbor = jnp.roll(coeff, -1, axis)
    pair = coeff + neighbor
    average = 0.25 * (pair[:, :-1] + coeff[:, 1:] + neighbor[:, 1:])
    average = jnp.concatenate((0.5 * pair[:, :1], average), axis=1)
    # A one-level column has no k-1 entry. Retain its surface value there.
    above = jnp.concatenate((pair[:, :1], pair[:, :-1]), axis=1)
    face = wet * jnp.where(at_bottom, 0.5 * above, average)
    scale = -0.5 * dzr[:, None, None]
    interior = (
        scale[1:-1] * face[:, 1:-1] * wet[:, 1:-1] * (slope[:, 1:-2] - slope[:, 3:])
        + wet[:, 1:-1] * slope[:, 2:-1] * scale[1:-1] * (face[:, :-2] - face[:, 2:])
    )
    top = -scale[0] * face[:, :1] * wet[:, :1] * (slope[:, 1:2] + slope[:, 2:3])
    value = jnp.concatenate((top, interior, jnp.zeros_like(top)), axis=1)
    base = scale * face * wet * (slope[:, :-1] + slope[:, 1:])
    return _interior(jnp.where(at_bottom, base, value) * jnp.roll(sine, -1, axis), 1)


def isoadv(iso, amld, rict, topo, vertical, grid, *, sync=None, bf_scale=2000., constant=500.):
    """Return updated coefficients and velocities, keeping k=0 in adv_vbtiso."""
    sync = Communication.boundary_communication if sync is None else sync
    mask, kmt = iso["tmask"], topo["kmt"]
    if mask.shape[1] < 2:
        raise ValueError("ISOADV requires at least two vertical levels")
    coeff, param = _gm_diffusivity(iso, amld, rict, topo, vertical["zkp"],
                                   bf_scale=bf_scale, constant=constant)
    args = (iso["dzr"], coeff, mask, kmt)
    u = _bolus(iso["k1"], *args, _metric(grid, "c_sina", mask), -2)
    v = _bolus(iso["k2"], *args, _metric(grid, "d_sina", mask), -1)
    # The saved horizontal velocities are unsynchronized. Only the continuity
    # equation uses the averages on shared faces, stored at the higher index.
    x, y = sync(jnp.roll(u, 1, -2), jnp.roll(v, 1, -1))
    x = x * _metric(grid, "c_dy", mask)
    y = y * _metric(grid, "d_dx", mask)
    div = jnp.roll(x, -1, -2) - x + jnp.roll(y, -1, -1) - y
    transport = vertical["dzp"][:, None, None] * div * _metric(grid, "rda", mask)

    def integrate(prev, inputs):
        delta, wet = inputs
        current = (delta + prev) * wet
        return current, current

    start = jnp.zeros_like(mask[:, 0])
    inputs = (transport[:, :-1].swapaxes(0, 1), mask[:, :-1].swapaxes(0, 1))
    _, inside = jax.lax.scan(integrate, start, inputs)
    w = jnp.concatenate((start[:, None], inside.swapaxes(0, 1), start[:, None]), axis=1)
    w = jnp.where(jnp.arange(w.shape[1])[:, None, None] == kmt[:, None], 0., w)
    return dict(iso, athkdf=coeff, athkdf_param=param, adv_vetiso=u, adv_vntiso=v,
                adv_vbtiso=_interior(w, 2))


def _face_vertical_gradient(a, neighbor, kmt, iso, axis):
    """Vertical tracer gradient with a bottom extrapolation at the shallower cell."""
    dzr = iso["dzr"][:, None, None]
    dzw = iso["dzw"][:, None, None]
    dzwr = iso["dzwr"][:, None, None]
    above = jnp.concatenate((a[:, :1], a[:, :-1]), axis=1)
    neighbor_above = jnp.roll(above, -1, axis)
    gradient = 0.25 * dzr[:-1] * (
        neighbor_above[:, :-1] - neighbor[:, 1:] + above[:, :-1] - a[:, 1:]
    )
    gradient = jnp.pad(gradient, ((0, 0), (0, 1), (0, 0), (0, 0)))
    lower = 0.5 * (a + neighbor)
    upper = 0.5 * (above + neighbor_above)
    extrap = dzwr[:-1] * (lower * (dzw[:-1] + dzw[1:]) - upper * dzw[1:])
    bottom = jnp.minimum(kmt, jnp.roll(kmt, -1, axis))
    where = jnp.arange(1, a.shape[1]+1)[:, None, None] == bottom[:, None]
    return jnp.where(where, dzr * (0.5 * (upper + lower) - extrap), gradient)


def _horizontal_flux(a, vit, kmt, iso, grid, axis):
    along_i = axis == -2
    neighbor = jnp.roll(a, -1, axis)
    vertical = _face_vertical_gradient(a, neighbor, kmt, iso, axis)
    slope = iso["k1" if along_i else "k2"][:, 1:]
    velocity = iso["adv_vetiso" if along_i else "adv_vntiso"]
    length = _metric(grid, "c_dy" if along_i else "d_dx", a)
    distance = _metric(grid, "c_dx" if along_i else "d_dy", a)
    sine = _metric(grid, "c_sina" if along_i else "d_sina", a)
    # ISOFLUX uses d_dx(i,j), d_dy(i,j) for the northward diffusion
    # and c_dy(i+1,j), c_dx(i+1,j) for the eastward diffusion.
    width = jnp.roll(length, -1, axis) if along_i else length
    spacing = jnp.roll(distance, -1, axis) if along_i else distance
    diffusivity = iso["ahisop"][:, None]
    diffusive = width * (
        diffusivity * (neighbor - a) / spacing + diffusivity * slope * vertical
    ) * vit * jnp.roll(vit, -1, axis)
    diffusive = jnp.roll(_interior(diffusive, 1), 1, axis)
    advective = jnp.roll(velocity, 1, axis) * (jnp.roll(a, 1, axis) + a) * length
    return _interior((advective - diffusive) * sine, 1)


def _vertical_flux(a, vit, iso, grid):
    def gradient(axis, metric):
        distance = _metric(grid, metric, a)
        minus = jnp.roll(vit, 1, axis) * (a - jnp.roll(a, 1, axis)) / distance
        plus = (jnp.roll(vit, -1, axis) * (jnp.roll(a, -1, axis) - a)
                / jnp.roll(distance, -1, axis))
        return minus[:, 1:] + minus[:, :-1] + plus[:, 1:] + plus[:, :-1]

    k3 = iso["k3"][:, :, 1:-1]
    cross = iso["ahisop"][:, None] * 0.25 * vit[:, 1:] * (
        k3[:, 0] * gradient(-2, "c_dx") + k3[:, 1] * gradient(-1, "d_dy")
    )
    # Line work_3(k-1) = -work_3(k) + ... uses the next interface,
    # with zero diffusion on the bottom face.
    shifted = jnp.concatenate((cross[:, 1:], jnp.zeros_like(cross[:, :1])), axis=1)
    flux = -shifted + iso["adv_vbtiso"][:, 1:-1] * (a[:, 1:] + a[:, :-1])
    return jnp.pad(flux, ((0, 0), (1, 1), (0, 0), (0, 0)))


def isoflux(iso, t, s, tf, n, topo, vertical, grid, *, sync=None):
    """Add ISOFLUX to an existing tendency. Tracer numbers are one-based."""
    sync = Communication.boundary_communication if sync is None else sync
    a = jnp.where(n == 1, t, s)
    args = (a, topo["vit"], topo["kmt"], iso, grid)
    x, y = sync(_horizontal_flux(*args, -2), _horizontal_flux(*args, -1))
    z = _vertical_flux(a, topo["vit"], iso, grid)
    area = _metric(grid, "rda", a)
    ax = -0.5 * (jnp.roll(x, -1, -2) - x) * area
    ay = -0.5 * (jnp.roll(y, -1, -1) - y) * area
    az = -0.5 * iso["dzr"][:, None, None] * (z[:, :-1] - z[:, 1:])
    return tf + _interior(ax, 2) + _interior(ay, 2) + _interior(az, 2)
