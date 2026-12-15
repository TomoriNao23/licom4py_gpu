"""Prepare density, stability, buoyancy and pressure for a real-ocean step.

Updated: 2026-12-14. Match VINTEG's unroll factor for ordered moments.
"""

from typing import NamedTuple

from jax import Array, lax
import jax.numpy as jnp

from licom.constants import GRAVITY
from licom.operators.eos import OD0, dens, pdensity, thermal
from licom.operators.ocean_remap import vertical_sum_unroll, scalar_edges


class ReadyT(NamedTuple):
    """Fields written by LICOM4 READYT, including its DLU/DLV work arrays."""

    h0l: Array
    h0f: Array
    utl: Array
    vtl: Array
    pdensity: Array
    rict: Array
    ricdt: Array
    gg: Array
    dlu: Array
    dlv: Array
    buoytur: Array
    buoysol: Array
    pxb: Array
    pyb: Array
    wgp: Array
    whx: Array
    why: Array
    pax: Array
    pay: Array


def _pressure(rho, vit, dzp):
    """Hydrostatic integral with the ordered midpoint recurrence in READYT."""
    gg = -OD0 * GRAVITY * rho * vit
    gd = jnp.moveaxis(gg * dzp[:, None, None], -3, 0)
    wet = jnp.moveaxis(vit, -3, 0)
    surface = gg[..., 0, :, :] * 0.5 * dzp[0] * wet[0]

    def step(previous, row):
        above, here, mask = row
        pp = mask * (previous + 0.5 * (here + above))
        return pp, pp

    _, rest = lax.scan(step, surface, (gd[:-1], gd[1:], wet[1:]))
    return jnp.moveaxis(jnp.concatenate((surface[None], rest)), 0, -3)


def _wet_faces(pp, vit):
    """otherop%remap_scalar_1d along i, excluding dry neighbors."""
    left = vit[..., 2:-3, 3:-2]
    right = vit[..., 3:-2, 3:-2]
    total = left + right
    value = pp[..., 2:-3, 3:-2] * left + pp[..., 3:-2, 3:-2] * right
    wet = total > 0.5
    return jnp.where(wet, value / jnp.where(wet, total, 1), 0)


def _scalar_faces(eta, flags):
    """polynomial%scalar in i, using the even (x-direction) stencil codes."""
    a, b, c, d, e, f = (
        eta[..., n:eta.shape[-2] - 5 + n, 3:-2] for n in range(6)
    )
    code = flags[..., 3:-2, 3:-2]
    p, q, r = 37 / 60, -2 / 15, 1 / 60
    u, v = 7 / 12, -1 / 12
    return jnp.select(
        [code == x for x in (6, 4, 2, 16, 14, 12, 26, 24, 22)],
        [p * (c + d) + q * (b + e) + r * (a + f), u * (c + d) + v * (b + e),
         0.5 * (c + d), 2 * (p * d + q * e + r * f), 2 * (u * d + v * e), d,
         2 * (p * c + q * b + r * a), 2 * (u * c + v * b), c],
        default=0,
    )


def _gradient(xface, yface, rdx, rdy, mask):
    """Difference consecutive faces and retain only the interior A cells."""
    core = (..., slice(3, -3), slice(3, -3))
    dx = xface[..., 1:, :-1] - xface[..., :-1, :-1]
    dy = yface[..., :-1, 1:] - yface[..., :-1, :-1]
    pad = [(0, 0)] * (mask.ndim - 2) + [(3, 3), (3, 3)]
    return (jnp.pad(dx * rdx[core] * mask[core], pad),
            jnp.pad(dy * rdy[core] * mask[core], pad))


def _integrals(gx, gy, gg, vit, dzp, zkt, ohbt):
    """Combine the two VINTEG passes and both density moments in level order."""
    def accumulate(carry, row):
        pxb, pyb, avg, moment = carry
        x, y, g, mask, dz, z = row
        weight = dz * ohbt
        abcd = g * ohbt * dz
        return (pxb + weight * x * mask, pyb + weight * y * mask,
                avg + abcd, moment + abcd * z), None

    fields = tuple(jnp.moveaxis(a, -3, 0) for a in (gx, gy, gg, vit))
    init = (jnp.zeros_like(ohbt),) * 4
    result, _ = lax.scan(accumulate, init, (*fields, dzp, zkt),
                         unroll=vertical_sum_unroll(vit.shape))
    return result


def readyt(t, s, tb, sb, *, h0, h0f, utf, vtf, psa, swv, nswv, to, so, po, c,
           odzt, dzp, zkt, vit, ohbt, hbx, hby, rdx, rdy, boundary_x, boundary_y,
           cp_ocean=3989.24495292815, wet_boundaries=False):
    """Compute READYT for test_case <= 0 on a padded block with a 3-cell halo.

    T,S are the current tracer fields (AT). TB,SB are the lagged fields
    (ATB). Both salinities use (PSU - 35) / 1000. All volume fields are
    (..., z, i, j), surface fields (..., i, j), profiles (z,), C (z, 9).
    RICT and RICDT have z-1 interfaces. Surface pressure uses the level-one
    boundary codes from topo_init. The caller supplies exchanged halos.
    """
    nz = tb.shape[-3]
    if nz < 2 or min(tb.shape[-2:]) < 7:
        raise ValueError("READYT needs at least two levels and a three-cell halo")
    if any(field.shape != tb.shape for field in (t, s, sb, vit, boundary_x, boundary_y)):
        raise ValueError("tracer fields, VIT and boundary codes must have the same shape")
    if c.shape != (nz, 9) or any(a.shape != (nz,) for a in (to, so, po, odzt, dzp, zkt)):
        raise ValueError("expected C(z,9) and one-dimensional profiles of length z")

    to, so = to[:, None, None], so[:, None, None]
    rho = pdensity(tb - to, sb - so, c, po, vit)
    upper = (..., slice(None, -1), slice(None), slice(None))
    lower = (..., slice(1, None), slice(None), slice(None))
    # Evaluate both parcels at the lower reference level.
    rhoup = dens(tb[upper] - to[1:], sb[upper] - so[1:], c[1:])
    rholo = dens(tb[lower] - to[1:], sb[lower] - so[1:], c[1:])
    rict = vit[lower] * OD0 * GRAVITY * (rholo - rhoup) * odzt[1:, None, None]

    pp = _pressure(rho, vit, dzp)
    alpha, beta = thermal(t, s, pp, vit)
    surface = vit[..., 0, :, :]
    od0cp = 1.0 / (1026.0 * cp_ocean)
    buoytur = surface * nswv * alpha[..., 0, :, :] * od0cp * GRAVITY
    buoysol = surface * swv * alpha[..., 0, :, :] * od0cp * GRAVITY
    denom = (tb[upper] - tb[lower]) * alpha[lower]
    nonzero = denom != 0
    ratio = vit[lower] / jnp.where(nonzero, denom, 1) * 1000.0
    ricdt = jnp.where(nonzero, ratio * ((sb[upper] - sb[lower]) * beta[lower]), 0)

    gg = -OD0 * GRAVITY * (rho - po[:, None, None] - 1000.0) * vit
    xf = _wet_faces(pp, vit)
    yf = _wet_faces(pp.swapaxes(-1, -2), vit.swapaxes(-1, -2)).swapaxes(-1, -2)
    gx, gy = _gradient(xf, yf, rdx[..., None, :, :], rdy[..., None, :, :], vit)
    pxb, pyb, avg, moment = _integrals(gx, gy, gg, vit, dzp, zkt, ohbt)
    wgp = (avg + moment * ohbt) / GRAVITY
    slope = moment * ohbt * ohbt
    whx, why = hbx * slope * surface, hby * slope * surface
    # READYT overwrites the first two levels of the pressure gradient work
    # arrays after VINTEG. Keep those writes for the downstream state.
    dlu = jnp.concatenate((jnp.stack((avg, moment), axis=-3), gx[..., 2:, :, :]), axis=-3)
    dlv = jnp.concatenate((jnp.stack((wgp, slope), axis=-3), gy[..., 2:, :, :]), axis=-3)

    if wet_boundaries:
        xf, yf = (a[..., 3:-2, 3:-2] for a in
                  scalar_edges(psa, boundary_x, boundary_y, coastal=True))
    else:
        xf = _scalar_faces(psa, boundary_x[..., 0, :, :])
        # Wet y-face codes are one less than the corresponding x-face codes.
        ycode = boundary_y[..., 0, :, :].swapaxes(-1, -2)
        yf = _scalar_faces(psa.swapaxes(-1, -2), ycode + 1).swapaxes(-1, -2)
    dx, dy = _gradient(xf, yf, rdx, rdy, surface)
    return ReadyT(h0f, h0, utf, vtf, rho, rict, ricdt, gg, dlu, dlv, buoytur,
                  buoysol, pxb, pyb, wgp, whx, why, -OD0 * dx, -OD0 * dy)
