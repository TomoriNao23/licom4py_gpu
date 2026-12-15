"""Second-order divergence and vorticity viscosity on the LICOM staggered grid."""

from functools import partial

import jax.numpy as jnp


def bind_viscosity(dtc, rates):
    """Bind the physical step before JIT. A disabled run needs no extra grid fields."""
    div_r, vort_r = rates
    if not (div_r or vort_r):
        return None
    return partial(momentum_viscosity, dtc=float(dtc), div_r=div_r, vort_r=vort_r)


def _face_gradient(normal, transverse, edge, a_length, b_length, inv_area,
                   inv_spacing, mu, wet, *, x_face, sign):
    """Difference C or D stresses onto A. Offsets are normal and tangential."""
    def at(field, n=0, t=0):
        # Include the last shared face in the normal direction.
        normal_band = slice(3 + n, -2 + n)
        tangent_band = slice(3 + t, -3 + t)
        if x_face:
            return field[..., normal_band, tangent_band]
        return field[..., tangent_band, normal_band]

    across = at(normal) * at(a_length) - at(normal, -1) * at(a_length, -1)
    pair = at(transverse, -1) + at(transverse)
    along = 0.25 * (
        (pair + at(transverse, -1, 1) + at(transverse, 0, 1)) * at(b_length, 0, 1)
        - (pair + at(transverse, -1, -1) + at(transverse, 0, -1)) * at(b_length)
    )
    if wet is not None:
        # Near land use the supplied edge velocities instead of averaging
        # through dry A points. Only a fully wet 2 x 3 stencil is centered.
        opened = at(wet, -1) & at(wet)
        centered = (opened & at(wet, -1, 1) & at(wet, 0, 1)
                    & at(wet, -1, -1) & at(wet, 0, -1))
        coastal = 0.5 * (
            (at(edge, -1, 1) + at(edge, 0, 1)) * at(b_length, 0, 1)
            - (at(edge, -1) + at(edge)) * at(b_length)
        )
        along = jnp.where(centered, along, coastal)

    value = across + sign * along if x_face else along + sign * across
    stress = (at(mu, -1) + at(mu)) * (value * at(inv_area))
    if wet is not None:
        stress = jnp.where(opened, stress, 0)
    return 0.5 * inv_spacing[..., 3:-3, 3:-3] * jnp.diff(stress, axis=-2 if x_face else -1)


def momentum_viscosity(u, v, ut, vt, uc, ud, vd, vc, grid, *, kmt=None, dtc,
                       div_r=0., vort_r=0.):
    """Return local A-grid accelerations with a zero three-point halo.

    Velocities have shape [tile, (level), i, j] and use the order returned
    by barotropic_edge_velocities or vector_trans after the original u, v.
    A missing KMT means all cells are wet. The two dimensionless coefficients
    and dtc are static so disabled components are omitted from the JAX trace.
    """
    if not (div_r > 0 or vort_r > 0):
        return jnp.zeros_like(u), jnp.zeros_like(v)

    def metric(name):
        a = grid[name][:, :u.shape[-2], :u.shape[-1]]
        return a[:, None] if u.ndim == 4 else a

    wet = None
    if kmt is not None:
        kmt = kmt[:, :u.shape[-2], :u.shape[-1]]
        if u.ndim == 4:
            wet = kmt[:, None] >= jnp.arange(1, u.shape[1] + 1)[:, None, None]
        else:
            wet = kmt >= 1

    rdx, rdy = metric("rdx"), metric("rdy")

    def gradient(ax, bcx, bdy, ay, r, sign):
        mu = (r / dtc) / (rdx * rdy)
        dx = _face_gradient(ax, ay, bcx, metric("a_dy"), metric("b_dx"), metric("rdc"),
                            rdx, mu, wet, x_face=True, sign=sign)
        dy = _face_gradient(ay, ax, bdy, metric("a_dx"), metric("b_dy"), metric("rdd"),
                            rdy, mu, wet, x_face=False, sign=sign)
        return dx, dy

    if div_r > 0:
        fx, fy = gradient(ut, vc, uc, vt, div_r, 1)
    if vort_r > 0:
        dx, dy = gradient(v, ud, vd, u, vort_r, -1)
        # Rotate in the tangent plane and project onto the oblique axes.
        cosine = metric("a_cosa")[..., 3:-3, 3:-3]
        sine = metric("a_sina")[..., 3:-3, 3:-3]
        vx, vy = (cosine * dx - dy) / sine, (dx - cosine * dy) / sine
        if div_r > 0:
            fx, fy = fx + vx, fy + vy
        else:
            fx, fy = vx, vy
    pad = [(0, 0)] * (u.ndim - 2) + [(3, 3), (3, 3)]
    return jnp.pad(fx, pad), jnp.pad(fy, pad)
