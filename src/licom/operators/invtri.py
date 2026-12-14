"""LICOM4 vertical implicit diffusion, following operators/invtri.F90.

WK, DCB and VIT have shape (..., z, i, j). KMT and boundary fluxes have
shape (..., i, j). ODZP and ODZT are vectors of length z. DCB[k] couples
levels k and k+1, so its last entry in each wet column is unused.

Apply to each local padded block. As in the Fortran loops, the two outer
rings and all levels below KMT retain their input WK. Pass trim=0 for
columns that have already been sliced to the solver domain.
"""

from jax import lax
import jax.numpy as jnp


def invtrit(wk, topbc, dcb, aidif, c2dtt, kmt, odzp, odzt, vit, *, trim=2):
    """Return the updated tracer field, with zero flux at the bottom."""
    return _solve(wk, topbc, None, dcb, aidif, c2dtt, kmt, odzp, odzt, vit, trim)


def invtriu(wk, topbc, bombc, dcb, aidif, c2dtc, kmt, odzp, odzt, vit, *, trim=2):
    """Return the updated velocity field, subtracting BOMBC at KMT."""
    return _solve(wk, topbc, bombc, dcb, aidif, c2dtc, kmt, odzp, odzt, vit, trim)


def _solve(wk, topbc, bombc, dcb, aidif, dt, kmt, odzp, odzt, vit, trim):
    wk = jnp.moveaxis(jnp.asarray(wk), -3, 0)
    if not jnp.issubdtype(wk.dtype, jnp.floating):
        raise TypeError("WK must be a floating point field")
    nz, ni, nj = wk.shape[0], *wk.shape[-2:]
    dcb, vit = (jnp.moveaxis(jnp.asarray(x, wk.dtype), -3, 0) for x in (dcb, vit))
    topbc, odzp, odzt, dt, aidif = (
        jnp.asarray(x, wk.dtype) for x in (topbc, odzp, odzt, dt, aidif)
    )
    kmt = jnp.asarray(kmt)
    if dcb.shape != wk.shape or vit.shape != wk.shape:
        raise ValueError("DCB and VIT must match WK")
    if odzp.shape != (nz,) or odzt.shape != (nz,):
        raise ValueError("ODZP and ODZT must have one entry per level")
    if kmt.shape != wk.shape[1:] or topbc.shape != kmt.shape:
        raise ValueError("KMT and TOPBC must match the horizontal columns")
    if bombc is not None:
        bombc = jnp.asarray(bombc, wk.dtype)
        if bombc.shape != kmt.shape:
            raise ValueError("BOMBC must match KMT")

    i, j = jnp.arange(ni)[:, None], jnp.arange(nj)
    active = (i >= trim) & (i < ni - trim) & (j >= trim) & (j < nj - trim)
    kmt = jnp.where(active, kmt, 0)
    levels = jnp.arange(1, nz + 1)

    def eliminate(carry, row):
        e, f, lower = carry
        k, rhs, zp, zt = row
        wet = k <= kmt
        bottom = k == kmt
        # Carry DCB(k-1)*ODZT(k) to the row above for its C coefficient.
        # K is one-based. At the surface there is no interface above.
        diffusivity = dcb[jnp.maximum(k - 2, 0)]
        upper = jnp.where(wet & (k > 1), diffusivity, 0) * zt
        a = jnp.where(k == 1, 1, upper) * zp * dt * aidif
        c = jnp.where(bottom, 1, lower) * zp * dt * aidif
        # The bottom assignment overrides the surface diagonal for KMT=1.
        b = jnp.where(bottom, 1 + a, jnp.where(k == 1, 1 + c, 1 + a + c))
        d = jnp.where(wet, rhs, 0)
        if bombc is not None:
            d = d - jnp.where(bottom, bombc, 0) * zp * dt * aidif
        g = 1 / (b - c * e)
        e = jnp.where(wet, a * g, 0)
        f = jnp.where(wet, (d + c * f) * g, 0)
        return (e, f, upper), (e, f)

    def substitute(previous, row):
        k, e, f, mask, original = row
        wet = k <= kmt
        value = (e * previous + f) * jnp.where(wet, mask, 0)
        return value, jnp.where(wet, value, original)

    zero = jnp.zeros_like(topbc)
    _, (e, f) = lax.scan(
        eliminate, (zero, zero, zero), (levels, wk, odzp, odzt), reverse=True
    )
    surface = jnp.where(kmt > 0, topbc, 0)
    _, result = lax.scan(substitute, surface, (levels, e, f, vit, wk))
    return jnp.moveaxis(result, 0, -3)
