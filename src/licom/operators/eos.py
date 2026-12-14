"""LICOM4 polynomial equation of state and McDougall thermal coefficients."""

import jax.numpy as jnp


OD0 = 1.0 / 1026.0  # constants_ocn.F90


def _terms(tq, sq, c):
    c = jnp.asarray(c)
    if c.ndim == 2 and c.shape[-1] == 9:
        c = c[:, :, None, None].swapaxes(0, 1)
    elif c.shape != (9,):
        raise ValueError("EOS coefficients must be a row of 9 or a (z, 9) table")
    c1, c2, c3, c4, c5, c6, c7, c8, c9 = c
    temp = (c1 + (c4 + c7 * sq) * sq + (c3 + c8 * sq + c6 * tq) * tq) * tq
    salt = (c2 + (c5 + c9 * sq) * sq) * sq
    return temp, salt


def dens(tq, sq, c):
    """Return the density anomaly from otherop.F90 for T-TO and S-SO.

    Use a single coefficient row (9,) for one reference depth or a (z, 9)
    table with (..., z, i, j) fields. Salinity uses LICOM model units.
    """
    temp, salt = _terms(tq, sq, c)
    return temp + salt


def pdensity(tq, sq, c, po, vit):
    """In situ density including READYT's level-dependent normalization."""
    temp, salt = _terms(tq, sq, c)
    # Keep the order of addition in readyt.F90 before subtracting PO again.
    return jnp.where(vit > 0, 1000.0 + po[..., None, None] + temp + salt, 0)


def _thermal_powers(x, fourth=False):
    """Compensate rounding of intermediate products for x³ and x⁴.

    The FP64 reference evaluates these integer powers with ifort's
    __powr8i4.  A one-ulp change can be amplified by the Canuto cubic.
    Dekker's split gives the low part of each product in working precision.
    """
    if getattr(x, "dtype", None) != jnp.float64:
        return (x**3, x**4) if fourth else x**3

    def rounded(y):
        # A sign-bit operation keeps XLA from contracting the product into
        # the subtraction that recovers its rounding error.
        return jnp.copysign(y, y)

    def split(y):
        a = rounded(134217729.0 * y)  # 2**27 + 1 for a 53-bit significand
        hi = a - (a - y)
        return hi, y - hi

    xh, xl = split(x)
    xx = rounded(x * x)
    xxe = ((xh * xh - xx) + (2 * xh) * xl) + xl * xl
    yh, yl = split(xx)
    xxx = rounded(xx * x)
    xxxe = (((yh * xh - xxx) + yh * xl) + yl * xh) + yl * xl
    cube = xxx + (xxxe + xxe * x)
    if not fourth:
        return cube
    xxxx = rounded(xx * xx)
    xxxxe = ((yh * yh - xxxx) + (2 * yh) * yl) + yl * yl
    return cube, xxxx + (xxxxe + (2 * xx) * xxe)


def thermal(t, s, pp, vit):
    """Return alpha and beta at current T,S with LICOM negative pressure PP."""
    p = -pp / OD0 / 10000.0 * vit
    t3, t4 = _thermal_powers(t, fourth=True)
    p3 = _thermal_powers(p)
    salt = s * 1000.0
    beta = (
        0.785567e-3 - 0.301985e-5 * t + 0.555579e-7 * t**2 - 0.415613e-9 * t3
        + salt * (-0.356603e-6 + 0.788212e-8 * t + 0.408195e-10 * p - 0.602281e-15 * p**2)
        + salt**2 * 0.515032e-8
        + p * (-0.121555e-7 + 0.192867e-9 * t - 0.2131127e-11 * t**2)
        + p**2 * (0.176621e-12 - 0.175379e-14 * t)
        + p3 * 0.12155e-17
    ) * vit
    alpha = (
        0.665157e-1 + 0.170907e-1 * t - 0.203814e-3 * t**2
        + 0.298357e-5 * t3 - 0.255019e-7 * t4
        + salt * (0.378110e-2 - 0.846960e-4 * t - 0.164759e-6 * p - 0.251520e-11 * p**2)
        - salt**2 * 0.678662e-5
        + p * (0.380374e-4 - 0.933746e-6 * t + 0.791325e-8 * t**2)
        + 0.512857e-12 * p**2 * t**2 - 0.302285e-13 * p3
    ) * beta * vit
    return alpha, beta
