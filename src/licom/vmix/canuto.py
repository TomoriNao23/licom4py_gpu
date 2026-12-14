"""Canuto 2010 closure used by LICOM4 vmix/vmix_base.F90.

The active solver is shengjin_calc. The source evaluates the cubic for
both Ri and Ri=1e10 at every wet interface, with no tabulated functions.
"""

import math

import jax.numpy as jnp

from licom.constants import EARTH_OMEGA


_PI1 = 1.0 / (math.sqrt(27.0 / 5.0 * 1.66**3) * (1.0 + 1.0 / 0.72))
_TINY = 1.0e-15
_TO_RAD = math.pi / 180.0
_F30 = 2.0 * EARTH_OMEGA * math.sin(30.0 * _TO_RAD)


def _nonzero(x):
    """Keep inactive alternatives of a vectorized branch finite."""
    return jnp.where(x != 0, x, 1)


def _positive(x):
    return jnp.where(x > 0, x, jnp.finfo(x.dtype).max)


def _rounded_product(x):
    """Keep the product's floating-point representation before addition.

    Copying its own sign is an identity, but the sign-bit operation keeps
    XLA CPU from contracting this multiply with the next addition. A plain
    optimization_barrier does not prevent LLVM from forming that FMA.
    """
    return jnp.copysign(x, x)


def shengjin_calc(a, b, c, d):
    """Return the root selected by LICOM4, including degenerate equations."""
    tol = 1e-6
    linear = -d / _nonzero(c)
    linear = jnp.where(linear < 0, 1, linear)

    det = c**2 - 4.0 * b * d
    sqrt_det = jnp.sqrt(jnp.maximum(det, 0))
    plus = (-c + sqrt_det) / (2.0 * _nonzero(b))
    minus = (-c - sqrt_det) / (2.0 * _nonzero(b))
    quadratic = jnp.where((det < 0) | ((plus < 0) & (minus < 0)), 1,
                          jnp.minimum(_positive(plus), _positive(minus)))

    aa = b**2 - 3.0 * a * c
    bb = b * c - 9.0 * a * d
    cc = c**2 - 3.0 * b * d
    triple = -c / _nonzero(b)
    triple = jnp.where(triple < 0, 1, triple)
    delta = bb**2 - 4.0 * aa * cc
    root = jnp.sqrt(jnp.maximum(delta, 0))
    y1 = aa * b + 3.0 * a * (-bb + root) / 2.0
    y2 = aa * b + 3.0 * a * (-bb - root) / 2.0

    def cube_root(y):
        return jnp.copysign(jnp.abs(y)**(1.0 / 3.0), y)

    one = (-b - cube_root(y1) - cube_root(y2)) / (3.0 * _nonzero(a))
    one = jnp.where(one < 0, 1, one)

    # Three real roots. The original MINVAL excludes zero and the final
    # clamp [1,2000] applies to this branch only.
    safe_aa = jnp.where(aa > 0, aa, 1)
    t = (2.0 * aa * b - 3.0 * a * bb) / (2.0 * safe_aa**1.5)
    theta = jnp.arccos(jnp.clip(t, -1, 1)) / 3.0
    cos = jnp.cos(theta)
    sin = math.sqrt(3.0) * jnp.sin(theta)
    sqrt_aa = jnp.sqrt(safe_aa)
    x1 = (-b - 2.0 * sqrt_aa * cos) / 3.0 / _nonzero(a)
    x2 = (-b + sqrt_aa * (cos + sin)) / 3.0 / _nonzero(a)
    x3 = (-b + sqrt_aa * (cos - sin)) / 3.0 / _nonzero(a)
    three = jnp.minimum(_positive(x1), jnp.minimum(_positive(x2), _positive(x3)))
    three = jnp.where((aa > 0) & (jnp.abs(t) <= 1), jnp.clip(three, 1, 2000), 2000)
    cubic = jnp.where((jnp.abs(aa) <= tol) & (jnp.abs(bb) <= tol),
                      triple, jnp.where(delta > 0, one, three))
    return jnp.where(jnp.abs(a) <= tol, jnp.where(jnp.abs(b) <= tol, linear, quadratic), cubic)


def _prepare_pi(ri, rr):
    # PI(3) and PI(5) are both 0.72 on every branch.
    stable = ri > 1e-10
    positive = rr > 1e-10
    r = jnp.where(stable, ri, 0)
    s = jnp.where(positive, rr, 0)
    base = _PI1 / (1.0 + r)
    p1 = jnp.where(positive, _PI1 / (1.0 + r * s / (10.0 + s)), base)
    p2 = jnp.where(positive, (1.0 / 3.0) / (1.0 + r) *
                   (1.0 + 2.0 * r * s / (1.0 + s * s)), 1.0 / 3.0)
    p4 = jnp.where(positive, _PI1 / (1.0 + r / (1.0 + 10.0 * s)), base)
    return p1, p2, 0.72, p4


def _time_scale(ri, rr, p1, p2, p3, p4):
    """Form A1...A6 and solve for Gm, as in dyn_time_scale_calc."""
    a1 = p1 * p4 * (p4 - p1 * rr) * (
        p2 * (15.0 * p3 + 7.0) * (rr**2 + 1.0)
        + (14.0 * (p2 - p3) - 15.0 * p3**2) * rr
    ) / (150.0 * (1.0 - rr)**3)
    a2 = p1 * p4 * (
        p2 * (210.0 * p1 - 150.0 * p3 + 7.0) * (rr**2 + 1.0)
        + (14.0 * (p2 - p3) * (1.0 + 15.0 * p1 + 15.0 * p4) + 150.0 * p3**2) * rr
        + 210.0 * p2 * (p4 - p1)
    ) / (9000.0 * (1.0 - rr)**2)
    # TEMP5 and TEMP6 almost cancel at small Rrho. A single ulp here can
    # be magnified by Ri**2 in the quadratic coefficient. Preserve the
    # Fortran temporary assignments on this sensitive path.
    temp2 = _rounded_product(5.0 * p2 * p4 * (30.0 * p3 + 17.0))
    temp3 = _rounded_product(p1 * (15.0 * p3 + 7.0))
    temp4 = _rounded_product(rr**2) + 1.0
    temp5 = _rounded_product(p1 * (temp2 + temp3) * temp4)
    temp6 = _rounded_product(-(15.0 * p3 + 7.0) * (
        _rounded_product(p1**2) - _rounded_product(p4**2)))
    temp7 = 10.0 * p1 * p3 * p4 * (15.0 * p3 + 17.0)
    temp8 = 15.0 * p2 * (p1**2 + p4**2)
    temp9 = 14.0 * p1 * p4 * (1.0 - 10.0 * p2)
    temp10 = -(temp7 + temp8 + temp9) * rr
    a3 = (temp5 + temp6 + temp10) / (150.0 * (1.0 - rr)**2)
    a4 = (
        (150.0 * (p1 * p3 + p2 * p4) - 7.0 * p1 * (1.0 + 30.0 * p1)) * rr
        - 150.0 * (p1 * p2 + p3 * p4) + 7.0 * p4 * (1.0 + 30.0 * p4)
    ) / (9000.0 * (1.0 - rr))
    a5 = (
        (-30.0 * (p1 * p3 + p2 * p4) - 17.0 * p1) * rr
        + 30.0 * (p1 * p2 + p3 * p4) + 17.0 * p4
    ) / (30.0 * (1.0 - rr))
    return shengjin_calc(a1 * ri**3 + a2 * ri**2, a3 * ri**2 + a4 * ri,
                         a5 * ri - 1.0 / 60.0, 1.0)


def _structure(ri, rr):
    """Return Gm, flux Richardson number and momentum/heat/salt functions."""
    p1, p2, p3, p4 = _prepare_pi(ri, rr)
    gm = _time_scale(ri, rr, p1, p2, p3, p4)
    x = ri * gm * (1.0 - rr)**(-1)
    p = p4 * p3 - p4 * p2 * (1.0 + rr)
    q = p1 * p2 * (1.0 + rr) - p1 * p3 * rr
    rnew = (p4 / p1) * (1.0 + q * x) / (1.0 + p * x)
    # Only 1/r is used; for zero Rrho the source obtains 1/Inf = 0.
    r = (p4 / p1) / _nonzero(rr) * (1.0 + q * x) / (1.0 + p * x)
    inv_r = jnp.where(rr == 0, 0, 1.0 / r)
    ah = p4 / (1.0 + p * x + p4 * p2 * x * (1.0 - inv_r))
    a_salt = ah / rnew
    am1 = 4.0 / 5.0 - (p4 - p1 + (p1 - 1.0 / 150.0) * (1.0 - inv_r)) * x * ah
    am2 = 10.0 + (p4 - p1 * rr) * x + 1.0 / 50.0 * gm
    lx = (1.0 - inv_r) * x * ah
    ratio = (2.0 / 3.0) / (1.0 + (2.0 / 15.0) * lx + 0.1 * (am1 / am2) * gm)
    sm, sh, ss = ratio * am1 / am2, ratio * ah, ratio * a_salt
    rf = ri * sh / sm * (1.0 - rr / rnew)
    return gm, rf, sm, sh, ss


def canuto_2010(ri, rr, s2, n2, level, depth, mld, mld_level, latitude, dz):
    """Compute interface diffusivities for the mixed layer and thermocline.

    Level numbers start at one. Both depths are in metres, latitude is in
    radians. Input arrays may cover all interfaces or a single horizontal slab.
    """
    ri = jnp.clip(ri, -1e10, 1e10)
    rr = jnp.where(jnp.abs(rr - 1) < 0.001, jnp.where(rr >= 1, 1.001, 0.999), rr)
    _, rf_inf, *_ = _structure(jnp.full_like(ri, 1e10), rr)
    gm, rf, sm, sh, ss = _structure(ri, rr)
    l0 = 0.17 * mld
    lb = 0.4 * jnp.abs(depth * l0) / _nonzero(l0 + 0.4 * jnp.abs(depth))
    length = lb * ((1.0 - rf / rf_inf)**4)**(1.0 / 3.0)
    tke = 21.6**2 * gm**(-1.5) * length**2 * s2**1.5

    # The Fortran caller converts radians to degrees on entry to Canuto.
    f_lat = jnp.abs(2.0 * EARTH_OMEGA * jnp.sin((latitude / _TO_RAD) * _TO_RAD) + _TINY)
    cond = jnp.maximum(jnp.sqrt(n2) / f_lat, 1.0)
    l_lat = f_lat * jnp.arccosh(cond) / (_F30 * math.acosh(5.24e-3 / _F30))

    def coefficient(structure, minimum):
        efficiency = 0.5 * ri * gm * structure
        value = jnp.where(level <= mld_level, efficiency * tke / (n2 + _TINY),
                          l_lat * 0.288e-4 * efficiency)
        value = jnp.clip(value, jnp.where(level < 4, 1e-3, minimum), 0.12)
        return jnp.where(n2 < _TINY, jnp.minimum(8e-3 * dz * dz, 8.0), value)

    return coefficient(sm, 1e-4), coefficient(sh, 1e-5), coefficient(ss, 1e-5)
