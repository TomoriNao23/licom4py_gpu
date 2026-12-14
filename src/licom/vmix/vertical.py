"""READYC vertical mixing on (..., z, i, j) fields."""

import math
from typing import NamedTuple

from jax import Array, lax
import jax.numpy as jnp

from licom.operators.eos import dens
from .canuto import canuto_2010, _rounded_product


class VerticalMixing(NamedTuple):
    akmt: Array
    akt_t: Array
    akt_s: Array
    amld: Array


def get_s2trit(u, v, rict, vit, odzt, a_cosa, a_sina):
    """Return vertical shear squared and the gradient Richardson number."""
    du = u[..., :-1, :, :] - u[..., 1:, :, :]
    dv = v[..., :-1, :, :] - v[..., 1:, :, :]
    cosine, sine = a_cosa[..., None, :, :], a_sina[..., None, :, :]
    wet = vit[..., 1:, :, :]
    inv_dz = odzt[1:, None, None]
    # Match the FP64 reference built with ifort -no-prec-div. A small change
    # in shear can be amplified when Ri enters the cubic in dyn_time_scale_calc.
    square = (_rounded_product(du**2) + _rounded_product(dv**2)
              - _rounded_product(2.0 * du * dv * cosine))
    inv_sine = 1.0 / sine
    s2 = square * inv_sine * inv_sine * inv_dz * inv_dz * wet
    return s2, wet * rict / (s2 + 1e-25)


def get_diffback(latitude, diff_back_coef_max=0.12, diff_back_eq=0.02, diff_back_coef=0.12):
    """Background diffusivity in cm²/s, with defaults from flag_nml.F90."""
    degrees = jnp.abs(latitude / (math.pi / 180.0))
    peak = diff_back_coef_max * jnp.exp(-(0.4 * (degrees - 28.9))**2)
    return diff_back_eq + peak + diff_back_coef * jnp.where(degrees <= 10, (degrees / 10)**2, 1)


def find_mix_layer_depth(rho, depths, kmt):
    """First 0.03 kg/m³ density crossing, or the last supplied wet depth."""
    surface = rho[..., 0, :, :]
    levels = jnp.arange(1, rho.shape[-3] + 1)[:, None, None]
    cross = ((levels <= kmt[..., None, :, :]) &
             (jnp.abs(rho - surface[..., None, :, :]) > 0.03))
    first = jnp.argmax(cross, axis=-3)
    found = jnp.any(cross, axis=-3)
    idx = jnp.where(found, first, jnp.maximum(kmt - 1, 0))

    def at(x, k):
        return jnp.take_along_axis(x, k[..., None, :, :], axis=-3)[..., 0, :, :]

    above = jnp.maximum(idx - 1, 0)
    den, den_prev = at(rho, idx), at(rho, above)
    z, z_prev = jnp.abs(at(depths, idx)), jnp.abs(at(depths, above))
    target = surface - jnp.copysign(0.03, surface - den)
    interp = z + (z_prev - z) * (target - den) / (den_prev - den + 1e-15)
    return jnp.where(found, interp, z), jnp.where(found, idx + 1, kmt)


def vertical_mixing(t, s, u, v, *, rict, ricdt, kmt, vit, zkp, dzp, odzt, to, so, c,
                    latitude, a_cosa, a_sina, ustar):
    """Evaluate the active READYC Canuto path on all local ocean columns.

    Latitude is in radians. RICT and RICDT from READYT have z-1 interfaces,
    ZKP has z+1 boundaries. KM, KT and KS have z entries (m²/s), padded
    with zeros from KMT onward. In the Fortran source the work arrays past
    the final wet interface retain values from previous columns. Only the
    first KMT-1 entries are defined by Canuto and used by implicit diffusion.
    """
    # The uvstar corrections are commented out in canuto_2010_interface.
    del ustar
    nz = t.shape[-3]
    if nz < 2 or zkp.shape != (nz + 1,) or dzp.shape != (nz,) or odzt.shape != (nz,):
        raise ValueError("expected at least two levels, ZKP(z+1), DZP(z), ODZT(z)")
    if rict.shape != t[..., 1:, :, :].shape or ricdt.shape != rict.shape:
        raise ValueError("RICT and RICDT must match the z-1 tracer interfaces")
    kmt = jnp.asarray(kmt, dtype=jnp.int32)
    s2, rit = get_s2trit(u, v, rict, vit, odzt, a_cosa, a_sina)
    diff_back = get_diffback(latitude)
    # update_vmix computes potential density using the surface reference.
    rho = dens(t - to[0], s - so[0], c[0]) + 1000.0
    wet = vit[..., 1:, :, :]
    z = -wet * zkp[1:-1, None, None]
    # LEV_IN is initialized to zero and filled only through NPZ-1. Thus the
    # no-crossing fallback in find_mix_layer_depth is normally zero.
    depths = jnp.concatenate((z, jnp.zeros_like(z[..., :1, :, :])), axis=-3)
    mld, mld_level = find_mix_layer_depth(rho, depths, kmt)
    ocean = vit[..., 0, :, :] > 0.5

    def step(_, row):
        k, dz, depth, mask, shear, ri, rr, stability = row
        valid = ocean & (k < kmt)
        n2 = jnp.maximum(mask * stability, 0)
        # With weak or negative stratification the end-of-loop override
        # replaces all three coefficients, irrespective of the cubic root.
        use_closure = valid & (n2 >= 1e-15)
        ri = jnp.where(use_closure, mask * ri, 0)
        rr = jnp.where(use_closure, mask * rr, 0)
        km, kh, ks = canuto_2010(ri, rr, mask * shear, n2, k, depth,
                                 mld, mld_level, latitude, dz)
        limit = 8.0e-5 * dz**2

        def finish(coefficient, background):
            return jnp.where(valid, jnp.minimum(coefficient + background * 1.0e-4, limit), 0)

        return None, (finish(km, diff_back * 10.0), finish(kh, diff_back), finish(ks, diff_back))

    slabs = tuple(jnp.moveaxis(x, -3, 0) for x in (z, wet, s2, rit, ricdt, rict))
    _, coefficients = lax.scan(step, None, (jnp.arange(1, nz), dzp[:-1], *slabs))

    def pad_last(a):
        return jnp.moveaxis(jnp.concatenate((a, jnp.zeros_like(a[:1]))), 0, -3)

    return VerticalMixing(*(pad_last(a) for a in coefficients), jnp.where(ocean, mld, 0))
