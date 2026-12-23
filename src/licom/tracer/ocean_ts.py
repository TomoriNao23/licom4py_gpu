"""LICOM4 two-stage upwind temperature and salinity step, NgInUse=3."""

import jax.numpy as jnp

from licom.kernel import Communication
from licom.momentum.readyc import upwell
from licom.operators.invtri import invtrit
from licom.operators.poly import Poly
from .ocean_convection import convection


__all__ = ["advection_tracer", "convection", "tracer_ts", "penetration", "vertical_diffusion"]

_OD0CP = 1.0 / (1026.0 * 3989.24495292815)


def _limit(x, a, b):
    return jnp.minimum(jnp.maximum(x, jnp.minimum(a, b)), jnp.maximum(a, b))


def _horizontal_flux(field, velocity, vit, *, coastal=False):
    """Face flux in i, including both one-sided coastal fallbacks."""
    east, west = Poly.vector_ew(field)
    left = field[..., 2:-3, 3:-2]
    right = field[..., 3:-2, 3:-2]
    u = velocity[..., 3:-2, 3:-2]
    if coastal:
        # A fifth-order donor stencil needs two wet neighbours on BOTH
        # sides of its centre. Check every intervening point, including
        # the outermost one behind a one-cell island.
        a, b, c, d, e, f = (vit[..., n:vit.shape[-2]-5+n, 3:-2] > 0 for n in range(6))
        connected = c & d
        full = b & connected & e & jnp.where(u < 0, f, a)
        high = jnp.where(u < 0, west[..., 3:-2, 3:-2], east[..., 2:-3, 3:-2])
        # With three wet cells, use the minmod slope in the upstream cell.
        # This preserves a locally linear profile in the grid coordinate.
        # A two-cell opening or an extremum has zero reconstructed slope.
        donor = jnp.where(u < 0, right, left)
        next_cell = jnp.where(u < 0, left, right)
        behind = jnp.where(u < 0, field[..., 4:-1, 3:-2], field[..., 1:-4, 3:-2])
        back = jnp.where(jnp.where(u < 0, e, b), donor - behind, 0.)
        forward = next_cell - donor
        slope = jnp.where(back * forward > 0,
                          jnp.sign(forward) * jnp.minimum(abs(back), abs(forward)), 0.)
        face = _limit(jnp.where(full, high, donor + .5 * slope), left, right)
        return jnp.pad(jnp.where(connected, u * face, 0), ((0, 0), (0, 0), (3, 2), (3, 2)))
    near_west = (vit[..., 2:-3, 3:-2] > 0.5) & (vit[..., 1:-4, 3:-2] < 0.5)
    near_east = (vit[..., 3:-2, 3:-2] > 0.5) & (vit[..., 4:-1, 3:-2] < 0.5)
    face = jnp.where(u < 0, west[..., 3:-2, 3:-2], east[..., 2:-3, 3:-2])
    face = jnp.where(near_west | near_east, jnp.where(u < 0, right, left), face)
    return jnp.pad(u * _limit(face, left, right), ((0, 0), (0, 0), (3, 2), (3, 2)))


def _vertical_flux(field, ws, vit=None):
    z = field[..., 3:-2, 3:-2]
    w = ws[:, 1:-1, 3:-2, 3:-2]
    face = jnp.where(w <= 0, z[:, :-1], z[:, 1:])
    if vit is not None:
        wet = vit[..., 3:-2, 3:-2] > 0
        opened = wet[:, :-1] & wet[:, 1:]
    nz = z.shape[1]
    if nz >= 6:
        a, b, c, d, e, f = (z[:, n:nz - 5 + n] for n in range(6))
        k1, k2, k3, k4, k5 = 3/128, -5/32, 45/64, 15/32, -5/128
        down = k1*a + k2*b + k3*c + k4*d + k5*e
        up = k5*b + k4*c + k3*d + k2*e + k1*f
        # The upward-flow limiter in advection_tracer.F90 uses k,k+1.
        if vit is None:
            interior = jnp.where(w[:, 2:-2] <= 0, _limit(down, c, d), _limit(up, d, e))
        else:
            # Contiguous wet columns. Both directions cross the c/d face.
            downward = w[:, 2:-2] <= 0
            full = jnp.where(downward, wet[:, 4:-1], wet[:, 5:])
            high = _limit(jnp.where(downward, down, up), c, d)
            interior = jnp.where(full, high, face[:, 2:-2])
        face = jnp.concatenate((face[:, :2], interior, face[:, -2:]), axis=1)
    flux = w * face if vit is None else jnp.where(opened, w * face, 0)
    return jnp.pad(flux, ((0, 0), (1, 1), (3, 2), (3, 2)))


def advection_tracer(field, uu, vv, ws, topo, vertical, grid, *, sync=None):
    """Limit reconstructed tracer fluxes, synchronize shared faces, then difference."""
    sync = Communication.boundary_communication if sync is None else sync
    ni, nj = field.shape[-2:]
    vit = topo["vit"]
    u = uu * grid["c_dy"][:, None, :ni, :nj]
    v = vv * grid["d_dx"][:, None, :ni, :nj]
    coastal = 'open_x' in topo
    fx = _horizontal_flux(field, u, vit, coastal=coastal)
    fy = _horizontal_flux(*(x.swapaxes(-1, -2) for x in (field, v, vit)),
                          coastal=coastal).swapaxes(-1, -2)
    fz = _vertical_flux(field, ws, vit if coastal else None)
    fx, fy = sync(fx, fy)
    core = (..., slice(2, -2), slice(2, -2))
    horizontal = (fx[core] - fx[..., 3:-1, 2:-2] + fy[core] - fy[..., 2:-2, 3:-1])
    vertical_flux = fz[:, 1:, 2:-2, 2:-2] - fz[:, :-1, 2:-2, 2:-2]
    adv = (horizontal * grid["rda"][:, None, 2:-2, 2:-2]
           + vertical_flux * vertical["odzp"][:, None, None])
    return jnp.pad(adv, ((0, 0), (0, 0), (2, 2), (2, 2))) * vit


def _divergence(flux):
    return jnp.concatenate((-flux[:, :1], flux[:, :-1] - flux[:, 1:], flux[:, -1:]), axis=1)


def penetration(swv, vit, vertical):
    """Two exponential bands from tracer_init and the active 1-D penetration branch."""
    z = vertical["zkp"][1:-1]
    pen = (0.58 * jnp.exp(jnp.maximum(z * (1.0 / 0.35), -70))
           + (1.0 - 0.58) * jnp.exp(jnp.maximum(z * (1.0 / 23.0), -70))) * _OD0CP
    flux = swv[:, None] * pen[:, None, None] * vit[:, 1:]
    return _divergence(flux) * vertical["odzp"][:, None, None]


def vertical_diffusion(field, wkc, vit, vertical):
    """Explicit half of the vertical diffusion operator."""
    flux = (wkc[:, :-1] * (field[:, :-1] - field[:, 1:])
            * vertical["odzt"][1:, None, None] * vit[:, 1:])
    return vertical["odzp"][:, None, None] * _divergence(flux) * 0.5


def tracer_ts(t, s, tb, sb, uu_tracer, vv_tracer, h0_tracer, akt_t, akt_s, forcing,
              topo, vertical, grid, *, dts, gamma, ext_scalar, sync=None, ist=0, ws=None,
              gm_vertical=None, isoflux=None, historical=False):
    """Return the fields after tracer_TS, before the separate convection call.

    Inputs have shape (tile,z,i,j) or (tile,i,j). TB and SB exclude the
    unused Fortran level zero. Gamma is the restoring rate in s⁻¹, already
    converted from the namelist's days. The two optional GM inputs are
    AHISOP*K3(:,:,:,3) and isoflux(t,s,tendency,n) with n=1,2.
    """
    if (gm_vertical is None) != (isoflux is None):
        raise ValueError("GM requires both its vertical coefficient and the isoflux operator")
    if t.shape[1] < 2:
        raise ValueError("tracer_TS requires at least two levels")
    vit, kmt = topo["vit"], topo["kmt"]
    odzp, odzt = vertical["odzp"], vertical["odzt"]

    def wind_mixing(x):
        return jnp.concatenate((jnp.maximum(x[:, :1], 1e-3), x[:, 1:]), axis=1)

    akt_t, akt_s = wind_mixing(akt_t), wind_mixing(akt_s)
    wkc_t, wkc_s = akt_t, akt_s
    if gm_vertical is not None:
        wkc_t, wkc_s = akt_t + gm_vertical, akt_s + gm_vertical
    if ws is None:
        ws = upwell(uu_tracer, vv_tracer, h0_tracer, topo, vertical, grid, sync=sync)
    penetrate = penetration(forcing["swv"], vit, vertical)
    heat = (forcing["swv"] + forcing["nswv"]) * _OD0CP * (1.0 - forcing["seaice"])

    if historical:
        from ..historical_advection import advection_tracer as advect
    else:
        advect = advection_tracer

    def update(field, base, wkc, dt, n):
        tf = advect(field, uu_tracer, vv_tracer, ws, topo, vertical, grid, sync=sync)
        if isoflux is not None:
            tf = isoflux(t, s, tf, n)
        if n == 1:
            tf = tf + penetrate
            stf = heat + gamma * (forcing["sst"] - field[:, 0]) / odzp[0]
        else:
            stf = gamma * (forcing["sss"] - field[:, 0]) / odzp[0]
        # Historical temperature and salinity omit the explicit half of
        # background mixing. GM90 retains its explicit and implicit halves.
        explicit = gm_vertical if historical else wkc
        dz = (jnp.zeros_like(field) if explicit is None else
              vertical_diffusion(field, explicit, vit, vertical))
        stf = jnp.where(kmt > 0, stf, 0)
        tf = (tf + dz).at[:, 0].add(stf * 0.5 * odzp[0])
        rhs = base + dt * tf * vit
        field = invtrit(rhs, stf, wkc, 0.5, dt, kmt, odzp, odzt, vit) * vit
        return ext_scalar(field, topo["mask"]), dz

    # Both stages use the same time origin. Fortran updates temperature
    # first, so that the salinity isoflux can observe the updated field.
    for dt in (dts / 2, dts):
        t, dz_t = update(t, tb, wkc_t, dt, 1)
        s, dz_s = update(s, sb, wkc_s, dt, 2)
    return dict(t=t, s=s, tb=t, sb=s, ist=ist + 1, akt_t=akt_t, akt_s=akt_s,
                dz_t=dz_t, dz_s=dz_s, penetrate=penetrate)
