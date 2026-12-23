"""Archived tracer/advection_tracer.F90 upwind case with three halo cells.

Horizontal k_poly is built before topo_init in the archives. The default
uses the two-point fallback (no runs of five exact 1.0 in pre-topo vit).
The alternate uses coefficients computed AFTER initializing vit. Both
retain first-order coastal overrides and first-order vertical upwinding.
"""
import jax.numpy as jnp
from licom.kernel import Communication
from licom.operators.poly import Poly


def _horizontal(field, velocity, vit, wet_coefficients):
    left, right = field[..., 2:-3, 3:-2], field[..., 3:-2, 3:-2]
    u = velocity[..., 3:-2, 3:-2]
    negative = u < 0
    face = 0.5 * (left + right)
    if wet_coefficients:
        # duogrid_base.F90:get_coef_poly, with the actual wet mask.
        a, b, c, d, e, f = (vit[..., n:vit.shape[-2]-5+n, 3:-2] == 1 for n in range(6))
        five = b & c & d & e & jnp.where(negative, f, a)
        east, west = Poly.vector_ew(field)
        high = jnp.where(negative, west[..., 3:-2, 3:-2], east[..., 2:-3, 3:-2])
        face = jnp.where(five, high, face)
    # The original subsequently overrides BOTH reconstructions when
    # either endpoint is wet and its neighbour away from the face is dry.
    near_l = (vit[..., 2:-3, 3:-2] > 0.5) & (vit[..., 1:-4, 3:-2] < 0.5)
    near_r = (vit[..., 3:-2, 3:-2] > 0.5) & (vit[..., 4:-1, 3:-2] < 0.5)
    face = jnp.where(near_l | near_r, jnp.where(negative, right, left), face)
    # Velocities already encode closed faces. No limiter in the archived branch.
    return jnp.pad(u * face, ((0, 0), (0, 0), (3, 2), (3, 2)))


def _advect(field, uu, vv, ws, topo, vertical, grid, sync, wet_coefficients):
    sync = Communication.boundary_communication if sync is None else sync
    ni, nj = field.shape[-2:]
    vit = topo['vit']
    u = uu * grid['c_dy'][:, None, :ni, :nj]
    v = vv * grid['d_dx'][:, None, :ni, :nj]
    fx = _horizontal(field, u, vit, wet_coefficients)
    fy = _horizontal(*(x.swapaxes(-1, -2) for x in (field, v, vit)),
                     wet_coefficients).swapaxes(-1, -2)
    z, w = field[..., 3:-2, 3:-2], ws[:, 1:-1, 3:-2, 3:-2]
    flux = w * jnp.where(w > 0, z[:, 1:], z[:, :-1])
    fz = jnp.pad(flux, ((0, 0), (1, 1), (3, 2), (3, 2)))
    fx, fy = sync(fx, fy)
    core = (..., slice(2, -2), slice(2, -2))
    horizontal = (fx[core] - fx[..., 3:-1, 2:-2] + fy[core] - fy[..., 2:-2, 3:-1])
    vertical_flux = fz[:, 1:, 2:-2, 2:-2] - fz[:, :-1, 2:-2, 2:-2]
    adv = (horizontal * grid['rda'][:, None, 2:-2, 2:-2]
           + vertical_flux * vertical['odzp'][:, None, None])
    return jnp.pad(adv, ((0, 0), (0, 0), (2, 2), (2, 2))) * vit


def advection_tracer(field, uu, vv, ws, topo, vertical, grid, *, sync=None):
    """Archive order, assuming no five consecutive pre-topo entries equal 1."""
    return _advect(field, uu, vv, ws, topo, vertical, grid, sync, False)


def wet_advection_tracer(field, uu, vv, ws, topo, vertical, grid, *, sync=None):
    """Sensitivity case with get_coef_poly moved after topo_init."""
    return _advect(field, uu, vv, ws, topo, vertical, grid, sync, True)
