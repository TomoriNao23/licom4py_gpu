"""
File: barotr_pure.py
Description: Pure mathematical and physical operator implementations for the barotropic step.

Author: Chtholly <mengleshan@mail.iap.ac.cn>
Created: 2026-04-07
Updated: 2026-12-15

REVISION HISTORY:
    07/04/2026 - Optimized zeros_like to jnp.pad, and jnp.where to jnp.maximum for memory efficiency
"""

# Third-party imports
import jax.numpy as jnp

# Local application imports
from licom.constants import GRAVITY
from licom.kernel import Communication
from licom.kernel.cube import ext_scalar, ext_vector
from licom.operators import AGrid, Poly, Remap


# The local axis includes three halo cells on each side. In paired A100 runs,
# concatenation was faster from 384 interior cells along the updated direction.
_EDGE_HALO = 3
_CONCAT_MIN_INTERIOR = 384


def _add_edge_band(field, correction, *, axis, start):
    """Add a contiguous correction and retain the original cells outside its band."""
    length = field.shape[axis]
    stop = start + correction.shape[axis]
    leading_axes = (slice(None),) * axis
    band = leading_axes + (slice(start, stop),)
    if length - 2 * _EDGE_HALO < _CONCAT_MIN_INTERIOR:
        return field.at[band].add(correction)

    before = field[leading_axes + (slice(None, start),)]
    pieces = [before, field[band] + correction]
    if stop < length:
        pieces.append(field[leading_axes + (slice(stop, None),)])
    return jnp.concatenate(pieces, axis=axis)


def get_celerity(h, dzph_x, dzph_y):
    """Calculate the shallow-water gravity wave speed (celerity) on C-grid edges."""
    hx, hy = Poly.scalar_xy(h)
    return (
        jnp.sqrt(jnp.maximum(GRAVITY * (hx + dzph_x), 0.0)),
        jnp.sqrt(jnp.maximum(GRAVITY * (hy + dzph_y), 0.0)),
    )


def _positive_reciprocal(values):
    """Return zero where the Fortran wave speed or wet edge depth is zero."""
    positive = values > 0
    denominator = jnp.where(positive, values, 1.0)
    return jnp.where(positive, 1.0 / denominator, 0.0)


def get_vel_vis_2d(celerity_x, celerity_y, h, u, v):
    """Apply the barotropic LMARS get_vel_vis_by_pres(h0) velocity correction."""
    he, hw, hn, hs = Poly.vector(h)
    vel_vis_x_core = (0.5 * _positive_reciprocal(celerity_x[:, 3:-2, :])
                      * (he[:, 2:-3, :] - hw[:, 3:-2, :]))
    vel_vis_y_core = (0.5 * _positive_reciprocal(celerity_y[:, :, 3:-2])
                      * (hn[:, :, 2:-3] - hs[:, :, 3:-2]))
    return (_add_edge_band(u, vel_vis_x_core, axis=1, start=3),
            _add_edge_band(v, vel_vis_y_core, axis=2, start=3))


def barotropic_edge_velocities(u, v, h, depth, depth_x, depth_y, cx, cy, a_gct, a_sina):
    """Match Fortran vector_trans_barotr: LMARS, D-grid upwind, then C-grid exchange."""
    uct, vct = Remap.to_a_grid(u, v, a_gct, a_sina)
    thickness = depth + h
    hu, hv = Remap.to_c_grid(thickness * uct, thickness * vct)
    uc = hu * _positive_reciprocal(depth_x)
    vc = hv * _positive_reciprocal(depth_y)
    uc, vc = get_vel_vis_2d(cx, cy, h, uc, vc)
    ud, vd = Remap.to_d_grid_upwind(u, v, uc, vc)
    uc, vc = Communication.boundary_communication(uc, vc)
    return uct, vct, uc, ud, vd, vc


def flux_calculation(h0, ub_cx, vb_cy, dzph_x, dzph_y):
    """Compute upwind mass fluxes across cell edges for the continuity equation."""
    he, hw, hn, hs = Poly.vector(h0)
    core_hx = jnp.where(ub_cx[:, 1:, :] > 0.0, he[:, :-1, :], hw[:, 1:, :])
    core_hy = jnp.where(vb_cy[:, :, 1:] > 0.0, hn[:, :, :-1], hs[:, :, 1:])

    upwind_hx = jnp.pad(core_hx, ((0, 0), (1, 0), (0, 0)))
    upwind_hy = jnp.pad(core_hy, ((0, 0), (0, 0), (1, 0)))
    return (dzph_x + upwind_hx) * ub_cx, (dzph_y + upwind_hy) * vb_cy


def fb_scheme(h0, h0_tem, beta_d):
    """Forward-Backward (FB) blending scheme for stabilizing surface height stepping."""
    return (1.0 - beta_d) * h0 + beta_d * h0_tem


def calculate_pgf(h0, rdx, rdy, wgp, pax, pxb, whx, pay, pyb, why):
    """Calculate the Pressure Gradient Force (PGF) derived from surface elevation."""
    gradx, grady = AGrid.grad(h0, rdx, rdy)
    coefficient = (wgp - 1.0) * GRAVITY
    return (coefficient * gradx + pax + pxb - h0 * whx,
            coefficient * grady + pay + pyb - h0 * why)


def calculate_pgf_vis_2d(celerity_x, celerity_y, rdx, rdy, u, v):
    """Calculate stabilized 2D horizontal viscosity directly for momentum tendencies."""
    ue, uw = Poly.vector_ew(u)
    vn, vs = Poly.vector_ns(v)

    core_x = 0.5 * celerity_x[:, 3:-2, :] * (ue[:, 2:-3, :] - uw[:, 3:-2, :])
    core_y = 0.5 * celerity_y[:, :, 3:-2] * (vn[:, :, 2:-3] - vs[:, :, 3:-2])

    diff_x = rdx[:, 3:-3, 3:-3] * (core_x[:, 1:, 3:-3] - core_x[:, :-1, 3:-3])
    diff_y = rdy[:, 3:-3, 3:-3] * (core_y[:, 3:-3, 1:] - core_y[:, 3:-3, :-1])

    pad_shape = [(0, 0)] * (u.ndim - 2) + [(3, 3), (3, 3)]
    return jnp.pad(-diff_x, pad_shape), jnp.pad(-diff_y, pad_shape)


def calculate_advection(vb_cx, ub_cy, ub_cx, vb_cy, vb_ct, ub_ct, rdx, rdy, rda, d_dx, c_dy):
    """Determine non-linear momentum advection using absolute vorticity and kinetic energy gradients."""
    vort = AGrid.vorticity(vb_cx, ub_cy, rda, d_dx, c_dy)
    kin_u = 0.5 * (ub_cx**2 + vb_cx**2)
    kin_v = 0.5 * (vb_cy**2 + ub_cy**2)
    core_advx = (
        vort[:, :-1, :] * vb_ct[:, :-1, :]
        - (kin_u[:, 1:, :] - kin_u[:, :-1, :]) * rdx[:, :-1, :]
    )
    pad_advx = [(0, 0)] * (vb_cx.ndim - 2) + [(0, 1), (0, 0)]
    advx = jnp.pad(core_advx, pad_advx)

    core_advy = (
        -vort[:, :, :-1] * ub_ct[:, :, :-1]
        - (kin_v[:, :, 1:] - kin_v[:, :, :-1]) * rdy[:, :, :-1]
    )
    pad_advy = [(0, 0)] * (vb_cy.ndim - 2) + [(0, 0), (0, 1)]
    advy = jnp.pad(core_advy, pad_advy)

    return advx, advy


def _step_rk_logic(state, grid, *, dt, beta_d, is_laststep, px, py, viscosity=None):
    """Compute one local W92 stage, leaving history and coupling fields intact."""
    h0, ub, vb = state["h0"], state["ub"], state["vb"]
    dzph_x, dzph_y = grid["dzph_x"], grid["dzph_y"]
    rdx, rdy = grid["rdx"], grid["rdy"]
    rda, c_dy, d_dx = grid["rda"], grid["c_dy"], grid["d_dx"]
    cx, cy = get_celerity(h0, dzph_x, dzph_y)
    ub_ct, vb_ct, ub_cx, ub_cy, vb_cx, vb_cy = barotropic_edge_velocities(
        ub, vb, h0, grid["dzph"], dzph_x, dzph_y, cx, cy, grid["a_gct"], grid["a_sina"])
    flux_hu, flux_hv = flux_calculation(h0, ub_cx, vb_cy, dzph_x, dzph_y)
    if is_laststep:
        flux_hu, flux_hv = Communication.boundary_communication(flux_hu, flux_hv)

    div_out = AGrid.div(flux_hu, flux_hv, rda, c_dy, d_dx)
    remap = (grid["k2e_coef"], grid["loc_i_local"], grid["loc_j_local"])
    new_h0 = ext_scalar(state["h0p"] - div_out * dt, *remap, px, py)

    # These tendencies do not depend on the incoming height halo.
    advx, advy = calculate_advection(
        vb_cx, ub_cy, ub_cx, vb_cy, vb_ct, ub_ct, rdx, rdy, rda, d_dx, c_dy)
    vis_x, vis_y = calculate_pgf_vis_2d(cx, cy, rdx, rdy, ub_ct, vb_ct)

    h0_tem = fb_scheme(new_h0, h0, beta_d)
    pgf_u, pgf_v = calculate_pgf(
        h0_tem, rdx, rdy, state["wgp"], state["pax"], state["pxb"], state["whx"],
        state["pay"], state["pyb"], state["why"])
    if viscosity is not None:
        fx, fy = viscosity(ub, vb, ub_ct, vb_ct, ub_cx, ub_cy, vb_cx, vb_cy, grid)
        vis_x, vis_y = vis_x + fx, vis_y + fy
    new_ub = state["ubp"] + (pgf_u + advx + grid["a_f"] * vb_ct + vis_x) * dt
    new_vb = state["vbp"] + (pgf_v + advy - grid["a_f"] * ub_ct + vis_y) * dt
    new_ub, new_vb = ext_vector(
        new_ub, new_vb, *remap, grid["a_c2l"], grid["a_l2c"], grid["inner"], grid["outer"], px, py)

    return dict(
        state, h0=new_h0, ub=new_ub, vb=new_vb, celerity_x=cx, celerity_y=cy,
        ub_ct=ub_ct, vb_ct=vb_ct, ub_cx=ub_cx, ub_cy=ub_cy,
        vb_cx=vb_cx, vb_cy=vb_cy, advx=advx, advy=advy)
