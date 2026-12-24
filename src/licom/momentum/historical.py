"""Historical ocean momentum with independent divergence/vorticity stresses.

The three RK stages use pre-stage surface pressure. The last fluxes
target the slow velocity projection. Carry the
final advection through midnight and across segmented integrations.
"""
import jax
import jax.numpy as jnp
from licom.constants import GRAVITY
from licom.kernel import Communication
from licom.momentum import bclinic
from licom.operators import ocean_remap as remap


def depth_gradient(field, topo, grid):
    """Average over wet neighbours at each level, then take the face gradient."""
    wet = topo['vit']
    mass = field * wet

    def face(axis):
        n = wet + jnp.roll(wet, 1, axis)
        return (mass + jnp.roll(mass, 1, axis)) / jnp.maximum(n, 1.)

    return bclinic._grad(face(-2), face(-1), wet, grid)


def _old_velocity(ub, vb, h0, a_gct, a_sina, topo, *, sync=None, celerity=None):
    """barotr.F90:94-106. Upwind tangents, share base speeds, then add g Δη/(2c)."""
    sync = Communication.boundary_communication if sync is None else sync
    ut, vt = remap.Remap.to_a_grid(ub, vb, a_gct, a_sina)
    wet = topo['vit'][:, 0]
    uc, vc = remap.to_cgrid_flux(ut, vt, h0, topo)
    ud, vd = remap.to_dgrid(ub, vb, wet, 3, uc=uc, vc=vc)
    uc, vc = sync(uc, vc)
    if celerity is None:
        celerity = remap.get_celerity(h0, topo)
    # get_vel_vis_by_pres accepts pressure, but the archived polynomial is
    # applied to SSH and the resulting difference multiplied by g exactly once.
    dx, dy = remap.get_vel_vis_by_pres(h0, celerity, wet, ng=3)
    uc = uc + GRAVITY * dx
    vc = vc + GRAVITY * dy
    return ut, vt, uc, ud, vd, vc


def _old_3d(u, v, a_gct, a_sina, topo):
    # remap.F90:159-165. Upwind D from unprojected C before sharing the faces.
    return remap.vector_trans(u, v, a_gct, a_sina, {'vit': topo['vit']},
                              ng=3, sync=lambda x, y: (x, y))


def project(u, v, a_gct, a_sina, ub_cx, vb_cy, dzp, topo, *, sync=None):
    """baroclinc.F90:67-96. Apply the last fast-stage targets, then communicate."""
    sync = Communication.boundary_communication if sync is None else sync
    ut, vt, uc, ud, vd, vc = _old_3d(u, v, a_gct, a_sina, topo)
    uc, vc = remap.updatebybarotr(uc, vc, ub_cx, vb_cy, dzp, topo)
    uc, vc = sync(uc, vc)
    return ut, vt, uc, ud, vd, vc


def initial_faces(state, topo, vertical, grid):
    """Build the edge history when a file contains only cell velocities."""
    m, n = grid['a_gct'], grid['a_sina']
    _, _, cx, _, _, cy = _old_velocity(state['ub'], state['vb'], state['h0'], m, n, topo)
    _, _, u, _, _, v = project(state['u'], state['v'], m, n, cx, cy, vertical['dzp'], topo)
    return u, v


def transports(state, topo, vertical, grid, *, start, sync=None):
    """Use persistent tracer faces at the start and the last fast edges at midpoint."""
    u, v = state['u'], state['v']
    a_gct, a_sina, dzp = grid['a_gct'], grid['a_sina'], vertical['dzp']
    ub, vb = state['ub'], state['vb']
    if start:
        uc, vc = state['utf'], state['vtf']
        ut, vt, _, ud, vd, _ = _old_3d(u, v, a_gct, a_sina, topo)
        wet = topo['vit']
        bx = remap.vinteg(uc, dzp, topo['ohbt_x'], wet)
        by = remap.vinteg(vc, dzp, topo['ohbt_y'], wet)
        bu, bv = remap.Remap.to_a_grid(ub, vb, a_gct, a_sina)
        bd, be = remap.to_dgrid(ub, vb, wet[:, 0], 3, uc=bx, vc=by)
    else:
        bx, by = state['ub_cx'], state['vb_cy']
        bu, bv = state['ub_ct'], state['vb_ct']
        bd, be = state['ub_cy'], state['vb_cx']
        ut, vt, uc, ud, vd, vc = project(
            u, v, a_gct, a_sina, bx, by, dzp, topo, sync=sync)
    return dict(ub_ct=bu, vb_ct=bv, ub_cx=bx, ub_cy=bd, vb_cx=be, vb_cy=by,
                uct=ut, vct=vt, uu_cx=uc, uu_cy=ud, vv_cx=vd, vv_cy=vc,
                utf=uc, vtf=vc)


def barotropic(state, topo, grid, *, nbb, dtb, dtc, am_hor, hmix, viscosity=None):
    if viscosity is None or am_hor != 0 or 'open_x' in topo:
        raise ValueError('Missing RK3 viscosity')
    scalar, vector = bclinic.exchanges(grid, topo=topo, wet_corners=True)
    wet = topo['vit'][:, 0]
    mass_topo = {k: topo[k] for k in ('vit', 'dzph_x', 'dzph_y')}
    grad_topo = {k: topo[k] for k in ('vit', 'boundary_x', 'boundary_y')}

    def stage(u, v, h, up, vp, hp, dt, last):
        cx, cy = remap.get_celerity(h, topo)
        ut, vt, uc, ud, vd, vc = _old_velocity(
            u, v, h, grid['a_gct'], grid['a_sina'], topo, celerity=(cx, cy))
        fx, fy = bclinic._mass_flux(h, uc, vc, mass_topo)
        if last:
            fx, fy = Communication.boundary_communication(fx, fy)
        eta = scalar(hp - bclinic.divergence(fx, fy, topo, grid) * wet * dt,
                     topo['mask'][:, 0])
        hu, hv = viscosity(u, v, ut, vt, uc, ud, vd, vc, grid, kmt=topo['kmt'])
        gx, gy = bclinic.gradient(h, grad_topo, grid)
        px, py = bclinic.lmars_pgf(ut, vt, cx, cy, topo, grid)
        factor = (state['wgp'] - 1.) * GRAVITY
        pgx = factor * gx + state['pax'] + state['pxb'] - h * state['whx'] - px
        pgy = factor * gy + state['pay'] + state['pyb'] - h * state['why'] - py
        ax, ay = bclinic.advection_2d(ut, vt, uc, ud, vd, vc, topo, grid)
        rx = hu + wet * (pgx + ax) + grid['a_f'] * vt + state['dlub'] * wet
        ry = hv + wet * (pgy + ay) - grid['a_f'] * ut + state['dlvb'] * wet
        u, v = vector(up + dt * rx, vp + dt * ry)
        return u, v, eta, (ut, vt, uc, ud, vd, vc, cx, cy)

    def advance(i, carry):
        u, v, h, up, vp, hp, hf, hbf, _ = carry
        u, v, h, _ = stage(u, v, h, up, vp, hp, dtb / 3., False)
        u, v, h, _ = stage(u, v, h, up, vp, hp, dtb * .5, False)
        u, v, h, edges = stage(u, v, h, up, vp, hp, dtb, True)
        return u, v, h, u, v, h, hf + h, hbf + h, edges

    keys = ('ub', 'vb', 'h0', 'ubp', 'vbp', 'h0p', 'h0f', 'h0bf')
    initial = tuple(state[k] for k in keys) + ((jnp.zeros_like(wet),) * 8,)
    *fields, edges = jax.lax.fori_loop(0, nbb, advance, initial)
    names = ('ub_ct', 'vb_ct', 'ub_cx', 'ub_cy', 'vb_cx', 'vb_cy', 'cx', 'cy')
    ax, ay = bclinic.advection_2d(*edges[:6], topo, grid)
    return {**dict(zip(keys, fields)), **dict(zip(names, edges)), 'isb': state['isb'] + nbb,
            'prev_advx': ax, 'prev_advy': ay, 'adv_on': jnp.ones_like(state['adv_on'])}
