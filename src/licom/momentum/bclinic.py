"""
File: bclinic.py
Description: Coupled RK2 momentum for the forced LICOM4 ocean (IDTC = IDTS).
    Run barotropic substeps before the three-dimensional velocity update.

Author: Chtholly <mengleshan@mail.iap.ac.cn>
Created: 2025-09-03
Updated: 2026-12-14

REVISION HISTORY:
    03/09/2025 - Initial implementation
    12/04/2026 - Standardized imports and added JAX/SPMD documentation
    14/12/2026 - Group both ocean RK2 updates and their pressure operators here.
"""
import jax
import jax.numpy as jnp

from licom.constants import GRAVITY
from licom.initial.ocean import exchanges
from licom.kernel import Communication
from licom.operators import Poly, Remap
from licom.operators.eos import OD0
from licom.operators.invtri import invtriu
from licom.operators.ocean_remap import (
    get_celerity, projected_transports, scalar_edges, vector_trans_barotr, vinteg,
    limited_jump, _pad, _band, _vector_sides,
)
from licom.momentum.readyc import (
    advection_2d, divergence, hmix_momentum, get_dl, verticalvis, boundary,
)


def _grad(x, y, wet, grid):
    dx = x[..., 4:-2, 3:-3] - x[..., 3:-3, 3:-3]
    dy = y[..., 3:-3, 4:-2] - y[..., 3:-3, 3:-3]
    pad = [(0, 0)] * (wet.ndim - 2) + [(3, 3), (3, 3)]
    def term(a, metric):
        metric = metric if a.ndim == 3 else metric[:, None]
        return jnp.pad(a, pad) * metric * wet
    return term(dx, grid['rdx']), term(dy, grid['rdy'])


def gradient(scalar, topo, grid):
    wet = topo['vit'] if scalar.ndim == 4 else topo['vit'][:, 0]
    if 'open_x' in topo and scalar.ndim == 4:
        # Match the two wet-cell face pressure in READYT and the
        # midpoint normal speeds at each level. A closed face contributes
        # the water-side pressure and no jump across the solid boundary.
        def wet_grad(opened, metric, axis):
            delta = jnp.where(opened, scalar - jnp.roll(scalar, 1, axis), 0)
            grad = .5 * (delta + jnp.roll(delta, -1, axis)) * metric[:, None]
            return jnp.pad(grad[..., 3:-3, 3:-3], ((0, 0), (0, 0), (3, 3), (3, 3)))
        return (wet_grad(topo['open_x'], grid['rdx'], -2),
                wet_grad(topo['open_y'], grid['rdy'], -1))
    x, y = scalar_edges(scalar, topo['boundary_x'], topo['boundary_y'], coastal='open_x' in topo)
    return _grad(x, y, wet, grid)


def lmars_pgf(u, v, cx, cy, topo, grid):
    """LMARS.get_pgf_vis differentiates pressure jumps only on interior A cells."""
    wet = topo['vit'] if u.ndim == 4 else topo['vit'][:, 0]
    if 'open_x' in topo:
        return _grad(.5 * cx * limited_jump(u, wet, -2), .5 * cy * limited_jump(v, wet, -1),
                     wet, grid)
    ue, uw = Poly.vector_ew(u)
    vn, vs = Poly.vector_ns(v)
    x = .5 * cx * (jnp.roll(ue, 1, axis=-2) - uw)
    y = .5 * cy * (jnp.roll(vn, 1, axis=-1) - vs)
    return _grad(x, y, wet, grid)


def external_forces(h, u, v, cx, cy, topo, grid):
    """Pair the surface pressure gradient with the mean C-face transport.

    On a uniform metric the two neighbours each contribute half the face
    work H_face * u_face * delta(eta). Scale by the receiving column depth.
    Wall reflection opposes the incident velocity, with no mass flux.
    """
    wet = topo['vit'][:, 0]
    inv = topo['ohbt']

    def axis_force(a, c, depth, metric, axis):
        diff = jnp.where(depth > 0, depth * (h - jnp.roll(h, 1, axis)), 0.)
        grad = .5 * inv * (diff + jnp.roll(diff, -1, axis)) * metric
        scale = jnp.where(depth > 0, depth, jnp.maximum(topo['dzph'], jnp.roll(topo['dzph'], 1, axis)))
        stress = .5 * c * scale * limited_jump(a, wet, axis)
        diss = inv * (jnp.roll(stress, -1, axis) - stress) * metric
        return grad, diss

    gx, px = axis_force(u, cx, topo['dzph_x'], grid['rdx'], -2)
    gy, py = axis_force(v, cy, topo['dzph_y'], grid['rdy'], -1)
    return gx, gy, px, py


def _mass_flux(h, uc, vc, topo):
    wet = topo['vit'][:, 0]
    if 'open_x' in topo:
        def flux(speed, depth, opened, axis):
            left, right = _vector_sides(h, axis, 3, wet)
            eta = _pad(jnp.where(_band(speed, axis) > 0, left, right), axis)
            return jnp.where(opened[:, 0], (depth + eta) * speed, 0)
        return (flux(uc, topo['dzph_x'], topo['open_x'], -2),
                flux(vc, topo['dzph_y'], topo['open_y'], -1))
    east, west, north, south = Poly.vector(h)
    hx = jnp.where(uc > 0, jnp.roll(east, 1, axis=-2), west)
    hy = jnp.where(vc > 0, jnp.roll(north, 1, axis=-1), south)
    return (jnp.roll(wet, 1, axis=-2) * wet * (hx + topo['dzph_x']) * uc,
            jnp.roll(wet, 1, axis=-1) * wet * (hy + topo['dzph_y']) * vc)


def barotropic(state, topo, grid, *, nbb, dtb, dtc, am_hor, hmix, viscosity=None):
    """Carry both height accumulators and the final pre-update edge speeds."""
    scalar, vector = exchanges(grid, topo=topo)
    wet = topo['vit'][:, 0]
    if nbb <= 0:
        raise ValueError('nbb must be positive')

    def stage(u, v, h, up, vp, hp, dt, last):
        cx, cy = get_celerity(h, topo)
        ut, vt, uc, ud, vd, vc = vector_trans_barotr(
            u, v, h, grid['a_gct'], grid['a_sina'], topo, celerity=(cx, cy))
        fx, fy = _mass_flux(h, uc, vc, topo)
        if last:
            fx, fy = Communication.boundary_communication(fx, fy)
        eta = scalar(hp - divergence(fx, fy, topo, grid) * wet * dt, topo['mask'][:, 0])
        hu, hv = hmix_momentum(u, v, grid, dtc=dtc, am_hor=am_hor, hmix=hmix, topo=topo)
        if 'open_x' in topo:
            gx, gy, px, py = external_forces(eta, ut, vt, cx, cy, topo, grid)
        else:
            gx, gy = gradient(eta, topo, grid)
            px, py = lmars_pgf(ut, vt, cx, cy, topo, grid)
        factor = (state['wgp'] - 1.) * GRAVITY
        pgx = factor * gx + state['pax'] + state['pxb'] - eta * state['whx'] - px
        pgy = factor * gy + state['pay'] + state['pyb'] - eta * state['why'] - py
        ax, ay = advection_2d(ut, vt, uc, ud, vd, vc, topo, grid)
        rx = hu + wet * (pgx + ax) + grid['a_f'] * vt + state['dlub'] * wet
        ry = hv + wet * (pgy + ay) - grid['a_f'] * ut + state['dlvb'] * wet
        if viscosity is not None:
            fx, fy = viscosity(u, v, ut, vt, uc, ud, vd, vc, grid, kmt=topo["kmt"])
            rx, ry = rx + fx, ry + fy
        u, v = vector(up + dt * rx, vp + dt * ry)
        return u, v, eta, (ut, vt, uc, ud, vd, vc, cx, cy)

    def advance(i, carry):
        u, v, h, up, vp, hp, hf, hbf, _ = carry
        u, v, h, _ = stage(u, v, h, up, vp, hp, dtb * .5, False)
        u, v, h, edges = stage(u, v, h, up, vp, hp, dtb, True)
        return u, v, h, u, v, h, hf + h, hbf + h, edges

    keys = ('ub', 'vb', 'h0', 'ubp', 'vbp', 'h0p', 'h0f', 'h0bf')
    initial = tuple(state[k] for k in keys) + ((jnp.zeros_like(wet),) * 8,)
    *fields, edges = jax.lax.fori_loop(0, nbb, advance, initial)
    names = ('ub_ct', 'vb_ct', 'ub_cx', 'ub_cy', 'vb_cx', 'vb_cy', 'cx', 'cy')
    return {**dict(zip(keys, fields)), **dict(zip(names, edges)), 'isb': state['isb'] + nbb}


def _pressure(state, psa, topo, vertical, grid, nbb, physics, lmars2_speed=3., *, historical=False):
    # Accumulate hydrostatic pressure from the surface to each layer centre.
    wet, gg = topo['vit'], state['gg']
    eta = .5 * state['h0bf'] + .5 * state['h0bl']
    top = (psa * OD0 + eta * GRAVITY) * wet[:, 0]

    def step(p, row):
        g, dz, mask = row
        bottom = p - g * dz * mask
        return bottom, .5 * (p + bottom)

    _, mid = jax.lax.scan(step, top, (gg.swapaxes(0, 1), vertical['dzp'], wet.swapaxes(0, 1)))
    if historical:
        from .historical import depth_gradient as grad3d
    else:
        grad3d = gradient
    gx, gy = grad3d(mid.swapaxes(0, 1), topo, grid)
    slope = (1 + topo['ohbt'][:, None] * vertical['zkt'][:, None, None]) * eta[:, None] * wet
    sx, sy = grad3d(slope, topo, grid)
    if physics == 'login01':
        cx = cy = lmars2_speed
    elif physics == 'dkrz':
        cx, cy = state['cx'][:, None] / nbb, state['cy'][:, None] / nbb
    else:
        raise ValueError('unknown LICOM4 momentum version')
    vx, vy = lmars_pgf(state['uct'], state['vct'], cx, cy, topo, grid)
    return -gx + gg * sx - vx, -gy + gg * sy - vy


def baroclinic(state, forcing, topo, vertical, grid, *, nbb, dtc, am_hor, hmix, lmars2_speed=3.,
               viscosity=None, historical=False):
    """Solve both implicit velocity stages and project onto the barotropic means."""
    state = {**state, 'h0bf': state['h0bf'] * (1. / (nbb + 1))}
    _, vector = exchanges(grid, topo=topo)
    px, py = _pressure(state, forcing['psa'], topo, vertical, grid, nbb, hmix, lmars2_speed,
                       historical=historical)
    f = grid['a_f'][:, None]
    wet, dz = topo['vit'], vertical['dzp']

    def solve(previous, target, rhs, sbc, bbc, dt):
        pred = previous + rhs * dt * wet
        col = invtriu(pred, sbc, bbc, state['akmt'], .5, dt, topo['kmt'],
                      vertical['odzp'], vertical['odzt'], wet)
        # Retain the vertical shear while imposing the new barotropic mean.
        mean = vinteg(col, dz, topo['ohbt'], wet)
        return (col - mean[:, None] + target[:, None]) * wet

    def advance(s, dt):
        ut, vt = Remap.to_a_grid(s['u'], s['v'], grid['a_gct'][:, None], grid['a_sina'][:, None])
        u = solve(s['up'], s['ub'], s['dlu'] + px + f * vt, s['sbcx'], s['bbcx'], dt)
        v = solve(s['vp'], s['vb'], s['dlv'] + py - f * ut, s['sbcy'], s['bbcy'], dt)
        return vector(u, v)

    # Recompute tendencies and surface/bottom stresses at the RK2 midpoint.
    u, v = advance(state, dtc * .5)
    half = {**state, 'u': u, 'v': v}
    slopes = get_dl(half, topo, vertical, grid, dtc=dtc, am_hor=am_hor, hmix=hmix,
                    viscosity=viscosity, historical_start=False if historical else None)
    su, sv = forcing['su'], forcing['sv']
    du, dv = verticalvis(u, v, slopes['dlu'], slopes['dlv'], su, sv,
                         state['akmt'], topo, vertical, grid)
    sx, sy, bx, by = boundary(u, v, su, sv, topo, grid)
    half.update(slopes)
    half.update(dlu=du, dlv=dv, sbcx=sx, sbcy=sy, bbcx=bx, bbcy=by)
    u, v = advance(half, dtc)
    # Project onto the edge speeds from the midpoint tendencies.
    if historical:
        from .historical import project
    else:
        project = projected_transports
    ut, vt, uc, ud, vd, vc = project(
        u, v, grid['a_gct'], grid['a_sina'], slopes['ub_cx'], slopes['vb_cy'], dz, topo)
    h0f = state['h0f'] * (1. / (nbb + 1))
    return dict(u=u, v=v, up=u, vp=v, uct=ut, vct=vt, utf=uc, vtf=vc, ws=slopes['ws'],
                uu_cx=uc, uu_cy=ud, vv_cx=vd, vv_cy=vc, h0bf=state['h0bf'], h0f=h0f,
                uu_tracer=.5 * uc + .5 * state['utl'], vv_tracer=.5 * vc + .5 * state['vtl'],
                h0_tracer=.5 * h0f + .5 * state['h0l'], isc=state['isc'] + 1)
