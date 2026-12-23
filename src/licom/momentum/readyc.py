"""Momentum tendencies from LICOM4 readyc after the mixing calculation.

The horizontal axes are Fortran i and j. All fields include three halo
cells. Call inside shard_map, or pass a shared-edge exchange as sync.

Updated: 2026-12-14. Unroll the column correction in surface-to-bottom order.
"""
import math

import jax
import jax.numpy as jnp

from licom.kernel import Communication
from licom.operators.eos import OD0
from licom.operators.ocean_remap import initial_transports, vertical_sum_unroll, vinteg


_C0F = 2.6e-3
_CAG = math.cos(math.radians(10))
_SAG = math.sin(math.radians(10))


def _metric(grid, name, field):
    """Trim the extra staggered face and broadcast over levels if present."""
    m = grid[name][:, :field.shape[-2], :field.shape[-1]]
    return m[:, None] if field.ndim == 4 else m


def _interior(a, width):
    core = a[..., width:-width, width:-width]
    return jnp.pad(core, [(0, 0)] * (a.ndim - 2) + [(width, width)] * 2)


def _agrid_difference(x, y, topo, grid, *, curl):
    """A-grid div or zcurl. Both apply the KMT test at the destination."""
    x = x * _metric(grid, "c_dy", x)
    y = y * _metric(grid, "d_dx", y)
    if curl:
        value = (y[..., :-1, :-1] + x[..., 1:, :-1]
                 - y[..., :-1, 1:] - x[..., :-1, :-1])
    else:
        value = (x[..., 1:, :-1] - x[..., :-1, :-1]
                 + y[..., :-1, 1:] - y[..., :-1, :-1])
    kmt = topo["kmt"][..., :-1, :-1]
    if x.ndim == 4:
        wet = jnp.arange(1, x.shape[1] + 1)[:, None, None] <= kmt[:, None]
    else:
        wet = kmt >= 1
    value = jnp.where(wet, _metric(grid, "rda", x)[..., :-1, :-1] * value, 0)
    return jnp.pad(value, [(0, 0)] * (x.ndim - 2) + [(0, 1)] * 2)


def divergence(ux, uy, topo, grid):
    return _agrid_difference(ux, uy, topo, grid, curl=False)


def zcurl(vv_cx, uu_cy, topo, grid):
    return _agrid_difference(vv_cx, uu_cy, topo, grid, curl=True)


def upwell(uu_cx, vv_cy, h0, topo, vertical, grid, *, sync=None):
    """Integrate divergence with the column correction in upwell.F90."""
    sync = Communication.boundary_communication if sync is None else sync
    dzp = jnp.asarray(vertical["dzp"])
    vit = jnp.asarray(topo["vit"])

    def transport(velocity, depth, upstream):
        vel = velocity[..., 1:, 1:]
        h = jnp.where(vel > 0, upstream[:, None], h0[:, None, 1:, 1:])
        depth = depth[:, None, 1:, 1:]
        wet = depth > 0
        flux = jnp.where(wet, (1 + h / jnp.where(wet, depth, 1)) * vel, 0)
        return jnp.pad(flux, ((0, 0), (0, 0), (1, 0), (1, 0)))

    uk = transport(uu_cx, topo["dzph_x"], h0[:, :-1, 1:])
    vk = transport(vv_cy, topo["dzph_y"], h0[:, 1:, :-1])
    uk, vk = sync(uk, vk)
    div = _interior(divergence(uk, vk, topo, grid), 1)
    zero = jnp.zeros_like(h0)
    work = jax.lax.fori_loop(
        0, dzp.size, lambda k, w: w - dzp[k] * div[:, k] * vit[:, k], zero,
        unroll=vertical_sum_unroll(vit.shape),
    )
    correction = work * topo["ohbt"]

    def step(previous, k):
        w = vit[:, k] * (previous + dzp[k - 1] * (correction + div[:, k - 1]))
        return w, w

    _, inside = jax.lax.scan(step, zero, jnp.arange(1, dzp.size))
    return jnp.concatenate((zero[:, None], jnp.swapaxes(inside, 0, 1), zero[:, None]), axis=1)


def _kinetic_gradients(uu_cx, uu_cy, vv_cx, vv_cy, grid):
    x = 0.5 * (uu_cx**2 + vv_cx**2)
    y = 0.5 * (vv_cy**2 + uu_cy**2)
    pad = [(0, 0)] * (x.ndim - 2)
    gx = jnp.pad(jnp.diff(x, axis=-2), pad + [(0, 1), (0, 0)])
    gy = jnp.pad(jnp.diff(y, axis=-1), pad + [(0, 0), (0, 1)])
    return gx * _metric(grid, "rdx", x), gy * _metric(grid, "rdy", y)


def advection_2d(ub_ct, vb_ct, ub_cx, ub_cy, vb_cx, vb_cy, topo, grid):
    """Barotropic advection on is:ie, js:je."""
    vort = zcurl(vb_cx, ub_cy, topo, grid)
    gx, gy = _kinetic_gradients(ub_cx, ub_cy, vb_cx, vb_cy, grid)
    return _interior(vort * vb_ct - gx, 3), _interior(-vort * ub_ct - gy, 3)


def advection_3d(u, v, uct, vct, uu_cx, uu_cy, vv_cx, vv_cy, ws, topo, vertical, grid):
    """Momentum advection, including fluxes across the two level interfaces."""
    vort = zcurl(vv_cx, uu_cy, topo, grid)
    gx, gy = _kinetic_gradients(uu_cx, uu_cy, vv_cx, vv_cy, grid)
    vit = topo["vit"]
    odzp = vertical["odzp"][:, None, None]

    def vertical_term(field):
        interior = ws[:, 1:-1] * (field[:, :-1] - field[:, 1:])
        interfaces = jnp.pad(interior, ((0, 0), (1, 1), (0, 0), (0, 0)))
        return 0.5 * odzp * (interfaces[:, :-1] + interfaces[:, 1:])

    dlu = -(gx * vit - vort * vct) * vit - vertical_term(u)
    dlv = -(gy * vit + vort * uct) * vit - vertical_term(v)
    return _interior(dlu, 2), _interior(dlv, 2), vort


def hmix_momentum(u, v, grid, *, dtc, am_hor, hmix="dkrz", topo=None):
    """Horizontal viscosity on either one layer or the full water column."""
    if hmix not in ("dkrz", "login01"):
        raise ValueError("hmix must be 'dkrz' or 'login01'")
    dx, dy, rx, ry = (_metric(grid, k, u) for k in ("c_dx", "d_dy", "rdx", "rdy"))

    def viscosity(a):
        fx = jnp.diff(a[..., :, 1:-1], axis=-2) / dx[..., 1:, 1:-1]
        fy = jnp.diff(a[..., 1:-1, :], axis=-1) / dy[..., 1:-1, 1:]
        if topo is not None and 'open_x' in topo:
            # Zero lateral diffusive flux at a wall. Do not mix with a
            # fictitious zero-velocity land cell or a submerged dry step.
            mx, my = topo['open_x'], topo['open_y']
            if a.ndim == 3:
                mx, my = mx[:, 0], my[:, 0]
            fx = jnp.where(mx[..., 1:, 1:-1], fx, 0)
            fy = jnp.where(my[..., 1:-1, 1:], fy, 0)
        lap = (jnp.diff(fx, axis=-2) * rx[..., 1:-1, 1:-1]
               + jnp.diff(fy, axis=-1) * ry[..., 1:-1, 1:-1])
        if hmix == "dkrz":
            lap = lap * _metric(grid, "a_da", u)[..., 1:-1, 1:-1] / dtc
        return jnp.pad(lap * am_hor, [(0, 0)] * (a.ndim - 2) + [(1, 1)] * 2)

    return viscosity(u), viscosity(v)


def get_dl(state, topo, vertical, grid, *, dtc, am_hor, hmix="dkrz", sync=None, viscosity=None,
           historical_start=None):
    """Reconstruct velocities before advection and horizontal viscosity."""
    u, v, h0 = state["u"], state["v"], state["h0"]
    if historical_start is None:
        edges = initial_transports(state["ub"], state["vb"], h0, u, v, grid["a_gct"],
                                   grid["a_sina"], vertical["dzp"], topo, sync=sync)
    else:
        from .historical import transports
        edges = transports(state, topo, vertical, grid, start=historical_start, sync=sync)
    # utf/vtf are persistent tracer transports. Only input_restart initializes them.
    del edges["utf"], edges["vtf"]
    ws = upwell(edges["uu_cx"], edges["vv_cy"], h0, topo, vertical, grid, sync=sync)
    advx, advy = advection_2d(edges["ub_ct"], edges["vb_ct"], edges["ub_cx"],
                              edges["ub_cy"], edges["vb_cx"], edges["vb_cy"], topo, grid)
    dlu, dlv, vort = advection_3d(u, v, edges["uct"], edges["vct"], edges["uu_cx"],
                                 edges["uu_cy"], edges["vv_cx"], edges["vv_cy"],
                                 ws, topo, vertical, grid)
    hu, hv = hmix_momentum(u, v, grid, dtc=dtc, am_hor=am_hor, hmix=hmix, topo=topo)
    if viscosity is not None:
        fx, fy = viscosity(u, v, edges["uct"], edges["vct"], edges["uu_cx"], edges["uu_cy"],
                           edges["vv_cx"], edges["vv_cy"], grid, kmt=topo["kmt"])
        dlu, dlv = dlu + fx, dlv + fy
    return dict(**edges, ws=ws, advx=advx, advy=advy, vort=vort, dlu=dlu+hu, dlv=dlv+hv)


def _drag(u, v, grid):
    cosa, sina = _metric(grid, "a_cosa", u), _metric(grid, "a_sina", u)
    sign = jnp.copysign(1., grid["a_pt"][..., 1])
    if u.ndim == 4:
        sign = sign[:, None]
    rate = _C0F * jnp.sqrt(u**2 + v**2 - 2 * u * v * cosa) / sina
    return rate, u * _CAG + sign * v * _SAG, v * _CAG - sign * u * _SAG


def boundary(u, v, su, sv, topo, grid):
    """Surface wind stress and rotated bottom drag for the real ocean."""
    kmt = topo["kmt"]
    k = jnp.maximum(kmt - 1, 0)[:, None]
    bottom_u, bottom_v = (jnp.take_along_axis(a, k, axis=1)[:, 0] for a in (u, v))
    rate, x, y = _drag(bottom_u, bottom_v, grid)
    return tuple(jnp.where(kmt > 0, a, 0) for a in (su * OD0, sv * OD0, rate * x, rate * y))


def get_dlb(state, slopes, su, sv, topo, vertical, grid):
    """Integrate before vertical viscosity and replace the 2D advection term."""
    sbcx, sbcy, bbcx, bbcy = boundary(state["u"], state["v"], su, sv, topo, grid)
    ohbt = topo["ohbt"]

    def integrate(dl, adv, sbc, bbc):
        mean = vinteg(dl, vertical["dzp"], ohbt, topo["vit"])
        return mean - adv + (sbc - bbc) * ohbt

    return dict(sbcx=sbcx, sbcy=sbcy, bbcx=bbcx, bbcy=bbcy,
                dlub=integrate(slopes["dlu"], slopes["advx"], sbcx, bbcx),
                dlvb=integrate(slopes["dlv"], slopes["advy"], sbcy, bbcy))


def verticalvis(u, v, dlu, dlv, su, sv, akmt, topo, vertical, grid, *, aidif=0.5):
    """Explicit part of the vertical stress divergence on all model levels."""
    rate, drag_u, drag_v = _drag(u, v, grid)
    wet = topo["vit"][:, 1:]
    explicit = 1 - aidif
    viscosity = akmt[:, :u.shape[1]-1] * explicit
    odzt = vertical["odzt"][1:, None, None]
    odzp = vertical["odzp"][:, None, None]

    def add(a, dl, stress, drag):
        # A bottom stress also acts on the top of the first inactive level,
        # as in readyc.F90. The implicit solver later applies the wet mask.
        between = (viscosity * (a[:, :-1] - a[:, 1:]) * odzt * wet
                   + (1 - wet) * rate[:, :-1] * explicit * drag[:, :-1])
        surface = stress[:, None] * OD0 * explicit
        bottom = rate[:, -1:] * drag[:, -1:] * explicit
        flux = jnp.concatenate((surface, between, bottom), axis=1)
        return dl + _interior(odzp * (flux[:, :-1] - flux[:, 1:]), 1)

    return add(u, dlu, su, drag_u), add(v, dlv, sv, drag_v)


def readyc(state, forcing, akmt, topo, vertical, grid, *, dtc, am_hor, aidif=0.5,
           hmix="dkrz", sync=None, viscosity=None, historical=False):
    """Return readyc updates for an externally calculated mixing coefficient."""
    su, sv = forcing["su"], forcing["sv"]
    dl = get_dl(state, topo, vertical, grid, dtc=dtc, am_hor=am_hor, hmix=hmix, sync=sync,
                viscosity=viscosity, historical_start=True if historical else None)
    if historical:
        # Use the saved final fast-stage tendency, including across day boundaries.
        previous = dict(dl, advx=state['prev_advx'], advy=state['prev_advy'])
        dlb = get_dlb(state, previous, su, sv, topo, vertical, grid)
    else:
        dlb = get_dlb(state, dl, su, sv, topo, vertical, grid)
    if 'open_x' in topo:
        # Keep the 3-D depth mean and the time-varying external-mode
        # correction, without applying the initial 2-D viscosity twice.
        hu, hv = hmix_momentum(state['ub'], state['vb'], grid, dtc=dtc,
                               am_hor=am_hor, hmix=hmix, topo=topo)
        dlb['dlub'] -= hu
        dlb['dlvb'] -= hv
    if viscosity is not None:
        # The depth-integrated 3-D force already contains this 2-D part.
        # Remove it once before adding the evolving force at every fast stage.
        fx, fy = viscosity(state["ub"], state["vb"], dl["ub_ct"], dl["vb_ct"], dl["ub_cx"],
                           dl["ub_cy"], dl["vb_cx"], dl["vb_cy"], grid, kmt=topo["kmt"])
        dlb["dlub"] -= fx
        dlb["dlvb"] -= fy
    if historical:
        # At cold start there is no previous column tendency to remove.
        # Fast stages still include both stresses on the very first step.
        for axis, key in (('x', 'dlub'), ('y', 'dlvb')):
            stress = (dlb['sbc'+axis] - dlb['bbc'+axis]) * topo['ohbt']
            dlb[key] = jnp.where(state['adv_on'] > 0, dlb[key], stress)
    dlu, dlv = verticalvis(state["u"], state["v"], dl["dlu"], dl["dlv"], su, sv,
                           akmt, topo, vertical, grid, aidif=aidif)
    return {**dl, **dlb, "dlu": dlu, "dlv": dlv, "akmt": akmt,
            "h0bl": state["h0bf"], "h0bf": state["h0"]}
