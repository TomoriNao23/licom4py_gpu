"""LICOM4 ocean velocity remapping, coastal stencils and restart transports.

Arrays have shape (tile, [level,] i, j), including three halo cells. The
topography mapping is the result of initial.topography.build_topography.
The last two axes correspond to Fortran i and j, respectively.

Updated: 2026-12-14. Share the velocity projection and reuse RK stage wave speeds.
"""

import jax
import jax.numpy as jnp

from licom.constants import GRAVITY
from licom.kernel import Communication
from .poly import Poly
from .remap import Remap


def _band(a, axis, offset=0, *, square=False):
    """Slice is:ie+1 or js:je+1 with an optional stencil offset."""
    span = slice(3 + offset, a.shape[axis] - 2 + offset)
    other = slice(3, -2) if square else slice(None)
    return a[..., span, other] if axis == -2 else a[..., other, span]


def _pad(a, axis=None):
    pad_i = (3, 2) if axis != -1 else (0, 0)
    pad_j = (3, 2) if axis != -2 else (0, 0)
    return jnp.pad(a, [(0, 0)] * (a.ndim - 2) + [pad_i, pad_j])


def _wall_pressure(a, b, c, three):
    """Value half a cell outside a wet run, from consecutive wet cells.

    With three cells use the minmod slope. With two, the single available
    slope reproduces a linear pressure field. Never read over a land gap.
    """
    d1, d2 = a - b, b - c
    limited = jnp.where(d1 * d2 > 0, jnp.sign(d1) * jnp.minimum(abs(d1), abs(d2)), 0.)
    return a + .5 * jnp.where(three, limited, d1)


def scalar_edges(scal, boundary_x, boundary_y, *, coastal=False):
    """polynomial%scalar, using the 2/4/6-point or one-sided coastal codes."""
    def interpolate(flags, axis):
        if flags.ndim == scal.ndim + 1:
            flags = flags[:, 0]
        # Convert the odd y codes to the even x codes. Dry is 30 or 31.
        code = flags[..., 3:-2, 3:-2] + (axis == -1)
        l3, l2, l1, r1, r2, r3 = (
            _band(scal, axis, n, square=True) for n in range(-3, 3)
        )
        if coastal:
            # Only pressure-like scalars need a value on a closed wall.
            # With a single wet cell both walls receive its own value.
            return _pad(jnp.select(
                [code == 6, code == 4, code == 2, (code == 16) | (code == 14),
                 code == 12, (code == 26) | (code == 24), code == 22],
                [(37/60)*(l1+r1) - (2/15)*(l2+r2) + (1/60)*(l3+r3),
                 (7/12)*(l1+r1) - (1/12)*(l2+r2), .5*(l1+r1),
                 _wall_pressure(r1, r2, r3, code == 16), r1,
                 _wall_pressure(l1, l2, l3, code == 26), l1], default=0))
        return _pad(jnp.select(
            [code == n for n in (6, 4, 2, 16, 14, 12, 26, 24, 22)],
            [
                (37/60)*(l1+r1) - (2/15)*(l2+r2) + (1/60)*(l3+r3),
                (7/12)*(l1+r1) - (1/12)*(l2+r2),
                0.5*(l1+r1),
                2*((37/60)*r1 - (2/15)*r2 + (1/60)*r3),
                2*((7/12)*r1 - (1/12)*r2),
                r1,
                2*((37/60)*l1 - (2/15)*l2 + (1/60)*l3),
                2*((7/12)*l1 - (1/12)*l2),
                l1,
            ],
            default=0,
        ))

    return interpolate(boundary_x, -2), interpolate(boundary_y, -1)


def scalar_sides(scal, vit):
    """polynomial%scalar_new with duogrid_base.get_coef_poly wet stencils.

    Compute the two possible stencils directly, avoiding a (4, 5) table at
    each cell and level. Return the east, west, north and south reconstructions.
    """
    if vit.ndim == scal.ndim + 1:
        vit = vit[:, 0]

    def sides(axis):
        left, right = Poly.vector_ew(scal) if axis == -2 else Poly.vector_ns(scal)
        core = (..., slice(2, -2), slice(2, -2))

        def shifted(a, offset):
            span = slice(2 + offset, a.shape[axis] - 2 + offset)
            return a[..., span, 2:-2] if axis == -2 else a[..., 2:-2, span]

        full = shifted(vit, -2) == 1
        for offset in range(-1, 3):
            full = full & (shifted(vit, offset) == 1)

        def reconstruct(high, offset):
            low = 0.5 * (scal[core] + shifted(scal, offset))
            return jnp.pad(jnp.where(full, high[core], low),
                           [(0, 0)] * (scal.ndim - 2) + [(2, 2)] * 2)

        return reconstruct(left, 1), reconstruct(right, -1)

    return (*sides(-2), *sides(-1))


def _vector_sides(a, axis, ng, wet=None):
    """One value from each adjacent cell on the staggered interface."""
    left, right = _band(a, axis, -1), _band(a, axis)
    if ng == 3:
        pos, neg = Poly.vector_ew(a) if axis == -2 else Poly.vector_ns(a)
        lo, hi = _band(pos, axis, -1), _band(neg, axis)
    elif ng == 2:
        lo = (-1/6)*_band(a, axis, -2) + (5/6)*left + (1/3)*right
        hi = (1/3)*left + (5/6)*right - (1/6)*_band(a, axis, 1)
    elif ng == 1:
        lo, hi = left, right
    else:
        raise ValueError("ng must be 1, 2 or 3")
    if wet is None:
        return lo, hi
    # Both reconstructions must lie within the same uninterrupted wet run.
    # On a solid face extend the water-side value (zero jump). The normal
    # transport itself is independently constrained to zero by _edge.
    ml, mr = _band(wet, axis, -1) > 0, _band(wet, axis) > 0
    full = ml & mr
    for k in range(2, ng+1):
        full = full & (_band(wet, axis, -k) > 0) & (_band(wet, axis, k-1) > 0)
    wall = jnp.where(ml, left, jnp.where(mr, right, 0))
    return (jnp.where(full, lo, jnp.where(ml, left, wall)),
            jnp.where(full, hi, jnp.where(mr, right, wall)))


def normal_jump(a, wet, axis):
    """LMARS jump between wet states or a wet state and its reflection."""
    left, right = _vector_sides(a, axis, 3, wet)
    ml, mr = _band(wet, axis, -1) > 0, _band(wet, axis) > 0
    return _pad(jnp.where(ml, left, -right) - jnp.where(mr, right, -left), axis)


def limited_jump(a, wet, axis):
    """Keep the reconstructed jump only if it dissipates the cell jump."""
    jump = normal_jump(a, wet, axis)
    delta = jnp.roll(a, 1, axis) - a
    opened = (wet > 0) & (jnp.roll(wet, 1, axis) > 0)
    bounded = jnp.sign(delta) * jnp.minimum(abs(delta), abs(jump))
    return jnp.where(opened, jnp.where(delta * jump > 0, bounded, 0), jump)


def _edge(a, vit, axis, ng, wind=None, *, coastal=False, tangent=False):
    lo, hi = _vector_sides(a, axis, ng, vit if coastal else None)
    value = (lo + hi) * 0.5 if wind is None else jnp.where(_band(wind, axis) > 0, lo, hi)
    if coastal and tangent:
        # Tangential extrapolation for the vorticity and kinetic energy terms.
        return _pad(value, axis)
    return _pad(value * _band(vit, axis, -1) * _band(vit, axis), axis)


def to_cgrid(uct, vct, vit, ng=3, *, coastal=False):
    """Normal velocities on the C grid, zero across every dry interface."""
    return (_edge(uct, vit, -2, ng, coastal=coastal),
            _edge(vct, vit, -1, ng, coastal=coastal))


def to_cgrid_flux(uct, vct, h0, topo, ng=3):
    """Wet mode averages normal speed. The reference mode maps transports."""
    if 'open_x' in topo:
        # Reconstruct speed, not transport divided by the shallower depth.
        # _mass_flux applies the common face thickness exactly once.
        return to_cgrid(uct, vct, topo["vit"][:, 0], 1, coastal=True)
    depth = h0 + topo["dzph"]
    x, y = to_cgrid(depth * uct, depth * vct, topo["vit"][:, 0], ng)
    return x * topo["ohbt_x"], y * topo["ohbt_y"]


def to_dgrid(u, v, vit, ng=3, *, uc=None, vc=None, coastal=False):
    """Tangential velocities, centered or upwind with the supplied C grid."""
    if (uc is None) != (vc is None):
        raise ValueError("both C-grid velocities are required for upwinding")
    return (_edge(u, vit, -1, ng, vc, coastal=coastal, tangent=True),
            _edge(v, vit, -2, ng, uc, coastal=coastal, tangent=True))


def get_celerity(h0, topo):
    """LMARS edge speeds using the surface coastal interpolation codes."""
    hx, hy = scalar_edges(h0, topo["boundary_x"], topo["boundary_y"], coastal='open_x' in topo)

    def speed(h, depth, axis):
        if 'open_x' in topo:
            # A wall separates mirror states with the same water depth.
            # Only the normal pressure solve uses this one-sided celerity.
            here = topo['dzph']
            depth = jnp.where(depth > 0, depth, jnp.maximum(here, jnp.roll(here, 1, axis)))
        c2 = GRAVITY * (h + depth)
        # A zero-speed face has zero tangent. Keep sqrt away from zero even
        # on the inactive branch, where its JVP and VJP would divide by zero.
        moving = c2 > 0
        return jnp.where(moving, jnp.sqrt(jnp.where(moving, c2, 1)), 0)

    return speed(hx, topo["dzph_x"], -2), speed(hy, topo["dzph_y"], -1)


def get_vel_vis_by_pres(pres, celerity, vit, ng=3, *, coastal=False):
    """LMARS pressure correction, including the wet masks on both sides."""
    def correction(axis, speed):
        if speed.ndim == pres.ndim - 1:
            speed = speed[:, None]
        c = _band(speed, axis)
        inverse = jnp.where(c != 0, 1 / jnp.where(c != 0, c, 1), 0)
        left, right = _vector_sides(pres, axis, ng, vit if coastal else None)
        wet = _band(vit, axis, -1) * _band(vit, axis)
        return _pad(wet * 0.5 * inverse * (left - right), axis)

    return correction(-2, celerity[0]), correction(-1, celerity[1])


def vector_trans_barotr(ub, vb, h0, a_gct, a_sina, topo, *, sync=None, ng=3, lmars=True,
                        celerity=None):
    """Barotropic velocity transform. Upwind before synchronizing shared edges."""
    sync = Communication.boundary_communication if sync is None else sync
    uct, vct = Remap.to_a_grid(ub, vb, a_gct, a_sina)
    uc, vc = to_cgrid_flux(uct, vct, h0, topo, ng)
    wet = topo["vit"][:, 0]
    if lmars:
        if celerity is None:
            celerity = get_celerity(h0, topo)
        if 'open_x' in topo:
            def correct(c, opened, axis):
                pressure = GRAVITY * limited_jump(h0, wet, axis)
                return jnp.where(opened[:, 0], .5 * pressure / jnp.where(c > 0, c, 1), 0)
            dx = correct(celerity[0], topo['open_x'], -2)
            dy = correct(celerity[1], topo['open_y'], -1)
        else:
            # The reference remap.F90 passes h0 without additional gravity.
            dx, dy = get_vel_vis_by_pres(h0, celerity, wet)
        uc, vc = uc + dx, vc + dy
    ud, vd = to_dgrid(ub, vb, wet, ng, uc=uc, vc=vc, coastal='open_x' in topo)
    uc, vc = sync(uc, vc)
    return uct, vct, uc, ud, vd, vc


def vector_trans(u, v, a_gct, a_sina, topo, *, sync=None, ng=3, pres=None, celerity=None):
    """Three-dimensional transform. Shared edges precede upwinding here."""
    sync = Communication.boundary_communication if sync is None else sync
    uct, vct = Remap.to_a_grid(u, v, a_gct[:, None], a_sina[:, None])
    vit = topo["vit"]
    uc, vc = to_cgrid(uct, vct, vit, 1 if 'open_x' in topo else ng, coastal='open_x' in topo)
    if (pres is None) != (celerity is None):
        raise ValueError("3D LMARS requires both pressure and wave speeds")
    if pres is not None:
        dx, dy = get_vel_vis_by_pres(pres, celerity, vit, coastal='open_x' in topo)
        uc, vc = uc + dx, vc + dy
    uc, vc = sync(uc, vc)
    ud, vd = to_dgrid(u, v, vit, ng, uc=uc, vc=vc, coastal='open_x' in topo)
    return uct, vct, uc, ud, vd, vc


def vertical_sum_unroll(local_shape):
    """Keep the original accumulation order and unroll only the tested layout.

    With two devices each shard owns three C192 faces and three halo cells
    on each side. Five levels per iteration preserved even the zero sign in
    UTF/VTF. Full unrolling changed some signed zeros in the GPU projection.
    """
    padded = 192 + 2 * 3
    return 5 if local_shape == (3, 30, padded, padded) else 1


def vinteg(field, dzp, ohb, vit):
    """Accumulate the depth-weighted mean in Fortran surface-to-bottom order."""
    field, vit = jnp.asarray(field), jnp.asarray(vit)
    dzp = jnp.asarray(dzp, dtype=field.dtype)

    def add(k, total):
        return total + dzp[k] * ohb * field[:, k] * vit[:, k]

    return jax.lax.fori_loop(0, field.shape[1], add, jnp.zeros_like(field[:, 0]),
                             unroll=vertical_sum_unroll(vit.shape))


def updatebybarotr(uu_cx, vv_cy, ub_cx, vb_cy, dzp, topo):
    """Replace each 3D normal velocity's column mean by the barotropic value."""
    vit = topo["vit"]

    def update(field, target, ohb, axis):
        mean = vinteg(field, dzp, ohb, vit)
        here = (..., slice(1, None), slice(None)) if axis == -2 else (..., slice(1, None))
        prev = (..., slice(None, -1), slice(None)) if axis == -2 else (..., slice(None, -1))
        value = (field[here] - mean[here][:, None] + target[here][:, None])
        return jnp.asarray(field).at[here].set(value * vit[here] * vit[prev])

    return (update(uu_cx, ub_cx, topo["ohbt_x"], -2),
            update(vv_cy, vb_cy, topo["ohbt_y"], -1))


def projected_transports(u, v, a_gct, a_sina, ub_cx, vb_cy, dzp, topo, *, sync=None):
    """Match the 3-D transports to the supplied barotropic edge velocities."""
    ut, vt, uc, ud, vd, vc = vector_trans(u, v, a_gct, a_sina, topo, sync=sync)
    uc, vc = updatebybarotr(uc, vc, ub_cx, vb_cy, dzp, topo)
    return ut, vt, uc, ud, vd, vc


def initial_transports(ub, vb, h0, u, v, a_gct, a_sina, dzp, topo, *, sync=None):
    """ocn_diag.input_restart after halo exchange, also used in readyc."""
    baro = vector_trans_barotr(ub, vb, h0, a_gct, a_sina, topo, sync=sync)
    uct, vct, uu_cx, uu_cy, vv_cx, vv_cy = projected_transports(
        u, v, a_gct, a_sina, baro[2], baro[5], dzp, topo, sync=sync)
    return dict(
        ub_ct=baro[0], vb_ct=baro[1], ub_cx=baro[2], ub_cy=baro[3],
        vb_cx=baro[4], vb_cy=baro[5], uct=uct, vct=vct,
        uu_cx=uu_cx, uu_cy=uu_cy, vv_cx=vv_cx, vv_cy=vv_cy, utf=uu_cx, vtf=vv_cy,
    )
