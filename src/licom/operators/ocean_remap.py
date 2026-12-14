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


def scalar_edges(scal, boundary_x, boundary_y):
    """polynomial%scalar, using the 2/4/6-point or one-sided coastal codes."""
    def interpolate(flags, axis):
        if flags.ndim == scal.ndim + 1:
            flags = flags[:, 0]
        # Convert the odd y codes to the even x codes. Dry is 30 or 31.
        code = flags[..., 3:-2, 3:-2] + (axis == -1)
        l3, l2, l1, r1, r2, r3 = (
            _band(scal, axis, n, square=True) for n in range(-3, 3)
        )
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


def _vector_sides(a, axis, ng):
    """One value from each adjacent cell on the staggered interface."""
    if ng == 3:
        pos, neg = Poly.vector_ew(a) if axis == -2 else Poly.vector_ns(a)
        return _band(pos, axis, -1), _band(neg, axis)
    left, right = _band(a, axis, -1), _band(a, axis)
    if ng == 1:
        return left, right
    if ng == 2:
        return (
            (-1/6)*_band(a, axis, -2) + (5/6)*left + (1/3)*right,
            (1/3)*left + (5/6)*right - (1/6)*_band(a, axis, 1),
        )
    raise ValueError("ng must be 1, 2 or 3")


def _edge(a, vit, axis, ng, wind=None):
    lo, hi = _vector_sides(a, axis, ng)
    value = (lo + hi) * 0.5 if wind is None else jnp.where(_band(wind, axis) > 0, lo, hi)
    return _pad(value * _band(vit, axis, -1) * _band(vit, axis), axis)


def to_cgrid(uct, vct, vit, ng=3):
    """Normal velocities on the C grid, zero across every dry interface."""
    return _edge(uct, vit, -2, ng), _edge(vct, vit, -1, ng)


def to_cgrid_flux(uct, vct, h0, topo, ng=3):
    """Map depth-weighted transports before scaling by inverse edge depth."""
    depth = h0 + topo["dzph"]
    x, y = to_cgrid(depth * uct, depth * vct, topo["vit"][:, 0], ng)
    return x * topo["ohbt_x"], y * topo["ohbt_y"]


def to_dgrid(u, v, vit, ng=3, *, uc=None, vc=None):
    """Tangential velocities, centered or upwind with the supplied C grid."""
    if (uc is None) != (vc is None):
        raise ValueError("both C-grid velocities are required for upwinding")
    return _edge(u, vit, -1, ng, vc), _edge(v, vit, -2, ng, uc)


def get_celerity(h0, topo):
    """LMARS edge speeds using the surface coastal interpolation codes."""
    hx, hy = scalar_edges(h0, topo["boundary_x"], topo["boundary_y"])

    def speed(h, depth):
        c2 = GRAVITY * (h + depth)
        return jnp.sqrt(jnp.where(c2 >= 0, c2, 0))

    return speed(hx, topo["dzph_x"]), speed(hy, topo["dzph_y"])


def get_vel_vis_by_pres(pres, celerity, vit, ng=3):
    """LMARS pressure correction, including the wet masks on both sides."""
    def correction(axis, speed):
        if speed.ndim == pres.ndim - 1:
            speed = speed[:, None]
        c = _band(speed, axis)
        inverse = jnp.where(c != 0, 1 / jnp.where(c != 0, c, 1), 0)
        left, right = _vector_sides(pres, axis, ng)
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
        # remap.F90 passes h0 to get_vel_vis_by_pres (no additional gravity).
        if celerity is None:
            celerity = get_celerity(h0, topo)
        dx, dy = get_vel_vis_by_pres(h0, celerity, wet)
        uc, vc = uc + dx, vc + dy
    ud, vd = to_dgrid(ub, vb, wet, ng, uc=uc, vc=vc)
    uc, vc = sync(uc, vc)
    return uct, vct, uc, ud, vd, vc


def vector_trans(u, v, a_gct, a_sina, topo, *, sync=None, ng=3, pres=None, celerity=None):
    """Three-dimensional transform. Shared edges precede upwinding here."""
    sync = Communication.boundary_communication if sync is None else sync
    uct, vct = Remap.to_a_grid(u, v, a_gct[:, None], a_sina[:, None])
    vit = topo["vit"]
    uc, vc = to_cgrid(uct, vct, vit, ng)
    if (pres is None) != (celerity is None):
        raise ValueError("3D LMARS requires both pressure and wave speeds")
    if pres is not None:
        dx, dy = get_vel_vis_by_pres(pres, celerity, vit)
        uc, vc = uc + dx, vc + dy
    uc, vc = sync(uc, vc)
    ud, vd = to_dgrid(u, v, vit, ng, uc=uc, vc=vc)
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
