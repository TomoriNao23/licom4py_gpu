"""Real-ocean masks, coastal stencil flags and depths from LICOM4 topo_init."""

import jax
import jax.numpy as jnp


def _boundary_flags(wet, *, along_i, wet_boundaries=False):
    """Classify the two sides of each face and the stencil available there."""
    # Fortran evaluates isd+3:ied-2 and jsd+3:jed-2, including the high faces.
    def at(offset):
        span = slice(3 + offset, wet.shape[-2 if along_i else -1] - 2 + offset)
        if along_i:
            return wet[..., span, 3:-2]
        return wet[..., 3:-2, span]

    left3, left2, left, right, right2, right3 = map(at, range(-3, 3))
    # In ocn_base.F90 the one-sided y code 25 tests vit(i-3,j,k).
    # The two-sided y code 5 tests vit(i,j-3,k) as usual.
    last_left = left3 if along_i or wet_boundaries else wet[..., :-5, 3:-2]
    base = 2 if along_i else 1
    both = jnp.where(left2 & right2, jnp.where(left3 & right3, 4, 2), 0)
    only_right = jnp.where(right2, jnp.where(right3, 4, 2), 0)
    only_left = jnp.where(left2, jnp.where(last_left, 4, 2), 0)
    flags = jnp.where(
        right,
        jnp.where(left, base + both, base + 10 + only_right),
        jnp.where(left, base + 20 + only_left, 30 if along_i else 31),
    )
    return jnp.pad(flags.astype(jnp.int32), ((0, 0), (0, 0), (3, 2), (3, 2)))


def _inverse_depth(depth):
    wet = depth > 0
    return jnp.where(wet, 1 / jnp.where(wet, depth, 1), 0)


def build_topography(kmt, dzp, c_dx, d_dy, update_domain, ext_scalar, *, wet_boundaries=False):
    """Initialize a real-ocean tile batch with three halo cells per side.

    kmt has shape (tile, i, j), dzp is a layer thickness vector. Metrics
    may retain the final staggered face. Callbacks return same-shape arrays
    and operate on the last two axes of (tile, [level,] i, j) fields.
    """
    kmt = jnp.asarray(kmt, dtype=jnp.int32)
    dzp = jnp.asarray(dzp)
    if kmt.ndim != 3 or min(kmt.shape[-2:]) < 7:
        raise ValueError("kmt needs shape (tile, i, j) with three halo cells per side")
    if dzp.ndim != 1 or dzp.size == 0:
        raise ValueError("dzp must be a nonempty vector of layer thicknesses")
    if not jnp.issubdtype(dzp.dtype, jnp.floating):
        dzp = dzp.astype(float)
    c_dx, d_dy = jnp.asarray(c_dx), jnp.asarray(d_dy)
    tiles, ni, nj = kmt.shape
    if c_dx.shape not in (kmt.shape, (tiles, ni + 1, nj)):
        raise ValueError("c_dx must match kmt with an optional extra i face")
    if d_dy.shape not in (kmt.shape, (tiles, ni, nj + 1)):
        raise ValueError("d_dy must match kmt with an optional extra j face")
    c_dx, d_dy = c_dx[:, :ni, :], d_dy[:, :, :nj]

    # Preserve single-level cells. Levels 2 through 5 all become 5.
    kmt = jnp.where((kmt > 1) & (kmt <= 5), 5, kmt)
    layers = jnp.arange(1, dzp.size + 1, dtype=jnp.int32)
    raw = (layers[None, :, None, None] <= kmt[:, None]).astype(dzp.dtype)
    mask = update_domain(raw)
    vit = (ext_scalar(raw) >= 0.5).astype(dzp.dtype)
    # The first halo lines, including their intersections, use the direct copy.
    i, j = jnp.arange(ni)[:, None], jnp.arange(nj)[None, :]
    first = (i == 2) | (i == ni - 3) | (j == 2) | (j == nj - 3)
    if wet_boundaries:
        # A signed fourth-order extrapolation of a binary field can create
        # a disconnected bottom layer. Use actual donor support at vertices.
        vertex = ((i < 3) | (i >= ni-3)) & ((j < 3) | (j >= nj-3))
        donors = ext_scalar(raw, wet_mask=mask) >= 0.5
        vit = jnp.where(vertex, donors, vit)
    vit = jnp.where(first, mask, vit)
    if wet_boundaries:
        vit = jax.lax.associative_scan(jnp.minimum, vit, axis=1)
    kmt = jnp.sum(vit >= 0.5, axis=1, dtype=jnp.int32)
    wet = vit == 1

    # Match the order of the Fortran surface-to-bottom sum.
    dzph = jax.lax.fori_loop(
        0, dzp.size, lambda k, h: h + vit[:, k] * dzp[k], jnp.zeros_like(vit[:, 0])
    )
    dzph = jnp.where(dzph > 0, dzph, 0)
    surface = mask[:, 0]

    def edge_depth(neighbor):
        inner = jnp.minimum(dzph[:, 1:, 1:], neighbor)
        padded = jnp.zeros_like(dzph).at[:, 1:, 1:].set(inner)
        # topo_init recomputes all but the first row and column after exchange.
        depth = ext_scalar(padded, surface).at[:, 1:, 1:].set(inner)
        # Fortran leaves these two outer lines undefined for inverse depths.
        inverse = jnp.zeros_like(dzph).at[:, 1:, 1:].set(_inverse_depth(inner))
        return depth, inverse

    dzph_x, ohbt_x = edge_depth(dzph[:, :-1, 1:])
    dzph_y, ohbt_y = edge_depth(dzph[:, 1:, :-1])
    if wet_boundaries:
        # A vertical land wall is not a seafloor slope towards zero depth.
        # Use the two enclosing face spacings between two wet neighbours.
        centre = dzph[:, 1:-1, 1:-1]

        def slope(lo, hi, dlo, dhi):
            backward = jnp.where(lo > 0, (centre - lo) / dlo, 0)
            forward = jnp.where(hi > 0, (hi - centre) / dhi, 0)
            d = jnp.where((lo > 0) & (hi > 0), (hi-lo)/(dlo+dhi), backward + forward)
            return jnp.where(centre > 0, d, 0)

        hbx = slope(dzph[:, :-2, 1:-1], dzph[:, 2:, 1:-1],
                    c_dx[:, 1:-1, 1:-1], c_dx[:, 2:, 1:-1])
        hby = slope(dzph[:, 1:-1, :-2], dzph[:, 1:-1, 2:],
                    d_dy[:, 1:-1, 1:-1], d_dy[:, 1:-1, 2:])
    else:
        dx = c_dx[:, 1:-1, 1:-1] + c_dx[:, :-2, 1:-1]
        dy = d_dy[:, 1:-1, 2:] + d_dy[:, 1:-1, 1:-1]
        hbx = (dzph[:, 2:, 1:-1] - dzph[:, :-2, 1:-1]) / dx
        hby = (dzph[:, 1:-1, 2:] - dzph[:, 1:-1, :-2]) / dy
    pad = ((0, 0), (1, 1), (1, 1))
    # Optional face masks also select the wet-stencil path at trace time.
    # A C face with index i separates the cells i-1 and i.
    faces = {}
    if wet_boundaries:
        faces = dict(open_x=wet & jnp.roll(wet, 1, -2), open_y=wet & jnp.roll(wet, 1, -1))
    return dict(
        **faces,
        kmt=kmt,
        vit=vit,
        mask=mask,
        boundary_x=_boundary_flags(wet, along_i=True, wet_boundaries=wet_boundaries),
        boundary_y=_boundary_flags(wet, along_i=False, wet_boundaries=wet_boundaries),
        dzph=dzph,
        dzph_x=dzph_x,
        dzph_y=dzph_y,
        ohbt=_inverse_depth(dzph),
        ohbt_x=ohbt_x,
        ohbt_y=ohbt_y,
        hbx=ext_scalar(jnp.pad(hbx, pad), surface),
        hby=ext_scalar(jnp.pad(hby, pad), surface),
    )
