"""Thickness-weighted convective adjustment in LICOM4 convection.F90."""

import jax
import jax.numpy as jnp

from licom.operators.eos import dens


def _column(a, k):
    return jnp.take_along_axis(a, k[:, None], axis=1)[:, 0]


def _mix(t, s, kmt, dzp, to, so, c):
    """Mix the shallowest inversion, expanding downward before upward.

    All columns advance together, with a different block per column.
    A completed block is written once. As in CONV_3 the next search starts
    strictly below its bottom, where the original inversions are unchanged.
    """
    nz = t.shape[1]
    if nz == 1:
        return t, s
    to, so, c, dzp = map(jnp.asarray, (to, so, c, dzp))
    k = jnp.arange(nz, dtype=jnp.int32)[:, None, None]
    ref_t, ref_s = to[1:, None, None], so[1:, None, None]
    rho_a = dens(t[:, :-1] - ref_t, s[:, :-1] - ref_s, c[1:])
    rho_b = dens(t[:, 1:] - ref_t, s[:, 1:] - ref_s, c[1:])
    unstable = (rho_a > rho_b) & (k[1:] < kmt[:, None])
    sentinel = nz - 1
    candidates = jnp.where(unstable, k[:-1], sentinel)
    candidates = jnp.pad(candidates, ((0, 0), (0, 1), (0, 0), (0, 0)), constant_values=sentinel)
    next_pair = jax.lax.associative_scan(jnp.minimum, candidates, axis=1, reverse=True)

    def density(temp, salt, ref):
        # A different reference pressure is required for every column.
        tq = (temp - to[ref]).reshape(-1)
        sq = (salt - so[ref]).reshape(-1)
        return jax.vmap(dens)(tq, sq, c[ref].reshape(-1, 9)).reshape(temp.shape)

    def start(index):
        top = jnp.minimum(index, nz - 2)
        bot = top + 1
        da, db = dzp[top], dzp[bot]
        tsum = _column(t, top) * da + _column(t, bot) * db
        ssum = _column(s, top) * da + _column(s, bot) * db
        return index < sentinel, top, bot, da + db, tsum, ssum

    def expand(state):
        temp, salt, active, top, bot, weight, tsum, ssum = state
        tm, sm = tsum / weight, ssum / weight
        below = jnp.minimum(bot + 1, nz - 1)
        above = jnp.maximum(top - 1, 0)
        down = (bot + 1 < kmt) & (density(tm, sm, below) > _column(rho_b, below - 1))
        rho_prev = density(_column(temp, above), _column(salt, above), top)
        up = ~down & (top > 0) & (rho_prev > density(tm, sm, top))
        grow = active & (down | up)
        done = active & ~grow
        block = done[:, None] & (k >= top[:, None]) & (k <= bot[:, None])
        temp = jnp.where(block, tm[:, None], temp)
        salt = jnp.where(block, sm[:, None], salt)
        new = jnp.where(down, below, above)
        dz = dzp[new]
        expanded = (jnp.where(up, above, top), jnp.where(down, below, bot),
                    weight + dz, tsum + _column(temp, new) * dz,
                    ssum + _column(salt, new) * dz)
        more, *pair = start(_column(next_pair, below))
        continuing = grow | (done & more)
        values = tuple(jnp.where(grow, x, y) for x, y in zip(expanded, pair))
        return temp, salt, continuing, *values

    init = (t, s, *start(next_pair[:, 0]))
    return jax.lax.while_loop(lambda state: jnp.any(state[2]), expand, init)[:2]


def convection(t, s, topo, vertical, *, ext_scalar):
    """Return adjusted T,S after the ice floor and masked halo exchange.

    For the upwind scheme the caller stores this same pair as TB,SB.
    """
    t, s = _mix(t, s, topo["kmt"], vertical["dzp"], vertical["to"],
                vertical["so"], vertical["c"])
    t = jnp.where(t < -1.8, -1.8 * topo["vit"], t)
    return ext_scalar(t, topo["mask"]), ext_scalar(s, topo["mask"])
