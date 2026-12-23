"""Numerically check C/D transverse edge exchange across both cuts on all six faces.

The seed is fixed. Populate the reference face with random, finite velocities on
wet cells and nonuniform oblique metrics. Each internal C/D strip is then zeroed
in the transverse direction only, as though the most recent tendency had not
refreshed that halo. Check both the 2-D and 3-D operators on a 6-by-2-by-2 CPU mesh.
This tests the JAX exchange path on internal cuts.
"""
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, PartitionSpec as P
import numpy as np
from licom.kernel import Communication
from licom.operators.viscosity import momentum_viscosity
from experiments.c1536 import bridge
from jax.experimental.shard_map import shard_map


H = 3
NI, NJ = 16, 20
RATES = dict(dtc=100., div_r=1/200, vort_r=1/200)


def pack(a):
    """Make two overlapped parts in each horizontal direction."""
    full_i = np.concatenate([a[..., i:i+NI+2*H, :] for i in (0, NI)], axis=-2)
    return np.concatenate([full_i[..., j:j+NJ+2*H] for j in (0, NJ)], axis=-1)


def spec(a):
    return P("tile", *[None]*(a.ndim-3), "y", "x")


def calculate(operator, velocities, grid, kmt):
    result = operator(*velocities, grid, kmt=kmt, **RATES)
    return tuple(a[..., H:-H, H:-H] for a in result)


def block(velocities, grid, kmt):
    x, y = jax.lax.axis_index("x"), jax.lax.axis_index("y")
    i, j = jnp.indices((NI+2*H, NJ+2*H))
    stale_x = jnp.where(x == 0, j >= NJ+H, j < H)
    stale_y = jnp.where(y == 0, i >= NI+H, i < H)
    # u, v, ut and vt have valid halos. uc and vd need x, ud and vc need y.
    stale = list(velocities)
    for k, mask in zip((4, 5, 6, 7), (stale_x, stale_y, stale_x, stale_y)):
        stale[k] = jnp.where(mask, 0., velocities[k])
    return (calculate(bridge.split_viscosity, stale, grid, kmt),
            calculate(momentum_viscosity, stale, grid, kmt))


def main():
    assert jax.default_backend() == "cpu" and jax.config.x64_enabled
    mesh = Mesh(np.array(jax.devices()).reshape(6, 2, 2), ("tile", "x", "y"))
    Communication.mesh = mesh
    Communication.halo = H
    shape = (6, 2*NI+2*H, 2*NJ+2*H)
    rng = np.random.default_rng(152)
    dx, dy = [(1 + .25*rng.random(shape))*3750 for _ in range(2)]
    c = rng.uniform(-.28, .28, shape)
    s = np.sqrt(1 - c*c)
    grid = dict(a_dx=dx, a_dy=dy, b_dx=dx, b_dy=dy, rdx=1/dx, rdy=1/dy,
                rdc=1/(dx*dy*s), rdd=1/(dx*dy*s), a_cosa=c, a_sina=s)
    kmt = rng.choice([0, 1, 2, 3], shape, p=[.15, .15, .1, .6])
    print("C/D halo test, CPU FP64, 6x2x2 blocks, 32x40 faces, halo=3, div=vort=1/200")
    for levels in (1, 3):
        wet = kmt >= 1 if levels == 1 else kmt[:, None] >= np.arange(1, levels+1)[:, None, None]
        velocities = tuple(rng.normal(size=wet.shape)*wet for _ in range(8))
        args = velocities, grid, kmt
        reference = calculate(momentum_viscosity, *args)
        outputs = tuple(spec(v) for v in reference)
        run = jax.jit(shard_map(block, mesh=mesh, in_specs=jax.tree.map(spec, args),
                                    out_specs=(outputs, outputs)))
        actual, stale = run(*jax.tree.map(pack, args))
        error, control = [np.max(np.abs(np.asarray(a)-np.asarray(reference))) for a in (actual, stale)]
        np.testing.assert_allclose(actual, reference, rtol=3e-13, atol=2e-15, equal_nan=False)
        assert np.isfinite(control) and control > 1e-8, "negative control did not expose a stale halo"
        print(f"PASS {levels} level(s), max |difference| (m/s^2): refreshed={error:.6e}, stale={control:.6e}")


if __name__ == "__main__":
    main()
