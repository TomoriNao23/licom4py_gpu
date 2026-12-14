"""Optional, clock-aware integration of complete offline LICOM4 intervals.

The resident path keeps the model's existing compiled stage boundaries.
The loop path additionally compiles all stages into a device time loop.
Both paths use the same physics, forcing and clock as the reference driver.

Updated: 2026-12-14. Only batching and device placement are specific to this module.
"""
from datetime import timedelta
import operator

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding, PartitionSpec as P

from licom.kernel import Communication
from licom.ocean_step import advance_interval as _interval, advance_steps


def _time_loop(model):
    def run(state, forcing, topo, vertical, grid, count):
        def body(i, carry):
            old, bad = carry
            new, ok = _interval(model, old, forcing, topo, vertical, grid)
            return new, jnp.where((bad == 0) & ~ok, i + 1, bad)

        return jax.lax.fori_loop(jnp.int32(0), count, body, (state, jnp.int32(0)))
    return run


class OceanStepper:
    """Keep immutable inputs resident and synchronize only at batch or day ends.

    Construct after OceanModel initializes its mesh. Use the same model for
    snapshots and output. Each successful advance updates its state and clock.
    A failed batch leaves the model at the last successful batch boundary.
    """
    def __init__(self, model, *, mode='resident'):
        if mode not in ('resident', 'loop'):
            raise ValueError('mode must be resident or loop')
        day = timedelta(days=1)
        if model.dt <= timedelta(0) or day % model.dt:
            raise ValueError('the ocean timestep must divide a day')
        self.model = model
        self.mode = mode
        self.mesh = Communication.mesh
        if self.mesh is None:
            raise RuntimeError('initialize the ocean model before its stepper')
        tiles = NamedSharding(self.mesh, P('tile') if self.mesh.size > 1 else P())
        shared = NamedSharding(self.mesh, P())

        def put(x):
            return jax.device_put(x, tiles if np.ndim(x) >= 3 else shared)

        self.grid = jax.tree.map(put, model.grid)
        self.vertical = jax.tree.map(put, model.vertical)
        # Reset history on the device. Keep the original distributed
        # counter placement so the first step of a new day reuses its JIT.
        self._zero = jax.device_put(np.int32(0), shared)
        self._loop = jax.jit(_time_loop(model)) if mode == 'loop' else None

    def _batch(self, state, forcing, count):
        model = self.model
        args = (forcing, model.topo, self.vertical, self.grid)
        if self._loop is None:
            checks = []
            for _ in range(count):
                state, ok = _interval(model, state, *args)
                checks.append(ok)
            failures = np.flatnonzero(~np.asarray(jax.device_get(checks), dtype=bool))
            bad = int(failures[0]) + 1 if failures.size else 0
        else:
            state, first_bad = self._loop(state, *args, np.int32(count))
            bad = int(first_bad)
        if bad:
            raise FloatingPointError(f'nonfinite ocean state at interval {model.step + bad}')
        return state

    def advance(self, steps=1):
        """Advance a positive number of full baroclinic/tracer intervals."""
        steps = operator.index(steps)
        if steps < 1:
            raise ValueError('steps must be positive')
        if Communication.mesh is not self.mesh:
            raise RuntimeError('the active communication mesh changed')
        return advance_steps(self.model, steps, self._batch, zero=self._zero)
