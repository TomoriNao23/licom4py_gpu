"""
File: schedule.py
Description: Dispatch W92 barotropic integration and scheduled output.
    The coupled ocean uses ocean_step.advance_interval.

    The model stays on device. The host dispatches the same executable up to
    each requested sample and enqueues transfers of the selected local shards.

Author: Chtholly <mengleshan@mail.iap.ac.cn>
Created: 2025-09-03
Updated: 2026-12-15

REVISION HISTORY:
    03/09/2025 - Initial implementation of Schedule class
    07/01/2026 - Refactored execution strategy for performance optimization
    19/03/2026 - Refactor imports to package-level paths
    13/04/2026 - Lifted SPMD compilation to Schedule; Python loop → JAX fori_loop
    14/05/2026 - Using async to print global diagnostics and future IO
"""

from __future__ import annotations

# Standard library imports
import math
import os
import time
from collections import Counter
from functools import lru_cache
from typing import TYPE_CHECKING

# Third-party imports
import jax
import numpy as np
from jax.experimental import multihost_utils
from jax.sharding import NamedSharding, PartitionSpec

# Local application imports
from licom.kernel import GPU_Mesh, make_spmd_jit
from licom.mymodule.diag import DIAGNOSTIC_FIELDS
from licom.mymodule.output import OutputPlan
from licom.operators.viscosity import bind_viscosity
from licom.mymodule.pipeline import SnapshotPipeline
from licom.readnamelist import Namelist, Timer

if TYPE_CHECKING:
    # Local application imports
    from licom.momentum import Momentum


def _make_schedule_core(rk_type_barotr, viscosity=None):
    """Bind the W92 RK scheme and mesh once, before tracing the integrator."""
    from licom.momentum.barotr import _barotr_rk2_core, _barotr_rk3_core

    rk_core = {2: _barotr_rk2_core, 3: _barotr_rk3_core}[rk_type_barotr]
    px, py = GPU_Mesh.mesh.shape["x"], GPU_Mesh.mesh.shape["y"]

    def schedule_core(state, grid, chunk_size, nbb, dtb):
        def advance(_, carry):
            return rk_core(carry, grid, nbb, dtb, px, py, viscosity=viscosity)

        if chunk_size == 1:
            return advance(0, state)
        return jax.lax.fori_loop(0, chunk_size, advance, state)

    return schedule_core


def _diagnostic_steps(total, dt, hours):
    """Use the last integrated substep at each elapsed diagnostic hour."""
    previous = 0
    if hours and hours > 0:
        for second in range(hours * 3600, total * dt, hours * 3600):
            step = second // dt
            if step > previous:
                yield step
                previous = step
    yield total


def _step_limit(name):
    value = os.environ.get(name)
    if value is None:
        return None
    try:
        limit = int(value)
    except ValueError:
        raise ValueError(f"{name} must be a positive integer") from None
    if limit < 1:
        raise ValueError(f"{name} must be a positive integer")
    return limit


def _events(namelist, plan, chunk):
    """Merge sample, diagnostic and dispatch limits without buffering a calendar."""
    total = namelist._total_barotropic_steps
    diagnostics = _diagnostic_steps(total, namelist.barotropic_dt, namelist.diag_freq)
    outputs = iter(plan.events())
    diag = next(diagnostics)
    output_step, event = next(outputs, (total + 1, None))
    start = 0
    while start < total:
        end = min(start + chunk, diag, output_step)
        yield end, end == diag, event if end == output_step else None
        if end == diag:
            diag = next(diagnostics, total + 1)
        if end == output_step:
            output_step, event = next(outputs, (total + 1, None))
        start = end


def _loop_layout(namelist, plan, chunk):
    """Choose one RK loop layout for all the dispatch lengths in this run.

    On CUDA a runtime-controlled while loop can read its predicate back to
    the host on every iteration. Use a constant trip count for the common
    runs of RK steps. Only block counts and any short tail need a predicate.
    """
    lengths = Counter()
    start = 0
    for end, _, _ in _events(namelist, plan, namelist._total_barotropic_steps):
        whole, tail = divmod(end - start, chunk)
        if whole:
            lengths[chunk] += whole
        if tail:
            lengths[tail] += 1
        start = end
    if len(lengths) == 1:
        return next(iter(lengths)), 1, False

    candidates = set(lengths) | {math.gcd(*lengths)}

    def control_iterations(block):
        return sum((n // block + n % block) * occurrences for n, occurrences in lengths.items())

    block = min(candidates, key=lambda b: (control_iterations(b), b))
    counts = {n // block for n in lengths}
    common_count = counts.pop() if len(counts) == 1 else None
    return block, common_count, any(n % block for n in lengths)


def _make_integrator(core, dtb, block, common_count, has_tail):
    def integrate(state, grid, steps):
        def advance_block(_, carry):
            return core(carry, grid, 1, block, dtb)

        if common_count == 1:
            state = advance_block(0, state)
        elif block == 1:
            return core(state, grid, 1, steps, dtb)
        else:
            count = steps // block if common_count is None else common_count
            state = jax.lax.fori_loop(0, count, advance_block, state)
        if has_tail:
            state = core(state, grid, 1, steps % block, dtb)
        return state
    return integrate


class Schedule:
    """Advance the model's named state and submit only the requested snapshots."""

    def __init__(self, namelist: Namelist, momentum: Momentum):
        self.model = momentum
        self._namelist = namelist
        self._plan = OutputPlan(namelist, momentum.state)
        self.current_time = Timer(namelist._start_datetime, namelist.barotropic_dt)
        self.total_baroclinic_steps = namelist._total_baroclinic_steps
        # Dispatch blocks vary with output times. Keep the physical dtc fixed.
        viscosity = bind_viscosity(namelist.baroclinic_dt, namelist.viscosity_rates)
        core = _make_schedule_core(momentum.rk_barotr, viscosity)

        @lru_cache(maxsize=3)
        def for_layout(block, common_count, has_tail):
            integrate = _make_integrator(core, momentum.dtb, block, common_count, has_tail)
            return make_spmd_jit(
                integrate, momentum.state, momentum.grid, static_argnums=(), replicated_args=1
            )

        self._integrator_for = for_layout
        with GPU_Mesh.mesh:
            # The static signature remains available for transport probes.
            self._jit_fn = make_spmd_jit(core, momentum.state, momentum.grid, static_argnums=(2, 3, 4))

    def _submit(self, pipeline, prefix=None, event=None):
        keys = self._plan.variables if event is not None else ()
        label = None
        if prefix is not None:
            keys = (*keys, *DIAGNOSTIC_FIELDS)
            stamp = self.current_time.prev_dt
            fmt = "%Y-%m-%d-%H:%M:%S" if stamp.minute or stamp.second else "%Y-%m-%d-%H"
            label = f"{prefix}: {stamp.strftime(fmt)}"
        fields = {key: self.model.state[key] for key in dict.fromkeys(keys)}
        pipeline.submit(fields, diag_label=label, event=event)

    def run(self) -> None:
        """Dispatch the single selected executable and queue bounded host work."""
        namelist = self._namelist
        timed = _step_limit("LICOM_TIMING_STEPS")
        fixed = _step_limit("LICOM_CHUNK_STEPS")
        # Both environment options are expressed in baroclinic steps.
        chunk = min((fixed or self.total_baroclinic_steps) * self.model.nbb,
                    (timed or self.total_baroclinic_steps) * self.model.nbb, np.iinfo(np.int32).max)
        replicated = NamedSharding(GPU_Mesh.mesh, PartitionSpec())

        @lru_cache(maxsize=8)
        def step_operand(n):
            return jax.make_array_from_callback((), replicated, lambda _: np.int32(n))

        multi = jax.process_count() > 1
        start = 0
        with GPU_Mesh.mesh, SnapshotPipeline(namelist, self._plan) as pipeline:
            layout = _loop_layout(namelist, self._plan, chunk)
            self._integrate = self._integrator_for(*layout)
            self._submit(pipeline, "Initial time")
            for end, diagnose, event in _events(namelist, self._plan, chunk):
                n = end - start
                steps = step_operand(n)
                if timed:
                    pipeline.flush()
                    jax.block_until_ready((self.model.state, self.model.grid, steps))
                    if multi:
                        multihost_utils.sync_global_devices("licom_timing_start")
                    started = time.perf_counter()

                self.model.state = self._integrate(self.model.state, self.model.grid, steps)

                if timed:
                    jax.block_until_ready(self.model.state)
                    elapsed = time.perf_counter() - started
                    if multi:
                        elapsed = np.max(multihost_utils.process_allgather(np.float64(elapsed)))
                    if jax.process_index() == 0:
                        phase = "first" if start == 0 else "warm"
                        print(f"LICOM timing phase={phase} baroclinic_steps={n / self.model.nbb:g} "
                              f"barotropic_steps={n} seconds={elapsed:.6f}", flush=True)

                self.current_time.advance(n)
                if diagnose or event is not None:
                    prefix = None
                    if diagnose:
                        prefix = "Time" if namelist.diag_freq and namelist.diag_freq > 0 else "Final time"
                    self._submit(pipeline, prefix, event)
                start = end
            jax.block_until_ready(self.model.state)
