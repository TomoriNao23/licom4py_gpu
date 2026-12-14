"""
File: schedule.py
Description: Global scheduling system for LICOM model execution.
    Owns the SPMD JIT compilation, state/const field declarations,
    and executes the simulation loop via JAX fori_loop.

    The model stays on device. The host dispatches the same executable up to
    each requested sample and enqueues transfers of the selected local shards.

Author: Chtholly <mengleshan@mail.iap.ac.cn>
Created: 2025-09-03
Updated: 2026-05-14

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
from licom.duogrid import Dg
from licom.kernel import GPU_Mesh, auto_pack, auto_unpack, make_spmd_jit
from licom.mymodule.output import OutputPlan
from licom.mymodule.pipeline import SnapshotPipeline
from licom.readnamelist import Namelist, Timer

if TYPE_CHECKING:
    # Local application imports
    from licom.momentum import Momentum


# =====================================================================
# Global State & Const Field Declarations
# =====================================================================
#
# STATE_KEYS:   mutable fields, both input and output of the JIT graph.
# CONST_SOURCES: read-only fields. (source_object, attribute_name)
#                source_object=None → read from the momentum instance.
#
# When adding baroclinic / tracer modules, extend these tuples:
#   STATE_KEYS += ("ua", "va", "uap", "vap", ...)
#   CONST_SOURCES += ((Dg, "new_grid_field"), ...)
# =====================================================================

STATE_KEYS = (
    # --- Barotropic core state (0 ~ 15) ---
    "h0",
    "h0p",
    "ub",
    "vb",
    "ubp",
    "vbp",
    "celerity_x",
    "celerity_y",
    "ub_ct",
    "vb_ct",
    "ub_cx",
    "ub_cy",
    "vb_cx",
    "vb_cy",
    "advx",
    "advy",
    # --- Cross-module coupling fields (barotropic reads / baroclinic writes) ---
    "pax",
    "pxb",
    "whx",
    "pay",
    "pyb",
    "why",
    "wgp",
    # --- Baroclinic state (TODO) ---
    # "ua", "va", "uap", "vap",
    # --- Tracer state (TODO) ---
    # "temp", "salt", ...
)

# Consts: truly immutable grid geometry from Dg (never modified by any module)
CONST_SOURCES = (
    # --- Grid geometry ---
    (Dg, "dzph_x"),
    (Dg, "dzph_y"),
    (Dg, "rdx"),
    (Dg, "rdy"),
    (Dg, "a_f"),
    # --- Cube remapping / vector transform arrays ---
    (Dg, "k2e_coef"),
    (Dg, "loc_i_local"),
    (Dg, "loc_j_local"),
    (Dg, "a_c2l"),
    (Dg, "a_l2c"),
    (Dg, "inner"),
    (Dg, "outer"),
    # --- AGrid / Remap operator arrays ---
    (Dg, "a_gct"),
    (Dg, "a_sina"),
    (Dg, "rda"),
    (Dg, "c_dy"),
    (Dg, "d_dx"),
    (Dg, "dzph"),  # Cell-centred still-water depth for transport reconstruction
)

# Slice boundaries for bc_body field isolation
N_BAROTR_STATE = 23    # state[0:23]   → barotropic (16 core + 7 coupling)
N_BAROTR_CONSTS = 18   # consts[0:18]  → barotropic grid and operator arrays
# N_BCLINIC_STATE = ?   # state[23:23+?] → baroclinic (TODO)
# N_BCLINIC_CONSTS = ?  # consts[18:18+?] → baroclinic (TODO)


# =====================================================================
# Schedule-Level Core Factory
# =====================================================================


def _make_schedule_core(rk_type_barotr):
    """
    Factory: builds and returns the pure computation kernel for the schedule.
    The returned function wraps `chunk_size` baroclinic steps in a single
    JAX fori_loop, each step containing barotropic + (future) baroclinic + tracer.

    This function is called ONCE at configure() time. The returned kernel is
    then compiled via make_spmd_jit into a single SPMD JIT function.
    """
    # Deferred import to avoid circular dependency at module load time
    from licom.momentum.barotr import _barotr_rk2_core, _barotr_rk3_core

    rk_core = _barotr_rk2_core if rk_type_barotr == 2 else _barotr_rk3_core

    # Bind mesh layout as Python constants (never changes during simulation)
    px = GPU_Mesh.mesh.shape["x"]
    py = GPU_Mesh.mesh.shape["y"]

    def schedule_core(state, consts, chunk_size, nbb, dtb):
        """
        Pure function: chunk_size baroclinic steps, each containing:
          1. Barotropic: nbb sub-steps via fori_loop (RK2/RK3)
          2. Baroclinic: (TODO)
          3. Tracer:     (TODO)

        Each core receives only its own slice of (state, consts).
        XLA optimizes untouched fields as identity — zero overhead.
        """
        # Slice boundaries (update when adding new modules)
        n_s_bt = N_BAROTR_STATE                         # 正压 state 字段数
        n_c_bt = N_BAROTR_CONSTS                        # 正压 consts 字段数
        # n_s_bc = N_BCLINIC_STATE                      # 斜压 state (TODO)
        # n_c_bc = N_BCLINIC_CONSTS                     # 斜压 consts (TODO)

        barotr_consts = consts[:n_c_bt]
        # bclinic_consts = consts[n_c_bt:n_c_bt+n_c_bc]  # (TODO)

        def bc_body(i, s):
            # ── Step 1: Barotropic ───────────────────────
            barotr_s = s[:n_s_bt]
            barotr_s = rk_core(barotr_s, barotr_consts, nbb, dtb, px, py)
            s = barotr_s + s[n_s_bt:]  # preserve extra fields

            # ── Step 2: Baroclinic (TODO) ────────────────
            # bclinic_s = s[n_s_bt:n_s_bt+n_s_bc]
            # bclinic_s = bclinic_core(bclinic_s, bclinic_consts)
            # s = s[:n_s_bt] + bclinic_s + s[n_s_bt+n_s_bc:]

            # ── Step 3: Tracer (TODO) ────────────────────
            # tracer_s = s[n_s_bt+n_s_bc:]
            # tracer_s = lax.cond(
            #     i % tracer_interval == 0,
            #     lambda t: tracer_core(t, tracer_consts),
            #     lambda t: t,
            #     tracer_s,
            # )
            # s = s[:n_s_bt+n_s_bc] + tracer_s

            return s

        if chunk_size == 1:
            return bc_body(0, state)
        return jax.lax.fori_loop(0, chunk_size, bc_body, state)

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
    def integrate(state, consts, steps):
        def advance_block(_, carry):
            return core(carry, consts, 1, block, dtb)

        if common_count == 1:
            state = advance_block(0, state)
        elif block == 1:
            return core(state, consts, 1, steps, dtb)
        else:
            count = steps // block if common_count is None else common_count
            state = jax.lax.fori_loop(0, count, advance_block, state)
        if has_tail:
            state = core(state, consts, 1, steps % block, dtb)
        return state
    return integrate


class Schedule:
    @classmethod
    def configure(cls, namelist: Namelist, momentum: Momentum, routines: list = None):
        cls._namelist = namelist
        cls._plan = OutputPlan(namelist, STATE_KEYS)
        cls.current_time = Timer(namelist._start_datetime, namelist.barotropic_dt)
        cls.total_baroclinic_steps = namelist._total_baroclinic_steps
        cls.routines = ["barotropic", "baroclinic", "tracer"] if routines is None else routines
        cls._nbb = momentum.nbb
        cls._dtb = momentum.dtb
        cls._state, cls._consts = auto_pack(momentum, STATE_KEYS, CONST_SOURCES)
        core = _make_schedule_core(momentum.rk_barotr)
        dtb = momentum.dtb

        # The active model advances only the barotropic RK system. Substeps
        # can therefore be observed even inside a nominal baroclinic interval.
        @lru_cache(maxsize=3)
        def for_layout(block, common_count, has_tail):
            integrate = _make_integrator(core, dtb, block, common_count, has_tail)
            return make_spmd_jit(
                integrate, cls._state, cls._consts, static_argnums=(), replicated_args=1
            )

        cls._integrator_for = staticmethod(for_layout)
        with GPU_Mesh.mesh:
            # Existing standalone transport probes lower this static signature.
            # JIT is lazy; normal model runs use only _integrate.
            cls._jit_fn = make_spmd_jit(core, cls._state, cls._consts, static_argnums=(2, 3, 4))

    @classmethod
    def _submit(cls, pipeline, prefix=None, event=None):
        keys = cls._plan.variables if event is not None else ()
        label = None
        if prefix is not None:
            keys = (*keys, "h0", "ub", "vb")
            stamp = cls.current_time.prev_dt
            fmt = "%Y-%m-%d-%H:%M:%S" if stamp.minute or stamp.second else "%Y-%m-%d-%H"
            label = f"{prefix}: {stamp.strftime(fmt)}"
        fields = {key: cls._state[STATE_KEYS.index(key)] for key in dict.fromkeys(keys)}
        pipeline.submit(fields, diag_label=label, event=event)

    @classmethod
    def run(cls, momentum: Momentum) -> None:
        """Dispatch the single selected executable and queue bounded host work."""
        namelist = cls._namelist
        timed = _step_limit("LICOM_TIMING_STEPS")
        fixed = _step_limit("LICOM_CHUNK_STEPS")
        # Both environment options are expressed in baroclinic steps.
        chunk = min((fixed or cls.total_baroclinic_steps) * cls._nbb,
                    (timed or cls.total_baroclinic_steps) * cls._nbb, np.iinfo(np.int32).max)
        replicated = NamedSharding(GPU_Mesh.mesh, PartitionSpec())

        @lru_cache(maxsize=8)
        def step_operand(n):
            return jax.make_array_from_callback((), replicated, lambda _: np.int32(n))

        multi = jax.process_count() > 1
        start = 0
        with GPU_Mesh.mesh, SnapshotPipeline(namelist, cls._plan) as pipeline:
            layout = _loop_layout(namelist, cls._plan, chunk)
            cls._integrate = cls._integrator_for(*layout)
            cls._submit(pipeline, "Initial time")
            for end, diagnose, event in _events(namelist, cls._plan, chunk):
                n = end - start
                steps = step_operand(n)
                if timed:
                    pipeline.flush()
                    jax.block_until_ready((cls._state, cls._consts, steps))
                    if multi:
                        multihost_utils.sync_global_devices("licom_timing_start")
                    started = time.perf_counter()

                cls._state = cls._integrate(cls._state, cls._consts, steps)

                if timed:
                    jax.block_until_ready(cls._state)
                    elapsed = time.perf_counter() - started
                    if multi:
                        elapsed = np.max(multihost_utils.process_allgather(np.float64(elapsed)))
                    if jax.process_index() == 0:
                        phase = "first" if start == 0 else "warm"
                        print(f"LICOM timing phase={phase} baroclinic_steps={n / cls._nbb:g} "
                              f"barotropic_steps={n} seconds={elapsed:.6f}", flush=True)

                cls.current_time.advance(n)
                if diagnose or event is not None:
                    prefix = None
                    if diagnose:
                        prefix = "Time" if namelist.diag_freq and namelist.diag_freq > 0 else "Final time"
                    cls._submit(pipeline, prefix, event)
                start = end
            jax.block_until_ready(cls._state)
        auto_unpack(momentum, STATE_KEYS, cls._state)
