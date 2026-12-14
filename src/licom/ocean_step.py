"""Shared LICOM4 physics order and calendar for single steps and device batches.

Updated: 2026-12-15. Initialization and day changes use the same history reset.
"""
from datetime import timedelta

import numpy as np


def advance_interval(model, old, forcing, topo, vertical, grid):
    """Compute one coupled step without modifying the input state or clock."""
    rt = model._rt(old, forcing, topo, vertical, grid)
    mix = model._mix(old, rt, forcing, topo, vertical, grid)
    rc = model._rc(old, forcing, mix.akmt, topo, vertical, grid)
    # Baroclinic projection needs the just-computed barotropic fluxes.
    # Temperature and salinity use the resulting transport, then convection.
    full = {**old, **rt, **rc}
    full.update(model._bt(full, topo, grid))
    full.update(model._bc(full, forcing, topo, vertical, grid))
    ts = model._ts(full, mix, forcing, topo, vertical, grid)
    t, s = model._adjust(ts['t'], ts['s'], topo, vertical, grid)
    full.update(t=t, s=s, tb=t, sb=s, ist=ts['ist'])
    ok = model._finite(t, s, full['u'], full['v'], full['h0'], full['ub'], full['vb'])
    # The initialized state defines the carry. Transient tendencies stay local.
    return {k: full[k] for k in old}, ok


def midnight(state, zero=np.int32(0)):
    """Initialize the history at a day boundary, retaining any existing transports."""
    return dict(state, isb=zero, isc=zero, ist=zero,
                up=state['u'], vp=state['v'], tb=state['t'], sb=state['s'],
                h0p=state['h0'], h0f=state['h0'], h0bf=state['h0'],
                ubp=state['ub'], vbp=state['vb'])


def advance_steps(model, steps, batch, *, zero=np.int32(0)):
    """Run checked batches, publishing state, forcing and clock only on success.

    A batch never crosses midnight. On failure the previous successful day
    is retained, including the forcing that was actually used to advance it.
    """
    while steps:
        start = model.time
        # Preserve UTC on explicitly dated restarts and naive namelist dates.
        morning = start.replace(hour=0, minute=0, second=0, microsecond=0)
        remaining, extra = divmod(morning + timedelta(days=1) - start, model.dt)
        if extra:
            raise ValueError('model time is not aligned with the ocean timestep')

        # prepare_ocean already interpolated the first day. For later days
        # LICOM uses the end of the first outer interval to select the date.
        forcing = model.forcing
        if model.step and start == morning:
            end = start + model.outer * model.dt
            forcing = model._daily(model.monthly, model.topo['vit'], end.month, end.day)
        count = min(steps, remaining)
        state = batch(model.state, forcing, count)
        if count == remaining:
            state = midnight(state, zero)
        model.state = state
        model.forcing = forcing
        model.time = start + count * model.dt
        model.step += count
        steps -= count
    return model.state
