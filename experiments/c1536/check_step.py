"""CPU regression of wet and viscous split-face dynamics against the stock whole-face path."""
from datetime import timedelta
from pathlib import Path
import os
import numpy as np
import jax
from jax.experimental.shard_map import shard_map
from jax.sharding import Mesh, PartitionSpec as P
from licom.ocean_model import OceanModel
from licom.ocean_perf import OceanStepper, _time_loop
from licom.initial.ocean import daily_forcing
from licom.ocean_step import midnight
from licom.kernel import Communication
from settings import PARAMS, DTC, DTB
from bridge import bind_model
from shards import distribute

N = 192
Q = 3
M = N // Q
root = Path(os.environ["C192_ROOT"])
cross_day = os.getenv("CHECK_MIDNIGHT", "0") == "1"
assert jax.config.x64_enabled and jax.local_device_count() == 6 * Q**2
assert jax.default_backend() == "cpu"
print("JAX", jax.__version__, "C192 hot", DTC, DTB, PARAMS, flush=True)

# A restart exercises vorticity and divergence already on the first substep.
ref = OceanModel(root, resolution=N, devices=6, hot=True, gm=True,
                 dtc=DTC, dtb=DTB, halo_backend="jax", **PARAMS)
assert ref.physics == PARAMS and ref.nbb == DTC // DTB
groups = ("state", "forcing", "topo", "vertical", "grid")
if cross_day:
    # This is an artificial calendar test. It does not simulate the skipped hours.
    from checkpoint import KEYS
    ref.step = 86400 // DTC - 1
    ref.time += timedelta(seconds=ref.step * DTC)
    print("Synthetic pre-midnight start", ref.time, flush=True)
    groups += ("monthly",)
host = {g: jax.tree.map(np.asarray, getattr(ref, g)) for g in groups}
host["grid"]["b_pt"] = host["grid"]["b_pt"][:, :N+6, :N+6]
assert all((host["grid"][k] > 0).all() for k in ("rdc", "rdd"))
print("Initialized", ref.time, "wet", int(host["topo"]["vit"][:, :, 3:-3, 3:-3].sum()), flush=True)
stepper = OceanStepper(ref, mode="loop")
reference = {}
for step, count in ((1, 1), (3, 2)):
    stepper.advance(count)
    reference[step] = jax.tree.map(np.asarray, ref.state)
    print("Whole", ref.step, ref.time, flush=True)

mesh = Mesh(np.array(jax.devices()).reshape(6, Q, Q), ("tile", "x", "y"))
Communication.configure(3, M, M, mesh, "jax")
model = bind_model(PARAMS, DTC, DTB, Q)
run = _time_loop(model)
def mapped_run(*args):
    state, bad = run(*args)
    return state, jax.lax.pmax(bad, ("tile", "x", "y"))

data = tuple({k: distribute(mesh, N, group, k, v) for k, v in host[group].items()}
             for group in groups)
specs = jax.tree.map(lambda a: a.sharding.spec, data[:5])
split = jax.jit(shard_map(mapped_run, mesh=mesh, in_specs=(*specs, P()),
                          out_specs=(specs[0], P()), check_rep=False))
state, forcing, topo, vertical, grid = data[:5]
zero = state["isb"]
if cross_day:
    monthly = data[5]
    fspec = jax.tree.map(lambda a: a.sharding.spec, (monthly, topo["vit"]))
    adapt = jax.jit(shard_map(daily_forcing, mesh=mesh, in_specs=(*fspec, P(), P()),
                             out_specs=specs[1], check_rep=False))
failed = []
for step, count in ((1, 1), (3, 2)):
    state, bad = split(state, forcing, topo, vertical, grid, np.int32(count))
    assert int(bad) == 0
    if cross_day and step == 1:
        # Reconstruct the midnight state from exactly the same nine checkpoint
        # fields as checkpoint.restore, using a fresh host copy of each full array.
        saved = {k: jax.device_put(np.array(state[k], copy=True), state[k].sharding) for k in KEYS}
        state = midnight(saved, zero)
        forcing = adapt(monthly, topo["vit"], np.int32(1), np.int32(2))
        print("Rebuilt state and recomputed day-2 forcing", flush=True)
    expected = reference[step]
    assert state.keys() == expected.keys()
    for key, result in state.items():
        a = expected[key]
        b = np.asarray(result)
        if a.ndim >= 3:
            a = a[..., 3:-3, 3:-3]
            blocks = b.reshape(*b.shape[:-2], Q, M+6, Q, M+6)
            b = blocks[..., 3:-3, :, 3:-3].reshape(a.shape)
        assert a.shape == b.shape and a.dtype == b.dtype, (key, a.shape, b.shape, a.dtype, b.dtype)
        delta = np.abs(a-b)
        print(step, key, "max", float(delta.max()), "n_ne", int(np.count_nonzero(delta)),
              "index", tuple(map(int, np.unravel_index(delta.argmax(), delta.shape))), flush=True)
        if not (np.isfinite(b).all() and np.allclose(a, b, atol=1e-12, rtol=1e-12)):
            failed.append((step, key))
assert not failed, failed
print("PASS", len(state), "fields, steps 1 and 3", flush=True)
