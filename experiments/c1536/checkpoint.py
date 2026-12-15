"""Two alternating midnight slots. A restart is published only after all ranks wrote."""
import json
from pathlib import Path
import numpy as np
import jax
from jax.experimental import multihost_utils as mh
from licom.ocean_step import midnight

# midnight() creates all remaining fields by aliasing these, plus three zero counters.
KEYS = ("t", "s", "u", "v", "ub", "vb", "h0", "utf", "vtf")

def publish(path, info):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(info, indent=2, allow_nan=False)+"\n")
    tmp.replace(path)

def block(state):
    s = state["t"].addressable_shards
    assert len(s) == 1
    return [s[0].index[i].start or 0 for i in (0,-2,-1)]

def save(output, state, meta, seq):
    """Update the inactive slot first. Never overwrite the current latest slot."""
    rank = jax.process_index()
    label = f"restart-{seq%2}"
    path = output / label
    tag = f"save-{seq}"
    if rank == 0:
        path.mkdir(exist_ok=True)
        publish(path / "restart.json", {"complete": False})
    mh.sync_global_devices(tag+"-start")
    file = path / f"block-{rank:02d}.npz"
    arrays = {key:np.asarray(state[key].addressable_data(0)) for key in KEYS}
    if not all(np.isfinite(a).all() for a in arrays.values()):
        raise FloatingPointError(f"Nonfinite checkpoint on rank {rank}")
    with file.with_suffix(".tmp").open("wb") as stream:
        np.savez(stream, position=np.array(block(state)), step=np.array(meta["step"]), **arrays)
    file.with_suffix(".tmp").replace(file)
    mh.sync_global_devices(tag+"-written")
    if rank == 0:
        publish(path / "restart.json", dict(**meta, complete=True, blocks=jax.process_count()))
        publish(output / "latest.json", {"directory": label, "step": meta["step"], "time":meta["time"]})
    mh.sync_global_devices(tag+"-published")

def restore(path, templates, digest, dtc, allow_change, physics):
    if (path / "latest.json").is_file():
        path = path / json.loads((path/"latest.json").read_text())["directory"]
    meta = json.loads((path / "restart.json").read_text())
    if not meta["complete"] or meta["blocks"] != jax.process_count() or meta["init_sha256"] != digest:
        raise ValueError(f"{path} requires the original validated init, complete files and same mesh")
    if meta["physics"] != physics and not allow_change:
        raise ValueError("A change of viscosity at restart requires --branch")
    switches = {"use_div_visc","use_vort_visc","div_visc_r","vort_visc_r","am_hor"}
    if ({k:v for k,v in meta["physics"].items() if k not in switches}
            != {k:v for k,v in physics.items() if k not in switches}):
        raise ValueError("Only momentum viscosity may change on a branch")
    if meta["step"]*dtc % 86400:
        raise ValueError("Restart must be at midnight")
    with np.load(path / f"block-{jax.process_index():02d}.npz") as src:
        if int(src["step"]) != meta["step"] or src["position"].tolist() != block(templates):
            raise ValueError("Wrong restart block or time")
        loaded = {}
        for key in KEYS:
            x = templates[key]
            a = src[key]
            if a.shape != x.sharding.shard_shape(x.shape) or a.dtype != x.dtype or not np.isfinite(a).all():
                raise ValueError(f"Invalid restart field {key}")
            loaded[key] = jax.make_array_from_callback(x.shape, x.sharding, lambda index: a)
    state = midnight(loaded, templates["isb"])
    assert sorted(state) == sorted(templates), (state.keys(),templates.keys())
    mh.sync_global_devices("restored")
    return state, meta
