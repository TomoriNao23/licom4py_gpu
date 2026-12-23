"""Two alternating midnight slots. A restart is published only after all ranks wrote."""
import json
from math import isclose
from pathlib import Path
import numpy as np
import jax
from jax.experimental import multihost_utils as mh
from licom.ocean_step import midnight

# midnight() creates all remaining fields by aliasing these, plus three zero counters.
KEYS = ("t", "s", "u", "v", "ub", "vb", "h0", "utf", "vtf", "prev_advx", "prev_advy")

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

def restore(path, templates, digest, dtc, physics):
    latest = None
    if (path / "latest.json").is_file():
        latest = json.loads((path / "latest.json").read_text())
        if latest["directory"] not in ("restart-0","restart-1"):
            raise ValueError(f"{path} has an invalid latest restart slot")
        path = path / latest["directory"]
    meta = json.loads((path / "restart.json").read_text())
    if latest and any(meta[k] != latest[k] for k in ("step", "time")):
        raise ValueError(f"{path} does not match the published restart clock")
    if not meta["complete"] or meta["blocks"] != jax.process_count() or meta["init_sha256"] != digest:
        raise ValueError(f"{path} requires the original validated init, complete files and same mesh")
    if meta["physics"] != physics:
        raise ValueError("Restart requires identical ocean physics")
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
    # The historical start flag is reconstructed from the simulation day.
    state["adv_on"] = templates["isb"]
    assert sorted(state) == sorted(templates), (state.keys(),templates.keys())
    mh.sync_global_devices("restored")
    return state, meta


def check_restart(parent, row):
    reference=parent['diagnostic']
    if (row['step'],row['time'])!=(reference['step'],reference['time']):
        raise ValueError('Checkpoint clock inconsistent with saved diagnostic')
    for key,value in reference.items():
        if key in ('batch_steps','batch_s'):
            continue
        if isinstance(value,float):
            if isclose(value,row[key],abs_tol=1.e-12,rel_tol=1.e-11):
                continue
        elif row[key]==value:
            continue
        raise ValueError(f'Restart {key}: checkpoint {value}, restored {row[key]}')
