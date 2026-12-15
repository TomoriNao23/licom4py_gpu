"""Six whole faces. Generate WET cold-start halos before the 3x3 decomposition."""
import hashlib
import json
import os
from pathlib import Path
import jax
import numpy as np
from licom import ocean_model
from settings import N, ROOT, CHOICE, GRID, FILES, PARAMS, START, DTB, DTC, FORCING
from settings import source_digest

job = os.environ.get("SLURM_JOB_ID", "local")
root = Path(f"init-{job}")
root.mkdir()
print("Preparing", job, ocean_model.__file__, FILES, FORCING, PARAMS, flush=True)
if not jax.config.x64_enabled or jax.device_count() != 6:
    raise RuntimeError("Run prepare.sh on one CPU node with six logical FP64 devices")
for name, path in vars(FILES).items():
    for tile in range(1, 7):
        if not Path(str(path).format(tile=tile)).is_file():
            raise FileNotFoundError(path)

# Never fall through to a substitute field if a native transfer is still partial.
from netCDF4 import Dataset
hashes = {Path(path).name: digest for digest, path in
          (row.split() for row in Path("native.sha256").read_text().splitlines())}
forcing_meta = {}
for tile in range(1,7):
    file = Path(FILES.forcing.format(tile=tile))
    with file.open("rb") as stream:
        sha = hashlib.sha256()
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            sha.update(block)
    if CHOICE == "native" and sha.hexdigest() != hashes[file.name]:
        raise ValueError(f"{file}: does not match the recorded login01 native SHA256")
    with Dataset(file) as nc:
        shapes = {k: list(nc[k + "_T12"].shape) for k in ("su","sv","sss","sst","swv","nswv","sic")}
        if any(s != [12, N, N] for s in shapes.values()):
            raise ValueError((file,shapes))
    forcing_meta[file.name] = dict(size=file.stat().st_size, sha256=sha.hexdigest(), shapes=shapes)
    print("FORCING", file, forcing_meta[file.name], flush=True)

# 37175d4 only supplies automatic defaults through C768. Set all C1536 values
# explicitly and temporarily extend its default resolver in this process only.
previous = ocean_model.ocean_defaults
def defaults(resolution, hot):
    if resolution == 1536 and not hot:
        return dict(baroclinic_dt=DTC, barotropic_dt=DTB, am_hor=0., isopyc_gm=True)
    return previous(resolution, hot)
ocean_model.ocean_defaults = defaults
try:
    model = ocean_model.OceanModel(ROOT, resolution=N, start_time=START, grid_path=GRID,
                                    files=FILES, hot=False, dtb=DTB, dtc=DTC,
                                    devices=6, gm=True, halo_backend="jax", **PARAMS)
finally:
    ocean_model.ocean_defaults = previous
jax.block_until_ready((model.state, model.topo, model.forcing))
assert model.physics == PARAMS and model.gm
assert {"rdc", "rdd", "a_dx", "a_dy", "b_dx", "b_dy", "a_cosa"} <= model.grid.keys()
assert {"mask", "vit", "open_x", "open_y"} <= model.topo.keys()
print("Initialized", N, model.time, model.physics, flush=True)
manifest = dict(n=N, job=job, fields={}, time=model.time.isoformat(),
                dtb=model.dtb, dtc=model.dtc, gm=model.gm, physics=model.physics,
                source=source_digest(), forcing=FORCING, files={k:str(v) for k,v in vars(FILES).items()},
                grid=str(GRID), hot=False, forcing_kind=CHOICE, forcing_inputs=forcing_meta)
for group in ("state", "forcing", "topo", "vertical", "grid", "monthly"):
    desc = manifest["fields"][group] = {}
    seen = {}
    for key, x in getattr(model, group).items():
        a = np.asarray(x)
        if group == "grid" and key == "b_pt":
            a = a[:, :N+6, :N+6]
        assert np.isfinite(a).all(), (group,key)
        a = np.require(a, requirements=["C"])
        info = desc[key] = dict(shape=a.shape, dtype=str(a.dtype), lo=float(a.min()), hi=float(a.max()))
        if group == "forcing" and key in ("su", "sv", "swv", "nswv"):
            assert max(abs(info["lo"]), abs(info["hi"])) > 0
        if group == "topo" and key == "vit":
            assert info["lo"] == 0. and info["hi"] == 1.
            assert all(np.all(a[:, k] <= a[:, k-1]) for k in range(1, 30))
        digest = hashlib.sha256(a).hexdigest()
        signature = (a.shape, str(a.dtype), digest)
        if signature not in seen:
            filename = f"{group}-{key}.npy"
            if not (info["lo"] == info["hi"] == 0 and not np.signbit(a).any()):
                np.save(root / filename, a)
            else:
                filename = None
            seen[signature] = (key, filename)
        info["source"], info["file"] = seen[signature]
        info["hash"] = digest
        del a
    print("SAVED", group, len(desc), flush=True)
(root / "init.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
print("COMPLETE", root, flush=True)
