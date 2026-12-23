"""Prepare the six unsplit C768 faces once on a CPU host."""
import argparse
import hashlib
import json
from pathlib import Path

import jax
import numpy as np
from licom.initial.ocean_files import OceanFiles
from licom.ocean_model import OceanModel
from .settings import N, DTB, DTC, START, PARAMS, GM, FORCING, source_digest


def store(root, group, fields):
    """Deduplicate identical buffers and save zeros as shape metadata."""
    seen, entries = {}, {}
    for key, x in fields.items():
        a = np.asarray(x)
        if group == "grid" and key == "b_pt":
            a = a[:, :N+6, :N+6]
        a = np.require(a, requirements=["C"])
        if not np.isfinite(a).all():
            raise ValueError(f"Nonfinite {group}.{key}")
        if group == "monthly" and key in ("su", "sv", "swv", "nswv") and not a.any():
            raise ValueError(f"Missing native forcing {key}")
        if group == "topo" and key == "vit":
            # Signed corner interpolation can create disconnected layers in
            # the outer two ghosts. Preserve those values. Only the interior
            # and first neighbouring cells enter the coastal stress stencil.
            near = a[:, :, 2:-2, 2:-2]
            if a.min() != 0. or a.max() != 1. or (near[:, 1:] > near[:, :-1]).any():
                raise ValueError("Invalid wet mask in the ocean or its first halo")
        digest = hashlib.sha256(a).hexdigest()
        signature = (a.shape, str(a.dtype), digest)
        if signature not in seen:
            filename = None
            if a.any() or np.signbit(a).any():
                filename = f"{group}-{key}.npy"
                np.save(root / filename, a)
            seen[signature] = key, filename
        source, filename = seen[signature]
        entries[key] = dict(shape=a.shape, dtype=str(a.dtype), source=source,
                            file=filename, hash=digest)
    return entries


def check_grid(model, files):
    """Match the native STR-500 grid, topography orientation and shallow shelf rule."""
    from netCDF4 import Dataset
    core = np.s_[:, 3:-3, 3:-3]
    x, y = np.moveaxis(np.degrees(model.grid["a_pt"][core]), -1, 0)
    x = x % 360.
    kmt = np.asarray(model.topo["kmt"])[core]
    for i in range(6):
        with Dataset(files.kmt.format(tile=i+1)) as nc:
            raw = np.asarray(nc["kmt"][:]).T
            if not np.array_equal(np.where((raw > 1) & (raw < 5), 5, raw), kmt[i]):
                raise ValueError(f"Native depth mask mismatch on face {i+1}")
            lon = nc["grid_lont"][:].astype(float).T
            lat = nc["grid_latt"][:].astype(float).T
            if (np.max(np.abs((lon-x[i]+180) % 360-180)) >= 2.e-4
                    or np.max(np.abs(lat-y[i])) >= 2.e-4):
                raise ValueError(f"Native kmt coordinates mismatch on face {i+1}")
    idx = np.unravel_index(np.argmin((x-146.)**2 + (y-35.)**2), x.shape)
    dx, dy = (1./np.asarray(model.grid[key])[core][idx] for key in ("rdx", "rdy"))
    if not (abs(x[idx]-146.) < .1 and abs(y[idx]-35.) < .1 and kmt[idx] > 0
            and 2600000 < np.sqrt(dx*dy)*N < 3650000):
        raise ValueError("Expected the stretched grid at 146 E, 35 N")
    return dict(lon=float(x[idx]), lat=float(y[idx]), dx_m=float(dx), dy_m=float(dy))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not jax.config.x64_enabled or jax.device_count() != 6 or jax.default_backend() != 'cpu':
        parser.error("Use six logical CPU devices with JAX_ENABLE_X64=1")
    root = args.input.resolve()
    data = root / "data"
    grid = root / "duogrid_ocean_full_C768.npz"
    files = OceanFiles(data / "vertical_grd.nc", *(
        str(data / (name + ".tile{tile}.nc")) for name in ("grid", "kmt", "frc", "ts")))
    for name in (*vars(files).values(), grid):
        for tile in range(1, 7):
            path = Path(str(name).format(tile=tile))
            if not path.is_file():
                raise FileNotFoundError(path)
    args.output.mkdir(parents=True)
    model = OceanModel(root, resolution=N, start_time=START, grid_path=grid, files=files,
                       hot=False, dtb=DTB, dtc=DTC, devices=6, gm=GM,
                       halo_backend="jax", **PARAMS)
    if (model.physics != PARAMS or model.gm or {"open_x", "open_y"} & model.topo.keys()
            or not {"rdc", "rdd", "a_dx", "a_dy", "b_dx", "b_dy", "a_cosa"} <= model.grid.keys()):
        raise ValueError("Unexpected ocean scheme or missing viscosity metrics")
    center = check_grid(model, files)
    fields = {}
    manifest = dict(n=N, fields=fields, time=model.time.isoformat(), source=source_digest(),
                    dtb=model.dtb, dtc=model.dtc, gm=model.gm, physics=model.physics,
                    forcing=FORCING, center=center, hot=False)
    for group in ("state", "forcing", "topo", "vertical", "grid", "monthly"):
        fields[group] = store(args.output, group, getattr(model, group))
        print("Saved", group, len(fields[group]), flush=True)
    tmp = args.output / "init.tmp"
    tmp.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    tmp.replace(args.output / "init.json")


if __name__ == "__main__":
    main()
