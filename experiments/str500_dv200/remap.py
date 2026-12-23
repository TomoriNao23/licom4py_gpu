"""Split a published C768 FP64 checkpoint into 24 overlapping subdomains.

Use a quiescent three-rank source. Each face is sliced into four blocks.
No interpolation or halo arithmetic is performed.
"""
import argparse
from datetime import datetime, timedelta
import json
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

STEPS_PER_DAY = 864
DEPTH_FIELDS = ("t", "s", "u", "v", "utf", "vtf")
KEYS = ("t", "s", "u", "v", "ub", "vb", "h0", "utf", "vtf", "prev_advx", "prev_advy")
RECORDS = ("position", "step") + KEYS


def _check(test, reason):
    if not test:
        raise ValueError(reason)


def _path(slot, rank):
    return slot / f"block-{rank:02d}.npz"


def _blockset(slot, count):
    found = set(slot.glob("block-*.npz"))
    _check(found == {_path(slot, i) for i in range(count)}, f"{slot}: expected {count} blocks")


def _open(stack, path, position, expected_step):
    src = stack.enter_context(np.load(path, allow_pickle=False))
    _check(sorted(src.files) == sorted(RECORDS), f"{path}: wrong records")
    step, pos = src["step"], src["position"]
    _check(step.shape == () and step.dtype == np.int64 and step.item() == expected_step,
           f"{path}: expected step {expected_step}")
    _check(pos.dtype == np.int64 and pos.tolist() == position, f"{path}: expected position {position}")
    return src


def _field(src, key, faces, width, nz):
    arr = src[key]
    shape = (faces,) + ((nz,) if key in DEPTH_FIELDS else ()) + (width, width)
    _check(arr.shape == shape and arr.dtype == np.float64,
           f"{key}: expected {shape} float64, found {arr.shape} {arr.dtype}")
    _check(np.isfinite(arr).all(), f"nonfinite values in {key}")
    return arr


def _write(z, key, arr):
    with z.open(key + ".npy", "w", force_zip64=True) as f:
        np.lib.format.write_array(f, np.asarray(arr, order="C"), allow_pickle=False)


def _split(source, stage, n, nz, step):
    m = n // 2
    width = m + 6
    for old in range(3):
        with ExitStack() as stack:
            src = _open(stack, _path(source, old), [old * 2, 0, 0], step)
            pieces = []
            for local_face in range(2):
                face = 2 * old + local_face
                for x in range(2):
                    for y in range(2):
                        # GPU_Mesh axes are tile,x,y but state and position use tile,...,y,x.
                        rank = 4 * face + 2 * x + y
                        out = stack.enter_context(ZipFile(_path(stage, rank), "x"))
                        _write(out, "position", np.array([face, y * width, x * width], dtype=np.int64))
                        _write(out, "step", np.array(step, dtype=np.int64))
                        # Adjacent blocks overlap by six cells, including all outer face ghosts.
                        idx = (slice(local_face, local_face + 1), Ellipsis,
                               slice(y*m, y*m + width), slice(x*m, x*m + width))
                        pieces.append((out, idx))
            for key in KEYS:
                field = _field(src, key, 2, n + 6, nz)
                for out, idx in pieces:
                    _write(out, key, field[idx])
                del field


def _verify(source, target, n, nz, step):
    """Read both slots again and compare every target value, including halos and signed zero."""
    _blockset(source, 3)
    _blockset(target, 24)
    width = n // 2 + 6
    checked = 0
    for old in range(3):
        with ExitStack() as stack:
            src = _open(stack, _path(source, old), [2 * old, 0, 0], step)
            blocks = []
            for rank in range(8 * old, 8 * old + 8):
                pos = [rank // 4, (rank % 2) * width, ((rank // 2) % 2) * width]
                dst = _open(stack, _path(target, rank), pos, step)
                blocks.append((rank, dst, pos))
            for key in KEYS:
                field = _field(src, key, 2, n + 6, nz)
                for rank, dst, (face, i, j) in blocks:
                    tile = _field(dst, key, 1, width, nz)
                    # Invert the six-cell overlap in each direction for the source slice.
                    y0, x0 = (n // 2 if i else 0), (n // 2 if j else 0)
                    ref = field[face % 2, ..., y0:y0+width, x0:x0+width]
                    _check(np.array_equal(ref.view(np.uint64), tile[0].view(np.uint64)),
                           f"bitwise mismatch in rank {rank}, field {key}")
                    checked += tile.nbytes
                    del tile, ref
                del field
    return dict(step=step, input_blocks=3, output_blocks=24, fields=list(KEYS),
                verified_arrays=24*len(KEYS), verified_bytes=checked, bitwise_equal=True)


def _convert(source, target, n, nz, step):
    _blockset(source, 3)
    target.mkdir(parents=True, exist_ok=True)
    _check(not any(target.iterdir()), f"destination slot must be empty: {target}")
    with TemporaryDirectory(prefix=".split-", dir=target) as temp:
        stage = Path(temp)
        _split(source, stage, n, nz, step)
        result = _verify(source, stage, n, nz, step)
        for rank in range(24):
            _path(stage, rank).rename(_path(target, rank))
    return result


def migrate(source, output, *, _size=768):
    """Validate metadata, write into a private directory, then publish once."""
    source, output = Path(source).resolve(), Path(output).resolve()
    _check(not output.exists() and source not in output.parents, "output must be a new sibling directory")
    latest = source / "latest.json"
    pointer = json.loads(latest.read_text())
    slot = pointer["directory"]
    _check(slot in ("restart-0", "restart-1"), "invalid restart slot")
    src = source / slot
    manifest = src / "restart.json"
    old = json.loads(manifest.read_text())
    step = old["step"]
    _check(isinstance(step, int) and step > 0 and step % STEPS_PER_DAY == 0, "not a midnight")
    stamp = (datetime(2000, 1, 1) + timedelta(seconds=step*100)).isoformat()
    expected = dict(grid=_size, dtc=100, dtb=5, gm=False, blocks=3, mesh=[3, 1, 1],
                    complete=True, time=stamp, experiment="C768-STR500-DV200-cold",
                    variant="archive-rk3-dv200-legacy-coast-3x1x1")
    _check(all(old.get(k) == v for k, v in expected.items()), "incompatible experiment or layout")
    physics = old["physics"]
    _check(physics["div_visc_r"] == physics["vort_visc_r"] == 0.005 and
           physics["use_div_visc"] == physics["use_vort_visc"] == 1 and
           physics["am_hor"] == 0 and not physics["wet_boundaries"] and
           physics.get("full_rollback", True), "unexpected viscosity or coast")
    diag = old["diagnostic"]
    _check(diag["step"] == pointer["step"] == step and diag["time"] == pointer["time"] == stamp
           and diag["status"] == "ok" and not diag["violations"], "invalid diagnostic or clock")
    new = dict(old, mesh=[6, 2, 2], blocks=24, variant="archive-rk3-dv200-legacy-coast-6x2x2")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".migration-", dir=output.parent) as tmp:
        run = Path(tmp)/"run"
        result = _convert(src, run/slot, _size, 30, step)
        _check(json.loads(latest.read_text()) == pointer and json.loads(manifest.read_text()) == old,
               "source changed during migration")
        for path, obj in ((run/slot/"restart.json", new), (run/"migration.json", result),
                          (run/"latest.json", pointer)):
            path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
        _check(not output.exists(), "target already exists")
        run.rename(output)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="three-rank run directory")
    parser.add_argument("--output", type=Path, required=True, help="new directory for the 24-rank restart")
    args = parser.parse_args()
    print(json.dumps(migrate(args.source, args.output), indent=2))
