"""Whole-face arrays to overlapped face blocks with three halo rows on each side."""
import numpy as np
import jax
from jax.sharding import NamedSharding, PartitionSpec as P

def distribute(mesh, n, group, key, src, *, shape=None, dtype=None):
    if src is not None:
        shape, dtype = src.shape, src.dtype
    shape = list(shape)
    q = mesh.shape["x"]
    assert mesh.shape["y"] == q and n % q == 0
    m = n // q
    offset = None
    if group == "vertical" or len(shape) < 3:
        spec = P()
    elif group == "grid" and "_corner_" in key:
        # The corner tables are global. cube_rmp localizes the twelve stencils.
        spec = P("tile")
    else:
        offset = 1 if group == "grid" else len(shape)-2
        assert shape[offset:offset+2] == [n+6, n+6], (key, shape)
        shape[offset:offset+2] = [n+6*q]*2
        spec = P("tile", *([None]*(offset-1)), "y", "x")
    sharding = NamedSharding(mesh, spec)

    def read(index):
        if src is None:
            return np.zeros(sharding.shard_shape(tuple(shape)), dtype=dtype)
        idx = list(index)
        starts = [0, 0]
        if offset is not None:
            for a in range(2):
                block = (idx[offset+a].start or 0) // (m+6)
                starts[a] = block*m
                idx[offset+a] = slice(block*m, block*m+m+6)
        chunk = src[tuple(idx)]
        if group == "grid" and key in ("k2e_loc_i", "k2e_loc_j"):
            chunk = chunk.astype(np.int32) - np.int32(starts[int(key.endswith("_j"))])
        return np.ascontiguousarray(chunk) if chunk.ndim else np.asarray(chunk)

    return jax.make_array_from_callback(tuple(shape), sharding, read)

def load_group(root, manifest, mesh, group):
    output = {}
    for key, desc in manifest["fields"][group].items():
        local_index = group == "grid" and key in ("k2e_loc_i", "k2e_loc_j")
        if not local_index and key != desc["source"]:
            output[key] = output[desc["source"]]
            continue
        file = desc["file"]
        src = None if file is None else np.load(root / file, mmap_mode="r")
        if src is not None:
            assert list(src.shape) == desc["shape"] and str(src.dtype) == desc["dtype"], key
        output[key] = distribute(mesh, manifest["n"], group, key, src,
                                 shape=desc["shape"], dtype=desc["dtype"])
    return output
