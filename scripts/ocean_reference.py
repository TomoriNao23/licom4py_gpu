"""Read the one-rank-per-face LICOM4 instrumented stream files for regression tests."""
# 2026-12-14 — Validate the binary stream once and reuse face assembly for offline checks.
from math import prod
from pathlib import Path
import numpy as np


NATIVE = (Ellipsis, slice(3, -3), slice(3, -3))
_BAROTROPIC = ('h0', 'ub', 'vb')
_BAROCLINIC = ('u', 'v')
SNAPSHOT_KEYS = (*_BAROTROPIC, *_BAROCLINIC, 't', 's')


def read_tile(root, stage, face, keep=None):
    """Decode one Fortran stream. The metadata describes storage order, before transposition."""
    base = Path(root) / f'{stage}.tile{face}'
    out = {}
    binary = Path(str(base) + '.bin')
    length = binary.stat().st_size
    with binary.open('rb') as f:
        for line in Path(str(base) + '.txt').read_text().splitlines():
            key, dtype, *shape = line.split()
            shape = tuple(map(int, shape))
            dtype = np.dtype(dtype)
            if dtype.hasobject or any(n < 0 for n in shape):
                raise ValueError(f'invalid metadata for {key} in {binary}')
            size = prod(shape)
            nbytes = size * dtype.itemsize
            if f.tell() + nbytes > length:
                raise ValueError(f'truncated {key} in {binary}')
            if keep is not None and key not in keep:
                f.seek(nbytes, 1)
                continue
            data = np.fromfile(f, dtype=dtype, count=size).reshape(shape, order='F')
            if stage == 'grid' and data.ndim > 2:
                data = np.moveaxis(data, (-2, -1), (0, 1))
            elif stage != 'grid' and data.ndim > 2:
                data = data.transpose(*range(data.ndim - 1, 1, -1), 0, 1)
            out[key] = data
        if f.tell() != length:
            raise ValueError(f'wrong length for {f.name}')
    return out


def read_faces(root, stage, keys):
    """Assemble directly into the final arrays to avoid retaining six copies before stacking."""
    keys = tuple(keys)
    result = {}
    for face in range(1, 7):
        tile = read_tile(root, stage, face, keys)
        for key in keys:
            if key not in tile:
                raise KeyError(f'{stage}.tile{face} missing {key}')
            value = tile[key]
            if face == 1:
                result[key] = np.empty((6, *value.shape), dtype=value.dtype)
            target = result[key]
            if value.shape != target.shape[1:] or value.dtype != target.dtype:
                raise ValueError(f'inconsistent shape or dtype for {stage}.tile{face} {key}')
            target[face - 1] = value
    return result


def _stage_metrics(fields, state, padded):
    for key, ref in fields.items():
        data = np.asarray(state[key])
        if padded:
            data = data[NATIVE]
        expected = ref[NATIVE]
        if data.shape != expected.shape:
            raise ValueError(f'{key} shape mismatch {data.shape} vs {expected.shape}')
        yield key, (data - expected) * (1000. if key == 's' else 1.)


def metrics(root, state, *, padded=True):
    """Yield signed differences on native cells, including dry points."""
    # Finish each stage before loading the next six-face reference.
    for stage, keys in (('barotr', _BAROTROPIC), ('baroclinic', _BAROCLINIC)):
        yield from _stage_metrics(read_faces(root, stage, keys), state, padded)
    tracers = read_faces(root, 'convection', ('at',))['at']
    yield from _stage_metrics({'t': tracers[:, 0], 's': tracers[:, 1]}, state, padded)


def report(differences, wet):
    """Only RMS uses the wet mask. Maxima and counts cover all native cells."""
    maxima = {}
    for key, diff in differences:
        active = wet if diff.ndim == 4 else wet[:, 0]
        if active.shape != diff.shape or not np.any(active):
            raise ValueError(f'invalid wet mask for {key}')
        if not np.isfinite(diff).all():
            raise FloatingPointError(f'nonfinite JAX or Fortran values in {key}')
        magnitude = np.abs(diff)
        maxima[key] = magnitude.max()
        label = 's (psu)' if key == 's' else key
        where = tuple(int(i) + 1 for i in np.unravel_index(magnitude.argmax(), diff.shape))
        print(f'{label:8} max_abs={maxima[key]:.9e} wet_rms={np.sqrt(np.mean(diff[active]**2)):.9e}'
              f' count_above_1e-10={np.count_nonzero(magnitude > 1e-10)} peak_1based={where}')
    return maxima


def grid_from_reference(root):
    keys = ('a_pt b_pt a_dx a_dy b_dx b_dy c_dx c_dy d_dx d_dy a_da rdx rdy rda a_f '
            'a_gco a_gct a_l2c a_c2l a_sina a_cosa c_sina c_cosa d_sina d_cosa '
            'k2e_loc k2e_coef k2e_loc_corner_x k2e_loc_corner_y '
            'k2e_coef_corner_x k2e_coef_corner_y').split()
    grid = read_faces(root, 'grid', keys)
    # Fortran isd = jsd = -2. For k2e_nord=2, loc is the first source cell.
    loc = grid.pop('k2e_loc').astype(np.int32) + 2
    grid['k2e_loc_i'] = grid['k2e_loc_j'] = loc
    # Only the two vertex diagonals have defined four-point stencils.
    i, j = np.indices((6, 6))
    for k in grid:
        if '_corner_' in k:
            grid[k][:, (i != j) & (i + j != 5)] = 0
    n = grid['a_sina'].shape[-1]
    for k in ('c_dx', 'd_dy', 'c_dy', 'd_dx', 'c_sina', 'd_sina', 'c_cosa', 'd_cosa',
              'b_dx', 'b_dy'):
        grid[k] = grid[k][:, :n, :n]
    return grid


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Export full ocean grid to a separate NPZ')
    parser.add_argument('reference')
    parser.add_argument('output')
    args = parser.parse_args()
    with open(args.output, 'xb') as f:
        np.savez(f, **grid_from_reference(args.reference))
