"""Check a run_ocean native-grid snapshot against the corresponding Fortran step."""
# 2026-12-14 — Keep offline comparisons independent of JAX initialization.
import argparse
from pathlib import Path
import numpy as np

if __package__:
    from .ocean_cli import check_peaks, error_limit
    from .ocean_reference import SNAPSHOT_KEYS, metrics, report
else:
    from ocean_cli import check_peaks, error_limit
    from ocean_reference import SNAPSHOT_KEYS, metrics, report


def _wet_cells(kmt, levels):
    """Include the bottom wet layer in the snapshot statistics."""
    if (kmt.ndim != 3 or np.ma.is_masked(kmt) or
            not np.all((kmt >= 0) & (kmt <= levels) & (kmt == np.floor(kmt)))):
        raise ValueError('invalid wet cell count')
    return np.arange(1, levels + 1)[:, None, None] <= np.asarray(kmt)[:, None]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('snapshot', type=Path)
    parser.add_argument('reference', type=Path)
    parser.add_argument('--max-error', type=error_limit)
    args = parser.parse_args()
    from netCDF4 import Dataset
    with Dataset(args.snapshot) as ds:
        print(args.snapshot, ds.model_time, 'hot', ds.hot_start, 'GM', ds.isopyc_gm)
        wet = _wet_cells(ds['kmt'][:], len(ds.dimensions['z']))
        print('wet columns', wet[:, 0].sum(), 'wet cells', wet.sum())
        fields = {}
        for k in SNAPSHOT_KEYS:
            data = ds[k][:]
            if np.ma.is_masked(data):
                raise ValueError(f'missing data in {k}')
            fields[k] = np.asarray(data)
        peaks = report(metrics(args.reference, fields, padded=False), wet)
    check_peaks(peaks, args.max_error)


if __name__ == '__main__':
    main()
