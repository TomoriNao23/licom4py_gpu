"""Host-side input for the six square tiles of the LICOM4 ocean.

2026-12-14: Check grid and profile dimensions before slicing or stacking.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class OceanFiles:
    vertical: Path
    grid: str
    kmt: str
    forcing: str
    ts: str

    @classmethod
    def c192(cls, root):
        """Files shared by the login01 test_216 and case-250703_ng3 runs."""
        root = Path(root)
        return cls(
            root / 'vertical_grd.nc',
            str(root / 'grid_spec_250521/C192/grid_test_C192/20000101.grid_spec.tile{tile}.nc'),
            str(root / 'C192/smooth/2025-07-02.kmt_C192.lev30.tile{tile}.nc'),
            str(root / '20250425/C192/2025-04-25.frc.C192.tile{tile}.nc'),
            str(root / '20250425/C192/2025-04-25.C192.TSinitial.tile{tile}.nc'),
        )

    @classmethod
    def c384(cls, root):
        """Native September 2025 fields on six 384 by 384 faces."""
        root = Path(root)
        return cls(
            root / 'vertical_grd.nc',
            str(root / 'grid_spec_250521/C384/grid_test_C384/20000101.grid_spec.tile{tile}.nc'),
            str(root / 'C384/2025-09-26.kmt_C384.lev30.tile{tile}.nc'),
            str(root / 'C384/2025-09-28.frc.C384.tile{tile}.nc'),
            str(root / 'C384/2025-09-28.C384.lev30.TSinitial.tile{tile}.nc'),
        )

    @classmethod
    def c768(cls, root):
        """Native May 2025 six-face supergrid, topography, forcing and initial T/S."""
        root = Path(root)
        return cls(
            root / 'vertical_grd.nc',
            str(root / 'C768/20000101.grid_spec.tile{tile}.nc'),
            str(root / 'C768/kmt_C768.tile{tile}.nc'),
            str(root / 'C768/2025-05-30.frc.C768.tile{tile}.nc'),
            str(root / 'C768/2025-05-27.C768.TSinitial.tile{tile}.nc'),
        )

    @classmethod
    def for_resolution(cls, n, root):
        return {192: cls.c192, 384: cls.c384, 768: cls.c768}[n](root)


def _read(var):
    data = var[:]
    if np.ma.is_masked(data) or not np.isfinite(data).all():
        raise ValueError(f'{var.name} in {var.group().filepath()} contains missing or nonfinite data')
    return np.asarray(data, dtype=np.float64)


def read_vertical(path):
    from netCDF4 import Dataset
    with Dataset(path) as f:
        out = {k: _read(f[k]) for k in ('zkp', 'to', 'so', 'po')}
        coefficients = [_read(f[f'c{i}']) for i in range(1, 10)]
    z = out['zkp']
    if z.ndim != 1 or z.size < 2:
        raise ValueError('zkp must be a vector of at least two layer interfaces')
    dz = z[:-1] - z[1:]
    if np.any(dz <= 0):
        raise ValueError('zkp must decrease strictly from surface to bottom')
    profiles = [out['to'], out['so'], out['po'], *coefficients]
    if any(profile.shape != dz.shape for profile in profiles):
        raise ValueError('vertical reference fields must have one value per layer')
    out['c'] = 1.e3 * np.stack(coefficients, axis=1)
    # dzp spans interfaces. odzt uses centre spacing and a half-layer at the surface.
    zkt = (z[:-1] + z[1:]) * 0.5
    out.update(dzp=dz, zkt=zkt, odzp=1. / dz,
               odzt=np.r_[2. / dz[0], 1. / (zkt[:-1] - zkt[1:])])
    return out


def _tiles(pattern, shapes):
    """Match FMS read_data storage order even for the reversed kmt axis labels."""
    from netCDF4 import Dataset
    if '{tile}' not in str(pattern):
        raise ValueError('tile path requires a {tile} placeholder')
    arrays = {k: np.empty((6, *shape), dtype=np.float64) for k, shape in shapes.items()}
    for tile in range(1, 7):
        name = str(pattern).format(tile=tile)
        with Dataset(name) as f:
            for k, shape in shapes.items():
                var = f[k]
                data = _read(var)
                if var.dimensions and var.dimensions[0].lower() == 'time' and data.shape[0] == 1:
                    data = data[0]
                if data.shape != shape:
                    raise ValueError(f'{name} {k} has shape {data.shape}, expected {shape}')
                arrays[k][tile - 1] = data.swapaxes(-1, -2)
    return arrays


def check_coordinates(pattern, a_pt):
    """Require the model's cell centres to match the odd zero-based supergrid points."""
    if (a_pt.ndim != 4 or a_pt.shape[0] != 6 or a_pt.shape[1] != a_pt.shape[2]
            or a_pt.shape[1] <= 6 or a_pt.shape[3] != 2):
        raise ValueError('expected six square faces with a three-cell halo and lon/lat pairs')
    centres = a_pt[:, 3:-3, 3:-3]
    n = centres.shape[1]
    m = 2 * n + 1
    grid = _tiles(pattern, {'grid_lon': (m, m), 'grid_lat': (m, m)})
    lonlat = np.stack((grid['grid_lon'], grid['grid_lat']), -1)[:, 1::2, 1::2]
    error = centres - np.deg2rad(lonlat)
    error[..., 0] = np.arctan2(np.sin(error[..., 0]), np.cos(error[..., 0]))
    if not np.all(np.abs(error) < 1.e-11):
        raise ValueError(f'grid and model cell centres differ by {np.abs(error).max()} radians')
    return float(np.abs(error).max())


def restart_shapes(volume):
    """Fields accompanying T/S at a restart, for ([tile,] level, i, j)."""
    surface = volume[:-3] + volume[-2:]
    return dict(uo=volume, vo=volume, h0=surface, ub=surface, vb=surface)


def read_inputs(files, a_pt, restart=None):
    """Return host arrays without halos. Hot-start SS already has model units."""
    check_coordinates(files.grid, a_pt)
    n = a_pt.shape[1] - 6
    vertical = read_vertical(files.vertical)
    nz = len(vertical['dzp'])
    kmt = _tiles(files.kmt, {'kmt': (n, n)})['kmt']
    if np.any((kmt < 0) | (kmt > nz) | (kmt != np.floor(kmt))):
        raise ValueError('kmt must be an integer in [0, npz]')
    fields = ('su', 'sv', 'sss', 'sst', 'swv', 'nswv', 'sic')
    monthly = _tiles(files.forcing, {k + '_T12': (12, n, n) for k in fields})
    monthly = {('seaice' if k == 'sic' else k): monthly[k + '_T12'] for k in fields}
    state = {'TT': (nz, n, n), 'SS': (nz, n, n)}
    if restart is not None:
        state.update(restart_shapes(state['TT']))
    return vertical, kmt.astype(np.int32), monthly, _tiles(
        files.ts if restart is None else restart, state)
