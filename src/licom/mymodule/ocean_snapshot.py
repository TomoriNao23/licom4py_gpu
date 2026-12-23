"""Native-grid ocean snapshots for offline integrations.

Updated: 2026-12-14. Preserve the restart-independent diagnostic format.
"""
import numpy as np


def write_ocean_snapshot(model, output):
    """Write native-grid fields without halos, with both salinity conventions identified."""
    from netCDF4 import Dataset
    with Dataset(output, 'w', clobber=False) as ds:
        for name, length in [('tile', 6), ('z', 30), ('i', model.resolution), ('j', model.resolution)]:
            ds.createDimension(name, length)
        ds.model_time = model.time.isoformat()
        ds.physics = ('login01_full_rollback' if model.physics.get('full_rollback') else
                      'login01_wet' if model.physics.get('wet_boundaries') else 'login01')
        ds.dtc_seconds = model.dtc
        ds.dtb_seconds = model.dtb
        ds.start_time = model.start_time.isoformat()
        ds.metrics_path = str(model.grid_path)
        for key, path in vars(model.files).items():
            if key != 'ts' or not model.hot:
                ds.setncattr(key + '_path', str(path))
        if model.hot:
            ds.restart_path = model.restart_path
        for key, value in model.physics.items():
            ds.setncattr(key, int(value) if isinstance(value, bool) else value)
        ds.isopyc_gm = int(model.gm)
        ds.hot_start = int(model.hot)
        ds.createVariable('z', 'f8', ('z',))[:] = model.vertical['zkt']
        ds['z'].units = 'm'
        ds['z'].positive = 'up'
        for k, field in [('lon', model.grid['a_pt'][..., 0]), ('lat', model.grid['a_pt'][..., 1])]:
            x = ds.createVariable(k, 'f8', ('tile', 'i', 'j'))
            x.units = 'degrees_east' if k == 'lon' else 'degrees_north'
            x[:] = np.rad2deg(field[:, 3:-3, 3:-3])
        ds.createVariable('kmt', 'i4', ('tile', 'i', 'j'))[:] = model.topo['kmt'][:, 3:-3, 3:-3]
        for k, unit in [('t','degree_Celsius'), ('s','1'), ('u','m s-1'), ('v','m s-1'),
                        ('ub','m s-1'), ('vb','m s-1'), ('h0','m')]:
            data = model.state[k][..., 3:-3, 3:-3]
            dims = ('tile', 'z', 'i', 'j') if data.ndim == 4 else ('tile', 'i', 'j')
            x = ds.createVariable(k, 'f8', dims)
            x.units = unit
            if k == 's':
                x.long_name = 'LICOM salinity anomaly, practical salinity = 35 + 1000*s on wet cells'
            if k in ('u', 'v', 'ub', 'vb'):
                x.basis = 'cubed sphere'
            x[:] = np.asarray(data)
