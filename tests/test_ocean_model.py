"""Controller invariants, independent of any downloaded C192 inputs.

Updated: 2026-12-14. Check native output after separating the snapshot writer.
"""
import unittest
from datetime import datetime, timezone
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from licom.ocean_model import OceanModel


class OceanClock(unittest.TestCase):
    def test_run_configuration(self):
        for kwargs in (dict(resolution=30), dict(dtc=601), dict(dtc=600, dtb=21),
                       dict(dtb=0), dict(restoring_days=0.), dict(am_hor=-1.),
                       dict(hot=True, resolution=384), dict(restart_path='unused')):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                OceanModel('no-data-needed', **kwargs)

    def test_c384_midnight(self):
        from datetime import timedelta
        model = self.model()
        model.dt, model.outer = timedelta(seconds=600), 12
        model.time = datetime(2116, 2, 28, 23, 50)
        model.advance()
        for _ in range(model.outer):
            model.advance()
        self.assertEqual(model.time, datetime(2116, 2, 29, 2))
        model._daily.assert_called_once_with('archive', 'wet', 2, 29)
        self.assertEqual(model.state['isc'], 12)

    def model(self):
        # Start one inner step before midnight. Kernels only advance counters.
        model = OceanModel.__new__(OceanModel)
        model.step = 71
        model.time = datetime(2115, 1, 31, 23, 40)
        model.state = dict(isb=1420, isc=71, ist=71, h0=3., h0p=1., h0f=2., h0bf=2.,
                           t=15., s=.001, tb=15., sb=.001, ub=.2, vb=.1, ubp=.2, vbp=.1,
                           u=.3, v=.4, up=.3, vp=.4)
        model.topo = {'vit': 'wet'}
        model.vertical = model.grid = {}
        model.monthly = 'archive'
        model.forcing = 'old'
        model._rt = lambda *a: {}
        model._mix = lambda *a: Mock(akmt='akmt')
        model._rc = lambda *a: {}
        model._bt = lambda state, *_: {'isb': state['isb'] + 20}
        model._bc = lambda state, *_: {'isc': state['isc'] + 1}
        model._ts = lambda state, *_: dict(ist=state['ist'] + 1, t=16., s=.002)
        model._adjust = lambda t, s, *_: (t + .5, s)
        model._daily = Mock(return_value='new')
        model._finite = lambda *a: True
        return model

    def test_utc_midnight_preserves_timezone(self):
        model = self.model()
        model.time = model.time.replace(tzinfo=timezone.utc)
        model.advance()
        model.advance()
        self.assertEqual(model.time, datetime(2115, 2, 1, 0, 20, tzinfo=timezone.utc))
        model._daily.assert_called_once_with('archive', 'wet', 2, 1)

    def test_midnight_and_monthly_boundary(self):
        model = self.model()
        state = model.advance()
        model._daily.assert_not_called()
        self.assertEqual(model.time, datetime(2115, 2, 1))
        self.assertEqual([state[k] for k in ('isb', 'isc', 'ist')], [0, 0, 0])
        self.assertEqual(state['tb'], 16.5)
        self.assertEqual(state['sb'], .002)
        self.assertEqual(state['h0f'], state['h0'])
        self.assertEqual(state['h0bf'], state['h0'])
        for _ in range(6):
            state = model.advance()
        model._daily.assert_called_once_with('archive', 'wet', 2, 1)
        self.assertEqual(model.time, datetime(2115, 2, 1, 2))
        self.assertEqual([state[k] for k in ('isb', 'isc', 'ist')], [120, 6, 6])

    @unittest.skipUnless(find_spec('netCDF4'), 'NetCDF4 is required for snapshot output')
    def test_snapshot_keeps_units_metadata_and_core(self):
        from netCDF4 import Dataset
        model = self.model()
        model.resolution = 2
        model.start_time = datetime(2115, 1, 1)
        model.dtc, model.dtb = 1200, 60
        model.grid_path = 'grid.npz'
        model.hot = model.gm = True
        model.files = SimpleNamespace(ts='unused', forcing='monthly')
        model.restart_path = 'initial.tile{tile}.nc'
        model.physics = dict(iso_bf=True, am_hor=60000.)
        model.vertical = {'zkt': -5. - np.arange(30) * 10}
        model.grid = {'a_pt': np.zeros((6, 8, 8, 2))}
        model.topo = {'kmt': np.full((6, 8, 8), 30)}
        for key in ('t', 's', 'u', 'v', 'ub', 'vb', 'h0'):
            shape = (6, 30, 8, 8) if key in ('t', 's', 'u', 'v') else (6, 8, 8)
            a = np.full(shape, -999.)
            a[..., 3:-3, 3:-3] = 0.001 if key == 's' else np.arange(4).reshape(2, 2)
            model.state[key] = a
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'sample.nc'
            model.write_snapshot(path)
            with Dataset(path) as ds:
                self.assertEqual(ds.model_time, model.time.isoformat())
                self.assertEqual(ds.isopyc_gm, 1)
                self.assertEqual(ds.am_hor, 60000.)
                self.assertNotIn('ts_path', ds.ncattrs())
                self.assertEqual(ds.restart_path, model.restart_path)
                self.assertEqual(ds['z'].positive, 'up')
                self.assertEqual(ds['s'].units, '1')
                self.assertEqual(ds['u'].basis, 'cubed sphere')
                self.assertEqual(ds['h0'].units, 'm')
                for key in ('t', 's', 'u', 'v', 'ub', 'vb', 'h0'):
                    np.testing.assert_array_equal(ds[key][:], model.state[key][..., 3:-3, 3:-3])
            with self.assertRaises(OSError):
                model.write_snapshot(path)

    def test_invalid_step_does_not_replace_state(self):
        model = self.model()
        old = model.state.copy()
        model._finite = lambda *xs: False
        with self.assertRaises(FloatingPointError):
            model.advance()
        self.assertEqual(model.state, old)
        self.assertEqual(model.step, 71)
        self.assertEqual(model.time, datetime(2115, 1, 31, 23, 40))


if __name__ == '__main__':
    unittest.main()
