"""Controller invariants, independent of any downloaded C192 inputs.

Updated: 2026-12-15. Check initialization, persistent history and native output.
"""
import unittest
from datetime import datetime, timezone
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from licom.ocean_model import OceanModel, midnight


class OceanClock(unittest.TestCase):
    def test_initial_and_persistent_fields(self):
        from licom.initial import ocean
        from licom.initial.topography import build_topography

        # A wet single-layer face suffices to reconstruct all restart transports.
        metric = np.ones((1, 10, 10))
        dzp = np.array([4.])
        scalar = lambda x, mask=None: x
        vector = lambda u, v: (u, v)
        topo = build_topography(metric, dzp, metric, metric, scalar, scalar)
        grid = dict(a_gct=np.broadcast_to(np.eye(2), metric.shape + (2, 2)), a_sina=metric)
        fields = dict(TT=np.ones((1, 1, 4, 4)), SS=np.full((1, 1, 4, 4), 35.))
        with patch.object(ocean, 'exchanges', return_value=(scalar, vector)), \
                patch.object(ocean.Communication, 'boundary_communication', vector):
            initial = ocean.initialize(fields, topo, dict(dzp=dzp), grid)
            state = ocean.initialize(fields, topo, dict(dzp=dzp), grid, diagnostics=False)
        self.assertCountEqual(initial, (
            't s tb sb u v up vp h0 h0p h0f h0bf ub vb ubp vbp ws isb isc ist '
            'ub_ct vb_ct ub_cx ub_cy vb_cx vb_cy uct vct uu_cx uu_cy vv_cx vv_cy utf vtf'
        ).split())
        self.assertCountEqual(state, (
            't s tb sb u v up vp ub vb ubp vbp h0 h0p h0f h0bf utf vtf isb isc ist'
        ).split())
        for name, value in state.items():
            np.testing.assert_array_equal(value, initial[name])
        np.testing.assert_array_equal(state['utf'], initial['uu_cx'])
        np.testing.assert_array_equal(state['vtf'], initial['vv_cy'])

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
                           u=.3, v=.4, up=.3, vp=.4, utf=7., vtf=-9.)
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

    def test_midnight_preserves_transport_and_input(self):
        state = self.model().state
        pairs = dict(up='u', vp='v', tb='t', sb='s', h0p='h0', h0f='h0',
                     h0bf='h0', ubp='ub', vbp='vb')
        state.update(dict.fromkeys(pairs, -999.))
        prior = state.copy()
        after = midnight(state)
        self.assertEqual(state, prior)
        self.assertEqual(list(after), list(state))
        for key, source in pairs.items():
            self.assertEqual(after[key], prior[source])
        self.assertEqual((after['utf'], after['vtf']), (7., -9.))
        for key in ('isb', 'isc', 'ist'):
            self.assertIsInstance(after[key], np.int32)
            self.assertEqual(after[key], 0)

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
        self.assertEqual((state['utf'], state['vtf']), (7., -9.))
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
