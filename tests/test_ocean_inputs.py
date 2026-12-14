"""Input conventions from tracer_base, forcing_base and io_restart.

2026-12-14: Exercise partial restarts and malformed grid and profile inputs.
"""
import unittest
import importlib.util
import tempfile
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from licom.initial.ocean import daily_forcing, initial_state, rotate_monthly
from licom.initial.ocean_files import _tiles, read_vertical, check_coordinates


class OceanInputs(unittest.TestCase):
    def setUp(self):
        self.wet = jnp.ones((1, 3, 10, 10)).at[:, :, 3, 4].set(0.)
        self.topo = dict(vit=self.wet, mask=self.wet)
        self.scalar = lambda a, mask=None: a
        self.vector = lambda u, v: (u, v)

    @unittest.skipUnless(jax.config.x64_enabled, 'FP64 reference')
    def test_daily_inverse_rounding(self):
        # 14*(-3) + 17*3 = 9. Dividing by 31 directly differs by one ulp.
        values = jnp.zeros((1,12,10,10)).at[:,11].set(-3.).at[:,0].set(3.)
        out = jax.jit(daily_forcing)({'sss': values, 'su': values}, self.wet, 1, 1)
        self.assertEqual(float(out['su'][0,3,3]), 9.*(1./31.))
        self.assertEqual(float(out['sss'][0,3,4]), 0.)

    def test_hot_and_cold(self):
        tt = jnp.ones((1, 3, 4, 4))
        fields = dict(TT=tt, SS=37 * tt)
        state = initial_state(fields, self.topo, self.scalar, self.vector)
        self.assertAlmostEqual(float(state['s'][0, 0, 3, 3]), .002)
        self.assertEqual(float(state['s'][0, 0, 3, 4]), 0.)
        self.assertEqual(float(state['t'][0, 0, 3, 4]), 1.)
        self.assertEqual(state['ws'].shape, (1, 4, 10, 10))
        np.testing.assert_array_equal(state['u'], 0)
        np.testing.assert_array_equal(state['sb'], state['s'])
        fields.update(SS=-.002 * tt, uo=tt, vo=-tt, ub=tt[:, 0], vb=-tt[:, 0], h0=tt[:, 0])
        calls = []
        def check_mask(a, mask):
            calls.append(mask.shape)
            return a
        state = initial_state(fields, self.topo, check_mask, self.vector)
        np.testing.assert_array_equal(state['s'][..., 3:-3, 3:-3], fields['SS'])
        np.testing.assert_array_equal(state['up'][..., 3:-3, 3:-3], fields['uo'])
        self.assertEqual(calls, [(1, 10, 10), (1, 3, 10, 10), (1, 3, 10, 10)])

    def test_partial_restart_is_not_a_cold_start(self):
        t = jnp.ones((1, 3, 4, 4))
        restart = dict(TT=t, SS=-.002*t, uo=t, vo=t, ub=t[:, 0], vb=t[:, 0], h0=t[:, 0])
        init = jax.jit(lambda fields: initial_state(fields, self.topo, self.scalar, self.vector))
        for key in ('h0', 'uo', 'vo', 'ub', 'vb'):
            with self.subTest(missing=key), self.assertRaisesRegex(ValueError, 'restart'):
                init({k: v for k, v in restart.items() if k != key})
        with self.assertRaisesRegex(ValueError, 'TT and SS'):
            init(dict(TT=t, SS=t[:, :1]))
        for key, bad in [('uo', t[:, :1]), ('h0', t)]:
            with self.subTest(field=key), self.assertRaisesRegex(ValueError, key):
                init({**restart, key: bad})

    def test_invalid_grid_rejected_before_io(self):
        for shape in [(6,), (5, 8, 8, 2), (6, 8, 9, 2), (6, 6, 6, 2), (6, 8, 8, 1)]:
            with self.subTest(shape=shape), self.assertRaisesRegex(ValueError, 'square faces'):
                check_coordinates('unused.tile{tile}.nc', np.zeros(shape))

    @unittest.skipUnless(importlib.util.find_spec("netCDF4"), "netCDF4 required")
    def test_single_layer_and_malformed_profiles(self):
        from netCDF4 import Dataset
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'vertical.nc'
            for malformed in (None, 'zkp', 'c9'):
                with Dataset(path, 'w') as f:
                    f.createDimension('zp', 2)
                    f.createDimension('z', 1)
                    dims = () if malformed == 'zkp' else ('zp',)
                    f.createVariable('zkp', 'f8', dims)[:] = 0. if not dims else (0., -4.)
                    for k in ['to', 'so', 'po'] + [f'c{i}' for i in range(1, 10)]:
                        f.createVariable(k, 'f8', () if k == malformed else ('z',))[:] = 1.
                if malformed:
                    with self.subTest(field=malformed), self.assertRaisesRegex(ValueError, 'layer'):
                        read_vertical(path)
                else:
                    vertical = read_vertical(path)
                    np.testing.assert_array_equal(vertical['odzt'], [.5])
                    self.assertEqual(vertical['c'].shape, (1, 9))

    def test_daily_calendar_and_vector_rotation(self):
        months = jnp.broadcast_to(jnp.arange(1., 13.)[None, :, None, None], (1, 12, 4, 4))
        m = {k: months for k in ('sst', 'sss', 'su', 'sv', 'swv', 'nswv', 'seaice')}
        m.update(sv=months * 2, sss=months + 35.)
        rot = jnp.broadcast_to(jnp.array([[0., 1.], [-1., 0.]]), (1, 10, 10, 2, 2))
        m = rotate_monthly(m, self.topo, rot, self.scalar, self.vector)
        daily = jax.jit(daily_forcing)
        for month, day, value in [(1, 1, (12*14+17)/31), (2, 14, 2.), (2, 29, 2+15/28),
                                  (3, 1, 2.5), (12, 31, (12*15+16)/31)]:
            out = daily(m, self.wet, month, day)
            for k, expected in [('su', 2*value), ('sv', -value), ('sss', value*.001), ('sst', value)]:
                self.assertAlmostEqual(float(out[k][0, 3, 3]), expected, places=5)
                self.assertEqual(float(out[k][0, 3, 4]), 0.)

    @unittest.skipUnless(importlib.util.find_spec("netCDF4"), "netCDF4 required")
    def test_axis_orientation_and_vertical(self):
        from netCDF4 import Dataset
        with tempfile.TemporaryDirectory() as tmp:
            spec = str(Path(tmp) / 'grid.tile{tile}.nc')
            grid = np.zeros((6, 8, 8, 2))
            raw = np.arange(25.).reshape(5, 5)
            for tile in range(1, 7):
                path = spec.format(tile=tile)
                with Dataset(path, 'w') as f:
                    for k, n in [('Time', 1), ('z', 2), ('y', 5), ('x', 5), ('zp', 3)]:
                        f.createDimension(k, n)
                    f.createVariable('TT', 'f8', ('Time', 'z', 'y', 'x'))[:] = raw + tile
                    for k in ('grid_lon', 'grid_lat'):
                        f.createVariable(k, 'f8', ('y', 'x'))[:] = raw + tile
                    for k in ['to', 'so', 'po'] + [f'c{i}' for i in range(1, 10)]:
                        f.createVariable(k, 'f8', ('z',))[:] = (1, 2)
                    f.createVariable('zkp', 'f8', ('zp',))[:] = (0., -2., -10.)
                grid[tile-1, 3:-3, 3:-3] = np.deg2rad(raw.T[1::2, 1::2, None] + tile)
            self.assertLess(check_coordinates(spec, grid), 1.e-14)
            with self.assertRaises(ValueError):
                check_coordinates(spec, grid.swapaxes(1, 2))
            out = _tiles(spec, {'TT': (2, 5, 5)})
            np.testing.assert_array_equal(out['TT'][5, 1], raw.T + 6)
            v = read_vertical(path)
            np.testing.assert_array_equal(v['odzt'], [1., .2])
            np.testing.assert_array_equal(v['c'][:, -1], [1000, 2000])


if __name__ == '__main__':
    unittest.main()
