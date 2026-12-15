"""Offline comparison of matching LICOM diagnostic dates and small NetCDF fields."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

try:
    from netCDF4 import Dataset
except ImportError:
    Dataset = None

with patch.object(sys, 'path', [str(Path(__file__).resolve().parents[1] / 'scripts'), *sys.path]):
    import compare_viscosity as compare


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.folders = {k: self.root / k for k in compare.CASES}
        for folder in self.folders.values():
            folder.mkdir()
        self.metrics = self.root / 'grid.npz'

    def log(self, days, case, overrides=None):
        with (self.folders[case] / 'daily.jsonl').open('w') as stream:
            for d in days:
                row = dict(day=d, step=72*d, time=compare.midnight(d).isoformat(),
                           umax=1+d/1000, umax_coast=0.5, hmax=1., hrms=0.25,
                           hmin_total=40., ke=0.01, tmean=5+d/100, smean=35., u_dry=0.,
                           ubar_dry=0.1 if case == 'old' and d == 0 else 0., closed_max=0.,
                           wet_count=compare.WET_COUNTS[case])
                row.update((overrides or {}).get(d, {}))
                print(json.dumps(row), file=stream)

    def test_calendar_and_incomplete_rows(self):
        self.log(range(733), 'dv', {1: {'ke': float('nan')}, 4: {'step': 5}})
        self.log(range(732), 'wet')
        self.log(range(732), 'old', {4: {'umax': 12.}, 5: {'closed_max': 0.125}})
        with (self.folders['wet'] / 'daily.jsonl').open('a') as log:
            log.write('{"day":732')
        result = compare.compare(self.folders, self.metrics)
        self.assertFalse(result['data_complete'])
        self.assertEqual(result['overall']['days'], 729)
        self.assertEqual([x['days'] for x in result['annual'][:3]], [363, 366, 0])
        self.assertEqual(result['annual'][1]['first'], 366)
        self.assertEqual(result['annual'][1]['last'], 731)
        self.assertTrue(result['annual'][1]['complete'])
        self.assertAlmostEqual(result['annual'][1]['cases']['wet']['delta_tmean'], 3.66)
        self.assertAlmostEqual(result['overall']['cases']['old']['umax'], 1.731)
        self.assertEqual(result['overall']['cases']['old']['closed_max_day'], 5)
        self.assertEqual(result['progress']['old']['initial']['ubar_dry'], 0.1)
        self.assertIn('非有限值', compare.markdown(result))
        json.dumps(result, allow_nan=False)

    def test_unavailable_experiment(self):
        self.log([0, 1, 2], 'dv')
        self.log([0, 1], 'wet')
        result = compare.compare(self.folders, self.metrics)
        self.assertEqual(result['overall']['days'], 1)
        self.assertEqual(result['daily_cases'], ['dv', 'wet'])
        self.assertEqual(result['progress']['dv']['last'], 2)
        self.assertIsNone(result['snapshots']['interannual']['ke_m2_s2'])
        self.assertIn('old|无日报', compare.markdown(result))

    def grid(self):
        # The third cell is dry in one experiment. Extra grid rows/columns
        # are halos and must not enter the weighted means.
        a = np.array([[[1., 3., 1e5]]])
        transform = np.broadcast_to(np.eye(2), a.shape + (2, 2)).copy()
        transform[0, 0, 1] = [[0., -1.], [2., 0.]]
        pad = ((0, 0), (3, 3), (3, 3))
        np.savez(self.metrics, a_da=np.pad(a, pad),
                 a_c2l=np.pad(transform, pad + ((0, 0), (0, 0))))

    def snapshot(self, day, amp, case):
        time = compare.midnight(day)
        path = self.folders[case] / f'day{day:05d}_{time:%Y%m%d}.nc'
        with Dataset(path, 'w') as ds:
            for dim, n in [('tile', 1), ('z', 2), ('i', 1), ('j', 3)]:
                ds.createDimension(dim, n)
            ds.model_time = time.isoformat()
            surface = ('tile', 'i', 'j')
            ds.createVariable('kmt', 'i4', surface)[:] = [2, 1, int(case != 'wet')]
            ds.createVariable('h0', 'f8', surface)[:] = [amp, 2*amp, 100*amp]
            for k, values in [('u', [amp, amp, 100*amp]), ('v', [amp, 0, 100*amp])]:
                field = ds.createVariable(k, 'f8', ('tile', 'z', 'i', 'j'))
                field[:] = 1e6
                field[:, 0] = values
        return path

    def historical(self, day):
        source = self.snapshot(day, 1., 'old')
        path = self.folders['old'] / f'day{day:05d}.nc'
        source.rename(path)
        with Dataset(path, 'a') as ds:
            ds.physics = 'login01'
            ds.am_hor = 60000.
            ds.createVariable('z', 'f8', ('z',))[:] = [-5., -20.]
            ds['kmt'][:] = [2, 1, 0]
            ds['u'][:] = np.array([[[[1., 1., 0.]], [[1., 0., 0.]]]])
            ds['v'][:] = np.array([[[[1., 0., 0.]], [[0., 0., 0.]]]])
            for name in ('ub', 'vb'):
                ds.createVariable(name, 'f8', ('tile', 'i', 'j'))[:] = 0.
            ds['ub'][0, 0, 2] = 0.125
            dims = ds['u'].dimensions
            t = np.array([[[[10., 20., 0.]], [[30., 0., 0.]]]])
            ds.createVariable('t', 'f8', dims)[:] = t
            ds.createVariable('s', 'f8', dims)[:] = 0.001*t - 0.020

    @unittest.skipUnless(Dataset, 'netCDF4 required')
    def test_historical_no_daily_and_dv_shorter_than_other_pair(self):
        self.grid()
        self.log(range(732), 'wet')
        for day in (1, 7, 30, 90, 180, 365, 731):
            self.historical(day)
            self.snapshot(day, float(day), 'wet')
        out = self.root / 'out'
        compare.main(['--wet', str(self.folders['wet']), '--old', str(self.folders['old']),
                      '--metrics', str(self.metrics), '--out', str(out), '--target-days', '731'])
        result = json.loads((out / 'comparison.json').read_text())
        self.assertFalse(result['issues'])
        self.assertEqual(result['overall']['days'], 0)
        self.assertIsNone(result['progress']['old']['days'])
        old = result['instantaneous'][0]['cases']['old']
        self.assertAlmostEqual(old['ke'], 4/3)
        self.assertAlmostEqual(old['tmean'], 65/3)
        self.assertAlmostEqual(old['smean'], 15 + 65/3)
        self.assertEqual(old['umax'], 2.)
        self.assertEqual(old['umax_coast'], 2.)
        self.assertEqual(old['ubar_dry'], 0.125)
        self.assertNotIn('closed_max', old)
        self.assertEqual(result['pairs']['wet_old']['interannual']['days'], [365, 731])
        self.assertIn('old|无日报', (out / 'comparison.md').read_text())
        self.log(range(31), 'dv')
        for day in (1, 7, 30):
            self.snapshot(day, 1., 'dv')
        partial = compare.compare(self.folders, self.metrics, 731)
        self.assertEqual(partial['pairs']['wet_old'], result['pairs']['wet_old'])
        self.assertEqual(partial['overall']['days'], 30)
        self.assertEqual(partial['snapshots']['first_month']['days'], [1, 7, 30])
        self.assertEqual(partial['snapshots']['interannual']['days'], [])
        self.assertEqual(len(partial['pairs']['dv_wet']['spatial']), 3)

    def test_coastal_neighbors_cross_cube_seams(self):
        kmt = np.full((6, 5, 5), 10)
        kmt[2, 0, 1] = 0   # Rotated south edge joins tile zero's east edge.
        kmt[1, 0, 1] = 3   # Straight south edge joins tile zero's north edge.
        neighbors = compare.coastal_depth(kmt)
        self.assertEqual(neighbors[0, 3, -1], 0)
        self.assertEqual(neighbors[0, 1, -1], 10)
        self.assertEqual(neighbors[0, -1, 1], 3)
        self.assertEqual(neighbors[2, -1, 1], 10)

    def test_coast_matches_model_at_every_seam(self):
        import jax
        from jax.experimental.shard_map import shard_map
        from jax.sharding import Mesh, PartitionSpec as P
        from licom.kernel import Communication

        class TestMesh(Communication):
            pass

        n = 12
        mesh = Mesh(np.array(jax.devices()[:1]).reshape(1, 1, 1), ('tile', 'x', 'y'))
        TestMesh.configure(3, n, n, mesh, 'jax')
        exchange = jax.jit(shard_map(TestMesh.update_domain, mesh=mesh, in_specs=P(),
                                     out_specs=P(), check_rep=False))
        # Give all four edges distinguishable values, including at the vertices.
        kmt = np.random.default_rng(42).integers(0, 31, (6, n, n), dtype=np.int32)
        mask = np.asarray(exchange(np.pad(kmt, ((0, 0), (3, 3), (3, 3)))))
        neighbors = np.minimum.reduce((mask[:, 2:-4, 3:-3], mask[:, 4:-2, 3:-3],
                                       mask[:, 3:-3, 2:-4], mask[:, 3:-3, 4:-2]))
        np.testing.assert_array_equal(compare.coastal_depth(kmt), neighbors)

    @unittest.skipUnless(Dataset, 'netCDF4 required')
    def test_three_cases_weighting_and_interannual_sampling(self):
        self.grid()
        amps = {1: 1., 7: -1., 30: 0., 90: 20., 180: 10., 365: 1., 731: 3., 732: 50.}
        for k, scale in [('dv', 1.), ('wet', 0.), ('old', -2.)]:
            self.log(range(733), k)
            for day, amp in amps.items():
                self.snapshot(day, scale*amp, k)
        args = [x for k, path in self.folders.items() for x in ('--' + k, str(path))]
        out = self.root / 'report'
        compare.main(args + ['--metrics', str(self.metrics), '--out', str(out), '--target-days', '732'])
        report = json.loads((out / 'comparison.json').read_text())
        self.assertTrue(report['data_complete'], report['issues'])
        self.assertIn('不能代表中尺度', (out / 'comparison.md').read_text())
        snaps = report['snapshots']
        # Geographic vector norms squared are 2 and 4 for unit amplitude.
        year = snaps['interannual']
        self.assertEqual(year['days'], [365, 731])
        self.assertEqual(year['points'], 2)
        self.assertEqual(year['ke_m2_s2'], {'dv': 1.75, 'wet': 0., 'old': 7.})
        self.assertAlmostEqual(snaps['first_month']['ke_m2_s2']['dv'], 1.75*2/3)
        difference = snaps['spatial'][0]['rms_vs_wet']
        self.assertAlmostEqual(difference['dv']['ssh_m'], np.sqrt(3.25))
        self.assertAlmostEqual(difference['old']['velocity_m_s'], 2*np.sqrt(3.5))

    @unittest.skipUnless(Dataset, 'netCDF4 required')
    def test_bad_snapshot_and_missing_point_use_common_support(self):
        self.grid()
        for k in compare.CASES:
            self.log([0, 1, 7, 30, 365], k)
            for day in (1, 7, 30, 365):
                path = self.snapshot(day, float(day) if k == 'dv' else 0., k)
                if k == 'old' and day == 7:
                    with Dataset(path, 'a') as ds:
                        ds['u'][0, 0, 0, 1] = np.nan
                if k == 'dv' and day == 30:
                    with Dataset(path, 'a') as ds:
                        ds.model_time = '2115-01-30T00:00:00'
        result = compare.compare(self.folders, self.metrics, 365)
        snaps = result['snapshots']
        self.assertFalse(result['data_complete'])
        self.assertEqual(snaps['first_month']['days'], [1, 7])
        self.assertEqual(snaps['first_month']['points'], 1)
        self.assertEqual(snaps['first_month']['ke_m2_s2']['dv'], 9.)
        self.assertIsNone(snaps['interannual']['ke_m2_s2'])
        self.assertEqual([d['points'] for d in snaps['spatial']], [2, 1, 2])
        self.assertIn('快照时刻不符', compare.markdown(result))
        json.dumps(result, allow_nan=False)


if __name__ == '__main__':
    unittest.main()
