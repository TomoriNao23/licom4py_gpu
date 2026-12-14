"""Command-line behavior and tiny synthetic LICOM4 streams, without model inputs."""
# 2026-12-14 — Pin the defaults, timing boundaries and reference comparisons shared by scripts.
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timedelta
from io import StringIO
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
with patch.object(sys, 'path', [str(SCRIPTS), *sys.path]):
    import bench_ocean
    import check_ocean
    import compare_ocean_snapshot
    import ocean_reference
    import run_ocean


class OceanCLI(unittest.TestCase):
    def setUp(self):
        config = patch.object(bench_ocean.jax, 'config', SimpleNamespace(x64_enabled=True))
        config.start()
        self.addCleanup(config.stop)

    def test_root_defaults_and_explicit_overrides(self):
        with patch.dict(os.environ, LICOM_NAMELIST='unused'):
            _, cfg = run_ocean.parse_run(['--root', '.'])
            self.assertEqual((cfg.nx, cfg.hot, cfg.isopyc_gm, cfg._total_baroclinic_steps),
                             (192, False, False, 6))
            _, opts = bench_ocean.parse_benchmark(['--root', '.'])
            self.assertTrue(opts['hot'] and opts['gm'])
        _, cfg = run_ocean.parse_run(['--root', '.', '--resolution', '768', '--steps', '2',
                                      '--am-hor', '12345', '--no-gm'])
        self.assertEqual((cfg.nx, cfg.ny, cfg.baroclinic_dt, cfg.barotropic_dt), (768, 768, 300, 15))
        self.assertEqual((cfg.am_hor, cfg.isopyc_gm, cfg._total_baroclinic_steps), (12345, False, 2))

    def test_shared_namelist_overrides(self):
        argv = ['--namelist', str(SCRIPTS / 'namelist.c192'), '--devices', '1', '--no-hot', '--no-gm']
        _, cfg = run_ocean.parse_run(argv)
        _, opts = bench_ocean.parse_benchmark(argv)
        self.assertEqual((cfg.pdev, cfg.hot, cfg.isopyc_gm), (1, False, False))
        self.assertEqual((opts['devices'], opts['hot'], opts['gm']), (1, False, False))
        self.assertIsNone(opts['restart_path'])
        self.assertNotIn('gm_bf_scale', opts)

    def test_invalid_options(self):
        for parse, extra in ((run_ocean.parse_run, ['--restart-path', 'tile{tile}']),
                             (run_ocean.parse_run, ['--compare', '.', '--max-error', 'nan']),
                             (bench_ocean.parse_benchmark, ['--model-kwargs', '[]']),
                             (bench_ocean.parse_benchmark, ['--max-error', '-1'])):
            with self.subTest(extra=extra), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                parse(['--root', '.', *extra])

    def test_comparison_requires_history_and_scales_salinity(self):
        with self.assertRaisesRegex(ValueError, 'sb'):
            bench_ocean.compare({'s': 0.}, {'s': 0., 'sb': 0.})
        errors = bench_ocean.compare({'s': .25, 'sb': -.125}, {'s': 0., 'sb': 0.})
        self.assertEqual((errors['s']['max_abs'], errors['sb']['max_abs']), (250, 125))

    def test_first_call_and_warmup_excluded_from_samples(self):
        class Model:
            step = 0
            time = datetime(2115, 1, 1)
            dt = timedelta(seconds=1200)
            state = {'t': 0}

            def advance(self):
                self.step += 1
                self.time += self.dt
                self.state = {'t': self.step}

        base = Model()
        args = SimpleNamespace(steps=4, warmup=2, samples=3)
        with patch.object(bench_ocean, 'perf_counter', side_effect=range(12)), \
                patch.object(bench_ocean.jax, 'block_until_ready') as wait, redirect_stdout(StringIO()):
            result, state = bench_ocean.benchmark(base, 'reference', args)
        self.assertEqual([call.args[0]['t'] for call in wait.call_args_list], [1, 3, 7, 11, 15])
        self.assertEqual((base.step, state['t'], result['step_count']), (0, 15, 15))
        self.assertEqual((result['stable_steps'], result['stable_physical_seconds']), (12, 14400))
        self.assertEqual((result['stable_wall_seconds'], result['median_s_per_step']), (3, .25))


class OceanReference(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def stream(self, stage, face, **arrays):
        base = self.root / f'{stage}.tile{face}'
        with open(f'{base}.txt', 'w') as metadata, open(f'{base}.bin', 'wb') as binary:
            for name, array in arrays.items():
                print(name, array.dtype.str, *array.shape, file=metadata)
                binary.write(array.tobytes(order='F'))

    def test_native_and_padded_comparisons(self):
        values = np.arange(6*2*8*8, dtype=float).reshape(6, 2, 8, 8)
        state = dict(h0=values[:, 0].copy(), ub=values[:, 0]+1, vb=values[:, 0]+2,
                     u=values, v=values+3, t=values+4, s=values+5)
        for face in range(1, 7):
            tile = {k: v[face-1] for k, v in state.items()}
            self.stream('barotr', face, **{k: tile[k] for k in ('h0', 'ub', 'vb')})
            self.stream('baroclinic', face, u=tile['u'].transpose(1, 2, 0), v=tile['v'].transpose(1, 2, 0))
            self.stream('convection', face, at=np.stack((tile['t'], tile['s'])).transpose(2, 3, 1, 0))
        state['s'][0, 1, 4, 3] += .125
        state['h0'][0, 3, 3] += .25
        state['u'][0, 0, 2, 2] += 1
        native = {k: v[run_ocean.NATIVE] for k, v in state.items()}
        live = dict(run_ocean.metrics(self.root, state))
        snapshot = dict(ocean_reference.metrics(self.root, native, padded=False))
        self.assertEqual(tuple(live), ('h0', 'ub', 'vb', 'u', 'v', 't', 's'))
        for k in live:
            np.testing.assert_array_equal(live[k], snapshot[k])
        wet = np.ones_like(live['s'], dtype=bool)
        wet[0, :, 0, 0] = False
        with redirect_stdout(StringIO()) as log:
            peaks = run_ocean.report(live.items(), wet)
            run_ocean.check_peaks(peaks, 125)
        self.assertEqual(peaks, dict(h0=.25, ub=0, vb=0, u=0, v=0, t=0, s=125))
        self.assertIn('wet_rms=0.000000000e+00', log.getvalue().splitlines()[0])
        self.assertIn('peak_1based=(1, 2, 2, 1)', log.getvalue())
        with self.assertRaisesRegex(AssertionError, 's'):
            run_ocean.check_peaks(peaks, 124)

    def test_grid_axis_order_and_truncated_skipped_record(self):
        grid = np.arange(2*2*4*5).reshape(2, 2, 4, 5)
        self.stream('grid', 1, a_c2l=grid, a_da=grid[0, 0])
        data = run_ocean.read_tile(self.root, 'grid', 1, ('a_c2l',))
        np.testing.assert_array_equal(data['a_c2l'], grid.transpose(2, 3, 0, 1))
        path = self.root / 'grid.tile1.bin'
        path.write_bytes(path.read_bytes()[:-1])
        with self.assertRaisesRegex(ValueError, 'truncated a_da'):
            run_ocean.read_tile(self.root, 'grid', 1, ('a_c2l',))

    def test_face_shape_cannot_broadcast(self):
        self.stream('barotr', 1, h0=np.zeros((8, 8)))
        self.stream('barotr', 2, h0=np.zeros((1, 8)))
        with self.assertRaisesRegex(ValueError, 'barotr.tile2 h0'):
            ocean_reference.read_faces(self.root, 'barotr', ('h0',))

    def test_bottom_layer_included_only_in_cell_mask(self):
        kmt = np.array([[[0, 1, 2]]])
        np.testing.assert_equal(compare_ocean_snapshot._wet_cells(kmt, 2).sum(axis=1), kmt)
        np.testing.assert_equal(check_ocean._wet_interfaces(kmt, 2).sum(axis=1), [[[0, 0, 1]]])
        for invalid in (np.nan, -1, 1.5, 3):
            with self.assertRaises(ValueError):
                compare_ocean_snapshot._wet_cells(np.array([[[invalid]]]), 2)

    def test_readyc_only_checks_defined_halo_points(self):
        data = np.zeros((6, 2, 8, 8))
        refs = {k: data[0].copy() for k in ('advx', 'dlu')}
        data[1, 0, 2, 3] = 1  # First halo relative to the native two-by-two interior.
        with patch.object(check_ocean, 'read_tile', return_value=refs), redirect_stdout(StringIO()):
            failed = check_ocean.compare('.', 'readyc', {'advx': data, 'dlu': data})
        self.assertEqual(failed, ['readyc.dlu'])

    def test_mixing_comparison_excludes_inactive_interfaces(self):
        kmt = np.full((6, 8, 8), 2)
        data = np.zeros((6, 2, 2, 8, 8))
        refs = {'akt': data[0].copy()}
        data[:, :, 1] = np.nan
        with patch.object(check_ocean, 'read_tile', return_value=refs), redirect_stdout(StringIO()):
            self.assertEqual(check_ocean.compare('.', 'readyc', {'akt': data}, kmt=kmt), [])
            data[1, 0, 0, 4, 3] = 1
            self.assertEqual(check_ocean.compare('.', 'readyc', {'akt': data}, kmt=kmt), ['readyc.akt'])


if __name__ == '__main__':
    unittest.main()
