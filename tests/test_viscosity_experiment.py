"""Calendar, checkpoints and temporal velocity statistics without GPU input files."""
from datetime import timedelta
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import jax.numpy as jnp
import numpy as np

from licom.ocean_model import ocean_options
from licom.readnamelist import Namelist
from viscosity_experiment import CHECKS, N, START, restore, save, surface_stats


class ExperimentTests(unittest.TestCase):
    def model(self):
        shape = (6, 9, 9)
        x = jnp.zeros((6, 1, 9, 9))
        grid = dict(a_da=np.ones(shape), a_c2l=np.broadcast_to(np.eye(2), shape+(2, 2)))
        return SimpleNamespace(resolution=3, state={'u': x, 'v': x}, grid=grid,
                               topo={'kmt': np.ones(shape)}, dt=timedelta(seconds=1200),
                               step=72, time=START + timedelta(days=1))

    def test_calendar_and_schemes(self):
        self.assertEqual(N, 3653)
        self.assertEqual(sorted(CHECKS), [1, 7, 30, 90, 180, 365, 731, 1096, 1461, 1826,
                                          2192, 2557, 2922, 3287, 3653])
        root = Path(__file__).resolve().parents[1] / 'scripts'
        def load(tag):
            cfg = Namelist.create(root / f'namelist.c192.{tag}_10y')
            self.assertEqual(cfg._total_baroclinic_steps, N * 72)
            return ocean_options(cfg)
        wet, dv, old = map(load, ('manual7500', 'dv', 'old60000'))
        self.assertEqual([x['am_hor'] for x in (wet, dv, old)], [7500, 0, 60000])
        self.assertTrue(wet['wet_boundaries'] and dv['wet_boundaries'])
        self.assertFalse(old['wet_boundaries'])
        self.assertNotEqual(wet['files'].kmt, old['files'].kmt)
        for key in ('use_div_visc', 'use_vort_visc'):
            self.assertEqual([x[key] for x in (wet, dv, old)], [0, 1, 0])
        self.assertGreater(dv['vort_visc_r'], 0.)
        self.assertLess(dv['vort_visc_r'], dv['div_visc_r'])
        diff = {k for k in wet if wet[k] != dv[k]}
        self.assertLessEqual(diff, {'am_hor', 'use_div_visc', 'use_vort_visc',
                                    'div_visc_r', 'vort_visc_r'})

    def test_restart_continues_moments(self):
        m, stats = self.model(), {}
        m.state['u'] += 2.
        row = surface_stats(m, stats)
        self.assertEqual(row['surface_eke'], 0.)
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / 'restart.npz'
            save(path, m, 'id', stats)
            new, recovered = self.model(), {}
            with self.assertRaises(ValueError):
                restore(path, new, 'wrong', recovered)
            self.assertEqual(restore(path, new, 'id', recovered), 1)
        m.state['u'] *= -1.
        new.state['u'] *= -1.
        result = surface_stats(new, recovered)
        self.assertEqual(result, surface_stats(m, stats))
        self.assertAlmostEqual(result['surface_ke'], 2.)
        self.assertAlmostEqual(result['surface_eke'], 2.)
        self.assertEqual(result['grid_residual_rms'], 0.)

    def test_dry_values_excluded(self):
        m = self.model()
        m.topo['kmt'][0, 4, 4] = 0
        m.state['u'] = m.state['u'].at[0, 0, 4, 4].set(1.e4)
        result = surface_stats(m, {})
        self.assertEqual(result['surface_ke'], 0.)
        self.assertEqual(result['grid_residual_rms'], 0.)


if __name__ == '__main__':
    unittest.main()
