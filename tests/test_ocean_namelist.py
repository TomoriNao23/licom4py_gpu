"""Unified W92 and forced-ocean configuration, calendar and active switches."""
# 2026-12-14 — Check ocean RCCL layout and launcher selection without a Slurm allocation.
from configparser import ConfigParser
from dataclasses import replace
from datetime import datetime
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import jax.numpy as jnp
import numpy as np

from licom import NamelistError
from licom.isopyc.flux import _gm_diffusivity
from licom.ocean_model import ocean_options
from licom.readnamelist import Namelist

ROOT = Path(__file__).resolve().parents[1]
C192 = ROOT / 'scripts/namelist.c192'
C384 = ROOT / 'scripts/namelist.c384'
C768 = ROOT / 'scripts/namelist.c768'
W92 = ROOT / 'scripts/namelist'
CONFIG_ERRORS = (NamelistError, ValueError)


class OceanNamelistTests(unittest.TestCase):
    def test_w92_rk_order(self):
        for order in (2, 3):
            self.assertEqual(Namelist.create(W92, rk_barotr=order).rk_barotr, order)
        with self.assertRaises(CONFIG_ERRORS):
            Namelist.create(W92, rk_barotr=4)

    def edited(self, source=C192, **sections):
        """Keep paths relative to a temporary namelist, away from the project."""
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / 'case.ini'
        config = ConfigParser(interpolation=None)
        with source.open(encoding='utf-8') as stream:
            config.read_file(stream)
        for group, values in sections.items():
            config[group].update(values)
        with path.open('w', encoding='utf-8') as stream:
            config.write(stream)
        return path

    def test_coexist_and_date(self):
        self.assertEqual(Namelist.create(W92).case, 'w92case2')
        cfg = Namelist.create(C192)
        self.assertEqual(cfg.case, 'ocean')
        self.assertEqual((cfg.nx, cfg.ny, cfg.npz, cfg.halo), (192, 192, 30, 3))
        self.assertIn('{end}', cfg.snapshot)
        self.assertEqual(cfg.snapshot_path.name, 'C192_21200101T000000.nc')
        self.assertEqual(cfg._end_datetime, datetime(2120, 1, 1))
        self.assertEqual(cfg._total_baroclinic_steps, 1826 * 72)
        self.assertEqual(cfg._total_barotropic_steps, 1826 * 72 * 20)
        model = ocean_options(cfg)
        self.assertEqual((model['resolution'], model['dtc'], model['dtb']), (192, 1200, 60))
        self.assertEqual(model['devices'], cfg.pdev)
        self.assertTrue(model['hot'] and model['gm'] and model['iso_bf'])
        self.assertEqual(model['files'].ts, '')
        self.assertIn('21150101.000000.licom_res.tile{tile}', model['restart_path'])
        self.assertNotIn('gm_constant', model)
        longer = replace(cfg, integration_years=11)
        self.assertEqual(longer._total_baroclinic_steps, 4018 * 72)
        self.assertEqual(longer.snapshot_path.name, 'C192_21260101T000000.nc')

    def test_shared_viscosity_controls(self):
        for source in (W92, C192, C384, C768, ROOT / "scripts/namelist.c192.manual7500_10y"):
            cfg = Namelist.create(source)
            self.assertEqual(cfg.viscosity_rates, (0., 0.))
            self.assertEqual((cfg.div_visc_r, cfg.vort_visc_r), (1/108, 1/108))
            for div, vort in ((1, 0), (0, 1), (1, 1)):
                path = self.edited(source, physics=dict(use_div_visc=str(div), use_vort_visc=str(vort),
                                                        div_visc_r="0.002", vort_visc_r="0.003"))
                active = Namelist.create(path)
                self.assertEqual(active.viscosity_rates, (div * .002, vort * .003))
                if active.case == 'ocean':
                    options = ocean_options(active)
                    self.assertEqual((options['use_div_visc'], options['use_vort_visc']), (div, vort))
                    self.assertEqual(options['am_hor'], cfg.am_hor)
            old = self.edited(source)
            old.write_text(''.join(line for line in old.read_text().splitlines(True)
                                   if not line.startswith(('use_div_visc', 'use_vort_visc'))))
            self.assertEqual(Namelist.create(old).viscosity_rates, (0., 0.))

    def test_invalid_viscosity_controls(self):
        for source in (W92, C192):
            for name, value in (("use_div_visc", "-1"), ("use_vort_visc", "2"),
                                ("use_div_visc", "0.5"), ("div_visc_r", "-0.04"),
                                ("div_visc_r", "nan"), ("vort_visc_r", "inf")):
                with self.subTest(case=source, key=name), self.assertRaises(CONFIG_ERRORS):
                    Namelist.create(self.edited(source, physics={name: value}))

    def test_calendar_month_and_days(self):
        # January 31 + one calendar month clips to leap day, then adds two days.
        cfg = replace(Namelist.create(C192), start_year=2116, start_day=31,
                      integration_years=None, integration_months=1, integration_days=2)
        self.assertEqual(cfg._end_datetime, datetime(2116, 3, 2))
        self.assertEqual(cfg._total_baroclinic_steps, 31 * 72)
        self.assertEqual(cfg.snapshot_path.name, 'C192_21160302T000000.nc')

    def test_environment_and_explicit_path(self):
        with patch.dict(os.environ, LICOM_NAMELIST=str(C384)):
            self.assertEqual(Namelist.create().nx, 384)
            self.assertEqual(Namelist.create(C192).nx, 192)
            self.assertEqual(Namelist.create(W92).case, 'w92case2')

    def test_snapshot_environment_and_relative_path(self):
        path = self.edited(output={'snapshot': '$TEST_OCEAN_SUBDIR/result_{end}.nc'})
        with patch.dict(os.environ, TEST_OCEAN_SUBDIR='local'):
            cfg = Namelist.create(path)
            shorter = replace(cfg, integration_years=None, integration_days=1)
            expected = path.parent.resolve() / 'local/result_21150102T000000.nc'
            self.assertEqual(shorter.snapshot_path, expected)
            self.assertIsNone(replace(cfg, snapshot='').snapshot_path)

    def test_automatic_ocean_mode(self):
        for path, modes in ((C192, ('loop', 'resident', 'loop')),
                            (C384, ('loop', 'resident', 'resident')),
                            (C768, ('loop', 'resident', 'loop'))):
            cfg = Namelist.create(path)
            self.assertEqual(cfg.mode, 'auto')
            for n, mode in enumerate(modes, 1):
                with self.subTest(path=path, n=n):
                    self.assertEqual(Namelist.create(path, pdev=n).ocean_mode, mode)
                    self.assertEqual(replace(cfg, pdev=n).ocean_mode, mode)
            self.assertEqual(replace(cfg, pdev=6).ocean_mode, 'resident')
            for forced in ('reference', 'resident', 'loop'):
                self.assertEqual(Namelist.create(path, pdev=1, mode=forced).ocean_mode, forced)
        with self.assertRaises(CONFIG_ERRORS):
            Namelist.create(C192, mode='invalid')

    def test_make_layout_agrees_with_model(self):
        for path in (C192, C384, C768):
            with self.subTest(path=path):
                cfg = Namelist.create(path)
                output = subprocess.check_output(
                    [sys.executable, str(ROOT / 'scripts/read_namelist.py'), '--make', str(path)],
                    text=True,
                )
                layout = dict(token.split('=', 1) for token in output.split())
                self.assertEqual(layout['IS_OCEAN'], '1')
                self.assertEqual(int(layout['GRID_NX']), cfg.nx)
                self.assertEqual(int(layout['DEVICES']), ocean_options(cfg)['devices'])
                self.assertEqual(layout['NAMELIST_HALO_BACKEND'], 'jax')
                self.assertEqual((layout['NODES'], layout['RANKS']), ('1', '1'))

    def test_ocean_rccl_whole_faces(self):
        for path, devices in ((C192, 2), (C384, 3), (C768, 6)):
            config = self.edited(path, gpu_mesh={'halo_backend': 'rccl', 'pdev': str(devices)})
            cfg = Namelist.create(config)
            self.assertEqual((cfg.halo_backend, cfg.pdev), ('rccl', devices))
        for layout in (dict(pdev=1), dict(pdev=4), dict(process=2), dict(node=2, process=2),
                       dict(px=2, py=2)):
            with self.subTest(layout=layout), self.assertRaises(CONFIG_ERRORS):
                Namelist.create(C192, halo_backend='rccl', **layout)
        for path, backend in ((W92, 'rccl'), (C192, 'mpi'), (C192, 'nccl')):
            with self.subTest(backend=backend), self.assertRaisesRegex(NamelistError, 'halo_backend'):
                Namelist.create(path, halo_backend=backend)

    @staticmethod
    def make_preview(target, path, *, site='huan', platform='rocm', backend=None):
        env = {k: v for k, v in os.environ.items()
               if not k.startswith(('LICOM_', 'SLURM_', 'MAKEFLAGS', 'MAKEOVERRIDES'))}
        if backend is not None:
            env['LICOM_HALO_BACKEND'] = backend
        return subprocess.run(['make', '-n', target, f'NAMELIST={path}', f'LICOM_SITE={site}',
                               f'JAX_PLATFORMS={platform}', f'LICOM_PYTHON={sys.executable}'],
                              cwd=ROOT, env=env, capture_output=True, text=True)

    def test_make_rccl_launch_and_build(self):
        path = self.edited(gpu_mesh={'halo_backend': 'rccl', 'pdev': '3'})
        for target in ('_step', '_benchmark'):
            result = self.make_preview(target, path)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('src/native_halo/liblicom_rccl.so', result.stdout)
            for flag in ('--mpi=none', '--nodes=1', '--ntasks=1', '--gres=dcu:3'):
                self.assertIn(flag, result.stdout.split())
        result = self.make_preview('native-rccl', path.with_name('unused.ini'))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('bash src/native_halo/build.sh rccl', result.stdout)

    def test_make_rccl_rejects_mismatch_before_submission(self):
        path = self.edited(gpu_mesh={'halo_backend': 'rccl'})
        for target in ('run', 'native-rccl'):
            for site, platform in (('huan', 'cpu'), ('dkrz', 'cuda')):
                result = self.make_preview(target, path, site=site, platform=platform)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('JAX_PLATFORMS=rocm', result.stderr)
        for config, backend in ((path, 'jax'), (C192, 'rccl')):
            result = self.make_preview('run', config, backend=backend)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('conflicts with ocean', result.stderr)

    def test_custom_path_and_coefficients(self):
        path = self.edited(
            time_params={'start_year': '2116', 'start_month': '3'},
            input={'root': 'data', 'vertical': 'custom.nc'},
            physics={'am_hor': '321.5', 'iso_bf': 'false', 'gm_constant': '733',
                     'gm_bf_scale': 'unused', 'lmars2_speed': '2.5', 'restoring_days': '8'},
        )
        model = ocean_options(Namelist.create(path))
        self.assertEqual(model['am_hor'], 321.5)
        self.assertEqual(model['restoring_days'], 8.)
        self.assertEqual(model['lmars2_speed'], 2.5)
        self.assertEqual(model['gm_constant'], 733.)
        self.assertNotIn('gm_bf_scale', model)
        self.assertEqual(model['files'].vertical, path.parent.resolve() / 'data/custom.nc')
        self.assertIn('21160301', model['restart_path'])

    def test_c384(self):
        cfg = Namelist.create(C384)
        model = ocean_options(cfg)
        self.assertEqual((model['resolution'], model['dtc'], model['dtb']), (384, 600, 30))
        self.assertEqual(cfg._total_baroclinic_steps, 12)
        self.assertEqual(cfg._end_datetime, datetime(2115, 1, 1, 2))
        self.assertFalse(model['hot'])
        self.assertIsNone(model.get('restart_path'))
        self.assertIn('TSinitial.tile{tile}', model['files'].ts)
        self.assertTrue(model['gm'])

    def test_c768(self):
        cfg = Namelist.create(C768)
        model = ocean_options(cfg)
        self.assertEqual((model['resolution'], model['dtc'], model['dtb']), (768, 300, 15))
        self.assertEqual(cfg._total_baroclinic_steps, 24)
        self.assertEqual(cfg._total_barotropic_steps, 480)
        self.assertEqual(cfg._end_datetime, datetime(2115, 1, 1, 2))
        self.assertFalse(model['hot'])
        self.assertTrue(model['gm'])
        self.assertEqual(model['am_hor'], 15000.)
        self.assertIn('C768/2025-05-27.C768.TSinitial.tile{tile}', model['files'].ts)
        self.assertIn('C768/kmt_C768.tile{tile}', model['files'].kmt)
        self.assertIn('C768/2025-05-30.frc.C768.tile{tile}', model['files'].forcing)

    def test_active_only(self):
        path = self.edited(physics={'iso_bf': 'unused', 'ahisop': 'unused'})
        with self.assertRaises(CONFIG_ERRORS):
            ocean_options(Namelist.create(path))
        model = ocean_options(Namelist.create(path, isopyc_gm=False))
        self.assertFalse(model['gm'])
        self.assertFalse(set(model) & {'iso_bf', 'iso_ldd97', 'gm_constant', 'gm_bf_scale', 'ahisop'})
        path = self.edited(physics={'gm_constant': 'unused'}, input={'ts': 'no_tile'})
        self.assertNotIn('gm_constant', ocean_options(Namelist.create(path)))
        path = self.edited(C384, input={'restart': 'no_tile'})
        self.assertIsNone(ocean_options(Namelist.create(path)).get('restart_path'))

    def test_unknown_physics(self):
        for bad in ('ah_hor', 'restore_sst', 'am_hor_'):
            with self.subTest(key=bad):
                path = self.edited(physics={bad: '1'})
                with self.assertRaises(CONFIG_ERRORS):
                    ocean_options(Namelist.create(path))

    def test_invalid(self):
        cfg = Namelist.create(C192)
        for values in (dict(am_hor=-1.), dict(restoring_days=0.), dict(ahisop=np.nan),
                       dict(baroclinic_dt=601), dict(nx=30, ny=30), dict(pdev=5),
                       dict(start_hour=1), dict(npz=1), dict(halo=1)):
            with self.subTest(values=values), self.assertRaises(CONFIG_ERRORS):
                ocean_options(replace(cfg, **values))
        with self.assertRaises(CONFIG_ERRORS):
            ocean_options(Namelist.create(self.edited(input={'kmt': 'no_tile'})))

    def test_thickness_diffusion_switch(self):
        wet=jnp.ones((1,3,1,1))
        iso=dict(iso_bf=True,tmask=wet,athkdf=1000.*wet)
        topo=dict(vit=wet,kmt=jnp.full((1,1,1),3))
        args=(jnp.zeros((1,1,1)),wet[:,1:],topo,jnp.array([0.,-1.,-2.,-3.]))
        coeff,_=_gm_diffusivity(iso,*args,bf_scale=1444.,constant=788.)
        np.testing.assert_array_equal(np.array(coeff).ravel(),[1444.,1444.,1000.])
        coeff,_=_gm_diffusivity(dict(iso,iso_bf=False),*args,bf_scale=1444.,constant=788.)
        np.testing.assert_array_equal(np.array(coeff).ravel(),[788.,788.,788.])
