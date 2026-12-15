"""Coastal invariants independent of a particular model forecast."""
from pathlib import Path
import unittest

import jax.numpy as jnp
import numpy as np

from licom.initial.ocean import initial_state
from licom.initial.topography import build_topography, _boundary_flags
from licom.momentum.bclinic import _mass_flux, external_forces
from licom.momentum.readyc import hmix_momentum, readyc
from licom.ocean_model import ocean_options
from licom.operators.ocean_remap import scalar_edges
from licom.operators.ocean_remap import to_cgrid_flux, to_cgrid, to_dgrid, normal_jump, vinteg
from licom.readnamelist import Namelist
from licom.tracer.ocean_ts import _horizontal_flux, _vertical_flux


def topology(k, dz):
    metric = jnp.ones_like(k, dtype=dz.dtype)
    return build_topography(k, dz, metric, metric, lambda a: a, lambda a, *x, **kw: a,
                            wet_boundaries=True)


class WetBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.one = jnp.ones((1, 14, 14))
        self.wet = self.one.at[:, 4, :].set(0)
        self.tol = 128 * jnp.finfo(self.one.dtype).eps

    def test_select_independently_of_viscosity(self):
        folder = Path(__file__).resolve().parents[1] / 'scripts'
        old = ocean_options(Namelist.create(folder / 'namelist.c192'))
        new = ocean_options(Namelist.create(folder / 'namelist.c192.manual7500_10y', am_hor=0.))
        self.assertFalse(old['wet_boundaries'])
        self.assertTrue(new['wet_boundaries'])
        self.assertEqual(new['am_hor'], 0)
        self.assertEqual(new['restart_path'], old['restart_path'])
        self.assertNotEqual(new['files'].kmt, old['files'].kmt)

    def test_depth_jump_preserves_constant_speed_and_single_thickness(self):
        # Actual depths of six consecutive C192 wet columns.
        depths = [4189.66162109, 2897.53613281, 90., 50., 2327.65625, 3522.00878906]
        h = self.one.at[:, 3:9].set(jnp.asarray(depths)[:, None])
        x = jnp.minimum(h, jnp.roll(h, 1, -2))
        legacy = dict(vit=self.one[:, None], dzph=h, dzph_x=x, dzph_y=h, ohbt_x=1/x, ohbt_y=1/h)
        wet = dict(legacy, open_x=legacy['vit'] > 0, open_y=legacy['vit'] > 0)
        a = self.one
        before = to_cgrid_flux(a, a, 0*a, legacy)[0]
        self.assertLess(float(before[0, 6, 6]), 0.)
        u, v = to_cgrid_flux(a, a, a, wet)
        fx, fy = _mass_flux(a, u, v, wet)
        core = (..., slice(3, -3), slice(3, -3))
        for got, expect in ((u, a), (v, a), (fx, x+1), (fy, h+1)):
            np.testing.assert_allclose(got[core], expect[core], rtol=self.tol)

    def test_single_dry_barrier_and_tangential_extension(self):
        for transpose in (False, True):
            def turn(v):
                return v.swapaxes(-1, -2) if transpose else v
            wet = turn(self.wet)
            # Cell 4 is dry. Cell 3 belongs to a different basin.
            a = turn(self.one.at[:, 3].set(1.e5).at[:, 4].set(jnp.nan))
            c = turn(to_cgrid(a, a, wet, coastal=True)[int(transpose)])
            d = turn(to_dgrid(a, a, wet, coastal=True)[int(not transpose)])
            jump = turn(normal_jump(a, wet, -1 if transpose else -2))
            np.testing.assert_array_equal(c[:, 4:6], 0.)
            np.testing.assert_array_equal(d[:, 5], 1.)
            np.testing.assert_allclose(c[:, 6:9], 1., atol=self.tol)
            np.testing.assert_array_equal(jump[:, 4], 2.e5)
            np.testing.assert_array_equal(jump[:, 5], -2.)
            np.testing.assert_allclose(jump[:, 6:9], 0., atol=self.tol)

    def test_no_tracer_flux_through_land_or_below_bottom(self):
        wet = self.wet[:, None]
        for direction in (1., -1.):
            a = self.one[:, None].at[:, :, 3].set(1.e5).at[:, :, 4].set(jnp.nan)
            a = a.at[:, :, 6].set(2.)
            fx = _horizontal_flux(a, jnp.full_like(a, direction), wet, coastal=True)
            np.testing.assert_array_equal(fx[:, :, 4:6], 0.)
            if direction > 0:
                np.testing.assert_array_equal(fx[:, :, 6, 6], 1.)
            else:
                self.assertTrue(np.isfinite(fx[:, :, 6, 6]).all())
            w = jnp.full((1, 10, 14, 14), direction)
            water = jnp.ones_like(w[:, :-1]).at[:, 5:].set(0.)
            z = jnp.where(water, jnp.arange(9)[None, :, None, None], jnp.nan)
            fz = _vertical_flux(z, w, water)
            np.testing.assert_array_equal(fz[:, 5:], 0.)
            self.assertEqual(float(fz[0, 4, 6, 6]), 4 if direction > 0 else -3)
            self.assertTrue(np.isfinite(fz).all())

    def test_short_tracer_stencil_linear_and_extremum(self):
        x = jnp.arange(14.)[:, None]
        for direction in (1., -1.):
            for fill in (0., 42., jnp.nan):
                for lo, hi in ((5, 9), (6, 8)):
                    wet = ((x >= lo) & (x < hi))[None, None] * self.one[:, None]
                    a = jnp.where(wet, x + 4., fill)
                    def face(q):
                        return _horizontal_flux(q, wet * direction, wet, coastal=True)[0, 0, 7, 6] / direction
                    donor = 10. if direction > 0 else 11.
                    self.assertEqual(float(face(a)), 10.5 if lo == 5 else donor)
                    index = 6 if direction > 0 else 7
                    self.assertEqual(float(face(a.at[:, :, index].set(21.))), 21.)

    def test_y_stencil_checks_its_own_axis(self):
        wet = jnp.ones((1, 1, 14, 14), bool).at[..., 7].set(False).at[..., 4].set(False)
        flags = _boundary_flags(wet, along_i=False, wet_boundaries=True)
        self.assertEqual(int(flags[0, 0, 7, 7]), 23)
        x = _boundary_flags(wet.swapaxes(-2, -1), along_i=True, wet_boundaries=True)
        self.assertEqual(int(x[0, 0, 7, 7]), 24)

    def test_constant_depth_has_no_spurious_coastal_slope(self):
        k = self.wet.at[..., 7].set(0) * 6
        topo = topology(k, jnp.ones(6))
        for key in ('hbx', 'hby'):
            np.testing.assert_array_equal(topo[key], 0.)

    def test_layer_gradient_matches_external_force_across_steps(self):
        from licom.momentum.bclinic import gradient
        rng = np.random.default_rng(42)
        k = rng.choice([0, 1, 5, 6, 8], size=self.one.shape)
        dz = jnp.arange(1., 9.)
        topo = topology(k, dz)
        a = self.one
        metric = dict(rdx=a, rdy=a)
        h = jnp.asarray(rng.normal(size=k.shape)) * (k > 0)
        expected = external_forces(h, 0*a, 0*a, a, a, topo, metric)[:2]
        filled = jnp.where(k > 0, h, jnp.nan)
        for g, ref in zip(external_forces(filled, 0*a, 0*a, a, a, topo, metric), expected):
            np.testing.assert_array_equal(g, ref)
        layers = jnp.where(topo['vit'], h[:, None], jnp.nan)
        for g, ref in zip(gradient(layers, topo, metric), expected):
            mean = vinteg(g, dz, topo['ohbt'], topo['vit'])
            core = (..., slice(3, -3), slice(3, -3))
            np.testing.assert_allclose(mean[core], ref[core], atol=self.tol)
            self.assertTrue(np.isfinite(g).all())

    def test_external_pressure_work_and_reflection(self):
        # An enclosed basin, a one-cell island, a shallow sill, unit metrics.
        n = 14
        rng = np.random.default_rng(3581)
        k = np.zeros((1, n, n), int)
        k[:, 3:-3, 3:-3] = 6
        k[:, 7, 7] = 0
        k[:, 6, 3:-3] = 1
        topo = topology(k, jnp.arange(1., 7.))
        area = self.one
        metric = dict(rdx=area, rdy=area)
        h, u, v = (jnp.asarray(rng.normal(size=k.shape)) * (k > 0) for _ in range(3))
        gx, gy, px, py = external_forces(h, u, v, area, area, topo, metric)
        uc, vc = to_cgrid_flux(u, v, h, topo)
        fx, fy = topo['dzph_x'] * uc, topo['dzph_y'] * vc
        div = jnp.roll(fx, -1, -2) - fx + jnp.roll(fy, -1, -1) - fy
        work = jnp.sum(h * div + topo['dzph'] * (u * gx + v * gy))
        np.testing.assert_allclose(work, 0., atol=30*self.tol)
        self.assertGreater(float(jnp.sum(topo['dzph'] * (u * px + v * py))), 0.)
        np.testing.assert_allclose(jnp.sum(div), 0., atol=30*self.tol)

    def test_pressure_linear_ramp_wall_and_one_cell_channel(self):
        for axis in (-2, -1):
            def turn(v):
                return v.swapaxes(-1, -2) if axis == -1 else v
            k = self.one.at[:, 4].set(0).at[:, 8].set(0).at[:, 10].set(0)
            topo = topology(turn(k), jnp.ones(1))

            def edges(p):
                field = turn(jnp.where(k, p, jnp.nan))
                x, y = scalar_edges(field, topo['boundary_x'], topo['boundary_y'], coastal=True)
                return turn(x if axis == -2 else y)

            p = self.one * jnp.arange(14.)[:, None]
            face = edges(p)
            np.testing.assert_allclose(face[0, 5:9, 6], [4.5, 5.5, 6.5, 7.5], atol=self.tol)
            np.testing.assert_array_equal(face[0, 9:11, 6], 9.)
            np.testing.assert_array_equal(edges(p.at[:, 7].set(4))[0, 5, 6], 5.)
            np.testing.assert_allclose(edges(self.one)[0, 5:11, 6], 1., atol=self.tol)

    def test_shoaled_restart_preserves_shear_and_barotropic_mean(self):
        dz = jnp.arange(1., 7.)
        topo = topology(self.one * 5, dz)
        sample = jnp.arange(6.)[None, :, None, None] * self.one[:, None, 3:-3, 3:-3]
        sample = sample.at[:, 5].set(jnp.nan)
        bar = 0.3 * self.one[:, 3:-3, 3:-3]
        fields = dict(uo=sample, vo=-sample, ub=bar, vb=-bar, h0=bar,
                      TT=jnp.zeros_like(sample), SS=jnp.zeros_like(sample))
        state = initial_state(fields, topo, lambda a, mask: a, lambda a, b: (a, b), dzp=dz)
        for name in ('u', 'v'):
            a = state[name]
            mean = vinteg(a, dz, topo['ohbt'], topo['vit'])
            np.testing.assert_allclose(mean, state[name+'b'], atol=self.tol)
            np.testing.assert_array_equal(a[:, 5], 0)
            np.testing.assert_allclose(jnp.diff(a[:, :5, 6, 6]), 1. if name == 'u' else -1.,
                                       atol=self.tol)

    def test_wall_stress_and_viscosity_not_counted_twice(self):
        one = self.one
        grid = {k:one for k in ('c_dx','d_dy','c_dy','d_dx','rdx','rdy','rda','a_sina')}
        grid.update(a_cosa=0.*one, a_pt=jnp.zeros(one.shape + (2,)),
                    a_gct=jnp.broadcast_to(jnp.eye(2), one.shape + (2, 2)))
        dz = jnp.ones(6)
        topo = topology(self.wet * 6, dz)
        for a in (self.wet, topo['vit']):
            u = jnp.where(a, 2., jnp.nan)
            hu, hv = hmix_momentum(u, -u, grid, dtc=1, am_hor=1., hmix='login01', topo=topo)
            np.testing.assert_array_equal(hu, 0)
            np.testing.assert_array_equal(hv, 0)
        # Uniform vertical profile. The 3-D viscosity and its external-mode
        # counterpart cancel in the coupling term, leaving one RK viscosity.
        u = self.wet * jnp.sin(jnp.arange(14.))
        state = dict(ub=u, vb=u*0, h0=0*one, h0bf=0*one,
                     u=topo['vit']*u[:, None], v=0*topo['vit'])
        vertical = dict(dzp=dz, odzp=dz, odzt=dz)
        def run(am):
            return readyc(state, dict(su=0*one, sv=0*one), 0*topo['vit'], topo, vertical, grid,
                          dtc=1, am_hor=am, hmix='login01', sync=lambda x, y:(x,y))
        visc, inviscid = run(.3), run(0.)
        self.assertGreater(float(jnp.max(jnp.abs(visc['dlu'] - inviscid['dlu']))), .01)
        np.testing.assert_allclose(visc['dlub'], inviscid['dlub'], atol=self.tol)
