"""Regression tests for the historical ocean branch."""
import unittest
from unittest.mock import patch

import jax.numpy as jnp
import numpy as np

from licom import historical_ts
from licom.kernel import Communication
from licom.momentum import bclinic, historical
from licom.readnamelist.validators import validate_physics
from licom.tracer.ocean_ts import tracer_ts

from test_ocean_tracer import _exchange, _fields, _sync


class RollbackTests(unittest.TestCase):
    def test_profile(self):
        params = dict(wet_boundaries=False, full_rollback=True, am_hor=0.,
                      use_div_visc=1, use_vort_visc=1, div_visc_r=.005, vort_visc_r=.005,
                      restoring_days=10., lmars2_speed=3.)
        validate_physics(params)
        for kw in [dict(wet_boundaries=True), dict(am_hor=1.), dict(use_div_visc=0, use_vort_visc=0)]:
            with self.assertRaises(ValueError):
                validate_physics(dict(params, **kw))

    def test_profile_forcing(self):
        self.assertEqual(tuple(map(int, historical_ts.archive_weights(1, 1))), (11, 0, 15, 1))
        self.assertEqual(tuple(map(int, historical_ts.archive_weights(2, 14))), (1, 2, 1, 0))
        self.assertEqual(tuple(map(int, historical_ts.archive_weights(2, 29))), (1, 2, 15, 14))

    def test_gm_explicit_term(self):
        state, forcing, topo, z, grid = _fields()
        def step(**kwargs):
            return tracer_ts(**state, historical=True, h0_tracer=forcing['swv']*0,
                             forcing=forcing, topo=topo, vertical=z, grid=grid,
                             dts=600., gamma=1/(10*86400.), ext_scalar=_exchange,
                             sync=_sync, **kwargs)
        np.testing.assert_array_equal(step()['dz_t'], 0.)
        result = step(gm_vertical=state['akt_t'], isoflux=lambda t,s,tf,n: tf)
        self.assertGreater(float(jnp.max(jnp.abs(result['dz_t']))), 0.)

    def test_rk3_coriolis_and_saved_history(self):
        one = jnp.ones((1, 14, 14))
        zero = jnp.zeros_like(one)
        wet = one[:,None]
        topo = dict(vit=wet, mask=wet, kmt=one.astype(jnp.int32), boundary_x=2*wet,
                    boundary_y=wet, dzph=8*one, dzph_x=8*one, dzph_y=8*one,
                    ohbt_x=one/8, ohbt_y=one/8)
        grid = dict(a_gct=jnp.broadcast_to(jnp.eye(2), one.shape+(2,2)), a_sina=one,
                    a_f=one/4, c_dx=16*one, d_dy=16*one, c_dy=16*one, d_dx=16*one,
                    rdx=one/16, rdy=one/16, rda=one/256)
        state = dict(ub=one, ubp=one, vb=-2*one, vbp=-2*one, h0=zero, h0p=zero,
                     h0f=zero, h0bf=zero, isb=7, wgp=zero, pax=zero, pay=zero,
                     pxb=zero, pyb=zero, whx=zero, why=zero, dlub=zero, dlvb=zero, adv_on=0)
        def periodic(a, mask=None):
            return jnp.pad(a[:,3:-3,3:-3], ((0,0),(3,3),(3,3)), mode='wrap')
        def stress(*args, **kw):
            return zero, zero
        exchange = (periodic, lambda x,y: (periodic(x),periodic(y)))
        with patch.object(bclinic, 'exchanges', return_value=exchange), \
                patch.object(Communication, 'boundary_communication', _sync):
            result = historical.barotropic(state, topo, grid, nbb=2, dtb=2., dtc=4.,
                                            am_hor=0., hmix='login01', viscosity=stress)
        z = -.5j
        expected = (1-2j)*(1+z+z*z/2+z**3/6)**2
        np.testing.assert_allclose(result['ub']+1j*result['vb'], expected, rtol=2e-6)
        self.assertEqual(int(result['adv_on']), 1)
        self.assertEqual(int(result['isb']), 9)
        for k in ('prev_advx','prev_advy'):
            np.testing.assert_allclose(result[k], 0., atol=1.e-6)
