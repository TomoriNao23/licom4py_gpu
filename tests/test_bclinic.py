"""Check both ocean momentum stages and RK2 subcycling in bclinic, 2026-12-14."""
import unittest
from unittest.mock import patch

import jax.numpy as jnp
import numpy as np

from licom import ocean_model
from licom.constants import GRAVITY
from licom.kernel import Communication
from licom.momentum import bclinic


class OceanMomentumTests(unittest.TestCase):
    def test_driver_uses_both_bclinic_updates(self):
        for update in (bclinic.barotropic, bclinic.baroclinic):
            self.assertIs(getattr(ocean_model, update.__name__), update)
            self.assertEqual(update.__module__, bclinic.__name__)

    def test_barotropic_rk2_uniform_rotation(self):
        # A periodic flat slab has no pressure gradient, divergence or advection.
        # Only the Coriolis terms du/dt = f v and dv/dt = -f u remain.
        one = jnp.ones((1, 14, 14))
        zero = jnp.zeros_like(one)
        wet = one[:, None]
        topo = dict(vit=wet, mask=wet, kmt=one.astype(jnp.int32),
                    boundary_x=2 * wet, boundary_y=wet, dzph=8 * one,
                    dzph_x=8 * one, dzph_y=8 * one, ohbt_x=one / 8, ohbt_y=one / 8)
        grid = dict(a_gct=jnp.broadcast_to(jnp.eye(2), one.shape + (2, 2)), a_sina=one,
                    a_f=one / 4, c_dx=16 * one, d_dy=16 * one, c_dy=16 * one, d_dx=16 * one,
                    rdx=one / 16, rdy=one / 16, rda=one / 256)
        state = dict(ub=one, ubp=one, vb=-2 * one, vbp=-2 * one, h0=2 * one, h0p=2 * one,
                     h0f=5 * one, h0bf=-one, isb=7, wgp=zero, pax=zero, pay=zero,
                     pxb=zero, pyb=zero, whx=zero, why=zero, dlub=zero, dlvb=zero)

        def periodic(a, mask=None):
            return jnp.pad(a[:, 3:-3, 3:-3], ((0, 0), (3, 3), (3, 3)), mode='wrap')

        exchange = (periodic, lambda x, y: (periodic(x), periodic(y)))
        with patch.object(bclinic, 'exchanges', return_value=exchange), \
                patch.object(Communication, 'boundary_communication', lambda x, y: (x, y)):
            result = bclinic.barotropic(state, topo, grid, nbb=2, dtb=2., dtc=4.,
                                        am_hor=0., hmix='login01')

        # For f*dt = 1/2, one RK2 step maps (u,v) to (7u/8+v/2, 7v/8-u/2).
        # The second midpoint supplies the edge speeds, before the final update.
        u_mid, v_mid = -11 / 16, -71 / 32
        wave_speed = np.sqrt(GRAVITY * (8. + 2.))
        expected = dict(ub=-79 / 64, ubp=-79 / 64, vb=-61 / 32, vbp=-61 / 32,
                        ub_ct=u_mid, vb_ct=v_mid, ub_cy=u_mid, vb_cx=v_mid,
                        ub_cx=1.25 * u_mid, vb_cy=1.25 * v_mid,
                        cx=wave_speed, cy=wave_speed, h0=2., h0p=2., h0f=9., h0bf=3.)
        self.assertEqual(result['isb'], 9)
        for key, value in expected.items():
            with self.subTest(key=key):
                core = np.asarray(result[key][:, 3:-3, 3:-3])
                np.testing.assert_allclose(core, value, rtol=64 * np.finfo(core.dtype).eps)

    def test_pressure_at_layer_centres(self):
        # Linear buoyancy and a flat free surface give a constant horizontal
        # pressure gradient in each layer. Use unequal layer thicknesses.
        n = 14
        i, j = jnp.indices((n, n))
        wet = jnp.ones((1, 3, n, n))
        one = wet[:, 0]
        zero = jnp.zeros_like(one)
        flow = jnp.zeros_like(wet)
        state = dict(gg=wet * (2 * i - 3 * j), h0bf=zero, h0bl=zero,
                     uct=flow, vct=flow, cx=one, cy=one)
        topo = dict(vit=wet, ohbt=one / 12, boundary_x=2 * wet, boundary_y=wet)
        centres = jnp.array([1., 4., 9.])
        vertical = dict(dzp=jnp.array([2., 4., 6.]), zkt=-centres)
        grid = dict(rdx=one / 2, rdy=one / 3)
        for physics in ("login01", "dkrz"):
            with self.subTest(physics=physics):
                px, py = bclinic._pressure(state, zero, topo, vertical, grid, 20, physics)
                for field, sign in ((px, 1), (py, -1)):
                    core = np.asarray(field[..., 3:-3, 3:-3])
                    expected = np.broadcast_to(sign * np.asarray(centres)[None, :, None, None], core.shape)
                    np.testing.assert_allclose(core, expected, rtol=2e-6, atol=1e-6)
