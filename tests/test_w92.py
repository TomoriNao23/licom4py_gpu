"""W92 stages and history updates must depend on field names only."""

import unittest
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from licom.kernel import Communication
from licom.momentum import barotr, barotr_pure


class W92Tests(unittest.TestCase):
    def test_stage_uses_named_fields_and_preserves_history(self):
        # Resting, flat water isolates the prescribed pressure tendencies.
        one = jnp.ones((1, 15, 15))
        zero = jnp.zeros_like(one)
        metric = jnp.broadcast_to(jnp.eye(2), one.shape + (2, 2))
        state = dict(ubp=11*one, whx=7*one, h0p=3*one, vb=zero, pyb=13*one,
                     pax=2*one, extra=42*one, ub=zero, pay=11*one, wgp=one,
                     pxb=3*one, vbp=13*one, h0=zero, why=2*one)
        grid = dict(a_gct=metric, d_dx=one, a_sina=one, a_c2l=metric,
                    rdx=one, dzph_y=4*one, inner=zero, c_dy=one, loc_i_local=zero,
                    a_f=zero, dzph=one, rdy=one, k2e_coef=zero, outer=zero,
                    a_l2c=metric, dzph_x=one, loc_j_local=zero, rda=one)

        for reverse in (False, True):
            initial = dict(reversed(state.items())) if reverse else state.copy()
            mesh = dict(reversed(grid.items())) if reverse else grid.copy()
            with self.subTest(reverse=reverse), patch.object(
                barotr_pure, "ext_scalar", lambda h, *a, **kw: h
            ), patch.object(
                barotr_pure, "ext_vector", lambda u, v, *a, **kw: (u, v)
            ), patch.object(
                Communication, "boundary_communication", side_effect=lambda u, v: (u, v)
            ) as exchange:
                out = barotr_pure._step_rk_logic(
                    initial, mesh, dt=0.5, beta_d=0., is_laststep=True, px=1, py=1)
                self.assertEqual(exchange.call_count, 2)
                np.testing.assert_array_equal(out["h0"], 3)
                # u = 11 + (2 + 3 - 3*7)/2, v = 13 + (11 + 13 - 3*2)/2.
                np.testing.assert_array_equal(out["ub"], 3)
                np.testing.assert_array_equal(out["vb"], 22)
                np.testing.assert_array_equal(out["celerity_y"], 2 * out["celerity_x"])
                for key, value in state.items():
                    np.testing.assert_array_equal(initial[key], value)
                    if key not in {"h0", "ub", "vb"}:
                        np.testing.assert_array_equal(out[key], value)

    def test_both_rk_schemes_apply_viscosity_at_every_stage(self):
        one = jnp.ones((1, 13, 13))
        zero = jnp.zeros_like(one)
        eye = jnp.broadcast_to(jnp.eye(2), one.shape + (2, 2))
        state = dict.fromkeys(("ub", "vb", "ubp", "vbp", "h0", "h0p", "wgp", "pax", "pxb",
                               "pay", "pyb", "whx", "why"), zero)
        grid = dict(a_gct=eye, d_dx=one, a_sina=one, a_c2l=eye, rdx=one, rdy=one,
                    dzph_y=one, inner=one, c_dy=one, loc_i_local=zero, loc_j_local=zero,
                    a_f=zero, dzph=one, k2e_coef=zero, outer=zero, a_l2c=eye, dzph_x=one, rda=one)

        def force(u, v, *args):
            calls.append(float(u[0, 6, 6]))
            return 2 * one, -one

        for core, expected in ((barotr._barotr_rk2_core, [0., 3.]),
                               (barotr._barotr_rk3_core, [0., 2., 3.])):
            calls = []
            with jax.disable_jit(), patch.object(barotr_pure, "ext_scalar", lambda h, *a: h), \
                    patch.object(barotr_pure, "ext_vector", lambda u, v, *a: (u, v)), \
                    patch.object(Communication, "boundary_communication", lambda u, v: (u, v)):
                result = core(state, grid, 1, 3., 1, 1, viscosity=force)
            np.testing.assert_allclose(calls, expected)
            self.assertAlmostEqual(float(result["ub"][0, 6, 6]), 6.)
            self.assertAlmostEqual(float(result["vb"][0, 6, 6]), -3.)

    def test_rk_stage_inputs_and_final_fields(self):
        fixed = dict(wgp=23, pxb=18, pay=20, extra=91, whx=19, pax=17, why=22, pyb=21)
        state = dict(vbp=6, advx=7, ub=3, h0p=2, **fixed, ubp=5, h0=1, vb=4)
        grid = dict(rdy=35, a_f=36, rdx=34)
        calls = []

        def stage(state, grid, *, dt, beta_d, is_laststep, px, py, viscosity):
            self.assertIsNone(viscosity)
            self.assertEqual(grid, dict(rdx=34, rdy=35, a_f=36))
            self.assertEqual((px, py), (2, 3))
            self.assertEqual({name: state[name] for name in fixed}, fixed)
            calls.append((state["h0"], state["h0p"], state["ub"], state["vb"],
                          state["ubp"], state["vbp"], dt, beta_d, is_laststep))
            base = 100 * len(calls)
            return dict(state, advx=base + 3, vb=base + 2, h0=base, ub=base + 1)

        # Stage k returns h=100k, u=100k+1, v=100k+2 and a distinct diagnostic.
        for core, expected in (
            (barotr._barotr_rk2_core, [
                (1, 2, 3, 4, 5, 6, 3.5, 0., False),
                (100, 2, 101, 102, 5, 6, 7., 0., True),
                (200, 200, 201, 202, 201, 202, 3.5, 0., False),
                (300, 200, 301, 302, 201, 202, 7., 0., True),
            ]),
            (barotr._barotr_rk3_core, [
                (1, 2, 3, 4, 5, 6, 7. / 3., 1., False),
                (100, 2, 101, 102, 5, 6, 3.5, 1., False),
                (200, 2, 201, 202, 5, 6, 7., 1., True),
                (300, 300, 301, 302, 301, 302, 7. / 3., 1., False),
                (400, 300, 401, 402, 301, 302, 3.5, 1., False),
                (500, 300, 501, 502, 301, 302, 7., 1., True),
            ]),
        ):
            for reverse in (False, True):
                initial = dict(reversed(state.items())) if reverse else state.copy()
                mesh = dict(reversed(grid.items())) if reverse else grid.copy()
                with self.subTest(core=core.__name__, reverse=reverse), jax.disable_jit(), patch.object(
                    barotr, "_step_rk_logic", stage
                ):
                    calls.clear()
                    self.assertEqual(core(initial, mesh, 0, 7., 2, 3), state)
                    self.assertEqual(calls, [])
                    result = core(initial, mesh, 2, 7., 2, 3)
                    self.assertEqual(calls, expected)
                    last = 100 * len(expected)
                    self.assertEqual(result, dict(state, h0=last, h0p=last, ub=last + 1,
                                                  ubp=last + 1, vb=last + 2, vbp=last + 2,
                                                  advx=last + 3))
                    self.assertEqual(initial, state)
                    self.assertEqual(mesh, grid)


if __name__ == "__main__":
    unittest.main()
