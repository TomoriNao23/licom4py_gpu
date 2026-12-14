"""Batching, daily forcing, history resets and error attribution on one CPU.

Updated: 2026-12-15. Check persistent transports and failed steps across midnight.
"""
from copy import copy
from datetime import datetime, timedelta
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from licom.ocean_step import midnight
from licom.kernel import Communication
from licom.ocean_model import OceanModel
from licom.ocean_perf import OceanStepper


def small_model():
    """Keep the original clock and advance() while replacing expensive stages."""
    m = OceanModel.__new__(OceanModel)
    m.time = datetime(2115, 1, 31, 23, 40)
    m.step = 71
    a = jnp.ones((6, 2, 2))
    m.state = midnight(dict(t=a, s=a, u=a, v=a, ub=a, vb=a, h0=a))
    m.state.update(utf=3*a, vtf=-2*a, isb=jnp.int32(1420), isc=jnp.int32(71), ist=jnp.int32(71))
    m.topo = {'vit':a}
    m.grid = {'area':np.ones(a.shape, np.float32)}
    m.vertical = {'dz':np.array([2.], np.float32)}
    m.monthly = a
    m.forcing = {'q':a * 3.}
    m._daily = lambda monthly, vit, month, day: {'q':monthly * (100 * month + day)}
    m._rt = lambda old, f, topo, z, g: {'p':old['t'] * g['area'] + z['dz'][0]}
    m._mix = lambda old, rt, f, topo, z, g: SimpleNamespace(akmt=rt['p'] * .25)
    m._rc = lambda old, f, a, topo, z, g: {'x':a + f['q']}
    m._bt = lambda st, topo, g: dict(ub=st['x'], h0=st['h0'] + 1, isb=st['isb'] + 20)
    m._bc = lambda st, f, topo, z, g: dict(u=st['ub'] + 1, isc=st['isc']+1)
    m._ts = lambda st, mix, f, topo, z, g: dict(t=st['u'] + f['q'], s=st['s'], ist=st['ist']+1)
    m._adjust = lambda t, s, *args: (t + 1, s - 1)
    m._finite = lambda *xs: jnp.all(jnp.stack([jnp.isfinite(x).all() for x in xs]))
    return m


class OceanPerfTests(unittest.TestCase):
    def setUp(self):
        mesh = Mesh(np.array(jax.local_devices()[:1]).reshape(1,1,1), ('tile','x','y'))
        active = patch.object(Communication, 'mesh', mesh)
        active.start()
        self.addCleanup(active.stop)

    def test_compare_to_unbatched(self):
        for mode in ('resident', 'loop'):
            with self.subTest(mode=mode):
                model = small_model()
                ref = copy(model)
                stepper = OceanStepper(model, mode=mode)
                for count in (1, 3, 70):
                    for _ in range(count):
                        ref.advance()
                    state = stepper.advance(count)
                    self.assertEqual((model.step, model.time), (ref.step, ref.time))
                    self.assertEqual(len(state), 21)
                    self.assertEqual(set(state), set(ref.state))
                    np.testing.assert_array_equal(state['utf'], 3.)
                    np.testing.assert_array_equal(state['vtf'], -2.)
                    for counter in ('isb', 'isc', 'ist'):
                        self.assertIsInstance(state[counter], jax.Array)
                    for key in state:
                        np.testing.assert_array_equal(state[key], ref.state[key])
                    np.testing.assert_array_equal(model.forcing['q'], ref.forcing['q'])

    def test_midnight_failure_keeps_previous_forcing_and_history(self):
        for mode in ('reference', 'resident', 'loop'):
            with self.subTest(mode=mode):
                model = small_model()
                old_forcing = model.forcing
                # The first update reaches midnight, the next fails.
                model._finite = lambda t, s, *args: (s != -1).all()
                with self.assertRaisesRegex(FloatingPointError, 'interval 73'):
                    if mode == 'reference':
                        model.advance()
                        model.advance()
                    else:
                        OceanStepper(model, mode=mode).advance(3)
                self.assertEqual(model.time, datetime(2115, 2, 1))
                self.assertEqual(model.step, 72)
                self.assertIs(model.forcing, old_forcing)
                for key in ('isc', 'isb', 'ist'):
                    self.assertEqual(int(model.state[key]), 0)
                for key in ('h0p', 'h0f', 'h0bf'):
                    np.testing.assert_array_equal(model.state[key], model.state['h0'])
                # Retrying must interpolate the month boundary exactly once.
                model._finite = lambda *xs: jnp.bool_(True)
                model.advance()
                self.assertEqual(model.step, 73)
                np.testing.assert_array_equal(model.forcing['q'], model.monthly * 201)

    def test_report_first_bad_step(self):
        for mode in ('resident', 'loop'):
            with self.subTest(mode=mode):
                model = small_model()
                model.time -= timedelta(hours=2)
                model._finite = lambda t, s, *args: (s != -1).all()
                with self.assertRaisesRegex(FloatingPointError, 'interval 73'):
                    OceanStepper(model, mode=mode).advance(4)
                self.assertEqual(model.step, 71)

    def test_first_bad_tile(self):
        model = small_model()
        original = copy(model)
        devices = jax.local_devices()[:2]
        mesh = Mesh(np.array(devices).reshape(-1,1,1), ('tile','x','y'))
        model.state = jax.tree.map(
            lambda x: jax.device_put(x, NamedSharding(mesh, P('tile') if x.ndim else P())),
            model.state)

        with patch.object(Communication, 'mesh', mesh):
            batched = OceanStepper(model, mode='loop')
            for _ in range(4):
                original.advance()
            state = batched.advance(4)
            self.assertEqual(len(state['s'].addressable_shards), len(devices))
            for key, value in state.items():
                np.testing.assert_array_equal(value, original.state[key])

            model.state['s'] = state['s'].at[:3].set(3.).at[3:].set(1.)
            model._finite = lambda t, s, *args: (s != -1).all()
            # The second set of tiles fails before the first one.
            with self.assertRaisesRegex(FloatingPointError, 'interval 77'):
                OceanStepper(model, mode='loop').advance(5)
            self.assertEqual(model.step, 75)

    def test_reject_invalid_settings(self):
        model = small_model()
        with self.assertRaises(ValueError):
            OceanStepper(model, mode='invalid')
        with self.assertRaises(ValueError):
            OceanStepper(model).advance(0)
        model.dt = timedelta(seconds=550)
        with self.assertRaises(ValueError):
            OceanStepper(model)


if __name__ == '__main__':
    unittest.main()
