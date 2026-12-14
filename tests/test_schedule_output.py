"""One set of compiled loops must advance exactly the steps of every interval."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import jax
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec

from licom.kernel import GPU_Mesh
from licom.mymodule.output import OutputPlan
from licom.mymodule.schedule import Schedule, _events, _loop_layout, _make_integrator
from licom.readnamelist import Namelist


class OutputDispatchTests(unittest.TestCase):
    def test_named_state_through_shard_map_and_output(self):
        mesh = Mesh(np.array(jax.local_devices()[:1]).reshape(1, 1, 1), ('tile', 'x', 'y'))
        sharding = NamedSharding(mesh, PartitionSpec('tile'))
        one = jax.device_put(np.ones((6, 2, 2), dtype=np.float32), sharding)
        initial = dict(vb=one, extra=one, h0=one, ub=one)
        model = SimpleNamespace(state=initial, grid=dict(delta=one), nbb=2,
                                dtb=60., rk_barotr=2)
        cfg = Namelist(integration_seconds=240, baroclinic_dt=120, barotropic_dt=60,
                       variable="extra, h0", monthly_output="", last_status="slice", diag_freq=0)

        def core(state, grid, chunk, count, dt):
            return dict(state, extra=state["extra"] + grid["delta"] * count * chunk)

        with patch.object(GPU_Mesh, "mesh", mesh, create=True), patch(
            "licom.mymodule.schedule._make_schedule_core", return_value=core
        ), patch("licom.mymodule.schedule.SnapshotPipeline") as pipeline:
            schedule = Schedule(cfg, model)
            schedule.run()
            snapshots = pipeline.return_value.__enter__.return_value.submit.call_args_list
        self.assertEqual(set(snapshots[0].args[0]), {"h0", "ub", "vb"})
        self.assertEqual(set(snapshots[-1].args[0]), {"extra", "h0", "ub", "vb"})
        self.assertIs(snapshots[-1].args[0]["extra"], model.state["extra"])
        self.assertEqual(model.state["extra"].sharding.spec, one.sharding.spec)
        np.testing.assert_array_equal(initial["extra"], 1.)
        np.testing.assert_array_equal(model.state["extra"], 5.)

    def test_calendar_and_chunk_layouts_preserve_the_step_count(self):
        for dt, duration, freq, last, limit in (
            (120, 172800, 0, "slice", 30),       # all 30-step intervals
            (128, 172800, 0, "slice", 675),      # non-aligned hours with a 1-step tail
            (120, 183600, 21, "day", 75),        # diagnostic, cap and output boundaries
            (7200, 172800, 1, "slice", 2),       # several clock targets per integrated state
            (120, 183600, None, "slice", 1530),  # only startup and final diagnostics
        ):
            with self.subTest(dt=dt, duration=duration, limit=limit):
                cfg = Namelist(integration_seconds=duration, baroclinic_dt=dt, barotropic_dt=dt,
                               variable="h0", monthly_output="day" if limit != 1530 else "",
                               last_status=last, diag_freq=freq)
                plan = OutputPlan(cfg, ("h0",))
                layout = _loop_layout(cfg, plan, limit)
                integrate = _make_integrator(lambda state, c, k, n, dt: state + k*n, dt, *layout)
                step = 0
                state = 0
                for end, _, _ in _events(cfg, plan, limit):
                    self.assertGreater(end, step)
                    self.assertLessEqual(end - step, limit)
                    state = int(integrate(state, (), end - step))
                    self.assertEqual(state, end)
                    step = end
                self.assertEqual(step, duration // dt)
                if dt == 128:
                    self.assertEqual(layout, (28, 1, True))
                if dt == 120 and limit == 30:
                    self.assertEqual(layout, (30, 1, False))
