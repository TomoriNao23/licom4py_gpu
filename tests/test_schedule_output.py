"""One set of compiled loops must advance exactly the steps of every interval."""

import unittest

from licom.mymodule.output import OutputPlan
from licom.mymodule.schedule import _events, _loop_layout, _make_integrator
from licom.readnamelist import Namelist


class OutputDispatchTests(unittest.TestCase):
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
