"""Calendar, namelist, and NetCDF regressions independent of JAX devices."""

import os
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import numpy as np

from licom.mymodule.output import NetCDFOutput, OutputAccumulator, OutputPlan
from licom.readnamelist import Namelist


def make_plan(**overrides):
    options = dict(integration_days=1, barotropic_dt=8, baroclinic_dt=86400,
                   nx=2, ny=2, variable="h0, ub")
    options.update(overrides)
    return OutputPlan(Namelist(**options), ("h0", "ub", "vb"))


class OutputTests(unittest.TestCase):
    def test_default_output_in_project_and_path_overrides(self):
        plan = make_plan(last_status="slice")
        project = Path(__file__).resolve().parents[1]
        with patch.dict(os.environ, LICOM_OUTPUT_FILE=""):
            self.assertEqual(NetCDFOutput(plan).path, project / "output" / "licom_output.nc")
            os.environ["LICOM_OUTPUT_FILE"] = "case.nc"
            self.assertEqual(NetCDFOutput(plan).path, Path("case.nc"))
            self.assertEqual(NetCDFOutput(plan, "chosen.nc").path, Path("chosen.nc"))

    def test_experiment_names_file_and_is_recorded_on_disk(self):
        from netCDF4 import Dataset

        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory, "namelist")
            config.write_text("[time_params]\nintegration_hours = 5\n[output]\n"
                              "experiment = W92 1%\nlast_status = slice\nvariable = h0\n")
            plan = OutputPlan(Namelist.create(config), ("h0",))
            with patch.dict(os.environ, LICOM_OUTPUT_FILE=""):
                self.assertEqual(NetCDFOutput(plan).path.name, "licom_output_W92 1%.nc")
            path = Path(directory, "custom.nc")
            with NetCDFOutput(plan, path):
                pass
            with Dataset(path) as dataset:
                self.assertEqual(dataset.experiment, "W92 1%")
        with self.assertRaisesRegex(ValueError, "experiment"):
            make_plan(experiment="../case")

    def test_literal_keys_missing_and_blank_options(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "namelist")
            for settings, expected in (
                ("", ()),
                ("[output]\nmonthly output = day\nlast status = slice\nvariable =\n", ()),
                ("[output]\nmonthly_output =\nlast_status =\nvariable = ub\n", ()),
                ("[output]\nmonthly output = day\nlast status = slice\nvariable = ub, h0\n",
                 ("daily", "last_slice")),
            ):
                path.write_text("[time_params]\nintegration_hours = 5\n" + settings)
                plan = OutputPlan(Namelist.create(path), ("ub", "h0"))
                self.assertEqual(plan.groups, expected)
                if not expected:
                    self.assertEqual(list(plan.events()), [])
        with self.assertRaisesRegex(ValueError, "Unknown output variable"):
            make_plan(last_status="slice", variable="wrong")

    def test_last_full_calendar_period_and_no_other_copies(self):
        plan = make_plan(start_month=1, start_day=30, start_hour=12, integration_days=32,
                         last_status="month")
        events = list(plan.events())
        self.assertEqual(len(events), 29 * 24)
        self.assertEqual(events[0][1].hours[0].hour_end, datetime(2000, 2, 1, 1))
        self.assertEqual(events[-1][1].hours[-1].hour_end, datetime(2000, 3, 1))
        self.assertEqual(events[-1][1].hours[-1].month_groups, ("last_month",))
        self.assertEqual(list(make_plan(start_hour=8, last_status="day").events()), [])
        events = list(make_plan(start_hour=8, integration_days=3, last_status="day").events())
        self.assertEqual(len(events), 24)
        self.assertEqual(events[-1][1].hours[-1].hour_end, datetime(2000, 1, 4))
        events = list(make_plan(last_status="slice").events())
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0][1].slice_time, datetime(2000, 1, 2))

    def test_nearest_completed_substep_and_final_slice(self):
        plan = make_plan(barotropic_dt=128, baroclinic_dt=256, integration_days=2,
                         monthly_output="day", last_status="slice")
        events = list(plan.events())
        # 01:00 is 16 s after step 28; 04:00 is halfway (take step 112);
        # 05:00 is 48 s before step 141. 08:00 falls on step 225.
        self.assertEqual([step for step, _ in events[:8]], [28, 56, 84, 112, 141, 169, 197, 225])
        self.assertEqual(events[-1][1].hours[-1].hour_end, events[-1][1].slice_time)
        self.assertEqual(events[-1][1].hours[-1].day_groups, ("daily",))

        # Midnight can select a step just inside the next day, which can
        # also be the model's final integrated state. Its day label stays put.
        plan = make_plan(barotropic_dt=2500, baroclinic_dt=2500, integration_days=None,
                         integration_seconds=87500, monthly_output="day", last_status="slice")
        events = list(plan.events())
        self.assertEqual(len(events), 24)
        step, last = events[-1]
        self.assertEqual(step, 35)
        self.assertEqual(last.hours[-1].hour_end, datetime(2000, 1, 2))
        self.assertEqual(last.slice_time, datetime(2000, 1, 2, 0, 18, 20))

    def test_coarse_timestep_reuses_snapshot_for_distinct_hour_targets(self):
        plan = make_plan(barotropic_dt=7200, baroclinic_dt=86400, monthly_output="day",
                         last_status="slice", variable="h0")
        events = list(plan.events())
        self.assertEqual([step for step, _ in events], list(range(1, 13)))
        # Initial condition is excluded. 01:00, 02:00 and 03:00 all use step 1.
        self.assertEqual([hour.hour_end.hour for hour in events[0][1].hours], [1, 2, 3])
        self.assertEqual(sum(len(e.hours) for _, e in events), 24)
        acc = OutputAccumulator()
        records = [result for step, event in events
                   for result in acc.consume(event, {"h0": np.array([step])})]
        (day, means), (last, fields) = records
        self.assertEqual(day.sample_count, 24)
        np.testing.assert_array_equal(means["h0"], [(2 * sum(range(1, 13)) + 1 - 12) / 24])
        self.assertEqual(last.sample_count, 1)
        np.testing.assert_array_equal(fields["h0"], [12])

    def test_overlap_netCDF_values_bounds_and_leap_month(self):
        from netCDF4 import Dataset

        plan = make_plan(start_month=2, integration_days=29, monthly_output="day",
                         last_status="month")
        base = np.arange(24, dtype=np.float64).reshape(6, 2, 2)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "means.nc")
            accumulator = OutputAccumulator()
            with NetCDFOutput(plan, path) as output:
                for i, (_, event) in enumerate(plan.events(), 1):
                    fields = {"h0": base + i, "ub": base - 2 * i}
                    for record, values in accumulator.consume(event, fields):
                        output.write(record, values)
                self.assertFalse(path.exists())
            with Dataset(path) as ds:
                self.assertEqual(set(ds.groups), {"daily", "last_month"})
                for group, n, hours in (("daily", 29, 24), ("last_month", 1, 29 * 24)):
                    g = ds.groups[group]
                    self.assertEqual(g["h0"].dimensions, ("time", "tile", "i", "j"))
                    self.assertEqual(g["ub"].shape, (n, 6, 2, 2))
                    self.assertEqual(g["h0"].units, "m")
                    self.assertEqual(g["ub"].units, "m s-1")
                    np.testing.assert_array_equal(g["sample_count"][:], np.full(n, hours))
                    times = hours * 3600 * np.arange(n + 1)
                    np.testing.assert_array_equal(g["time"][:], 0.5 * (times[1:] + times[:-1]))
                    np.testing.assert_array_equal(g["time_bounds"][:],
                                                  np.column_stack((times[:-1], times[1:])))
                    for index in range(n):
                        expected = hours * index + (hours + 1) / 2
                        np.testing.assert_array_equal(g["h0"][index], base + expected)
                        np.testing.assert_array_equal(g["ub"][index], base - 2 * expected)

    def test_duplicate_means_share_calculation_and_preserve_slice(self):
        plan = make_plan(monthly_output="day", last_status="day", variable="h0")
        acc = OutputAccumulator()
        for i, (_, event) in enumerate(plan.events(), 1):
            value = np.array([i])
            records = list(acc.consume(event, {"h0": value}))
        self.assertEqual([r.group for r, _ in records], ["daily", "last_day"])
        self.assertIs(records[0][1], records[1][1])
        np.testing.assert_array_equal(records[0][1]["h0"], [12.5])
        np.testing.assert_array_equal(value, [24])
        plan = make_plan(monthly_output="month", last_status="slice", variable="h0")
        (step, event), = plan.events()
        self.assertEqual(step, 10800)
        (record, fields), = OutputAccumulator().consume(event, {"h0": value})
        self.assertEqual(record.start, record.end)
        self.assertEqual(record.sample_count, 1)
        self.assertIs(fields["h0"], value)

    def test_c384_chunks_cover_each_face_without_padding(self):
        from netCDF4 import Dataset

        plan = make_plan(nx=384, ny=384, last_status="slice", variable="h0")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "c384.nc")
            with NetCDFOutput(plan, path):
                pass
            with Dataset(path) as ds:
                self.assertEqual(tuple(ds.groups["last_slice"]["h0"].chunking()), (1, 1, 192, 192))

    def test_empty_groups_and_failed_run_publication(self):
        from netCDF4 import Dataset

        plan = make_plan(last_status="month")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "empty.nc")
            with NetCDFOutput(plan, path):
                pass
            with Dataset(path) as ds:
                self.assertEqual(len(ds.groups["last_month"].dimensions["time"]), 0)
            original = path.read_bytes()
            with self.assertRaisesRegex(RuntimeError, "incomplete"):
                with NetCDFOutput(plan, path):
                    raise RuntimeError("incomplete")
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(list(path.parent.iterdir()), [path])


if __name__ == "__main__":
    unittest.main()
