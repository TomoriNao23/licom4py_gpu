"""Calendar means and instantaneous NetCDF records from simulated substep fields."""

import calendar
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

import numpy as np
from netCDF4 import Dataset

from licom.mymodule.output import NetCDFOutput, OutputAccumulator, OutputPlan
from licom.readnamelist import Namelist


def plan_for(**settings):
    options = dict(nx=2, ny=2, barotropic_dt=3600, baroclinic_dt=3600, variable="h0")
    options.update(settings)
    return OutputPlan(Namelist(**options), ("h0",))


def write_steps(plan, path):
    """Supply distinguishable values at every selected physical substep."""
    steps = []
    offsets = np.arange(24, dtype=np.float64).reshape(6, 2, 2)
    accumulator = OutputAccumulator()
    with NetCDFOutput(plan, path) as output:
        for step, event in plan.events():
            steps.append(step)
            for record, fields in accumulator.consume(event, {"h0": offsets + step**2}):
                output.write(record, fields)
    return steps


class CalendarOutputTests(unittest.TestCase):
    def test_calendar_years_and_months_weight_each_day_equally(self):
        plan = plan_for(integration_days=731, monthly_output="mean,slice",
                        yearly_output="mean,slice", last_status="slice")
        years = (2000, 2001)
        month_days = [calendar.monthrange(year, month)[1]
                      for year in years for month in range(1, 13)]
        year_days = [366 if calendar.isleap(year) else 365 for year in years]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "years.nc")
            steps = write_steps(plan, path)
            self.assertEqual(steps, list(range(1, 731 * 24 + 1)))
            with Dataset(path) as ds:
                self.assertEqual(set(ds.groups),
                                 {"monthly", "monthly_slice", "yearly", "yearly_slice",
                                  "last_slice"})
                hourly = np.arange(1, 731 * 24 + 1, dtype=np.float64)**2
                spatial = np.arange(24).reshape(1, 6, 2, 2)
                for group, lengths in (("monthly", month_days), ("yearly", year_days)):
                    hours = np.r_[0, np.cumsum(lengths) * 24]
                    means = np.array([hourly[first:last].reshape(-1, 24).mean(axis=1).mean()
                                      for first, last in zip(hours[:-1], hours[1:])])
                    avg = ds.groups[group]
                    self.assertEqual(avg["h0"].cell_methods, "time: mean")
                    np.testing.assert_array_equal(avg["sample_count"][:], np.diff(hours))
                    bounds = np.column_stack((hours[:-1], hours[1:])) * 3600
                    np.testing.assert_array_equal(avg["time_bounds"][:], bounds)
                    np.testing.assert_array_equal(avg["time"][:], bounds.mean(axis=1))
                    np.testing.assert_allclose(avg["h0"][:], means[:, None, None, None] + spatial,
                                               rtol=0, atol=1e-6)

                    point = ds.groups[group + "_slice"]
                    self.assertEqual(point["h0"].cell_methods, "time: point")
                    np.testing.assert_array_equal(point["sample_count"][:], np.ones(len(lengths)))
                    np.testing.assert_array_equal(point["time"][:], bounds[:, 1])
                    np.testing.assert_array_equal(point["period_end"][:], bounds[:, 1])
                    np.testing.assert_array_equal(point["h0"][:], hours[1:, None, None, None]**2
                                                  + spatial)
                np.testing.assert_array_equal(ds.groups["last_slice"]["h0"][0],
                                              ds.groups["yearly_slice"]["h0"][-1])

    def test_partial_periods_and_off_grid_midnight(self):
        # Midnight is 34.56 steps after initialization. The final hourly target
        # uses step 35, but the latest state of December belongs to step 34.
        plan = plan_for(start_month=12, start_day=31, integration_seconds=90000,
                        barotropic_dt=2500, baroclinic_dt=2500, monthly_output="day,mean,slice",
                        yearly_output="mean,slice", last_status="slice")
        nearest = [min(range(1, 37), key=lambda s: abs(s * 2500 - h * 3600))
                   for h in range(1, 25)]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "midnight.nc")
            self.assertEqual(write_steps(plan, path), sorted(set(nearest) | {34, 36}))
            with Dataset(path) as ds:
                for name in ("monthly", "yearly"):
                    self.assertEqual(len(ds.groups[name].dimensions["time"]), 0)
                for name in ("monthly_slice", "yearly_slice"):
                    point = ds.groups[name]
                    self.assertEqual(point["time"].units, point["period_end"].units)
                    self.assertEqual(point["time"].calendar, point["period_end"].calendar)
                    np.testing.assert_array_equal(point["time"][:], [85000])
                    np.testing.assert_array_equal(point["time_bounds"][:], [[85000, 85000]])
                    np.testing.assert_array_equal(point["period_end"][:], [86400])
                    np.testing.assert_array_equal(point["h0"][:, 0, 0, 0], [34**2])
                self.assertEqual(ds.groups["daily"]["h0"][0, 0, 0, 0], np.mean(np.square(nearest)))
                self.assertEqual(ds.groups["last_slice"]["h0"][0, 0, 0, 0], 36**2)
                np.testing.assert_array_equal(ds.groups["last_slice"]["time"][:], [90000])

    def test_slice_only_copies_once_at_each_reached_calendar_boundary(self):
        start = datetime(1999, 12, 15, 12)
        end = datetime(2001, 2, 2)
        plan = plan_for(start_year=1999, start_month=12, start_day=15, start_hour=12,
                        integration_seconds=int((end - start).total_seconds()),
                        monthly_output="slice", yearly_output="slice")
        boundaries = ([datetime(2000, month, 1) for month in range(1, 13)]
                      + [datetime(2001, 1, 1), datetime(2001, 2, 1)])
        expected = [int((date - start).total_seconds() // 3600) for date in boundaries]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "slices.nc")
            self.assertEqual(write_steps(plan, path), expected)
            with Dataset(path) as ds:
                self.assertEqual(set(ds.groups), {"monthly_slice", "yearly_slice"})
                np.testing.assert_array_equal(ds.groups["monthly_slice"]["time"][:],
                                              np.array(expected) * 3600)
                np.testing.assert_array_equal(ds.groups["yearly_slice"]["time"][:],
                                              np.array([expected[0], expected[-2]]) * 3600)

    def test_year_only_mean_after_partial_initial_year(self):
        plan = plan_for(start_year=1999, start_month=12, start_day=31,
                        integration_days=368, yearly_output="mean")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "annual.nc")
            first, last = 25, (1 + 366) * 24
            self.assertEqual(write_steps(plan, path), list(range(first, last + 1)))
            with Dataset(path) as ds:
                self.assertEqual(set(ds.groups), {"yearly"})
                annual = ds.groups["yearly"]
                np.testing.assert_array_equal(annual["sample_count"][:], [366 * 24])
                mean = np.mean(np.arange(first, last + 1, dtype=np.float64)**2)
                self.assertAlmostEqual(annual["h0"][0, 0, 0, 0], mean)

    def test_calendar_period_without_an_integrated_state(self):
        # The sole state in 1999 is 13 November. It closes November and
        # 1999, while the intervening month of December has no sampled state.
        start = datetime(1999, 8, 15)
        dt = 90 * 86400
        plan = plan_for(start_year=1999, start_month=8, start_day=15,
                        integration_days=180, barotropic_dt=dt, baroclinic_dt=dt,
                        monthly_output="slice", yearly_output="slice")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "coarse.nc")
            self.assertEqual(write_steps(plan, path), [1])
            with Dataset(path) as ds:
                for name, end in (("monthly_slice", datetime(1999, 12, 1)),
                                  ("yearly_slice", datetime(2000, 1, 1))):
                    point = ds.groups[name]
                    np.testing.assert_array_equal(point["time"][:], [dt])
                    np.testing.assert_array_equal(point["period_end"][:],
                                                  [(end - start).total_seconds()])

    def test_namelist_aliases_and_blank_settings(self):
        cases = [
            ("month", "year", "h0", {"monthly", "yearly"}),
            ("day,mean", "", "h0", {"daily", "monthly"}),
            ("", "mean,slice", "h0", {"yearly", "yearly_slice"}),
            ("", "", "h0", set()),
            ("mean,slice", "mean,slice", "", set()),
        ]
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory, "namelist")
            for month, year, variable, expected in cases:
                with self.subTest(month=month, year=year, variable=variable):
                    config.write_text(f"[time_params]\nintegration_hours = 5\n[output]\n"
                                      f"monthly output = {month}\nyearly output = {year}\n"
                                      f"last status =\nvariable = {variable}\n")
                    plan = OutputPlan(Namelist.create(config), ("h0",))
                    self.assertEqual(set(plan.groups), expected)
                    if not expected:
                        self.assertEqual(list(plan.events()), [])


if __name__ == "__main__":
    unittest.main()
