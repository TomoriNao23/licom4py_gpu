"""Calendar sampling, host-side field means, and NetCDF history output."""

from __future__ import annotations

import os
import re
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from heapq import merge
from itertools import groupby
from math import ceil
from operator import itemgetter
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


HOUR = timedelta(hours=1)
DAY = timedelta(days=1)
DEFAULT_OUTPUT_FILE = Path(__file__).resolve().parents[3] / "output" / "licom_output.nc"


def _next_month(month_start):
    return (month_start + timedelta(days=32)).replace(day=1)


@dataclass(frozen=True)
class HourSample:
    """Products that use a particular calendar hour."""

    hour_end: datetime
    day_groups: tuple[str, ...] = ()
    accumulate_month: bool = False
    month_groups: tuple[str, ...] = ()
    accumulate_year: bool = False
    finish_year: bool = False


@dataclass(frozen=True)
class OutputEvent:
    """All calendar samples served by a single integrated device state."""

    hours: tuple[HourSample, ...] = ()
    slice_time: datetime | None = None
    period_slices: tuple[OutputRecord, ...] = ()


@dataclass(frozen=True)
class OutputRecord:
    group: str
    start: datetime
    end: datetime
    sample_count: int
    period_end: datetime | None = None


class OutputPlan:
    """Schedule hourly samples for complete means and endpoints for snapshots."""

    def __init__(self, namelist, state_keys):
        self.start_time = namelist._start_datetime
        self.end_time = namelist._end_datetime
        self.experiment = namelist.experiment.strip()
        if "/" in self.experiment or "\\" in self.experiment or not self.experiment.isprintable():
            raise ValueError("[output] experiment cannot contain path separators or control characters")
        self.dt = namelist.barotropic_dt
        self.shape = (6, namelist.nx, namelist.ny)
        self.variables = tuple(dict.fromkeys(
            name for name in re.split(r"[,\s]+", namelist.variable.strip().lower()) if name
        ))
        unknown = set(self.variables).difference(state_keys)
        if unknown:
            raise ValueError(f"Unknown output variable(s): {', '.join(sorted(unknown))}. "
                             f"Available fields: {', '.join(state_keys)}")
        monthly, yearly = namelist.output_products
        last = namelist.last_status.strip().lower()
        self.groups = tuple(g for g in (
            "daily" if "day" in monthly else None,
            "monthly" if "mean" in monthly else None,
            "monthly_slice" if "slice" in monthly else None,
            "yearly" if "mean" in yearly else None,
            "yearly_slice" if "slice" in yearly else None,
            f"last_{last}" if last else None,
        ) if g and self.variables)
        self.enabled = bool(self.groups)

        start_midnight = self.start_time.replace(hour=0, minute=0, second=0, microsecond=0)
        first_day = start_midnight if self.start_time == start_midnight else start_midnight + DAY
        end_day = self.end_time.replace(hour=0, minute=0, second=0, microsecond=0)
        first_month = first_day.replace(day=1)
        if first_month < first_day:
            first_month = _next_month(first_month)
        end_month = end_day.replace(day=1)
        self.windows = {}
        if first_day < end_day:
            if "daily" in self.groups:
                self.windows["daily"] = (first_day, end_day)
            if "last_day" in self.groups:
                self.windows["last_day"] = (end_day - DAY, end_day)
        if first_month < end_month:
            if "monthly" in self.groups:
                self.windows["monthly"] = (first_month, end_month)
            if "last_month" in self.groups:
                self.windows["last_month"] = ((end_month - DAY).replace(day=1), end_month)
        if "yearly" in self.groups:
            first_year = first_day.replace(month=1, day=1)
            end_year = end_day.replace(month=1, day=1)
            if first_year < first_day and first_year < end_year:
                first_year = first_year.replace(year=first_year.year + 1)
            if first_year < end_year:
                self.windows["yearly"] = (first_year, end_year)

        self.total_steps = namelist._total_barotropic_steps

    def _nearest_step(self, when):
        elapsed = (when - self.start_time) // timedelta(seconds=1)
        before, remainder = divmod(elapsed, self.dt)
        # Compare integer seconds so that exact midpoints choose the earlier
        # state. Step zero is the initial condition, before integration.
        return max(1, before + (2 * remainder > self.dt))

    def _hourly_samples(self):
        ranges = []
        for start, end in sorted(self.windows.values()):
            if ranges and start <= ranges[-1][1]:
                ranges[-1] = (ranges[-1][0], max(ranges[-1][1], end))
            else:
                ranges.append((start, end))

        for first_day, stop in ranges:
            day = first_day
            while day < stop:
                groups = [g for g, (a, b) in self.windows.items() if a <= day < b]
                daily = tuple(g for g in groups if g in ("daily", "last_day"))
                monthly = tuple(g for g in groups if g in ("monthly", "last_month"))
                annual = "yearly" in groups
                for hour in range(1, 25):
                    boundary = day + hour * HOUR
                    end_of_day = hour == 24
                    end_of_month = end_of_day and boundary.day == 1
                    yield self._nearest_step(boundary), HourSample(
                        hour_end=boundary,
                        day_groups=daily if end_of_day else (),
                        accumulate_month=bool(monthly) and end_of_day,
                        month_groups=monthly if end_of_month else (),
                        accumulate_year=annual and end_of_day,
                        finish_year=annual and end_of_month and boundary.month == 1,
                    )
                day += DAY

    def _period_slices(self):
        monthly = "monthly_slice" in self.groups
        yearly = "yearly_slice" in self.groups
        if not (monthly or yearly):
            return
        month_start = self.start_time.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
        end_month = self.end_time.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
        step_duration = timedelta(seconds=self.dt)
        while month_start < end_month:
            boundary = _next_month(month_start)
            step = (boundary - self.start_time) // step_duration
            actual = self.start_time + step * step_duration
            # A very long timestep can span an entire month or year. Only
            # publish a period if an integrated endpoint fell inside it.
            if step > 0:
                if monthly and actual > month_start:
                    yield step, OutputRecord("monthly_slice", actual, actual, 1, boundary)
                if yearly and boundary.month == 1 and actual > month_start.replace(month=1):
                    yield step, OutputRecord("yearly_slice", actual, actual, 1, boundary)
            month_start = boundary

    def events(self):
        """Yield one copy request per distinct, one-based barotropic endpoint."""
        want_slice = "last_slice" in self.groups
        samples = merge(self._hourly_samples(), self._period_slices(), key=itemgetter(0))
        for step, matches in groupby(samples, key=itemgetter(0)):
            hours = []
            points = []
            for _, sample in matches:
                if isinstance(sample, HourSample):
                    hours.append(sample)
                else:
                    points.append(sample)
            slice_time = self.end_time if want_slice and step == self.total_steps else None
            yield step, OutputEvent(tuple(hours), slice_time, tuple(points))
            if slice_time is not None:
                want_slice = False
        if want_slice:
            yield self.total_steps, OutputEvent(slice_time=self.end_time)


class OutputAccumulator:
    """Consume ordered, halo-free local NumPy fields on a CPU worker."""

    def __init__(self):
        self.day_sum = {}
        self.month_sum = {}
        self.year_sum = {}
        self.hour_count = 0
        self.day_count = 0
        self.year_days = 0

    @staticmethod
    def _add(total, values):
        if not total:
            total.update((name, np.array(value, dtype=np.float64, copy=True))
                         for name, value in values.items())
        else:
            for name, value in values.items():
                total[name] += value

    @staticmethod
    def _mean(total, count):
        for value in total.values():
            value /= count
        return total

    def consume(self, event, fields):
        for hour in event.hours:
            self._add(self.day_sum, fields)
            self.hour_count += 1
            if hour.hour_end.hour == 0:
                if self.hour_count != 24:
                    raise ValueError(f"Expected 24 hourly samples, received {self.hour_count}")
                day = self._mean(self.day_sum, self.hour_count)
                self.day_sum = {}
                self.hour_count = 0
                end = hour.hour_end
                for group in hour.day_groups:
                    yield OutputRecord(group, end - DAY, end, 24), day
                if hour.accumulate_month:
                    self._add(self.month_sum, day)
                    self.day_count += 1
                if hour.month_groups:
                    start = (end - DAY).replace(day=1)
                    if self.day_count != (end - start).days:
                        raise ValueError(f"Incomplete set of daily means for {start:%Y-%m}")
                    month = self._mean(self.month_sum, self.day_count)
                    for group in hour.month_groups:
                        yield OutputRecord(group, start, end, 24 * self.day_count), month
                    self.month_sum = {}
                    self.day_count = 0
                if hour.accumulate_year:
                    self._add(self.year_sum, day)
                    self.year_days += 1
                if hour.finish_year:
                    start = end.replace(year=end.year - 1)
                    if self.year_days != (end - start).days:
                        raise ValueError(f"Incomplete set of daily means for {start:%Y}")
                    year = self._mean(self.year_sum, self.year_days)
                    yield OutputRecord("yearly", start, end, 24 * self.year_days), year
                    self.year_sum = {}
                    self.year_days = 0
        for point in event.period_slices:
            yield point, fields
        if event.slice_time is not None:
            yield OutputRecord("last_slice", event.slice_time, event.slice_time, 1), fields


class NetCDFOutput:
    """Write all products in one run file, atomically published on success."""

    def __init__(self, plan, path=None):
        self.plan = plan
        default = DEFAULT_OUTPUT_FILE
        if plan.experiment:
            default = default.with_name(f"{default.stem}_{plan.experiment}{default.suffix}")
        self.path = Path(path or os.environ.get("LICOM_OUTPUT_FILE") or default)
        self.dataset = None
        self.temporary = None

    def __enter__(self):
        from netCDF4 import Dataset

        self.path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=self.path.parent, prefix=f".{self.path.name}.",
                                suffix=".tmp", delete=False) as temp:
            self.temporary = Path(temp.name)
        try:
            self.dataset = Dataset(self.temporary, "w", format="NETCDF4")
            self.dataset.set_fill_off()
            self.dataset.title = "LICOM cubed-sphere model output"
            if self.plan.experiment:
                self.dataset.experiment = self.plan.experiment
            self.dataset.sampling = (
                "For each of 24 calendar hour ends use the nearest completed barotropic "
                "substep endpoint (earlier on a tie, minimum step one). Daily means weight "
                "those samples equally. Monthly and yearly means weight complete calendar "
                "days equally. Month-end and year-end snapshots use the final integrated "
                "substep at or before the ending calendar boundary."
            )
            self.dataset.grid_file = f"field/duogrid_C{self.plan.shape[1]}.npz"
            self.dataset.horizontal_grid = (
                "Native cubed-sphere tile, i, j indices without halos. Velocity components "
                "use the model's local cube basis."
            )
            self.dataset.barotropic_dt_seconds = self.plan.dt
            self.dataset.run_start = self.plan.start_time.isoformat()
            self.dataset.run_end = self.plan.end_time.isoformat()
            for dim, size in zip(("tile", "i", "j"), self.plan.shape):
                self.dataset.createDimension(dim, size)
            self.dataset.createDimension("nv", 2)
            for name in self.plan.groups:
                self._create_group(name)
        except BaseException:
            self.__exit__(*sys.exc_info())
            raise
        return self

    def _create_group(self, name):
        group = self.dataset.createGroup(name)
        group.createDimension("time", None)
        time = group.createVariable("time", "f8", ("time",))
        time.standard_name = "time"
        time.units = f"seconds since {self.plan.start_time:%Y-%m-%d %H:%M:%S}"
        time.calendar = "proleptic_gregorian"
        time.bounds = "time_bounds"
        group.createVariable("time_bounds", "f8", ("time", "nv"))
        period_point = name in ("monthly_slice", "yearly_slice")
        if period_point:
            period_end = group.createVariable("period_end", "f8", ("time",))
            period_end.long_name = "nominal end of the calendar period"
            period_end.units = time.units
            period_end.calendar = time.calendar
        group.createVariable("sample_count", "i4", ("time",)).long_name = (
            "number of samples contributing to the record"
        )
        # Divide each face evenly: two 192-wide chunks cover C384 without padding.
        spatial_chunks = tuple(ceil(n / ceil(n / 256)) for n in self.plan.shape[1:])
        for key in self.plan.variables:
            var = group.createVariable(key, "f8", ("time", "tile", "i", "j"),
                                       chunksizes=(1, 1, *spatial_chunks))
            var.cell_methods = "time: point" if period_point or name == "last_slice" else "time: mean"
            if period_point:
                var.coordinates = "period_end"
            if key in ("h0", "h0p"):
                var.units = "m"
            elif key in ("ub", "vb", "ubp", "vbp", "ub_ct", "vb_ct", "ub_cx",
                         "ub_cy", "vb_cx", "vb_cy", "celerity_x", "celerity_y"):
                var.units = "m s-1"
            elif key in ("advx", "advy"):
                var.units = "m s-2"

    def write(self, record, global_fields):
        group = self.dataset.groups[record.group]
        index = len(group.dimensions["time"])
        start = (record.start - self.plan.start_time).total_seconds()
        end = (record.end - self.plan.start_time).total_seconds()
        group["time"][index] = (start + end) / 2
        group["time_bounds"][index] = (start, end)
        group["sample_count"][index] = record.sample_count
        if record.period_end is not None:
            group["period_end"][index] = (record.period_end - self.plan.start_time).total_seconds()
        fields = global_fields.items() if isinstance(global_fields, Mapping) else global_fields
        written = set()
        for name, field in fields:
            if name in written or name not in self.plan.variables:
                raise ValueError(f"Unexpected output field {name!r}")
            if field.shape != self.plan.shape:
                raise ValueError(f"{name} has shape {field.shape}, expected {self.plan.shape}")
            group[name][index] = field
            written.add(name)
            del field
        if written != set(self.plan.variables):
            raise ValueError(f"Missing output field(s): {set(self.plan.variables) - written}")

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            if self.dataset is not None:
                self.dataset.close()
            if exc_type is None:
                os.replace(self.temporary, self.path)
        finally:
            self.temporary.unlink(missing_ok=True)
