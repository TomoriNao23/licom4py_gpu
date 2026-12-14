#!/usr/bin/env python3
"""Compare fresh short and long LICOM runs within one Slurm GPU allocation."""

import argparse
import configparser
from copy import deepcopy
import json
import math
import os
import re
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DAY = 86400
RTOL, ATOL = 1e-10, 1e-12


def allocation(devices):
    env = os.environ
    nodes = env.get("SLURM_JOB_NUM_NODES") or env.get("SLURM_NNODES", "0")
    if not env.get("SLURM_JOB_ID") or int(nodes) != 1:
        raise ValueError("Run this benchmark inside a single-node Slurm GPU allocation")
    cpus = env.get("SLURM_JOB_CPUS_PER_NODE") or env.get("SLURM_CPUS_ON_NODE", "")
    match = re.fullmatch(r"(\d+)(?:\(x1\))?", cpus)
    if not match or int(match[1]) < devices:
        raise ValueError(f"Insufficient or unknown allocated CPUs for {devices} GPUs: {cpus!r}")
    return (int(match[1]) // devices) * devices


def read_log(path, devices, processes, start, end):
    text = path.read_text()
    if not re.search(rf"^Devices \({devices}\): (?:GPU|CUDA|ROCM)\b", text, re.M):
        raise ValueError(f"{path}: missing expected GPU mesh")
    rank_pattern = r"^Slurm task (\d+)/(\d+), host=([^,]+), local_rank=(\d+)"
    ranks = re.findall(rank_pattern, text, re.M)
    if processes > 1:
        expected = {(rank, processes, rank) for rank in range(processes)}
        found = {(int(rank), int(size), int(local)) for rank, size, _, local in ranks}
        if found != expected or len({row[2] for row in ranks}) != 1:
            raise ValueError(f"{path}: incomplete single-node rank placement")
    phases = {}
    for label in ("Initial", "Schedule.run"):
        times = re.findall(rf"^{re.escape(label)} time: (\d+(?:\.\d+)?) s$", text, re.M)
        if len(times) != 1:
            raise ValueError(f"{path}: expected one successful {label} timer")
        phases[label] = float(times[0])
    diagnostics = {}
    for label, expected_time in (("Initial", start), ("Final", end)):
        pattern = rf"^{label} time: (\d{{4}}-\d{{2}}-\d{{2}}-\d{{2}}(?::\d{{2}}:\d{{2}})?)\n(.*?)^-{{6,}}$"
        blocks = re.findall(pattern, text, re.M | re.S)
        fmt = "%Y-%m-%d-%H:%M:%S" if expected_time.minute or expected_time.second else "%Y-%m-%d-%H"
        if len(blocks) != 1 or blocks[0][0] != expected_time.strftime(fmt):
            raise ValueError(f"{path}: missing or incorrect {label} model timestamp")
        rows = re.findall(r"^Global (h0|ub|vb):([^\n]+)$", blocks[0][1], re.M)
        fields = {key: [float(value) for value in row.split()] for key, row in rows}
        if len(rows) != 3 or set(fields) != {"h0", "ub", "vb"} or not all(
            len(values) == 3 and all(map(math.isfinite, values)) for values in fields.values()
        ):
            raise ValueError(f"{path}: incomplete or nonfinite {label} diagnostics")
        diagnostics[label] = {"time": blocks[0][0], "max_min_mean": fields}
    return {
        "initial_s": phases["Initial"],
        "schedule_s": phases["Schedule.run"],
        "diagnostics": diagnostics,
    }


def check_diagnostics(first, second):
    errors = {}
    for label in ("Initial", "Final"):
        a, b = first["diagnostics"][label], second["diagnostics"][label]
        if a["time"] != b["time"]:
            raise ValueError(f"{label} diagnostics have different model times")
        maximum = 0.0
        for field, values in a["max_min_mean"].items():
            for left, right in zip(values, b["max_min_mean"][field]):
                if not math.isclose(left, right, rel_tol=RTOL, abs_tol=ATOL):
                    raise ValueError(
                        f"{label} diagnostic mismatch at {a['time']}: {field} {left} vs {right}"
                    )
                maximum = max(maximum, abs(left - right))
        errors[label] = maximum
    return errors


@dataclass
class ModelInput:
    config: configparser.ConfigParser
    start: datetime
    grid: Path
    devices: int
    baroclinic_dt: int
    barotropic_dt: int

    def baroclinic_steps(self, days):
        steps, remainder = divmod(days * DAY, self.baroclinic_dt)
        if remainder:
            raise ValueError(
                f"{days} simulated day(s) are not divisible by "
                f"baroclinic_dt={self.baroclinic_dt} s"
            )
        return steps


def load_model_input(path):
    cfg = configparser.ConfigParser()
    with path.open() as file:
        cfg.read_file(file)
    for section in ("gpu_mesh", "time_params"):
        if section not in cfg:
            raise ValueError(f"{path}: missing [{section}] section")

    mesh = cfg["gpu_mesh"]
    if mesh.getint("node", 1) != 1:
        raise ValueError("The base namelist must specify a single node")
    shape = [mesh.getint(key, 1) for key in ("pdev", "px", "py")]
    devices = math.prod(shape)
    if min(shape) < 1 or devices < 2:
        raise ValueError("The base mesh must have positive dimensions and at least two devices")
    bc = cfg.getint("run_params", "baroclinic_dt", fallback=3000)
    bt = cfg.getint("run_params", "barotropic_dt", fallback=150)
    if min(bc, bt) <= 0 or bc % bt:
        raise ValueError(
            "Require positive time steps and a whole number of barotropic steps per baroclinic step"
        )

    dates = cfg["time_params"]
    start = datetime(
        dates.getint("start_year", 2000), dates.getint("start_month", 1),
        dates.getint("start_day", 1), dates.getint("start_hour", 0),
        dates.getint("start_minute", 0), dates.getint("start_second", 0),
    )
    for key in list(dates):
        if key.startswith("integration_"):
            del dates[key]
    if not cfg.has_section("async_io"):
        cfg.add_section("async_io")
    cfg["async_io"]["diag_freq"] = "0"
    cfg.remove_section("output")  # Timed runs and warmups produce only endpoint diagnostics.
    mesh["node"] = "1"

    nx = cfg.getint("grid", "nx", fallback=96)
    grid = ROOT / "field" / f"duogrid_C{nx}.npz"
    if not grid.is_file():
        raise FileNotFoundError(grid)
    return ModelInput(cfg, start, grid, devices, bc, bt)


def run_case(model, ranks, days, total_cpus, out, env, previous_digest):
    """Use days=None for a single untimed barotropic substep in a fresh process."""
    warmup = days is None
    config = deepcopy(model.config)
    if warmup:
        name = f"warmup-{ranks}rank"
        seconds = model.barotropic_dt
        if not config.has_section("run_params"):
            config.add_section("run_params")
        config["run_params"]["baroclinic_dt"] = str(seconds)
        config["time_params"]["integration_seconds"] = str(seconds)
        env = dict(env, LICOM_CHUNK_STEPS="1")
    else:
        name = f"{ranks}rank-{days}d"
        seconds = days * DAY
        config["time_params"]["integration_days"] = str(days)

    ini = out / f"{name}.ini"
    log = out / f"{name}.log"
    config["gpu_mesh"]["process"] = str(ranks)
    with ini.open("x") as file:
        config.write(file)

    # Read the grid on the compute node before starting the wall clock.
    prefetch = ["srun", "--mpi=none", "-N1", "-n1", "-c1", "sha256sum", str(model.grid)]
    checksum = subprocess.check_output(prefetch, text=True, env=env).split()
    if not checksum or not re.fullmatch("[0-9a-f]{64}", checksum[0]):
        raise ValueError("Could not read the grid checksum")
    digest = checksum[0]
    if previous_digest is not None and digest != previous_digest:
        raise ValueError("Grid checksum changed between runs")

    cmd = [
        "make", "--no-print-directory", "run", f"NAMELIST={ini}",
        f"LICOM_CPUS_PER_TASK={total_cpus // ranks}",
    ]
    print(f"Starting {name} on Slurm job {env['SLURM_JOB_ID']}", flush=True)
    with log.open("x") as file:
        before = None if warmup else time.perf_counter()
        completed = subprocess.run(
            cmd, cwd=ROOT, env=env, stdout=file, stderr=subprocess.STDOUT
        )
        if before is not None:
            elapsed = time.perf_counter() - before
            print(f"Benchmark wall time: {elapsed:.6f} s", file=file)
    if completed.returncode:
        raise RuntimeError(f"{name} failed with exit {completed.returncode}; see {log}")
    end = model.start + timedelta(seconds=seconds)
    metrics = read_log(log, model.devices, ranks, model.start, end)
    run = {"log": log.name, "namelist": ini.name}
    if not warmup:
        run.update(metrics, wall_s=elapsed)
    return run, digest


def summarize(runs, short, long, devices, extra_steps):
    diagnostics = {
        days: check_diagnostics(runs[1][days], runs[devices][days])
        for days in (short, long)
    }
    increments = {}
    for ranks, pair in runs.items():
        wall = pair[long]["wall_s"] - pair[short]["wall_s"]
        schedule = pair[long]["schedule_s"] - pair[short]["schedule_s"]
        if min(wall, schedule) <= 0:
            raise ValueError(f"{ranks} rank(s): long-minus-short time must be positive")
        increments[ranks] = {
            "wall_s": wall,
            "schedule_s": schedule,
            "wall_s_per_barotropic_step": wall / extra_steps,
            "schedule_s_per_barotropic_step": schedule / extra_steps,
        }
    return {
        "runs": runs,
        "long_minus_short": increments,
        "wall_speedup": increments[1]["wall_s"] / increments[devices]["wall_s"],
        "schedule_speedup": increments[1]["schedule_s"] / increments[devices]["schedule_s"],
        "diagnostic_max_abs_difference": diagnostics,
        "rtol": RTOL,
        "atol": ATOL,
    }


def print_summary(result):
    short, long = result["short_days"], result["long_days"]
    print(f"Elapsed seconds for {short} and {long} simulated days")
    print("Ranks  Wall short   Wall long  Wall delta   Schedule short  Schedule long  Schedule delta")
    for ranks, pair in result["runs"].items():
        delta = result["long_minus_short"][ranks]
        print(
            f"{ranks:5d}  {pair[short]['wall_s']:10.3f}  {pair[long]['wall_s']:10.3f}"
            f"  {delta['wall_s']:10.3f}  {pair[short]['schedule_s']:15.3f}"
            f"  {pair[long]['schedule_s']:13.3f}  {delta['schedule_s']:14.3f}"
        )
    print(
        f"Speedup from one process to {result['devices']} processes "
        f"(long-minus-short): wall {result['wall_speedup']:.5f}x, "
        f"Schedule.run {result['schedule_speedup']:.5f}x"
    )


def benchmark(args):
    short, long = args.short_days, args.long_days
    if not 0 < short < long:
        raise ValueError("Require 0 < --short-days < --long-days")
    model = load_model_input(args.namelist)
    short_steps = model.baroclinic_steps(short)
    long_steps = model.baroclinic_steps(long)
    chunk = math.gcd(short_steps, long_steps)
    devices = model.devices
    total_cpus = allocation(devices)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError(f"Output directory must be new or empty: {out}")
    env = os.environ.copy()
    for key in ("LICOM_TIMING_STEPS", "MFLAGS", "MAKEFLAGS"):
        env.pop(key, None)
    env.update(
        LICOM_CHUNK_STEPS=str(chunk),
        JAX_ENABLE_COMPILATION_CACHE="false",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        JAX_ENABLE_X64="1",
    )

    digest = None
    warmups = {}
    for ranks in (1, devices):
        warmups[ranks], digest = run_case(model, ranks, None, total_cpus, out, env, digest)

    runs = {1: {}, devices: {}}
    for ranks, days in ((1, short), (devices, long), (devices, short), (1, long)):
        runs[ranks][days], digest = run_case(model, ranks, days, total_cpus, out, env, digest)
    extra_steps = (long_steps - short_steps) * (model.baroclinic_dt // model.barotropic_dt)
    result = summarize(runs, short, long, devices, extra_steps)
    result.update(
        job=env["SLURM_JOB_ID"],
        node_list=env.get("SLURM_JOB_NODELIST"),
        devices=devices,
        total_cpus=total_cpus,
        grid=str(model.grid),
        grid_sha256=digest,
        source_namelist=str(args.namelist.resolve()),
        baroclinic_dt_s=model.baroclinic_dt,
        barotropic_dt_s=model.barotropic_dt,
        warmups=warmups,
        warmup_barotropic_steps=1,
        chunk_baroclinic_steps=chunk,
        chunk_simulated_seconds=chunk * model.baroclinic_dt,
        short_baroclinic_steps=short_steps,
        long_baroclinic_steps=long_steps,
        short_days=short,
        long_days=long,
        extra_barotropic_steps=extra_steps,
    )
    path = out / "result.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print_summary(result)
    print(f"Wrote {path}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--namelist", type=Path, default=ROOT / "scripts" / "namelist")
    parser.add_argument("--short-days", type=int, default=1)
    parser.add_argument("--long-days", type=int, default=2)
    parser.add_argument(
        "--output", type=Path, required=True,
        help="New or empty directory for inputs, logs, and result",
    )
    try:
        benchmark(parser.parse_args())
    except (ValueError, OSError, RuntimeError, configparser.Error, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Benchmark failed: {error}\n")
