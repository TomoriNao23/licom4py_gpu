"""Time complete forced LICOM4 updates and compare identical model trajectories."""
# 2026-12-14 — Separate option parsing from the timed benchmark and check complete states.
import argparse
from copy import copy
import json
import os
from pathlib import Path
from time import perf_counter

import jax
import numpy as np

from licom.ocean_model import OceanModel, ocean_options
from licom.ocean_perf import OceanStepper
from licom.readnamelist import Namelist

if __package__:
    from .ocean_cli import MODES, add_model_flags, error_limit, model_overrides
else:
    from ocean_cli import MODES, add_model_flags, error_limit, model_overrides


def compare(state, expected):
    """Include all histories, counters and duplicate halo cells."""
    if state.keys() != expected.keys():
        raise ValueError(f'comparison fields differ: {sorted(state.keys() ^ expected.keys())}')
    errors = {}
    for key, x in state.items():
        a, b = np.asarray(x), np.asarray(expected[key])
        if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError(f'bad comparison arrays for {key}')
        diff = (a - b) * (1000. if key in ('s', 'sb') else 1.)
        errors[key] = dict(max_abs=float(np.max(np.abs(diff))),
                           rms=float(np.sqrt(np.mean(np.square(diff)))),
                           different=int(np.count_nonzero(diff)))
    return errors


def benchmark(base, mode, args):
    # advance() replaces state and forcing dictionaries without mutating
    # their arrays. Every run therefore starts from the same restart state.
    model = copy(base)
    start = perf_counter()
    stepper = None if mode == 'reference' else OceanStepper(model, mode=mode)
    if stepper is not None:
        jax.block_until_ready((stepper.grid, stepper.vertical))
    setup = perf_counter() - start

    def timed(count):
        begin = perf_counter()
        if stepper is None:
            for _ in range(count):
                model.advance()
        else:
            stepper.advance(count)
        jax.block_until_ready(model.state)
        return perf_counter() - begin

    first = timed(1)
    print(f'{mode} setup_s={setup:.5f} first_s={first:.5f}', flush=True)
    warm = timed(args.warmup) if args.warmup else 0.
    print(f'{mode} additional_warmup={args.warmup} warmup_s={warm:.5f}', flush=True)
    samples = []
    for number in range(args.samples):
        elapsed = timed(args.steps)
        samples.append(elapsed)
        print(f'{mode} sample={number+1} steps={args.steps} seconds={elapsed:.6f} '
              f'step_ms={elapsed*1000/args.steps:.4f} model_time={model.time.isoformat()}',
              flush=True)
    per_step = float(np.median(samples)) / args.steps
    seconds = model.dt.total_seconds()
    metrics = dict(setup_s=setup, first_step_s=first, warmup_steps=args.warmup, warmup_s=warm,
                   seconds_per_sample=samples, median_s_per_step=per_step,
                   stable_steps=args.samples * args.steps, steps_per_sample=args.steps,
                   stable_physical_seconds=seconds*args.samples*args.steps,
                   stable_wall_seconds=sum(samples),
                   simulated_years_per_day_365=seconds / (365. * per_step),
                   step_count=model.step, simulated_seconds=seconds*model.step,
                   model_time=model.time.isoformat())
    return metrics, model.state


def parse_benchmark(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--root', type=Path)
    source.add_argument('--namelist', type=Path, help='use the ocean inputs, physics and device count')
    add_model_flags(parser)
    parser.add_argument('--model-kwargs', type=json.loads, default={},
                        help='extra OceanModel constructor arguments as a JSON object')
    parser.add_argument('--modes', nargs='+', choices=MODES, default=list(MODES))
    parser.add_argument('--steps', type=int, default=6, help='steps per stable sample')
    parser.add_argument('--samples', type=int, default=3)
    parser.add_argument('--warmup', type=int, default=2, help='extra steps after first call')
    parser.add_argument('--cache', type=Path, help='optional persistent JAX compilation cache')
    parser.add_argument('--output', type=Path, help='write JSON including field errors')
    parser.add_argument('--max-error', type=error_limit, help='maximum absolute error vs first mode')
    args = parser.parse_args(argv)
    if args.warmup < 0 or min(args.steps, args.samples) < 1:
        parser.error('use nonnegative warmup and positive steps and samples')
    if len(set(args.modes)) != len(args.modes):
        parser.error('select each mode once')
    if args.max_error is not None and len(args.modes) < 2:
        parser.error('max-error needs at least two modes')
    if args.cache:
        jax.config.update('jax_compilation_cache_dir', str(args.cache.resolve()))
    if not jax.config.x64_enabled:
        parser.error('enable JAX_ENABLE_X64=1 for the reference run')
    if not isinstance(args.model_kwargs, dict):
        parser.error('--model-kwargs must be a JSON object')
    duplicates = args.model_kwargs.keys() & {'root', 'devices', 'hot', 'gm'}
    if duplicates:
        parser.error('use the dedicated options for ' + ', '.join(sorted(duplicates)))
    if args.namelist:
        if args.model_kwargs:
            parser.error('specify model parameters in the namelist or use --root with --model-kwargs')
        cfg = Namelist.create(args.namelist, **model_overrides(args))
        options = ocean_options(cfg)
        args.model_kwargs = dict(namelist=str(args.namelist.resolve()), **cfg.ocean_physics)
    else:
        # Benchmarks from --root have historically used a hot, GM-enabled start.
        options = dict(root=args.root, hot=args.hot is not False, gm=args.gm is not False,
                       devices=args.devices or 1, **args.model_kwargs)
    return args, options


def main():
    from licom.kernel.native_halo import ocean_session
    args, options = parse_benchmark()
    with ocean_session(options.get('halo_backend', 'jax')):
        run_benchmark(args, options)


def run_benchmark(args, options):
    devices = jax.local_devices()[:options['devices']]
    start = perf_counter()
    base = OceanModel(**options)
    jax.block_until_ready((base.state, base.topo, base.forcing, base.monthly))
    initial = perf_counter() - start
    forcing_peak = {k:float(np.max(np.abs(np.asarray(x)))) for k, x in base.forcing.items()}
    if not any(forcing_peak.get(k, 0) > 0 for k in ('su','sv','swv','nswv')):
        raise ValueError('no active wind or heat forcing')
    nbb = getattr(base, 'nbb', 20)
    summary = dict(jax=jax.__version__, platform=devices[0].platform, device=devices[0].device_kind,
                   halo_backend=options.get('halo_backend', 'jax'),
                   devices=len(devices), job=os.environ.get('SLURM_JOB_ID'), x64=True,
                   hot=base.hot, gm=base.gm, state_shape=list(base.state['t'].shape),
                   resolution=base.state['t'].shape[-1]-6, levels=base.state['t'].shape[1],
                   model_options=args.model_kwargs, barotropic_steps=nbb,
                   barotropic_timestep_s=base.dt.total_seconds()/nbb,
                   timestep_s=base.dt.total_seconds(), model_start=base.time.isoformat(),
                   first_mode=args.modes[0], initialization_s=initial, forcing_max_abs=forcing_peak,
                   cache=str(args.cache) if args.cache else None, results={})
    print(json.dumps(summary), flush=True)
    reference = None
    for mode in args.modes:
        result, state = benchmark(base, mode, args)
        if reference is None:
            reference = state
            baseline_time = result['median_s_per_step']
        else:
            result['errors'] = compare(state, reference)
            result['max_error'] = max(v['max_abs'] for v in result['errors'].values())
            print(f"{mode} max_abs={result['max_error']:.6g} (salinity in psu)", flush=True)
        result['speedup'] = baseline_time / result['median_s_per_step']
        print(f"{mode} SYPD={result['simulated_years_per_day_365']:.4f} "
              f"speedup={result['speedup']:.4f}", flush=True)
        summary['results'][mode] = result
        if args.output:
            args.output.write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
        if args.max_error is not None and result.get('max_error', 0.) > args.max_error:
            raise AssertionError(f'{mode} exceeds requested error threshold')
        # Release the previous candidate before allocating the next run.
        del state


if __name__ == '__main__':
    main()
