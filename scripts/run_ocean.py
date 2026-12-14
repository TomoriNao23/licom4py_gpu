"""Run C192, C384 or C768 offline or compare a selected interval with LICOM4."""
# 2026-12-14 — Share snapshot checks and keep the original imports for comparison jobs.
import argparse
from dataclasses import replace
import os
from pathlib import Path
import numpy as np

from licom.ocean_model import OceanModel, ocean_defaults, run_ocean
from licom.readnamelist import Namelist

if __package__:
    from .ocean_cli import MODES, add_model_flags, check_peaks, error_limit, model_overrides
    from .ocean_reference import NATIVE, metrics, read_tile, report
else:
    from ocean_cli import MODES, add_model_flags, check_peaks, error_limit, model_overrides
    from ocean_reference import NATIVE, metrics, read_tile, report


def compare_state(root, model):
    wet = np.asarray(model.topo['vit'][NATIVE], dtype=bool)
    return report(metrics(root, model.state), wet)


def parse_run(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--namelist', type=Path, help='LICOM namelist with case = ocean')
    parser.add_argument('--root', type=Path, help='directory containing inputdata and ng3')
    parser.add_argument('--resolution', type=int, choices=(192, 384, 768))
    parser.add_argument('--dtc', type=int)
    parser.add_argument('--dtb', type=int)
    parser.add_argument('--am-hor', type=float)
    parser.add_argument('--restoring-days', type=float)
    parser.add_argument('--restart-path', help='restart path containing {tile} and optionally {date}')
    add_model_flags(parser, gm_help='default on for ng3, C384 and C768, off for cold C192')
    parser.add_argument('--steps', type=int, help='number of baroclinic intervals')
    parser.add_argument('--mode', choices=('auto', *MODES),
                        help='auto selects resident or loop from the grid size and device count')
    parser.add_argument('--report-every', type=int, help='steps per progress report (default 7200 s)')
    parser.add_argument('--dry-run', action='store_true', help='print effective setup without loading arrays')
    parser.add_argument('--output', type=Path, help='write a native-grid NetCDF snapshot')
    parser.add_argument('--compare', type=Path, help='reference directory at the requested final interval')
    parser.add_argument('--max-error', type=error_limit, help='optional absolute comparison threshold in m, m/s, deg C, psu')
    args = parser.parse_args(argv)
    overrides = model_overrides(args)
    for flag, name in (('mode', 'mode'), ('dtc', 'baroclinic_dt'), ('dtb', 'barotropic_dt'),
                       ('report_every', 'report_every'), ('am_hor', 'am_hor'),
                       ('restoring_days', 'restoring_days')):
        value = getattr(args, flag)
        if value is not None:
            overrides[name] = value
    if args.root:
        overrides['root'] = str(args.root.resolve())
    if args.output:
        overrides['snapshot'] = str(args.output.resolve())
    if args.restart_path:
        overrides['restart'] = str(Path(args.restart_path).resolve())
    if args.namelist or (not args.root and os.getenv('LICOM_NAMELIST')):
        cfg = Namelist.create(args.namelist, **overrides)
        if cfg.case != 'ocean' or (args.resolution and args.resolution != cfg.nx):
            parser.error('select an ocean namelist matching your input grid')
    elif args.root:
        n = args.resolution or 192
        for key, value in ocean_defaults(n, args.hot).items():
            overrides.setdefault(key, value)
        cfg = Namelist(case='ocean', nx=n, ny=n, npz=30, halo=3, start_year=2115,
                       integration_seconds=6*overrides['baroclinic_dt'], **overrides)
    else:
        parser.error('select --namelist or --root')
    if args.steps is not None:
        cfg = replace(cfg, integration_years=None, integration_months=None, integration_days=None,
                      integration_hours=None, integration_minutes=None,
                      integration_seconds=args.steps * cfg.baroclinic_dt)
    if args.restart_path and not cfg.hot:
        parser.error('--restart-path requires a hot start')
    if args.max_error is not None and not args.compare:
        parser.error('max-error requires --compare')
    return args, cfg


def main():
    from licom.kernel.native_halo import ocean_session
    args, cfg = parse_run()
    with ocean_session(cfg.halo_backend):
        model = run_ocean(cfg, dry_run=args.dry_run)
        if cfg.halo_backend == 'rccl' and not args.dry_run:
            import jax
            jax.block_until_ready(model.state)
    if args.dry_run:
        return
    if args.compare:
        check_peaks(compare_state(args.compare, model), args.max_error)


if __name__ == '__main__':
    main()
