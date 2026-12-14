"""Common CLI options for the offline ocean scripts."""
# 2026-12-14 — Keep omitted switches distinct from explicit --no-hot/--no-gm.
import argparse
import math


MODES = ('reference', 'resident', 'loop')


def add_model_flags(parser, *, gm_help=None):
    parser.add_argument('--devices', type=int, choices=(1, 2, 3, 6))
    parser.add_argument('--hot', action=argparse.BooleanOptionalAction)
    parser.add_argument('--gm', action=argparse.BooleanOptionalAction, help=gm_help)


def model_overrides(args):
    """Pass only explicit overrides to Namelist.create, before it resolves active inputs."""
    flags = {'pdev': args.devices, 'hot': args.hot, 'isopyc_gm': args.gm}
    return {key: value for key, value in flags.items() if value is not None}


def error_limit(text):
    value = float(text)
    if not math.isfinite(value) or value < 0:
        raise argparse.ArgumentTypeError('max-error must be finite and nonnegative')
    return value


def check_peaks(peaks, limit):
    """Use one absolute-error gate for both live and reloaded snapshots."""
    if limit is None:
        return
    failed = [key for key, value in peaks.items() if value > limit]
    if failed:
        raise AssertionError(f'outside requested absolute tolerance: {failed}')
    print('PASS', limit)
