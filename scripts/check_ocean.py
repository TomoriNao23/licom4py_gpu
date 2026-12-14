"""Compare six real-ocean tiles against an instrumented FP64 LICOM4 run."""
# 2026-12-14 — Isolate the defined Fortran regions, interface masks and optional replay.
import argparse
from pathlib import Path
import numpy as np
import jax

from functools import partial
from licom.initial.ocean_driver import prepare_ocean, density_step, mixing_step, pick, mapped
from licom.initial.ocean_files import OceanFiles

if __package__:
    from .ocean_reference import NATIVE, read_faces, read_tile
else:
    from ocean_reference import NATIVE, read_faces, read_tile


def _defined_region(stage, key):
    """Fortran leaves padding outside each output loop untouched."""
    if stage == 'readyc':
        if key in ('advx', 'advy', 'dlub', 'dlvb'):
            return NATIVE
        if key in ('dlu', 'dlv'):
            return (Ellipsis, slice(2, -2), slice(2, -2))
    if key in ('boundary_x', 'boundary_y', 'utf', 'vtf', 'uu_tracer', 'vv_tracer') or key.endswith(('_cx', '_cy')):
        return (Ellipsis, slice(3, -2), slice(3, -2))
    if key in ('ohbt_x', 'ohbt_y'):
        return (Ellipsis, slice(1, None), slice(1, None))
    return (Ellipsis,)


def _wet_interfaces(kmt, levels):
    """Interface k lies between layers k and k+1, so k == kmt is below the water column."""
    return np.arange(1, levels + 1)[:, None, None] < np.asarray(kmt)[..., None, :, :]


def _replay_mixing(directory, mixing, kmt):
    print('DIAGNOSTIC REPLAY. Substituting Fortran coefficients for active interfaces.')
    ref = read_faces(directory, 'readyc', ('akmt', 'akt'))
    wet = _wet_interfaces(kmt, mixing.akmt.shape[1])
    return mixing._replace(akmt=np.where(wet, ref['akmt'], 0),
                           akt_t=np.where(wet, ref['akt'][:, 0], 0),
                           akt_s=np.where(wet, ref['akt'][:, 1], 0))


def compare(directory, stage, data, *, atol=1e-11, rtol=1e-11, kmt=None,
            temperature=None):
    """Report maximum error on native cells and all defined comparison points."""
    stats = {}
    failed = []
    for tile in range(1, 7):
        refs = read_tile(directory, stage, tile, data)
        if set(data) != set(refs):
            raise KeyError(f'{stage} missing {set(data) - set(refs)}')
        for k, expected in refs.items():
            value = np.asarray(data[k][tile - 1])
            if value.shape != expected.shape:
                raise ValueError(f'{k} shape {value.shape} != {expected.shape}')
            region = _defined_region(stage, k)
            absolute = np.abs(value - expected)
            active = None
            if k in ('sbcx', 'sbcy', 'bbcx', 'bbcy'):
                # Surface and bottom boundary conditions are undefined on land.
                active = np.asarray(kmt[tile - 1]) > 0
            elif k in ('akmt', 'akt'):
                active = _wet_interfaces(kmt[tile - 1], value.shape[-3])
            if active is not None:
                absolute = np.where(active, absolute, 0)
            inner = absolute[NATIVE] if expected.ndim >= 2 and k != 'c' else absolute
            diff = absolute[region]
            rel = np.abs(expected[region])
            bad = ~np.isfinite(diff) | (diff > atol + rtol * rel)
            count = diff.size
            if active is not None:
                valid = np.broadcast_to(active, value.shape)[region]
                bad &= valid
                count = int(np.count_nonzero(valid))
            if k == 'ricdt':
                # A ratio of adjacent-layer differences is ill-conditioned for near-isothermal
                # water. Report the cross-multiplied residual alongside the strict comparison.
                dt = np.abs(np.diff(np.asarray(temperature[tile - 1]), axis=0))
                if bad.any():
                    print('ricdt strict', tile, int(bad.sum()), 'inner', int(bad[NATIVE].sum()),
                          'max |dT| at outliers', dt[bad].max(), 'max residual', (diff*dt).max())
            row = stats.setdefault(k, [0., 0., 0, 0, None])
            row[0] = max(row[0], float(np.max(inner)))
            if np.max(diff) > row[1] or not np.isfinite(diff).all():
                idx = np.unravel_index(diff.argmax(), diff.shape)
                row[1] = float(diff[idx])
                row[4] = (tile, tuple(map(int, idx)), float(value[region][idx]), float(expected[region][idx]))
            row[2] += int(np.sum(bad))
            row[3] += count
    for k, (inside, peak, n, count, worst) in stats.items():
        print(f'{stage:10} {k:13} core={inside:.5e} checked={peak:.5e} failed={n}/{count}',
              worst if n else '')
        if n:
            failed.append(f'{stage}.{k}')
    return failed


def run(args):
    errors = _check_stages(args)
    if errors:
        raise AssertionError('outside tolerance: ' + ', '.join(errors))
    print('PASS')


def _check_stages(args):
    with np.load(args.grid) as archive:
        grid = dict(archive)
    print('JAX', jax.__version__, jax.devices(), 'reference', args.reference)
    mesh, vertical, topo, monthly, forcing, state = prepare_ocean(
        OceanFiles.c192(args.inputdata), grid, args.restart, month=1, day=1)
    print('wet columns', int((topo['kmt'][NATIVE] > 0).sum()))
    errors = compare(args.reference, 'topo', {
        **topo, **{k: np.broadcast_to(v, (6,) + v.shape) for k, v in vertical.items()}})
    init = {k: state[k] for k in ('u v ub vb h0 ws utf vtf ub_cx ub_cy vb_cx vb_cy '
                                 'uu_cx uu_cy vv_cx vv_cy').split()}
    init.update(at=np.stack((state['t'], state['s']), axis=1))
    init.update({k + '_T12': v for k, v in monthly.items()})
    errors += compare(args.reference, 'init', init)
    errors += compare(args.reference, 'forcing', {k: v for k, v in forcing.items() if k != 'ustar'})
    if args.through == 'inputs':
        return errors
    rt = jax.jit(density_step)(state, forcing, topo, vertical, grid)
    errors += compare(args.reference, 'readyt',
                      {k: v for k, v in rt.items() if k not in ('utl', 'vtl')}, temperature=state['tb'])
    if args.through == 'readyt':
        return errors

    from licom.momentum.readyc import readyc
    mixing = jax.jit(mixing_step)(state, rt, forcing, topo, vertical, grid)
    if args.replay_mixing:
        mixing = _replay_mixing(args.reference, mixing, topo['kmt'])
    physics = dict(dtc=1200., am_hor=60000., hmix=args.physics)
    rc = mapped(partial(readyc, **physics), mesh)(
        state, forcing, mixing.akmt, topo, vertical, grid)
    fields = pick(rc, 'dlu dlv dlub dlvb sbcx sbcy bbcx bbcy ws advx advy')
    if not args.replay_mixing:
        fields['akmt'] = mixing.akmt
        fields['akt'] = np.stack((mixing.akt_t, mixing.akt_s), axis=1)
    errors += compare(args.reference, 'readyc', fields, kmt=topo['kmt'])
    if args.through == 'readyc':
        return errors

    from licom.momentum.ocean_rk import barotropic, baroclinic
    state.update(rt)
    state.update(rc)
    bt = mapped(partial(barotropic, dtb=60., nbb=20, **physics), mesh)(state, topo, grid)
    state.update(bt)
    errors += compare(args.reference, 'barotr', pick(state,
        'ub vb ubp vbp h0 h0p h0f h0l h0bf h0bl ub_ct vb_ct ub_cx vb_cy'))
    bc = mapped(partial(baroclinic, nbb=20, **physics), mesh)(state, forcing, topo, vertical, grid)
    state.update(bc)
    errors += compare(args.reference, 'baroclinic', pick(bc,
        'u v up vp uct vct utf vtf ws uu_tracer vv_tracer h0_tracer'))
    if args.through == 'momentum':
        return errors

    from licom.initial.ocean_driver import tracer_step, adjust
    ts = mapped(partial(tracer_step, gm=args.gm), mesh)(
        state, mixing, forcing, topo, vertical, grid)
    fields = dict(at=np.stack((ts['t'], ts['s']), axis=1))
    errors += compare(args.reference, 'tracer', fields)
    t, s = mapped(adjust, mesh)(ts['t'], ts['s'], topo, vertical, grid)
    errors += compare(args.reference, 'convection', dict(at=np.stack((t, s), axis=1)))
    return errors


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputdata', type=Path, required=True)
    p.add_argument('--reference', type=Path, required=True)
    p.add_argument('--grid', type=Path, required=True)
    p.add_argument('--restart', help='path containing literal {tile} for a hot start')
    p.add_argument('--through', default='inputs', choices=('inputs', 'readyt', 'readyc', 'momentum', 'convection'))
    p.add_argument('--gm', action='store_true')
    p.add_argument('--replay-mixing', action='store_true',
                   help='diagnostic only, use Fortran akmt/akt to isolate downstream errors')
    p.add_argument('--physics', default='dkrz', choices=('dkrz', 'login01'))
    args = p.parse_args()
    if args.replay_mixing and args.through in ('inputs', 'readyt'):
        p.error('--replay-mixing needs at least --through readyc')
    if args.physics == 'dkrz' and args.through in ('momentum', 'convection'):
        print('WARNING: the DKRZ AM_HOR scaling with 60000 diverged in the C192 reference.')
    run(args)
