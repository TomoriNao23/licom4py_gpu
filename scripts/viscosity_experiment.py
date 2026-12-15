"""C192 ten-year viscosity comparisons and fixed-length pilot integrations."""
import argparse
from datetime import datetime, timedelta
import hashlib
import json
from pathlib import Path
import time

import jax
import numpy as np
import jax.numpy as j
from licom.ocean_model import OceanModel, ocean_options
from licom.ocean_perf import OceanStepper
from licom.readnamelist import Namelist

@jax.jit
def diagnose(state, topo, grid, dz):
    def core(a):
        return a[..., 3:-3, 3:-3]
    mask = topo['vit'] > 0
    wet = core(mask)
    surface = wet[:, 0]
    area = core(grid['a_da']) * surface
    vol = area[:, None] * wet * dz[:, None, None]
    h = core(state['h0'])
    t, s = core(state['t']), 35 + 1000 * core(state['s'])
    c = grid['a_c2l'][:, 3:-3, 3:-3]
    def speed(u, v, mat):
        x = mat[..., 0, 0] * u + mat[..., 0, 1] * v
        y = mat[..., 1, 0] * u + mat[..., 1, 1] * v
        return j.hypot(x, y)
    uv = speed(core(state['u']), core(state['v']), c[:, None])
    bar = speed(core(state['ub']), core(state['vb']), c)
    coastal = wet & ~core(j.roll(mask, 1, -2) & j.roll(mask, -1, -2) &
                           j.roll(mask, 1, -1) & j.roll(mask, -1, -1))
    def peak(a, cond):
        return j.max(j.where(cond, j.abs(a), 0.))
    face_max = []
    for key, axis in (('utf', -2), ('vtf', -1)):
        faces = (..., slice(3, -2), slice(3, -3)) if axis == -2 else (..., slice(3, -3), slice(3, -2))
        closed = ~(mask & j.roll(mask, 1, axis))[faces]
        face_max.append(peak(state[key][faces], closed))
    def mean(a, weight):
        return (a * weight).sum() / weight.sum()
    return dict(hmean=mean(h, area), hrms=j.sqrt(mean(h*h, area)), hmax=peak(h, surface),
                hmin_total=j.min(j.where(surface, h + core(topo['dzph']), j.inf)),
                ubar_max=peak(bar, surface), ubar_dry=peak(bar, ~surface),
                umax=peak(uv, wet), umax_coast=peak(uv, coastal), u_dry=peak(uv, ~wet),
                u_rms_coast=j.sqrt(mean(uv**2, vol * coastal)), ke=0.5*mean(uv**2, vol),
                edge_max=j.maximum(*(peak(core(state[key]), wet) for key in ('utf','vtf'))),
                closed_max=j.maximum(*face_max), tmean=mean(t, vol), smean=mean(s, vol),
                tmin=j.min(j.where(wet, t, j.inf)), tmax=j.max(j.where(wet, t, -j.inf)),
                smin=j.min(j.where(wet, s, j.inf)), smax=j.max(j.where(wet, s, -j.inf)),
                wet_count=wet.sum(), volume=vol.sum())


def surface_stats(m, stats):
    """Spatial roughness and area-weighted temporal variance from daily velocities."""
    interior = np.s_[:, 3:-3, 3:-3]
    c = m.grid["a_c2l"][interior]
    u, v = (np.asarray(m.state[k][:, 0])[interior] for k in ("u", "v"))
    vel = np.stack((c[..., 0, 0]*u + c[..., 0, 1]*v, c[..., 1, 0]*u + c[..., 1, 1]*v))
    wet = np.asarray(m.topo["kmt"])[interior] > 0
    w = m.grid["a_da"][interior] * wet
    w = w / w.sum()
    # Welford moments over each grid cell, before spatial averaging.
    if not stats:
        stats.update(n=0, mean=np.zeros_like(vel), m2=np.zeros_like(vel))
    stats["n"] += 1
    delta = vel - stats["mean"]
    stats["mean"] += delta / stats["n"]
    stats["m2"] += delta * (vel - stats["mean"])
    eke = .5 * (stats["m2"] * w).sum() / stats["n"]
    # Omit tile edges and coastlines instead of differencing across a wall.
    valid = wet[:, 1:-1, 1:-1] & wet[:, :-2, 1:-1] & wet[:, 2:, 1:-1]
    valid &= wet[:, 1:-1, :-2] & wet[:, 1:-1, 2:]
    wmid = w[:, 1:-1, 1:-1] * valid
    residual = vel[..., 1:-1, 1:-1] - .25 * (vel[..., :-2, 1:-1] + vel[..., 2:, 1:-1]
                                            + vel[..., 1:-1, :-2] + vel[..., 1:-1, 2:])
    rough = np.sqrt((residual**2 * wmid).sum() / wmid.sum())
    return dict(surface_ke=.5 * (vel**2 * w).sum(), surface_eke=eke,
                surface_samples=stats["n"], grid_residual_rms=rough)


START, END = datetime(2115,1,1), datetime(2125,1,1)
N = (END-START).days
CHECKS = {1,7,30,90,180} | {(datetime(y,1,1)-START).days for y in range(2116,2126)}


def save(path, m, identity, stats):
    if m.time != START+m.step*m.dt or m.step % 72:
        raise ValueError('checkpoint is not at midnight')
    tmp = path.with_suffix('.partial')
    with tmp.open('wb') as f:
        np.savez(f, step=np.int64(m.step), identity=identity,
                 **{'stats_' + k: v for k, v in stats.items()},
                 **{k: np.asarray(x) for k,x in m.state.items()})
    tmp.replace(path)


def restore(path, m, identity, stats):
    with np.load(path,allow_pickle=False) as ds:
        aux = {'step', 'identity', 'stats_n', 'stats_mean', 'stats_m2'}
        if str(ds['identity']) != identity or set(ds.files) != set(m.state) | aux:
            raise ValueError('different code, inputs or state fields')
        step = int(ds['step'])
        if step % 72 or not 0 < step <= N*72:
            raise ValueError('invalid model day')
        time = START + step*m.dt
        expected = (time - datetime((time - timedelta(days=1)).year, 1, 1)).days
        if int(ds['stats_n']) != expected:
            raise ValueError('inconsistent daily velocity sample count')
        moments = {k: ds['stats_' + k] for k in ('mean', 'm2')}
        for field in moments.values():
            if field.shape != (2, 6, m.resolution, m.resolution) or not np.isfinite(field).all():
                raise ValueError('invalid surface velocity moments')
        state = {}
        for k, s in m.state.items():
            a = ds[k]
            if a.shape != s.shape or a.dtype != s.dtype or not np.isfinite(a).all():
                raise ValueError(f'bad restart field {k}')
            state[k] = jax.device_put(a, s.sharding)
    stats.update(n=expected, **moments)
    m.step, m.time, m.state = step, time, state
    # advance_steps refreshes the forcing at the next midnight start.
    return step//72


def snapshot(m, out):
    dest = out / f"day{m.step//72:05d}_{m.time:%Y%m%d}.nc"
    tmp = dest.with_suffix('.partial.nc')
    m.write_snapshot(tmp)
    tmp.replace(dest)


def record(m, run, start):
    metrics = diagnose(m.state,m.topo,run.grid,run.vertical['dzp'])
    row = {key:float(v) for key,v in metrics.items()}
    row.update(day=m.step//72, step=m.step, time=m.time.isoformat(),
               elapsed_s=time.monotonic()-start)
    return row


def run_case(args):
    cfg = Namelist.create(args.namelist)
    params = ocean_options(cfg)
    if not (params['resolution'] == 192 and cfg._start_datetime == START and cfg._end_datetime == END
            and cfg._total_baroclinic_steps == 263016 and cfg.baroclinic_dt == 1200
            and cfg.barotropic_dt == 60 and cfg.hot and cfg.isopyc_gm and jax.config.x64_enabled):
        raise RuntimeError("expected the C192 hot-start comparison configuration")
    if not 1 <= args.days <= N:
        raise ValueError("invalid run length")
    if args.pilot and (args.test_restart or args.resume):
        raise ValueError("pilot runs do not use checkpoints")
    digest = hashlib.sha256(args.namelist.read_bytes())
    for path in sorted((Path(__file__).resolve().parents[1] / "src/licom").rglob("*.py")):
        if not path.name.startswith("."):
            digest.update(path.read_bytes())
    tag = digest.hexdigest()
    out = args.out
    out.mkdir(exist_ok=False,parents=True)
    (out/"namelist").write_bytes(args.namelist.read_bytes())
    (out/"identity.txt").write_text(tag+"\n")
    stats = {}
    t0 = time.monotonic()
    print('CONFIG',params,cfg.ocean_mode,tag,jax.__version__,jax.devices(),flush=True)
    m = OceanModel(**params)
    run = OceanStepper(m, mode=cfg.ocean_mode)
    day0 = restore(args.resume,m,tag,stats) if args.resume else 0
    end = 1 if args.test_restart else args.days
    if day0>=end:
        raise ValueError('checkpoint is already at target')
    print('TARGET',START+timedelta(days=end),end*72,'FIELDS',sorted(m.state),flush=True)
    with (out/'daily.jsonl').open('x') as log:
        for d in range(day0,end+1):
            if d>day0:
                try:
                    run.advance(72)
                except FloatingPointError:
                    if m.step>0:
                        save(out/'last_finite.npz',m,tag,stats)
                    raise
            if m.time!=START+timedelta(days=d) or m.step!=d*72:
                raise RuntimeError('clock mismatch')
            row = record(m,run,t0)
            if d > day0:
                if m.time.month == 1 and m.time.day == 2:
                    stats.clear()
                row.update(surface_stats(m, stats))
            print(json.dumps(row,allow_nan=False),file=log,flush=True)
            if (row["wet_count"] != (4182034 if cfg.wet_boundaries else 4183501)
                    or row["u_dry"] or row["closed_max"] or (cfg.wet_boundaries and row["ubar_dry"])):
                raise RuntimeError(f"mask invariant failed {row}")
            if d<=3 or d%10==0 or d in CHECKS:
                print('DAY',d,m.step,m.time.isoformat(),'Umax',row['umax'],'coastal',row['umax_coast'],
                      'SSHmax',row['hmax'],'elapsed_s',round(row['elapsed_s'],1),flush=True)
            if row['hmin_total']<=0. or row['umax']>20. or row['hmax']>20.:
                snapshot(m,out)
                raise RuntimeError('unphysical excursion at daily check')
            if d==day0 or args.pilot:
                continue
            if d==1 or d%30==0 or d==end:
                save(out/f'restart_{(d//30)%2}.npz',m,tag,stats)
            if d in CHECKS or d == end:
                snapshot(m,out)
    if args.test_restart:
        # Compare the first two hours past midnight with and without disk restore.
        run.advance(6)
        expected = {k:np.asarray(x) for k,x in m.state.items()}
        restore(out/'restart_0.npz',m,tag,stats)
        run.advance(6)
        for k,x in m.state.items():
            if np.asarray(x).tobytes() != expected[k].tobytes():
                raise RuntimeError('continuation differs in '+k)
        print('RESTART BITWISE OK',len(m.state),'fields',m.step,flush=True)
    print('FINISHED',m.time.isoformat(),m.step,flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--namelist', type=Path, required=True)
    p.add_argument('--days', type=int, default=N)
    p.add_argument('--pilot', action='store_true', help='write daily metrics only')
    p.add_argument('--out',type=Path,required=True)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--resume',type=Path)
    mode.add_argument('--test-restart',action='store_true')
    run_case(p.parse_args())
