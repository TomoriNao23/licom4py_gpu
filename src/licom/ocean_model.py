"""Six-face offline LICOM4 C192, C384 and C768 integrations.

Updated: 2026-12-15. The persistent fields, clock, physics order and snapshot writer are shared
by the reference and accelerated paths.
"""
from datetime import datetime, timedelta
from functools import partial
import os
from pathlib import Path

import jax
import numpy as np

from licom.initial.ocean import daily_forcing
from licom.ocean_step import advance_interval, advance_steps, midnight
from licom.mymodule.ocean_snapshot import write_ocean_snapshot
from licom.initial.ocean_driver import (
    adjust, density_step, mapped, mixing_step, prepare_ocean, tracer_step,
)
from licom.initial.ocean_files import OceanFiles
from licom.readnamelist.namelist_data import physics_keys
from licom.readnamelist.validators import DEFAULT_VISC_R, validate_physics, viscosity_rates
from licom.operators.viscosity import bind_viscosity
from licom.momentum.readyc import readyc
from licom.momentum.bclinic import baroclinic, barotropic


def ocean_defaults(resolution, hot):
    """Defaults for direct callers and --root. A namelist supplies its own values."""
    if resolution not in (192, 384, 768):
        raise ValueError('supported horizontal face sizes are 192, 384 and 768')
    return dict(baroclinic_dt=1200 * 192 // resolution,
                barotropic_dt=60 * 192 // resolution,
                am_hor=15000. if resolution == 768 else 60000.,
                isopyc_gm=bool(hot or resolution != 192))


def ocean_options(cfg):
    """Translate the project's validated Namelist to the numerical driver."""
    if cfg.case != 'ocean':
        raise ValueError('select [run_params] case = ocean')
    if os.getenv('LICOM_HALO_BACKEND', cfg.halo_backend) != cfg.halo_backend:
        raise ValueError('LICOM_HALO_BACKEND disagrees with [gpu_mesh] halo_backend')
    n = cfg.nx
    start = cfg._start_datetime

    def path(value, directory):
        expanded = os.path.expandvars(value)
        if '$' in expanded:
            raise ValueError(f'unresolved environment variable in {value}')
        return (directory / Path(expanded).expanduser()).resolve()

    root = path(cfg.root, cfg._source_dir)
    defaults = OceanFiles.for_resolution(n, root / 'inputdata')

    def tile(key, default=None):
        value = getattr(cfg, key) or default or getattr(defaults, key)
        value = str(value).replace('{date}', start.strftime('%Y%m%d'))
        if value.count('{tile}') != 1:
            raise ValueError(f'{key} requires one {{tile}} placeholder')
        value.format(tile=1)
        return str(path(value, root))

    files = OceanFiles(path(cfg.vertical, root) if cfg.vertical else defaults.vertical,
                       tile('grid'), tile('kmt'), tile('forcing'), '' if cfg.hot else tile('ts'))
    metrics = path(cfg.metrics or f'duogrid_ocean_full_C{n}.npz', root)
    restart = tile('restart', 'ng3/INPUT/{date}.000000.licom_res.tile{tile}.nc') if cfg.hot else None
    return dict(root=root, resolution=n, start_time=start, grid_path=metrics, files=files,
                restart_path=restart, hot=cfg.hot, gm=cfg.isopyc_gm, devices=cfg.pdev,
                halo_backend=cfg.halo_backend, dtc=cfg.baroclinic_dt, dtb=cfg.barotropic_dt,
                **cfg.ocean_physics)


def run_ocean(cfg, *, dry_run=False):
    """Common main.py and comparison-script entry point."""
    options = ocean_options(cfg)
    steps = cfg._total_baroclinic_steps
    output = cfg.snapshot_path
    mode = cfg.ocean_mode
    print(f'{steps} steps to {cfg._end_datetime.isoformat()}, {mode}, output={output}')
    for k, v in options.items():
        if k == 'files':
            for name, value in vars(v).items():
                if value:
                    print(name, value)
        elif v is not None:
            print(k, v)
    if dry_run:
        return
    if output:
        if output.exists():
            raise FileExistsError(output)
        output.parent.mkdir(exist_ok=True, parents=True)
    model = OceanModel(**options)
    advance = None
    if mode != 'reference':
        from licom.ocean_perf import OceanStepper
        advance = OceanStepper(model, mode=mode).advance
    interval = cfg.report_every or model.outer
    while model.step < steps:
        count = min(steps - model.step, interval - model.step % interval)
        if not model.step and not cfg.report_every:
            count = 1
        if advance is not None:
            advance(count)
        else:
            for _ in range(count):
                model.advance()
        h = np.asarray(model.state['h0'][:, 3:-3, 3:-3])
        print(model.step, model.time.isoformat(), 'h0 range', h.min(), h.max(), flush=True)
    if model.time != cfg._end_datetime:
        raise RuntimeError('Model date and Namelist disagree')
    if output:
        model.write_snapshot(output)
    return model


class OceanModel:
    """Offline ocean with selectable RK3 historical external mode with IDTC=IDTS and a 7200 s outer step.

    The known, finite login01 reference uses AM_HOR=60000 and a 3 m/s
    baroclinic LMARS speed. The newer DKRZ formula is available separately
    in the operator tests and must not silently reuse this viscosity.
    """
    dt = timedelta(seconds=1200)
    outer = 6

    def __init__(self, root, *, hot=False, gm=None, grid_path=None, devices=1,
                 resolution=192, dtc=None, dtb=None, am_hor=None, restoring_days=10.,
                 restart_path=None, files=None, start_time=datetime(2115, 1, 1),
                 lmars2_speed=3., iso_ldd97=True, iso_bf=True, ahisop=1000.,
                 gm_bf_scale=2000., gm_constant=500., halo_backend='jax', wet_boundaries=False,
                 full_rollback=False,
                 use_div_visc=0, use_vort_visc=0, div_visc_r=DEFAULT_VISC_R, vort_visc_r=DEFAULT_VISC_R):
        defaults = ocean_defaults(resolution, hot)
        self.resolution = resolution
        dtc = defaults['baroclinic_dt'] if dtc is None else dtc
        dtb = defaults['barotropic_dt'] if dtb is None else dtb
        am_hor = defaults['am_hor'] if am_hor is None else am_hor
        if not (dtc > 0 and dtb > 0 and dtc % dtb == 0 and 7200 % dtc == 0
                and int(dtc) == dtc and int(dtb) == dtb):
            raise ValueError('require whole seconds, IDTB dividing IDTC, and IDTC dividing 7200 s')
        self.gm = defaults['isopyc_gm'] if gm is None else gm
        rates = viscosity_rates(use_div_visc, use_vort_visc, div_visc_r, vort_visc_r)
        parameters = dict(wet_boundaries=wet_boundaries, full_rollback=full_rollback, am_hor=am_hor,
                          use_div_visc=use_div_visc, use_vort_visc=use_vort_visc,
                          div_visc_r=div_visc_r, vort_visc_r=vort_visc_r,
                          restoring_days=restoring_days, lmars2_speed=lmars2_speed,
                          iso_ldd97=iso_ldd97, iso_bf=iso_bf, ahisop=ahisop,
                          gm_bf_scale=gm_bf_scale, gm_constant=gm_constant)
        self.physics = {key: parameters[key] for key in physics_keys(self.gm, iso_bf)}
        validate_physics(self.physics)
        if start_time.time() != datetime.min.time():
            raise ValueError('start_time must be at midnight')
        self.dtc, self.dtb = int(dtc), int(dtb)
        self.am_hor, self.restoring_days = float(am_hor), float(restoring_days)
        self.dt = timedelta(seconds=self.dtc)
        self.outer = 7200 // self.dtc
        self.nbb = self.dtc // self.dtb
        if hot and resolution != 192 and restart_path is None:
            raise ValueError(f'provide the six-face restart pattern for a C{resolution} hot start')
        if not hot and restart_path is not None:
            raise ValueError('restart_path requires hot=True')
        root = Path(root)
        if grid_path is None:
            grid_path = root / f'duogrid_ocean_full_C{resolution}.npz'
        with np.load(grid_path) as f:
            self.grid = dict(f)
        if self.grid['a_pt'].shape != (6, resolution+6, resolution+6, 2):
            raise ValueError('grid dimensions disagree with the requested face size')
        viscosity = bind_viscosity(self.dtc, rates)
        if viscosity is not None:
            from licom.duogrid.viscosity_metrics import viscosity_metrics
            self.grid.update(viscosity_metrics(self.grid))
        self.time = self.start_time = start_time
        self.step = 0
        self.hot = hot
        if files is None:
            files = OceanFiles.for_resolution(resolution, root / 'inputdata')
        default = root / ('ng3/INPUT/' + start_time.strftime('%Y%m%d') + '.000000.licom_res.tile{tile}.nc')
        restart = str(restart_path or default) if hot else None
        self.files, self.restart_path, self.grid_path = files, restart, grid_path
        mesh, self.vertical, self.topo, self.monthly, self.forcing, self.state = prepare_ocean(
            files, self.grid, restart, month=start_time.month, day=start_time.day, devices=devices,
            halo_backend=halo_backend, diagnostics=False, wet_boundaries=wet_boundaries,
            wet_corners=full_rollback)
        if self.topo['vit'].shape != (6, 30, resolution+6, resolution+6):
            raise ValueError('expected six square faces, three halo cells and 30 levels')
        self._daily = mapped(daily_forcing, mesh)
        if full_rollback:
            from licom import historical_ts
            from licom.momentum.historical import initial_faces
            self._daily = mapped(historical_ts.daily_forcing, mesh)
            self.forcing = self._daily(self.monthly, self.topo['vit'], start_time.month, start_time.day)
            if hot:
                self.state['utf'], self.state['vtf'] = mapped(initial_faces, mesh)(
                    self.state, self.topo, self.vertical, self.grid)
            # These additional history fields are also part of a segmented restart.
            self.state.update(prev_advx=jax.numpy.zeros_like(self.state['ub']),
                              prev_advy=jax.numpy.zeros_like(self.state['vb']),
                              adv_on=jax.numpy.zeros_like(self.state['isb']))
        self.bind_stages(viscosity, mesh=mesh)

    def bind_stages(self, viscosity, *, mesh=None):
        """Share the identical kernels between the driver and a fused shard_map."""
        p = self.physics
        mode = p['full_rollback']
        if mode:
            from licom import historical_ts
            from licom.momentum import historical
            fast, mix, tracer = historical.barotropic, historical_ts.historical_mixing, historical_ts.tracer_step
        else:
            fast, mix, tracer = barotropic, mixing_step, tracer_step

        def bind(fn):
            return fn if mesh is None else mapped(fn, mesh)

        self._rt = bind(density_step)
        self._mix = bind(mix)
        common = dict(dtc=float(self.dtc), am_hor=self.am_hor, hmix='login01', viscosity=viscosity)
        self._rc = bind(partial(readyc, historical=mode, **common))
        self._bt = bind(partial(fast, dtb=float(self.dtb), nbb=self.nbb, **common))
        self._bc = bind(partial(baroclinic, nbb=self.nbb, lmars2_speed=p['lmars2_speed'],
                                historical=mode, **common))
        iso = {k: p[k] for k in ('iso_ldd97', 'iso_bf', 'ahisop', 'gm_bf_scale', 'gm_constant')
               if k in p}
        self._ts = bind(partial(tracer, gm=self.gm, dts=float(self.dtc), **iso,
                                gamma=1. / (self.restoring_days * 86400.)))
        self._adjust = bind(partial(adjust, wet_corners=True) if mode else adjust)
        def finite(*xs):
            return jax.numpy.all(jax.numpy.stack([jax.numpy.all(jax.numpy.isfinite(x)) for x in xs]))
        self._finite = finite if mesh is None else jax.jit(finite)

    def _checked_interval(self, state, forcing, count):
        """Reference policy: synchronize the seven-field finite check every step."""
        assert count == 1
        new, ok = advance_interval(self, state, forcing, self.topo, self.vertical, self.grid)
        if not bool(ok):
            raise FloatingPointError(f'nonfinite ocean state at interval {self.step + 1}')
        return new

    def advance(self):
        """Advance one coupled interval with the same day boundary as OceanStepper."""
        return advance_steps(self, 1, self._checked_interval)

    def write_snapshot(self, output):
        """Write a diagnostic snapshot. Full restart history is separate."""
        write_ocean_snapshot(self, output)
