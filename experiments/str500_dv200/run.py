"""One distributed STR-500 segment, with one Slurm rank per device."""
import argparse
from datetime import datetime, timedelta
import hashlib
import json
import os
from pathlib import Path
import time

import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P
from jax.experimental.shard_map import shard_map
from jax.experimental import multihost_utils as mh
import numpy as np

from licom import distributed
from licom.historical_ts import daily_forcing
from licom.kernel import GPU_Mesh
from licom.momentum.historical import initial_faces
from licom.ocean_step import midnight
from licom.ocean_perf import _time_loop
from experiments.c1536.bridge import install_transport
from experiments.c1536.shards import load_group
from experiments.c1536.diagnostics import diagnose, guard, LIMITS
from .settings import (N, DTB, DTC, PARAMS, START, STOP, SWITCH, END, STEPS,
                       CHECKPOINT_DAYS, GM, FORCING, config, plan, source_digest)
from .dynamics import bind_model
from .checkpoint import publish, save, restore, block, check_restart
from .kuro import Region, BOUNDS


def specs(*fields):
    return jax.tree.map(lambda x: x.sharding.spec, fields)


def host(x):
    return float(x.addressable_data(0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="new directory for this segment")
    parser.add_argument("--days", type=int, help="additional days, limited by wall clock and calendar")
    parser.add_argument("--reserve", type=int, default=300, help="seconds for restart and shutdown")
    parser.add_argument("--checkpoint", type=int, default=CHECKPOINT_DAYS, help="days between saves")
    parser.add_argument("--resume", type=Path, help="previous run directory or one restart slot")
    args = parser.parse_args()
    if (args.days is not None and args.days < 1) or args.checkpoint < 1 or args.reserve < 1:
        parser.error("days, checkpoint and reserve must be positive")
    if not __debug__ or not jax.config.x64_enabled:
        parser.error("Use FP64 and Python assertions")
    cfg = config(os.environ, os.environ.get("LICOM_HALO_BACKEND", "jax"))
    data = (args.init / "init.json").read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    manifest = json.loads(data)
    expected = dict(n=N, dtb=DTB, dtc=DTC, time=START.isoformat(), source=source_digest(),
                    physics=PARAMS, gm=GM, hot=False, forcing=FORCING)
    if any(manifest.get(k) != v for k, v in expected.items()):
        raise ValueError("Initialization source, clock or physics mismatch")
    if {"open_x", "open_y"} & manifest["fields"]["topo"].keys():
        raise ValueError("Expected historical coast")
    native = None
    started = distributed.initialize(cfg)
    try:
        if not started or jax.process_count() != cfg.process or jax.local_device_count() != 1:
            raise RuntimeError("Run one distributed process per device")
        GPU_Mesh.configure(cfg)
        if cfg.halo_backend == "nccl":
            native = install_transport()
        execute(args, cfg, manifest, digest, native)
    finally:
        if native is not None:
            jax.effects_barrier()
            native.close()
        if started:
            jax.distributed.shutdown()


def execute(args, cfg, manifest, digest, native):
    rank = jax.process_index()
    mesh = GPU_Mesh.mesh
    output = args.output
    end = int(os.environ["SLURM_JOB_END_TIME"])
    job = os.environ["SLURM_JOB_ID"]

    def log(*msg):
        if rank == 0:
            print(*msg, flush=True)

    model = bind_model(cfg.px)
    if rank == 0:
        output.mkdir(parents=True)
        (output / "kuro").mkdir()
    mh.sync_global_devices("created")
    state, forcing, topo, vertical, grid, monthly = (
        load_group(args.init, manifest, mesh, group)
        for group in ("state", "forcing", "topo", "vertical", "grid", "monthly"))
    jax.block_until_ready((state, forcing, topo, vertical, grid, monthly))
    m = N // cfg.px + 6
    assert state["u"].addressable_data(0).shape == (6 // cfg.pdev, 30, m, m)
    zero = state["isb"]
    step, now, parent = 0, START, None
    ident = dict(mesh=[cfg.pdev, cfg.px, cfg.py], gm=GM, grid=N, dtb=DTB, dtc=DTC,
                 source=manifest["source"], forcing=FORCING, target=STOP.isoformat(),
                 experiment="C768-STR500-DV200-cold",
                 variant=f"archive-rk3-dv200-legacy-coast-{cfg.pdev}x{cfg.px}x{cfg.py}")
    if args.resume:
        state, parent = restore(args.resume, state, digest, DTC, PARAMS)
        if any(parent.get(k) != v for k, v in ident.items()):
            raise ValueError("Restart metadata does not match this experiment and device layout")
        step = parent["step"]
        now = datetime.fromisoformat(parent["time"])
        assert now == START + timedelta(seconds=step * DTC)
    first_day, planned = plan(step, args.days)
    state["adv_on"] = zero if first_day in (0, SWITCH) else jnp.ones_like(zero)
    if first_day == SWITCH:
        # The historical experiment reinitialized the fast tendency and
        # reconstructed tracer faces at this boundary, with unchanged viscosity.
        rebuild = jax.jit(shard_map(initial_faces, mesh=mesh,
                          in_specs=specs(state, topo, vertical, grid),
                          out_specs=specs(state["utf"], state["vtf"]), check_rep=False))
        state["utf"], state["vtf"] = rebuild(state, topo, vertical, grid)
    region = Region(output/"kuro",rank,block(state),N,grid,topo)
    sizes = np.asarray(mh.process_allgather(np.array(
        [region.size, int(region.wet.sum()) if region.size else 0], np.int32)))
    if sizes.shape != (cfg.process, 2) or not sizes[:,1].sum():
        raise ValueError(f"Missing surface cells within Kuroshio bounds {BOUNDS}: {sizes}")
    summary = dict(job=job,init_sha256=digest,
                   **ident, physics=PARAMS, nodes=cfg.node,gpus=cfg.process,backend=cfg.halo_backend,
                   fp64=True,jax=jax.__version__,total_days=END,planned_days=planned,
                   device=jax.local_devices()[0].device_kind,source_dir=str(args.init),
                   kuro_bounds=BOUNDS,kuro_interval=None,kuro_snapshots="month-end and checkpoint",
                   kuro_mean="daily endpoints, calendar month parts",
                   kuro_cells_by_rank=sizes[:,0].tolist(),kuro_wet_cells=int(sizes[:,1].sum()),
                   start=now.isoformat(),start_step=step,requested_days=args.days,parent=parent,
                   wall_end=end,reserve=args.reserve,checkpoint_days=args.checkpoint,limits=LIMITS,status="loaded")
    def record(**changes):
        if not rank:
            summary.update(changes)
            publish(output / "status.json",summary)
    record()
    log("LOADED",summary)
    local = _time_loop(model)
    def compute(old, weather, coast, z, metrics, count):
        updated, bad = local(old,weather,coast,z,metrics,count)
        bad = jax.lax.pmin(jnp.where(bad>0,bad,count+1),("tile","x","y"))
        return updated,jnp.where(bad>count,0,bad)
    fields = (state,forcing,topo,vertical,grid)
    sp = specs(*fields)
    run = jax.jit(shard_map(compute,mesh=mesh,in_specs=(*sp,P()),out_specs=(sp[0],P()),check_rep=False))
    adapt = jax.jit(shard_map(daily_forcing,mesh=mesh,
                              in_specs=(*specs(monthly,topo["vit"]),P(),P()),
                              out_specs=sp[1],check_rep=False))
    diagnostic = jax.jit(shard_map(diagnose,mesh=mesh,
                           in_specs=specs(state,topo,grid,vertical["dzp"]),out_specs=P(),check_rep=False))
    begin = time.perf_counter()
    compiled = run.lower(*fields,np.int32(1)).compile()
    mem = compiled.memory_analysis()
    del fields
    compile_s = time.perf_counter()-begin
    log("COMPILED",compile_s,mem)
    record(compile_s=compile_s,status="running")
    def report(duration, count, *, publish_status=True):
        values = diagnostic(state,topo,grid,vertical["dzp"])
        jax.block_until_ready(values)
        row = dict(step=step,time=now.isoformat(),sim_days=step*DTC/86400.,batch_s=duration,
                   batch_steps=count, **{k:host(v) for k,v in values.items()})
        reasons = guard(row)
        row = {k:v if isinstance(v,str) or np.isfinite(v) else None for k,v in row.items()}
        row.update(status="stopped" if reasons else "ok", violations=reasons)
        if not rank:
            with (output / "diagnostics.jsonl").open("a") as stream:
                stream.write(json.dumps(row,allow_nan=False)+"\n")
        log("DIAG",row)
        if reasons:
            record(step=step,time=now.isoformat(),latest=row,status="guard_stop",
                   stop_reason=reasons,first_bad_report_step=step)
            mh.sync_global_devices("guard-stop")
            raise FloatingPointError(f"Stopped at {now.isoformat()}: {reasons}")
        if publish_status:
            record(step=step,time=now.isoformat(),latest=row)
        return row
    latest = report(0.,0)
    if parent:
        check_restart(parent,latest)
        record(restart_checked=True)
    seq = days = 0
    last_saved = step
    day_steps = STEPS
    # Rank zero alone decides whether there is time for another entire day.
    # A slow filesystem or a slow rank must never cause different loop counts.
    estimate = (6/cfg.pdev)*180.*(150./DTC)*(N/cfg.px/512.)**2
    checkpoint_time = 0.
    beginning = time.perf_counter()
    def checkpoint():
        nonlocal seq, last_saved, checkpoint_time
        seq += 1
        before = time.perf_counter()
        region.snapshot()
        region.flush()
        save(output,state,dict(step=step,time=now.isoformat(),init_sha256=digest,
                               job=job,physics=PARAMS,diagnostic=latest,**ident),seq)
        last_saved = step
        checkpoint_time = time.perf_counter()-before
        record(saved_step=step,checkpoint_s=checkpoint_time)
        log("RESTART",step,now.isoformat(),checkpoint_time)
    while days < planned:
        remaining = end-time.time()
        enough = remaining > max(args.reserve,checkpoint_time*2+45.) + estimate
        enough = bool(mh.broadcast_one_to_all(np.array(int(enough),dtype=np.int32)))
        if not enough:
            log("WALL_LIMIT",remaining,"estimated day",estimate)
            break
        t0 = time.perf_counter()
        assert now.hour == now.minute == now.second == 0
        # Apply the archived daily interpolation from the very first day.
        stamp = now + timedelta(hours=2)
        forcing = adapt(monthly,topo["vit"],np.int32(stamp.month),np.int32(stamp.day))
        # Recheck at 02:00 on the first three days of every new segment.
        batches = (7200//DTC,day_steps-7200//DTC) if days < 3 else (day_steps,)
        for batch in batches:
            before = time.perf_counter()
            state, bad = compiled(state,forcing,topo,vertical,grid,np.int32(batch))
            jax.block_until_ready((state,bad))
            if int(host(bad)):
                first = step+int(host(bad))
                record(status="nonfinite",stop_reason="nonfinite interval",
                       first_bad_step=first,first_bad_time=(START+timedelta(seconds=first*DTC)).isoformat())
                mh.sync_global_devices("nonfinite-stop")
                raise FloatingPointError(f"First nonfinite ocean field on step {first}")
            step += batch
            now += timedelta(seconds=batch*DTC)
            if step % day_steps == 0:
                state = midnight(state,zero)
            latest = report(time.perf_counter()-before,batch,publish_status=step % day_steps != 0)
        days += 1
        region.append(state,now,step,first_day+days)
        elapsed = time.perf_counter()-t0
        estimate = max(1.35*elapsed,estimate*.9)
        # Publish the midnight diagnostic and timing together.
        record(step=step,time=now.isoformat(),latest=latest,
               days=days,day_s=elapsed,sypd=days*86400./(365.*(time.perf_counter()-beginning)))
        log("DAY",days,"seconds",elapsed,"remaining",end-time.time())
        if days % args.checkpoint == 0:
            checkpoint()
    if not days:
        raise RuntimeError("Insufficient wall time even for one day")
    if last_saved != step:
        checkpoint()
    if native is not None:
        jax.effects_barrier()
        counts = native.nccl_calls()
        assert counts["halo"]>0
        if cfg.px>1:
            assert min(counts["inner_x"],counts["inner_y"])>0
        log("NCCL groups",counts)
        record(nccl_calls=counts)
    mh.sync_global_devices("completed")
    assert now <= STOP and step == (first_day+days)*day_steps
    day = first_day + days
    assert day <= (SWITCH if first_day < SWITCH else END)
    reason = ("target" if day == END else "archive_restart" if day == SWITCH else
              "segment" if days == planned else "wall_time")
    record(status="complete",stop_reason=reason)
    log("COMPLETE",output,step,now.isoformat())


if __name__ == "__main__":
    main()
