"""Distributed 54-GPU C1536 ocean. Day boundaries follow licom.ocean_step."""
import argparse
from datetime import datetime, timedelta
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace
import jax
import numpy as np
from licom import distributed

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("init", type=Path)
parser.add_argument("--case", choices=("new","control"), default="new")
parser.add_argument("--days", type=int, help="additional days, default until the Slurm limit")
parser.add_argument("--reserve", type=int, default=240, help="seconds for the final restart and shutdown")
parser.add_argument("--checkpoint", type=int, default=15, help="days between rotating restarts")
parser.add_argument("--div-r", type=Fraction)
parser.add_argument("--vort-r", type=Fraction)
parser.add_argument("--resume", type=Path, help="previous run directory or one restart slot")
parser.add_argument("--branch", action="store_true", help="permit changed viscosity on a restart")
args = parser.parse_args()
if (args.days is not None and args.days < 1) or args.checkpoint < 1 or args.reserve < 1:
    parser.error("days, checkpoint and reserve must be positive")
if args.case == "control" and (args.div_r is not None or args.vort_r is not None):
    parser.error("control uses am_hor=7500 only")
if args.branch and not args.resume:
    parser.error("--branch requires --resume")
transport = os.environ.get("LICOM_HALO_BACKEND", "nccl")
if transport not in ("nccl","jax"):
    parser.error("Expected nccl or jax")
cfg = SimpleNamespace(nx=1536,ny=1536,npz=30,halo=3,pdev=6,px=3,py=3,node=18,
                      process=54,halo_backend=transport)
job = os.environ["SLURM_JOB_ID"]
end = int(os.environ["SLURM_JOB_END_TIME"])
output = Path(f"run-{job}-{args.case}")
started = distributed.initialize(cfg)

import jax.numpy as jnp
from jax.sharding import PartitionSpec as P
from jax.experimental.shard_map import shard_map
from jax.experimental import multihost_utils as mh
from licom.kernel import GPU_Mesh, Communication
from licom.initial.ocean import daily_forcing
from licom.ocean_step import midnight
from licom.ocean_perf import _time_loop
from settings import N, DTB, DTC, PARAMS, START, CHOICE, FORCING, FILES, GRID
from settings import source_digest
from bridge import bind_model, install_transport
from shards import load_group
from checkpoint import publish, save, restore, KEYS
from diagnostics import diagnose, guard, LIMITS

rank = jax.process_index()
native = None
def log(*msg):
    if rank == 0:
        print(*msg, flush=True)

def specs(*fields):
    return jax.tree.map(lambda x:x.sharding.spec, fields)

def host(x):
    return float(x.addressable_data(0))

def execute():
    global native
    assert started and jax.process_count() == 54 and jax.local_device_count() == 1
    assert "A100" in jax.local_devices()[0].device_kind and jax.config.x64_enabled
    data = (args.init / "init.json").read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    manifest = json.loads(data)
    assert manifest["physics"] == PARAMS and manifest["gm"] and not manifest["hot"]
    assert manifest["n"] == cfg.nx == N and manifest["source"] == source_digest()
    assert (manifest["dtb"], manifest["dtc"], manifest["time"]) == (DTB,DTC,START.isoformat())
    assert manifest["forcing_kind"] == CHOICE and manifest["forcing"] == FORCING
    assert manifest["files"] == {k:str(v) for k,v in vars(FILES).items()} and manifest["grid"] == str(GRID)
    assert len(manifest["forcing_inputs"]) == 6
    assert {"open_x","open_y","mask","vit"} <= manifest["fields"]["topo"].keys()
    assert {"rdc","rdd","a_dx","a_dy","b_dx","b_dy","a_cosa"} <= manifest["fields"]["grid"].keys()
    params = dict(PARAMS)
    if args.case == "control":
        params.update(am_hor=7500., use_div_visc=0, use_vort_visc=0, div_visc_r=0., vort_visc_r=0.)
    else:
        if args.div_r is not None: params["div_visc_r"] = float(args.div_r)
        if args.vort_r is not None: params["vort_visc_r"] = float(args.vort_r)
    GPU_Mesh.configure(cfg)
    mesh = GPU_Mesh.mesh
    if transport == "nccl":
        native = install_transport()
        assert Communication._neighbors.halo.target == "licom_nccl_neighbors"
        log("NCCL", native.__file__, Communication._neighbors.lib._name)
    model = bind_model(params,DTC,DTB,cfg.px)
    viscosity = model._bt.keywords["viscosity"]
    for stage in (model._bt,model._rc,model._bc):
        assert stage.keywords["viscosity"] is viscosity
        assert stage.keywords["am_hor"] == params["am_hor"]
    if args.case == "control":
        assert viscosity is None and model.am_hor == 7500.
    else:
        assert model.am_hor == 0. and viscosity is not None
        assert viscosity.keywords == dict(dtc=float(DTC),div_r=params["div_visc_r"],vort_r=params["vort_visc_r"])
    if rank == 0:
        output.mkdir()
    mh.sync_global_devices("created")
    state, forcing, topo, vertical, grid, monthly = (
        load_group(args.init,manifest,mesh,g) for g in ("state","forcing","topo","vertical","grid","monthly"))
    jax.block_until_ready((state,forcing,topo,vertical,grid,monthly))
    assert state["u"].addressable_data(0).shape == (1,30,518,518)
    zero = state["isb"]
    step = 0
    now = START
    parent = None
    if args.resume:
        state, parent = restore(args.resume,state,digest,DTC,args.branch,params)
        step = parent["step"]
        now = datetime.fromisoformat(parent["time"])
        assert now == START + timedelta(seconds=step*DTC)
    summary = dict(job=job,case=args.case,init_sha256=digest,input_job=manifest["job"],
                   source=manifest["source"],grid=N,dtb=DTB,dtc=DTC,physics=params,gm=model.gm,
                   mesh=[6,3,3],nodes=18,gpus=54,backend=transport,fp64=True,jax=jax.__version__,
                   device=jax.local_devices()[0].device_kind,forcing=FORCING,source_dir=str(args.init),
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
    def report(duration, count):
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
        record(step=step,time=now.isoformat(),latest=row)
    report(0.,0)
    seq = days = 0
    last_saved = step
    day_steps = 86400//DTC
    # Rank zero alone decides whether there is time for another entire day.
    # A slow filesystem or a slow rank must never cause different loop counts.
    estimate = 180.
    checkpoint_time = 0.
    beginning = time.perf_counter()
    def checkpoint():
        nonlocal seq, last_saved, checkpoint_time
        seq += 1
        before = time.perf_counter()
        save(output,state,dict(step=step,time=now.isoformat(),init_sha256=digest,
                               job=job,physics=params,forcing=FORCING),seq)
        last_saved = step
        checkpoint_time = time.perf_counter()-before
        record(saved_step=step,checkpoint_s=checkpoint_time)
        log("RESTART",step,now.isoformat(),checkpoint_time)
    while args.days is None or days < args.days:
        remaining = end-time.time()
        enough = remaining > max(args.reserve,checkpoint_time*2+45.) + estimate
        enough = bool(mh.broadcast_one_to_all(np.array(int(enough),dtype=np.int32)))
        if not enough:
            log("WALL_LIMIT",remaining,"estimated day",estimate)
            break
        t0 = time.perf_counter()
        assert now.hour == now.minute == now.second == 0
        if step:
            stamp = now + timedelta(hours=2)
            forcing = adapt(monthly,topo["vit"],np.int32(stamp.month),np.int32(stamp.day))
        # Same comparison clock for the two viscosity cases. Then daily.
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
            report(time.perf_counter()-before,batch)
        days += 1
        elapsed = time.perf_counter()-t0
        estimate = max(1.35*elapsed,estimate*.9)
        record(days=days,day_s=elapsed,sypd=days*86400./(365.*(time.perf_counter()-beginning)))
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
        assert min(counts[k] for k in ("halo","inner_x","inner_y")) > 0
        log("NCCL groups",counts)
        record(nccl_calls=counts)
    mh.sync_global_devices("completed")
    record(status="complete",stop_reason="target" if days == args.days else "wall_time")
    log("COMPLETE",output,step,now.isoformat())

try:
    execute()
finally:
    if native is not None:
        jax.effects_barrier()
        native.close()
    if started:
        jax.distributed.shutdown()
