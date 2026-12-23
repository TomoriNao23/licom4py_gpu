"""Shared cold start, split-face layout and archive calendar."""
from datetime import datetime
import hashlib
from pathlib import Path
from types import SimpleNamespace

N = 768
START = datetime(2000, 1, 1)
STOP = datetime(2007, 1, 1)
SWITCH = (datetime(2002, 1, 1) - START).days
END = (STOP - START).days
DTB, DTC = 5, 100
STEPS = 86400 // DTC
CHECKPOINT_DAYS = 30
GM = False
FORCING = "Stretched C768 monthly climatology (146E 35N, factor 0.3)"
PARAMS = dict(full_rollback=True, wet_boundaries=False, am_hor=0.,
              use_div_visc=1, use_vort_visc=1, div_visc_r=1/200, vort_visc_r=1/200,
              restoring_days=10., lmars2_speed=3.)


def config(env, transport):
    ranks = int(env.get("SLURM_STEP_NUM_TASKS") or env["SLURM_NTASKS"])
    nodes = int(env.get("SLURM_STEP_NUM_NODES") or env["SLURM_NNODES"])
    if (ranks, nodes) not in ((3, 1), (24, 6)):
        raise ValueError(f"Expected 3 tasks on one node or 24 on six nodes, got {ranks} on {nodes}")
    if transport not in ("jax", "nccl"):
        raise ValueError("Expected jax or nccl")
    pdev, q = (3, 1) if ranks == 3 else (6, 2)
    return SimpleNamespace(nx=N, ny=N, npz=30, halo=3, pdev=pdev, px=q, py=q,
                           node=nodes, process=ranks, halo_backend=transport)


def plan(step, days):
    """Stop at the historical restart even when both coefficient sets are equal."""
    start, extra = divmod(step, STEPS)
    if extra or not 0 <= start < END or (days is not None and days <= 0):
        raise ValueError(f"Invalid start step or segment duration: {step}, {days}")
    limit = SWITCH if start < SWITCH else END
    return start, min(limit - start, days if days is not None else END)


def source_digest():
    """Fingerprint the model and numerical driver, independent of the installation path."""
    import licom
    model = Path(licom.__file__).resolve().parent
    exp = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for base, paths in (
        (model, sorted(model.rglob("*.py"))),
        (exp, [exp / name for name in ("settings.py", "prepare.py", "run.py", "checkpoint.py",
                                       "dynamics.py", "kuro.py")]),
        (exp.parent, [exp.parent / "c1536" / name
                      for name in ("bridge.py", "shards.py", "diagnostics.py")]),
    ):
        for path in paths:
            digest.update(str(path.relative_to(base)).encode() + b'\0')
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()
