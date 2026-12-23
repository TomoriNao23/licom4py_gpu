"""Trace the complete ocean day on abstract C768 fields without any input data."""
import jax
from jax.sharding import PartitionSpec as P, NamedSharding
from jax.experimental.shard_map import shard_map
import numpy as np

from experiments.c1536.bridge import split_viscosity
from experiments.c1536.diagnostics import diagnose
from licom.historical_ts import daily_forcing
from licom.kernel import GPU_Mesh
from licom.momentum.historical import initial_faces
from licom.ocean_perf import _time_loop
from licom.operators.viscosity import momentum_viscosity
from .checkpoint import KEYS
from .dynamics import bind_model
from .settings import N, STEPS, config


def abstract_inputs(q):
    """The array schema after overlapping the six halo cells at each cut."""
    n = N + 6*q
    surface, volume = (6, n, n), (6, 30, n, n)
    args, specs = {}, {}

    def add(group, fields, shape, dtype=np.float64):
        if group == "vertical" or len(shape) < 3:
            spec = P()
        elif "_corner_" in fields:
            spec = P("tile")
        else:
            offset = 1 if group == "grid" else len(shape)-2
            spec = P("tile", *([None]*(offset-1)), "y", "x")
        for key in fields.split():
            args.setdefault(group, {})[key] = jax.ShapeDtypeStruct(shape, dtype)
            specs.setdefault(group, {})[key] = spec

    add("state", "h0 h0bf h0f h0p ub ubp vb vbp prev_advx prev_advy", surface)
    add("state", "isb isc ist adv_on", (), np.int32)
    add("state", "s sb t tb u up utf v vp vtf", volume)
    add("forcing", "nswv psa seaice sss sst su sv swv ustar", surface)
    add("topo", "boundary_x boundary_y", volume, np.int32)
    add("topo", "dzph dzph_x dzph_y hbx hby ohbt ohbt_x ohbt_y", surface)
    add("topo", "kmt", surface, np.int32)
    add("topo", "mask vit", volume)
    add("vertical", "zkp", (31,))
    add("vertical", "to so po dzp zkt odzp odzt", (30,))
    add("vertical", "c", (30, 9))
    add("grid", "a_pt b_pt k2e_coef", (*surface, 2))
    add("grid", "a_dx a_dy b_dx b_dy c_dx c_dy d_dx d_dy a_da rdx rdy rda a_f "
                "a_sina a_cosa c_sina c_cosa d_sina d_cosa rdc rdd", surface)
    add("grid", "a_gco a_gct a_l2c a_c2l", (*surface, 2, 2))
    add("grid", "k2e_loc_corner_x k2e_loc_corner_y", (6, 6, 6, 4), np.int32)
    add("grid", "k2e_coef_corner_x k2e_coef_corner_y", (6, 6, 6, 4))
    add("grid", "k2e_loc_i k2e_loc_j", surface, np.int32)
    add("monthly", "nswv seaice sss sst su sv swv", (6, 12, n, n))
    return args, specs


def main():
    ranks = jax.device_count()
    if not __debug__ or jax.default_backend() != 'cpu' or not jax.config.x64_enabled:
        raise RuntimeError("Enable CPU FP64, Python assertions and 3 or 24 logical devices")
    cfg = config(dict(SLURM_NNODES=1 if ranks == 3 else 6, SLURM_NTASKS=ranks), "jax")
    GPU_Mesh.configure(cfg)
    mesh = GPU_Mesh.mesh
    fields, sp = abstract_inputs(cfg.px)
    state = fields['state']
    for k in KEYS:
        shard = NamedSharding(mesh, sp["state"][k])
        shape = state[k].shape
        m = N // cfg.px + 6
        assert shard.shard_shape(shape) == (6 // cfg.pdev, *shape[1:-2], m, m)
        indices = shard.devices_indices_map(shape)
        for rank, device in enumerate(mesh.devices.flat):
            pos = tuple(indices[device][a].start or 0 for a in (0,-2,-1))
            expected = (2*rank,0,0) if ranks == 3 else (rank//4, m*(rank%2), m*((rank//2)%2))
            assert pos == expected, (rank, pos, expected)

    model = bind_model(cfg.px)
    vis = model._bt.keywords["viscosity"]
    assert vis.func is (split_viscosity if ranks == 24 else momentum_viscosity)
    assert vis.keywords == dict(dtc=100., div_r=0.005, vort_r=0.005)
    assert all(stage.keywords["viscosity"] is vis and stage.keywords["am_hor"] == 0.
               for stage in (model._bt, model._rc, model._bc))
    assert not model._ts.keywords["gm"] and model.nbb == 20
    adapt = shard_map(daily_forcing, mesh=mesh, in_specs=(sp["monthly"], sp["topo"]["vit"], P(), P()),
                      out_specs=sp["forcing"], check_rep=False)
    assert jax.eval_shape(adapt, fields["monthly"], fields["topo"]["vit"],
                          np.int32(12), np.int32(7)) == fields["forcing"]
    edges = tuple(sp["state"][k] for k in ("utf","vtf"))
    keys = ("state", "topo", "vertical", "grid")
    rebuild = shard_map(initial_faces, mesh=mesh, in_specs=tuple(sp[k] for k in keys),
                        out_specs=edges, check_rep=False)
    assert jax.eval_shape(rebuild, *(fields[k] for k in keys)) == (state["utf"], state["vtf"])
    diag = shard_map(diagnose, mesh=mesh, check_rep=False, out_specs=P(),
                     in_specs=(sp["state"], sp["topo"], sp["grid"], P()))
    values = jax.eval_shape(diag, state, fields["topo"], fields["grid"], fields["vertical"]["dzp"])
    assert all(x.shape == () for x in values.values())
    keys = ("state", "forcing", "topo", "vertical", "grid")
    step = shard_map(_time_loop(model), mesh=mesh, in_specs=(*(sp[k] for k in keys), P()),
                     out_specs=(sp["state"], P()), check_rep=False)
    result, bad = jax.eval_shape(step, *(fields[k] for k in keys), np.int32(STEPS))
    assert result == state and bad.shape == ()
    print(f"{ranks} devices: restart positions, forcing, face rebuild, {len(values)} diagnostics "
          "and all ocean stages traced")


if __name__ == "__main__":
    main()
