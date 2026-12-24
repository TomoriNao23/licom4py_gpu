"""Six-face FP64 reference path with optional whole-face sharding.

2026-12-15: Select the integration state inside the mapped initializer.
"""
from functools import partial

import jax
import numpy as np
from jax.sharding import Mesh, PartitionSpec as P
from jax.experimental.shard_map import shard_map

from licom.kernel import Communication
from licom.initial.ocean import daily_forcing, exchanges, initialize, ocean_topography, prepare_forcing
from licom.initial.ocean_files import read_inputs
from licom.momentum.readyt import readyt


def pick(group, fields):
    return {key: group[key] for key in fields.split()}


def density_step(state, forcing, topo, vertical, grid):
    return readyt(**pick(state, 't s tb sb h0 h0f utf vtf'),
                  **pick(forcing, 'psa swv nswv'),
                  **pick(vertical, 'to so po c odzt dzp zkt'),
                  **pick(topo, 'vit ohbt hbx hby boundary_x boundary_y'),
                  **pick(grid, 'rdx rdy'), wet_boundaries='open_x' in topo)._asdict()


def mixing_step(state, rt, forcing, topo, vertical, grid):
    from licom.vmix import vertical_mixing
    return vertical_mixing(**pick(state, 't s u v'), **pick(rt, 'rict ricdt'),
                           **pick(topo, 'kmt vit'), **pick(vertical, 'zkp dzp odzt to so c'),
                           latitude=grid['a_pt'][..., 1], **pick(grid, 'a_cosa a_sina'),
                           ustar=forcing['ustar'])


def reference_mesh(n, devices=1, halo_backend="jax"):
    if not jax.config.x64_enabled:
        raise ValueError('enable JAX_ENABLE_X64=1 for the reference run')
    if devices not in (1, 2, 3, 6) or devices > jax.local_device_count():
        raise ValueError('use 1, 2, 3 or 6 available local devices for whole-face sharding')
    mesh = Mesh(np.array(jax.local_devices()[:devices]).reshape(devices, 1, 1), ('tile', 'x', 'y'))
    if halo_backend not in ("jax", "rccl") or (halo_backend == "rccl" and devices == 1):
        raise ValueError("Ocean halo requires jax or multi-device rccl")
    Communication.configure(3, n, n, mesh, halo_backend, node_count=1)
    return mesh


def tracer_step(state, mixing, forcing, topo, vertical, grid, *, gm=False,
                dts=1200., gamma=1. / (10 * 86400.), iso_ldd97=True, iso_bf=True,
                ahisop=1000., gm_bf_scale=2000., gm_constant=500.):
    from licom.tracer.ocean_ts import tracer_ts
    scalar, _ = exchanges(grid, topo=topo)
    options = {}
    if gm:
        from licom.isopyc import isopyc_mixing, isoflux
        iso = isopyc_mixing(state['tb'], state['sb'], mixing.amld, state['rict'],
                            topo, vertical, grid, iso_ldd97=iso_ldd97, iso_bf=iso_bf,
                            ahisop=ahisop, bf_scale=gm_bf_scale, constant=gm_constant)
        options = dict(gm_vertical=iso['gm_vertical'],
                       isoflux=lambda t, s, tf, n: isoflux(iso, t, s, tf, n, topo, vertical, grid))
    return tracer_ts(**pick(state, 't s tb sb ist uu_tracer vv_tracer h0_tracer'),
                     akt_t=mixing.akt_t, akt_s=mixing.akt_s, forcing=forcing, topo=topo,
                     vertical=vertical, grid=grid, dts=dts, gamma=gamma,
                     ext_scalar=scalar, **options)


def adjust(t, s, topo, vertical, grid, *, wet_corners=False):
    from licom.tracer.ocean_ts import convection
    scalar, _ = exchanges(grid, topo=topo, wet_corners=wet_corners)
    return convection(t, s, topo, vertical, ext_scalar=scalar)


def mapped(kernel, mesh):
    if mesh.size == 1:
        return jax.jit(shard_map(kernel, mesh=mesh, in_specs=P(), out_specs=P(), check_rep=False))

    def local(*args):
        # All fields start with the tile dimension. Counters are replicated.
        def pack(x):
            return jax.numpy.broadcast_to(x, (6 // mesh.size,)) if x.ndim == 0 else x
        return jax.tree.map(pack, kernel(*args))

    def apply(*args):
        # Vertical profiles, EOS coefficient tables and scalar time arguments are shared.
        specs = jax.tree.map(lambda x: P('tile') if x.ndim >= 3 else P(), args)
        call = shard_map(local, mesh=mesh, in_specs=specs, out_specs=P('tile'), check_rep=False)
        return jax.tree.map(lambda a: a[0] if a.ndim == 1 else a, call(*args))

    return jax.jit(apply)


def prepare_ocean(files, grid, restart=None, *, month, day, devices=1, halo_backend="jax",
                  diagnostics=True, wet_boundaries=False, wet_corners=False):
    vertical, kmt, monthly, fields = read_inputs(files, grid['a_pt'], restart)
    mesh = reference_mesh(kmt.shape[1], devices, halo_backend)
    build = partial(ocean_topography, wet_boundaries=wet_boundaries)
    topo = mapped(build, mesh)(kmt, vertical, grid)
    forcing_init = partial(prepare_forcing, wet_corners=wet_corners)
    monthly = mapped(forcing_init, mesh)(monthly, topo, grid)
    forcing = mapped(daily_forcing, mesh)(monthly, topo['vit'], month, day)
    init = partial(initialize, diagnostics=diagnostics, wet_corners=wet_corners)
    state = mapped(init, mesh)(fields, topo, vertical, grid)
    return mesh, vertical, topo, monthly, forcing, state
