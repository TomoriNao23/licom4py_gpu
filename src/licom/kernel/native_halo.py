"""CUDA transports for cubed-sphere block neighbors and the four-way NCCL exchange."""
import ctypes as ct
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np


_active = None
_registered = {}


def _check(message):
    if message:
        raise RuntimeError(message.decode())


def _function(library, name, *args):
    func = getattr(library, name)
    func.argtypes = args
    func.restype = ct.c_char_p
    return func


def _init_nccl(lib, mesh_size, local):
    from jax.experimental import multihost_utils

    uid = np.zeros(128, dtype=np.uint8)
    if jax.process_index() == 0:
        _check(_function(lib, "licom_nccl_id", ct.c_void_p)(uid.ctypes.data))
    if jax.process_count() > 1:
        uid = np.ascontiguousarray(multihost_utils.broadcast_one_to_all(uid))
    integers = ct.c_int * len(local)
    ranks = integers(*(rank for rank, _ in local))
    ordinals = integers(*(device.local_hardware_id for _, device in local))
    init = _function(lib, "licom_nccl_init", ct.c_void_p, ct.c_int, ct.c_int,
                     ct.POINTER(ct.c_int), ct.POINTER(ct.c_int))
    _check(init(uid.ctypes.data, mesh_size, len(local), ordinals, ranks))


def _library(name, target, symbol):
    from jax import ffi

    if target not in _registered:
        path = Path(__file__).resolve().parents[2] / "native_halo" / f"liblicom_{name}.so"
        if not path.exists():
            raise RuntimeError(f"Missing {path}. Build it with make native-{name}.")
        lib = ct.CDLL(str(path))
        ffi.register_ffi_target(target, ffi.pycapsule(getattr(lib, symbol)), platform="CUDA")
        _registered[target] = lib  # Retain the FFI handler while compiled executables exist.
    return _registered[target]


class NcclTransport:
    target = "licom_nccl_halo"

    def __init__(self, peers, local):
        self.peers = peers
        self.lib = _library("nccl", self.target, "licom_halo_ffi")
        _init_nccl(self.lib, peers, local)

    def exchange(self, packet, *, gather=False):
        from jax import ffi

        shape = (self.peers,) + packet.shape if gather else packet.shape
        call = ffi.ffi_call(self.target, jax.ShapeDtypeStruct(shape, packet.dtype),
                            has_side_effect=True)
        return call(packet, peers=np.int64(self.peers), gather=np.int64(gather))


class NeighborPackets:
    """One irregular exchange of horizontal points. Each point carries all components."""

    def __init__(self, target, plan_id, routes):
        self.target = target
        self.routes = routes
        self.plan_id = plan_id
        self.recv_capacity = int(routes.receive_counts.sum(axis=1).max())

    def exchange(self, strips, rank):
        # (edge, face, components..., depth, along) -> (horizontal point, components...).
        batch = strips.shape[2:-2]
        points = jnp.moveaxis(strips, (-2, -1), (2, 3)).reshape((-1,) + batch)
        outgoing = points[jnp.asarray(self.routes.send_index)[rank]]
        return self.transfer(outgoing)

    def transfer(self, outgoing):
        from jax import ffi

        result = jax.ShapeDtypeStruct((self.recv_capacity,) + outgoing.shape[1:], outgoing.dtype)
        call = ffi.ffi_call(self.target, result, has_side_effect=True)
        return call(outgoing, plan=np.int64(self.plan_id))

    @staticmethod
    def unpack(received, index, rank):
        # Return (face, side, components..., depth, along) in receiver orientation.
        return jnp.moveaxis(received[jnp.asarray(index)[rank]], (2, 3), (-2, -1))


class NeighborTransport:
    """Install the same point-to-point schedule on the selected transport."""

    def __init__(self, name, peers, local, plans):
        target = f"licom_{name}_neighbors"
        self.lib = _library(name, target, "licom_neighbor_ffi")
        counts = ct.POINTER(ct.c_int64)
        if name == "mpi":
            if peers != jax.process_count() or len(local) != 1:
                raise ValueError("GPU-aware MPI requires one Slurm process per mesh device")
            rank = local[0][0]
            _check(_function(self.lib, "licom_mpi_init", ct.c_int, ct.c_int)(rank, peers))
            register = _function(self.lib, "licom_neighbor_plan", ct.c_int, ct.c_int, counts, counts)
        else:
            _init_nccl(self.lib, peers, local)
            register = _function(self.lib, "licom_nccl_neighbor_plan", ct.c_int, ct.c_int,
                                 ct.c_int, counts, counts)

        for plan_id, routes in enumerate(plans):
            for rank, _ in local:
                send = np.ascontiguousarray(routes.send_counts[rank], dtype=np.int64)
                recv = np.ascontiguousarray(routes.receive_counts[rank], dtype=np.int64)
                args = (plan_id, peers) if name == "mpi" else (plan_id, rank, peers)
                _check(register(*args, send.ctypes.data_as(counts), recv.ctypes.data_as(counts)))
        self.halo = NeighborPackets(target, 0, plans[0])
        self.boundary = NeighborPackets(target, 1, plans[1])


def configure(name, mesh, plans=None):
    """Create the communicator once, before tracing any model kernel."""
    global _active
    if name == "jax" and _active is None:
        return None
    if name not in ("mpi", "nccl"):
        raise ValueError(f"Unknown or changed halo backend {name!r}")
    if "cuda" not in str(mesh.devices.flat[0].client.platform_version).lower():
        raise ValueError("The native MPI and NCCL backends require NVIDIA CUDA")
    devices = tuple(mesh.devices.flat)
    layout = (name, devices, plans[0].receive_edge.shape if plans is not None else None)
    if _active:
        if _active.layout != layout:
            raise RuntimeError("Close the active halo transport before changing its mesh or geometry")
        return _active
    local = [(rank, device) for rank, device in enumerate(devices)
             if device.process_index == jax.process_index()]
    if plans is not None:
        _active = NeighborTransport(name, mesh.size, local, plans)
    elif name == "nccl":
        _active = NcclTransport(mesh.size, local)
    else:
        raise ValueError("MPI requires a block-neighbor plan")
    _active.layout = layout
    if jax.process_index() == 0:
        algorithm = "block neighbors" if plans is not None else "quadrant collectives"
        print(f"Halo transport: {name} (native CUDA, {mesh.size} mesh devices), {algorithm}",
              flush=True)
    return _active


def close():
    """Release the communicator collectively after the last device computation."""
    global _active
    if _active is not None:
        _check(_function(_active.lib, "licom_finalize")())
        _active = None
