"""Native CUDA and ROCm halo transports. RCCL added 2026-12-14."""
from contextlib import contextmanager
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


def _ffi():
    # Huan's DTK 25.04 JAX 0.4.34 exposes the typed FFI under jax.extend.
    try:
        from jax import ffi
    except ImportError:
        from jax.extend import ffi
    return ffi


def _exchange(target, result, packet, **attrs):
    """DTK's 0.4.34 FFI accepts operands directly. Newer JAX returns a callable."""
    ffi = _ffi()
    if jax.__version_info__ < (0, 4, 35):
        return ffi.ffi_call(target, result, packet, has_side_effect=True, **attrs)
    return ffi.ffi_call(target, result, has_side_effect=True)(packet, **attrs)


def _library(name, target, symbol):
    ffi = _ffi()

    if target not in _registered:
        path = Path(__file__).resolve().parents[2] / "native_halo" / f"liblicom_{name}.so"
        if not path.exists():
            raise RuntimeError(f"Missing {path}. Build it with make native-{name}.")
        lib = ct.CDLL(str(path))
        platform = "ROCM" if name == "rccl" else "CUDA"
        ffi.register_ffi_target(target, ffi.pycapsule(getattr(lib, symbol)), platform=platform)
        _registered[target] = lib  # Retain the FFI handler while compiled executables exist.
    return _registered[target]


class NcclTransport:
    target = "licom_nccl_halo"

    def __init__(self, peers, local):
        self.peers = peers
        self.lib = _library("nccl", self.target, "licom_halo_ffi")
        _init_nccl(self.lib, peers, local)

    def exchange(self, packet, *, gather=False):
        shape = (self.peers,) + packet.shape if gather else packet.shape
        return _exchange(self.target, jax.ShapeDtypeStruct(shape, packet.dtype), packet,
                         peers=np.int64(self.peers), gather=np.int64(gather))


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
        result = jax.ShapeDtypeStruct((self.recv_capacity,) + outgoing.shape[1:], outgoing.dtype)
        return _exchange(self.target, result, outgoing, plan=np.int64(self.plan_id))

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


def _inner_counts(shape, axis):
    """Same-face strips. Each peer receives one complete strip per call."""
    ranks = np.arange(np.prod(shape)).reshape(shape)
    ids = np.moveaxis(ranks, axis, -1)
    counts = np.zeros((ranks.size, ranks.size), np.int64)
    counts[ids[..., :-1], ids[..., 1:]] = 1
    counts[ids[..., 1:], ids[..., :-1]] = 1
    return counts


def install_inner(mesh):
    """Opt into additional NCCL strip exchanges on a split-face mesh."""
    transport = _active
    if (transport is None or transport.layout[:2] != ("nccl", tuple(mesh.devices.flat))
            or not isinstance(transport, NeighborTransport)):
        raise RuntimeError("The split-face transport needs an active NCCL neighbor mesh")
    local = [(rank, device) for rank, device in enumerate(mesh.devices.flat)
             if device.process_index == jax.process_index()]
    # 2026-12-15. Plan 2 relays the remapped corners and vector strips along
    # x, plan 3 along y. The FFI calculates bytes from the full trailing shape.
    shape = tuple(mesh.shape[k] for k in ('tile','x','y'))
    pointer = ct.POINTER(ct.c_int64)
    register = _function(transport.lib, "licom_nccl_neighbor_plan", ct.c_int,
                         ct.c_int, ct.c_int, pointer, pointer)
    for axis in (1, 2):
        if shape[axis] == 1:
            continue
        table = _inner_counts(shape, axis)
        for rank, _ in local:
            row = table[rank].ctypes.data_as(pointer)
            _check(register(axis+1, rank, mesh.size, row, row))


def inner_strips(field, mesh_axis, axis, halo, position, size):
    """Plan buffers are ordered by adjacent mesh rank. Never cross a cube vertex."""
    h, length = halo, field.shape[axis]
    cut = lambda start: jax.lax.slice_in_dim(field, start, start+h, axis=axis)
    low, high = cut(h), cut(length-2*h)
    first = jnp.where(position == 0, high, low)
    packet = first[None] if size == 2 else jnp.stack((first, high))
    plan = 2 if mesh_axis == 'x' else 3
    receive = _exchange('licom_nccl_neighbors', jax.ShapeDtypeStruct(packet.shape,packet.dtype),
                        packet, plan=np.int64(plan))
    left = jnp.where(position == 0, cut(0), receive[0])
    right_strip = receive[0] if size == 2 else receive[(position>0).astype(jnp.int32)]
    right = jnp.where(position == size-1, cut(length-h), right_strip)
    body = jax.lax.slice_in_dim(field, h, length-h, axis=axis)
    return jnp.concatenate((left,body,right),axis=axis)


def nccl_calls():
    """Observe successful, non-local native communications after device sync."""
    if _active is None or _active.layout[0] != "nccl":
        raise RuntimeError("No active NCCL communicator")
    calls = _active.lib.licom_nccl_calls
    calls.argtypes = [ct.c_int]
    calls.restype = ct.c_uint64
    return {name: calls(i) for i,name in enumerate(('halo','boundary','inner_x','inner_y'))}


def configure(name, mesh, plans=None):
    """Create the communicator once, before tracing any model kernel."""
    global _active
    if name == "jax" and _active is None:
        return None
    if name not in ("mpi", "nccl", "rccl"):
        raise ValueError(f"Unknown or changed halo backend {name!r}")
    version = str(mesh.devices.flat[0].client.platform_version).lower()
    if name == "rccl":
        if "rocm" not in version and "hip" not in version:
            raise ValueError("RCCL requires a ROCm device")
        if plans is None or jax.process_count() != 1 or mesh.size not in (2, 3, 6):
            raise ValueError("RCCL requires a single process and a 2/3/6-device neighbor plan")
    elif "cuda" not in version:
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
        runtime = "HIP" if name == "rccl" else "CUDA"
        print(f"Halo transport: {name} (native {runtime}, {mesh.size} mesh devices), {algorithm}",
              flush=True)
    return _active


def rccl_calls():
    """Successful non-empty RCCL groups across all local ranks, after caller sync."""
    if _active is None or _active.layout[0] != "rccl":
        raise RuntimeError("No active RCCL communicator")
    calls = _active.lib.licom_rccl_calls
    calls.argtypes = [ct.c_int]
    calls.restype = ct.c_uint64
    return {"halo": calls(0), "boundary": calls(1)}


@contextmanager
def ocean_session(backend):
    """Keep the communicator alive until the last asynchronous FFI call finishes."""
    try:
        yield
    finally:
        if backend == "rccl" and _active is not None:
            try:
                jax.effects_barrier()
                print("RCCL groups:", rccl_calls(), flush=True)
            finally:
                close()


def close():
    """Release the communicator collectively after the last device computation."""
    global _active
    if _active is not None:
        _check(_function(_active.lib, "licom_finalize")())
        _active = None
