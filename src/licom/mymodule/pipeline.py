"""Asynchronous CPU diagnostics and field output from addressable LICOM shards."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import secrets
import socket
import struct
import sys

import jax
import numpy as np
from jax.experimental import multihost_utils

from licom.kernel import GPU_Mesh
from .diag import DIAGNOSTIC_FIELDS, combine_statistics, local_statistics, print_statistics
from .output import NetCDFOutput, OutputAccumulator


def _receive(peer, array):
    """Fill an existing C-contiguous buffer, including messages larger than 2 GiB."""
    view = memoryview(array).cast("B")
    while view:
        count = peer.recv_into(view)
        if count == 0:
            raise ConnectionError("LICOM output peer closed before completing its message")
        view = view[count:]


class _HostGroup:
    """One ordered CPU stream per rank, independent of the model halo transport."""

    def __init__(self, rank, size):
        self.rank, self.size = rank, size
        self.peers = {}

    def open(self):
        if self.size == 1:
            return
        # Exchange only an ephemeral endpoint and job token during startup. The
        # background thread never enters MPI, NCCL or a JAX collective.
        with ExitStack() as stack:
            endpoint = np.zeros(272, dtype=np.uint8)
            if self.rank == 0:
                listener = stack.enter_context(socket.create_server(("", 0), backlog=self.size))
                listener.settimeout(600)
                host = socket.gethostname().encode()
                token = secrets.token_bytes(16)
                info = struct.pack("!H16s", listener.getsockname()[1], token) + host
                endpoint[:len(info)] = np.frombuffer(info, dtype=np.uint8)
            endpoint = np.asarray(multihost_utils.broadcast_one_to_all(endpoint)).tobytes()
            port, token = struct.unpack("!H16s", endpoint[:18])
            host = endpoint[18:].rstrip(b"\0").decode()
            if self.rank != 0:
                peer = socket.create_connection((host, port), timeout=600)
                self.peers[0] = peer
                peer.sendall(struct.pack("!I16s", self.rank, token))
                self._established(peer)
                return
            for _ in range(1, self.size):
                peer, _addr = listener.accept()
                try:
                    peer.settimeout(600)
                    hello = bytearray(20)
                    _receive(peer, hello)
                    rank, job_token = struct.unpack("!I16s", hello)
                    if token != job_token or not 0 < rank < self.size or rank in self.peers:
                        raise ConnectionError("Invalid rank or job token for LICOM output connection")
                except BaseException:
                    peer.close()
                    raise
                self.peers[rank] = peer
                self._established(peer)

    @staticmethod
    def _established(peer):
        # A healthy writer may spend minutes in HDF5 before draining the
        # next rank. Detect dead peers without imposing a record-write limit.
        peer.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
        peer.settimeout(None)

    def close(self):
        for peer in self.peers.values():
            try:
                peer.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            peer.close()

    def gather(self, local):
        """Yield rank-ordered arrays on root. All ranks have identical slab sizes."""
        if self.rank:
            self.peers[0].sendall(memoryview(np.ascontiguousarray(local)).cast("B"))
            return
        yield local
        for rank in range(1, self.size):
            remote = np.empty(local.shape, dtype=local.dtype)
            _receive(self.peers[rank], remote)
            yield remote

    def ready_to_publish(self):
        # Called after GPU completion and all queued work on this rank. EOF
        # before this marker means the job failed and the file must be discarded.
        if self.rank:
            self.peers[0].sendall(b"R")
        else:
            for peer in self.peers.values():
                ready = bytearray(1)
                _receive(peer, ready)
                if ready != b"R":
                    raise ConnectionError("Invalid LICOM output readiness message")

    def finish(self):
        # A non-root rank may finish sending before root finishes writing.
        # Release those ranks only once the writer has published the file.
        if self.rank:
            ack = bytearray(1)
            _receive(self.peers[0], ack)
            if ack != b"Y":
                raise ConnectionError("Invalid LICOM output completion message")
        else:
            for peer in self.peers.values():
                peer.sendall(b"Y")


def _layout(mesh, rank_count):
    nx, ny = mesh.nx_local, mesh.ny_local
    faces = mesh.ntile // mesh.pdev
    per_rank = [[] for _ in range(rank_count)]
    for (tile, x, y), device in np.ndenumerate(mesh.devices):
        index = (slice(tile * faces, (tile + 1) * faces),
                 slice(y * nx, (y + 1) * nx),
                 slice(x * ny, (x + 1) * ny))
        per_rank[device.process_index].append((device, index))
    return per_rank


def _prepare(shards, halo, output, diagnose):
    # np.asarray can wait for an outstanding asynchronous copy. Only a
    # background worker gets here. Strip the halo of each individual subdomain.
    trim = slice(halo, -halo or None)
    blocks = [np.asarray(shard)[:, trim, trim] for shard in shards]
    stats = local_statistics(blocks) if diagnose else None
    local = None
    if output:
        local = blocks[0][None, ...] if len(blocks) == 1 else np.stack(blocks)
    return local, stats


class SnapshotPipeline:
    """Issue copies at a sampling boundary and retire work in simulation order."""

    def __init__(self, namelist, plan):
        self.plan = plan
        self.workers = namelist.async_threads
        if self.workers < 1:
            raise ValueError("async_threads must be a positive integer")
        self.rank = jax.process_index()
        self.network = _HostGroup(self.rank, jax.process_count())
        self.layout = _layout(GPU_Mesh, self.network.size)
        self.devices = [device for device, _ in self.layout[self.rank]]
        self.halo = GPU_Mesh.halo
        self.shape = (GPU_Mesh.ntile, GPU_Mesh.py * GPU_Mesh.nx_local,
                      GPU_Mesh.px * GPU_Mesh.ny_local)
        self.accumulator = OutputAccumulator()
        self.pending = deque()
        self.error = None

    def __enter__(self):
        self.cleanup = ExitStack()
        try:
            self.network.open()
            self.ordered = self.cleanup.enter_context(
                ThreadPoolExecutor(1, thread_name_prefix="licom-output")
            )
            self.prepare = self.ordered
            if self.workers > 1:
                self.prepare = self.cleanup.enter_context(
                    ThreadPoolExecutor(self.workers - 1, thread_name_prefix="licom-snapshot")
                )
            # netCDF/HDF5 calls, including open and close, stay on one thread.
            self.writer = None
            if self.rank == 0 and self.plan.enabled:
                self.writer = NetCDFOutput(self.plan)
                self.ordered.submit(self.writer.__enter__).result()
        except BaseException:
            self.network.close()
            self.cleanup.close()
            raise
        return self

    def submit(self, fields, diag_label=None, event=None):
        """Submit the union of the diagnostic and output fields at this endpoint."""
        # Backpressure retains at most two snapshots per rank, independent of
        # run duration or the number of fields scheduled at each endpoint.
        while self.pending and (self.pending[0].done() or len(self.pending) >= 2):
            self.pending.popleft().result()
        with_output = self.plan.variables if event is not None else ()
        tasks = {}
        for name, field in fields.items():
            addressable = {s.device: s.data for s in field.addressable_shards}
            shards = [addressable[device] for device in self.devices]
            for shard in shards:
                shard.copy_to_host_async()
            tasks[name] = self.prepare.submit(
                _prepare, shards, self.halo, name in with_output,
                diag_label is not None and name in DIAGNOSTIC_FIELDS,
            )
        self.pending.append(self.ordered.submit(self._consume, tasks, diag_label, event))

    def _global_field(self, local):
        if self.network.size == 1 and len(self.devices) == 1:
            return local[0]
        field = np.empty(self.shape, local.dtype) if self.rank == 0 else None
        for rank, blocks in enumerate(self.network.gather(local)):
            for (_, dest), block in zip(self.layout[rank], blocks):
                field[dest] = block
        return field

    def _consume(self, tasks, diag_label, event):
        if self.error is not None:
            raise self.error
        try:
            prepared = {name: future.result() for name, future in tasks.items()}
            if diag_label is not None:
                local = np.stack([prepared[name][1] for name in DIAGNOSTIC_FIELDS])
                summaries = list(self.network.gather(local))
                if self.rank == 0:
                    print_statistics(diag_label, combine_statistics(summaries))
            if event is not None:
                fields = {name: prepared[name][0] for name in self.plan.variables}
                for record, values in self.accumulator.consume(event, fields):
                    if self.writer is not None:
                        # Assemble one global variable at a time on the writing rank.
                        fields = ((name, self._global_field(values[name]))
                                  for name in self.plan.variables)
                        self.writer.write(record, fields)
                    else:
                        for name in self.plan.variables:
                            self._global_field(values[name])
        except BaseException as exc:
            self.error = exc
            self.network.close()
            raise

    def flush(self):
        while self.pending:
            self.pending.popleft().result()
        if self.error is not None:
            raise self.error

    def __exit__(self, exc_type, exc, tb):
        try:
            if exc_type is not None:
                self.network.close()
            try:
                self.flush()
                if exc_type is None:
                    self.network.ready_to_publish()
            except BaseException:
                if exc_type is None:
                    exc_type, exc, tb = sys.exc_info()
                    raise
            finally:
                if self.writer is not None:
                    self.ordered.submit(self.writer.__exit__, exc_type, exc, tb).result()
            if exc_type is None:
                self.network.finish()
        finally:
            self.network.close()
            self.cleanup.close()
