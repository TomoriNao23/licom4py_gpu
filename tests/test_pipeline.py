"""Regression coverage for asynchronous copies, halo trimming and host assembly."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from datetime import datetime
import io
import socket
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from licom.mymodule import pipeline
from licom.mymodule.output import OutputEvent


class Device:
    def __init__(self, rank=0):
        self.process_index = rank


class MockBuffer:
    def __init__(self, array, gate=None):
        self.array = array
        self.gate = gate
        self.copy_calls = 0

    def copy_to_host_async(self):
        assert threading.current_thread() is threading.main_thread()
        self.copy_calls += 1

    def __array__(self, dtype=None):
        assert self.copy_calls == 1
        assert threading.current_thread() is not threading.main_thread()
        if self.gate is not None and not self.gate.wait(5):
            raise TimeoutError("simulation thread waited for CPU processing in submit")
        return np.asarray(self.array, dtype=dtype)


class Writer:
    def __init__(self, plan):
        self.records = []
        self.failure = None

    def __enter__(self):
        self.worker = threading.current_thread()
        return self

    def write(self, record, fields):
        assert self.worker is threading.current_thread()
        self.records.append((record, dict(fields)))

    def __exit__(self, exc_type, exc, tb):
        assert self.worker is threading.current_thread()
        self.failure = exc


def mesh(ranks):
    devices = np.array([Device(rank) for rank in ranks]).reshape(1, 2, 2)
    return SimpleNamespace(devices=devices, ntile=6, pdev=1, px=2, py=2,
                           nx_local=2, ny_local=2, halo=1)


class SnapshotTests(unittest.TestCase):
    def test_overlap_halos_order_and_deduplication(self):
        for workers in (1, 3):
            with self.subTest(workers=workers):
                geometry = mesh([0, 0, 0, 0])
                plan = SimpleNamespace(variables=("h0",), enabled=True)
                namelist = SimpleNamespace(async_threads=workers)
                gate = threading.Event()
                expected = np.arange(6 * 4 * 4).reshape(6, 4, 4)
                fields = {}
                for name in ("h0", "ub", "vb"):
                    addressable = []
                    for (_, x, y), device in np.ndenumerate(geometry.devices):
                        tile = expected[:, 2*y:2*y+2, 2*x:2*x+2]
                        padded = np.pad(tile, ((0, 0), (1, 1), (1, 1)), constant_values=9999)
                        addressable.append(SimpleNamespace(device=device, data=MockBuffer(padded, gate)))
                    fields[name] = SimpleNamespace(addressable_shards=addressable[::-1])
                log = io.StringIO()
                with (patch.object(pipeline, "GPU_Mesh", geometry),
                      patch.object(pipeline, "NetCDFOutput", Writer), redirect_stdout(log)):
                    with pipeline.SnapshotPipeline(namelist, plan) as queue:
                        queue.submit(fields, diag_label="initial",
                                     event=OutputEvent(slice_time=datetime(2000, 1, 1)))
                        self.assertTrue(all(s.data.copy_calls == 1 for field in fields.values()
                                            for s in field.addressable_shards))
                        gate.set()
                record, values = queue.writer.records[0]
                self.assertEqual(record.group, "last_slice")
                self.assertEqual(list(values), ["h0"])
                np.testing.assert_array_equal(values["h0"], expected)
                self.assertIn(f"{float(expected.max()):20.16f}", log.getvalue())
                self.assertIn(f"{float(expected.mean()):20.16f}", log.getvalue())

    def test_worker_failure_aborts_writer(self):
        class FailingWriter(Writer):
            def write(self, record, fields):
                raise OSError("test I/O failure")

        geometry = mesh([0, 0, 0, 0])
        field = SimpleNamespace(addressable_shards=[
            SimpleNamespace(device=device, data=MockBuffer(np.ones((6, 4, 4))))
            for device in geometry.devices.flat
        ])
        with (patch.object(pipeline, "GPU_Mesh", geometry),
              patch.object(pipeline, "NetCDFOutput", FailingWriter)):
            with self.assertRaisesRegex(OSError, "test I/O failure"):
                with pipeline.SnapshotPipeline(SimpleNamespace(async_threads=1),
                                               SimpleNamespace(variables=("ub",), enabled=True)) as queue:
                    queue.submit({"ub": field}, event=OutputEvent(slice_time=datetime(2000, 1, 1)))
            self.assertIsInstance(queue.writer.failure, OSError)

    def test_host_rank_assembly(self):
        geometry = mesh([0, 0, 1, 1])
        layout = pipeline._layout(geometry, 2)
        expected = np.arange(6 * 4 * 4).reshape(6, 4, 4)
        channels = socket.socketpair()
        queues = []
        blocks = []
        for rank, channel in enumerate(channels):
            self.addCleanup(channel.close)
            channel.settimeout(3)
            queue = object.__new__(pipeline.SnapshotPipeline)
            queue.rank, queue.layout, queue.shape = rank, layout, expected.shape
            queue.devices = [device for device, _ in layout[rank]]
            queue.network = pipeline._HostGroup(rank, 2)
            queue.network.peers[1 - rank] = channel
            queues.append(queue)
            blocks.append(np.stack([expected[dest] for _, dest in layout[rank]]))
        with ThreadPoolExecutor(1) as pool:
            sent = pool.submit(queues[1]._global_field, blocks[1])
            np.testing.assert_array_equal(queues[0]._global_field(blocks[0]), expected)
            self.assertIsNone(sent.result())
            queues[1].network.ready_to_publish()
            queues[0].network.ready_to_publish()
            ack = pool.submit(queues[1].network.finish)
            queues[0].network.finish()
            ack.result()

    def test_disconnect_before_publish_aborts_successful_writer(self):
        geometry = mesh([0, 0, 0, 0])
        root, peer = socket.socketpair()
        self.addCleanup(root.close)
        self.addCleanup(peer.close)
        channel = pipeline._HostGroup(0, 2)
        channel.peers[1] = root
        # The other rank can fail after sending every field.
        peer.close()
        with (patch.object(pipeline, "GPU_Mesh", geometry),
              patch.object(pipeline, "NetCDFOutput", Writer)):
            with self.assertRaisesRegex(ConnectionError, "peer closed"):
                with pipeline.SnapshotPipeline(SimpleNamespace(async_threads=1),
                                               SimpleNamespace(variables=("h0",), enabled=True)) as queue:
                    queue.network = channel
            self.assertIsInstance(queue.writer.failure, ConnectionError)

    def test_established_cpu_stream_has_no_writer_deadline(self):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as peer:
            peer.settimeout(600)
            pipeline._HostGroup._established(peer)
            self.assertIsNone(peer.gettimeout())
            self.assertTrue(peer.getsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE))
