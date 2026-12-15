"""Native communicator ranks follow (tile, x, y); face routing indexes (tile, y, x)."""
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import jax.numpy as jnp
import numpy as np

from licom import NamelistError
from licom.readnamelist import Namelist
from licom.distributed import _coordinator
from licom.kernel.communication import Communication


class NativeGatherOrderTests(unittest.TestCase):
    def test_split_face_neighbor_plans(self):
        from licom.kernel import native_halo
        for width in (2, 3):
            shape = (6, width, width)
            for axis in (1, 2):
                counts = native_halo._inner_counts(shape, axis)
                np.testing.assert_array_equal(counts, counts.T)
                self.assertEqual(int(counts.sum()), 12 * width * (width - 1))
                for src in range(np.prod(shape)):
                    start = np.unravel_index(src, shape)
                    for dst in np.flatnonzero(counts[src]):
                        end = np.unravel_index(dst, shape)
                        delta = np.abs(np.subtract(start, end))
                        np.testing.assert_array_equal(delta, np.eye(3, dtype=int)[axis])
        with patch.object(native_halo, '_active', None), self.assertRaises(RuntimeError):
            native_halo.install_inner(None)

    def test_virtual_faces_and_quadrants(self):
        # Encode every source rank, lane, face and along-edge position.
        packets = jnp.arange(4 * 2 * 6 * 3).reshape(4, 2, 6, 1, 3)
        mesh = SimpleNamespace(shape={"tile": 1, "x": 2, "y": 2})

        def gather(send, *, gather):
            self.assertTrue(gather)
            self.assertEqual(send.shape, packets.shape[1:])
            return packets

        with (patch.object(Communication, "mesh", mesh),
              patch.object(Communication, "_transport", SimpleNamespace(exchange=gather)),
              patch("licom.kernel.communication.lax.axis_index", return_value=0)):
            received, *_ = Communication._gather_halo(packets[0])
        for x in range(2):
            for y in range(2):
                source = packets[x * 2 + y]
                np.testing.assert_array_equal(received[:, y, x], source.swapaxes(0, 1))

class CoordinatorPortTests(unittest.TestCase):
    def test_shared_slurm_port_on_first_node(self):
        env = {"SLURM_STEP_NODELIST": "l[20-21]", "SLURM_STEP_RESV_PORTS": "13107-13109,13113"}
        # The Slurm runtime also supplies the allocation-level node list.
        env["SLURM_JOB_NODELIST"] = env["SLURM_STEP_NODELIST"]
        with (patch.dict(os.environ, env, clear=True),
              patch("licom.distributed.subprocess.check_output", return_value="l20\nl21\n")):
            self.assertEqual(_coordinator(), "l20:13107")
            os.environ["LICOM_COORDINATOR_ADDRESS"] = "chosen:17771"
            self.assertEqual(_coordinator(), "chosen:17771")

class NamelistBackendTests(unittest.TestCase):
    def test_model_and_launcher_select_the_same_transport(self):
        root = Path(__file__).resolve().parents[1]
        source = (root / "scripts/namelist").read_text().splitlines()
        # Existing input files predate the selector.
        legacy = "\n".join(line for line in source if not line.startswith("halo_backend"))
        with TemporaryDirectory() as directory:
            path = Path(directory) / "case.ini"
            for name in (None, "jax", "mpi", "nccl", "invalid"):
                with self.subTest(name=name):
                    mesh = "[gpu_mesh]"
                    config = legacy if name is None else legacy.replace(mesh, f"{mesh}\nhalo_backend = {name}")
                    path.write_text(config)
                    result = subprocess.run(
                        [sys.executable, str(root / "scripts/read_namelist.py"), "--make", str(path)],
                        capture_output=True, text=True,
                    )
                    if name == "invalid":
                        self.assertNotEqual(result.returncode, 0)
                        with self.assertRaisesRegex(NamelistError, "halo_backend"):
                            Namelist.create(path)
                    else:
                        expected = name or "jax"
                        self.assertEqual(result.returncode, 0, result.stderr)
                        self.assertIn(f"NAMELIST_HALO_BACKEND={expected}", result.stdout.split())
                        self.assertEqual(Namelist.create(path).halo_backend, expected)


class NcclRoutingTests(unittest.TestCase):
    def test_select_transport_for_slurm_and_cube_layout(self):
        cases = [
            ((1, 2, 2), 1, False),  # Single-node four-quadrant collective.
            ((1, 2, 2), 2, True),   # Same mesh across hosts.
            ((2, 2, 2), 2, True),   # Split the six faces between two groups.
            ((2, 4, 4), 8, True),
            ((6, 1, 1), 2, True),   # One whole face per rank.
        ]
        for shape, nodes, use_neighbors in cases:
            with self.subTest(shape=shape, nodes=nodes):
                class ModelCommunication(Communication):
                    pass

                mesh = SimpleNamespace(shape=dict(zip(("tile", "x", "y"), shape)),
                                       size=int(np.prod(shape)))
                with patch("licom.kernel.native_halo.configure") as native:
                    ModelCommunication.configure(3, 8, 8, mesh, "nccl", node_count=nodes)
                args = native.call_args.args
                self.assertEqual(args[:2], ("nccl", mesh))
                self.assertEqual(len(args), 3 if use_neighbors else 2)
                if use_neighbors:
                    halo, seam = args[2]
                    for plan in (halo, seam):
                        self.assertEqual(plan.send_counts.shape, (mesh.size, mesh.size))
                        np.testing.assert_array_equal(plan.send_counts.T, plan.receive_counts)
                    self.assertIs(ModelCommunication._neighbors, native.return_value)
                else:
                    self.assertIs(ModelCommunication._transport, native.return_value)
