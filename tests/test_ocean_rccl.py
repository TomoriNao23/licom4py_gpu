"""Configuration and whole-face routing tests without requiring a ROCm device."""
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import jax
import numpy as np

from licom.initial.ocean_driver import reference_mesh
from licom.kernel import native_halo
from licom.kernel.communication import Communication
from licom.ocean_model import ocean_options
from licom.readnamelist import Namelist


class OceanRCCL(unittest.TestCase):
    def test_typed_ffi_old_and_new_operand_placement(self):
        packet = object()
        with patch.object(native_halo, "_ffi") as ffi:
            call = ffi.return_value.ffi_call
            with patch.object(jax, "__version_info__", (0, 4, 34)):
                native_halo._exchange("target", "shape", packet, plan=1)
            call.assert_called_once_with("target", "shape", packet, has_side_effect=True, plan=1)
            call.reset_mock()
            with patch.object(jax, "__version_info__", (0, 9, 0)):
                native_halo._exchange("target", "shape", packet, plan=0)
            call.assert_called_once_with("target", "shape", has_side_effect=True)
            call.return_value.assert_called_once_with(packet, plan=0)

    def test_namelist_selects_backend_and_conflict_is_fatal(self):
        path = Path(__file__).resolve().parents[1] / "scripts" / "namelist.c192"
        cfg = Namelist.create(path, halo_backend="rccl")
        with patch.dict(os.environ, LICOM_HALO_BACKEND="rccl"):
            self.assertEqual(ocean_options(cfg)["halo_backend"], "rccl")
        with patch.dict(os.environ, LICOM_HALO_BACKEND="jax"):
            with self.assertRaisesRegex(ValueError, "disagrees"):
                ocean_options(cfg)

    def test_rccl_refuses_cpu_before_loading_library(self):
        mesh = SimpleNamespace(devices=np.array([SimpleNamespace(
            client=SimpleNamespace(platform_version="cpu"))]))
        with self.assertRaisesRegex(ValueError, "ROCm"):
            native_halo.configure("rccl", mesh)

    def test_rccl_needs_real_peers(self):
        with patch.object(jax, 'local_device_count', return_value=1):
            with self.assertRaisesRegex(ValueError, "multi-device"):
                reference_mesh(192, 1, "rccl")

    def test_rccl_neighbor_plans_and_no_jax_shortcut(self):
        for p in (2, 3, 6):
            with self.subTest(p=p):
                class Comm(Communication):
                    pass
                mesh = SimpleNamespace(shape={"tile": p, "x": 1, "y": 1}, size=p)
                with patch.object(native_halo, "configure") as native:
                    Comm.configure(3, 192, 192, mesh, "rccl")
                name, provided_mesh, (halo, boundary) = native.call_args.args
                self.assertEqual(name, "rccl")
                self.assertIs(provided_mesh, mesh)
                self.assertIs(Comm._neighbors, native.return_value)
                self.assertIsNone(Comm._tile_pair_routes)
                self.assertIsNone(Comm._transport)
                for plan in (halo, boundary):
                    np.testing.assert_array_equal(plan.send_counts.T, plan.receive_counts)
                    self.assertTrue(np.all(plan.send_counts.sum(1) > np.diag(plan.send_counts)))

    def test_only_rccl_owns_communicator_teardown(self):
        with patch.object(native_halo, "_active", object()), \
             patch.object(native_halo, "close") as close, \
             patch.object(native_halo, "rccl_calls", return_value={"halo": 2,"boundary": 2}), \
             patch.object(jax, "effects_barrier") as barrier:
            with native_halo.ocean_session("jax"):
                pass
            close.assert_not_called()
            with self.assertRaisesRegex(ValueError, "abort test"):
                with native_halo.ocean_session("rccl"):
                    raise ValueError("abort test")
            close.assert_called_once_with()
            barrier.assert_called_once_with()
