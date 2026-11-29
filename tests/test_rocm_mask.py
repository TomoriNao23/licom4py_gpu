"""Slurm and HIP use physical and visible-device indices at different levels."""
import os
import unittest
from unittest.mock import patch

from licom.distributed import _bind_rocm_devices, _local_device_ids


class RocmMaskTests(unittest.TestCase):
    def test_subset_node_and_per_task_masks(self):
        cases = [
            ({"ROCR_VISIBLE_DEVICES": "4,5,6,7", "HIP_VISIBLE_DEVICES": "4,5,6,7"}, 1, 2, 4, "2,3"),
            ({"ROCR_VISIBLE_DEVICES": "4,5,6,7", "HIP_VISIBLE_DEVICES": "2,3"}, 1, 2, 4, "2,3"),
            ({"HIP_VISIBLE_DEVICES": "3,5"}, 1, 1, 2, "5"),
            ({"ROCR_VISIBLE_DEVICES": "7", "HIP_VISIBLE_DEVICES": "7"}, 3, 1, 4, "0"),
            ({"ROCR_VISIBLE_DEVICES": "4,6"}, 1, 1, 2, "1"),
            ({}, 2, 1, 4, "2"),
        ]
        for mask, rank, per_rank, per_node, expected in cases:
            with self.subTest(mask=mask), patch.dict(os.environ, mask, clear=True):
                ids, before = _local_device_ids(rank, per_rank, per_node)
                self.assertEqual(_bind_rocm_devices(ids, before), list(range(per_rank)))
                self.assertEqual(os.environ["HIP_VISIBLE_DEVICES"], expected)
