"""Conservative remap orientation, masking, CPU partitioning and NetCDF groups."""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from netCDF4 import Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "postprocess"))
from regrid import regrid


class RegridTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.weights = self.root / "weights.nc"
        # Interleaved FRE links in one-based (tile,i,j,lon_index,lat_index,area).
        self.links = [(1, 1, 2, 1, 1, 1), (2, 2, 1, 2, 1, 1), (3, 1, 2, 3, 1, 1),
                      (4, 2, 1, 1, 2, 1), (5, 1, 2, 2, 2, 1), (6, 2, 1, 3, 2, 1),
                      (6, 1, 2, 1, 1, 3), (2, 2, 1, 3, 2, 1)]
        with Dataset(self.weights, "w") as w:
            for name, length in (("ncells", len(self.links)), ("two", 2), ("bnds", 2),
                                 ("grid_yt", 2), ("grid_xt", 3)):
                w.createDimension(name, length)
            links = np.asarray(self.links)
            w.createVariable("tile1", "i4", ("ncells",))[:] = links[:, 0]
            w.createVariable("tile1_cell", "i4", ("ncells", "two"))[:] = links[:, 1:3]
            w.createVariable("tile2_cell", "i4", ("ncells", "two"))[:] = links[:, 3:5]
            w.createVariable("xgrid_area", "f8", ("ncells",))[:] = links[:, 5]
            for name, edges in (("grid_xt", [0, 120, 240, 360]), ("grid_yt", [-90, 0, 90])):
                edges = np.asarray(edges)
                axis = w.createVariable(name, "f8", (name,))
                axis[:] = (edges[:-1] + edges[1:]) / 2
                axis.bounds = name + "_bnds"
                w.createVariable(axis.bounds, "f8", (name, "bnds"))[:] = np.column_stack(
                    (edges[:-1], edges[1:]))

        self.source = self.root / "native.nc"
        self.data = (np.arange(24, dtype=float) ** 2).reshape(6, 2, 2)
        with Dataset(self.source, "w") as src:
            for name, length in (("tile", 6), ("i", 2), ("j", 2), ("nv", 2)):
                src.createDimension(name, length)
            src.experiment = "orientation"
            src.grid_file = "field/duogrid_C2.npz"
            for name, records in (("daily", 2), ("last_month", 0)):
                g = src.createGroup(name)
                g.createDimension("time", None)
                time = g.createVariable("time", "f8", ("time",))
                times = np.arange(records) * 86400.
                time[:] = times + 43200
                g.createVariable("time_bounds", "f8", ("time", "nv"))[:] = np.column_stack(
                    (times, times + 86400))
                g.createVariable("sample_count", "i4", ("time",))[:] = np.full(records, 24)
                u = g.createVariable("ub", "f8", ("time", "tile", "i", "j"), fill_value=-999.)
                u.units = "m s-1"
                for record in range(records):
                    data = self.data + record * 20
                    if record:
                        data[1, 1, 0] = -999.
                    u[record] = data

    def test_seams_masks_and_serial_parallel(self):
        for workers in (1, 2):
            dest = self.root / f"global-{workers}.nc"
            regrid(self.source, dest, workers, self.weights)
            with Dataset(dest) as out:
                self.assertEqual(out.experiment, "orientation")
                self.assertEqual(out.source_grid_file, "field/duogrid_C2.npz")
                g = out.groups["daily"]
                np.testing.assert_array_equal(g["grid_xt"][:], [60, 180, 300])
                np.testing.assert_array_equal(g["grid_yt_bnds"][:], [[-90, 0], [0, 90]])
                np.testing.assert_array_equal(g["time_bounds"][:], [[0, 86400], [86400, 172800]])
                np.testing.assert_array_equal(g["sample_count"][:], [24, 24])
                var = g["ub"]
                self.assertEqual(var.dimensions, ("time", "grid_yt", "grid_xt"))
                self.assertEqual(var.interp_method, "conserve_order1")
                self.assertEqual(var.units, "m s-1")
                self.assertEqual(out.groups["last_month"]["ub"].shape, (0, 2, 3))
                var.set_auto_mask(False)
                # (tile 1 i1 j2, tile 6 i1 j2) across a seam, then an
                # all-missing cell and a partial cell with its area renormalized.
                np.testing.assert_array_equal(var[0], [[331, 36, 81], [196, 289, 260]])
                np.testing.assert_array_equal(var[1], [[351, -999, 101], [216, 309, 504]])

    def test_failure_leaves_existing_output(self):
        dest = self.root / "previous.nc"
        dest.write_bytes(b"previous output")
        with Dataset(self.source, "a") as src:
            src.groups["daily"].createVariable("bad", "f8", ("time", "tile"))
        with self.assertRaisesRegex(ValueError, "Unexpected native"):
            regrid(self.source, dest, 2, self.weights)
        self.assertEqual(dest.read_bytes(), b"previous output")
        self.assertFalse(list(self.root.glob("*.tmp")))


if __name__ == "__main__":
    unittest.main()
