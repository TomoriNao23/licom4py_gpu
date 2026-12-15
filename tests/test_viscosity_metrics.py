"""Geometry checks on a nonuniform gnomonic face independent of the model data."""
import io
import unittest

import numpy as np

from licom.duogrid.viscosity_metrics import viscosity_metrics


R = 6_371_200.


def _points(x, y):
    """Gnomonic plane (1,x,y), with one extra row and column at B."""
    xx, yy = np.meshgrid(x, y, indexing="ij")
    lon = np.arctan(xx)
    lat = np.arctan2(yy, np.sqrt(1 + xx**2))
    return np.stack((lon, lat), axis=-1)[None]


def _area(x, y):
    # Analytic integral of R^2 / (1 + x^2 + y^2)^(3/2) over a rectangle.
    xx, yy = np.meshgrid(x, y, indexing="ij")
    primitive = np.arctan2(xx * yy, np.sqrt(1 + xx**2 + yy**2))
    return R**2 * np.diff(np.diff(primitive, axis=0), axis=1)


def _length(x, y):
    return R * np.diff(np.arctan(x[:, None] / np.sqrt(1 + y[None, :]**2)), axis=0)


class MetricTests(unittest.TestCase):
    def setUp(self):
        # Use unequal increments and off-centre A points to expose shifts,
        # axis swaps and arithmetic averaging of cell lengths or areas.
        xb = self.xb = np.tan(np.linspace(-.71, .74, 20))
        yb = self.yb = np.tan(np.linspace(-.92, .35, 18))
        xa = self.xa = xb[:-1] + .42 * np.diff(xb)
        ya = self.ya = yb[:-1] + .63 * np.diff(yb)
        self.grid = dict(
            a_pt=_points(xa, ya), b_pt=_points(xb, yb),
            a_dx=_length(xb, ya)[None], a_dy=_length(yb, xa).T[None],
            a_cosa=np.zeros((1, len(xa), len(ya))),
        )

    def test_exact_staggered_geometry(self):
        for trim in (False, True):
            with self.subTest(trim=trim):
                grid = self.grid.copy()
                if trim:
                    grid["b_pt"] = grid["b_pt"][:, :-1, :-1]
                fields = viscosity_metrics(grid)
                for field in fields.values():
                    self.assertEqual(field.shape, grid["a_dx"].shape)
                    self.assertTrue(np.all(np.isfinite(field)))
                    self.assertTrue(field.flags.c_contiguous)
                c = fields["rdc"][0, 3:-2, 3:-3]
                d = fields["rdd"][0, 3:-3, 3:-2]
                bx = fields["b_dx"][0, 3:-2, 3:-2]
                by = fields["b_dy"][0, 3:-2, 3:-2]
                expected_c = _area(self.xa[2:-2], self.yb[3:-3])
                expected_d = _area(self.xb[3:-3], self.ya[2:-2])
                np.testing.assert_allclose(c, 1 / expected_c, rtol=2e-13)
                np.testing.assert_allclose(d, 1 / expected_d, rtol=2e-13)
                np.testing.assert_allclose(bx, _length(self.xa[2:-2], self.yb[3:-3]), rtol=2e-13)
                np.testing.assert_allclose(by, _length(self.ya[2:-2], self.xb[3:-3]).T, rtol=2e-13)

    def test_use_supplied_metrics_and_trim_only_last_row_and_column(self):
        shape = self.grid["a_dx"].shape
        gct = np.broadcast_to(np.array([[2., -.5], [-.5, 2.]]), shape + (2, 2))
        inputs = dict(rdx=1/self.grid["a_dx"], rdy=1/self.grid["a_dy"], a_gct=gct)
        trimmed = np.arange(np.prod(shape)).reshape(shape) + 1.
        for key in ("rdc", "rdd", "b_dx", "b_dy"):
            inputs[key] = np.pad(trimmed, ((0, 0), (0, 1), (0, 1)), constant_values=np.nan)
        stream = io.BytesIO()
        np.savez(stream, **inputs)
        stream.seek(0)
        with np.load(stream) as data:
            fields = viscosity_metrics(data)
        for key in ("rdc", "rdd", "b_dx", "b_dy"):
            np.testing.assert_array_equal(fields[key], trimmed)
        for key in ("a_dx", "a_dy"):
            np.testing.assert_allclose(fields[key], self.grid[key], rtol=1e-15)
        np.testing.assert_array_equal(fields["a_cosa"], .25)

    def test_reject_incomplete_or_degenerate_grid(self):
        grid = self.grid.copy()
        del grid["b_pt"]
        with self.assertRaisesRegex(ValueError, "Regenerate.*b_pt"):
            viscosity_metrics(grid)
        grid["b_pt"] = np.zeros_like(self.grid["b_pt"])
        with self.assertRaisesRegex(ValueError, "Degenerate"):
            viscosity_metrics(grid)
        grid = self.grid.copy()
        grid["rdc"] = np.zeros_like(grid["a_dx"])
        with self.assertRaisesRegex(ValueError, "rdc"):
            viscosity_metrics(grid)


if __name__ == "__main__":
    unittest.main()
