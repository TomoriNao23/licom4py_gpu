"""Check cubed-sphere interpolation and vertex extension on one CPU device."""
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from licom.kernel.cube import cube_rmp


class CubeRemapTests(unittest.TestCase):
    def test_three_complete_faces(self):
        self.check_layout(parts=1, faces=3)

    def test_three_by_three_partitions(self):
        self.check_layout(3)

    def check_layout(self, parts, faces=1, height=11, width=13):
        h = 3
        row, col = np.indices((height, width))
        surface = (100 * row**2 + col**2).astype(np.float32)
        channels = np.stack((surface, 3 - 2 * surface))
        fields = np.stack([channels + 17 * face for face in range(faces)])
        row_index = (2 * row + col) % (height - 1)
        col_index = (3 * col + row) % (width - 1)
        weight = (((row + 2 * col) % 3 + 1) / 4).astype(np.float32)
        coef = np.stack((weight, 1 - weight), axis=-1)

        weights = np.broadcast_to(coef, (faces,) + coef.shape)
        rows = np.broadcast_to(row_index, (faces,) + row_index.shape)
        cols = np.broadcast_to(col_index, (faces,) + col_index.shape)

        def remap(tile_fields):
            return cube_rmp(tile_fields, weights, rows, cols, parts, parts)

        # Named vmaps supply the logical x/y indices for all partitions on one CPU.
        mapped = jax.vmap(jax.vmap(remap, axis_name="y"), axis_name="x")
        with jax.default_device(jax.devices("cpu")[0]):
            actual = np.asarray(mapped(jnp.broadcast_to(fields, (parts, parts) + fields.shape)))

        for x, y in np.ndindex(parts, parts):
            expected = fields.copy()
            for j, i in np.ndindex(height, width):
                x_halo = i < h or i >= width - h
                y_halo = j < h or j >= height - h
                on_x_face = (x == 0 and i < h) or (x == parts - 1 and i >= width - h)
                on_y_face = (y == 0 and j < h) or (y == parts - 1 and j >= height - h)
                jj = j
                if x_halo and y_halo:
                    if not (on_x_face and on_y_face):
                        continue
                    # A physical vertex repeats the nearest remapped west/east row.
                    jj = h if j < h else height - h - 1
                if on_x_face:
                    k = row_index[jj, i]
                    lo, hi = fields[..., k, i], fields[..., k + 1, i]
                elif on_y_face:
                    k = col_index[j, i]
                    lo, hi = fields[..., j, k], fields[..., j, k + 1]
                else:
                    continue
                w = weight[jj, i]
                expected[..., j, i] = w * lo + (1 - w) * hi
            with self.subTest(x=x, y=y):
                np.testing.assert_array_equal(actual[x, y], expected)


if __name__ == "__main__":
    unittest.main()
