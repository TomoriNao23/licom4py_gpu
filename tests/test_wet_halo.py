"""Coastal interpolation on the cubed sphere, with two-stage vertex stencils."""
import unittest
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from licom.kernel.cube import Communication, cube_rmp, ext_scalar, ext_vector

if __package__:
    from .test_ocean_halo import DTYPE, TOL, geometry, one_partition, periodic_exchange
else:
    from test_ocean_halo import DTYPE, TOL, geometry, one_partition, periodic_exchange


class WetHaloTests(unittest.TestCase):
    def test_packed_scalars_full_wet_one_wet_and_dry(self):
        coef, loc, corners = geometry(2)
        rng = np.random.default_rng(16)
        raw = rng.normal(size=(2, 2, 4, 18, 18)).astype(DTYPE)
        wet = np.ones_like(raw[:, 0], dtype=bool)
        wet[:, 1, 3, :] = False
        wet[:, 2, 4, :] = False
        wet[:, 3] = False

        def apply(a, m):
            ref = cube_rmp(a[:, :, 0], coef, loc, loc, 1, 1, corners=corners)
            values = jnp.where(m[:, None], a, jnp.nan)
            out = ext_scalar(values, coef, loc, loc, 1, 1, corners=corners, wet_mask=m)
            return ref, out

        with patch.object(Communication, "update_domain", side_effect=lambda a: a) as exchange:
            ref, out = one_partition(apply, raw, wet)
            exchange.assert_called_once()
        np.testing.assert_allclose(out[:, :, 0], ref, rtol=TOL, atol=TOL)
        np.testing.assert_array_equal(out[:, :, 1, 3, :3], raw[:, :, 1, 4, :3])
        np.testing.assert_array_equal(out[:, :, 2, 3, :3], raw[:, :, 2, 3, :3])
        halo = np.ones((18, 18), dtype=bool)
        halo[3:-3, 3:-3] = False
        np.testing.assert_array_equal(out[:, :, 3, halo], 0)
        self.assertTrue(np.isfinite(out[..., halo]).all())

    def test_corner_never_skips_an_unsupported_sample(self):
        coef, loc, corners = geometry(1)
        loc = loc.copy()
        loc[0, 2, 0] = 4
        field = np.full((1, 2, 18, 18), np.nan, dtype=DTYPE)
        # Both levels have an offshore donor two samples away. Only the
        # first level has a directly adjacent source in the corner patch.
        field[:, :, 5, 0] = 100
        field[:, 0, 3, 0] = 7

        def apply(a):
            return cube_rmp(a, coef, loc, loc, 1, 1, corners=corners, wet_mask=jnp.isfinite(a))

        out = one_partition(apply, field)
        np.testing.assert_array_equal(out[0, :, 2, 0], [100, 100])
        np.testing.assert_array_equal(out[0, :, 1, 0], [7, 0])
        np.testing.assert_array_equal(out[0, :, 0, 0], [7, 0])

    def test_constant_geographic_vector_is_not_damped_by_land(self):
        coef, loc, corners = geometry(2)
        rng = np.random.default_rng(17)
        angle = rng.uniform(-np.pi, np.pi, loc.shape)
        c, s = np.cos(angle), np.sin(angle)
        c2l = np.stack((c, -s, s, c), axis=-1).reshape(*loc.shape, 2, 2).astype(DTYPE)
        l2c = c2l.swapaxes(-1, -2)
        inner = np.zeros_like(loc, dtype=DTYPE)
        inner[:, 3:-3, 3:-3] = 1
        # Each pair contains exactly one wet contributor on the first
        # level. Dry values, including unused input halos, are poisoned.
        wet = (np.indices(loc.shape).sum(axis=0) % 2 == 0) & (inner == 1)
        wet = np.stack((wet, np.zeros_like(wet)), axis=1)
        east = l2c[..., :, 0]
        uv = np.where(wet[..., None], east[:, None], np.nan)

        def apply(a, m):
            return ext_vector(a[..., 0], a[..., 1], coef, loc, loc, c2l, l2c, inner, 1-inner,
                              1, 1, corners=corners, wet_mask=periodic_exchange(m))

        with patch.object(Communication, "update_domain", side_effect=periodic_exchange) as exchange:
            out = np.stack(one_partition(apply, uv, wet), axis=-1)
            exchange.assert_called_once()
        np.testing.assert_allclose(out[:, 0][inner == 0], east[inner == 0], atol=TOL, rtol=TOL)
        np.testing.assert_array_equal(out[:, 1][inner == 0], 0)
        np.testing.assert_array_equal(out[wet], uv[wet])

    def test_partition_corners_match_whole_face(self):
        coef, loc, corners = geometry(2)
        rng = np.random.default_rng(18)
        field = rng.normal(size=(2, 18, 18)).astype(DTYPE)
        wet = rng.integers(0, 2, size=field.shape, dtype=np.int32)

        def full(a, m):
            return cube_rmp(a, coef, loc, loc, 1, 1, corners=corners, wet_mask=m)

        def part(a, m, c, indices):
            i = indices - jax.lax.axis_index("y") * 4
            j = indices - jax.lax.axis_index("x") * 4
            return cube_rmp(a, c, i, j, 3, 3, corners=corners, wet_mask=m)

        def split(a):
            return np.array([[a[:, 4*y:4*y+10, 4*x:4*x+10] for y in range(3)] for x in range(3)])

        expected = split(one_partition(full, field, wet))
        mapped = jax.vmap(jax.vmap(part, axis_name="y"), axis_name="x")
        actual = np.asarray(jax.jit(mapped)(split(field), split(wet), split(coef), split(loc)))
        # Internal ghosts await the relay after cube_rmp. Check all owned
        # cells and the physical boundaries adjacent to each partition.
        i, j = np.indices((10, 10))
        for x, y in np.ndindex(3, 3):
            use_i = ((i >= 3) | (y == 0)) & ((i < 7) | (y == 2))
            use_j = ((j >= 3) | (x == 0)) & ((j < 7) | (x == 2))
            keep = use_i & use_j
            np.testing.assert_allclose(actual[x, y, :, keep], expected[x, y, :, keep],
                                       rtol=TOL, atol=TOL)


if __name__ == "__main__":
    unittest.main()
