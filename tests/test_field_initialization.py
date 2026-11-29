"""Regression for padded sharded constant fields and independent momentum storage."""
import unittest
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh

from licom.datatype import MomentumData
from licom.duogrid import Dg
from licom.kernel import Global2Local


class FieldInitializationTests(unittest.TestCase):
    def test_eager_momentum_fields_and_depth_values(self):
        mesh = Mesh(np.asarray(jax.local_devices()[:1]).reshape(1, 1, 1), ("tile", "x", "y"))
        with patch.multiple(
            Global2Local, mesh=mesh, ntile=6, halo=3, nx_local=8, ny_local=8,
            nx=8, ny=8, npz=5, dtype=jnp.float32,
        ):
            fields = MomentumData()

            class Grid(Dg):
                pass

            Grid._ocean_depth()

        for name in ("ua", "va", "uap", "vap", "w"):
            self.assertIn(name, vars(fields))
            field = getattr(fields, name)
            levels = 6 if name == "w" else 5
            self.assertEqual(field.shape, (6, levels, 14, 14))
            self.assertEqual(field.sharding.mesh, mesh)
            np.testing.assert_array_equal(np.asarray(field), 0)

        fields.ua = fields.ua.at[0, 0, 0, 0].set(3)
        self.assertEqual(float(fields.ua.sum()), 3.0)
        donated = jax.jit(lambda x: x + 1, donate_argnums=(0,))(fields.uap)
        donated.block_until_ready()
        for name in ("va", "vap", "w"):
            self.assertEqual(float(getattr(fields, name).sum()), 0.0)

        for field, value in ((Grid.vit, 1), (Grid.kmt, 30), (Grid.dzph, 5600)):
            np.testing.assert_array_equal(np.asarray(field), value)
        self.assertIs(Grid.dzph_x, Grid.dzph)
        self.assertIs(Grid.dzph_y, Grid.dzph)


if __name__ == "__main__":
    unittest.main()
