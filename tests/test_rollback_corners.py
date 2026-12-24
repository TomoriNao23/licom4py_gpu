"""Full-rollback scalar corners and the external LMARS height correction."""
import unittest
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from licom.constants import GRAVITY
from licom.initial.ocean import exchanges
from licom.kernel.cube import Communication, cube_rmp
from licom.momentum.historical import _old_velocity

if __package__:
    from .test_ocean_halo import DTYPE, TOL, geometry, one_partition
else:
    from test_ocean_halo import DTYPE, TOL, geometry, one_partition


def southwest():
    """C192 face 4, day 180. Incoming strips and coefficients before remapping."""
    coef, loc, corners = geometry(1)
    x, y, wx, wy = corners = tuple(a.copy() for a in corners)
    for k in range(3):
        x[0, k, k] = y[0, k, k] = k + np.arange(-1, 3)
        wx[0, k, k] = wy[0, k, k] = [4., -6., 4., -1.]
    wx[0, 2, 2] = [4.005171391494898, -6.011537005978826,
                    4.00869576067296, -1.002330146189031]
    wy[0, 2, 2] = [4.005171391491899, -6.0115370059525075,
                    4.008695760639796, -1.002330146179188]
    coef[0, 3:7, 2, 0] = [.5011589686854822, .5035279140996101,
                          .5059781917594383, .508509390364794]
    coef[0, 2, 3:7, 0] = [.5011589686873062, .503527914104035,
                          .5059781917616238, .5085093903647216]
    coef[..., 1] = 1. - coef[..., 0]
    a = np.full((1, 18, 18), 17., dtype=DTYPE)
    m = np.ones_like(a)
    a[0, 3:8, 2] = [0., 0., 21.884545750421402, 22.035941076068184, 22.063428531114667]
    a[0, 2, 3:8] = [0., 0., 19.85069825245433, 0., 0.]
    m[0, 3:8, 2] = [0, 0, 1, 1, 1]
    m[0, 2, 3:8] = [0, 0, 1, 0, 0]
    return coef, loc, corners, a, m


class RollbackCorners(unittest.TestCase):
    def test_c192_day180(self):
        coef, loc, corners, a, wet = southwest()

        def replay(field, mask):
            def remap(**kwargs):
                return cube_rmp(field, coef, loc, loc, 1, 1, mask=mask, corners=corners, **kwargs)
            return remap(), remap(corner_mask=mask)

        old, new = one_partition(replay, a, wet)
        np.testing.assert_allclose(old[0, 2, 2], -52.695038334735116, rtol=TOL)
        np.testing.assert_allclose(new[0, 3:7, 2], [0., 21.884545750421402,
                                   21.959338342956595, 22.0494509021063], rtol=TOL)
        np.testing.assert_allclose(new[0, 2, 3:7], [0., 19.85069825245433,
                                   19.85069825245433, 0.], rtol=TOL)
        self.assertEqual(new[0, 2, 2], 0.)

    def test_nearest_wet_donors_and_tangent(self):
        coef, loc, corners, a, wet = southwest()
        a = np.repeat(a[:, None], 3, axis=1)
        wet = np.repeat(wet[:, None], 3, axis=1)
        a[0, :, 3, 2] = 12.
        a[0, :, 2, 3] = 22.
        wet[0, 1:, 3, 2] = 1
        wet[0, 2, 2, 3] = 1
        # A separate, partially wet pair feeds the second diagonal.
        a[0, :, 3:5, 1] = [200., 8.]
        wet[0, :, 3, 1] = 0
        a[0, :, 1, 3:5] = 18.

        def apply(field, mask):
            def remap(v):
                return cube_rmp(v, coef, loc, loc, 1, 1, mask=mask, corners=corners,
                                corner_mask=mask)
            seed = jnp.zeros_like(field).at[..., 3, 2].set(1.)
            return jax.jvp(remap, (field,), (seed,))

        out, tangent = one_partition(apply, np.stack((a, 2*a), axis=1), wet)
        np.testing.assert_allclose(out[0, ..., 2, 2], [[0., 12., 17.], [0., 24., 34.]], rtol=TOL)
        np.testing.assert_allclose(tangent[0, 0, :, 2, 2], [0., 1., .5], atol=TOL)
        np.testing.assert_allclose(out[0, 0, :, 2, 1], 8., rtol=TOL)
        np.testing.assert_allclose(out[0, 0, :, 1, 1], 13., rtol=TOL)

    def test_only_vertices_change(self):
        coef, loc, corners = geometry(2)
        rng = np.random.default_rng(180)
        a = rng.normal(size=(2, 3, 18, 18)).astype(DTYPE)
        wet = rng.integers(0, 2, size=a.shape).astype(DTYPE)
        wet[:, 0] = 1
        wet[:, 2] = 0
        grid = dict(k2e_coef=coef, k2e_loc_i=loc, k2e_loc_j=loc, a_sina=wet[:, 0])
        for key, table in zip(('loc_corner_x', 'loc_corner_y', 'coef_corner_x', 'coef_corner_y'),
                              corners):
            grid['k2e_' + key] = table

        def compare(field, mask):
            topo = dict(mask=mask, vit=mask)
            old, _ = exchanges(grid, topo=topo)
            new, _ = exchanges(grid, topo=topo, wet_corners=True)
            reference = cube_rmp(field, coef, loc, loc, 1, 1, wet_mask=mask, corners=corners)
            return old(field), new(field), old(field, mask), new(field, mask), reference

        with patch.object(Communication, 'update_domain', side_effect=lambda x: x):
            cold, cold_new, masked, masked_new, reference = one_partition(compare, a, wet)
        halo = np.ones(18, dtype=bool)
        halo[3:-3] = False
        vertex = halo[:, None] & halo[None, :]
        for old, new in ((cold, cold_new), (masked, masked_new)):
            self.assertEqual(new[..., ~vertex].tobytes(), old[..., ~vertex].tobytes())
            np.testing.assert_allclose(new[..., vertex], reference[..., vertex], rtol=TOL, atol=TOL)
            np.testing.assert_allclose(new[:, 0], old[:, 0], rtol=TOL, atol=TOL)
            np.testing.assert_array_equal(new[:, 2, vertex], 0.)

    def test_lmars_elevation_includes_gravity_once(self):
        one = jnp.ones((1, 15, 15), dtype=DTYPE)
        zero = jnp.zeros_like(one)
        metric = jnp.broadcast_to(jnp.eye(2, dtype=DTYPE), one.shape + (2, 2))
        depth = 5600. * one
        topo = dict(vit=one[:, None], dzph=depth, ohbt_x=1/depth, ohbt_y=1/depth)
        for point, component in (((0, 6, 7), 2), ((0, 7, 6), 5)):
            # At face (7, 7) the two reconstructions of the 3 m impulse
            # differ by 3 * (47 - 27) / 60 = 1 m. Celerity is 100 m/s.
            h = zero.at[point].set(3.)
            edges = _old_velocity(zero, zero, h, metric, one, topo, sync=lambda u, v: (u, v),
                                  celerity=(100.*one, 100.*one))
            np.testing.assert_allclose(edges[component][0, 7, 7], GRAVITY / 200., rtol=TOL)


if __name__ == '__main__':
    unittest.main()
