"""Independent column and face identities for the LICOM4 GM transport."""

import unittest

import jax
import jax.numpy as jnp
import numpy as np

from licom.isopyc.flux import isoadv, isoflux


def _identity(x, y):
    return x, y


class IsopycnalFluxTests(unittest.TestCase):
    def setUp(self):
        tile = jnp.ones((1, 12, 12))
        self.tracer = jnp.ones((1, 6, 12, 12))
        faces = jnp.zeros((1, 7, 12, 12))
        self.grid = {key: tile for key in ("c_dx", "c_dy", "d_dx", "d_dy", "c_sina",
                                          "d_sina", "rda")}
        self.topo = dict(kmt=jnp.full(tile.shape, 6, jnp.int32), vit=self.tracer)
        self.vertical = dict(dzp=jnp.ones(6), zkp=-jnp.arange(7.))
        self.iso = dict(
            k1=faces, k2=faces, k3=jnp.zeros((1, 3, 7, 12, 12)),
            tmask=self.tracer, ahisop=tile, athkdf=self.tracer*1000,
            dzr=jnp.ones(6), dzw=jnp.ones(7), dzwr=jnp.ones(7), iso_bf=True,
            adv_vetiso=0*self.tracer, adv_vntiso=0*self.tracer, adv_vbtiso=faces,
        )

    def test_stratification_and_shallow_bottom(self):
        amld = jnp.full((1, 12, 12), 2.)
        # k=2 is at the mixed-layer depth. k=3 is the first deeper interface.
        rict = self.tracer[:, :-1] * jnp.array([0., 0.5, 1., 0.125, 4.])[:, None, None]
        self.topo["kmt"] = self.topo["kmt"].at[:, 4, 5].set(5)
        wet = self.tracer.at[:, -1, 4, 5].set(0.)
        self.topo["vit"] = self.iso["tmask"] = wet
        out = isoadv(self.iso, amld, rict, self.topo, self.vertical, self.grid, sync=_identity)
        np.testing.assert_array_equal(out["athkdf"][0, :, 5, 5], [2000,1000,2000,500,2000,1000])
        np.testing.assert_array_equal(out["athkdf"][0, :, 4, 5], [2000,2000,2000,2000,0,1000])
        np.testing.assert_array_equal(out["athkdf_param"][0, :, 4, 5], [1,1,1,1,1,0])

    def test_face_sync_and_bottom_closure(self):
        def inject(x, y):
            return x.at[..., 5, 5].add(2.), y

        self.iso.update(k1=self.iso["k1"]+jnp.arange(7.)[:, None, None], iso_bf=False)
        fn = jax.jit(lambda iso: isoadv(iso, self.tracer[:, 0], self.tracer[:, :-1],
                                       self.topo, self.vertical, self.grid, sync=inject))
        out = fn(self.iso)
        np.testing.assert_array_equal(out["athkdf"], 500.)
        np.testing.assert_array_equal(out["adv_vetiso"][0, :, 4, 5], [750,500,500,500,500,-2750])
        np.testing.assert_array_equal(out["adv_vntiso"], 0.)
        np.testing.assert_array_equal(out["adv_vbtiso"][0, :, 4, 5], [0,2,4,6,8,10,0])
        np.testing.assert_array_equal(out["adv_vbtiso"][0, :, 5, 5], [0,-2,-4,-6,-8,-10,0])

    def test_selection_metric_and_tendency(self):
        i = jnp.arange(12.)[:, None]
        j = jnp.arange(12.)[None, :]
        t = self.tracer * (i**2 + j**2)
        s = self.tracer * j
        base = 4*self.tracer
        fn = jax.jit(lambda n, grid: isoflux(self.iso, t, s, base, n, self.topo,
                                            self.vertical, grid, sync=_identity))
        temp = fn(1, self.grid)
        np.testing.assert_array_equal(temp[..., 2:-2, 2:-2], 6.)
        np.testing.assert_array_equal(temp[..., :2, :], 4.)
        self.grid["d_dx"] = self.grid["d_dx"] * (j+1)**2
        np.testing.assert_array_equal(fn(2, self.grid)[..., 5, 5], 4 + 0.5*(36-25))

    def test_vertical_cross_term_uses_next_interface(self):
        field = self.tracer * jnp.arange(12.)[:, None]
        self.iso["k3"] = self.iso["k3"].at[:, 0].set(jnp.arange(7.)[:, None, None])
        tf = isoflux(self.iso, field, field, 0*field, 1, self.topo, self.vertical,
                     self.grid, sync=_identity)
        np.testing.assert_array_equal(tf[0, :, 5, 5], [-1, -0.5, -0.5, -0.5, 2.5, 0])
        np.testing.assert_array_equal(tf[0, :, 5, 5].sum(), 0.)


if __name__ == "__main__":
    unittest.main()
