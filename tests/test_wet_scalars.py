"""Local coastal operators on synthetic padded blocks. No inter-tile exchange."""

import unittest

import jax
import jax.numpy as jnp
import numpy as np

from licom.initial.topography import build_topography
from licom.isopyc import isoflux, isopyc_mixing
from licom.isopyc.flux import _horizontal_flux, _vertical_flux
from licom.momentum.bclinic import _mass_flux, gradient
from licom.tracer.ocean_ts import advection_tracer


def _local(x, y):
    return x, y


def _case():
    # Unequal layer thicknesses cross all five reference pressure classes.
    z = -jnp.array([0., 50., 300., 800., 1600., 2200., 3000., 3800., 4800., 5900.])
    dz = -jnp.diff(z)
    nz = dz.size
    c = jnp.zeros((nz, 9)).at[:, 0].set(-.2).at[:, 1].set(780.)
    vertical = dict(zkp=z, zkt=(z[1:] + z[:-1]) / 2, dzp=dz, odzp=1 / dz,
                    c=c, to=jnp.linspace(20., 1., nz), so=jnp.zeros(nz))
    kmt = np.random.default_rng(4332).choice([0, 5, 6, 8, 9], size=(3, 10, 10))
    one = jnp.ones(kmt.shape)
    grid = {k: 40000. * one for k in ('b_dx', 'b_dy', 'c_dx', 'c_dy', 'd_dx', 'd_dy')}
    grid.update(rda=one / 40000.**2, rdx=one / 40000., rdy=one / 40000.,
                c_sina=one, d_sina=one, a_pt=jnp.stack((one, .5 * one), axis=-1))
    grid['b_pt'] = grid['a_pt']
    topo = build_topography(kmt, dz, grid['c_dx'], grid['d_dy'], lambda a: a,
                            lambda a, *args, **kwargs: a, wet_boundaries=True)
    rng = np.random.default_rng(202612)
    shape = topo['vit'].shape
    t = rng.uniform(-2, 25, shape)
    s = rng.uniform(-.002, .002, shape)
    # Deliberately pass nonzero velocities even at blocked interfaces.
    u, v = rng.uniform(-1, 1, (2, *shape))
    w = rng.uniform(-.002, .002, (shape[0], nz + 1, *shape[2:]))
    return topo, vertical, grid, t, s, u, v, w


@jax.jit
def _evaluate(fill, topo, vertical, grid, temp, salt, u, v, w):
    vit, kmt = topo['vit'], topo['kmt']
    t, s = (jnp.where(vit, field, fill) for field in (temp, salt))
    iso = isopyc_mixing(t, s, jnp.full_like(t[:, 0], 100.), 1.e-4 * vit[:, 1:],
                         topo, vertical, grid, sync=_local)
    eta = jnp.where(vit[:, 0], .01 * temp[:, 0], fill)
    gx, gy = gradient(eta, topo, grid)
    result = dict(eta=dict(dx=gx, dy=gy), mass=_mass_flux(eta, u[:, 0], v[:, 0], topo))
    for n, (key, field) in enumerate((('t', t), ('s', s)), 1):
        gx, gy = gradient(field, topo, grid)
        adv = advection_tracer(field, u, v, w, topo, vertical, grid, sync=_local)
        gm = isoflux(iso, t, s, jnp.zeros_like(t), n, topo, vertical, grid, sync=_local)
        result[key] = dict(dx=gx, dy=gy, advection=adv, gm=gm)
        result[key + '_flux'] = (_horizontal_flux(field, vit, kmt, iso, grid, -2),
                                 _horizontal_flux(field, vit, kmt, iso, grid, -1),
                                 _vertical_flux(field, vit, iso, grid))
    return result


class WetScalarTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        case = _case()
        cls.wet = np.asarray(case[0]['vit'], dtype=bool)
        cls.zero, cls.filled = (jax.device_get(_evaluate(fill, *case)) for fill in (0., 42.))

    def test_dry_values_do_not_change_wet_tendencies_or_gradients(self):
        for key in ('eta', 't', 's'):
            valid = self.wet[:, 0] if key == 'eta' else self.wet
            for name, a in self.zero[key].items():
                with self.subTest(field=key, operator=name):
                    b = self.filled[key][name]
                    self.assertTrue(np.isfinite(a[valid]).all())
                    self.assertTrue(np.any(a[valid] != 0))
                    np.testing.assert_array_equal(a[valid], b[valid])

    def test_mass_and_gm_fluxes_at_coasts_and_steps(self):
        for axis, i in ((-2, 0), (-1, 1)):
            # Face i lies between cells i-1 and i. Omit the uncomputed rim.
            for key in ('mass', 't_flux', 's_flux'):
                with self.subTest(field=key, axis=axis):
                    a, b = self.zero[key][i], self.filled[key][i]
                    wet = self.wet[:, 0] if key == 'mass' else self.wet
                    neighbor = np.roll(wet, 1, axis)
                    opened, wall = wet & neighbor, wet ^ neighbor
                    core = (..., slice(3, -3), slice(3, -3))
                    self.assertTrue(wall[core].any())
                    self.assertTrue(np.any(a[core][opened[core]] != 0))
                    np.testing.assert_array_equal(a[core], b[core])
                    np.testing.assert_array_equal(b[core][~opened[core]], 0.)

    def test_gm_bottom_flux(self):
        wet = self.wet
        bottom = wet[:, :-1] & ~wet[:, 1:]
        self.assertTrue(bottom.any())
        for key in ('t_flux', 's_flux'):
            with self.subTest(field=key):
                a, b = self.zero[key][-1], self.filled[key][-1]
                self.assertTrue(np.any(a[:, 1:-1][wet[:, 1:]] != 0))
                np.testing.assert_array_equal(a, b)
                np.testing.assert_array_equal(b[:, 1:-1][~wet[:, 1:]], 0.)
                np.testing.assert_array_equal(b[:, [0, -1]], 0.)


if __name__ == '__main__':
    unittest.main()
