"""Local checks of the second-order LICOM momentum viscosity."""
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from licom.operators.viscosity import momentum_viscosity


def plane(shape, dx=1., dy=1., cosine=0.):
    a = jnp.ones(shape)
    sine = np.sqrt(1 - cosine**2)
    # Staggered grid files can have an extra final row or column.
    b = jnp.pad(a, ((0, 0), (0, 1), (0, 1)), constant_values=jnp.nan)
    return dict(a_dx=a * dx, a_dy=a * dy, b_dx=b * dx, b_dy=b * dy,
                rdx=a / dx, rdy=a / dy, rdc=b[:, :, :-1] / (dx * dy * sine),
                rdd=b[:, :-1, :] / (dx * dy * sine), a_cosa=a * cosine, a_sina=a * sine)


class ViscosityTests(unittest.TestCase):
    def test_disabled_and_uniform(self):
        a = jnp.ones((2, 14, 17))
        # A disabled operator must have no dependencies on metric/edge fields.
        off = momentum_viscosity(a, a, *([None] * 6), {}, dtc=2400.)
        np.testing.assert_array_equal(off, 0.)
        for kmt in (None, a):
            with self.subTest(masked=kmt is not None):
                result = momentum_viscosity(
                    a, -2*a, a, -2*a, a**2, 3*a, 4*a, 5*a, plane(a.shape),
                    kmt=kmt, dtc=2400., div_r=1/108, vort_r=1/108)
                np.testing.assert_array_equal(result, 0.)

    def test_checkerboard_and_component_switches(self):
        shape = (1, 15, 17)
        i, j = np.indices(shape[-2:])
        wave = jnp.asarray(1. - 2. * ((i + j) % 2))[None]
        u, v = wave, -0.5 * wave
        dx, dy, dt = 2., 3., 4.
        grid = plane(shape, dx, dy)
        # The mixed derivative vanishes at Nyquist, while both pure
        # second differences have eigenvalue -4 (before metric scaling).
        for rd, rz in ((1., 0.), (0., 1.), (1., 1.), (0.25, 0.125)):
            with self.subTest(div=rd, vort=rz):
                fx, fy = momentum_viscosity(u, v, u, v, None, None, None, None, grid,
                                            dtc=dt, div_r=rd, vort_r=rz)
                scale = -4 * dx * dy / dt
                expected = np.zeros((2, *shape))
                expected[0, :, 3:-3, 3:-3] = scale * (rd/dx**2 + rz/dy**2) * u[:, 3:-3, 3:-3]
                expected[1, :, 3:-3, 3:-3] = scale * (rd/dy**2 + rz/dx**2) * v[:, 3:-3, 3:-3]
                np.testing.assert_allclose((fx, fy), expected, rtol=2e-6)
                self.assertLess(float(jnp.sum(u*fx + v*fy)), 0.)

    def test_oblique_wave_in_cartesian_coordinates(self):
        shape = (1, 16, 18)
        i, j = np.indices(shape[-2:])
        dx, dy, dt = 8., 11., 2.
        p, q = 3*np.pi/8, -5*np.pi/12
        wave = jnp.asarray(np.cos(p*i + q*j))[None]
        velocity = np.array([0.37, -0.81])
        hessian = np.array([[-4*np.sin(p/2)**2/dx**2, -np.sin(p)*np.sin(q)/(dx*dy)],
                            [-np.sin(p)*np.sin(q)/(dx*dy), -4*np.sin(q/2)**2/dy**2]])
        for c in (-0.6, 0.3):
            s = np.sqrt(1 - c*c)
            basis = np.array([[1., c], [0., s]])
            inv = np.linalg.inv(basis)
            physical = inv.T @ hessian @ inv
            u, v = (component * wave for component in basis.T @ velocity)
            ut, vt = (component * wave for component in s * inv @ velocity)
            grid = plane(shape, dx, dy, c)
            for rd, rz in ((1., 0.), (0., 1.), (0.25, 0.5)):
                with self.subTest(cosine=c, div=rd, vort=rz):
                    fx, fy = momentum_viscosity(u, v, ut, vt, None, None, None, None, grid,
                                                dtc=dt, div_r=rd, vort_r=rz)
                    rotation = np.trace(physical)*np.eye(2) - physical
                    force = dx * dy / dt * (rd*physical + rz*rotation) @ velocity
                    actual = np.stack((fx, (fy - c*fx) / s))
                    expected = force[:, None, None, None] * np.asarray(wave)
                    np.testing.assert_allclose(actual[..., 3:-3, 3:-3], expected[..., 3:-3, 3:-3],
                                               rtol=3e-6, atol=4e-7)
                    self.assertLess(force @ velocity, 0.)

    def test_jit_island_and_isolated_water_column(self):
        shape = (2, 15, 17)
        grid = plane(shape)
        # First tile has an island only at level two. On the second tile
        # the only water column has no open faces.
        kmt = jnp.zeros(shape, dtype=jnp.int32)
        kmt = kmt.at[0].set(2).at[0, 7, 8].set(1).at[1, 7, 8].set(2)
        a = jnp.zeros((2, 2, *shape[-2:]))
        i, j = jnp.indices(shape[-2:])
        # Four independently tagged edge slopes exercise both coastal
        # differences of each term. Interior centered values are all zero.
        args = (a, a, a, a, a + 3*i, a + 5*j, a + 7*i, a + 2*j, grid)
        compiled = jax.jit(momentum_viscosity, static_argnames=("dtc", "div_r", "vort_r"))
        for rd, rz in ((1., 0.), (0., 1.), (1., 0.5)):
            with self.subTest(div=rd, vort=rz):
                result = compiled(*args, kmt=kmt, dtc=1., div_r=rd, vort_r=rz)
                expected = np.zeros((2, *a.shape))
                for di in (-1, 1):
                    for dj in (-1, 1):
                        expected[:, 0, 1, 7+di, 8+dj] = (-2*di*rd + 7*dj*rz,
                                                         -3*dj*rd + 5*di*rz)
                np.testing.assert_array_equal(result, expected)

    def test_shared_coefficient_and_closed_faces(self):
        shape = (1, 13, 14)
        grid = plane(shape)
        left, right = (0, 5, 6), (0, 6, 6)
        kmt = jnp.zeros(shape, dtype=jnp.int32).at[left].set(1).at[right].set(1)
        # Two adjacent wet cells have different metrics. The acceleration
        # on each side must use the same stress, even with arbitrary dry data.
        grid["rdx"] = grid["rdx"].at[right].set(0.5)
        grid["a_dy"] = grid["a_dy"].at[left].set(3.)
        grid["rdc"] = grid["rdc"].at[right].set(0.25)
        a = jnp.zeros(shape)
        ut = jnp.full(shape, 1e6).at[left].set(2.).at[right].set(-1.)
        fx, fy = momentum_viscosity(a, a, ut, a, a, a, a, a, grid,
                                    kmt=kmt, dtc=2., div_r=0.5)
        stress = 0.5 * (0.25 + 0.5) * (-1. - 3.*2.) * 0.25
        expected = a.at[left].set(stress).at[right].set(-0.5 * stress)
        np.testing.assert_array_equal(fx, expected)
        np.testing.assert_array_equal(fy, 0.)


if __name__ == "__main__":
    unittest.main()
