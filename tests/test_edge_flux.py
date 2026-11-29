"""Check the edge velocities and mass fluxes against a NumPy five-point stencil."""
import unittest

import jax
import jax.numpy as jnp
import numpy as np

import licom.initial  # Load the initial and momentum packages in the model's import order.
from licom.momentum.barotr_pure import _add_edge_band, flux_calculation, get_vel_vis_2d


def reference(h, velocity, speed, depth, axis):
    # Move the tested direction to the last axis so x and y share one stencil.
    flux = np.moveaxis(depth * velocity, axis, -1).copy()
    h, velocity, speed = (np.moveaxis(a, axis, -1) for a in (h, velocity, speed))
    window = np.lib.stride_tricks.sliding_window_view(h, 5, axis=-1)
    weights = np.array([2, -13, 47, 27, -3], dtype=h.dtype) / 60
    forward, backward = np.zeros_like(h), np.zeros_like(h)
    forward[..., 2:-2] = window @ weights
    backward[..., 2:-2] = window @ weights[::-1]

    viscous = velocity.copy()
    viscous[..., 3:-2] += 4.9 / speed[..., 3:-2] * (forward[..., 2:-3] - backward[..., 3:-2])
    wind = velocity[..., 1:]
    flux[..., 1:] += wind * np.where(wind > 0, forward[..., :-1], backward[..., 1:])
    return viscous, flux


class EdgeFluxTests(unittest.TestCase):
    def test_edge_band_uses_the_local_axis_length(self):
        for axis in (1, 2):
            for length, expected in ((389, "scatter-add"), (390, "concatenate")):
                for start, tail in ((1, 0), (3, 2)):
                    with self.subTest(axis=axis, length=length, start=start):
                        shape = [1, 7, 7]
                        shape[axis] = length
                        update_shape = shape.copy()
                        update_shape[axis] -= start + tail
                        def update(field, correction):
                            return _add_edge_band(field, correction, axis=axis, start=start)

                        graph = jax.make_jaxpr(update)(
                            jax.ShapeDtypeStruct(shape, jnp.float32),
                            jax.ShapeDtypeStruct(update_shape, jnp.float32),
                        )
                        ops = {eqn.primitive.name for eqn in graph.jaxpr.eqns}
                        self.assertEqual(ops.intersection({"scatter-add", "concatenate"}), {expected})

    def test_flux_and_velocity_edges(self):
        dtype = np.float64 if jax.config.x64_enabled else np.float32
        tol = 32 * np.finfo(dtype).eps
        rng = np.random.default_rng(54)
        # The rectangular cases straddle the 384-cell threshold on one axis only.
        for shape in ((1, 6, 8), (3, 13, 9), (1, 389, 9), (1, 390, 9), (1, 9, 390)):
            h = rng.normal(size=shape).astype(dtype)
            cx, cy = rng.uniform(10, 30, size=(2, *shape)).astype(dtype)
            winds = np.array([-1.25, -0.0, 0.0, 2.25], dtype=dtype)
            phase = np.indices(shape).sum(axis=0)
            u, v = winds[phase % 4], winds[(phase + 2) % 4]
            viscous = get_vel_vis_2d(*(jnp.asarray(a) for a in (cx, cy, h, u, v)))
            for uniform in (True, False):
                with self.subTest(shape=shape, uniform=uniform):
                    if uniform:
                        dx, dy = dtype(7), dtype(13)
                    else:
                        dx, dy = rng.uniform(4, 16, size=(2, *shape)).astype(dtype)
                    fluxes = flux_calculation(*(jnp.asarray(a) for a in (h, u, v, dx, dy)))
                    for axis, vel, speed, depth in ((1, u, cx, dx), (2, v, cy, dy)):
                        expected_viscosity, expected_flux = reference(h, vel, speed, depth, axis)
                        direction = axis - 1
                        for result, wanted, outer in (
                            (viscous[direction], expected_viscosity, [0, 1, 2, -2, -1]),
                            (fluxes[direction], expected_flux, [0]),
                        ):
                            actual = np.moveaxis(np.asarray(result), axis, -1)
                            np.testing.assert_allclose(actual, wanted, rtol=tol, atol=tol)
                            # The untouched outer strips retain their original bits, including signed zeros.
                            self.assertEqual(actual[..., outer].tobytes(), wanted[..., outer].tobytes())


if __name__ == '__main__':
    unittest.main()
