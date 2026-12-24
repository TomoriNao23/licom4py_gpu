"""LICOM4 ocean halo tests. Set LICOM4_EXTEND_SOURCE to duogrid_extend_var.F90
to also compile and compare the original scalar and vector routines. Set
JAX_NUM_CPU_DEVICES=9 to check five distributed CPU layouts against one rank,
or 54 to also cover a dedicated device per 2x2 and 3x3 face partition.
"""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from licom.kernel.cube import Communication, cube_rmp, ext_scalar, ext_vector


DTYPE = np.float64 if jax.config.x64_enabled else np.float32
TOL = 32 * np.finfo(DTYPE).eps


def geometry(faces, n=12):
    """Two-point edge and four-point diagonal stencils on an n by n face."""
    i, j = np.indices((n + 6, n + 6), dtype=np.int32)
    di = np.maximum(3 - i, i - n - 2)
    dj = np.maximum(3 - j, j - n - 2)
    loc = np.where(di < dj, i, j).clip(3, n + 1)
    loc = np.broadcast_to(loc, (faces, *loc.shape))
    w = ((i + j + np.arange(faces)[:, None, None]) % 3 + 1).astype(DTYPE) / 4
    coef = np.stack((w, 1 - w), axis=-1)
    # Each diagonal stencil skips its target and includes both off-diagonal
    # points and remapped edge points. Locations use Fortran coordinates.
    points = np.arange(-2, 3)
    low = np.stack([points[points != p] for p in points[:3]])
    locations = np.concatenate((low, n + 1 - low[::-1]))
    shape = (faces, 6, 6, 4)
    corners = (
        np.broadcast_to(locations[:, None, :], shape).astype(np.int32),
        np.broadcast_to(locations[None, :, :], shape).astype(np.int32),
        np.broadcast_to(np.array([1, 3, 5, -1], dtype=DTYPE) / 8, shape),
        np.broadcast_to(np.array([2, -1, 4, 3], dtype=DTYPE) / 8, shape),
    )
    return coef, loc, corners


def one_partition(fn, *args):
    mapped = jax.vmap(jax.vmap(fn, axis_name="y"), axis_name="x")
    result = jax.jit(mapped)(*(a[None, None] for a in args))
    return jax.tree.map(lambda a: np.asarray(a[0, 0]), result)


def periodic_exchange(a):
    return jnp.pad(a[..., 3:-3, 3:-3], [(0, 0)] * (a.ndim - 2) + [(3, 3)] * 2,
                   mode="wrap")


class OceanHaloTests(unittest.TestCase):
    def test_masked_packed_tracers(self):
        coef, loc, _ = geometry(3)
        a = np.arange(3 * 2 * 4 * 18 * 18, dtype=DTYPE).reshape(3, 2, 4, 18, 18)
        wet = np.zeros((3, 4, 18, 18), dtype=DTYPE)
        wet[:, 0, 3, :] = 1
        wet[:, 1, 4, :] = 1
        wet[:, 2, :, :] = 1e-12

        def remap(field, mask):
            return ext_scalar(field, coef, loc, loc, 1, 1, mask=mask)

        with patch.object(Communication, "update_domain", side_effect=lambda x: x) as exchange:
            actual = one_partition(remap, a, wet)
            exchange.assert_called_once()
        # First or second wet, tiny denominator, and both dry, respectively.
        np.testing.assert_array_equal(actual[:, :, 0, 3, :3], a[:, :, 0, 3, :3])
        np.testing.assert_array_equal(actual[:, :, 1, 3, :3], a[:, :, 1, 4, :3])
        np.testing.assert_array_equal(actual[:, :, 2:, 3, :3], 0)
        np.testing.assert_array_equal(actual[..., 3:-3, 3:-3], a[..., 3:-3, 3:-3])

    def test_partition_corners_match_full_face(self):
        coef, loc, corners = geometry(2)
        rng = np.random.default_rng(42)
        field = rng.normal(size=(2, 3, 18, 18)).astype(DTYPE)
        mask = rng.integers(0, 2, size=field.shape).astype(DTYPE)

        def full(a, m):
            return cube_rmp(a, coef, loc, loc, 1, 1, mask=m, corners=corners)

        expected = one_partition(full, field, mask)

        def local(a, m, c, indices):
            i = indices - jax.lax.axis_index("y") * 4
            j = indices - jax.lax.axis_index("x") * 4
            return cube_rmp(a, c, i, j, 3, 3, mask=m, corners=corners)

        def block(a, x, y):
            return a[..., 4*y:4*y+10, 4*x:4*x+10]

        def split(a):
            return np.array([[block(a, x, y) for y in range(3)] for x in range(3)])

        mapped = jax.vmap(jax.vmap(local, axis_name="y"), axis_name="x")
        actual = np.asarray(jax.jit(mapped)(
            split(field), split(mask), np.moveaxis(split(np.moveaxis(coef, -1, 1)), 3, -1),
            split(loc),
        ))
        for x, y in np.ndindex(3, 3):
            # cube_rmp itself only interpolates physical vertices. The
            # subsequent same-face relay in ext_scalar is tested below.
            i, j = np.indices((10, 10))
            keep_i = ((i >= 3) | (y == 0)) & ((i < 7) | (y == 2))
            keep_j = ((j >= 3) | (x == 0)) & ((j < 7) | (x == 2))
            target = np.where(keep_i & keep_j, block(expected, x, y), block(field, x, y))
            np.testing.assert_allclose(actual[x, y], target, rtol=TOL, atol=TOL)

    def test_vector_levels(self):
        coef, loc, corners = geometry(2)
        rng = np.random.default_rng(78)
        u, v = rng.normal(size=(2, 2, 3, 18, 18)).astype(DTYPE)
        c2l, l2c = rng.normal(size=(2, 2, 18, 18, 2, 2)).astype(DTYPE)
        inner = np.zeros_like(loc, dtype=DTYPE)
        inner[:, 3:-3, 3:-3] = 1

        def exchange(a, b):
            return ext_vector(a, b, coef, loc, loc, c2l, l2c, inner, 1 - inner,
                              1, 1, corners=corners)

        with patch.object(Communication, "update_domain", side_effect=periodic_exchange):
            actual = one_partition(exchange, u, v)
            per_level = one_partition(jax.vmap(exchange, in_axes=1, out_axes=1), u, v)
        np.testing.assert_allclose(actual, per_level, rtol=TOL, atol=TOL)

    def test_no_extra_exchange_whole_face_or_w92(self):
        coef, loc, corners = geometry(6)
        field = np.zeros_like(loc, dtype=DTYPE)

        def exchange(a):
            ocean = ext_scalar(a, coef, loc, loc, 1, 1, corners=corners)
            w92 = ext_scalar(a, coef, loc, loc, 2, 2)
            eye = jnp.broadcast_to(jnp.eye(2, dtype=a.dtype), loc.shape + (2, 2))
            inner = jnp.zeros_like(a).at[:, 3:-3, 3:-3].set(1)
            args = (a, a, coef, loc, loc, eye, eye, inner, 1-inner)
            return ocean, w92, ext_vector(*args, 1, 1, corners=corners), ext_vector(*args, 2, 2)

        with patch.object(Communication, "update_domain", side_effect=lambda a: a), \
                patch.object(Communication, "_exchange_internal_halo") as relay:
            one_partition(exchange, field)
            relay.assert_not_called()

    def test_device_layouts(self):
        from jax.experimental.shard_map import shard_map
        from jax.sharding import Mesh, PartitionSpec as P

        devices = jax.devices("cpu")
        if len(devices) < 2:
            self.skipTest("set JAX_NUM_CPU_DEVICES=9 for distributed halo tests")

        class ModelCommunication(Communication):
            pass

        n = 12
        coef, loc, corners = geometry(6, n)
        rng = np.random.default_rng(433)
        field = rng.normal(size=(6, 2, 4, n + 6, n + 6)).astype(DTYPE)
        wet = rng.integers(0, 2, size=field[:, 0].shape).astype(DTYPE)
        theta = rng.uniform(-np.pi, np.pi, loc.shape)
        c, s = np.cos(theta), np.sin(theta)
        rotation = np.stack((c, -s, s, c), axis=-1).reshape(*loc.shape, 2, 2).astype(DTYPE)
        # A true bitwise copy must preserve the sign of zero as well.
        field[:, :, 0, 6:10, 6:10] = -0.0
        for a in (field, wet):
            a[..., :3, :] = a[..., -3:, :] = a[..., :, :3] = a[..., :, -3:] = 0

        def pack(a, parts):
            # Each local tile initially includes its three ghost rows.
            local = n // parts
            idx = np.concatenate([np.arange(local + 6) + local * p for p in range(parts)])
            return a[..., idx[:, None], idx]

        def run(face_groups, parts):
            local = n // parts
            shape = (face_groups, parts, parts)
            mesh = Mesh(np.array(devices[:np.prod(shape)]).reshape(shape), ("tile", "x", "y"))
            ModelCommunication.configure(3, local, local, mesh)

            def exchange(a, mask, weights, positions, tables, c2l):
                i = positions - jax.lax.axis_index("y") * local
                j = positions - jax.lax.axis_index("x") * local
                inner = jnp.zeros_like(positions, dtype=a.dtype).at[:, 3:-3, 3:-3].set(1)
                # Never preload duplicate halos with the expected values.
                a = jnp.where(inner[:, None, None], a, 0)
                mask = ModelCommunication.update_domain(mask)
                scalar = ext_scalar(a, weights, i, j, parts, parts, mask, tables)
                rollback = ext_scalar(a, weights, i, j, parts, parts, mask, tables, corner_mask=mask)
                uv = ext_vector(a[:, 0], a[:, 1], weights, i, j, c2l, c2l.swapaxes(-1,-2), inner,
                                1-inner, parts, parts, corners=tables)
                return scalar, jnp.stack(uv, axis=1), rollback

            spec = P("tile", None, None, "y", "x")
            inputs = (spec, P("tile", None, "y", "x"), P("tile", "y", "x"),
                      P("tile", "y", "x"), P("tile"), P("tile", "y", "x"))
            mapped = shard_map(exchange, mesh=mesh, in_specs=inputs, out_specs=(spec, spec, spec),
                               check_rep=False)
            with patch("licom.kernel.cube.Communication", ModelCommunication):
                weights = np.moveaxis(pack(np.moveaxis(coef, -1, 1), parts), 1, -1)
                matrices = pack(rotation.transpose(0,3,4,1,2), parts).transpose(0,3,4,1,2)
                result = jax.jit(mapped)(pack(field, parts), pack(wet, parts),
                                         weights, pack(loc, parts), corners, matrices)
            return np.stack([np.asarray(a) for a in result])

        baseline = run(1, 1)
        for groups, parts in ((2, 1), (3, 1), (6, 1), (1, 2), (1, 3), (6, 2), (6, 3)):
            if groups * parts**2 <= len(devices):
                with self.subTest(layout=(groups, parts, parts)):
                    # Check all copies. Discarding duplicate ghosts hides
                    # incorrect GM90 diagonals where a cut meets a face edge.
                    actual = run(groups, parts)
                    np.testing.assert_array_equal(actual, pack(baseline, parts))
                    if parts > 1:
                        # Every in-face point, including duplicate internal
                        # strips and diagonal corners, retains its original bits.
                        bits = np.uint64 if DTYPE == np.float64 else np.uint32
                        np.testing.assert_array_equal(actual[1, ..., 3:-3, 3:-3].view(bits),
                            pack(field, parts)[..., 3:-3, 3:-3].view(bits))

    @unittest.skipUnless(os.getenv("LICOM4_EXTEND_SOURCE"), "no LICOM4_EXTEND_SOURCE")
    def test_compiled_fortran(self):
        # Compile the complete original module. Only the FMS exchange is
        # replaced, by the same periodic exchange on both sides.
        source = Path(os.environ["LICOM4_EXTEND_SOURCE"]).read_text()
        grid = """
module mpp_domains_mod
  interface mpp_update_domains
    module procedure exchange2,exchange3,exchange4
  end interface
contains
  subroutine exchange2(a,domain)
    real :: a(:,:)
    integer :: domain
    a(:3,:)=a(13:15,:)
    a(16:,:)=a(4:6,:)
    a(:,:3)=a(:,13:15)
    a(:,16:)=a(:,4:6)
  end subroutine
  subroutine exchange3(a,domain)
    real :: a(:,:,:)
    integer :: domain
      a(:3,:,:)=a(13:15,:,:)
      a(16:,:,:)=a(4:6,:,:)
      a(:,:3,:)=a(:,13:15,:)
      a(:,16:,:)=a(:,4:6,:)
  end subroutine
  subroutine exchange4(a,domain)
    real :: a(:,:,:,:)
    integer :: domain
      a(:3,:,:,:)=a(13:15,:,:,:)
      a(16:,:,:,:)=a(4:6,:,:,:)
      a(:,:3,:,:)=a(:,13:15,:,:)
      a(:,16:,:,:)=a(:,4:6,:,:)
  end subroutine
end module
module duogrid_data_mod
  type mesh
    integer :: is=1, js=1, ie=12, je=12, isd=-2, jsd=-2, ied=15, jed=15, ng=3, npz=3, domain=1
    integer :: npx=13, npy=13
  end type
  type duogrid_type
    type(mesh) :: mp, fg
    logical :: rmp_w=.true., rmp_e=.true., rmp_s=.true., rmp_n=.true.
    logical :: rmp_sw=.true., rmp_se=.true., rmp_nw=.true., rmp_ne=.true.
    integer :: k2e_nord=2, k2e_nord_corner=4, k2e_loc(-2:15,-2:15)
    integer :: k2e_loc_corner_x(4,-2:3,-2:3), k2e_loc_corner_y(4,-2:3,-2:3)
    real :: k2e_coef(2,-2:15,-2:15), a_c2l(2,2,-2:15,-2:15), a_l2c(2,2,-2:15,-2:15)
    real :: a_kik_c2l(2,2,-2:15,-2:15)
    real :: k2e_coef_corner_x(4,-2:3,-2:3), k2e_coef_corner_y(4,-2:3,-2:3)
  end type
end module
"""
        driver = """
program compare
  use duogrid_data_mod
  use duogrid_extend_var_mod
  use mpp_domains_mod, only: exchange2
  implicit none
  type(duogrid_type) :: dg
  integer :: i, j
  real :: a(18,18,3,2), mask(18,18,3), u(18,18,3), v(18,18,3)
  read(*,*) a, mask, dg%k2e_coef, dg%k2e_loc, dg%k2e_loc_corner_x, dg%k2e_loc_corner_y, &
            dg%k2e_coef_corner_x, dg%k2e_coef_corner_y, dg%a_c2l, dg%a_l2c
  dg%a_kik_c2l = dg%a_c2l
  do j=1,2
    do i=1,2
      call exchange2(dg%a_kik_c2l(i,j,:,:), dg%mp%domain)
    end do
  end do
  u=a(:,:,:,1)
  v=a(:,:,:,2)
  call ext_scalar(a,dg,mask)
  call ext_vector(u,v,dg)
  print *, a, u, v
end program
"""
        coef, loc, corners = geometry(1)
        rng = np.random.default_rng(19)
        a = rng.normal(size=(1, 2, 3, 18, 18)).astype(DTYPE)
        m = rng.integers(0, 2, size=(1, 3, 18, 18)).astype(DTYPE)
        c2l, l2c = rng.normal(size=(2, 1, 18, 18, 2, 2)).astype(DTYPE)
        inner = np.zeros_like(m[:, 0])
        inner[:, 3:-3, 3:-3] = 1

        def exchange(field, mask):
            scalars = ext_scalar(field, coef, loc, loc, 1, 1, mask=mask, corners=corners)
            u, v = ext_vector(field[:, 0], field[:, 1], coef, loc, loc, c2l, l2c,
                              inner, 1 - inner, 1, 1, corners=corners)
            return jnp.concatenate((scalars[0], jnp.stack((u[0], v[0]))))

        with patch.object(Communication, "update_domain", side_effect=periodic_exchange):
            actual = one_partition(exchange, a, m)
        # Each array below is ordered with the fastest Fortran index last.
        inputs = [a.swapaxes(-1, -2), m.swapaxes(-1, -2), coef.swapaxes(1, 2),
                  (loc - 2).swapaxes(1, 2), *(c.swapaxes(1, 2) for c in corners),
                  c2l.transpose(0, 2, 1, 4, 3), l2c.transpose(0, 2, 1, 4, 3)]
        data = "\n".join(" ".join(map(str, array.ravel())) for array in inputs) + "\n"
        flags = ["-fdefault-real-8", "-fdefault-double-8"] if DTYPE == np.float64 else []
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(
                ["gfortran", "-x", "f95", "-fcheck=bounds", "-ffree-line-length-none",
                 *flags, "-", "-o", "compare"], cwd=tmp, check=True, text=True,
                input=grid + source + driver,
            )
            result = subprocess.run(["./compare"], cwd=tmp, check=True, text=True,
                                    input=data, stdout=subprocess.PIPE)
        expected = np.fromstring(result.stdout, sep=" ").reshape(actual.shape).swapaxes(-1, -2)
        np.testing.assert_allclose(actual, expected, rtol=TOL, atol=TOL)


if __name__ == "__main__":
    unittest.main()
