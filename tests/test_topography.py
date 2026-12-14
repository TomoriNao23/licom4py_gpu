"""Coastal topography tests. Set LICOM4_OCN_BASE to ocn_base.F90 for a compiled comparison."""

import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from licom.initial.topography import build_topography


def _identity(field, mask=None):
    return field


def _update(field):
    return field.at[:, :, 2].set(1 - field[:, :, 2])


def _extend(field, mask=None):
    if mask is None:
        return field.at[:, :, 0].set(0.5).at[:, :, 1].set(0.499)
    # Deliberately perturb the interior to check recomputation of edge depths.
    return field + 7 * mask


class TopographyTests(unittest.TestCase):
    def test_wet_levels_depths_and_slopes(self):
        kmt = np.zeros((2, 14, 14), dtype=np.int32)
        kmt[:, 5, 3:11] = np.arange(8)
        kmt[:, 4, 6] = 1
        kmt[:, 6, 6] = 7
        kmt[1, 5, 5] = 0
        dzp = np.arange(1, 8, dtype=np.float32)
        dx = np.broadcast_to(np.arange(1, 16)[None, :, None], (2, 15, 14))
        dy = np.broadcast_to(np.arange(3, 18)[None, None, :], (2, 14, 15))
        topo = build_topography(kmt, dzp, dx, dy, _identity, _identity)
        np.testing.assert_array_equal(topo["kmt"][0, 5, 3:11], [0, 1, 5, 5, 5, 5, 6, 7])
        np.testing.assert_array_equal(topo["vit"][0, :, 5, 6], [1, 1, 1, 1, 1, 0, 0])
        np.testing.assert_array_equal(topo["dzph"][0, 5, 3:11], [0, 1, 15, 15, 15, 15, 21, 28])
        np.testing.assert_array_equal(topo["dzph_x"][:, 5, 6], 1)
        np.testing.assert_array_equal(topo["dzph_y"][:, 5, 6], [15, 0])
        np.testing.assert_allclose(topo["ohbt"][:, 5, 6], 1 / 15)
        np.testing.assert_allclose(topo["ohbt_x"][:, 5, 6], 1)
        np.testing.assert_allclose(topo["ohbt_y"][:, 5, 6], [1 / 15, 0])
        np.testing.assert_allclose(topo["hbx"][:, 5, 6], 27 / (6 + 5))
        np.testing.assert_allclose(topo["hby"][:, 5, 6], [0, 15 / (10 + 9)])

    def test_one_sided_y_uses_i_minus_three(self):
        kmt = np.zeros((2, 14, 14), dtype=np.int32)
        kmt[:, 6, 4:6] = 1
        kmt[0, 3, 6] = 1
        kmt[1, 6, 3] = 1
        metric = np.ones_like(kmt, dtype=np.float32)
        topo = build_topography(kmt, [1.0], metric, metric, _identity, _identity)
        np.testing.assert_array_equal(topo["boundary_y"][:, 0, 6, 6], [25, 23])
        np.testing.assert_array_equal(topo["boundary_x"][:, 0, 6, 6], [30, 30])
        np.testing.assert_array_equal(topo["boundary_y"][:, 0, 2, :], 0)
        np.testing.assert_array_equal(topo["boundary_y"][:, 0, -3, 6], 31)

    def test_halo_threshold_and_order(self):
        kmt = jnp.zeros((1, 12, 12), dtype=jnp.int32)
        metric = jnp.ones_like(kmt, dtype=jnp.float32)
        topo = jax.jit(build_topography, static_argnums=(4, 5))(
            kmt, jnp.ones(6), metric, metric, _update, _extend
        )
        np.testing.assert_array_equal(topo["kmt"][0, :4, 4], [6, 0, 6, 0])
        np.testing.assert_array_equal(topo["kmt"][0, 0, [2, -3]], 0)
        np.testing.assert_array_equal(topo["mask"][0, :, 0, 4], 0)
        np.testing.assert_array_equal(topo["dzph_x"][0, 2, :2], [7, 0])
        np.testing.assert_array_equal(topo["ohbt_x"][0, 2, :2], 0)

    @unittest.skipUnless(os.environ.get("LICOM4_OCN_BASE"), "set LICOM4_OCN_BASE to ocn_base.F90")
    def test_against_compiled_topo_init(self):
        rng = np.random.default_rng(433)
        # One synthetic 192 by 192 tile, three halo cells and 30 levels.
        n, nz = 192 + 2 * 3, 30
        dtype = np.float64 if jax.config.x64_enabled else np.float32
        kmt = rng.integers(0, nz + 1, (n, n), dtype=np.int32)
        dzp = rng.uniform(1, 300, nz).astype(dtype)
        dx, dy = rng.uniform(1, 10, (2, n, n)).astype(dtype)
        topo = jax.jit(build_topography, static_argnums=(4, 5))(
            kmt[None], dzp, dx[None], dy[None], _update, _extend
        )
        fields = _compiled_topography(Path(os.environ["LICOM4_OCN_BASE"]), kmt, dzp, dx, dy)
        self.assertEqual(topo.keys(), fields.keys())
        for key, expected in fields.items():
            with self.subTest(field=key):
                actual = np.asarray(topo[key][0])
                self.assertEqual(actual.dtype, expected.dtype)
                if key.startswith("ohbt") or key in ("hbx", "hby"):
                    np.testing.assert_allclose(actual, expected, rtol=4 * np.finfo(dtype).eps, atol=0)
                else:
                    np.testing.assert_array_equal(actual, expected)
        self.assertEqual(set(np.unique(topo["boundary_x"])), {0, 2, 4, 6, 12, 14, 16, 22, 24, 26, 30})
        self.assertEqual(set(np.unique(topo["boundary_y"])), {0, 1, 3, 5, 11, 13, 15, 21, 23, 25, 31})


def _compiled_topography(source, kmt, dzp, dx, dy):
    """Compile the real-ocean loops, substituting only grid bindings and exchanges."""
    src = source.read_text().split("subroutine topo_init(dg)", 1)[1]
    end = "call ext_scalar(hby, dg, dg%mask(:,:,1))"
    body = src[src.index("if (dg%fg%test_case == 0 )"):src.index(end) + len(end)]
    body = "\n".join(line.partition("!")[0] for line in body.splitlines())
    body = body[:body.index("if(dg%fg%test_case.eq.5)")] + body[body.index("dzph_x =0.0D0"):]
    body = body.replace("dg%fg%test_case", "0")
    body = body.replace("call mpp_update_domains(mask, dg%mp%domain)", "mask(3,:,:)=1-mask(3,:,:)")
    body = body.replace("call ext_scalar(vit, dg)", "vit(1,:,:)=0.5d0\nvit(2,:,:)=0.499d0")
    for name in ("dzph_x", "dzph_y", "hbx", "hby"):
        body = body.replace(f"call ext_scalar({name}, dg, dg%mask(:,:,1))",
                            f"{name}={name}+7*mask(:,:,1)")
    body = body.replace("dg%", "")
    n, nz = len(kmt), len(dzp)
    columns = "dzph dzph_x dzph_y ohbt ohbt_x ohbt_y hbx hby".split()
    names = ["kmt", "vit", "mask", "boundary_x", "boundary_y", *columns]
    program = f"""
    program compare
    implicit none
    integer,parameter :: n={n},npz={nz},isd=1,jsd=1,ied=n,jed=n,is=4,js=4,ie=n-3,je=n-3
    integer :: i,j,k,kmt(n,n),boundary_x(n,n,npz),boundary_y(n,n,npz)
    real :: abcd,dzp(npz),vit(n,n,npz),mask(n,n,npz),c_dx(n,n),d_dy(n,n)
    real,dimension(n,n) :: {','.join(columns)}
    open(10,file="inputs",access="stream",form="unformatted")
    read(10) kmt,dzp,c_dx,d_dy
    ohbt_x=0
    ohbt_y=0
    {body}
    open(11,file="outputs",access="stream",form="unformatted")
    write(11) {','.join(names)}
    end program
    """
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        flags = ["-fdefault-real-8", "-fdefault-double-8"] if dzp.dtype == np.float64 else []
        (path / "compare.f90").write_text(program)
        subprocess.run(["gfortran", *flags, "-fcheck=all", "compare.f90", "-o", "compare"],
                       cwd=tmp, check=True)
        (path / "inputs").write_bytes(b"".join(a.tobytes(order="F") for a in (kmt, dzp, dx, dy)))
        subprocess.run(["./compare"], cwd=tmp, check=True)
        fields = {}
        with (path / "outputs").open("rb") as stream:
            for name in names:
                dtype = np.int32 if name in ("kmt", "boundary_x", "boundary_y") else dzp.dtype
                shape = (n, n) if name in columns or name == "kmt" else (n, n, nz)
                field = np.fromfile(stream, dtype, np.prod(shape)).reshape(shape, order="F")
                fields[name] = np.moveaxis(field, 2, 0) if field.ndim == 3 else field
    return fields


if __name__ == "__main__":
    unittest.main()
