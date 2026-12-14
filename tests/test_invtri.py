"""Vertical solver checks. Set LICOM4_INVTRI_SOURCE to the original invtri.F90
to also compile and run the two Fortran routines with gfortran.
"""

import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import jax
import numpy as np

from licom.operators.invtri import invtrit, invtriu


DTYPE = np.float64 if jax.config.x64_enabled else np.float32
TOL = 32 * np.finfo(DTYPE).eps


def fields():
    rng = np.random.default_rng(411)
    shape = (2, 7, 9, 9)
    columns = (2, 9, 9)
    kmt = rng.integers(0, 8, size=columns, dtype=np.int32)
    kmt[:, 2, 2:7] = [0, 1, 2, 4, 7]
    wk = rng.normal(size=shape).astype(DTYPE)
    top, bottom = rng.normal(size=(2, *columns)).astype(DTYPE)
    dz = np.array([3, 5, 6, 8, 10, 15, 18], dtype=DTYPE)
    odzp = 1 / dz
    odzt = 2 / (dz + np.roll(dz, 1))
    odzt[0] = 0
    dcb = rng.uniform(0, 0.25, size=shape).astype(DTYPE)
    level = np.arange(1, 8)[:, None, None]
    vit = (level <= kmt[:, None]).astype(DTYPE)
    # Poison every unused coefficient, including that at the last wet level.
    dcb[level >= kmt[:, None]] = np.nan
    top[kmt == 0] = bottom[kmt == 0] = np.nan
    return wk, top, bottom, dcb, DTYPE(0.65), DTYPE(21), kmt, odzp, odzt, vit


def dense_reference(wk, top, bottom, dcb, aidif, dt, kmt, odzp, odzt, vit):
    """Assemble a dense system from pairwise fluxes, then solve with LAPACK."""
    out = np.moveaxis(wk, -3, -1).copy()
    dcb = np.moveaxis(dcb, -3, -1)
    scale = float(aidif) * float(dt) * odzp.astype(np.float64)
    for index in np.ndindex(kmt.shape):
        i, j = index[-2:]
        n = kmt[index]
        if not (2 <= i < kmt.shape[-2] - 2 and 2 <= j < kmt.shape[-1] - 2 and n):
            continue
        mat = np.eye(n)
        rhs = out[index][:n].astype(np.float64)
        for k in range(n - 1):
            exchange = float(dcb[index][k]) * float(odzt[k + 1])
            mat[k:k+2, k:k+2] += exchange * np.array(
                [[scale[k], -scale[k]], [-scale[k+1], scale[k+1]]]
            )
        if n == 1:
            mat[0, 0] += scale[0]
        rhs[0] += scale[0] * top[index]
        if bottom is not None:
            rhs[-1] -= scale[n - 1] * bottom[index]
        out[index][:n] = np.linalg.solve(mat, rhs)
    return np.moveaxis(out, -1, -3)


class InvtriTests(unittest.TestCase):
    def test_batched_tracer_and_velocity(self):
        wk, top, bottom, *args = fields()
        for solver, bc in ((invtrit, None), (invtriu, bottom)):
            with self.subTest(solver=solver.__name__):
                expected = dense_reference(wk, top, bc, *args)
                flux = () if bc is None else (bc,)
                actual = np.asarray(jax.jit(solver)(wk, top, *flux, *args))
                np.testing.assert_allclose(actual, expected, rtol=TOL, atol=TOL)
                untouched = (args[-1] == 0)
                untouched[..., :2, :] = untouched[..., -2:, :] = True
                untouched[..., :, :2] = untouched[..., :, -2:] = True
                np.testing.assert_array_equal(actual[untouched], wk[untouched])

    def test_single_wet_level_and_dry_column(self):
        wk = np.array([[[3, 4]], [[5, 6]]], dtype=DTYPE)
        top = np.array([[8, np.nan]], dtype=DTYPE)
        bottom = np.array([[2, np.nan]], dtype=DTYPE)
        kmt = np.array([[1, 0]])
        args = (np.full_like(wk, np.nan), 0.5, 4, kmt, [0.25, 0.1],
                [0, 0.2], np.ones_like(wk))
        for actual, expected in (
            (invtrit(wk, top, *args, trim=0), (3 + 0.5 * 8) / 1.5),
            (invtriu(wk, top, bottom, *args, trim=0), (3 + 0.5 * (8 - 2)) / 1.5),
        ):
            np.testing.assert_allclose(actual, [[[expected, 4]], [[5, 6]]],
                                       rtol=TOL, atol=TOL)

    def test_vit_applied_during_substitution(self):
        # A zero VIT at k=1 must propagate into the next row's recurrence.
        wk = np.array([[[3]], [[4]]], dtype=DTYPE)
        actual = invtrit(wk, [[0]], np.ones_like(wk), 1, 1, [[2]], [1, 1],
                         [0, 1], [[[0]], [[1]]], trim=0)
        np.testing.assert_array_equal(actual, [[[0]], [[2]]])

    @unittest.skipUnless(os.getenv("LICOM4_INVTRI_SOURCE"), "no LICOM4_INVTRI_SOURCE")
    def test_compiled_fortran(self):
        # A minimal grid type provides only the members used by invtri.F90.
        # The solver source itself is compiled without modification.
        source = Path(os.environ["LICOM4_INVTRI_SOURCE"]).read_text()
        grid = """
module duogrid_mod
  implicit none
  integer, parameter :: nx=9, nz=7
  type mesh
    integer :: isd=1, ied=nx, jsd=1, jed=nx, npz=nz
  end type
  type duogrid_type
    type(mesh) :: mp
    integer :: kmt(nx,nx)
    real :: odzp(nz), odzt(nz), vit(nx,nx,nz)
  end type
end module
"""
        driver = """
program compare
  use duogrid_mod
  use invtri_mod
  implicit none
  type(duogrid_type) :: dg
  real :: wk(nx,nx,nz), vel(nx,nx,nz), top(nx,nx), bottom(nx,nx), dcb(nx,nx,nz), aidif, dt
  read(*,*) wk, top, bottom, dcb, aidif, dt, dg%kmt, dg%odzp, dg%odzt, dg%vit
  vel = wk
  call invtrit(wk,top,dcb,aidif,dt,dg)
  call invtriu(vel,top,bottom,dcb,aidif,dt,dg)
  write(*,'(es26.17e3)') wk, vel
end program
"""
        with tempfile.TemporaryDirectory() as tmp:
            flags = ["-fdefault-real-8"] if DTYPE == np.float64 else []
            subprocess.run(
                ["gfortran", "-x", "f95", "-ffree-form", "-fcheck=bounds",
                 *flags, "-", "-o", "compare"], cwd=tmp, check=True, text=True,
                input=grid + source + driver,
            )
            wk, top, bottom, *args = (
                x[0] if x.ndim > 1 else x for x in fields()
            )

            def serialize(x):
                # JAX (z,i,j) to Fortran (i,j,z), with i varying fastest.
                a = np.moveaxis(x, 0, -1) if x.ndim == 3 else x
                return " ".join(map(str, a.ravel(order="F")))

            data = "\n".join(map(serialize, (wk, top, bottom, *args))) + "\n"
            run = subprocess.run(["./compare"], cwd=tmp, check=True, text=True,
                                 input=data, stdout=subprocess.PIPE)
        ref = np.fromstring(run.stdout, sep=" ").reshape(2, *wk.shape).swapaxes(-1, -2)
        for actual, expected in zip((invtrit(wk, top, *args), invtriu(wk, top, bottom, *args)), ref):
            np.testing.assert_allclose(actual, expected, rtol=TOL, atol=TOL)


if __name__ == "__main__":
    unittest.main()
