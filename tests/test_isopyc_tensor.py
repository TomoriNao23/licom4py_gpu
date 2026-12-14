"""K1_3, K2_3 and K3_123 checks for the five reference density classes.

Set LICOM4_ISOPYC_SOURCE to isopyc/isopyc_base.F90 for gfortran comparison.
"""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import jax
import numpy as np

from licom.isopyc import isopyc_init, mixing_tensor


DTYPE = np.float64 if jax.config.x64_enabled else np.float32


def example(faces=1):
    rng = np.random.default_rng(4331)
    zkp = -np.array([0, 50, 300, 800, 1600, 2200, 3000, 3800, 4800, 5900], dtype=DTYPE)
    zkt = (zkp[:-1] + zkp[1:]) / 2
    nz = zkt.size
    dzp = -np.diff(zkp)
    c = rng.normal(0, 1.e-6, size=(nz, 9)).astype(DTYPE)
    c[:, 0] = np.linspace(-0.2, -0.1, nz)
    c[:, 1] = np.linspace(780, 760, nz)
    vertical = dict(zkp=zkp, zkt=zkt, dzp=dzp, odzp=1/dzp, c=c,
                    to=np.linspace(20, 1, nz, dtype=DTYPE), so=np.zeros(nz, dtype=DTYPE))
    shape = (faces, 10, 10)
    kmt = rng.choice([0, 1, 5, 6, 8, 9], size=shape).astype(np.int32)
    kmt[:, 2:8, 3:8] = nz
    vit = (np.arange(1, nz+1)[:, None, None] <= kmt[:, None]).astype(DTYPE)
    topo = dict(kmt=kmt, vit=vit)
    grid = {k: rng.uniform(30000, 60000, size=shape).astype(DTYPE)
            for k in ("b_dx", "b_dy", "c_dx", "d_dy")}
    grid.update({k: rng.uniform(-1.5, 1.5, size=(*shape, 2)).astype(DTYPE)
                 for k in ("a_pt", "b_pt")})
    grid["a_pt"][:, 3:5, 3, 1] = 0
    tb = (vertical["to"][:, None, None] + rng.normal(size=vit.shape).astype(DTYPE)) * vit
    sb = rng.normal(scale=0.0004, size=vit.shape).astype(DTYPE) * vit
    return tb, sb, topo, vertical, grid


class TensorTests(unittest.TestCase):
    def test_reference_classes_and_equator(self):
        _, _, topo, vertical, grid = example(2)
        iso = isopyc_init(topo, vertical, grid)
        np.testing.assert_array_equal(iso["kisrpl"], [1, 1, 1, 2, 2, 3, 4, 5, 5])
        np.testing.assert_array_equal(iso["krplin"], [3, 4, 6, 7, 9])
        np.testing.assert_array_equal(iso["rrd1"][:, 3:5, 3], 100000.)
        np.testing.assert_array_equal(iso["dzw"][[0, -1],], vertical["dzp"][[0, -1]] / 2)

    def test_taper_and_interfaces(self):
        inputs = example(2)
        run = jax.jit(mixing_tensor)
        limited = run(*inputs, iso_ldd97=True)
        plain = run(*inputs, iso_ldd97=False)
        for key in ("k1", "k2", "k3"):
            self.assertTrue(np.all(np.abs(limited[key]) <= np.abs(plain[key]) + 1.e-8))
            self.assertTrue(np.all(np.abs(plain[key]) <= 0.010001))
        np.testing.assert_array_equal(limited["k3"][:, :, (0, -1)], 0)
        np.testing.assert_array_equal(limited["k3"][:, :, 1], 0)
        self.assertTrue(np.all(limited["gm_vertical"] >= 0))
        self.assertTrue(np.any(limited["gm_vertical"] > 0))

    @unittest.skipUnless(os.getenv("LICOM4_ISOPYC_SOURCE"), "no LICOM4_ISOPYC_SOURCE")
    def test_compiled_fortran(self):
        inputs = example()
        tb, sb, topo, vertical, grid = inputs
        arrays = [vertical[k] for k in ("zkp", "zkt", "dzp", "odzp", "to", "so", "c")]
        arrays += [topo["kmt"], topo["vit"], grid["a_pt"][..., 1], grid["b_pt"][..., 1],
                   grid["b_dx"], grid["b_dy"], grid["c_dx"], grid["d_dy"], tb, sb]
        data = "\n".join(" ".join(map(str, (a.swapaxes(-1, -2) if a.ndim > 1 else a).ravel()))
                         for a in arrays) + "\n"
        ref = compiled_reference(Path(os.environ["LICOM4_ISOPYC_SOURCE"]).resolve(), data)
        run = jax.jit(mixing_tensor)
        for ldd in (False, True):
            iso = run(*inputs, iso_ldd97=ldd)
            for key in ("kisrpl", "krplin", "dzw", "rrd1", "rrd2", "k1", "k2", "k3"):
                actual = np.asarray(iso[key])
                if key.startswith("k") and actual.ndim >= 4:
                    # Strip unused k=0 and the unassigned perimeter; Fortran
                    # order (i,k,j,component) has i changing fastest.
                    actual = actual[..., 1:, 1:-1, 1:-1].swapaxes(-3, -1).swapaxes(-2, -1)
                elif actual.ndim == 3:
                    actual = actual.swapaxes(-1, -2)
                expected = ref[:actual.size].reshape(actual.shape)
                ref = ref[actual.size:]
                with self.subTest(key=key, iso_ldd97=ldd):
                    tol = 2.e-12 if DTYPE == np.float64 else 2.e-6
                    np.testing.assert_allclose(actual, expected, rtol=tol, atol=tol)
        self.assertEqual(ref.size, 0)


def compiled_reference(source, data):
    folder = source.parent
    grid = """
module constants_mod
  real, parameter :: pi_8=acos(-1.0), omega=7.2921e-5
end module
module mpp_mod
  integer, parameter :: FATAL=1
contains
  subroutine mpp_error(k,msg)
    integer :: k
    character(len=*) :: msg
    print *,msg
    error stop 1
  end subroutine
end module
module flag_mod
  type flag_type
    integer :: npx=5, npy=5, npz=9, ntracer=2
    logical :: iso_LDD97
  end type
end module
module mp_mod
  type mp_type
    integer :: is=4, js=4, ie=7, je=7, isd=1, jsd=1, ied=10, jed=10
    integer :: npz=9, ng=3
  end type
end module
module duogrid_mod
  use mp_mod
  integer, parameter :: n=10, nz=9
  type duogrid_type
    type(mp_type) :: mp
    integer :: kmt(n,n)
    real :: vit(n,n,nz), zkp(nz+1), zkt(nz), dzp(nz), odzp(nz), c(nz,9), to(nz), so(nz)
    real :: a_pt(2,n,n), b_pt(2,n,n), b_dx(n,n), b_dy(n,n), c_dx(n,n), d_dy(n,n)
  end type
end module
"""
    ops = """
module op_mod
  use otherop_mod
  type operators
    type(otherop_type) :: others
  end type
  type(operators) :: op
end module
module isoadv_mod
  use isopyc_data_mod
contains
  subroutine isoadv(iso,amld,rict)
    type(isopyc_type) :: iso
    real :: amld(:,:), rict(:,:,:)
  end subroutine
end module
"""
    driver = """
program compare
  use mp_mod
  use flag_mod
  use duogrid_mod
  use isopyc_data_mod
  use isopyc_base_mod
  implicit none
  type(duogrid_type), target :: d
  type(flag_type), target :: fg
  type(isopyc_type) :: iso
  integer :: mode
  real :: atb(n,n,0:nz,2),amld(n,n)=0,rict(n,n,nz-1)=0
  read(*,*) d%zkp,d%zkt,d%dzp,d%odzp,d%to,d%so,d%c,d%kmt,d%vit, &
            d%a_pt(2,:,:),d%b_pt(2,:,:),d%b_dx,d%b_dy,d%c_dx,d%d_dy,atb(:,:,1:,:)
  call isopyc_init(iso,d,fg,d%mp)
  do mode=0,1
    fg%iso_LDD97=mode==1
    call isopyc_mixing(atb,amld,rict,iso)
    print *,iso%kisrpl,iso%krplin,iso%dzw,iso%rrd1,iso%rrd2
    print *,iso%k1(2:n-1,1:,2:n-1,3),iso%k2(2:n-1,1:,2:n-1,3),iso%k3(2:n-1,1:,2:n-1,:)
  end do
end program
"""
    # k2_3 writes scalar zero to F1 and F2 before allocation. These are
    # overwritten in the loops. Remove just the invalid pre-allocation writes.
    # gfortran requires .eqv. for logical comparisons.
    k1, k2, k3 = ((folder / (name + ".F90")).read_text().replace("== .true.", ".eqv. .true.")
                  for name in ("k1_3", "k2_3", "k3_123"))
    k2 = k2.replace("F1=0.0D0", "", 1).replace("F2=0.0D0", "", 1)
    with tempfile.TemporaryDirectory() as tmp:
        for name, text in (("grid", grid), ("ops", ops), ("k1", k1), ("k2", k2),
                           ("k3", k3), ("compare", driver)):
            (Path(tmp) / (name + ".F90")).write_text(text)
        subprocess.run(["gfortran", "-std=legacy", "-ffree-line-length-none", "-fcheck=bounds",
                        "-fdefault-real-8", "-fdefault-double-8", "-finit-real=zero",
                        "grid.F90", folder / "isopyc_data.F90", folder / "isopyc_alloc.F90",
                        folder.parent / "operators/otherop.F90", "ops.F90", "k1.F90",
                        "k2.F90", "k3.F90", source, "compare.F90", "-o", "compare"],
                       cwd=tmp, check=True)
        run = subprocess.run(["./compare"], cwd=tmp, check=True, text=True,
                             input=data, stdout=subprocess.PIPE)
    return np.fromstring(run.stdout, sep=" ")


if __name__ == "__main__":
    unittest.main()
