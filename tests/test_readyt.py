"""READYT checks. Point LICOM4_SRC at src/LICOM to run the Fortran comparison."""

import os
from fractions import Fraction
from pathlib import Path
import subprocess
import tempfile
import unittest

import jax
import numpy as np

import licom.initial  # Follow the model's import order.
from licom.momentum.readyt import readyt
from licom.operators.eos import _thermal_powers, dens, thermal


DTYPE = np.float64 if jax.config.x64_enabled else np.float32
EPS = np.finfo(DTYPE).eps


def _fields():
    rng = np.random.default_rng(907)
    nz, n = 5, 14
    dzp = np.array([4, 8, 15, 20, 33], dtype=DTYPE)
    kmt = rng.integers(0, nz + 1, (n, n))
    kmt[5:9, 6:10] = nz
    vit = (np.arange(nz)[:, None, None] < kmt).astype(DTYPE)
    depth = np.sum(vit * dzp[:, None, None], axis=0)
    ohbt = np.divide(1, depth, out=np.zeros_like(depth), where=depth > 0)
    c = rng.normal(size=(nz, 9)).astype(DTYPE)
    c *= np.array([0.1, 770, 0.003, 5, 1e4, 2e-5, 100, 0.1, 1e6])

    def field(scale, shape=(n, n)):
        return (scale * rng.normal(size=shape)).astype(DTYPE)

    # Exercise every centered, one-sided and dry face code independently.
    bx = np.resize([6, 4, 2, 16, 14, 12, 26, 24, 22, 30], vit.shape).astype(np.int32)
    by = np.where(bx == 30, 31, bx - 1).swapaxes(-1, -2)
    tb = (12 + field(3, vit.shape)) * vit
    tb[1, 6, 6] = tb[0, 6, 6]  # zero denominator, nonzero salinity contrast
    sb = field(0.001, vit.shape) * vit
    return dict(
        t=tb + field(0.2, vit.shape), s=sb + field(1e-4, vit.shape), tb=tb, sb=sb,
        h0=field(0.2), h0f=field(0.1), utf=field(1, vit.shape), vtf=field(1, vit.shape),
        psa=field(300), swv=field(100), nswv=field(40),
        to=np.linspace(16, 10, nz, dtype=DTYPE), so=field(0.001, nz),
        po=np.linspace(23, 28, nz, dtype=DTYPE), c=c,
        odzt=2 / (dzp + np.roll(dzp, 1)), dzp=dzp, zkt=dzp.cumsum() - dzp / 2,
        vit=vit, ohbt=ohbt, hbx=field(0.01), hby=field(0.01),
        rdx=abs(field(1e-4)), rdy=abs(field(1e-4)), boundary_x=bx, boundary_y=by,
    )


class ReadyTTests(unittest.TestCase):
    @unittest.skipUnless(jax.config.x64_enabled, "checks FP64 intermediate rounding")
    def test_thermal_integer_powers(self):
        rng = np.random.default_rng(42)
        values = np.r_[0., rng.uniform(-2, 35, 128), rng.uniform(0, 6000, 128)]
        cube, fourth = jax.jit(lambda x: _thermal_powers(x, fourth=True))(values)
        for degree, result in ((3, cube), (4, fourth)):
            exact = [float(Fraction(float(x))**degree) for x in values]
            np.testing.assert_array_equal(result, exact)
        np.testing.assert_array_equal(jax.jit(_thermal_powers)(values), cube)

    def test_eos_coefficients(self):
        x, y = 2.0, -0.5
        terms = [x, y, x*x, x*y, y*y, x**3, x*y*y, x*x*y, y**3]
        for row, expected in zip(np.eye(9, dtype=DTYPE), terms):
            self.assertEqual(float(dens(x, y, row)), expected)
        mask = np.array([1, 0], dtype=DTYPE)
        alpha, beta = thermal(0, 0, 0, mask)
        np.testing.assert_allclose(beta, 0.785567e-3 * mask, rtol=2*EPS)
        np.testing.assert_allclose(alpha, 0.665157e-1 * beta, rtol=2*EPS)

    def test_homogeneous_reference(self):
        f = _fields()
        for name in ("t", "s", "tb", "sb", "to", "so", "psa"):
            f[name].fill(0)
        f["po"].fill(26)
        result = jax.jit(readyt)(**f)
        np.testing.assert_array_equal(result.pdensity, 1026 * f["vit"])
        for name in ("wgp", "whx", "why", "pax", "pay", "pxb", "pyb", "dlu",
                     "dlv", "gg", "ricdt", "rict"):
            np.testing.assert_array_equal(getattr(result, name), 0, err_msg=name)

    def test_time_levels_mask_and_batch(self):
        f = _fields()
        stacked = {
            key: value if value.ndim == 1 or key == "c" else np.stack((value, value))
            for key, value in f.items()
        }
        stacked["t"][1] += 4
        result = jax.jit(readyt)(**stacked)
        for output, key in [(result.h0l, "h0f"), (result.h0f, "h0"),
                            (result.utl, "utf"), (result.vtl, "vtf")]:
            np.testing.assert_array_equal(output, stacked[key])
        self.assertEqual(result.ricdt.shape, (2, 4, 14, 14))
        np.testing.assert_array_equal(result.ricdt[:, 0, 6, 6], 0)
        np.testing.assert_array_equal(result.pdensity[0], result.pdensity[1])
        np.testing.assert_array_equal(result.pdensity[0][f["vit"] == 0], 0)
        self.assertFalse(np.array_equal(result.buoytur[0], result.buoytur[1]))
        for array in result:
            self.assertTrue(np.all(np.isfinite(array)))

    @unittest.skipUnless(os.getenv("LICOM4_SRC"), "no LICOM4_SRC")
    def test_compiled_fortran(self):
        f = _fields()
        result = jax.jit(readyt)(**f)
        reference = _run_fortran(Path(os.environ["LICOM4_SRC"]), f)
        self.assertEqual(sum(a.size for a in result), reference.size)
        # GG subtracts ~1000 kg/m3; its first depth moment in DLU can
        # magnify roundoff by another factor of max(ZKT).
        scales = dict(pdensity=1026, gg=10, dlu=650, dlv=10, wgp=1, whx=0.01,
                      why=0.01, pax=0.0001, pay=0.0001, pxb=0.2, pyb=0.2,
                      buoytur=1e-7, buoysol=1e-7, rict=0.05)
        for key, actual in result._asdict().items():
            ref, reference = reference[:actual.size], reference[actual.size:]
            ref = ref.reshape(actual.shape).swapaxes(-1, -2)
            np.testing.assert_allclose(actual, ref, rtol=32*EPS,
                                       atol=8*EPS*scales.get(key, 1), err_msg=key)


def _run_fortran(src, fields):
    """Use the original READYT, THERMAL, density, gradient and VINTEG code."""
    def read(path):
        return (src / (path + ".F90")).read_text()

    program = "\n".join([
        _TYPES, read("constants_ocn/constants_ocn"), read("operators/otherop"),
        read("operators/polynomial"), read("operators/size"), read("operators/grad"),
        read("operators/vinteg"), _OP, read("momentum/readyt"), _DRIVER,
    ])
    payload = []
    for array in fields.values():
        if array.ndim == 3:
            array = np.moveaxis(array, 0, -1)  # (z,i,j) to (i,j,z)
        payload.append(" ".join(map(str, array.ravel(order="F"))))
    with tempfile.TemporaryDirectory() as tmp:
        flags = ["-fdefault-real-8", "-fdefault-double-8"] if DTYPE == np.float64 else []
        subprocess.run(["gfortran", "-x", "f95-cpp-input", "-ffree-line-length-none",
                        "-fcheck=bounds", *flags, "-", "-o", "compare"], cwd=tmp,
                       check=True, text=True, input=program)
        run = subprocess.run(["./compare"], cwd=tmp, check=True, text=True,
                             input="\n".join(payload) + "\n", stdout=subprocess.PIPE)
    return np.fromstring(run.stdout, sep=" ")


# Minimal storage and imports for one padded block. Neither the FMS runtime
# nor the unused vector remapping path is needed for the two scalar gradients.
_TYPES = """
module constants_mod
  real(8), parameter :: pi_8=acos(-1d0), cp_ocean=3989.24495292815d0, grav=9.80665d0
end module
module mpp_mod
  integer :: mpp_pe, mpp_root_pe, mpp_error, fatal
end module
module flag_mod
  integer, parameter :: n=14, nz=5
  type flag_type
    integer :: npx=n, npy=n, npz=nz, test_case=0
  end type
end module
module mp_mod
  use flag_mod
  type mp_type
    integer :: isd=1, ied=n, jsd=1, jed=n, is=4, ie=n-3, js=4, je=n-3, ng=3, npz=nz
  end type
end module
module duogrid_mod
  use mp_mod
  integer :: prt_mxm
  type duogrid_type
    type(mp_type) :: mp
    type(flag_type) :: fg
    real :: to(nz), so(nz), po(nz), c(nz,9), odzt(nz), dzp(nz), zkt(nz), vit(n,n,nz)
    real :: hbx(n,n), hby(n,n), ohbt(n,n), rdx(n,n), rdy(n,n), k_poly(n,n,nz,4,5)
    integer :: boundary_x(n,n,nz), boundary_y(n,n,nz)
  end type
end module
module momentum_data_mod
  use duogrid_mod
  type momentum_type
    type(flag_type) :: fg
    type(mp_type) :: mp
    type(duogrid_type) :: dg
    real, dimension(n,n) :: h0,h0f,h0l,wgp,pxb,pyb,whx,why,pax,pay
    real, dimension(n,n,nz) :: utf,vtf,utl,vtl,uu_cx,vv_cy,dlu,dlv,gg
  end type
end module
module forcing_mod
  use flag_mod
  type forcing_type
    real, dimension(n,n) :: psa,buoytur,buoysol,swv,nswv
  end type
end module
module tracer_mod
  use flag_mod
  type tracer_type
    real :: at(n,n,nz,2), atb(n,n,nz,2), pdensity(n,n,nz), rict(n,n,nz-1), ricdt(n,n,nz-1)
  end type
end module
module remap_mod
  use duogrid_mod
  private
  public remap_type
  type remap_type
  contains
    procedure, nopass :: to_cgrid
  end type
contains
  subroutine to_cgrid(x,y,u,v,k,dg,ng)
    real :: x(:,:), y(:,:), u(:,:), v(:,:)
    integer :: k, ng
    type(duogrid_type) :: dg
    error stop 'unexpected vector remap'
  end subroutine
end module
"""

_OP = """
module op_mod
  use grad_mod
  use otherop_mod
  use vinteg_mod
  type op_type
    type(grad_type) :: grad
    type(otherop_type) :: others
  contains
    procedure, nopass :: vinteg
  end type
  type(op_type) :: op
end module
"""

_DRIVER = """
program compare
  use readyt_mod
  use momentum_data_mod
  use forcing_mod
  use tracer_mod
  implicit none
  type(momentum_type) :: m
  type(tracer_type) :: t
  type(forcing_type) :: f
  associate(d=>m%dg)
    read(*,*) t%at,t%atb,m%h0,m%h0f,m%utf,m%vtf,f%psa,f%swv,f%nswv, &
      d%to,d%so,d%po,d%c,d%odzt,d%dzp,d%zkt,d%vit,d%ohbt,d%hbx,d%hby, &
      d%rdx,d%rdy,d%boundary_x,d%boundary_y
  end associate
  call readyt(m,f,t)
  write(*,'(es26.17e3)') m%h0l,m%h0f,m%utl,m%vtl,t%pdensity,t%rict,t%ricdt, &
    m%gg,m%dlu,m%dlv,f%buoytur,f%buoysol,m%pxb,m%pyb,m%wgp,m%whx,m%why,m%pax,m%pay
end program
"""


if __name__ == "__main__":
    unittest.main()
