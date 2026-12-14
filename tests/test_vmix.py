"""JAX Canuto and READYC checks. Set LICOM4_SRC to src/LICOM for gfortran."""

import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from licom.vmix import get_diffback, get_s2trit, vertical_mixing
from licom.vmix.canuto import _structure, shengjin_calc
from licom.vmix.vertical import find_mix_layer_depth


DTYPE = np.float64 if jax.config.x64_enabled else np.float32


def _fields():
    rng = np.random.default_rng(1285)
    n, nz = 8, 8
    kmt = rng.integers(4, nz + 1, (n, n), dtype=np.int32)
    kmt[:, 0] = [0, 1, 2, 3, 5, 6, 7, 8]
    kmt[:, 1:4] = nz
    vit = (np.arange(nz)[:, None, None] < kmt).astype(DTYPE)
    dzp = np.array([10, 12, 14, 17, 26, 40, 80, 120], dtype=DTYPE)
    zkp = -np.concatenate((np.zeros(1, dtype=DTYPE), dzp.cumsum()))
    odzt = 2.0 / (dzp + np.roll(dzp, 1))
    t = (14 + rng.normal(0, 0.02, size=vit.shape)).astype(DTYPE)
    t[4:] -= 0.5
    t[:, 0, 1] = 14
    s = rng.normal(0, 2e-6, size=vit.shape).astype(DTYPE)
    s[:, 0, 1] = 0
    to = np.full(nz, 13.0, dtype=DTYPE)
    so = np.zeros(nz, dtype=DTYPE)
    c = np.zeros((nz, 9), dtype=DTYPE)
    c[0, :3] = [-0.19, 760, -0.003]
    u, v = rng.normal(0, 0.05, size=(2, *vit.shape)).astype(DTYPE)
    u[:, 1, 1] = v[:, 1, 1] = 0  # Ri saturation
    rict = rng.uniform(1e-8, 1.5e-5, size=vit[:-1].shape).astype(DTYPE)
    rict[:, 2, 1] = 0
    rict[:, 3, 1] = -1e-4
    ricdt = rng.uniform(-0.3, 1.7, size=rict.shape).astype(DTYPE)
    ricdt[:, :, 2] = np.array([0, -0.7, 0.9998, 1, 1.0001, 2, 10, -5])
    latitude = np.linspace(-1.3, 1.3, n*n, dtype=DTYPE).reshape(n, n)
    latitude[0, 1] = 0
    a_cosa = rng.uniform(-0.3, 0.3, size=kmt.shape).astype(DTYPE)
    return dict(t=t, s=s, u=u, v=v, rict=rict, ricdt=ricdt, kmt=kmt, vit=vit,
                zkp=zkp, dzp=dzp, odzt=odzt, to=to, so=so, c=c, latitude=latitude,
                a_cosa=a_cosa, a_sina=np.sqrt(1 - a_cosa**2), ustar=np.zeros_like(latitude))


class CanutoTests(unittest.TestCase):
    @unittest.skipUnless(jax.config.x64_enabled, "the REAL*8 cancellation test needs FP64")
    def test_large_ri_small_density_ratio(self):
        # Reference Gm from vmix_base.F90 prepare_pi and dyn_time_scale_calc
        # compiled with gfortran -fdefault-real-8 -fdefault-double-8.
        ri = jnp.array([2.1e5, 4.5e4, 4.9e4, 1e10])
        rrho = jnp.array([4.8e-6, 2.3e-4, 6.1e-5, 4.7e-5])
        expected = [36.43354515984975, 4.918461376200631, 12.316152109673041,
                    2.341795996366746]
        gm = jax.jit(_structure)(ri, rrho)[0]
        np.testing.assert_allclose(gm, expected, rtol=2e-12)

    def test_linear_quadratic_and_cubic(self):
        coeffs = jnp.array([[0, 0, -2, 6], [0, 0, 1, 2], [0, 1, -6, 8],
                            [0, 1, 0, 1], [1, -9, 26, -24], [1, 0, 0, -8],
                            [1, -9, 27, -27]], dtype=DTYPE)
        roots = jax.jit(shengjin_calc)(*coeffs.T)
        np.testing.assert_allclose(roots, [3, 1, 2, 1, 2, 2, 3], rtol=2e-6)

    def test_mixed_layer_crossing(self):
        den = jnp.array([0.0, 0.02, 0.06, 0.08])[:, None, None]
        z = jnp.array([10.0, 25.0, 50.0, 0.0])[:, None, None]
        kmt = jnp.array([[4]])
        for sign in (-1, 1):
            depth, level = find_mix_layer_depth(sign * den, z, kmt)
            np.testing.assert_allclose(depth, 31.25)
            np.testing.assert_array_equal(level, 3)
        depth, level = find_mix_layer_depth(0 * den, z, kmt)
        np.testing.assert_array_equal(depth, 0)
        np.testing.assert_array_equal(level, 4)

    def test_background_shear_and_unstable_cap(self):
        np.testing.assert_allclose(get_diffback(jnp.deg2rad(jnp.array([-28.9, 0., 28.9]))),
                                   [0.26, 0.02, 0.26], atol=1e-7)
        f = _fields()
        f["rict"].fill(-1e-3)
        keys = ("u", "v", "rict", "vit", "odzt", "a_cosa", "a_sina")
        shear, ri = get_s2trit(*(f[name] for name in keys))
        self.assertTrue(np.all(shear >= 0))
        self.assertTrue(np.all(ri <= 0))
        fields = {k: v if k in ("c", "zkp", "dzp", "odzt", "to", "so")
                  else np.stack((v, v)) for k, v in f.items()}
        mix = jax.jit(vertical_mixing)(**fields)
        level = np.arange(1, len(f["dzp"]) + 1)[:, None, None]
        expected = np.where(level < f["kmt"], 8e-5 * f["dzp"][:, None, None]**2, 0)
        for coeff in mix[:3]:
            np.testing.assert_allclose(coeff, np.stack((expected, expected)), rtol=2e-7)

    @unittest.skipUnless(os.getenv("LICOM4_SRC"), "no LICOM4_SRC")
    def test_compiled_fortran(self):
        f = _fields()
        result = jax.jit(vertical_mixing)(**f)
        ref = _run_fortran(Path(os.environ["LICOM4_SRC"]), f)
        self.assertEqual(ref.size, sum(x.size for x in result))
        valid = np.arange(1, len(f["dzp"]) + 1)[:, None, None] < f["kmt"]
        for name, actual in result._asdict().items():
            expected, ref = ref[:actual.size].reshape(actual.shape).swapaxes(-1, -2), ref[actual.size:]
            if name != "amld":
                # The Fortran column work arrays are undefined beyond KMT-1.
                np.testing.assert_array_equal(np.asarray(actual)[~valid], 0)
                expected = np.where(valid, expected, 0)
            # The Fortran fixture always uses REAL*8. In single precision
            # the density difference at the 0.03 kg/m³ crossing loses
            # about four decimal digits against the 1000 kg/m³ offset.
            rtol = 5e-10 if DTYPE == np.float64 else np.finfo(DTYPE).eps * 1000 / 0.03
            np.testing.assert_allclose(actual, expected, rtol=rtol, atol=1e-12, err_msg=name)


def _run_fortran(src, fields):
    """Compile the original vmix modules and the active mixing part of READYC."""
    def read(relpath):
        return (src / (relpath + ".F90")).read_text()

    readyc = read("momentum/readyc")
    start = readyc.index("subroutine get_s2trit(")
    end = readyc.index("subroutine get_dl(")
    program = "\n".join([
        _TYPES, read("constants_ocn/constants_ocn"), read("operators/otherop"),
        read("vmix/vmix_data"), read("vmix/vmix_alloc"), read("vmix/vmix_base"),
        read("vmix/vmix"), _MODULE, readyc[start:end], "end module", _DRIVER,
    ])
    payload = []
    for array in fields.values():
        if array.ndim == 3:
            array = np.moveaxis(array, 0, -1)
        payload.append(" ".join(map(str, array.ravel(order="F"))))
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["gfortran", "-x", "f95", "-ffree-form", "-ffree-line-length-none",
                        "-fdefault-real-8", "-fdefault-double-8", "-fcheck=bounds",
                        "-", "-o", "compare"], cwd=tmp, check=True, text=True, input=program)
        run = subprocess.run(["./compare"], cwd=tmp, check=True, text=True,
                             input="\n".join(payload) + "\n", stdout=subprocess.PIPE)
    return np.fromstring(run.stdout, sep=" ")


_TYPES = """
module constants_mod
  real, parameter :: pi=acos(-1d0), pi_8=pi, cp_ocean=3989.24495292815d0, &
                     omega=7.2921d-5, vonkarm=0.4d0
end module
module mp_mod
  integer, parameter :: n=8, nz=8
  type mp_type
    integer :: isd=1, ied=n, jsd=1, jed=n, is=1, ie=n, js=1, je=n, ng=0, npz=nz
  end type
end module
module duogrid_mod
  use mp_mod
  type flag_type
    integer :: npz=nz, ntracer=2
    real :: diff_back_coef_max=0.12, diff_back_eq=0.02, diff_back_coef=0.12
  end type
  type duogrid_type
    type(mp_type) :: mp
    type(flag_type) :: fg
    real :: to(nz), so(nz), c(nz,9), odzt(nz), dzp(nz), zkp(nz+1), vit(n,n,nz)
    real :: a_pt(2,n,n), a_cosa(n,n), a_sina(n,n)
    integer :: kmt(n,n)
  end type
  type tracer_type
    real :: at(n,n,nz,2), rict(n,n,nz-1), ricdt(n,n,nz-1), amld(n,n), akt(n,n,nz,2)
  end type
end module
"""

_MODULE = """
module mixing_mod
  use duogrid_mod
  use vmixing_mod
  use otherop_mod
  use constants_ocn_mod
  implicit none
  type op_type
    type(otherop_type) :: others
  end type
  type(op_type) :: op
contains
"""

_DRIVER = """
program compare
  use mixing_mod
  implicit none
  type(duogrid_type), target :: dg
  type(tracer_type) :: t
  type(vmixing_type) :: vm
  real :: u(n,n,nz),v(n,n,nz),s2(n,n,nz-1),rit(n,n,nz-1),akmt(n,n,nz),tide(nz)
  real :: back(n,n),north(n,n),south(n,n),ustar(n,n)
  read(*,*) t%at,u,v,t%rict,t%ricdt,dg%kmt,dg%vit,dg%zkp,dg%dzp,dg%odzt, &
            dg%to,dg%so,dg%c,dg%a_pt(2,:,:),dg%a_cosa,dg%a_sina,ustar
  call vmixing_init(vm,dg)
  vm%km_out=0; vm%kh_out=0; vm%ks_out=0
  t%amld=0; t%akt=0; akmt=0
  call get_s2trit(s2,rit,t%rict,dg,u,v,1.d-25)
  call get_diffback(dg,back,south,north)
  call get_coefficient(dg,vm,t,s2,rit,akmt,tide,back,ustar)
  write(*,'(es26.17e3)') akmt,t%akt,t%amld
  call vmixing_end(vm)
end program
"""


if __name__ == "__main__":
    unittest.main()
