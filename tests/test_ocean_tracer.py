"""Tests for NgInUse=3 with both limiters and without GM.

Set LICOM4_SRC to the original src/LICOM to exercise the Fortran routines.
The single-block comparison prescribes the same vertical velocities in
both languages and uses identity halo and shared-face exchanges.
"""

import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import jax
import numpy as np

from licom.tracer.ocean_ts import (advection_tracer, convection, penetration,
                                   tracer_ts, vertical_diffusion)


DTYPE = np.float64 if jax.config.x64_enabled else np.float32
EPS = np.finfo(DTYPE).eps


def _fields():
    rng = np.random.default_rng(991)
    n, nz = 13, 9
    dzp = np.array([4, 6, 8, 10, 15, 20, 40, 60, 75], dtype=DTYPE)
    zkp = -np.concatenate((np.zeros(1, dtype=DTYPE), dzp.cumsum()))
    kmt = rng.integers(0, nz + 1, (1, n, n), dtype=np.int32)
    kmt[:, 5:9, 5:9] = nz
    vit = (np.arange(nz)[:, None, None] < kmt[:, None]).astype(DTYPE)
    topo = dict(kmt=kmt, vit=vit, mask=vit)
    c = rng.normal(size=(nz, 9)).astype(DTYPE)
    c *= np.array([0.1, 770, 0.003, 5, 1e4, 2e-5, 100, 0.1, 1e6])
    c[:, 0], c[:, 1] = -0.18, 760
    vertical = dict(dzp=dzp, odzp=1/dzp, odzt=2/(dzp + np.roll(dzp, 1)), zkp=zkp,
                    to=np.linspace(12, 9, nz, dtype=DTYPE), so=np.zeros(nz, dtype=DTYPE), c=c)

    def field(scale, shape=kmt.shape):
        return (scale * rng.normal(size=shape)).astype(DTYPE)

    grid = dict(c_dy=1e4 + field(1000), d_dx=1e4 + field(1000), rda=1e-8 + field(1e-9))
    forcing = dict(swv=90 + field(5), nswv=field(20), sst=15 + field(3),
                   sss=field(0.001), seaice=rng.uniform(size=kmt.shape).astype(DTYPE))
    t = (12 + field(2, vit.shape)) * vit
    s = field(0.001, vit.shape) * vit
    state = dict(t=t, s=s, tb=t + field(0.1, vit.shape)*vit, sb=s + field(1e-5, vit.shape)*vit,
                 uu_tracer=field(0.1, vit.shape), vv_tracer=field(0.1, vit.shape),
                 ws=field(1e-4, (1, nz + 1, n, n)),
                 akt_t=abs(field(0.002, vit.shape)), akt_s=abs(field(0.003, vit.shape)))
    return state, forcing, topo, vertical, grid


def _exchange(x, mask):
    return x


def _sync(x, y):
    return x, y


def _advance(state, forcing, topo, vertical, grid):
    stage = tracer_ts(**state, h0_tracer=forcing["swv"]*0, forcing=forcing, topo=topo,
                      vertical=vertical, grid=grid, dts=600.0, gamma=1/(30*86400),
                      ext_scalar=_exchange, sync=_sync, ist=11)
    t, s = convection(stage["t"], stage["s"], topo, vertical, ext_scalar=_exchange)
    return stage, t, s


class OceanTracerTests(unittest.TestCase):
    def test_explicit_column_integrals(self):
        state, forcing, topo, vertical, _ = _fields()
        heat = penetration(forcing["swv"], topo["vit"], vertical)
        diffusion = vertical_diffusion(state["t"], state["akt_t"], topo["vit"], vertical)
        for field in heat, diffusion:
            inventory = np.asarray(field) * vertical["dzp"][:, None, None]
            np.testing.assert_allclose(inventory.sum(axis=1), 0, atol=8*EPS*abs(inventory).max())

    def test_flux_exchange_after_limiter(self):
        state, _, topo, vertical, grid = _fields()
        zero = np.zeros_like(state["t"])
        calls = []

        def inject(x, y):
            calls.append(x.shape)
            return x.at[:, 1, 6, 6].set(1), y

        adv = advection_tracer(state["t"], zero, zero, 0*state["ws"],
                               topo, vertical, grid, sync=inject)
        expected = np.zeros_like(zero)
        expected[:, 1, 6, 6] = grid["rda"][:, 6, 6]
        expected[:, 1, 5, 6] = -grid["rda"][:, 5, 6]
        self.assertEqual(calls, [zero.shape])
        np.testing.assert_array_equal(adv, expected)

    def test_convection_conserves_both_tracers_before_ice_floor(self):
        state, _, topo, vertical, _ = _fields()
        t, s = state["t"], state["s"]
        mixed = jax.jit(lambda a, b: convection(a, b, topo, vertical, ext_scalar=_exchange))(t, s)
        for src, dst in zip((t, s), mixed):
            self.assertFalse(np.array_equal(src, dst))
            dz = vertical["dzp"][:, None, None]
            np.testing.assert_allclose((src*dz).sum(1), (np.asarray(dst)*dz).sum(1),
                                       atol=16*EPS*abs(src*dz).max(), rtol=16*EPS)
        cold = -5 * topo["vit"]
        frozen, _ = convection(cold, 0*s, topo, vertical, ext_scalar=_exchange)
        np.testing.assert_allclose(frozen, -1.8*topo["vit"])

    def test_two_stages_and_gm_callback_order(self):
        state, forcing, topo, vertical, grid = _fields()
        calls = []

        def flux(t, s, tendency, n):
            calls.append(n)
            return tendency

        result = tracer_ts(**state, h0_tracer=0*forcing["swv"], forcing=forcing, topo=topo,
                           vertical=vertical, grid=grid, dts=600, gamma=1/(30*86400),
                           sync=_sync, ext_scalar=_exchange, gm_vertical=0*state["t"], isoflux=flux)
        self.assertEqual(calls, [1, 2, 1, 2])
        np.testing.assert_array_equal(result["tb"], result["t"])
        np.testing.assert_array_equal(result["sb"], result["s"])
        self.assertEqual(result["ist"], 1)

    @unittest.skipUnless(os.getenv("LICOM4_SRC"), "no LICOM4_SRC")
    def test_compiled_fortran(self):
        fields = _fields()
        result, t, s = jax.jit(_advance)(*fields)
        ref = _run_fortran(Path(os.environ["LICOM4_SRC"]), fields)
        self.assertEqual(int(result["ist"]), 12)
        arrays = {key: result[key] for key in ("t", "s", "tb", "sb", "akt_t", "akt_s",
                                               "dz_t", "dz_s", "penetrate")}
        arrays.update(mixed_t=t, mixed_s=s)
        self.assertEqual(ref.size, sum(x.size for x in arrays.values()))
        for name, actual in arrays.items():
            expected, ref = ref[:actual.size].reshape(actual.shape).swapaxes(-1, -2), ref[actual.size:]
            scale = np.max(abs(expected))
            np.testing.assert_allclose(actual, expected, rtol=64*EPS, atol=16*EPS*scale, err_msg=name)


def _run_fortran(src, fields):
    def read(relpath):
        return (src / (relpath + ".F90")).read_text()

    # gfortran requires .eqv. for logical comparisons and forbids using
    # another alias from the same ASSOCIATE list. Expand that alias to its
    # target in memory; no numerical statements or files are changed.
    ts = subprocess.run(["gfortran", "-E", "-P", str(src / "tracer/tracer_ts.F90")],
                        check=True, text=True, stdout=subprocess.PIPE).stdout
    ts = "\n".join(line.replace("=>dg%", "=>tracer%dg%") if "dg=>tracer%dg" in line else line
                   for line in ts.splitlines())
    ts = ts.replace("isopyc_gm.eq..true.", "isopyc_gm.eqv..true.")
    ts = ts.replace("isopyc_gm == .true.", "isopyc_gm .eqv. .true.")
    program = "\n".join([
        _TYPES, read("constants_ocn/constants_ocn"), read("operators/otherop"),
        read("operators/polynomial"), read("operators/invtri"), _OP,
        read("tracer/advection_tracer"), ts,
        read("tracer/convection"), _DRIVER,
    ])
    payload = []
    for group in fields:
        for array in group.values():
            if array.ndim == 4:
                array = np.moveaxis(array[0], 0, -1)
            payload.append(" ".join(map(str, array.ravel(order="F"))))
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["gfortran", "-x", "f95-cpp-input", "-ffree-form", "-ffree-line-length-none",
                        "-I", str((src / "tracer").resolve()), "-fdefault-real-8",
                        "-fdefault-double-8", "-fcheck=bounds", "-", "-o", "compare"],
                       cwd=tmp, check=True, text=True, input=program)
        run = subprocess.run(["./compare"], cwd=tmp, check=True, text=True,
                             input="\n".join(payload) + "\n", stdout=subprocess.PIPE)
    return np.fromstring(run.stdout, sep=" ")


_TYPES = """
module constants_mod
  real, parameter :: pi_8=acos(-1d0),cp_ocean=3989.24495292815d0
end module
module mpp_mod
  integer :: mpp_pe,mpp_root_pe,fatal
contains
  subroutine mpp_error(code,msg)
    integer :: code
    character(*) :: msg
    error stop 'unexpected tracer option'
  end subroutine
end module
module mpp_domains_mod
  integer :: cgrid_ne
end module
module flag_mod
  integer, parameter :: nx=13, nz=9
  type flag_type
    integer :: npx=nx,npy=nx,npz=nz,ntracer=2,test_case=0
    real :: gamma=1d0/(30*86400),dts=600
    logical :: isopyc_gm=.false.
    character(8) :: adv_tracer='upwind',penetra='default'
  end type
end module
module mp_mod
  use flag_mod
  type mp_type
    integer :: isd=1,ied=nx,jsd=1,jed=nx,is=4,ie=nx-3,js=4,je=nx-3,ng=3,npz=nz
  end type
end module
module duogrid_mod
  use mp_mod
  type duogrid_type
    type(mp_type) :: mp
    type(flag_type) :: fg
    integer :: kmt(nx,nx), boundary_x(nx,nx,nz), boundary_y(nx,nx,nz)
    real :: dzp(nz),odzp(nz),odzt(nz),zkp(nz+1),to(nz),so(nz),c(nz,9),k_poly(nx,nx,nz,4,5)
    real :: mask(nx,nx,nz),vit(nx,nx,nz),c_dy(nx,nx),d_dx(nx,nx),rda(nx,nx)
    real :: zeros2d(nx,nx)=0,zeros3d(nx,nx,nz)=0
  end type
contains
  subroutine ext_scalar(x,dg,mask)
    type(duogrid_type) :: dg
    real :: x(:,:,:),mask(:,:,:)
  end subroutine
end module
module duogrid_base_mod
  integer :: prt_mxm
end module
module tracer_data_mod
  use duogrid_mod
  type tracer_type
    type(duogrid_type) :: dg
    type(mp_type) :: mp
    type(flag_type) :: fg
    integer :: ist=11
    real :: at(nx,nx,nz,2),atb(nx,nx,0:nz,2),akt(nx,nx,nz,2),dz(nx,nx,nz,2)
    real :: amld(nx,nx),rict(nx,nx,nz-1),pen(nz),penetrate(nx,nx,nz)
  end type
end module
module forcing_mod
  use flag_mod
  type forcing_type
    real :: swv(nx,nx),nswv(nx,nx),sss(nx,nx),sst(nx,nx),seaice(nx,nx),pen_chl(nx,nx,nz)
  end type
end module
module isopyc_mod
  use flag_mod
  type isopyc_type
    real :: ahisop,k3(nx,nz,nx,3)
  end type
contains
  subroutine isoflux(iso,a,b,n)
    type(isopyc_type) :: iso
    real :: a(:,:,:,:),b(:,:,:)
    integer :: n
    error stop 'unexpected GM'
  end subroutine
  subroutine isopyc_mixing(a,b,c,iso)
    type(isopyc_type) :: iso
    real :: a(:,:,:,:),b(:,:),c(:,:,:)
    error stop 'unexpected GM'
  end subroutine
end module
"""

_OP = """
module op_mod
  use duogrid_mod
  use polynomial_mod
  use otherop_mod
  use invtri_mod
  implicit none
  private
  type boundary_type
  contains
    procedure, nopass :: communication
  end type
  type op_type
    type(otherop_type) :: others
    type(polynomial_type) :: polynomial
    type(boundary_type) :: boundary
  contains
    procedure, nopass :: invtrit, upwell
  end type
  type(op_type) :: op
  real :: supplied_ws(nx,nx,nz+1)
  public :: op, supplied_ws
contains
  subroutine communication(x,y,dg,gridtype,n)
    integer :: gridtype,n
    real :: x(:,:,:),y(:,:,:)
    type(duogrid_type) :: dg
  end subroutine
  subroutine upwell(u,v,h,w,dg)
    real :: u(:,:,:),v(:,:,:),h(:,:),w(:,:,:)
    type(duogrid_type) :: dg
    w=supplied_ws
  end subroutine
end module
"""

_DRIVER = """
program compare
  use tracer_data_mod
  use forcing_mod
  use isopyc_mod
  use constants_ocn_mod
  use op_mod
  use tracer_ts_mod
  use convection_mod
  implicit none
  type(tracer_type) :: t
  type(forcing_type) :: f
  type(isopyc_type) :: iso
  integer :: k
  real :: u(nx,nx,nz),v(nx,nx,nz),h(nx,nx)
  h=0
  associate(d=>t%dg)
    read(*,*) t%at,t%atb(:,:,1:nz,:),u,v,supplied_ws,t%akt, &
      f%swv,f%nswv,f%sst,f%sss,f%seaice,d%kmt,d%vit,d%mask, &
      d%dzp,d%odzp,d%odzt,d%zkp,d%to,d%so,d%c,d%c_dy,d%d_dx,d%rda
    do k=1,nz-1
      t%pen(k)=(0.58d0*exp(max(d%zkp(k+1)*(1d0/0.35d0),-70d0)) + &
        (1d0-0.58d0)*exp(max(d%zkp(k+1)*(1d0/23d0),-70d0)))*od0cp
    end do
  end associate
  call tracer_ts(t,iso,f,u,v,h)
  if (t%ist /= 12) error stop 'incorrect step count'
  write(*,'(es26.17e3)') t%at,t%atb(:,:,1:nz,:),t%akt,t%dz,t%penetrate
  call convection(t)
  if (any(t%atb(:,:,1:nz,:) /= t%at)) error stop 'convection did not update ATB'
  write(*,'(es26.17e3)') t%at
end program
"""


if __name__ == "__main__":
    unittest.main()
