"""Momentum tendencies with a supplied vertical mixing field.

Set LICOM4_READYC_SOURCE to momentum/readyc.F90 to compile the DKRZ
operators. LICOM4_LOGIN01_HMIX can point to the second hmix_momentum.F90.
"""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from licom.initial.topography import build_topography
from licom.momentum.readyc import hmix_momentum, readyc, upwell


DTYPE = np.float64 if jax.config.x64_enabled else np.float32
TOL = 128 * np.finfo(DTYPE).eps
METRICS = ("c_dx", "c_dy", "d_dx", "d_dy", "rdx", "rdy", "rda", "a_da", "a_sina", "a_cosa")
EDGES = ("ub_ct", "vb_ct", "ub_cx", "ub_cy", "vb_cx", "vb_cy",
         "uct", "vct", "uu_cx", "uu_cy", "vv_cx", "vv_cy")


def example():
    rng = np.random.default_rng(42)
    shape = (1, 16, 16)
    dzp = np.array([3, 5, 6, 8, 10, 15], dtype=DTYPE)
    vertical = dict(dzp=dzp, odzp=1/dzp, odzt=2/(dzp + np.roll(dzp, 1)))
    kmt = rng.choice([0, 1, 5, 6], size=shape)
    kmt[:, 6:10, 6:10] = 6
    grid = {name: rng.uniform(0.7, 1.3, size=shape).astype(DTYPE) for name in METRICS}
    grid["a_da"] *= 200
    grid["a_cosa"] -= 1
    grid["a_sina"] = np.sqrt(1 - grid["a_cosa"]**2)
    grid["a_gct"] = rng.normal(size=(*shape, 2, 2)).astype(DTYPE)
    grid["a_pt"] = rng.normal(size=(*shape, 2)).astype(DTYPE)
    topo = build_topography(kmt, dzp, grid["c_dx"], grid["d_dy"], lambda a: a, lambda a, *x: a)
    state = {k: rng.normal(0, 0.1, size=shape).astype(DTYPE) for k in ("ub", "vb", "h0", "h0bf")}
    for k in ("u", "v"):
        state[k] = rng.normal(0, 0.1, size=topo["vit"].shape).astype(DTYPE) * topo["vit"]
    forcing = {k: rng.normal(size=shape).astype(DTYPE) for k in ("su", "sv")}
    akmt = rng.uniform(0, 0.5, size=topo["vit"].shape).astype(DTYPE)
    return state, forcing, akmt, topo, vertical, grid


def reverse_edges(x, y):
    return (x.at[..., 3, 3:-3].multiply(-1).at[..., -3, 3:-3].multiply(-1),
            y.at[..., 3:-3, 3].multiply(-1).at[..., 3:-3, -3].multiply(-1))


def tendencies(*args, hmix="dkrz", aidif=0.5):
    return readyc(*args, dtc=120, am_hor=0.125, hmix=hmix, sync=reverse_edges, aidif=aidif)


class ReadyCTests(unittest.TestCase):
    def test_column_and_clock(self):
        state, forcing, akmt, topo, vertical, grid = example()
        run = jax.jit(tendencies)
        out = run(state, forcing, akmt, topo, vertical, grid, aidif=0.5)
        implicit = run(state, forcing, akmt, topo, vertical, grid, aidif=1.)
        np.testing.assert_array_equal(out["h0bl"], state["h0bf"])
        np.testing.assert_array_equal(out["h0bf"], state["h0"])
        self.assertNotIn("utf", out)
        np.testing.assert_array_equal(out["ws"][:, (0, -1)], 0)
        np.testing.assert_array_equal(out["ws"][:, :-1][topo["vit"] == 0], 0)
        for component, direction in (("u", "x"), ("v", "y")):
            dl = "dl" + component
            np.testing.assert_array_equal(out[dl + "b"], implicit[dl + "b"])
            # Integrating verticalvis over each wet column telescopes to the
            # explicit fraction of surface minus bottom stress.
            diff = (out[dl] - implicit[dl]) * topo["vit"] * vertical["dzp"][:, None, None]
            expected = 0.5 * (out["sbc" + direction] - out["bbc" + direction])
            np.testing.assert_allclose(diff.sum(axis=1)[:, 1:-1, 1:-1], expected[:, 1:-1, 1:-1],
                                       rtol=TOL, atol=TOL)

    def test_remove_only_initial_external_viscosity(self):
        # A known acceleration at each level isolates the mode coupling,
        # independent of the surface stress, advection and ordinary AM_HOR.
        args = example()
        state, _, _, topo, vertical, _ = args
        calls = []

        def force(u, v, ut, vt, uc, ud, vd, vc, grid, *, kmt):
            calls.append((u, v, ut, vt, uc, ud, vd, vc))
            values = (jnp.arange(1, u.shape[1]+1)[:, None, None] if u.ndim == 4 else 3.)
            return values * jnp.ones_like(u), -values * jnp.ones_like(v)

        kw = dict(dtc=120., am_hor=0.125, sync=reverse_edges)
        ref = readyc(*args, **kw)
        out = readyc(*args, **kw, viscosity=force)
        self.assertEqual(len(calls), 2)
        for actual, keys in zip(calls, (("u", "v", *EDGES[6:]), ("ub", "vb", *EDGES[:6]))):
            for field, key in zip(actual, keys):
                np.testing.assert_array_equal(field, state[key] if key in state else ref[key])
        profile = jnp.arange(1, state["u"].shape[1]+1)[:, None, None]
        mean = (profile * topo["vit"] * vertical["dzp"][:, None, None]).sum(axis=1) * topo["ohbt"]
        for name, sign in (("dlu", 1), ("dlv", -1)):
            np.testing.assert_allclose(out[name] - ref[name], sign * jnp.broadcast_to(profile, out[name].shape),
                                       atol=TOL, rtol=TOL)
            np.testing.assert_allclose(out[name+"b"] - ref[name+"b"], sign * (mean - 3.),
                                       atol=TOL, rtol=TOL)

    def test_horizontal_viscosity_modes(self):
        state, _, _, _, _, grid = example()
        u, v = state["u"], state["v"]
        common = dict(dtc=120, am_hor=0.125)
        dkrz = hmix_momentum(u, v, grid, **common)
        login = hmix_momentum(u, v, grid, hmix="login01", **common)
        for a, b in zip(dkrz, login):
            np.testing.assert_allclose(a, b * grid["a_da"][:, None] / 120, rtol=TOL, atol=TOL)
        with self.assertRaises(ValueError):
            hmix_momentum(u, v, grid, hmix="other", **common)

    def test_uniform_column_divergence(self):
        state, _, _, topo, vertical, grid = example()
        # A depth-independent divergence in a uniformly deep ocean gives w=0.
        n = len(vertical["dzp"])
        topo = {**topo, "vit": jnp.ones_like(topo["vit"]),
                "ohbt": jnp.ones_like(state["h0"]) / vertical["dzp"].sum(),
                "kmt": jnp.full_like(topo["kmt"], n)}
        ux = jnp.broadcast_to(state["ub"][:, None], topo["vit"].shape)
        w = upwell(ux, 2 * ux, state["h0"] * 0, topo, vertical, grid, sync=reverse_edges)
        np.testing.assert_allclose(w, 0, atol=TOL)

    @unittest.skipUnless(os.getenv("LICOM4_READYC_SOURCE"), "no LICOM4_READYC_SOURCE")
    def test_compiled_fortran(self):
        source = Path(os.environ["LICOM4_READYC_SOURCE"]).resolve()
        modes = {"dkrz": source.with_name("hmix_momentum.F90")}
        if os.getenv("LICOM4_LOGIN01_HMIX"):
            modes["login01"] = Path(os.environ["LICOM4_LOGIN01_HMIX"]).resolve()
        args = example()
        state, forcing, akmt, topo, vertical, grid = args
        run = jax.jit(tendencies, static_argnames=("hmix",))
        for mode, hmix in modes.items():
            out = run(*args, hmix=mode)
            # Feed identical remapped velocities into the two momentum kernels.
            # Independent remap comparisons are in test_ocean_remap.py.
            fields = [
                *(vertical[k] for k in ("dzp", "odzp", "odzt")),
                *(topo[k] for k in ("vit", "kmt", "ohbt", "dzph_x", "dzph_y")),
                *(grid[k] for k in METRICS), grid["a_pt"][..., 1],
                state["u"], state["v"], state["h0"], akmt, forcing["su"], forcing["sv"],
                *(out[k] for k in EDGES),
            ]
            arrays = [np.asarray(a).swapaxes(-1, -2) if a.ndim > 1 else a for a in fields]
            data = "\n".join(" ".join(map(str, a.ravel())) for a in arrays) + "\n"
            ref = compiled_reference(source, hmix, data)
            for key in ("ws", "advx", "advy", "vort", "dlu", "dlv", "dlub", "dlvb",
                        "sbcx", "sbcy", "bbcx", "bbcy"):
                actual = np.asarray(out[key])[..., 3:-3, 3:-3]
                expected = ref[:actual.size].reshape(actual.shape).swapaxes(-1, -2)
                ref = ref[actual.size:]
                with self.subTest(mode=mode, field=key):
                    np.testing.assert_allclose(actual, expected, rtol=TOL, atol=TOL)
            self.assertEqual(ref.size, 0)


def compiled_reference(source, hmix, data):
    root = source.parents[1]
    ready = source.read_text()
    routines = ready[ready.index("subroutine get_dlb("):ready.index("subroutine updatebybarotr(")]
    # gfortran cannot refer to an alias in its own ASSOCIATE list. Expand
    # those references only, leaving the original arithmetic unchanged.
    vis = routines.index("subroutine verticalvis(")
    routines = routines[:vis] + routines[vis:].replace("=>dg%", "=>momentum%dg%")
    adv = source.with_name("advection_momentum.F90").read_text()
    adv = adv.replace("=>mp%", "=>momentum%mp%")
    grid = """
module constants_mod
  real, parameter :: pi_8=acos(-1.0), CP_OCEAN=3996
end module
module mpp_mod
  integer :: mpp_pe, mpp_root_pe
end module
module mpp_domains_mod
  integer, parameter :: CGRID_NE=1
contains
  subroutine mpp_get_boundary(x,y,domain,wbufferx,ebufferx,sbuffery,nbuffery,gridtype)
    real :: x(:,:,:), y(:,:,:), wbufferx(:,:), ebufferx(:,:), sbuffery(:,:), nbuffery(:,:)
    integer :: domain, gridtype
    wbufferx(:10,:)=-3*x(4,4:13,:)
    ebufferx(:10,:)=-3*x(14,4:13,:)
    sbuffery(:10,:)=-3*y(4:13,4,:)
    nbuffery(:10,:)=-3*y(4:13,14,:)
  end subroutine
end module
module flag_mod
  type flag_type
    integer :: npx=11, npy=11, npz=6, test_case=0
    real :: dtc=120, am_hor=0.125
  end type
end module
module mp_mod
  type mp_type
    integer :: is=4, js=4, ie=13, je=13, isd=1, jsd=1, ied=16, jed=16
    integer :: npx=11, npy=11, npz=6, ng=3, domain=1
  end type
end module
module duogrid_mod
  use mp_mod
  use flag_mod
  integer, parameter :: n=16, nz=6
  type duogrid_type
    type(mp_type) :: mp
    type(flag_type) :: fg
    integer :: kmt(n,n)
    real :: vit(n,n,nz), dzp(nz), dzph_x(n,n), dzph_y(n,n), ohbt(n,n)
    real :: rdx(n,n), rdy(n,n), odzp(nz), odzt(nz), zeros3d(n,n,nz)=0
    real :: a_da(n,n), a_sina(n,n), a_cosa(n,n), a_pt(2,n,n), rda(n,n), rdc(n,n)
    real :: a_dx(n,n), a_dy(n,n), b_dx(n,n), b_dy(n,n)
    real :: c_dx(n,n), c_dy(n,n), d_dx(n,n), d_dy(n,n)
  end type
end module
module momentum_data_mod
  use duogrid_mod
  type momentum_type
    type(duogrid_type) :: dg
    type(mp_type) :: mp
    real, dimension(n,n,nz) :: u,v,uct,vct,uu_cx,uu_cy,vv_cx,vv_cy,dlu,dlv,akmt,vort
    real, dimension(n,n) :: advx,advy,dlub,dlvb,sbcx=0,sbcy=0,bbcx=0,bbcy=0
    real :: ws(n,n,nz+1)
  end type
end module
"""
    ops = """
module op_mod
  use zcurl_mod
  use vinteg_mod
  type operators
    type(zcurl_type) :: zcurl
    contains
    procedure, nopass :: vinteg
  end type
  type(operators) :: op
end module
"""
    driver = """
program compare
  use momentum_data_mod
  use constants_ocn_mod
  use op_mod
  use upwell_mod
  use hmix_momentum_mod
  use advection_momentum_mod
  implicit none
  type(momentum_type) :: m
  real, dimension(n,n) :: su,sv,h,ubct,vbct,ubcx,ubcy,vbcx,vbcy,hu=0,hv=0
  integer :: k
  associate(d=>m%dg)
  read(*,*) d%dzp,d%odzp,d%odzt,d%vit,d%kmt,d%ohbt,d%dzph_x,d%dzph_y, &
            d%c_dx,d%c_dy,d%d_dx,d%d_dy,d%rdx,d%rdy,d%rda,d%a_da,d%a_sina,d%a_cosa, &
            d%a_pt(2,:,:),m%u,m%v,h,m%akmt,su,sv,ubct,vbct,ubcx,ubcy,vbcx,vbcy, &
            m%uct,m%vct,m%uu_cx,m%uu_cy,m%vv_cx,m%vv_cy
  call upwell(m%uu_cx,m%vv_cy,h,m%ws,d)
  call advection_2d(m%advx,m%advy,ubct,vbct,ubcx,ubcy,vbcx,vbcy,d)
  call advection_3d(m)
  do k=1,nz
    call hmix_momentum(hu,hv,m%u(:,:,k),m%v(:,:,k),k,d,d%fg)
    m%dlu(:,:,k)=m%dlu(:,:,k)+hu
    m%dlv(:,:,k)=m%dlv(:,:,k)+hv
  end do
  call get_dlb(m,su,sv)
  call verticalvis(m,su,sv,0.5)
#define IJ 4:13,4:13
  print *, m%ws(IJ,:),m%advx(IJ),m%advy(IJ),m%vort(IJ,:),m%dlu(IJ,:),m%dlv(IJ,:)
  print *, m%dlub(IJ),m%dlvb(IJ),m%sbcx(IJ),m%sbcy(IJ),m%bbcx(IJ),m%bbcy(IJ)
  end associate
contains
""" + routines + "\nend program\n"
    modules = [root / "operators" / (name + ".F90") for name in ("div", "zcurl", "vinteg", "upwell")]
    # LICOM4 uses SIGN(1.0D0, latitude), so the reference needs real(8).
    flags = ["-fdefault-real-8", "-fdefault-double-8"]
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "grid.F90").write_text(grid)
        (Path(tmp) / "op.F90").write_text(ops)
        (Path(tmp) / "adv.F90").write_text(adv)
        (Path(tmp) / "compare.F90").write_text(driver)
        subprocess.run(["gfortran", "-ffree-line-length-none", "-fcheck=bounds",
                        *flags, "grid.F90", root / "constants_ocn/constants_ocn.F90",
                        *modules, "op.F90", hmix, "adv.F90",
                        "compare.F90", "-o", "compare"], cwd=tmp, check=True)
        run = subprocess.run(["./compare"], cwd=tmp, check=True, text=True,
                             input=data, stdout=subprocess.PIPE)
    return np.fromstring(run.stdout, sep=" ")


if __name__ == "__main__":
    unittest.main()
