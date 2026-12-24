"""Ocean restart checks. Set LICOM4_REMAP_SOURCE to operators/remap.F90
to cross-check against the Fortran source tree with gfortran.

Updated: 2026-12-14. Check ordered vertical sums and reuse of barotropic wave speeds.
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

from licom.initial.topography import build_topography
from licom.momentum import bclinic
from licom.operators import ocean_remap as remap


DTYPE = np.float64 if jax.config.x64_enabled else np.float32
TOL = 64 * np.finfo(DTYPE).eps


def example(faces=2):
    rng = np.random.default_rng(202612)
    shape = (faces, 16, 16)
    dzp = np.array([3, 5, 6, 8, 10, 15], dtype=DTYPE)
    kmt = rng.choice([0, 1, 5, 6], size=shape, p=[0.2, 0.1, 0.2, 0.5])
    kmt[:, 7:10, 5:11] = 6
    metric = np.ones(shape, dtype=DTYPE)
    topo = build_topography(kmt, dzp, metric, metric, lambda x: x, lambda x, *args: x)
    topo = jax.tree.map(np.asarray, topo)
    ub, vb, h0 = rng.normal(size=(3, *shape)).astype(DTYPE)
    u, v = rng.normal(size=(2, faces, 6, 16, 16)).astype(DTYPE)
    gct = rng.normal(size=shape + (2, 2)).astype(DTYPE)
    sina = rng.uniform(0.7, 1, size=shape).astype(DTYPE)
    return ub, vb, h0, u, v, gct, sina, dzp, topo


def reverse_edges(x, y):
    # A sign-changing shared edge distinguishes upwinding before/after sync.
    x = x.at[..., 3, 3:-3].multiply(-1).at[..., -3, 3:-3].multiply(-1)
    y = y.at[..., 3:-3, 3].multiply(-1).at[..., 3:-3, -3].multiply(-1)
    return x, y


def restart(*args):
    return remap.initial_transports(*args, sync=reverse_edges)


class OceanRemapTests(unittest.TestCase):
    def test_precomputed_barotropic_celerity(self):
        ub, vb, h, _, _, gct, sina, _, topo = example(1)
        args = ub, vb, h, gct, sina, topo
        expected = remap.vector_trans_barotr(*args, sync=reverse_edges)
        speed = remap.get_celerity(h, topo)
        with patch.object(remap, 'get_celerity', side_effect=AssertionError('recomputed wave speed')):
            actual = remap.vector_trans_barotr(*args, sync=reverse_edges, celerity=speed)
        self.assertEqual(len(actual), 6)
        for index, (field, reference) in enumerate(zip(actual, expected)):
            with self.subTest(index=index):
                self.assertEqual(field.shape, reference.shape)
                self.assertEqual(field.dtype, reference.dtype)
                self.assertEqual(np.asarray(field).tobytes(), np.asarray(reference).tobytes())

    def test_lmars_zero_speed_derivatives(self):
        ub, vb, h, _, _, _, _, _, topo = example(1)
        wet = topo['vit'][:, 0]
        u, v = ub * wet, vb * wet
        grid = dict(rdx=np.ones_like(h), rdy=np.ones_like(h))

        def pressure(eta):
            cx, cy = remap.get_celerity(eta, topo)
            return bclinic.lmars_pgf(u, v, cx, cy, topo, grid)

        @jax.jit
        def derivatives(eta):
            speed, dspeed = jax.jvp(lambda x: remap.get_celerity(x, topo), (eta,), (wet,))
            _, tangent = jax.jvp(pressure, (eta,), (wet,))
            _, pullback = jax.vjp(pressure, eta)
            return speed, dspeed, tangent, pullback((u, v))[0]

        flags = topo['boundary_x'], topo['boundary_y']
        dedge = remap.scalar_edges(wet, *flags)
        for eta in (np.zeros_like(h), h * wet):
            speed, dspeed, tangent, adjoint = derivatives(eta)
            edges = remap.scalar_edges(eta, *flags)
            for i, depth in enumerate((topo['dzph_x'], topo['dzph_y'])):
                c = np.sqrt(np.maximum(remap.GRAVITY * (edges[i] + depth), 0))
                dc = np.divide(.5 * remap.GRAVITY * dedge[i], c,
                               out=np.zeros_like(c), where=c > 0)
                np.testing.assert_allclose(speed[i], c, rtol=TOL, atol=TOL)
                np.testing.assert_allclose(dspeed[i], dc, rtol=TOL, atol=TOL)
            self.assertTrue(np.all(np.isfinite(tangent)))
            self.assertTrue(np.all(np.isfinite(adjoint)))
            np.testing.assert_allclose(np.vdot(tangent, (u, v)), np.vdot(wet, adjoint),
                                       rtol=TOL, atol=TOL)

    def test_ordered_column_sum(self):
        shape = (3, 30, 198, 198)
        self.assertEqual(remap.vertical_sum_unroll(shape), 5)
        for other in ((6, 30, 198, 198), (2, 30, 198, 198),
                      (3, 30, 390, 390), (3, 30, 774, 774), (3, 1, 198, 198)):
            self.assertEqual(remap.vertical_sum_unroll(other), 1)

        # A tree reduction could cancel the two large terms before adding
        # the small term. The sequential Fortran sum must round it away.
        profile = np.zeros(30, dtype=DTYPE)
        large = DTYPE(4. / np.finfo(DTYPE).eps)
        profile[4:8] = (large, 1., -large, 2.)
        field = jnp.broadcast_to(jnp.asarray(profile)[None, :, None, None], shape)
        result = jax.jit(remap.vinteg)(field, jnp.ones_like(profile),
                                       jnp.ones_like(field[:, 0]), jnp.ones_like(field))
        np.testing.assert_array_equal(result, 2.)

    def test_column_transport_and_dry_faces(self):
        args = example()
        dzp, topo = args[-2:]
        state = jax.jit(restart)(*args)
        vit = topo["vit"]
        for key, edge, axis in (("utf", "ub_cx", -2), ("vtf", "vb_cy", -1)):
            velocity = np.asarray(state[key])
            wet = vit * np.roll(vit, 1, axis=axis)
            np.testing.assert_array_equal(velocity[wet == 0], 0)
            thickness = wet * dzp[:, None, None]
            depth = thickness.sum(axis=1)
            mean = (velocity * thickness).sum(axis=1) / np.where(depth == 0, 1, depth)
            # topo_init defines inverse edge depths from isd+1, jsd+1 onward.
            np.testing.assert_allclose(mean[:, 1:, 1:], state[edge][:, 1:, 1:],
                                       rtol=TOL, atol=TOL)
        np.testing.assert_array_equal(state["utf"], state["uu_cx"])
        np.testing.assert_array_equal(state["vtf"], state["vv_cy"])

    def test_stencil_orders_and_zero_wave_speed(self):
        u = jnp.arange(16, dtype=DTYPE)[None, :, None] ** 3
        u = jnp.broadcast_to(u, (1, 16, 16))
        wet = jnp.ones_like(u)
        for ng, weights in ((1, [1]), (2, [-1/6, 5/6, 1/3]),
                            (3, [1/30, -13/60, 47/60, 9/20, -1/20])):
            uc, vc = remap.to_cgrid(u, u.swapaxes(1, 2), wet, ng)
            w = np.array(weights, dtype=DTYPE)
            expected = (w @ np.arange(8-ng, 7+ng)**3 + w[::-1] @ np.arange(9-ng, 8+ng)**3) / 2
            np.testing.assert_allclose(uc[:, 8], expected, rtol=TOL, atol=TOL)
            np.testing.assert_allclose(vc[:, :, 8], expected, rtol=TOL, atol=TOL)
        corrected = remap.get_vel_vis_by_pres(u, (wet * 0, wet * 0), wet)
        np.testing.assert_array_equal(corrected, 0)

    def test_no_flow_restart(self):
        ub, vb, h, u, v, *grid = example(1)
        state = restart(ub * 0, vb * 0, h * 0, u * 0, v * 0, *grid)
        for field in state.values():
            np.testing.assert_array_equal(field, 0)

    @unittest.skipUnless(os.getenv("LICOM4_REMAP_SOURCE"), "no LICOM4_REMAP_SOURCE")
    def test_compiled_fortran(self):
        args = example(1)
        ub, vb, h, u, v, gct, sina, dzp, topo = args
        # Exercise all codes independently of the random coastline.
        codes = np.array([6, 4, 2, 16, 14, 12, 26, 24, 22, 30], dtype=np.int32)
        topo["boundary_x"] = np.resize(codes, topo["vit"].shape)
        topo["boundary_y"] = np.resize(np.where(codes == 30, 31, codes - 1), topo["vit"].shape)
        state = jax.jit(restart)(*args)
        hx, hy = remap.scalar_edges(h, topo["boundary_x"], topo["boundary_y"])
        sides = remap.scalar_sides(u[:, 0], topo["vit"][:, 0])
        values = dict(hx=hx, hy=hy, **dict(zip(("east", "west", "north", "south"), sides)))
        for key in ("ub_ct", "vb_ct", "ub_cx", "ub_cy", "vb_cx", "vb_cy",
                    "uct", "vct", "utf", "uu_cy", "vv_cx", "vtf"):
            values[key] = state[key]

        arrays = [ub, vb, h, u, v, sina, dzp, topo["vit"], topo["dzph"], topo["dzph_x"],
                  topo["dzph_y"], topo["ohbt_x"], topo["ohbt_y"], topo["boundary_x"],
                  topo["boundary_y"]]
        inputs = [a.swapaxes(-1, -2) if a.ndim > 1 else a for a in arrays]
        inputs.append(gct.transpose(0, 2, 1, 4, 3))
        data = "\n".join(" ".join(map(str, a.ravel())) for a in inputs) + "\n"
        result = compiled_reference(Path(os.environ["LICOM4_REMAP_SOURCE"]).resolve(), data)
        for key, value in values.items():
            # Only is:ie+1,js:je+1 is fully defined for the scalar LMARS stencil.
            actual = np.asarray(value)[..., 3:-2, 3:-2]
            expected = result[:actual.size].reshape(actual.shape).swapaxes(-1, -2)
            result = result[actual.size:]
            with self.subTest(field=key):
                np.testing.assert_allclose(actual, expected, rtol=TOL, atol=TOL)
        self.assertEqual(result.size, 0)


def compiled_reference(source, data):
    """Keep the original operators and replace only grid storage and FMS."""
    root = source.parents[1]
    ocn = (root / "ocn/ocn_diag.F90").read_text()
    update = ocn[ocn.index("subroutine updatebybarotr("):ocn.index("end subroutine updatebybarotr")]
    base = (root / "duogrid/duogrid_base.F90").read_text()
    coefficients = base[base.index("subroutine get_coef_poly("):].split("end subroutine")[0]
    grid = """
module constants_mod
  real, parameter :: grav=9.80665
end module
module otherop_mod
end module
module duogrid_mod
  integer, parameter :: n=16, nz=6
  type mesh
    integer :: is=4, js=4, ie=13, je=13, isd=1, jsd=1, ied=n, jed=n
    integer :: npz=nz, npx=11, npy=11, ng=3, domain=1
  end type
  type duogrid_type
    type(mesh) :: mp, fg
    real :: vit(n,n,nz), dzp(nz), dzph(n,n), dzph_x(n,n), dzph_y(n,n), ohbt(n,n)
    real :: ohbt_x(n,n), ohbt_y(n,n), a_gct(2,2,n,n), a_sina(n,n), k_poly(n,n,nz,4,5)
    real :: rdx(n,n), rdy(n,n), odzp(nz), odzt(nz), zeros2d(n,n)=0
    integer :: boundary_x(n,n,nz), boundary_y(n,n,nz)
  end type
end module
module mpp_domains_mod
  integer, parameter :: CGRID_NE=1
contains
  subroutine mpp_get_boundary(x,y,domain,wbufferx,ebufferx,sbuffery,nbuffery,gridtype)
    real :: x(:,:), y(:,:), wbufferx(:), ebufferx(:), sbuffery(:), nbuffery(:)
    integer :: domain, gridtype
    ! The real boundary routine averages each edge with this synthetic peer.
    wbufferx(:10)=-3*x(4,4:13)
    ebufferx(:10)=-3*x(14,4:13)
    sbuffery(:10)=-3*y(4:13,4)
    nbuffery(:10)=-3*y(4:13,14)
  end subroutine
end module
"""
    driver = """
#include "chtholly.inc"
program compare
  use duogrid_mod
  use polynomial_mod
  use LMARS_mod
  use remap_mod
  use vinteg_mod
  implicit none
  type operators
    contains
    procedure, nopass :: vinteg
  end type
  type(operators) :: op
  type(duogrid_type), target :: dg
  type(LMARS_type) :: lm
  type(remap_type) :: remap
  type(polynomial_type) :: poly
  real :: ub(n,n,1), vb(n,n,1), h0(n,n,1), ubct(n,n,1), vbct(n,n,1)
  real :: ubcx(n,n,1), ubcy(n,n,1), vbcx(n,n,1), vbcy(n,n,1)
  real :: u(n,n,nz), v(n,n,nz), uct(n,n,nz), vct(n,n,nz)
  real :: uucx(n,n,nz), uucy(n,n,nz), vvcx(n,n,nz), vvcy(n,n,nz)
  real :: e(n,n),w(n,n),nn(n,n),s(n,n)
  read(*,*) ub, vb, h0, u, v, dg%a_sina, dg%dzp, dg%vit, dg%dzph, dg%dzph_x, dg%dzph_y, &
            dg%ohbt_x, dg%ohbt_y, dg%boundary_x, dg%boundary_y, dg%a_gct
  call get_coef_poly(dg)
  call poly%scalar_new(u(:,:,1),e,w,nn,s,dg,1)
  call lm%initial(dg, 1, 3)
  call lm%get_celerity(h0(:,:,1))
  call remap%vector_trans_barotr(ub,vb,ubct,vbct,ubcx,ubcy,vbcx,vbcy,dg,3,h0,lm)
  call remap%vector_trans(u,v,uct,vct,uucx,uucy,vvcx,vvcy,dg,3)
  call updatebybarotr(uucx,vvcy,ubcx(:,:,1),vbcy(:,:,1),dg)
#define IJ 4:14,4:14
  print *, lm%h_bar%x(IJ), lm%h_bar%y(IJ), e(IJ), w(IJ), nn(IJ), s(IJ)
  print *, ubct(IJ,:), vbct(IJ,:), ubcx(IJ,:), ubcy(IJ,:), vbcx(IJ,:), vbcy(IJ,:)
  print *, uct(IJ,:), vct(IJ,:), uucx(IJ,:), uucy(IJ,:), vvcx(IJ,:), vvcy(IJ,:)
contains
""" + update + "\nend subroutine\n" + coefficients + "\nend subroutine\nend program\n"
    modules = [source.parent / (name + ".F90") for name in
               ("polynomial", "size", "LMARS", "boundary", "vinteg")]
    flags = ["-fdefault-real-8", "-fdefault-double-8"] if DTYPE == np.float64 else []
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "grid.F90").write_text(grid)
        (Path(tmp) / "compare.F90").write_text(driver)
        subprocess.run(["gfortran", "-std=legacy", "-ffree-line-length-none", "-fcheck=bounds",
                        *flags, "-I", root, "grid.F90", *modules, source, "compare.F90",
                        "-o", "compare"], cwd=tmp, check=True)
        run = subprocess.run(["./compare"], cwd=tmp, check=True, text=True,
                             input=data, stdout=subprocess.PIPE)
    return np.fromstring(run.stdout, sep=" ")


if __name__ == "__main__":
    unittest.main()
