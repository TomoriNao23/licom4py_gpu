"""Experimental split-face bindings. All ocean equations are from JAX 37175d4."""
from functools import partial
import jax
import jax.numpy as jnp

def install_transport():
    """Enable the two extra NCCL plans only inside this experiment."""
    from licom.kernel import communication as comm
    transport = comm.native_halo
    transport.install_inner(comm.Communication.mesh)

    @classmethod
    def inner(cls, field, mesh_axis, array_axis):
        size = cls.mesh.shape[mesh_axis]
        if size == 1:
            return field
        return transport.inner_strips(field, mesh_axis, array_axis, cls.halo,
                                      jax.lax.axis_index(mesh_axis), size)
    comm.Communication._exchange_internal_halo = inner
    return transport

def split_viscosity(u, v, ut, vt, uc, ud, vd, vc, grid, **options):
    """Supply the transverse neighbors needed by coastal stress differences.

    LMARS and physical tile-edge averaging finish on owned rows/columns.
    Before the 2-by-3 stencil, relay the resulting normal and tangential
    velocities across cuts *within* a face, preserving its outer boundary.
    Pair C/D arrays so this takes two neighbor exchanges per evaluation.
    """
    from licom.kernel import Communication
    from licom.operators.viscosity import momentum_viscosity
    along = Communication._exchange_internal_halo
    uc, vd = along(jnp.stack((uc, vd)), "x", -1)
    vc, ud = along(jnp.stack((vc, ud)), "y", -2)
    return momentum_viscosity(u, v, ut, vt, uc, ud, vd, vc, grid, **options)


def bind_model(params, dtc, dtb, q):
    """Match OceanModel's stages inside a single outer shard_map."""
    from licom import ocean_model as ocean
    from licom.initial import ocean_driver
    from licom.initial.ocean import exchanges
    from licom.momentum import bclinic
    from licom.readnamelist.validators import validate_physics, viscosity_rates
    from licom.operators.viscosity import bind_viscosity
    if not (dtb > 0 and dtc > 0 and dtc % dtb == 0 and 7200 % dtc == 0):
        raise ValueError((dtb,dtc))
    validate_physics(params)
    rates = viscosity_rates(params["use_div_visc"], params["use_vort_visc"],
                            params["div_visc_r"], params["vort_visc_r"])
    # Both modules imported exchanges directly. Never leave either with px=py=1.
    ocean_driver.exchanges = bclinic.exchanges = partial(exchanges, px=q, py=q)
    model = ocean.OceanModel.__new__(ocean.OceanModel)
    model.dtc, model.dtb, model.nbb, model.gm = dtc, dtb, dtc//dtb, True
    model.am_hor = params["am_hor"]
    model.restoring_days = params["restoring_days"]
    model.physics = dict(params)
    model._rt = ocean.density_step
    model._mix = ocean.mixing_step
    viscosity = bind_viscosity(dtc, rates)
    if q > 1 and viscosity is not None:
        viscosity = partial(split_viscosity, **viscosity.keywords)
    common = dict(dtc=float(dtc), am_hor=model.am_hor, hmix="login01", viscosity=viscosity)
    model._rc = partial(ocean.readyc, **common)
    model._bt = partial(ocean.barotropic, dtb=float(dtb), nbb=model.nbb, **common)
    model._bc = partial(ocean.baroclinic, nbb=model.nbb,
                        lmars2_speed=params["lmars2_speed"], **common)
    model._ts = partial(ocean.tracer_step, gm=True, dts=float(dtc),
                        iso_ldd97=params["iso_ldd97"], iso_bf=params["iso_bf"],
                        ahisop=params["ahisop"], gm_bf_scale=params["gm_bf_scale"],
                        gamma=1./(model.restoring_days*86400.))
    model._adjust = ocean.adjust
    model._finite = lambda *xs: jnp.all(jnp.stack([jnp.all(jnp.isfinite(x)) for x in xs]))
    return model
