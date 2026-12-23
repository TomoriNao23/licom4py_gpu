"""Use the production full_rollback kernels inside one distributed shard_map."""
from functools import partial

from experiments.c1536.bridge import split_viscosity
from licom.initial import ocean_driver
from licom.initial.ocean import exchanges
from licom.momentum import bclinic
from licom.ocean_model import OceanModel
from licom.operators.viscosity import bind_viscosity
from licom.readnamelist.validators import validate_physics, viscosity_rates
from .settings import DTB, DTC, GM, PARAMS


def bind_model(q):
    """Bind the stages once per MPI-free process after loading sharded inputs."""
    if q not in (1, 2):
        raise ValueError("Expected whole faces or two cuts per axis")
    validate_physics(PARAMS)
    rates = viscosity_rates(*(PARAMS[k] for k in (
        "use_div_visc", "use_vort_visc", "div_visc_r", "vort_visc_r")))
    viscosity = bind_viscosity(DTC, rates)
    # Both modules imported exchanges directly. The tracer module uses
    # ocean_driver.exchanges and the historical fast mode uses bclinic.exchanges.
    ocean_driver.exchanges = bclinic.exchanges = partial(exchanges, px=q, py=q)
    if q == 2:
        # Share the transverse C/D velocities before each coastal stencil.
        viscosity = partial(split_viscosity, **viscosity.keywords)

    # OceanModel.__init__ prepares six whole faces on a single host. Here the
    # same inputs have already been prepared and will be read by rank.
    model = OceanModel.__new__(OceanModel)
    model.dtc, model.dtb, model.nbb, model.gm = DTC, DTB, DTC // DTB, GM
    model.physics = dict(PARAMS)
    model.am_hor = model.physics["am_hor"]
    model.restoring_days = model.physics["restoring_days"]
    model.bind_stages(viscosity)
    return model
