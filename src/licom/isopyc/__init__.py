"""LICOM4 Gent–McWilliams and isopycnal tracer mixing."""
from .tensor import isopyc_init, mixing_tensor
from .flux import isoadv, isoflux


def isopyc_mixing(tb, sb, amld, rict, topo, vertical, grid, *, sync=None,
                  iso_ldd97=True, iso_bf=True, ahisop=1000., bf_scale=2000., constant=500.):
    """Prepare tensor, implicit coefficient and eddy-induced velocity fields."""
    iso = mixing_tensor(tb, sb, topo, vertical, grid, iso_ldd97=iso_ldd97,
                        iso_bf=iso_bf, ahisop=ahisop)
    return isoadv(iso, amld, rict, topo, vertical, grid, sync=sync,
                  bf_scale=bf_scale, constant=constant)
