"""
File: momentum_data.py
Description: Updated MomentumData class with all fields required for barotropic time stepping.

Author: Chtholly <mengleshan@mail.iap.ac.cn>
Created: 2025-09-22
Updated: 2026-12-15
REVISION HISTORY:
    2025-09-22 - Chtholly added missing fields for barotropic computation
    2025-09-24 - Chtholly added LMARS related fields
"""

from licom.kernel import Global2Local
from .data_abc import DataABC


def barotropic_state(*, h0=None, ub=None, vb=None):
    """Allocate W92 on the configured mesh. The arrays themselves define the state."""
    def zero():
        return Global2Local.zeros("2d")

    # Analytical starts share immutable current and previous values. The
    # standalone scratch workspace gets independent buffers for each field.
    def initial(value):
        return zero() if value is None else value

    return dict(
        h0=initial(h0), h0p=initial(h0), ub=initial(ub), vb=initial(vb),
        ubp=initial(ub), vbp=initial(vb),
        celerity_x=zero(), celerity_y=zero(), ub_ct=zero(), vb_ct=zero(),
        ub_cx=zero(), ub_cy=zero(), vb_cx=zero(), vb_cy=zero(), advx=zero(), advy=zero(),
        pax=zero(), pxb=zero(), whx=zero(), pay=zero(), pyb=zero(), why=zero(), wgp=zero(),
    )


class MomentumData(DataABC):
    """Standalone workspace for callers that also need the 3-D scratch fields."""

    _field = {
        "2d": ("h0f", "h0bf", "dlub", "dlvb"),
        "3d": ("ua", "va", "uap", "vap"),
        "3d1": ("w",),
    }

    def __init__(self):
        super().__init__()
        vars(self).update(barotropic_state())
