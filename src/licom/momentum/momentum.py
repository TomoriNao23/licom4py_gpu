"""Standalone W92 state and time-stepping parameters.

Author: Chtholly <mengleshan@mail.iap.ac.cn>
Created: 2025-09-22
Updated: 2026-12-15. Keep the model state and grid in named JAX pytrees.
"""
from licom.mymodule.diag import DIAGNOSTIC_FIELDS, interior_statistics, print_statistics


class Momentum:
    """Hold only the fields used by the standalone two-dimensional solver."""

    def __init__(self, namelist):
        from licom.initial.w92_field import initialize_w92

        self.nbb = namelist.baroclinic_dt // namelist.barotropic_dt
        self.dtb = float(namelist.barotropic_dt)
        self.rk_barotr = namelist.rk_barotr
        self.state, self.grid = initialize_w92(namelist.case, viscosity=any(namelist.viscosity_rates))

    def print_global_diag(self, time_str):
        fields = (self.state[name] for name in DIAGNOSTIC_FIELDS)
        print_statistics(time_str, interior_statistics(fields))
