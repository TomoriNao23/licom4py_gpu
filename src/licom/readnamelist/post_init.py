"""
File: post_init.py
Description: Decorators for handling __post_init__ logic in configuration classes,
    keeping the classes clean and focused on data definition.

Author: Chtholly <mengleshan@mail.iap.ac.cn>
Created: 2025-09-03
Updated: 2025-09-16
"""

# Standard library imports
from datetime import datetime

from .timemanager import TimeManager


def _selected_products(option, value, aliases):
    """Normalize the product list once when constructing the namelist."""
    from licom import NamelistError

    products = set()
    for token in value.lower().replace(",", " ").split():
        if token not in aliases:
            choices = ", ".join(aliases)
            raise NamelistError(f"[output] {option}: unknown product {token!r}. Choose from {choices} or leave empty.")
        products.add(aliases[token])
    return frozenset(products)


def time_config_post_init(cls):
    """Decorator: Handle all __post_init__ logic for TimeConfig class"""
    original_post_init = getattr(cls, "__post_init__", None)

    def enhanced_post_init(self):
        # Execute validation first (does not rely on cached properties)
        self.check_time_params()

        # Compute start datetime with defaults applied
        start_dt = datetime(
            self.start_year or 2000,
            self.start_month or 1,
            self.start_day or 1,
            self.start_hour or 0,
            self.start_minute or 0,
            self.start_second or 0,
        )

        # Compute end datetime using TimeManager helper
        end_dt = TimeManager.compute_end_datetime(
            start_dt,
            self.integration_years,
            self.integration_months,
            self.integration_days,
            self.integration_hours,
            self.integration_minutes,
            self.integration_seconds,
        )

        # Cache computed values
        object.__setattr__(self, "_start_datetime", start_dt)
        object.__setattr__(self, "_end_datetime", end_dt)
        object.__setattr__(
            self, "_total_integration_seconds", int((end_dt - start_dt).total_seconds())
        )

        # If there's an original __post_init__, execute it too
        if original_post_init is not None and original_post_init != enhanced_post_init:
            original_post_init(self)

    cls.__post_init__ = enhanced_post_init
    return cls


def namelist_post_init(cls):
    """Decorator: Handle all __post_init__ logic for Namelist class"""
    original_post_init = getattr(cls, "__post_init__", None)

    def enhanced_post_init(self):
        # First execute parent class __post_init__ (validate time params etc.)
        super(cls, self).__post_init__()

        # Execute validation
        self.check_namelist()

        # Compute immutable, cached values
        monthly = _selected_products("monthly_output", self.monthly_output,
                                     {"day": "day", "month": "mean", "mean": "mean", "slice": "slice"})
        yearly = _selected_products("yearly_output", self.yearly_output,
                                    {"year": "mean", "mean": "mean", "slice": "slice"})
        object.__setattr__(self, "output_products", (monthly, yearly))
        object.__setattr__(
            self,
            "_total_baroclinic_steps",
            int(self._total_integration_seconds / self.baroclinic_dt),
        )
        object.__setattr__(
            self,
            "_total_barotropic_steps",
            int(self._total_integration_seconds / self.barotropic_dt),
        )

        # If there's an original __post_init__, execute it too
        if original_post_init is not None and original_post_init != enhanced_post_init:
            original_post_init(self)

    cls.__post_init__ = enhanced_post_init
    return cls
