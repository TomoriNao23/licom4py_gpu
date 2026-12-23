"""
File: validators.py
Description: Validation mixin for LICOM namelist configuration, providing
    time parameter and namelist validation utilities.

Author: Chtholly <mengleshan@mail.iap.ac.cn>
Created: 2025-09-03
Updated: 2026-12-14. Validate the RK order and whole-face ocean RCCL layout.
"""

# Standard library imports
from datetime import datetime
from math import isfinite


DEFAULT_VISC_R = 1. / 108.


def viscosity_rates(use_div_visc, use_vort_visc, div_visc_r, vort_visc_r):
    """Effective dimensionless coefficients shared by W92 and the forced ocean."""
    for name, switch in (("use_div_visc", use_div_visc), ("use_vort_visc", use_vort_visc)):
        if switch not in (0, 1):
            raise ValueError(f"{name} must be 0 or 1")
    for name, r in (("div_visc_r", div_visc_r), ("vort_visc_r", vort_visc_r)):
        if not isfinite(r) or r < 0:
            raise ValueError(f"{name} must be finite and nonnegative")
    return (float(div_visc_r) if use_div_visc else 0.,
            float(vort_visc_r) if use_vort_visc else 0.)


def validate_physics(options):
    """Validate only parameters consumed by the selected ocean scheme."""
    for key, value in options.items():
        if not isfinite(value) or value < 0:
            raise ValueError(f"{key} must be finite and nonnegative")
    if options.get("full_rollback", False):
        if options["wet_boundaries"] or options["am_hor"] != 0:
            raise ValueError("full_rollback requires native coasts and am_hor=0")
        if not any(viscosity_rates(*(options[k] for k in (
                "use_div_visc", "use_vort_visc", "div_visc_r", "vort_visc_r")))):
            raise ValueError("full_rollback requires a positive divergence or vorticity rate")
    if options["restoring_days"] == 0:
        raise ValueError("restoring_days must be positive")


def validate_time_params(cls):
    """Decorator: Validate time parameters for configuration classes"""

    # Add validation method to the class
    def check_time_params(self) -> None:
        if getattr(self, "start_month") is not None:
            self._require(
                1 <= self.start_month <= 12, "Start month must be between 1 and 12"
            )
        if getattr(self, "start_day") is not None:
            self._require(
                1 <= self.start_day <= 31, "Start day must be between 1 and 31"
            )
        if getattr(self, "start_hour") is not None:
            self._require(
                0 <= self.start_hour <= 23, "Start hour must be between 0 and 23"
            )
        if getattr(self, "start_minute") is not None:
            self._require(
                0 <= self.start_minute <= 59, "Start minute must be between 0 and 59"
            )
        if getattr(self, "start_second") is not None:
            self._require(
                0 <= self.start_second <= 59, "Start second must be between 0 and 59"
            )
        if getattr(self, "start_year") is not None:
            self._require(self.start_year > 0, "Start year must be positive")

        try:
            datetime(
                getattr(self, "start_year") or 2000,
                getattr(self, "start_month") or 1,
                getattr(self, "start_day") or 1,
                getattr(self, "start_hour") or 0,
                getattr(self, "start_minute") or 0,
                getattr(self, "start_second") or 0,
            )
        except ValueError as e:
            self._require(False, f"Invalid start date: {e}")

        integration_specified = any(
            [
                getattr(self, "integration_years"),
                getattr(self, "integration_months"),
                getattr(self, "integration_days"),
                getattr(self, "integration_hours"),
                getattr(self, "integration_minutes"),
                getattr(self, "integration_seconds"),
            ]
        )
        self._require(
            integration_specified,
            "At least one integration time component must be specified",
        )

        time_fields = [
            "integration_years",
            "integration_months",
            "integration_days",
            "integration_hours",
            "integration_minutes",
            "integration_seconds",
        ]
        for field_name in time_fields:
            value = getattr(self, field_name)
            if value is not None:
                self._require(value > 0, f"{field_name} must be positive if specified")

    # Add helper method to the class
    def _require(self, condition: bool, message: str) -> None:
        if not condition:
            # Local application imports
            from licom import NamelistError

            raise NamelistError(message)

    # Attach methods to the class
    cls.check_time_params = check_time_params
    cls._require = _require

    return cls


def validate_namelist_class(cls):
    """Decorator: Validate Namelist class parameters and add validation methods"""

    # Add validation method to the class
    def check_namelist(self) -> None:
        try:
            viscosity_rates(self.use_div_visc, self.use_vort_visc, self.div_visc_r, self.vort_visc_r)
        except ValueError as exc:
            self._require(False, str(exc))

        # run_params validations
        self._require(
            self.baroclinic_dt > 0, "baroclinic_dt must be greater than zero."
        )
        self._require(
            self._total_integration_seconds >= self.baroclinic_dt,
            "total_integration_seconds must be at least as large as baroclinic_dt.",
        )
        self._require(
            self._total_integration_seconds % self.baroclinic_dt == 0,
            "total_integration_seconds must be divisible by baroclinic_dt.",
        )
        self._require(
            self.barotropic_dt > 0, "barotropic_dt must be greater than zero."
        )
        self._require(self.rk_barotr in (2, 3), "rk_barotr must be 2 or 3")
        self._require(
            self.baroclinic_dt % self.barotropic_dt == 0,
            "baroclinic_dt must be an integer multiple of barotropic_dt.",
        )
        self._require(
            self.tracer_interval is None or self.tracer_interval > 0,
            "Tracer frequency must be a positive integer or None",
        )
        self._require(
            self.barotropic_dt <= self.baroclinic_dt,
            "Barotropic time step must be less than baroclinic time step",
        )

        self._require(self.async_threads > 0, "async_threads must be positive")
        self._require(self.last_status.strip().lower() in ("", "day", "month", "slice"),
                      "last_status must be empty, day, month, or slice")

        # grid validations
        self._require(self.nx > 0 and self.ny > 0, "nx, ny must be positive")
        self._require(self.halo >= 0, "halo must be non-negative")
        self._require(self.npz > 0, "npz must be positive")

        # device mesh and Slurm layout
        if self.case == "ocean":
            self._require(self.halo_backend in ("jax", "rccl"),
                          "Ocean halo_backend must be jax or rccl")
            if self.halo_backend == "rccl":
                self._require(self.pdev in (2, 3, 6), "Ocean RCCL requires pdev=2, 3 or 6")
        else:
            self._require(self.halo_backend in ("jax", "mpi", "nccl"),
                          "halo_backend must be jax, mpi, or nccl")
        self._require(self.px > 0 and self.py > 0, "px, py must be positive")
        self._require(self.pdev > 0, "pdev must be positive")
        self._require(self.px == self.py, "Rotated cube-face edges require px == py")
        self._require(6 % self.pdev == 0, "pdev must divide the six cube faces evenly")
        self._require(
            self.nx % self.px == 0 and self.ny % self.py == 0,
            "nx must be divisible by px and ny by py",
        )
        self._require(self.node > 0 and self.process > 0, "node and process must be positive")
        self._require(self.process % self.node == 0, "process must be a multiple of node")
        self._require(
            (self.pdev * self.px * self.py) % self.process == 0,
            "pdev * px * py must be a multiple of process",
        )
        # The grid generator uses nx to build both axes of every cube face.
        self._require(self.nx == self.ny, "Square duogrid faces require nx == ny")
        if self.case == "ocean":
            self._require(self.nx in (192, 384, 768) and self.npz == 30 and self.halo == 3,
                          "Ocean requires C192, C384 or C768, npz=30 and halo=3")
            self._require(self.node == self.process == self.px == self.py == 1,
                          "Ocean requires node=process=px=py=1 for whole faces")
            self._require(self.rk_barotr == 2 and self.tracer_interval in (None, 1),
                          "Ocean uses RK2 and one tracer update per baroclinic step")
            self._require(7200 % self.baroclinic_dt == 0, "baroclinic_dt must divide 7200 seconds")
            self._require(self._start_datetime.time() == datetime.min.time(), "Ocean starts at midnight")
            self._require(self.mode in ("auto", "reference", "resident", "loop"), "Unknown ocean stepping mode")
            self._require(self.report_every >= 0, "report_every must be nonnegative")
            self._require(bool(self.root.strip()), "Missing [input] root")
            self._require(not self.hot or self.nx == 192 or self.restart,
                          f"C{self.nx} hot start needs [input] restart")
            self._require(not any((self.monthly_output, self.yearly_output, self.last_status,
                                   self.variable, self.experiment, self.diag_freq)),
                          "The ocean entry uses [output] snapshot")
            try:
                validate_physics(self.ocean_physics)
            except ValueError as exc:
                self._require(False, str(exc))

    # Attach method to the class
    cls.check_namelist = check_namelist

    return cls
