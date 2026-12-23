"""
File: namelist_data.py
Description: Main namelist configuration class for LICOM model, defining
    run parameters, grid settings, and GPU mesh configuration.

Author: Chtholly <mengleshan@mail.iap.ac.cn>
Created: 2025-09-03
Updated: 2026-05-14

REVISION HISTORY:
    03/09/2025 - Initial implementation of Namelist class
    16/09/2025 - Added validation
    14/05/2026 - Add async_io section
"""

# Standard library imports
from dataclasses import dataclass, field, fields
import os
from pathlib import Path
from typing import Optional, Tuple

from .loader import LoaderMixin
from .post_init import namelist_post_init
from .time_data import TimeConfig
from .validators import DEFAULT_VISC_R, validate_namelist_class, viscosity_rates


@validate_namelist_class
@namelist_post_init
@dataclass(frozen=True, slots=True)
class Namelist(TimeConfig, LoaderMixin):
    """Main namelist configuration class inheriting time configuration."""

    namelist_local = ["run_params", "time_params", "grid", "gpu_mesh", "async_io", "output",
                      "input", "physics"]

    # run_params section
    barotropic_dt: int = field(default=150, metadata={"section": namelist_local[0]})
    baroclinic_dt: int = field(default=3000, metadata={"section": namelist_local[0]})
    tracer_interval: Optional[int] = field(
        default=None, metadata={"section": namelist_local[0]}
    )
    rk_barotr: int = field(default=2, metadata={"section": namelist_local[0]})
    case: str = field(default="w92case2", metadata={"section": namelist_local[0]})
    hot: bool = field(default=False, metadata={"section": "run_params", "ocean": True})
    mode: str = field(default="auto", metadata={"section": "run_params", "ocean": True})
    report_every: int = field(default=0, metadata={"section": "run_params", "ocean": True})

    # grid section
    nx: int = field(default=96, metadata={"section": namelist_local[2]})
    ny: int = field(default=96, metadata={"section": namelist_local[2]})
    npz: int = field(default=1, metadata={"section": namelist_local[2]})
    halo: int = field(default=1, metadata={"section": namelist_local[2]})

    # mesh section (process is the total number of Slurm tasks across all nodes)
    pdev: int = field(default=1, metadata={"section": namelist_local[3]})
    px: int = field(default=1, metadata={"section": namelist_local[3]})
    py: int = field(default=1, metadata={"section": namelist_local[3]})

    halo_backend: str = field(default="jax", metadata={"section": namelist_local[3]})
    node: int = field(default=1, metadata={"section": namelist_local[3]})
    process: int = field(default=1, metadata={"section": namelist_local[3]})

    # computed once after init
    _io_layout: Tuple[int, int] = field(init=False, repr=False)
    _total_baroclinic_steps: int = field(init=False, repr=True)
    _total_barotropic_steps: int = field(init=False, repr=True)
    output_products: tuple[frozenset[str], frozenset[str]] = field(init=False, repr=False)

    # async_io section
    diag_freq: Optional[int] = field(
        default=None, metadata={"section": namelist_local[4]}
    )
    async_threads: int = field(
        default=2, metadata={"section": namelist_local[4]}
    )

    # output section (empty selections disable the corresponding product)
    experiment: str = field(default="", metadata={"section": "output", "raw": True})
    monthly_output: str = field(
        default="", metadata={"section": "output", "alias": "monthly output"}
    )
    last_status: str = field(
        default="", metadata={"section": "output", "alias": "last status"}
    )
    variable: str = field(default="", metadata={"section": "output"})
    yearly_output: str = field(
        default="", metadata={"section": "output", "alias": "yearly output"}
    )
    snapshot: str = field(default="", metadata={"section": "output", "raw": True, "ocean": True})

    # Paths in [input] are relative to root. Keep the directory across dataclasses.replace.
    _source_dir: Path = field(default_factory=Path.cwd, repr=False, compare=False)
    root: str = field(default="", metadata={"section": "input", "raw": True})
    metrics: str = field(default="", metadata={"section": "input", "raw": True})
    vertical: str = field(default="", metadata={"section": "input", "raw": True})
    grid: str = field(default="", metadata={"section": "input", "raw": True})
    kmt: str = field(default="", metadata={"section": "input", "raw": True})
    forcing: str = field(default="", metadata={"section": "input", "raw": True})
    restart: str = field(default="", metadata={"section": "input", "raw": True, "when": {"hot": True}})
    ts: str = field(default="", metadata={"section": "input", "raw": True, "when": {"hot": False}})

    # [physics] order also establishes which controls are active while parsing.
    full_rollback: bool = field(default=False, metadata={"section": "physics"})
    wet_boundaries: bool = field(default=False, metadata={"section": "physics"})
    use_div_visc: int = field(default=0, metadata={"section": "physics", "shared": True})
    use_vort_visc: int = field(default=0, metadata={"section": "physics", "shared": True})
    div_visc_r: float = field(default=DEFAULT_VISC_R, metadata={"section": "physics", "shared": True})
    vort_visc_r: float = field(default=DEFAULT_VISC_R, metadata={"section": "physics", "shared": True})
    am_hor: float = field(default=60000., metadata={"section": "physics"})
    restoring_days: float = field(default=10., metadata={"section": "physics"})
    lmars2_speed: float = field(default=3., metadata={"section": "physics"})
    isopyc_gm: bool = field(default=False, metadata={"section": "physics"})
    iso_ldd97: bool = field(default=True, metadata={"section": "physics", "when": {"isopyc_gm": True}})
    iso_bf: bool = field(default=True, metadata={"section": "physics", "when": {"isopyc_gm": True}})
    ahisop: float = field(default=1000., metadata={"section": "physics", "when": {"isopyc_gm": True}})
    gm_bf_scale: float = field(default=2000., metadata={
        "section": "physics", "when": {"isopyc_gm": True, "iso_bf": True}})
    gm_constant: float = field(default=500., metadata={
        "section": "physics", "when": {"isopyc_gm": True, "iso_bf": False}})

    @property
    def viscosity_rates(self):
        return viscosity_rates(self.use_div_visc, self.use_vort_visc, self.div_visc_r, self.vort_visc_r)

    @property
    def ocean_mode(self):
        """Resolve after pdev overrides. Match the measured A100 full-physics runs."""
        if self.mode != "auto":
            return self.mode
        loop_layouts = {(192, 1), (192, 3), (384, 1), (768, 1), (768, 3)}
        return "loop" if (self.nx, self.pdev) in loop_layouts else "resident"

    @property
    def snapshot_path(self):
        if not self.snapshot:
            return None
        name = os.path.expandvars(self.snapshot).replace("{end}", self._end_datetime.strftime("%Y%m%dT%H%M%S"))
        self._require("$" not in name, "Unresolved environment variable in snapshot")
        return (self._source_dir / Path(name).expanduser()).resolve()

    @property
    def ocean_physics(self):
        return {key: getattr(self, key) for key in physics_keys(self.isopyc_gm, self.iso_bf)}


def physics_keys(gm, bf):
    """Names used in both model construction and snapshot attributes."""
    for f in fields(Namelist):
        if f.metadata.get("section") != "physics" or f.name == "isopyc_gm":
            continue
        if LoaderMixin._enabled(f, {"isopyc_gm": gm, "iso_bf": bf}):
            yield f.name
