"""Experimental full-ocean C1536 settings, separate from the production Namelist."""
import hashlib
import os
from datetime import datetime
from pathlib import Path
from licom.initial.ocean_files import OceanFiles

N = 1536
ROOT = Path(os.environ.get("C1536_ROOT", "/work/mh0033/m301344/licom4_scale/C1536")).resolve()
GRID = ROOT / "duogrid_ocean_full_C1536.npz"
INPUT = ROOT / "inputdata" / "C1536"
NATIVE = str(Path(os.environ.get("C1536_FRC_DIR", INPUT)) / "2026-02-24.frc.C1536.tile{tile}.nc")
FALLBACK = str(ROOT / "benchmark_frc_from_C768" / "C768-parent.tile{tile}.nc")
CHOICE = os.environ.get("C1536_FRC", "native").lower()
if CHOICE not in ("native", "c768"):
    raise ValueError("Set C1536_FRC=native (default) or explicitly select C1536_FRC=c768")
FILES = OceanFiles(
    ROOT / "inputdata" / "vertical_grd.nc",
    str(INPUT / "20000101.grid_spec.tile{tile}.nc"),
    str(INPUT / "2026-05-05.kmt_C1536.lev30.tile{tile}.nc"),
    NATIVE if CHOICE == "native" else FALLBACK,
    str(INPUT / "2026-03-02.C1536.lev30.TSinitial.tile{tile}.nc"),
)
START = datetime(2115, 1, 1)
FORCING = ("Native C1536 monthly forcing 2026-02-24" if CHOICE == "native" else
           "C768 monthly forcing replicated 2x2 on C1536 (not native C1536 forcing)")
PARAMS = dict(wet_boundaries=True, am_hor=0., use_div_visc=1, use_vort_visc=1,
              div_visc_r=1./108., vort_visc_r=1./432., restoring_days=10.,
              lmars2_speed=3., iso_ldd97=True, iso_bf=True, ahisop=1000., gm_bf_scale=2000.)
DTB, DTC = 6, 150


def source_digest():
    """Identify the loaded ocean modules and this experiment's numerical code."""
    import licom
    src = Path(licom.__file__).resolve().parent
    exp = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for root, paths in [(src, sorted(src.rglob('*.py'))),
                        (exp, [exp / name for name in ('settings.py', 'bridge.py', 'shards.py',
                                'checkpoint.py', 'diagnostics.py', 'prepare.py', 'run.py')])]:
        for path in paths:
            if not path.name.startswith('.'):
                digest.update(str(path.relative_to(root)).encode() + b'\0')
                digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()
