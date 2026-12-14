#!/usr/bin/env python3
"""Remap LICOM NetCDF output to the reference FRE longitude–latitude grid."""

import argparse
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from netCDF4 import Dataset
from scipy.sparse import csr_matrix


NATIVE_DIMS = ("tile", "i", "j")
TARGET_DIMS = ("grid_yt", "grid_xt")
AXES = ("grid_yt", "grid_xt", "grid_yt_bnds", "grid_xt_bnds")


class ConservativeMap:
    """FRE exchange areas grouped into disjoint bands of destination rows."""

    def __init__(self, weights, side, workers):
        if workers < 1:
            raise ValueError("workers must be at least one")
        self.nlat, self.nlon = (len(weights.dimensions[d]) for d in TARGET_DIMS)
        self.workers = min(workers, self.nlat)
        tile = np.asarray(weights["tile1"][:], dtype=np.int32) - 1
        ij = np.asarray(weights["tile1_cell"][:], dtype=np.int32) - 1
        xy = np.asarray(weights["tile2_cell"][:], dtype=np.int32) - 1
        area = np.asarray(weights["xgrid_area"][:], dtype=np.float64)
        if (tile.shape != area.shape or ij.shape != (len(tile), 2)
                or xy.shape != ij.shape or not len(tile)):
            raise ValueError("Invalid FRE exchange-grid dimensions")
        if (tile.min() != 0 or tile.max() != 5 or ij.min() < 0
                or ij[:, 0].max() != side-1 or ij[:, 1].max() != side-1):
            raise ValueError(f"FRE source indices do not match the six C{side} faces")
        if (xy.min() < 0 or xy[:, 0].max() >= self.nlon or xy[:, 1].max() >= self.nlat
                or not np.isfinite(area).all() or np.any(area <= 0)):
            raise ValueError("Invalid FRE destination indices or exchange areas")

        # FRE stores one-based (i,j) pairs. LICOM fields in the NetCDF are
        # (tile,i,j); flatten with j as the innermost axis.
        source = (tile * side + ij[:, 0]) * side + ij[:, 1]
        dest = xy[:, 1] * self.nlon + xy[:, 0]
        order = np.argsort(dest, kind="stable")  # retain FRE's sum order within each cell
        source, area = source[order], area[order]
        ptr = np.empty(self.nlat * self.nlon + 1, dtype=np.int32)
        ptr[0] = 0
        np.cumsum(np.bincount(dest, minlength=ptr.size-1), out=ptr[1:])
        if np.any(np.diff(ptr) == 0):
            raise ValueError("FRE exchange grid leaves uncovered target cells")

        self.bands = []
        ones = np.ones(6 * side * side)
        edges = np.linspace(0, self.nlat, self.workers + 1, dtype=int) * self.nlon
        for start, stop in zip(edges[:-1], edges[1:]):
            links = slice(ptr[start], ptr[stop])
            matrix = csr_matrix((area[links], source[links], ptr[start:stop+1] - ptr[start]),
                                shape=(stop-start, ones.size))
            self.bands.append((slice(start, stop), matrix, matrix @ ones))

    def apply(self, values, missing, executor):
        values = np.asarray(values, dtype=np.float64).ravel()
        valid = None
        if missing is not None:
            mask = values == missing
            if mask.any():
                values = np.where(mask, 0., values)
                valid = (~mask).astype(np.float64)

        result = np.empty(self.nlat * self.nlon)

        def remap_band(band):
            rows, matrix, full_area = band
            numerator = matrix @ values
            if valid is None:
                result[rows] = numerator / full_area
            else:
                area = matrix @ valid
                result[rows] = missing
                np.divide(numerator, area, out=result[rows], where=area > 0)

        if self.workers == 1:
            remap_band(self.bands[0])
        else:
            # SciPy's sparse matvec releases the GIL. Each task writes its
            # own rows, even when the file contains only one field at one time.
            for _ in executor.map(remap_band, self.bands):
                pass
        return result.reshape(self.nlat, self.nlon)


def _variable(destination, original, dims):
    attrs = {k: original.getncattr(k) for k in original.ncattrs()}
    fill = attrs.pop("_FillValue", None)
    copied = destination.createVariable(original.name, original.dtype, dims, fill_value=fill)
    copied.setncatts(attrs)
    # Copy packed coordinate bytes and apply a scalar's affine packing only
    # once. Native LICOM writes unpacked float64 state variables.
    copied.set_auto_maskandscale(False)
    return copied


def _copy_group(source, output, weights, mapping, executor):
    output.setncatts({k: source.getncattr(k) for k in source.ncattrs()})
    for name, dim in source.dimensions.items():
        if name not in NATIVE_DIMS:
            output.createDimension(name, None if dim.isunlimited() else len(dim))
    if source.parent is None:
        for name in (*TARGET_DIMS, "bnds"):
            output.createDimension(name, len(weights.dimensions[name]))
    # Independent group reads (e.g. xarray.open_dataset(group="monthly"))
    # should find both the horizontal coordinates and their bounds.
    for name in AXES:
        axis = weights[name]
        _variable(output, axis, axis.dimensions)[:] = axis[:]

    for name, var in source.variables.items():
        dims = var.dimensions
        if not any(d in NATIVE_DIMS for d in dims):
            _variable(output, var, dims)[:] = var[:]
            continue
        if dims[-3:] != NATIVE_DIMS:
            raise ValueError(f"Unexpected native spatial dimensions for {name}: {dims}")
        field = _variable(output, var, dims[:-3] + TARGET_DIMS)
        field.interp_method = "conserve_order1"
        missing = getattr(var, "missing_value", getattr(var, "_FillValue", None))
        for index in np.ndindex(var.shape[:-3]):
            field[index] = mapping.apply(var[index], missing, executor)
    for name, group in source.groups.items():
        _copy_group(group, output.createGroup(name), weights, mapping, executor)


def regrid(input_path, output_path, workers, weight_path=None):
    """Stream native fields one horizontal plane at a time into a global file."""
    input_path, output_path = Path(input_path), Path(output_path)
    with Dataset(input_path) as source:
        if not set(NATIVE_DIMS).issubset(source.dimensions):
            raise ValueError("Input must be a LICOM NetCDF with tile, i, j dimensions")
        tiles, side, nj = (len(source.dimensions[d]) for d in NATIVE_DIMS)
        if tiles != 6 or side != nj:
            raise ValueError("Expected six square cubed-sphere faces")
        if weight_path is None:
            weight_path = Path(__file__).resolve().parent / "weights" / f"C{side}_remap.nc"
        weight_path = Path(weight_path)
        if output_path.resolve() in (input_path.resolve(), weight_path.resolve()):
            raise ValueError("Output must have a different path from input and weights")
        if not weight_path.is_file():
            raise FileNotFoundError(f"No FRE conserve_order1 weights for C{side} at {weight_path}")
        with Dataset(weight_path) as weights:
            source.set_auto_maskandscale(False)
            weights.set_auto_maskandscale(False)
            mapping = ConservativeMap(weights, side, workers)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=output_path.parent, prefix=f".{output_path.name}.",
                                    suffix=".tmp", delete=False) as handle:
                temporary = Path(handle.name)
            try:
                with Dataset(temporary, "w") as out, ThreadPoolExecutor(mapping.workers) as executor:
                    _copy_group(source, out, weights, mapping, executor)
                    if "grid_file" in out.ncattrs():
                        out.renameAttribute("grid_file", "source_grid_file")
                    out.horizontal_grid = "Global regular longitude-latitude grid"
                    out.interp_method = "conserve_order1"
                    out.remap_weights = weight_path.name
                    out.vector_treatment = "Scalar interpolation of each native model component"
                os.replace(temporary, output_path)
            finally:
                temporary.unlink(missing_ok=True)
    return output_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="native LICOM output NetCDF")
    parser.add_argument("-o", "--output", type=Path, help="default: <input stem>_latlon.nc")
    parser.add_argument("--weights", type=Path, help="FRE exchange file with reference grid axes")
    parser.add_argument("-j", "--workers", type=int, help="CPU workers (default: allocated CPUs)")
    args = parser.parse_args()
    workers = args.workers
    if workers is None:
        cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
        workers = min(cpus or 1, int(os.environ.get("SLURM_CPUS_PER_TASK", cpus or 1)))
    out = args.output or args.input.with_name(args.input.stem + "_latlon.nc")
    print(regrid(args.input, out, workers, args.weights))


if __name__ == "__main__":
    main()
