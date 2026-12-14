"""
File: diag.py
Description: Diagnostic methods for LICOM model using native JAX sharding.
             Correctly aggregates per-shard statistics to avoid double-counting
             halo regions at internal partition boundaries.

Author: Chtholly <mengleshan@mail.iap.ac.cn>
Created: 2026-03-15
Updated: 2026-05-14

REVISION HISTORY:
    15/03/2026 - Refactor from MPI to JAX
    14/05/2026 - diagnostics using async

"""

import numpy as np

from licom.kernel import GPU_Mesh


DIAGNOSTIC_FIELDS = ("h0", "ub", "vb")


def local_statistics(blocks):
    """Summarize physical cells on this CPU; input blocks have no halos."""
    maxima = [block.max() for block in blocks]
    minima = [block.min() for block in blocks]
    return np.array([np.max(maxima), np.min(minima),
                     sum(block.sum(dtype=np.float64) for block in blocks),
                     sum(block.size for block in blocks)], dtype=np.float64)


def combine_statistics(summaries):
    """Combine the per-rank (maximum, minimum, sum, count) rows."""
    maxima, minima, totals, counts = np.asarray(summaries).transpose(2, 0, 1)
    return np.column_stack((maxima.max(axis=0), minima.min(axis=0),
                            totals.sum(axis=0) / counts.sum(axis=0)))


def interior_statistics(fields):
    """Compute (max, min, mean) over physical cells of each global field."""
    h = GPU_Mesh.halo
    nx, ny = GPU_Mesh.nx_local, GPU_Mesh.ny_local
    rows = []
    for field in fields:
        blocks = field.reshape(
            field.shape[0], GPU_Mesh.py, nx + 2 * h, GPU_Mesh.px, ny + 2 * h
        )
        interior = blocks[:, :, h:h + nx, :, h:h + ny]
        rows.append((interior.max(), interior.min(), interior.mean()))
    return rows


def print_statistics(time_str, rows):
    lines = [time_str, "                  max                  min                 mean"]
    for field, (maximum, minimum, mean) in zip(DIAGNOSTIC_FIELDS, rows):
        lines.append(f"Global {field}: {maximum:20.16f}  {minimum:20.16f}  {mean:20.16f}")
    lines.append("------------------------------------------------")
    print("\n".join(lines), flush=True)


def add_diag_methods(cls):
    def print_global_diag(self, time_str):
        """Print diagnostics for fields previously copied to the host."""
        print_statistics(time_str, interior_statistics((self.h0, self.ub, self.vb)))

    cls.print_global_diag = print_global_diag
    return cls
