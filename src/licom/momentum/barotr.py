"""
File: barotr.py
Description: Pure barotropic RK core functions for LICOM.
    Contains only the mathematical kernels — no JIT, no state declarations.

Author: Chtholly <mengleshan@mail.iap.ac.cn>
Created: 2025-09-22
Updated: 2026-12-15

REVISION HISTORY:
    22/09/2025 - Initial implementation of barotropic solver
    15/03/2026 - Unified JIT and sharding compatibility
    19/03/2026 - Refactor imports to package-level paths
    04/04/2026 - Fix JAX multidimensional UnspecifiedValue sharding issue and strip isb from jit state
    07/04/2026 - Optimized JIT static bindings and moved logic details to markdown
    13/04/2026 - Stripped to pure RK cores; all data through explicit parameters
"""

# Third-party imports
import jax

from .barotr_pure import _step_rk_logic


def _barotr_rk(state, grid, nbb, dtb, px, py, *, order, viscosity=None):
    """Advance W92. The static stage loop is unrolled while tracing."""
    beta_d = 0.0 if order == 2 else 1.0

    def advance(_, current):
        # The previous time level is fixed across all stages of one substep.
        for divisor in range(order, 0, -1):
            last = divisor == 1
            current = _step_rk_logic(
                current, grid, dt=dtb if last else dtb / divisor,
                beta_d=beta_d, is_laststep=last, px=px, py=py, viscosity=viscosity)
        return dict(current, h0p=current["h0"], ubp=current["ub"], vbp=current["vb"])

    return jax.lax.fori_loop(0, nbb, advance, state)


def _barotr_rk2_core(state, grid, nbb, dtb, px, py, *, viscosity=None):
    return _barotr_rk(state, grid, nbb, dtb, px, py, order=2, viscosity=viscosity)


def _barotr_rk3_core(state, grid, nbb, dtb, px, py, *, viscosity=None):
    return _barotr_rk(state, grid, nbb, dtb, px, py, order=3, viscosity=viscosity)
