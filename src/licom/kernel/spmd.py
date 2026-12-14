"""
File: spmd.py
Description: SPMD compilation wrapper for LICOM.
    Provides the translation layer between global distributed arrays
    and local shard execution via shard_map + JIT.

    All data is passed explicitly through (state, consts) — no monkey-patching.

Author: Chtholly <mengleshan@mail.iap.ac.cn>
Created: 2026-04-07
Updated: 2026-12-15

REVISION HISTORY:
    07/04/2026 - Initial implementation with monkey-patching
    13/04/2026 - Eliminated monkey-patching; all data through explicit parameters
    14/05/2026 - Updated comments
"""

# Third-party imports
import jax
from jax import jit
from jax.experimental.shard_map import shard_map
from jax.sharding import NamedSharding, PartitionSpec as P

# Local application imports
from licom.kernel import GPU_Mesh


def _sh(x):
    return getattr(x, "sharding", None)


def _spec(x):
    sh = _sh(x)
    return sh.spec if sh is not None else P()


def make_spmd_jit(core_fn, state, consts, static_argnums=(2, 3), *, replicated_args=0):
    """
    JIT parallel compilation wrapper for distributed processing.
    All grid data is passed explicitly through state/consts — no singleton patching.

    Args:
        core_fn: Pure function, signature (state, consts, *replicated_args, *static_args)
        state: Named pytree of state arrays with their sharding layouts
        consts: Named pytree of read-only grid arrays
        replicated_args: Number of dynamic, replicated operands following consts
        static_argnums: Which wrapper args are static constants (default: args 2, 3)
    """
    # Extract shard specs for shard_map in/out
    state_specs = jax.tree_util.tree_map(_spec, state)
    consts_specs = jax.tree_util.tree_map(_spec, consts)

    # Extract shardings for JIT in/out
    state_sh = jax.tree_util.tree_map(_sh, state)
    consts_sh = jax.tree_util.tree_map(_sh, consts)

    scalar_specs = (P(),) * replicated_args
    scalar_shardings = (NamedSharding(GPU_Mesh.mesh, P()),) * replicated_args

    def wrapper(s, c, *args):
        def map_fn(s_inner, c_inner, *scalars):
            return core_fn(s_inner, c_inner, *scalars, *args[replicated_args:])

        sharded_fn = shard_map(
            map_fn,
            mesh=GPU_Mesh.mesh,
            in_specs=(state_specs, consts_specs, *scalar_specs),
            out_specs=state_specs,
            check_rep=False,
        )
        return sharded_fn(s, c, *args[:replicated_args])

    return jit(
        wrapper,
        static_argnums=static_argnums,
        in_shardings=(state_sh, consts_sh, *scalar_shardings),
        out_shardings=state_sh,
    )
