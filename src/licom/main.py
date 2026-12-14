"""
File: main.py
Description: Main entry point for the LICOM Ocean Model. Initializes the model
    and runs either normal simulation or debug mode based on command line arguments.

Author: Chtholly <mengleshan@mail.iap.ac.cn>
Created: 2025-09-03
Updated: 2026-12-14

REVISION HISTORY:
    03/09/2026 - Initial implementation of main program
    04/01/2026 - Added timer
    19/03/2026 - Update timer; refactor imports to package-level paths
    14/12/2026 - Synchronize the final ocean state before releasing the RCCL communicator.
"""

# Standard library imports
import contextlib
import time

# Third-party imports
import jax

from licom.distributed import initialize
from licom.readnamelist import Namelist


@contextlib.contextmanager
def jax_timer(name: str):
    """Report elapsed wall time on process zero."""
    t_start = time.perf_counter()
    yield
    if jax.process_index() == 0:
        print(f"{name} time: {time.perf_counter() - t_start:.4f} s", flush=True)


def main():
    """LICOM main program entry."""
    cfg = Namelist.create()
    distributed = initialize(cfg)
    if cfg.case == "ocean":
        from licom.kernel.native_halo import ocean_session
        from licom.ocean_model import run_ocean
        with ocean_session(cfg.halo_backend), jax_timer("Ocean.run"):
            model = run_ocean(cfg)
            jax.block_until_ready(model.state)
        return

    # Model modules can create JAX arrays during import.
    from licom.initial import Initial
    from licom.kernel import GPU_Mesh, native_halo
    from licom.mymodule import Schedule

    with jax_timer("Initial"):
        licom = Initial()
        jax.block_until_ready((Schedule._state, Schedule._consts))

    if jax.process_index() == 0:
        devices = GPU_Mesh.devices.ravel()
        print(
            f"Devices ({len(devices)}): {devices[0].platform.upper()} "
            f"[{', '.join(str(d) for d in devices)}]", flush=True
        )

    with jax_timer("Schedule.run"):
        Schedule.run(licom.momentum)
        jax.block_until_ready(Schedule._state)

    native_halo.close()
    if distributed:
        jax.distributed.shutdown()


if __name__ == "__main__":
    main()
