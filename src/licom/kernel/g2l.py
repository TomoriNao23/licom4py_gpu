"""
File: g2l.py
Description: Refactored Global-to-Local distribution logic with dynamic
             dimension detection and halo handling for different grid structures.

Author: Chtholly <mengleshan@mail.iap.ac.cn>
Updated: 2026-12-14. Document the spatial axis order used by get_spec.
"""

# Standard library imports
from typing import Any, Dict, Tuple

# Third-party imports
import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P


class Global2Local:
    # Global configuration parameters
    mesh: Mesh = None
    halo: int = 3
    nx_local: int = 0
    ny_local: int = 0
    nx: int = 0
    ny: int = 0
    npz: int = 30
    ntile: int = 6
    dtype: jnp.dtype = jnp.float64

    @classmethod
    def configure(
        cls,
        mesh,
        halo: int,
        nx_local: int,
        ny_local: int,
        nx: int,
        ny: int,
        npz: int,
        ntile: int = 6,
    ) -> None:
        """Retrieve base configuration from GPU_Mesh"""
        cls.mesh = mesh
        cls.halo = halo
        cls.nx_local = nx_local
        cls.ny_local = ny_local
        cls.nx = nx
        cls.ny = ny
        cls.npz = npz
        cls.ntile = ntile

    @classmethod
    def get_spec(cls, shape: Tuple[int, ...]) -> P:
        """
        Core logic: Dynamically detect dimensions and return PartitionSpec.
        Rules:
          1. Dimension 0 (size == ntile) is constantly mapped to 'tile'
          2. After tile and any vertical axis, the two spatial axes map to y, x.
          3. Remaining dimensions are mapped to None (no sharding)
        """
        spec_list = [None] * len(shape)
        if len(shape) > 0 and shape[0] == cls.ntile:
            spec_list[0] = "tile"

        # Full 3-D fields are laid out as (tile, z, spatial, spatial).
        # On a small grid the vertical extent can exceed the local tile width.
        has_vertical = (
            len(shape) == 4
            and shape[1] in (cls.npz, cls.npz + 1)
            and shape[2] >= cls.nx_local
            and shape[3] >= cls.ny_local
        )
        found_spatial = 0
        for i in range(2 if has_vertical else 1, len(shape)):
            # nx_local is the local width without halo points;
            # arrays with halo will inherently feature a spatial dimension strictly greater than nx_local.
            if shape[i] >= cls.nx_local and found_spatial < 2:
                spec_list[i] = "y" if found_spatial == 0 else "x"
                found_spatial += 1

        return P(*spec_list)

    @classmethod
    def distribute_pre_padded(cls, global_data: jnp.ndarray) -> jnp.ndarray:
        """
        Distribute a global array that [already incorporates the outermost Halo regions] across JAX devices.
        Every device will exactly receive a partitioned chunk of (nx_local + 2h) × (ny_local + 2h) data.
        """
        h = cls.halo
        spec = cls.get_spec(global_data.shape)
        spatial_axes = [i for i, s in enumerate(spec) if s in ("x", "y")]

        sharding = NamedSharding(cls.mesh, spec)
        if len(spatial_axes) != 2:
            return jax.make_array_from_callback(global_data.shape, sharding, global_data.__getitem__)

        axis_1, axis_2 = spatial_axes
        nx_h = cls.nx_local + 2 * h
        ny_h = cls.ny_local + 2 * h
        px = cls.mesh.shape["x"]
        py = cls.mesh.shape["y"]

        target_shape = list(global_data.shape)
        target_shape[axis_1] = py * nx_h
        target_shape[axis_2] = px * ny_h
        target_shape = tuple(target_shape)

        def slice_fn(idx):
            slc = list(idx)
            start_1 = 0 if slc[axis_1].start is None else slc[axis_1].start
            start_2 = 0 if slc[axis_2].start is None else slc[axis_2].start

            iy = start_1 // nx_h
            ix = start_2 // ny_h

            slc[axis_1] = slice(iy * cls.nx_local, iy * cls.nx_local + nx_h)
            slc[axis_2] = slice(ix * cls.ny_local, ix * cls.ny_local + ny_h)
            return global_data[tuple(slc)]

        return jax.make_array_from_callback(target_shape, sharding, slice_fn)

    @classmethod
    def distribute(cls, global_data: jnp.ndarray) -> jnp.ndarray:
        """
        Globally pad a raw array [without Halo regions] on the CPU native buffer,
        then fallback to distribute_pre_padded for sharding.
        """
        h = cls.halo
        spec = cls.get_spec(global_data.shape)
        spatial_axes = [i for i, s in enumerate(spec) if s in ("x", "y")]

        padding = [(0, 0)] * global_data.ndim
        for axis in spatial_axes:
            padding[axis] = (h, h)
        padded = np.pad(global_data, padding, mode="constant", constant_values=0)

        return cls.distribute_pre_padded(padded)

    # ---- Convenience Factory Methods ----

    @classmethod
    def full(cls, shape_key: str, value) -> jnp.ndarray:
        """Fill each local shard directly, including its own halo cells."""
        rows = cls.mesh.shape["y"] * (cls.nx_local + 2 * cls.halo)
        cols = cls.mesh.shape["x"] * (cls.ny_local + 2 * cls.halo)
        plane = (cls.ntile, rows, cols)
        layout = {
            "2d": (plane, P("tile", "y", "x")),
            "3d": ((cls.ntile, cls.npz, rows, cols), P("tile", None, "y", "x")),
            "3d1": ((cls.ntile, cls.npz + 1, rows, cols), P("tile", None, "y", "x")),
            "4d": (plane + (2, 2), P("tile", "y", "x", None, None)),
            "3d_agrid": (plane + (2,), P("tile", "y", "x", None)),
            "4d_agrid": (plane + (2, 2), P("tile", "y", "x", None, None)),
        }
        shape, spec = layout[shape_key]
        return jnp.full(shape, value, dtype=cls.dtype, device=NamedSharding(cls.mesh, spec))

    @classmethod
    def zeros(cls, shape_key: str) -> jnp.ndarray:
        return cls.full(shape_key, 0)

    @classmethod
    def allocate(cls, owner: Any, field_groups: Dict[str, Any]) -> None:
        """Batch allocate generic fields"""
        for shape_key, names in field_groups.items():
            for name in names:
                setattr(owner, name, cls.zeros(shape_key))
