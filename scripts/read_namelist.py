#!/usr/bin/env python3
"""Read the LICOM device layout without importing the model or JAX."""

import argparse
import configparser
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("namelist", nargs="?", type=Path, default=Path("scripts/namelist"))
    parser.add_argument("--make", action="store_true", help="print named Make variables")
    parser.add_argument("--halo-backend", action="store_true", help="print the halo backend")
    args = parser.parse_args()
    config = configparser.ConfigParser()
    try:
        with args.namelist.open(encoding="utf-8") as stream:
            config.read_file(stream)
        nx = config.getint("grid", "nx", fallback=96)
        ny = config.getint("grid", "ny", fallback=96)
        mesh = config["gpu_mesh"]
        px, py, pdev = (mesh.getint(key, 1) for key in ("px", "py", "pdev"))
        backend = mesh.get("halo_backend", "jax")
        nodes = mesh.getint("node", 1)
        ranks = mesh.getint("process", 1)
    except (OSError, ValueError, KeyError, configparser.Error) as exc:
        parser.error(str(exc))

    if backend not in ("jax", "mpi", "nccl"):
        parser.error("halo_backend must be jax, mpi, or nccl")
    devices = px * py * pdev
    if min(nx, ny, px, py, pdev, nodes, ranks) < 1:
        parser.error("grid, mesh, node and process counts must be positive")
    if px != py:
        parser.error("Rotated cube-face edges require px == py")
    if 6 % pdev:
        parser.error("pdev must divide the six cube faces evenly")
    if nx % px or ny % py:
        parser.error("nx must be divisible by px and ny by py")
    if ranks % nodes or devices % ranks:
        parser.error("process must be divisible by node, and pdev * px * py by process")
    # duogrid_C{nx}.npz uses nx for both horizontal dimensions.
    if nx != ny:
        parser.error("Square duogrid faces require nx == ny")
    if args.halo_backend:
        print(backend)
    elif args.make:
        layout = {
            "NAMELIST_HALO_BACKEND": backend,
            "GRID_NX": nx,
            "MESH_PX": px,
            "MESH_PY": py,
            "MESH_PDEV": pdev,
            "DEVICES": devices,
            "NODES": nodes,
            "RANKS": ranks,
            "RANKS_PER_NODE": ranks // nodes,
            "DEVICES_PER_NODE": devices // nodes,
            "DEVICES_PER_RANK": devices // ranks,
        }
        print(" ".join(f"{name}={value}" for name, value in layout.items()))
    else:
        print(nx, px, py, pdev, devices, nodes, ranks)


if __name__ == "__main__":
    main()
