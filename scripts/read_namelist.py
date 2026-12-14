#!/usr/bin/env python3
"""Read the LICOM device layout without importing the model or JAX."""

import argparse
import configparser
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from licom import NamelistError
from licom.readnamelist import Namelist


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("namelist", nargs="?", type=Path, default=Path("scripts/namelist"))
    parser.add_argument("--make", action="store_true", help="print named Make variables")
    parser.add_argument("--halo-backend", action="store_true", help="print the halo backend")
    args = parser.parse_args()
    try:
        cfg = Namelist.create(args.namelist)
    except (OSError, NamelistError, ValueError, KeyError, configparser.Error) as exc:
        parser.error(str(exc))
    nx, px, py, pdev = cfg.nx, cfg.px, cfg.py, cfg.pdev
    backend, nodes, ranks = cfg.halo_backend, cfg.node, cfg.process
    devices = px * py * pdev
    if args.halo_backend:
        print(backend)
    elif args.make:
        layout = {
            "IS_OCEAN": int(cfg.case == "ocean"),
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
