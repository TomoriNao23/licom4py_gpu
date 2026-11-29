"""Exact point-to-point payloads for square cubed-sphere decompositions."""

from typing import NamedTuple, Optional

import numpy as np

from .face_routes import build_block_halo_sources


class NeighborPlan(NamedTuple):
    """Counts are horizontal points. Packet order is ascending peer, then blocks."""

    send_counts: np.ndarray
    receive_counts: np.ndarray
    send_index: np.ndarray
    receive_edge: np.ndarray
    receive_corner: Optional[np.ndarray]
    corner_received: Optional[np.ndarray]


def _pack_plan(sources, partitions, halo, width, boundary):
    ranks, faces, _ = sources.edge_strip.shape
    depth = 1 if boundary else halo
    edge_points = np.arange(depth * width, dtype=np.int32).reshape(depth, width)
    receive_edge = np.zeros((ranks, faces, 4, depth, width), dtype=np.int32)
    receive_corner = None if boundary else np.zeros((ranks, faces, 4, halo, halo), dtype=np.int32)
    send_counts = np.zeros((ranks, ranks), dtype=np.int64)
    blocks = {}

    def route(dest, global_strip, points, received):
        src, local_strip = divmod(int(global_strip), 4 * faces)
        index = local_strip * depth * width + points
        blocks.setdefault((src, dest), []).append((index, received))
        send_counts[src, dest] += index.size

    for dest in range(ranks):
        x, y = divmod(dest % partitions**2, partitions)
        # E, W, N, S in the model's edge order.
        exterior = (x == partitions - 1, x == 0, y == partitions - 1, y == 0)
        for face in range(faces):
            for side in range(4):
                if boundary and not exterior[side]:
                    continue
                points = edge_points[:, ::-1] if sources.edge_reversed[dest, face, side] else edge_points
                route(dest, sources.edge_strip[dest, face, side], points, receive_edge[dest, face, side])

            if boundary:
                continue
            for corner in range(4):
                if sources.corner_received[dest, corner]:
                    idx = (dest, face, corner)
                    points = sources.corner_depth[idx] * width + sources.corner_along[idx]
                    route(dest, sources.corner_strip[idx], points, receive_corner[idx])

    # Each rank reserves its JAX static buffer. Only the count for that peer is sent.
    send_index = np.zeros((ranks, send_counts.sum(axis=1).max()), dtype=np.int32)
    send_cursor = np.zeros(ranks, dtype=np.int64)
    receive_cursor = np.zeros(ranks, dtype=np.int64)
    for (src, dest), segments in sorted(blocks.items()):
        for indices, received in segments:
            end = send_cursor[src] + indices.size
            send_index[src, send_cursor[src]:end] = indices.ravel()
            send_cursor[src] = end
            end = receive_cursor[dest] + received.size
            received.flat = np.arange(receive_cursor[dest], end, dtype=np.int32)
            receive_cursor[dest] = end

    return NeighborPlan(send_counts, send_counts.T.copy(), send_index, receive_edge,
                        receive_corner, None if boundary else sources.corner_received)


def build_neighbor_plans(topology, routing, pdev, partitions, halo, width):
    """Return full halo and physical C-grid seam schedules for this model mesh.

    Send indices address (direction, local face, depth, along). Receivers read the
    compact source-rank-ordered buffer directly in the destination orientation.
    Real block diagonals have a source. A cube vertex retains its current value.
    """
    sources = build_block_halo_sources(topology, routing, pdev, partitions, halo, width)
    return (_pack_plan(sources, partitions, halo, width, boundary=False),
            _pack_plan(sources, partitions, halo, width, boundary=True))
