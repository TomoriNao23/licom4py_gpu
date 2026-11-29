"""Host-side routing tables for cube-face exchange.

Ranks follow the model mesh in (tile, x, y) order. The caller supplies the
same face adjacency, orientation and direction IDs used for edge transforms.
"""

from typing import NamedTuple

import numpy as np


def build_tile_pair_routes(routing):
    """Return the send and receive indices for two shards of three complete faces.

    The send table selects the six outgoing strips per shard. Each receive
    index selects from that shard's local strips followed by the incoming six.
    """
    # Flatten each face's four directed edges in (tile, direction) order.
    source_edges = [4 * tile + direction for face in routing for tile, direction, _ in face]
    slots = len(source_edges) // 2
    send_slots = []
    for device in range(2):
        start = device * slots
        send_slots.append([
            local for local, source in enumerate(source_edges[start : start + slots])
            if source // slots != device
        ])

    receive_slots = []
    for device in range(2):
        start = device * slots
        peer_start = (1 - device) * slots
        available = list(range(start, start + slots))
        available.extend(peer_start + local for local in send_slots[1 - device])
        receive_slots.append([available.index(source) for source in source_edges[start : start + slots]])
    return np.asarray(send_slots, dtype=np.int32), np.asarray(receive_slots, dtype=np.int32)


def _boundary_partition(direction, index, partitions, topology):
    """Find the (x, y) shard owning one segment of a physical face edge."""
    if direction == topology.E:
        return partitions - 1, index
    if direction == topology.W:
        return 0, index
    if direction == topology.N:
        return index, partitions - 1
    return index, 0


def build_face_peer_plan(topology, edges, pdev, partitions):
    """Group directed outer face strips by device pair at configure time.

    A slot indexes (outward x/y lane, local face) in each rank's packed array.
    Each round contains disjoint two-way device pairs and their padded
    packet indices. The receive table selects from the local slots followed
    by one packet from each round. Only outward-facing lanes are consumed.
    """
    faces_per_device = topology.NTILE // pdev
    device_count = pdev * partitions**2
    slot_count = 2 * faces_per_device
    incoming = np.zeros((device_count, slot_count), dtype=np.int32)
    transfers = {}

    def device_and_slot(face, direction, index):
        x, y = _boundary_partition(direction, index, partitions, topology)
        device = (face // faces_per_device * partitions + x) * partitions + y
        slot = direction // 2 * faces_per_device + face % faces_per_device
        return device, slot

    for face_a, edge_a, face_b, edge_b, transform in edges:
        for pos in range(partitions):
            other_pos = partitions - 1 - pos if transform == topology.FLIP_I_TRANS else pos
            a, slot_a = device_and_slot(face_a, edge_a, pos)
            b, slot_b = device_and_slot(face_b, edge_b, other_pos)
            if a == b:
                incoming[a, slot_a] = slot_b
                incoming[b, slot_b] = slot_a
                continue
            if a > b:
                a, b, slot_a, slot_b = b, a, slot_b, slot_a
            transfers.setdefault((a, b), []).append((slot_a, slot_b))

    # Place heavier peer pairs first to keep round message widths small.
    rounds = []
    for (a, b), slots in sorted(transfers.items(), key=lambda item: -len(item[1])):
        for used, pairs in rounds:
            if a not in used and b not in used:
                break
        else:
            used, pairs = set(), []
            rounds.append((used, pairs))
        used.update((a, b))
        pairs.append((a, b, slots))

    plan = []
    offset = slot_count
    for _, pairs in rounds:
        width = max(len(slots) for _, _, slots in pairs)
        send_slots = np.zeros((device_count, width), dtype=np.int32)
        permutation = []
        for a, b, slots in pairs:
            permutation.extend(((a, b), (b, a)))
            for i, (slot_a, slot_b) in enumerate(slots):
                send_slots[a, i] = slot_a
                send_slots[b, i] = slot_b
                incoming[a, slot_a] = offset + i
                incoming[b, slot_b] = offset + i
        plan.append((tuple(permutation), send_slots))
        offset += width
    return plan, incoming


class BlockHaloSources(NamedTuple):
    """Index strips as (rank, direction, face) and corners as SW, SE, NW, NE."""

    edge_strip: np.ndarray
    edge_reversed: np.ndarray
    corner_strip: np.ndarray
    corner_depth: np.ndarray
    corner_along: np.ndarray
    corner_received: np.ndarray


def _block_neighbor(topology, routing, face, x, y, direction, partitions, faces_per_rank):
    """Return the strip and its tangential orientation across this block edge."""
    east, west, north, south = topology.E, topology.W, topology.N, topology.S
    dx, dy, opposite = {
        east: (1, 0, west), west: (-1, 0, east),
        north: (0, 1, south), south: (0, -1, north),
    }[direction]
    source_x, source_y = x + dx, y + dy
    if 0 <= source_x < partitions and 0 <= source_y < partitions:
        source_face, source_edge, reverse = face, opposite, False
    else:
        source_face, source_edge, transform = routing[face][direction]
        reverse = transform == topology.FLIP_I_TRANS
        segment = y if direction in (east, west) else x
        if reverse:
            segment = partitions - 1 - segment
        source_x, source_y = _boundary_partition(source_edge, segment, partitions, topology)
    group, local_face = divmod(source_face, faces_per_rank)
    rank = (group * partitions + source_x) * partitions + source_y
    return (4 * rank + source_edge) * faces_per_rank + local_face, reverse


def build_block_halo_sources(topology, routing, pdev, partitions, halo, width):
    """Trace the exterior, x, then y halo sweeps back to original interior strips.

    A rank holds the same (x,y) block on a consecutive group of faces.
    A corner between both physical edges keeps its original values until remap.
    """
    east, west, north, south = topology.E, topology.W, topology.N, topology.S
    if pdev < 1 or topology.NTILE % pdev or partitions < 1 or not 0 < halo <= width:
        raise ValueError("Expected equally distributed faces, square partitions and 0 < halo <= width")
    faces_per_rank = topology.NTILE // pdev
    ranks = pdev * partitions**2
    shape = (ranks, faces_per_rank, 4)
    edge_strip = np.empty(shape, dtype=np.int32)
    edge_reversed = np.empty(shape, dtype=bool)
    corner_strip = np.zeros(shape, dtype=np.int32)
    corner_depth = np.zeros(shape + (halo, halo), dtype=np.int32)
    corner_along = np.zeros_like(corner_depth)
    corner_received = np.zeros((ranks, 4), dtype=bool)
    rows, cols = np.indices((halo, halo))
    corner_sides = ((west, south), (east, south), (west, north), (east, north))

    def neighbor(face, x, y, direction):
        return _block_neighbor(topology, routing, face, x, y, direction, partitions, faces_per_rank)

    for rank, local_face in np.ndindex(ranks, faces_per_rank):
        group_x, y = divmod(rank, partitions)
        group, x = divmod(group_x, partitions)
        face = group * faces_per_rank + local_face
        for direction in (east, west, north, south):
            strip, reverse = neighbor(face, x, y, direction)
            edge_strip[rank, local_face, direction] = strip
            edge_reversed[rank, local_face, direction] = reverse
        for corner, (x_side, y_side) in enumerate(corner_sides):
            adjacent_x = x + (1 if x_side == east else -1)
            adjacent_y = y + (1 if y_side == north else -1)
            if 0 <= adjacent_y < partitions:
                # The last y sweep reads the x halo already populated on the y neighbor.
                strip, reverse = neighbor(face, x, adjacent_y, x_side)
                depth = cols
                along = rows if y_side == north else width - halo + rows
            elif 0 <= adjacent_x < partitions:
                # The x sweep reads the exterior y halo already set on the x neighbor.
                strip, reverse = neighbor(face, adjacent_x, y, y_side)
                depth = rows
                along = cols if x_side == east else width - halo + cols
            else:
                continue
            corner_received[rank, corner] = True
            corner_strip[rank, local_face, corner] = strip
            corner_depth[rank, local_face, corner] = depth
            corner_along[rank, local_face, corner] = width - 1 - along if reverse else along
    return BlockHaloSources(edge_strip, edge_reversed, corner_strip,
                           corner_depth, corner_along, corner_received)


class QuadrantPeerPlan(NamedTuple):
    """Outgoing local strip indices and incoming indices into the four peer packets."""

    send_edge: np.ndarray
    receive_edge: np.ndarray
    edge_reversed: np.ndarray
    send_corner: np.ndarray
    corner_depth: np.ndarray
    corner_along: np.ndarray
    receive_corner: np.ndarray
    corner_received: np.ndarray


def build_quadrant_peer_plan(topology, routing, halo, width):
    """Build fixed-size all-to-all packets of full strips and halo-by-halo corners."""
    sources = build_block_halo_sources(topology, routing, 1, 2, halo, width)
    strips_per_rank = 4 * topology.NTILE
    pairs = list(np.ndindex(4, 4))
    edge_requests = {pair: [] for pair in pairs}
    corner_requests = {pair: [] for pair in pairs}
    for dest, face, side in np.ndindex(sources.edge_strip.shape):
        src, strip = divmod(sources.edge_strip[dest, face, side], strips_per_rank)
        edge_requests[src, dest].append((face, side, strip))
    for dest, face, corner in np.ndindex(sources.corner_strip.shape):
        if sources.corner_received[dest, corner]:
            src, strip = divmod(sources.corner_strip[dest, face, corner], strips_per_rank)
            corner_requests[src, dest].append((face, corner, strip))

    edges_per_peer = max(map(len, edge_requests.values()))
    corners_per_peer = max(map(len, corner_requests.values()))
    send_edge = np.zeros((4, 4, edges_per_peer), dtype=np.int32)
    send_corner = np.zeros((4, 4, corners_per_peer), dtype=np.int32)
    corner_depth = np.zeros(send_corner.shape + (halo, halo), dtype=np.int32)
    corner_along = np.zeros_like(corner_depth)
    receive_edge = np.empty_like(sources.edge_strip)
    receive_corner = np.zeros_like(sources.corner_strip)
    for src, dest in pairs:
        for position, (face, side, strip) in enumerate(edge_requests[src, dest]):
            send_edge[src, dest, position] = strip
            receive_edge[dest, face, side] = src * edges_per_peer + position
        for position, (face, corner, strip) in enumerate(corner_requests[src, dest]):
            send_corner[src, dest, position] = strip
            corner_depth[src, dest, position] = sources.corner_depth[dest, face, corner]
            corner_along[src, dest, position] = sources.corner_along[dest, face, corner]
            receive_corner[dest, face, corner] = src * corners_per_peer + position
    return QuadrantPeerPlan(send_edge, receive_edge, sources.edge_reversed, send_corner,
                            corner_depth, corner_along, receive_corner, sources.corner_received)
