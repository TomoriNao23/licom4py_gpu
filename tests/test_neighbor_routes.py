"""Compare direct neighbor packing with the cube's original three halo sweeps."""
import unittest

import numpy as np

from licom.kernel.communication import Topology
from licom.kernel.neighbor_routes import build_neighbor_plans


E, W, N, S = Topology.E, Topology.W, Topology.N, Topology.S


def _strips(field, h):
    return (field[h:-h, -2*h:-h].T, field[h:-h, h:2*h].T,
            field[-2*h:-h, h:-h], field[h:2*h, h:-h])


def _halo_edges(field, h):
    return (field[h:-h, -h:].T, field[h:-h, :h].T,
            field[-h:, h:-h], field[:h, h:-h])


def _corners(field, h):
    return (field[:h, :h], field[:h, -h:], field[-h:, :h], field[-h:, -h:])


def _segments_on_face(partitions):
    """Coordinates along each physical seam, in unrotated face coordinates."""
    r = tuple(range(partitions))
    return (tuple((partitions - 1, y) for y in r), tuple((0, y) for y in r),
            tuple((x, partitions - 1) for x in r), tuple((x, 0) for x in r))


def _apply_seams(fields, routing, h, read):
    """Visit physical seams without looking at the block-neighbor tables."""
    parts = fields.shape[1]
    seams = _segments_on_face(parts)
    for face, edge in np.ndindex(6, 4):
        source_face, source_edge, transform = routing[face][edge]
        flip = transform == Topology.FLIP_I_TRANS
        neighbors = seams[source_edge][::-1] if flip else seams[source_edge]
        for (x, y), (sx, sy) in zip(seams[edge], neighbors):
            src = read(fields[source_face, sx, sy], h)[source_edge]
            yield face, x, y, edge, src[..., ::-1] if flip else src


def _sweeps(fields, routing, h):
    """Physical edges, adjacent x strips with corners, then adjacent y strips."""
    face_values = fields.copy()
    for face, x, y, edge, src in _apply_seams(fields, routing, h, _strips):
        _halo_edges(face_values[face, x, y], h)[edge][...] = src
    x_values = face_values.copy()
    x_values[:, 1:, :, :, :h] = face_values[:, :-1, :, :, -2*h:-h]
    x_values[:, :-1, :, :, -h:] = face_values[:, 1:, :, :, h:2*h]
    result = x_values.copy()
    result[:, :, 1:, :h, :] = x_values[:, :, :-1, -2*h:-h, :]
    result[:, :, :-1, -h:, :] = x_values[:, :, 1:, h:2*h, :]
    return result


def _exchange(plan, local):
    ranks = len(local)
    send = np.take_along_axis(local.reshape(ranks, -1), plan.send_index, axis=1)
    bins = [np.split(row[:counts.sum()], np.cumsum(counts)[:-1])
            for row, counts in zip(send, plan.send_counts)]
    return [np.concatenate([bins[src][dst] for src in range(ranks)]) for dst in range(ranks)]


class NeighborRoutesTest(unittest.TestCase):
    def test_square_meshes_match_three_sweeps_and_physical_seams(self):
        routing = [[None] * 4 for _ in range(6)]
        for face, side, other, side_b, orient in Topology.generate_edges():
            routing[face][side] = (other, side_b, orient)
            routing[other][side_b] = (face, side, orient)
        h, width = 2, 5
        for parts in (1, 2, 3, 4):
            size = width + 2*h
            fields = np.arange(6*parts*parts*size*size).reshape(6, parts, parts, size, size)
            reference = _sweeps(fields, routing, h)
            for pdev in (1, 2, 3, 6):
                with self.subTest(parts=parts, pdev=pdev):
                    ranks, faces = pdev * parts**2, 6 // pdev
                    halo, seam = build_neighbor_plans(Topology, routing, pdev, parts, h, width)
                    self.assertEqual(seam.send_counts.sum(), 24 * parts * width)
                    self.assertEqual(halo.send_counts.sum(),
                                     24 * parts**2 * h * width + 24 * (parts**2-1) * h*h)

                    blocks = (fields.reshape(pdev, faces, parts, parts, size, size)
                              .transpose(0, 2, 3, 1, 4, 5).reshape(ranks, faces, size, size))
                    edge_pool = np.array([[_strips(f, h) for f in b] for b in blocks])
                    edge_pool = edge_pool.swapaxes(1, 2)
                    incoming = _exchange(halo, edge_pool)
                    lines = _exchange(seam, edge_pool[..., :1, :])
                    obtained = fields.copy()
                    for rank, local in np.ndindex(ranks, faces):
                        group, pos = divmod(rank, parts**2)
                        x, y = divmod(pos, parts)
                        face = group * faces + local
                        block = obtained[face, x, y]
                        edges = _halo_edges(block, h)
                        corners = _corners(block, h)
                        for side in range(4):
                            edges[side][...] = incoming[rank][halo.receive_edge[rank, local, side]]
                            if halo.corner_received[rank, side]:
                                corners[side][...] = incoming[rank][halo.receive_corner[rank, local, side]]
                    np.testing.assert_array_equal(obtained, reference)
                    for face, x, y, side, src in _apply_seams(fields, routing, h, _strips):
                        group, local = divmod(face, faces)
                        rank = (group * parts + x) * parts + y
                        line = lines[rank][seam.receive_edge[rank, local, side]]
                        np.testing.assert_array_equal(line, src[:1])


if __name__ == "__main__":
    unittest.main()
