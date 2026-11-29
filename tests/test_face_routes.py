"""Host-only regression for the cubed-sphere exchange schedule."""
import unittest

import numpy as np

from licom.kernel.communication import Topology
from licom.kernel.face_routes import (
    build_face_peer_plan, build_quadrant_peer_plan, build_tile_pair_routes,
)


class FaceRouteTests(unittest.TestCase):
    @staticmethod
    def adjacency():
        edges = Topology.generate_edges()
        routing = [[None] * 4 for _ in range(6)]
        for a, edge_a, b, edge_b, transform in edges:
            routing[a][edge_a] = (b, edge_b, transform)
            routing[b][edge_b] = (a, edge_a, transform)

        return routing

    def test_two_complete_face_groups(self):
        outgoing, incoming = build_tile_pair_routes(self.adjacency())
        # Three complete faces per device, four edges E/W/N/S per face.
        np.testing.assert_array_equal(np.sort(outgoing, axis=1),
                                      [[1, 3, 5, 6, 8, 10], [1, 3, 4, 7, 8, 10]])
        local = np.arange(24).reshape(2, 12)
        packets = np.take_along_axis(local, outgoing, axis=1)
        pool = np.concatenate((local, packets[::-1]), axis=1)
        result = np.take_along_axis(pool, incoming, axis=1).reshape(6, 4)
        self.assertEqual(result[0, Topology.S], 4 * 4 + Topology.E)  # remote face 4
        self.assertEqual(result[0, Topology.E], 2 * 4 + Topology.S)  # local face 2

    def test_quadrant_corner_crosses_rotated_face(self):
        plan = build_quadrant_peer_plan(Topology, self.adjacency(), halo=2, width=5)
        # Rank (1, 0), face 0: NE first follows its y neighbor, then crosses that
        # neighbor's east edge onto face 2 south, reversing the along-edge coordinate.
        rank, face, northeast = 2, 0, 3
        src, offset = divmod(plan.receive_corner[rank, face, northeast], plan.send_corner.shape[-1])
        self.assertEqual((src, plan.send_corner[src, rank, offset]), (0, 6 * Topology.S + 2))
        depth, along = plan.corner_depth[src, rank, offset], plan.corner_along[src, rank, offset]
        np.testing.assert_array_equal(depth, [[0, 1], [0, 1]])
        np.testing.assert_array_equal(along, [[4, 4], [3, 3]])
        self.assertFalse(plan.corner_received[rank, 1])  # SE is a physical cube vertex.

    def test_rotated_edge_on_three_by_three_partitions(self):
        plan, incoming = build_face_peer_plan(Topology, Topology.generate_edges(), 2, 3)
        # An edge strip is uniquely identified by its device and its local slot.
        local = np.arange(18 * 6).reshape(18, 6)
        pool = [local]
        scheduled_pairs = set()
        for permutation, slots in plan:
            sources, destinations = zip(*permutation)
            self.assertEqual(len(set(sources)), len(sources))
            self.assertEqual(len(set(destinations)), len(destinations))
            self.assertEqual(set(permutation), {(b, a) for a, b in permutation})
            self.assertTrue(all(a != b for a, b in permutation))
            self.assertTrue(scheduled_pairs.isdisjoint(permutation))
            scheduled_pairs.update(permutation)
            received = np.full(slots.shape, -1)
            for src, dst in permutation:
                received[dst] = local[src, slots[src]]
            pool.append(received)
        result = np.take_along_axis(np.concatenate(pool, axis=1), incoming, axis=1)

        # Face 0 south to face 4 east: x=0,1,2 corresponds to y=2,1,0.
        # Ranks are (group, x, y) flattened; each group has three faces.
        south = [0, 3, 6]
        east = [17, 16, 15]
        np.testing.assert_array_equal(result[south, 3], local[east, 1])
        np.testing.assert_array_equal(result[east, 1], local[south, 3])

        # Face 0 east segment 0 and face 2 south segment 2 share device 6.
        self.assertEqual(incoming[6, 0], 5)
        self.assertEqual(incoming[6, 5], 0)


if __name__ == "__main__":
    unittest.main()
