"""
File: communication.py
Description: Defines communication topology, scheduling, and core halo exchange routines for meshes.
             All direction-dependent branching is pre-compiled into routing tables at configure() time.

Author: Chtholly <mengleshan@mail.iap.ac.cn>
Created: 2026-03-14
Updated: 2026-12-14

REVISION HISTORY:
    14/03/2026 - Formatting and header updates
    11/04/2026 - Pre-compiled routing tables, eliminated all hot-path if/elif branching
    14/12/2026 - Use block-neighbor plans for both RCCL halos and shared edges.
"""

# Third-party imports
import jax.numpy as jnp
from jax import lax
from jax.tree_util import tree_map

from licom.kernel import native_halo
from licom.kernel.neighbor_routes import build_neighbor_plans
from licom.kernel.face_routes import (
    build_face_peer_plan, build_quadrant_peer_plan, build_tile_pair_routes,
)


# ==========================================
# Topology Class
# ==========================================
class Topology:
    """
    Responsible for handling the topology connection rules of the grid,
    with built-in direction and rotation constant configurations.
    """

    # Direction constants (East, West, North, South)
    E, W, N, S = 0, 1, 2, 3

    # Transformation rule constants
    ID = 0  # Identity (no transformation)
    FLIP_I_TRANS = 1  # Flip and transpose

    NTILE = 6  # Number of tiles (e.g., for a cubed-sphere grid)

    @classmethod
    def get_transform(cls, dir_a, dir_b):
        """
        Determines the data transformation rule when joining two adjacent faces.
        """
        table = {
            (cls.E, cls.W): cls.ID,
            (cls.W, cls.E): cls.ID,
            (cls.N, cls.S): cls.ID,
            (cls.S, cls.N): cls.ID,
            (cls.E, cls.S): cls.FLIP_I_TRANS,
            (cls.W, cls.N): cls.FLIP_I_TRANS,
            (cls.S, cls.E): cls.FLIP_I_TRANS,
            (cls.N, cls.W): cls.FLIP_I_TRANS,
        }
        return table[(dir_a, dir_b)]

    @classmethod
    def generate_edges(cls):
        """
        Generates topological edges: records the geometric rules of interconnected faces.
        Returns a list of tuples: (tile_A, dir_A, tile_B, dir_B, transform_id).
        """
        edges = []
        for tile in range(cls.NTILE):
            # Abstract adjacency rules for even and odd faces on a cubed sphere
            if tile % 2 == 0:
                rules = {
                    cls.S: ((tile + 4) % 6, cls.E),
                    cls.E: ((tile + 2) % 6, cls.S),
                    cls.N: ((tile + 1) % 6, cls.S),
                    cls.W: ((tile + 5) % 6, cls.E),
                }
            else:
                rules = {
                    cls.E: ((tile + 1) % 6, cls.W),
                    cls.N: ((tile + 2) % 6, cls.W),
                    cls.W: ((tile + 4) % 6, cls.N),
                    cls.S: ((tile + 5) % 6, cls.N),
                }

            # Generate NSEW rotation rules and topological connection edges
            for d_a, (nb, d_b) in rules.items():
                # Only add the edge if tile < nb to avoid duplicating bidirectional edges
                if tile < nb:
                    tid = cls.get_transform(d_a, d_b)
                    edges.append((tile, d_a, nb, d_b, tid))
        return edges


# ==========================================
# Direction Routing Tables (module-level, compiled once at import)
# ==========================================
# Aliases for readability
E, W, N, S = Topology.E, Topology.W, Topology.N, Topology.S

# Whether the direction is along the EW axis
_IS_EW = {E: True, W: True, N: False, S: False}

# Same-face sources within a 3 × 3 gather, in (x, y, edge, is_internal) order.
_INTERNAL_SOURCE = {
    E: lambda x, y, px, py: (x + 1, y, W, x < px - 1),
    W: lambda x, y, px, py: (x - 1, y, E, x > 0),
    N: lambda x, y, px, py: (x, y + 1, S, y < py - 1),
    S: lambda x, y, px, py: (x, y - 1, N, y > 0),
}

# External boundary check functions (is this shard on the tile edge?)
_IS_BOUNDARY = {
    E: lambda x, y, px, py: x == px - 1,
    W: lambda x, y, px, py: x == 0,
    N: lambda x, y, px, py: y == py - 1,
    S: lambda x, y, px, py: y == 0,
}


# ==========================================
# Transform Functions (branch-free, pre-indexed by direction)
# ==========================================
def _transform_ew_scalar(data, tid, n):
    """EW transform for scalar (0-dim) tid."""
    raw = data[..., :, :n]
    swapped = jnp.swapaxes(raw, -1, -2)
    return lax.cond(
        tid == Topology.FLIP_I_TRANS,
        lambda x: jnp.flip(x, axis=-2),
        lambda x: x,
        swapped,
    )


def _transform_ew_batched(data, tid, n):
    """EW transform for batched (>0-dim) tid."""
    raw = data[..., :, :n]
    swapped = jnp.swapaxes(raw, -1, -2)
    tid_mask = jnp.expand_dims(tid, axis=tuple(range(tid.ndim, swapped.ndim)))
    return jnp.where(
        tid_mask == Topology.FLIP_I_TRANS, jnp.flip(swapped, axis=-2), swapped
    )


def _transform_ns_scalar(data, tid, n):
    """NS transform for scalar (0-dim) tid."""
    raw = data[..., :, :n]
    return lax.cond(
        tid == Topology.FLIP_I_TRANS, lambda x: jnp.flip(x, axis=-1), lambda x: x, raw
    )


def _transform_ns_batched(data, tid, n):
    """NS transform for batched (>0-dim) tid."""
    raw = data[..., :, :n]
    tid_mask = jnp.expand_dims(tid, axis=tuple(range(tid.ndim, raw.ndim)))
    return jnp.where(tid_mask == Topology.FLIP_I_TRANS, jnp.flip(raw, axis=-1), raw)


# Pre-indexed transform dispatch tables (direction -> function)
_TRANSFORM_SCALAR = {
    E: _transform_ew_scalar,
    W: _transform_ew_scalar,
    N: _transform_ns_scalar,
    S: _transform_ns_scalar,
}
_TRANSFORM_BATCHED = {
    E: _transform_ew_batched,
    W: _transform_ew_batched,
    N: _transform_ns_batched,
    S: _transform_ns_batched,
}


# ==========================================
# Configure-time Table Builders
# ==========================================
def _build_pack_fn_table(h):
    """
    Build dispatch table for edge packing (8 entries: 4 directions × 2 full modes).
    All if/elif branches are resolved here ONCE at configure() time.
    """
    return {
        (E, False): lambda u: jnp.swapaxes(u[..., h:-h, -2 * h : -h], -1, -2),
        (E, True): lambda u: jnp.swapaxes(u[..., :, -2 * h : -h], -1, -2),
        (W, False): lambda u: jnp.swapaxes(u[..., h:-h, h : 2 * h], -1, -2),
        (W, True): lambda u: jnp.swapaxes(u[..., :, h : 2 * h], -1, -2),
        (N, False): lambda u: u[..., -2 * h : -h, h:-h],
        (N, True): lambda u: u[..., -2 * h : -h, :],
        (S, False): lambda u: u[..., h : 2 * h, h:-h],
        (S, True): lambda u: u[..., h : 2 * h, :],
    }


def _build_tgt_slice_table(h):
    """
    Build dispatch table for halo write-back target slices.
    """
    return {
        (E, False): jnp.s_[..., h:-h, -h:],
        (E, True): jnp.s_[..., :, -h:],
        (W, False): jnp.s_[..., h:-h, :h],
        (W, True): jnp.s_[..., :, :h],
        (N, False): jnp.s_[..., -h:, h:-h],
        (N, True): jnp.s_[..., -h:, :],
        (S, False): jnp.s_[..., :h, h:-h],
        (S, True): jnp.s_[..., :h, :],
    }


def _build_boundary_pack_fn_table(h, IDX_E, IDX_W, IDX_N, IDX_S):
    """
    Build dispatch table for boundary edge packing (C-grid vector field synchronization).
    """
    return {
        E: lambda u, v: v[..., h:-h, IDX_E],
        W: lambda u, v: v[..., h:-h, IDX_W],
        N: lambda u, v: u[..., IDX_N, h:-h],
        S: lambda u, v: u[..., IDX_S, h:-h],
    }


# ==========================================
# Communication Class
# ==========================================
class Communication:
    """
    Communication core responsible for domain updates and boundary mean synchronization.
    All direction-dependent logic is pre-compiled into routing tables at configure() time.
    """

    # Physical edge communication index configuration specific to C-grids
    IDX_W = 3
    IDX_E = -3
    IDX_S = 3
    IDX_N = -3

    halo = 0
    nx_local = 0
    ny_local = 0
    _n_pad = 0
    mesh = None

    _routing = None

    # Pre-compiled dispatch tables (populated by configure())
    _pack_fn = None
    _tgt_slice = None
    _boundary_pack_fn = None

    _transport = None
    _neighbors = None
    _face_peer_plan = None
    _quadrant_plan = None
    _tile_pair_routes = None

    @classmethod
    def configure(cls, halo, nx_local, ny_local, mesh, backend="jax", *, node_count=1):
        cls.halo = halo
        cls.nx_local = nx_local
        cls.ny_local = ny_local
        cls.mesh = mesh
        cls._n_pad = max(nx_local, ny_local)

        edges = Topology.generate_edges()
        shape = tuple(mesh.shape[axis] for axis in ("tile", "x", "y")) if mesh is not None else None
        quadrant = shape == (1, 2, 2) and nx_local == ny_local and nx_local >= halo
        # The four-quadrant NCCL collective has equal-sized slots for all peers.
        # Other native layouts send variable-length blocks to their actual neighbors.
        local_quadrant = quadrant and node_count == 1
        use_neighbors = backend in ("mpi", "rccl") or (backend == "nccl" and not local_quadrant)
        if use_neighbors and (shape is None or shape[1] != shape[2] or nx_local != ny_local):
            raise ValueError("Block-neighbor halo requires square faces and px=py")
        cls._face_peer_plan = None
        if shape is not None:
            pdev, px, py = shape
            if not use_neighbors and px == py and px >= 3 and mesh.size > 9:
                cls._face_peer_plan = build_face_peer_plan(Topology, edges, pdev, px)

        # Each directed face edge maps to its source face, edge and orientation.
        routing_list = [[[0, 0, 0] for _ in range(4)] for _ in range(Topology.NTILE)]
        for tA, dA, tB, dB, tid in edges:
            routing_list[tA][dA] = [tB, dB, tid]
            routing_list[tB][dB] = [tA, dA, tid]
        cls._routing = jnp.array(routing_list, dtype=jnp.int32)
        cls._quadrant_plan = None
        if quadrant and not use_neighbors:
            cls._quadrant_plan = build_quadrant_peer_plan(Topology, routing_list, halo, nx_local)

        cls._neighbors = cls._transport = None
        if use_neighbors:
            plans = build_neighbor_plans(Topology, routing_list, pdev, px, halo, nx_local)
            cls._neighbors = native_halo.configure(backend, mesh, plans)
        else:
            cls._transport = native_halo.configure(backend, mesh)

        cls._tile_pair_routes = None
        if not use_neighbors and shape == (2, 1, 1):
            outgoing, incoming = build_tile_pair_routes(routing_list)
            cls._tile_pair_routes = jnp.asarray(outgoing), jnp.asarray(incoming)

        # Pre-compile all dispatch tables (all if/elif resolved here, once)
        cls._pack_fn = _build_pack_fn_table(halo)
        cls._tgt_slice = _build_tgt_slice_table(halo)
        cls._boundary_pack_fn = _build_boundary_pack_fn_table(
            halo, cls.IDX_E, cls.IDX_W, cls.IDX_N, cls.IDX_S
        )

    # -------------------------------------------------
    # Shared Logic (branch-free via routing tables)
    # -------------------------------------------------
    @classmethod
    def _gather_source(cls, tile, x, y, px, py, direction):
        """Return the source face, shard, edge and orientation for a gathered strip."""
        face = cls._routing[tile, direction, 0]
        edge = cls._routing[tile, direction, 1]
        transform = cls._routing[tile, direction, 2]
        if px == py == 1:
            return face, 0, 0, edge, transform

        segment = y if _IS_EW[direction] else x
        last = jnp.where(edge <= W, py - 1, px - 1)
        segment = jnp.where(transform == Topology.FLIP_I_TRANS, last - segment, segment)
        source_x = jnp.where(edge == W, 0, jnp.where(edge == E, px - 1, segment))
        source_y = jnp.where(edge == S, 0, jnp.where(edge == N, py - 1, segment))

        # On nine devices, the C1536 model ran faster with the interior/exterior
        # selection. The predicate is static for every other mesh.
        if (cls.mesh.shape["tile"], px, py) == (1, 3, 3):
            local_x, local_y, local_edge, inside = _INTERNAL_SOURCE[direction](x, y, px, py)
            face = jnp.where(inside, tile, face)
            source_x = jnp.where(inside, local_x, source_x)
            source_y = jnp.where(inside, local_y, source_y)
            edge = jnp.where(inside, local_edge, edge)
            transform = jnp.where(inside, Topology.ID, transform)
        return face, source_x, source_y, edge, transform

    @classmethod
    def _apply_transform(cls, data, recv_dir, tid, nx_eval, ny_eval, full=False):
        """
        Unified data rotation/flip application layer.
        Uses pre-compiled transform dispatch tables — no if/elif at call time.
        """
        n = nx_eval if _IS_EW[recv_dir] else ny_eval
        if full:
            n += 2 * cls.halo

        if hasattr(tid, "ndim") and tid.ndim > 0:
            return _TRANSFORM_BATCHED[recv_dir](data, tid, n)
        return _TRANSFORM_SCALAR[recv_dir](data, tid, n)

    # -------------------------------------------------
    # Domain Update (Halo Exchange)
    # -------------------------------------------------
    @classmethod
    def _pack_edge(cls, u, d, full=False):
        """Extracts boundary data using pre-compiled pack function table."""
        n = cls._n_pad + (2 * cls.halo if full else 0)
        raw = cls._pack_fn[(d, full)](u)
        cur = raw.shape[-1]
        if cur < n:
            pad_width = [(0, 0)] * raw.ndim
            pad_width[-1] = (0, n - cur)
            raw = jnp.pad(raw, pad_width)
        return raw

    @classmethod
    def _exchange_face_peers(cls, send):
        """Return exterior strips in destination (lane, local face) order."""
        axes = ("tile", "x", "y")
        x, y, tile = (lax.axis_index(axis) for axis in ("x", "y", "tile"))
        size = cls.mesh.shape["x"]
        rank = (tile * size + x) * size + y
        has_virtual_faces = send.ndim > 3
        packed = send if has_virtual_faces else send[:, None, ...]
        flat = packed.reshape((-1,) + packed.shape[2:])
        rounds, incoming = cls._face_peer_plan
        buffers = [flat]
        for permutation, slots in rounds:
            outgoing = flat[jnp.asarray(slots)[rank]]
            buffers.append(lax.ppermute(outgoing, axes, permutation))
        recv = jnp.concatenate(buffers)[jnp.asarray(incoming)[rank]].reshape(packed.shape)
        if has_virtual_faces:
            faces = tile * packed.shape[1] + jnp.arange(packed.shape[1])
        else:
            recv, faces = recv[:, 0], tile
        return recv, faces, x, y, size, size

    @classmethod
    def _gather_face_edges(cls, pack):
        """Pack the face-exterior edge lanes and exchange them across the mesh."""
        if cls.mesh.shape["x"] > 1 and cls.mesh.shape["y"] > 1:
            # An interior partition's arbitrary lane is never read for this axis.
            ew = jnp.where(lax.axis_index("x") == 0, pack(W), pack(E))
            ns = jnp.where(lax.axis_index("y") == 0, pack(S), pack(N))
            send = jnp.stack((ew, ns))
        else:
            # A partition spanning an entire face must export both ends.
            send = jnp.stack(tuple(pack(d) for d in (E, W, N, S)))
        if cls._tile_pair_routes is not None:
            return cls._exchange_tile_pair(send)
        if cls._face_peer_plan is not None:
            return cls._exchange_face_peers(send)
        return cls._gather_halo(send)

    @classmethod
    def _exchange_tile_pair(cls, send):
        """Exchange the six remote edge strips between two groups of three faces."""
        device = lax.axis_index("tile")
        outgoing, incoming = cls._tile_pair_routes
        parts = send.shape[1]
        local = jnp.swapaxes(send, 0, 1).reshape((parts * 4,) + send.shape[2:])
        packet = local[outgoing[device]]
        remote = lax.ppermute(packet, "tile", ((0, 1), (1, 0)))
        pool = jnp.concatenate((local, remote), axis=0)
        recv = pool[incoming[device]].reshape((parts, 4) + send.shape[2:])
        return recv, device * parts + jnp.arange(parts), 0, 0, 1, 1

    @classmethod
    def _incoming_face_edge(cls, recv, t, x, y, px, py, direction, nx, ny):
        if cls._tile_pair_routes is not None:
            transform = cls._routing[t, direction, 2]
            return cls._apply_transform(recv[:, direction], direction, transform, nx, ny)
        if cls._face_peer_plan is not None:
            data = recv[direction // 2]
            transform = cls._routing[t, direction, 2]
            return cls._apply_transform(data, direction, transform, nx, ny)
        tile, source_x, source_y, edge, transform = cls._gather_source(
            t, x, y, px, py, direction
        )
        # The two-lane pack groups E/W (0/1) and N/S (2/3).
        lane = edge // 2 if px > 1 and py > 1 else edge
        data = recv[tile, source_y, source_x, lane]
        return cls._apply_transform(data, direction, transform, nx, ny)

    @classmethod
    def _gather_halo(cls, send):
        """Gather packed strips and index them by (source face, y, x, lane)."""
        pdev, px, py = (cls.mesh.shape[axis] for axis in ("tile", "x", "y"))
        # The flattened collective index matches (tile, y, x) in the receive table.
        if cls._transport is None:
            gathered = lax.all_gather(send, ("tile", "y", "x"))
            recv_global = gathered.reshape((pdev, py, px) + send.shape)
        else:
            # Native ranks follow mesh order (tile, x, y).
            gathered = cls._transport.exchange(send, gather=True)
            recv_global = gathered.reshape((pdev, px, py) + send.shape).swapaxes(1, 2)

        if send.ndim > 3:
            # recv_global shape is (pdev, py, px, lanes, vtile, *batch_dims, h_size, n_size)
            # Dynamically push vtile (axis 4) to be next to pdev (axis 0)
            ndim_rg = recv_global.ndim
            perm = [0, 4, 1, 2, 3] + list(range(5, ndim_rg))
            recv = jnp.transpose(recv_global, tuple(perm))

            # Collapse pdev and vtile into Topology.NTILE (flattening the tile dimension)
            new_shape = (Topology.NTILE,) + recv.shape[2:]
            recv = recv.reshape(new_shape)

            mesh_t = lax.axis_index("tile")
            vtile = send.shape[1]
            t = mesh_t * vtile + jnp.arange(vtile)
        else:
            recv = recv_global
            t = lax.axis_index("tile")

        x = lax.axis_index("x")
        y = lax.axis_index("y")
        return recv, t, x, y, px, py

    @classmethod
    def _exchange_internal_halo(cls, field, mesh_axis, array_axis):
        """Exchange full strips with adjacent shards of the same cube face."""
        size = cls.mesh.shape[mesh_axis]
        if size == 1:
            return field

        h = cls.halo
        length = field.shape[array_axis]
        index = lax.axis_index(mesh_axis)

        if size == 2:
            # Each of the two shards sends its inward-facing strip to the other.
            source = jnp.where(index == 0, length - 2 * h, h)
            target = jnp.where(index == 0, length - h, 0)
            send = lax.dynamic_slice_in_dim(field, source, h, axis=array_axis)
            recv = lax.ppermute(send, mesh_axis, ((0, 1), (1, 0)))
            return lax.dynamic_update_slice_in_dim(field, recv, target, axis=array_axis)

        # Nonperiodic shifts preserve the external halo at either end of a face.
        forward = tuple((i, i + 1) for i in range(size - 1))
        backward = tuple((dst, src) for src, dst in forward)
        high = lax.slice_in_dim(field, length - 2 * h, length - h, axis=array_axis)
        low = lax.slice_in_dim(field, h, 2 * h, axis=array_axis)
        from_low = lax.ppermute(high, mesh_axis, forward)
        from_high = lax.ppermute(low, mesh_axis, backward)
        low_halo = lax.slice_in_dim(field, 0, h, axis=array_axis)
        high_halo = lax.slice_in_dim(field, length - h, length, axis=array_axis)
        low_halo = lax.select(index == 0, low_halo, from_low)
        high_halo = lax.select(index == size - 1, high_halo, from_high)
        field = lax.dynamic_update_slice_in_dim(field, low_halo, 0, axis=array_axis)
        return lax.dynamic_update_slice_in_dim(field, high_halo, length - h, axis=array_axis)

    @classmethod
    def _assemble_halo(cls, field, edges, corners, corner_received):
        """Place the edges around the interior and preserve original cube vertices."""
        halo = cls.halo
        low, high = slice(0, halo), slice(-halo, None)

        def corner(index, ys, xs):
            return jnp.where(corner_received[index], corners[:, index], field[..., ys, xs])

        south = jnp.concatenate(
            (corner(0, low, low), edges[:, S], corner(1, low, high)), axis=-1
        )
        center = jnp.concatenate(
            (jnp.swapaxes(edges[:, W], -1, -2), field[..., halo:-halo, halo:-halo],
             jnp.swapaxes(edges[:, E], -1, -2)), axis=-1
        )
        north = jnp.concatenate(
            (corner(2, high, low), edges[:, N], corner(3, high, high)), axis=-1
        )
        return jnp.concatenate((south, center, north), axis=-2)

    @classmethod
    def _block_rank(cls):
        tile, x, y = (lax.axis_index(axis) for axis in ("tile", "x", "y"))
        return (tile * cls.mesh.shape["x"] + x) * cls.mesh.shape["y"] + y

    @classmethod
    def _exchange_block_halo(cls, field):
        rank = cls._block_rank()
        plan = cls._neighbors.halo
        strips = jnp.stack(tuple(cls._pack_edge(field, d) for d in (E, W, N, S)))
        received = plan.exchange(strips, rank)
        routes = plan.routes
        edges = plan.unpack(received, routes.receive_edge, rank)
        corners = plan.unpack(received, routes.receive_corner, rank)
        return cls._assemble_halo(field, edges, corners, jnp.asarray(routes.corner_received)[rank])

    @classmethod
    def _exchange_quadrant_halo(cls, field):
        """Exchange all edges and corners in one packet per peer."""
        rank = lax.axis_index("x") * 2 + lax.axis_index("y")
        plan = tree_map(lambda values: jnp.asarray(values)[rank], cls._quadrant_plan)
        strips = jnp.stack([cls._pack_edge(field, d) for d in (E, W, N, S)])
        strips = strips.reshape((-1,) + strips.shape[2:])
        batch = strips.shape[1:-2]
        halo, width = strips.shape[-2:]
        edges_per_peer = plan.send_edge.shape[1]
        corners_per_peer = plan.send_corner.shape[1]

        # A packet holds full edge strips followed by corners in their final orientation.
        edge_payload = jnp.moveaxis(strips[plan.send_edge], 1, -3)
        points = jnp.moveaxis(strips, (-2, -1), (1, 2))
        corner_payload = points[plan.send_corner[..., None, None], plan.corner_depth, plan.corner_along]
        corner_payload = jnp.moveaxis(corner_payload, (1, 2, 3), (-3, -2, -1))
        packet_shape = (4,) + batch + (-1,)
        outgoing = jnp.concatenate(
            (edge_payload.reshape(packet_shape), corner_payload.reshape(packet_shape)), axis=-1
        )
        if cls._transport is None:
            incoming = lax.all_to_all(outgoing, ("x", "y"), 0, 0, tiled=True)
        else:
            incoming = cls._transport.exchange(outgoing)

        split = edges_per_peer * halo * width
        edge_packets = incoming[..., :split].reshape((4,) + batch + (edges_per_peer, halo, width))
        corner_packets = incoming[..., split:].reshape((4,) + batch + (corners_per_peer, halo, halo))
        edge_pool = jnp.moveaxis(edge_packets, -3, 1).reshape((-1,) + batch + (halo, width))
        corner_pool = jnp.moveaxis(corner_packets, -3, 1).reshape((-1,) + batch + (halo, halo))
        edges = edge_pool[plan.receive_edge]
        corners = corner_pool[plan.receive_corner]
        reverse = plan.edge_reversed.reshape(plan.edge_reversed.shape + (1,) * (edges.ndim - 2))
        edges = jnp.where(reverse, edges[..., ::-1], edges)
        return cls._assemble_halo(field, edges, corners, plan.corner_received)

    @classmethod
    def _update_domain_single(cls, u):
        """Populate edge and corner halos using the configured mesh transport."""
        h = cls.halo

        if cls._neighbors is not None:
            return cls._exchange_block_halo(u)
        if cls._quadrant_plan is not None:
            return cls._exchange_quadrant_halo(u)

        def run_pass_global(u_curr):
            nx = u_curr.shape[-2] - 2 * h
            ny = u_curr.shape[-1] - 2 * h
            recv, t_idx, x_idx, y_idx, px_idx, py_idx = cls._gather_face_edges(
                lambda d: cls._pack_edge(u_curr, d)
            )

            res = u_curr
            for d in (E, W, N, S):
                tgt_slice = cls._tgt_slice[(d, False)]
                is_boundary = _IS_BOUNDARY[d](x_idx, y_idx, px_idx, py_idx)

                # Use a closure factory to properly isolate 'd' and 'tgt_slice' during trace loop
                def make_branch(d_val, slice_val):
                    return lambda r: r.at[slice_val].set(
                        cls._incoming_face_edge(
                            recv, t_idx, x_idx, y_idx, px_idx, py_idx, d_val, nx, ny
                        )
                    )

                res = lax.cond(is_boundary, make_branch(d, tgt_slice), lambda r: r, res)
            return res

        # Pass 1: Global boundaries (updates cross-tile edge halos, omitting diagonal corners)
        u = run_pass_global(u)

        # The north/south strips include the newly updated east/west corners.
        u = cls._exchange_internal_halo(u, "x", -1)
        return cls._exchange_internal_halo(u, "y", -2)

    @classmethod
    def update_domain(cls, u):
        """Public API to trigger domain update within the defined Mesh."""
        with cls.mesh:
            return cls._update_domain_single(u)

    # -------------------------------------------------
    # C-Grid Boundary Edge Synchronization
    # -------------------------------------------------
    @classmethod
    def _pack_boundary_edge(cls, u, v, d):
        """Extracts boundary lines using pre-compiled dispatch table."""
        n = cls._n_pad
        line = cls._boundary_pack_fn[d](u, v)
        # The staggered component is shared along one line per physical edge.
        raw = jnp.expand_dims(line, -2)

        cur = raw.shape[-1]
        if cur < n:
            pad_width = [(0, 0)] * raw.ndim
            pad_width[-1] = (0, n - cur)
            raw = jnp.pad(raw, pad_width)
        return raw

    @classmethod
    def _boundary_communication_single(cls, u, v):
        """Average the shared staggered component along each physical face edge."""
        h = cls.halo
        nx = u.shape[-2] - 2 * h
        ny = u.shape[-1] - 2 * h
        if cls._neighbors is not None:
            plan = cls._neighbors.boundary
            rank = cls._block_rank()
            lines = jnp.stack(tuple(cls._pack_boundary_edge(u, v, d) for d in (E, W, N, S)))
            received = plan.exchange(lines, rank)
            edges = plan.unpack(received, plan.routes.receive_edge, rank)
            x, y = lax.axis_index("x"), lax.axis_index("y")
            px, py = cls.mesh.shape["x"], cls.mesh.shape["y"]

            def process_dir(d):
                line = edges[:, d]
                return jnp.swapaxes(line, -1, -2) if _IS_EW[d] else line
        else:
            recv, t, x, y, px, py = cls._gather_face_edges(
                lambda d: cls._pack_boundary_edge(u, v, d)
            )

            def process_dir(d):
                return cls._incoming_face_edge(recv, t, x, y, px, py, d, nx, ny)

        arr_E = process_dir(E)
        val_E = ((v[..., h:-h, cls.IDX_E] + arr_E[..., :, 0]) / 2.0).astype(v.dtype)
        v = lax.cond(
            x == px - 1,
            lambda val: val.at[..., h:-h, cls.IDX_E].set(val_E),
            lambda val: val,
            v,
        )

        arr_W = process_dir(W)
        val_W = ((v[..., h:-h, cls.IDX_W] + arr_W[..., :, 0]) / 2.0).astype(v.dtype)
        v = lax.cond(
            x == 0,
            lambda val: val.at[..., h:-h, cls.IDX_W].set(val_W),
            lambda val: val,
            v,
        )

        arr_N = process_dir(N)
        val_N = ((u[..., cls.IDX_N, h:-h] + arr_N[..., 0, :]) / 2.0).astype(u.dtype)
        u = lax.cond(
            y == py - 1,
            lambda val: val.at[..., cls.IDX_N, h:-h].set(val_N),
            lambda val: val,
            u,
        )

        arr_S = process_dir(S)
        val_S = ((u[..., cls.IDX_S, h:-h] + arr_S[..., 0, :]) / 2.0).astype(u.dtype)
        u = lax.cond(
            y == 0,
            lambda val: val.at[..., cls.IDX_S, h:-h].set(val_S),
            lambda val: val,
            u,
        )

        return u, v

    @classmethod
    def boundary_communication(cls, u, v):
        """Public API to trigger boundary synchronization within the defined Mesh."""
        with cls.mesh:
            return cls._boundary_communication_single(u, v)

    # -------------------------------------------------
    # Print Scheduling Info
    # -------------------------------------------------
    @classmethod
    def print_schedule_info(cls):
        """Prints the calculated topology routing."""
        if cls._routing is None:
            print(
                "Error: Communication is not yet configured. Please call configure() first."
            )
            return

        print("Cubed-sphere edge routing:")
        dn = {E: "E", W: "W", N: "N", S: "S"}
        for t in range(Topology.NTILE):
            routes = []
            for d in (E, W, N, S):
                nb, dB, _ = cls._routing[t, d]
                routes.append(f"{dn[d]}<-T{nb+1}:{dn[int(dB)]}")
            print(f"  Tile {t+1}: " + ", ".join(routes))
