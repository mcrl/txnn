"""Topology coordinates, multicast trees and DRAM response routes."""

from functools import lru_cache

from research.common.topology import NpuTopology, RoutingProfile, route_edges, route_edges_for_grid


# Load both addressing coordinates and physical router coordinates from the same export.
def coordinates(raw):
    top = NpuTopology.from_dict(raw)
    mesh = top.routing_profile == RoutingProfile.MESH_X_FIRST_V1
    if top.arch == "synthetic":
        if top.nocs != ((0,) if mesh else (0, 1)):
            raise ValueError("Synthetic placement requires one mesh NoC or two torus NoCs")
    elif mesh:
        raise ValueError("Prefill hardware placement requires a Blackhole or Wormhole routing profile")
    physical = {w.logical_core: w.physical_noc0_core for w in top.worker_cores}
    virtual_map = raw.get("logical_to_virtual_noc0_map")
    if virtual_map is None:
        if top.arch == "synthetic":
            return top, physical, physical
        raise ValueError("The topology export must include logical_to_virtual_noc0_map")
    virtual = {p: tuple(virtual_map[p[1]][p[0]]) for p in physical}
    return top, physical, virtual


# Neighboring rectangles and roots share directed torus segments.
@lru_cache(maxsize=8192)
def _segment(start, axis, stop, size, noc):
    point = start
    edges = []
    while point[axis] != stop:
        value = (point[axis] + 1 - 2 * noc) % size
        nxt = (point[0], value) if axis else (value, point[1])
        edges.append((*point, *nxt, noc))
        point = nxt
    return tuple(edges)


# Follow the X entry, Y trunk and X row branches, including physical transit routers.
def multicast_tree(root, box, dims, noc, routing_profile=RoutingProfile.BLACKHOLE_TORUS_V1):
    xmin, ymin, xmax, ymax = box
    x, yroot = root
    if routing_profile == RoutingProfile.MESH_X_FIRST_V1:
        x = min(max(x, xmin), xmax)
        trunk = (x, yroot)
        edges = set(route_edges_for_grid(dims, routing_profile, root, trunk, noc))
        for y in range(ymin, ymax + 1):
            row = (x, y)
            edges.update(route_edges_for_grid(dims, routing_profile, trunk, row, noc))
            for end in (xmin, xmax):
                edges.update(route_edges_for_grid(dims, routing_profile, row, (end, y), noc))
        return frozenset(edges)

    if not xmin <= x <= xmax:
        x = xmax if noc else xmin
    edges = set(_segment(root, 0, x, dims[0], noc))
    # All paths on a row are prefixes of the path to its farthest receiver.
    predecessor = (x - (1 - 2 * noc)) % dims[0]
    end = predecessor if xmin <= predecessor <= xmax else (xmin if noc else xmax)
    for y in range(ymin, ymax + 1):
        edges.update(_segment((x, yroot), 1, y, dims[1], noc))
        edges.update(_segment((x, y), 0, end, dims[0], noc))
    return frozenset(edges)


# Return the inclusive bounding box in a single coordinate system.
def bounds(points):
    xs, ys = zip(*points)
    return min(xs), min(ys), max(xs), max(ys)


# Route a DRAM read response from its plane-specific endpoint to a physical root.
def read_response_route(top, root, bank, noc):
    endpoint = top.dram_banks[bank].physical_noc0_endpoints[noc]
    return route_edges(top, endpoint, root, noc)
