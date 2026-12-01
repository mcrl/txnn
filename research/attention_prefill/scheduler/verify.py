"""Replay a serialized causal GQA plan without invoking the placement model."""

import argparse
from collections import Counter
from fractions import Fraction
from itertools import pairwise
import json
from pathlib import Path

from research.attention_prefill.scheduler.geometry import bounds, coordinates, read_response_route
from research.attention_prefill.scheduler.query_partition import retained_queries, task_volume, work_cuts, work_order
from research.common.topology import RoutingProfile


PLAN_VERSION = 3


# Reject incompatible plans even when Python assertions are disabled.
def require(condition, message):
    if not condition:
        raise ValueError(message)


# Independently reconstruct the multicast links from the physical receiver coordinates.
def broadcast_edges(source, targets, dims, noc, routing_profile=RoutingProfile.BLACKHOLE_TORUS_V1):
    xmin, ymin, xmax, ymax = bounds(targets)
    edges = set()

    if routing_profile == RoutingProfile.MESH_X_FIRST_V1:
        require(noc == 0, "Mesh broadcasts require NoC 0")
        # Trace the paths to both ends of every row, through the nearest entry column.
        entry = min(max(source[0], xmin), xmax)
        for y in range(ymin, ymax + 1):
            for x in (xmin, xmax):
                point = list(source)
                for axis, stop in ((0, entry), (1, y), (0, x)):
                    step = 1 if stop > point[axis] else -1
                    while point[axis] != stop:
                        previous = tuple(point)
                        point[axis] += step
                        edges.add((*previous, *point, noc))
        return edges

    # On a torus the selected NoC fixes the direction of the entry leg, Y trunk and X branches.
    sign = 1 - 2 * noc

    # Add the given number of signed hops along one torus axis.
    def line(start, axis, count):
        p = start
        for _ in range(count):
            dst = list(p)
            dst[axis] = (p[axis] + sign) % dims[axis]
            dst = tuple(dst)
            edges.add((*p, *dst, noc))
            p = dst

    xs = range(xmin, xmax + 1)
    ys = range(ymin, ymax + 1)
    entry = min(xs, key=lambda x: (sign * (x - source[0])) % dims[0])
    line(source, 0, (sign * (entry - source[0])) % dims[0])
    line((entry, source[1]), 1, max((sign * (y - source[1])) % dims[1] for y in ys))
    for y in ys:
        line((entry, y), 0, max((sign * (x - entry)) % dims[0] for x in xs))
    return edges


# Validate partition, layout, port assignments, tree exclusion, channel ownership and objective.
def placement_metrics(plan, raw):
    ordered = plan["version"] == 4
    require(plan["version"] in (PLAN_VERSION, 4) and ordered == ("query_order" in plan),
            "Unsupported prefill placement plan version or query order")
    top, physical, virtual = coordinates(raw)
    require(plan["device_signature"] == top.device_signature
            and plan["arch"] == top.arch and plan["topology_digest"] == top.digest(), "Topology mismatch")

    B, Hq, H, S, D, BQ, BK, G, T, c, w, size = (
        plan[k] for k in ("B", "Hq", "Hkv", "S", "D", "BQ", "BK", "G", "T", "c", "width", "element_bytes"))
    require(min(B, Hq, H, S, D, BQ, BK, G, T, c, w, size) > 0 and Hq % (w * H) == 0,
            "Invalid attention dimensions or multicast width")
    subgroups = Hq // (w * H)
    banks = range(len(top.dram_banks))
    require(c <= len(banks) and len(plan["groups"]) == G, "Invalid bank chunk count or group count")
    grid = plan["solver"]["worker_grid"]
    eps_c = Fraction(plan["solver"]["eps_C"])
    eps_d = Fraction(plan["solver"]["eps_D"])
    require(0 <= eps_c < 1 and 0 <= eps_d < 1, "Invalid balance tolerance")
    eligible = {p for p in virtual if 0 <= p[0] < grid[0] and 0 <= p[1] < grid[1]}

    layout = {}
    for o in ("k", "v"):
        rows = plan["layout"][o]
        require(len(rows) == B * H, "Missing operand channel layout")
        for row, channels in enumerate(rows):
            require(channels == sorted(set(channels)) and len(channels) == c and set(channels) <= set(banks),
                    "Operand layout requires distinct valid channels in bank chunk order")
            layout[(*divmod(row, H), o)] = channels

    tasks, prefix_work = work_order(plan)
    cuts = work_cuts(prefix_work, G)
    if ordered:
        n = S // BQ
        order = plan["query_order"]
        require(plan["solver"].get("reuse_first_kv") is True and not plan["solver"].get("standard_kv"),
                "Query orders require streaming K/V retention")
        require(S % BQ == 0 and S % BK == 0 and n <= 256 and isinstance(order, list) and
                all(type(q) is int for q in order) and sorted(order) == list(range(n)),
                "Query order must permute the complete Q chunks of one head")
        tasks, prefix_work = work_order(plan, order)
    solver = plan["solver"]
    tree_limit = solver.get("max_tree_edges")
    require(tree_limit is None or tree_limit >= 0, "Invalid multicast tree edge limit")
    retained = retained_queries(plan, tasks, solver.get("standard_kv", False)) if solver.get("reuse_first_kv") else set()
    remaining = set(pairwise(cuts))
    used, trees, owners = set(), set(), {}
    loads = []
    phase_load = [[Fraction(0) for _ in banks] for _ in range(T)]
    for group in plan["groups"]:
        # The rectangle must address exactly the workers that receive this group's multicast.
        lanes = [tuple(p) for p in group["lanes"]]
        noc = group["multicast_noc"]
        require(noc in top.nocs, "Invalid multicast plane")
        require(len(lanes) == len(set(lanes)) == w and set(lanes) <= eligible and not used.intersection(lanes),
                "Group workers overlap, are missing, or lie outside the grid")
        root = lanes[0]
        used.update(lanes)
        x0, y0, x1, y1 = group["rectangle"]
        addressed = {p for p, (x, y) in virtual.items() if x0 <= x <= x1 and y0 <= y <= y1}
        require(len(addressed) == (x1 - x0 + 1) * (y1 - y0 + 1) and x0 <= x1 and y0 <= y1
                and addressed | {root} == set(lanes) and addressed, "Invalid virtual receiver rectangle")
        targets = {physical[p] for p in addressed}
        px0, py0, px1, py1 = bounds(targets)
        require({p for p, (x, y) in physical.items() if px0 <= x <= px1 and py0 <= y <= py1} == addressed,
                "Physical broadcast would include other workers")
        if w > 1:
            edges = broadcast_edges(physical[root], targets, top.physical_grid_size, noc, top.routing_profile)
            require(tree_limit is None or len(edges) <= tree_limit, "Multicast tree exceeds its edge limit")
            require(not edges.intersection(trees), "Multicast trees share a directed link")
            trees.update(edges)

        interval = tuple(group["query_range"])
        require(interval in remaining, "Query range differs from the fixed contiguous zigzag partition")
        remaining.remove(interval)
        start, stop = interval
        loads.append(prefix_work[stop] - prefix_work[start])
        bytes_per_head = Counter()
        for i in range(start, stop):
            b, h, q = tasks[i]
            _, prefix = task_volume(q, S, BQ, BK)
            if i != start and i in retained:
                prefix -= min(prefix, BK)
            bytes_per_head[b, h // subgroups] += prefix * D * size

        # Every required bank chunk contributes traffic, including reads that share the same root port.
        missing = {(b, h, op, bank) for b, h in bytes_per_head for op in ("k", "v") for bank in layout[b, h, op]}
        ports, planes = {}, {}
        for b, h, o, d, plane, t in group["reads"]:
            read = (b, h, o, d)
            require(read in missing and 0 <= t < T and plane in top.nocs, "Unexpected or repeated operand read")
            missing.remove(read)
            require(ports.setdefault((plane, t), d) == d and planes.setdefault((d, t), plane) == plane,
                    "Root port or bank/plane constraint violated")
            phase_load[t][d] += Fraction(bytes_per_head[b, h], c)
        require(not missing, "Group is missing a stored operand bank chunk")
        for (plane, t), bank in ports.items():
            for edge in read_response_route(top, physical[root], bank, plane):
                require(owners.setdefault((edge, t), bank) == bank, "Distinct channels share a directed link in a phase")

    require(all(e not in trees for e, _ in owners), "Read/multicast link collision")
    total_work = sum(loads)
    require(all(abs(x * G - total_work) <= eps_c * total_work for x in loads), "Unbalanced core work")
    peak_work = max(loads)

    totals = [sum(row[d] for row in phase_load) for d in banks]
    total_bytes = sum(totals)
    require(all(abs(x * len(banks) - total_bytes) <= eps_d * total_bytes for x in totals), "Unbalanced DRAM traffic")
    peak = sum(max(row) for row in phase_load)
    return dict(groups=G, workers=len(used), query_blocks=len(tasks), phases=T, bank_chunks=c, stripes=c,
                max_worker_query_key_pairs=peak_work, total_read_bytes=str(total_bytes),
                max_channels_per_directed_link_per_phase=int(bool(owners)),
                phase_channel_bytes=[[str(v) for v in row] for row in phase_load],
                J_bytes=str(peak))


def verify_plan(plan, raw):
    metrics = placement_metrics(plan, raw)
    peak = metrics["max_worker_query_key_pairs"]
    require(plan["solver"].get("selected_peak_work", peak) == peak, "Selected peak work mismatch")
    require(Fraction(metrics["J_bytes"]) == Fraction(plan["solver"]["J_bytes"]), "Phase-volume objective mismatch")
    return metrics


# Replay a saved plan against the specified topology export.
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("topology", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify_plan(json.loads(args.plan.read_text()), json.loads(args.topology.read_text()))))


if __name__ == "__main__":
    main()
