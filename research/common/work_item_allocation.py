"""Balance core and bank work items and interleave conflict-free DRAM routes."""

import time
from array import array
from collections import OrderedDict, defaultdict
from copy import deepcopy
from functools import lru_cache
from itertools import product
from math import gcd

from .topology import route_edges

_ALLOCATION_CACHE = OrderedDict()
_ALLOCATION_CACHE_LIMIT = 64


# Yield the children of one reduction rank in increasing binomial round order.
def binomial_child_ranks(rank, participant_count):
    distance = 1
    while rank % (2 * distance) == 0 and rank + distance < participant_count:
        yield rank + distance
        distance *= 2


# Retain immutable route indices and only isolation constraints not implied by another edge.
@lru_cache(maxsize=4)
def _topology_data(topology):
    workers = tuple(sorted(topology.worker_cores, key=lambda worker: worker.logical_core[::-1]))
    routes, edge_terms = [], defaultdict(lambda: defaultdict(list))
    for bank, dram in enumerate(topology.dram_banks):
        for core, worker in enumerate(workers):
            for index, noc in enumerate(topology.nocs):
                edges = route_edges(topology, dram.physical_noc0_endpoints[index], worker.physical_noc0_core, noc)
                route_index = len(routes)
                routes.append(((bank, core, noc), edges))
                for edge in edges:
                    edge_terms[edge][bank].append(route_index)
    signatures = dict.fromkeys(tuple((bank, tuple(terms)) for bank, terms in sorted(owners.items()))
                               for owners in edge_terms.values() if len(owners) > 1)
    maximal = []
    for signature in sorted(signatures, key=lambda item: -sum(len(terms) for _, terms in item)):
        # Each route belongs to one bank, so containment also preserves the bank grouping.
        indices = frozenset(index for _, terms in signature for index in terms)
        if not any(indices <= existing for existing, _ in maximal):
            maximal.append((indices, signature))
    return workers, tuple(routes), tuple(signature for _, signature in maximal)


# Reuse successful exact allocations while keeping geometry-specific report mutations independent.
def solve_work_item_allocation(topology, total_work_items, worker_count, *, max_seconds=60, search_workers=8):
    if (type(total_work_items) is not int or type(worker_count) is not int
            or not 0 < worker_count <= min(total_work_items, len(topology.worker_cores))):
        raise ValueError("Positive work items must cover the requested application workers")
    key = (topology, total_work_items, worker_count, type(max_seconds), max_seconds, type(search_workers), search_workers)
    if key in _ALLOCATION_CACHE:
        _ALLOCATION_CACHE.move_to_end(key)
        return deepcopy(_ALLOCATION_CACHE[key])
    result = _solve_work_item_allocation(topology, total_work_items, worker_count,
                                        max_seconds=max_seconds, search_workers=search_workers)
    if result[0] is not None:
        _ALLOCATION_CACHE[key] = deepcopy(result)
        if len(_ALLOCATION_CACHE) > _ALLOCATION_CACHE_LIMIT:
            _ALLOCATION_CACHE.popitem(last=False)
    return result


# Solve the original balanced allocation objective using equivalent reduced edge constraints.
def _solve_work_item_allocation(topology, total_work_items, worker_count, *, max_seconds=60, search_workers=8):
    import ortools
    from ortools.sat.python import cp_model

    workers, route_items, owner_groups = _topology_data(topology)
    banks, cores, nocs = range(len(topology.dram_banks)), range(len(workers)), topology.nocs
    low, remainder = divmod(total_work_items, len(banks))
    high = low + bool(remainder)
    core_low, core_remainder = divmod(total_work_items, worker_count)
    core_high = core_low + bool(core_remainder)
    model = cp_model.CpModel()
    placement = [model.new_bool_var(f"p_{core}") for core in cores]
    model.add(sum(placement) == worker_count)
    flows, selected, routes = {}, {}, dict(route_items)
    flow_limit = min(core_high, high)
    for bank in banks:
        for core, noc in product(cores, nocs):
            flows[bank, core, noc] = q = model.new_int_var(0, flow_limit, f"q_{bank}_{core}_{int(noc)}")
            selected[bank, core, noc] = x = model.new_bool_var(f"x_{bank}_{core}_{int(noc)}")
            model.add(q >= x)
            model.add(q <= flow_limit * x)
        work_items = sum(flows[bank, core, noc] for core in cores for noc in nocs)
        model.add(work_items >= low)
        model.add(work_items <= high)
    for core in cores:
        work_items = sum(flows[bank, core, noc] for bank in banks for noc in nocs)
        model.add(work_items >= core_low * placement[core])
        model.add(work_items <= core_high * placement[core])
    model.add(sum(flows.values()) == total_work_items)
    route_variables = tuple(selected.values())
    for edge_index, owners in enumerate(owner_groups):
        active = []
        for bank, indices in owners:
            owner = model.new_bool_var(f"owner_{bank}_{edge_index}")
            model.add_max_equality(owner, [route_variables[index] for index in indices])
            active.append(owner)
        model.add(sum(active) <= 1)

    scale = len(selected) + 1
    model.minimize(scale * sum(len(routes[key]) * q for key, q in flows.items()) + sum(selected.values()))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = max_seconds
    solver.parameters.num_search_workers = search_workers
    solver.parameters.random_seed = 0
    started = time.monotonic()
    status = solver.solve(model)
    report = dict(status=solver.status_name(status), topology_digest=topology.digest(),
                  total_work_items=total_work_items, worker_count=worker_count,
                  core_work_item_bounds=[core_low, core_high],
                  bank_work_item_bounds=[low, high], isolation="cross_bank_directed_response_edges",
                  objective="work_item_weighted_hops_then_connections", objective_scale=scale,
                  solver=dict(name="OR-Tools CP-SAT", version=ortools.__version__, seed=0,
                              search_workers=search_workers, max_seconds=max_seconds),
                  elapsed_seconds=time.monotonic() - started, response_stats=solver.response_stats())
    if status not in (cp_model.FEASIBLE, cp_model.OPTIMAL):
        return None, report
    physical_indices = [core for core in cores if solver.boolean_value(placement[core])]
    rows = {y: rank for rank, y in enumerate(sorted({workers[core].physical_noc0_core[1]
                                                  for core in physical_indices}))}
    physical_indices.sort(key=lambda core: (
        workers[core].physical_noc0_core[1],
        (-1 if rows[workers[core].physical_noc0_core[1]] % 2 else 1)
        * workers[core].physical_noc0_core[0]))
    bank_work_items = [0] * len(banks)
    next_bank_slot = [0] * len(banks)
    bank_connections = [[] for _ in banks]
    assignments, core_noc_counts = [], []
    ordered_nocs = sorted(nocs)
    for core, physical in enumerate(physical_indices):
        bank_routes = []
        counts = defaultdict(int)
        for bank in banks:
            for noc in ordered_nocs:
                count = solver.value(flows[bank, physical, noc])
                if count:
                    bank_routes.append(dict(work_item_count=count, bank=bank, bank_slot=next_bank_slot[bank],
                                            work_item_base=bank_work_items[bank], reader_noc=int(noc)))
                    counts[bank] += count
                    bank_connections[bank].append(dict(bank=bank, core=core, reader_noc=int(noc), work_items=count,
                                                       hops=len(routes[bank, physical, noc])))
        divisor = gcd(*(route["work_item_count"] for route in bank_routes))
        for route in bank_routes:
            route["bank_items_per_cycle"] = counts[route["bank"]] // divisor
        for bank, count in counts.items():
            next_bank_slot[bank] += 1
            bank_work_items[bank] += count
        core_noc_counts.append(len({route["reader_noc"] for route in bank_routes}))
        assignments.append(dict(workers[physical].to_dict(), work_item_count=sum(counts.values()), bank_routes=bank_routes))
    connections = [route for group in bank_connections for route in group]
    report.update(bank_work_items=bank_work_items,
                  core_work_items=[assigned["work_item_count"] for assigned in assignments],
                  work_item_weighted_hops=sum(route["hops"] * route["work_items"] for route in connections),
                  connection_count=len(connections), objective_value=solver.objective_value,
                  objective_bound=solver.best_objective_bound,
                  core_noc_counts=core_noc_counts,
                  bank_noc_counts=[len({route["reader_noc"] for route in group}) for group in bank_connections],
                  connections=connections)
    return assignments, report


# Build one repeated EDF route schedule with floor/ceiling quotas at every prefix.
def make_route_table(routes):
    quotas = [route["work_item_count"] for route in routes]
    if not quotas or any(type(count) is not int or count <= 0 for count in quotas):
        raise ValueError("Route quotas must be positive integer work item counts")
    divisor = gcd(*quotas)
    quotas = [count // divisor for count in quotas]
    period = sum(quotas)
    # Every route contributes at least one entry to the normalized period.
    if period >= 1 << 32:
        raise ValueError("Route metadata indices exceed the uint32 device ABI")
    words = 1 if len(routes) <= 32 and period <= 1 << 27 else 2
    counts, bank_counts = [0] * len(routes), defaultdict(int)
    table = array("I")
    for prefix in range(1, period + 1):
        ready = (index for index, count in enumerate(quotas) if counts[index] * period // count < prefix)
        route = min(ready, key=lambda index: (
            ((counts[index] + 1) * period + quotas[index] - 1) // quotas[index], index))
        bank = routes[route]["bank"]
        rank = bank_counts[bank]
        if words == 1:
            table.append((route << 27) | rank)
        else:
            table.extend((route, rank))
        counts[route] += 1
        bank_counts[bank] += 1
    return table, period, words


# Resolve one local item to its bank, reader slot, packed bank offset, and NoC.
def resolve_work_item(routes, table, period, words, local_work_item):
    cycle, index = divmod(local_work_item, period)
    if words == 1:
        encoded = table[index]
        route, rank = routes[encoded >> 27], encoded & ((1 << 27) - 1)
    else:
        route, rank = routes[table[2 * index]], table[2 * index + 1]
    return (route["bank"], route["bank_slot"],
            route["work_item_base"] + cycle * route["bank_items_per_cycle"] + rank,
            route["reader_noc"])
