"""Fixed causal query order, group boundaries, and K/V read demand for placement."""

from bisect import bisect_left
from collections import Counter
from itertools import accumulate, pairwise, product
from operator import eq, le


# Count work and traffic from the causal prefix of each query block, including tails.
def task_volume(q, S, BQ, BK):
    end = min(S, (q + 1) * BQ)
    prefix = min(S, ((end + BK - 1) // BK) * BK)
    return (end - q * BQ) * prefix, prefix


# List the head-major zigzag tasks and their cumulative work per query lane.
def work_order(shape, order=None):
    B, S, BQ, BK = (shape[k] for k in ("B", "S", "BQ", "BK"))
    H = shape["Hq"] // shape["width"]
    nq = (S + BQ - 1) // BQ
    work = [task_volume(q, S, BQ, BK)[0] for q in range(nq)]
    if order is None:
        order = [j // 2 if j % 2 == 0 else nq - 1 - j // 2 for j in range(nq)]
    tasks = [(b, h, q) for b, h in product(range(B), range(H)) for q in order]
    prefix = list(accumulate((work[q] for _, _, q in tasks), initial=0))
    return tasks, prefix


# Split a fixed work order at the nearest cumulative boundaries for nonempty groups.
def work_cuts(prefix, G):
    count = len(prefix) - 1
    if not 1 <= G <= count:
        raise ValueError("Group count must be between one and the number of query blocks")
    cuts = [0]
    for i in range(1, G):
        # Prefix work is integral; compare the two distances before dividing by G.
        numerator = prefix[-1] * i
        j = bisect_left(prefix, (numerator + G - 1) // G)
        if j and 2 * numerator < G * (prefix[j - 1] + prefix[j]):
            j -= 1
        cuts.append(max(cuts[-1] + 1, min(j, count - G + i)))
    cuts.append(count)
    return cuts


# Choose the feasible partition with the smallest peak work, keeping the first count on ties.
def best_partition(prefix, counts, tolerance):
    total = prefix[-1]
    allowed = tolerance * total
    best = None
    for count in counts:
        cuts = work_cuts(prefix, count)
        loads = [prefix[end] - prefix[start] for start, end in pairwise(cuts)]
        peak = max(loads)
        if (best is None or peak < best[1]) and max(peak * count - total, total - min(loads) * count) <= allowed:
            best = cuts, peak
    return best


# Find transitions where the previous query leaves this stream's entire first K/V block in the CBs.
def retained_queries(shape, tasks, fp32_dest_acc=False):
    bq, bk = shape["BQ"], shape["BK"]
    subgroups = shape["Hq"] // (shape["Hkv"] * shape["width"])
    full_first_block = le if fp32_dest_acc else eq
    return {i for i, ((b0, h0, q0), (b1, h1, _)) in enumerate(pairwise(tasks), 1)
            if full_first_block((q0 + 1) * bq, bk) and b0 == b1 and h0 // subgroups == h1 // subgroups}


# Only streaming needs the successor index: its sole eligible query has the same zigzag successor in every head.
def partition_reuse(tasks, retained, cuts):
    count = len(retained) - sum(i in retained for i in cuts[1:-1])
    return count, tasks[next(iter(retained))][2] if count else 0


# Count each group's K/V bytes per operand for the chosen query boundaries.
def partition_demand(shape, tasks, cuts, reuse_first_kv=False, fp32_dest_acc=False):
    ranges = list(pairwise(cuts))
    retained = retained_queries(shape, tasks, fp32_dest_acc) if reuse_first_kv else set()
    subgroups = shape["Hq"] // (shape["Hkv"] * shape["width"])
    demand = []
    for start, end in ranges:
        by_operand = Counter()
        for i in range(start, end):
            b, h, q = tasks[i]
            _, keys = task_volume(q, shape["S"], shape["BQ"], shape["BK"])
            if i != start and i in retained:
                keys -= min(keys, shape["BK"])
            for operand in ("k", "v"):
                by_operand[b, h // subgroups, operand] += keys * shape["D"] * shape["element_bytes"]
        demand.append(by_operand)
    return ranges, demand


# Partition queries across the requested groups and count each group's K/V bytes per operand.
def partition(shape, tolerance, reuse_first_kv=False, fp32_dest_acc=False):
    tasks, prefix = work_order(shape)
    choice = best_partition(prefix, (shape["G"],), tolerance)
    if choice is None:
        raise ValueError("No query partition meets the requested core balance")
    cuts, peak = choice
    ranges, demand = partition_demand(shape, tasks, cuts, reuse_first_kv, fp32_dest_acc)
    return ranges, demand, peak
