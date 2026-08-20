"""Assign fixed GEMM blocks to balanced physical cores and per-output reduction trees."""

import hashlib
import json

NO_WORKER = (1 << 32) - 1
PLAN_SCHEMA_VERSION = 4


# Resolve the fixed tile-block geometry, retaining the old rank setting only as a width seed.
def block_geometry(k, n, worker_count, block_k=2, block_n=None, k_partitions=1):
    assert k > 0 and k % 32 == 0 and n > 0
    assert min(worker_count, block_k, k_partitions) > 0
    kt, nt = k // 32, (n + 31) // 32
    groups = (worker_count + k_partitions - 1) // k_partitions
    block_n = (nt + groups - 1) // groups if block_n is None else block_n
    assert block_n > 0
    return block_k, block_n, (kt + block_k - 1) // block_k, (nt + block_n - 1) // block_n


# Fill balanced selected cores in physical serpentine order with consecutive output work items.
def make_work_plan(topology, k, n, *, worker_count, block_k=2, block_n=None, k_partitions=1,
                   max_seconds=60, search_workers=8):
    from research.common.work_item_allocation import binomial_child_ranks, solve_work_item_allocation

    bk, bn, kb, nb = block_geometry(k, n, worker_count, block_k, block_n, k_partitions)
    count = min(worker_count, kb * nb)
    assert count <= len(topology.worker_cores), "Workers exceed the application grid"
    assignments, report = solve_work_item_allocation(
        topology, total_work_items=kb * nb, worker_count=count,
        max_seconds=max_seconds, search_workers=search_workers)
    if assignments is None:
        raise ValueError(f"Decode GEMM work item allocation failed: {report['status']}")
    groups = [dict(group_id=g, n_first=g * bn, n_count=min(bn, (n + 31) // 32 - g * bn),
                   worker_ids=[], task_indices=[]) for g in range(nb)]
    workers, cursor = [], 0
    for worker_id, assigned in enumerate(assignments):
        worker = dict(assigned, worker_id=worker_id, first_work_item=cursor, tasks=[])
        remaining = worker["work_item_count"]
        while remaining:
            group_id, first = divmod(cursor, kb)
            size = min(remaining, kb - first)
            group = groups[group_id]
            group["worker_ids"].append(worker_id)
            group["task_indices"].append(len(worker["tasks"]))
            worker["tasks"].append(dict(group_id=group_id, first_local_work_item=cursor - worker["first_work_item"],
                                        k_first=first * bk, work_item_count=size))
            cursor += size
            remaining -= size
        workers.append(worker)
    next_event = [0] * len(workers)
    for group in groups:
        ids = group["worker_ids"]
        tasks = [workers[wid]["tasks"][tid] for wid, tid in zip(ids, group["task_indices"])]
        for rank, (worker_id, task) in enumerate(zip(ids, tasks)):
            children = [ids[child] for child in binomial_child_ranks(rank, len(ids))]
            event = NO_WORKER
            if children:
                event = next_event[worker_id]
                next_event[worker_id] += 1
            parent_id = parent_slot = parent_event = NO_WORKER
            if rank:
                # Clearing the lowest set bit selects a parent whose mailbox has already been assigned.
                parent = rank & (rank - 1)
                parent_id, parent_event = ids[parent], tasks[parent]["mailbox_event"]
                parent_slot = (rank - parent).bit_length() - 1
            task.update(rank=rank, rank_count=len(ids), children=children, mailbox_event=event,
                        parent_worker_id=parent_id, parent_mailbox_slot=parent_slot, parent_mailbox_event=parent_event)
    assert max(next_event) <= 2, "A contiguous stream can share only its first and last outputs"
    plan = dict(schema_version=PLAN_SCHEMA_VERSION, k=k, n=n, bank_count=len(topology.dram_banks),
                topology_digest=topology.digest(), requested_worker_count=worker_count, worker_count=count,
                block_k=bk, block_n=bn, k_blocks=kb, n_blocks=nb, total_work_items=kb * nb,
                block_n_seed_k_partitions=k_partitions if block_n is None else None,
                work_items_per_bank=max(report["bank_work_items"]), groups=groups, workers=workers)
    validate_work_plan(plan)
    report["plan_digest"] = plan_digest(plan)
    return plan, report


# Reject gaps, duplicated work, invalid reduction trees, and overlapping bank-local storage.
def validate_work_plan(plan):
    assert plan["schema_version"] == PLAN_SCHEMA_VERSION, "Decode GEMM requires ownership schema version 4"
    bk, bn, kb, nb = (plan[key] for key in ("block_k", "block_n", "k_blocks", "n_blocks"))
    assert min(bk, bn, kb, nb, plan["k"], plan["n"]) > 0 and plan["k"] % 32 == 0
    assert kb == (plan["k"] // 32 + bk - 1) // bk
    assert nb == ((plan["n"] + 31) // 32 + bn - 1) // bn
    workers, groups, banks = plan["workers"], plan["groups"], plan["bank_count"]
    assert len(workers) == plan["worker_count"] > 0 and len(groups) == nb
    low, extra = divmod(kb * nb, len(workers))
    cursor, bank_ranges = 0, [[] for _ in range(banks)]
    for index, worker in enumerate(workers):
        assert worker["worker_id"] == index and worker["first_work_item"] == cursor
        assert worker["work_item_count"] in (low, low + bool(extra))
        local = 0
        for task in worker["tasks"]:
            assert task["first_local_work_item"] == local and task["work_item_count"] > 0
            assert task["group_id"] * kb + task["k_first"] // bk == cursor + local
            assert task["k_first"] % bk == 0 and task["k_first"] // bk + task["work_item_count"] <= kb
            local += task["work_item_count"]
        assert local == worker["work_item_count"]
        cursor += local
        worker_ranges = {}
        for route in worker["bank_routes"]:
            bank, first, size = route["bank"], route["work_item_base"], route["work_item_count"]
            base, count = worker_ranges.get(bank, (first, 0))
            assert 0 <= bank < banks and first == base
            assert route["reader_noc"] in (0, 1) and size > 0
            worker_ranges[bank] = (base, count + size)
        assert sum(count for _, count in worker_ranges.values()) == local
        for bank, span in worker_ranges.items():
            bank_ranges[bank].append(span)
    assert cursor == kb * nb == plan["total_work_items"]
    for field in ("logical_core", "physical_noc0_core"):
        assert len({tuple(w[field]) for w in workers}) == len(workers), "Worker coordinates must be unique"
    for group in groups:
        ids, indices = group["worker_ids"], group["task_indices"]
        end = 0
        for rank, (wid, tid) in enumerate(zip(ids, indices)):
            task = workers[wid]["tasks"][tid]
            assert task["group_id"] == group["group_id"] and task["rank"] == rank and task["rank_count"] == len(ids)
            assert task["k_first"] == end * bk
            end += task["work_item_count"]
            parent = NO_WORKER if rank == 0 else ids[rank & (rank - 1)]
            assert task["parent_worker_id"] == parent
            expected = [ids[rank + (1 << level)] for level in range((len(ids) - 1).bit_length())
                        if rank % (2 << level) == 0 and rank + (1 << level) < len(ids)]
            assert task["children"] == expected
        assert end == kb
    for ranges in bank_ranges:
        end = 0
        for first, size in sorted(ranges):
            assert first == end
            end += size
        assert end in (kb * nb // banks, (kb * nb + banks - 1) // banks)
        assert end <= plan["work_items_per_bank"]


# Hash the complete ownership, placement, fixed work-item geometry, and packed layout.
def plan_digest(plan):
    return hashlib.sha256(json.dumps(plan, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
