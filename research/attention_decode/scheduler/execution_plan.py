"""Balanced output ownership and conflict-free progress-ordered KV allocation."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass

from research.common.work_item_allocation import binomial_child_ranks, make_route_table, solve_work_item_allocation
from research.common.topology import Coord, Noc, NpuTopology

NO_WORKER = (1 << 32) - 1
MAX_REDUCTION_ROUNDS = 8
MAX_WORKERS = 1 << MAX_REDUCTION_ROUNDS
DEFAULT_SEQUENCE_WORKERS = 48
PLAN_SCHEMA_VERSION = 5


@dataclass(frozen=True)
class ReductionChild:
    worker_id: int
    shard_id: int


@dataclass(frozen=True)
class ReductionNode:
    parent_worker_id: int
    send_round: int
    active_rounds: int
    children: tuple[ReductionChild, ...]


# Builds a binomial tree over the physical-order participants of one output.
def make_reduction_node(rank, participants):
    children = [ReductionChild(participants[child], child) for child in binomial_child_ranks(rank, len(participants))]
    active_rounds = len(children)
    children.extend([ReductionChild(NO_WORKER, NO_WORKER)] * (MAX_REDUCTION_ROUNDS - active_rounds))
    parent = send_round = NO_WORKER
    if rank:
        parent = participants[rank & (rank - 1)]
        send_round = (rank & -rank).bit_length() - 1
    return ReductionNode(parent, send_round, active_rounds, tuple(children))


@dataclass(frozen=True)
class ChunkRun:
    first_work: int
    work_stride: int
    work_count: int


@dataclass(frozen=True)
class OutputTask:
    batch: int
    kv_head: int
    work_count: int
    shard_id: int
    group_size: int
    mailbox_slot: int
    parent_mailbox_slot: int
    reduction: ReductionNode
    chunk_runs: tuple[ChunkRun, ...]


@dataclass(frozen=True)
class BankSegment:
    work_item_count: int
    bank: int
    bank_slot: int
    work_item_base: int
    reader_noc: Noc
    bank_items_per_cycle: int


@dataclass(frozen=True)
class WorkerPlan:
    worker_id: int
    logical_core: Coord
    physical_noc0_core: Coord
    writer_noc: Noc
    work_item_count: int
    tasks: tuple[OutputTask, ...]
    bank_segments: tuple[BankSegment, ...]


@dataclass(frozen=True)
class ExecutionPlan:
    bank_count: int
    worker_count: int
    max_bank_slots: int
    work_units_per_batch: int
    work_items_per_bank: int
    workers: tuple[WorkerPlan, ...]
    kv_chunk_size: int = 128

    # Returns one past the largest batch ID in the task table.
    @property
    def batch_count(self):
        return 1 + max(task.batch for worker in self.workers for task in worker.tasks)

    # Serializes ownership and routes without duplicating the deterministic route lookup table.
    def to_dict(self):
        return dict(schema_version=PLAN_SCHEMA_VERSION, **asdict(self))

    # Restores current ownership and rejects incompatible packed layouts.
    @classmethod
    def from_dict(cls, payload):
        if payload.get("schema_version") != PLAN_SCHEMA_VERSION:
            raise ValueError("Attention execution plans require schema_version=5")
        workers = []
        for worker in payload["workers"]:
            tasks = []
            for task in worker["tasks"]:
                reduction = task["reduction"]
                tasks.append(OutputTask(**{**task,
                    "reduction": ReductionNode(**{**reduction,
                        "children": tuple(ReductionChild(**child) for child in reduction["children"])}),
                    "chunk_runs": tuple(ChunkRun(**run) for run in task["chunk_runs"])}))
            workers.append(WorkerPlan(**{**worker, "logical_core": tuple(worker["logical_core"]),
                "physical_noc0_core": tuple(worker["physical_noc0_core"]), "writer_noc": Noc(worker["writer_noc"]),
                "tasks": tuple(tasks), "bank_segments": tuple(BankSegment(**segment) for segment in worker["bank_segments"])}))
        return cls(**{name: payload[name] for name in (
            "bank_count", "worker_count", "max_bank_slots", "work_units_per_batch", "work_items_per_bank", "kv_chunk_size")},
            workers=tuple(workers))

    # Hashes complete logical ownership and physical allocation.
    def digest(self):
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    # Bind each worker's tasks, routes, and compressed route lookup table.
    def to_worker_configs(self, ttnn_module):
        api = ttnn_module._ttnn.operations.experimental
        workers = []
        for worker in self.workers:
            routes = [asdict(segment) for segment in worker.bank_segments]
            table, period, words = make_route_table(routes)
            tasks = [api.OptimizedAttentionOutputTaskConfig(
                **{name: getattr(task, name) for name in (
                    "batch", "kv_head", "work_count", "shard_id", "group_size", "mailbox_slot", "parent_mailbox_slot")},
                parent_worker_id=task.reduction.parent_worker_id,
                send_round=task.reduction.send_round, active_rounds=task.reduction.active_rounds,
                children=[api.OptimizedAttentionReductionChildConfig(**asdict(child)) for child in task.reduction.children],
                chunk_runs=[api.OptimizedAttentionChunkRunConfig(**asdict(run)) for run in task.chunk_runs])
                for task in worker.tasks]
            workers.append(api.OptimizedAttentionWorkerConfig(
                logical_core=ttnn_module.CoreCoord(*worker.logical_core),
                writer_noc=ttnn_module.NOC.NOC_0 if worker.writer_noc == Noc.NOC_0 else ttnn_module.NOC.NOC_1,
                work_item_count=worker.work_item_count, tasks=tasks,
                bank_segments=[api.OptimizedAttentionBankSegmentConfig(**route) for route in routes],
                route_table=list(table), route_period=period, route_words_per_item=words))
        return workers

    # Bind the single-device geometry and worker table.
    def to_program_config(self, ttnn_module=None):
        if ttnn_module is None:
            import ttnn as ttnn_module
        return ttnn_module._ttnn.operations.experimental.OptimizedAttentionProgramConfig(
            bank_count=self.bank_count, max_bank_slots=self.max_bank_slots,
            work_units_per_batch=self.work_units_per_batch, work_items_per_bank=self.work_items_per_bank,
            workers=self.to_worker_configs(ttnn_module), kv_chunk_size=self.kv_chunk_size)


# Compresses chunks into runs whose strides change when another rank exhausts its quota.
def _chunk_runs(chunks):
    runs = []
    start = 0
    while start < len(chunks):
        stride = chunks[start + 1] - chunks[start] if start + 1 < len(chunks) else 1
        end = start + 1
        while end < len(chunks) and chunks[end] == chunks[start] + (end - start) * stride:
            end += 1
        runs.append(ChunkRun(chunks[start], stride, end - start))
        start = end
    return tuple(runs)


# Fills physical-order core quotas with consecutive outputs and distributes each output cyclically.
def _partition_outputs(demands, batch_size, kv_heads, work_units):
    pieces = [[] for _ in demands]
    worker_id, remaining = 0, demands[0]
    for output in range(batch_size * kv_heads):
        pending, participants, quotas = work_units, [], []
        while pending:
            if remaining == 0:
                worker_id += 1
                remaining = demands[worker_id]
            count = min(pending, remaining)
            participants.append(worker_id)
            quotas.append(count)
            pending -= count
            remaining -= count
        chunks = [[] for _ in participants]
        available = list(range(len(participants)))
        position = 0
        while available:
            for rank in available:
                chunks[rank].append(position)
                position += 1
            available = [rank for rank in available if len(chunks[rank]) < quotas[rank]]
        slots = [sum(task.group_size > 1 for task in pieces[worker]) for worker in participants]
        for rank, worker in enumerate(participants):
            reduction = make_reduction_node(rank, participants)
            parent_rank = rank & (rank - 1)
            pieces[worker].append(OutputTask(
                output // kv_heads, output % kv_heads, quotas[rank], rank, len(participants),
                slots[rank] if len(participants) > 1 else NO_WORKER,
                slots[parent_rank] if rank else NO_WORKER, reduction, _chunk_runs(chunks[rank])))
    return pieces


# Solves topology/Q/W allocation before assigning output ownership.
def solve_decode_plan(topology: NpuTopology, batch_size: int, sequence_length: int,
                      sequence_worker_limit=DEFAULT_SEQUENCE_WORKERS, max_seconds=60.0,
                      *, kv_heads=1, kv_chunk_size=128):
    assert kv_chunk_size > 0 and kv_chunk_size % 128 == 0
    assert sequence_length >= kv_chunk_size and sequence_length % kv_chunk_size == 0
    assert batch_size > 0 and kv_heads > 0 and sequence_worker_limit > 0
    work_units = sequence_length // kv_chunk_size
    total = batch_size * kv_heads * work_units
    count = min(len(topology.worker_cores), sequence_worker_limit, total)
    assert count <= MAX_WORKERS, "Worker count exceeds the binomial tree ABI"
    assignments, allocation = solve_work_item_allocation(
        topology, total_work_items=total, worker_count=count, max_seconds=max_seconds)
    if assignments is None:
        raise ValueError(f"attention allocation solver returned {allocation['status']}")
    pieces = _partition_outputs([core["work_item_count"] for core in assignments], batch_size, kv_heads, work_units)
    workers = []
    for worker_id, core in enumerate(assignments):
        segments = tuple(BankSegment(**dict(route, reader_noc=Noc(route["reader_noc"]))) for route in core["bank_routes"])
        first_noc = segments[0].reader_noc
        workers.append(WorkerPlan(worker_id, tuple(core["logical_core"]), tuple(core["physical_noc0_core"]),
            next((noc for noc in topology.nocs if noc != first_noc), first_noc), core["work_item_count"],
            tuple(pieces[worker_id]), segments))
    return ExecutionPlan(len(topology.dram_banks), count,
        1 + max(segment.bank_slot for worker in workers for segment in worker.bank_segments), work_units,
        max(allocation["bank_work_items"]), tuple(workers), kv_chunk_size), allocation


# Returns the allocation without solver diagnostics.
def make_decode_plan(*args, **kwargs):
    return solve_decode_plan(*args, **kwargs)[0]
