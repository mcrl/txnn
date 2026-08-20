"""Report the fixed work items, ownership, and emitted GEMM execution policy."""

import ttnn

from research.gemm_decode.execution_plan import plan_digest


# Report the balanced ownership and layout that determine packing and reduction.
def ownership_metadata(plan):
    tasks = [task for worker in plan["workers"] for task in worker["tasks"]]
    tiles_per_item = plan["block_k"] * plan["block_n"]
    bank_tiles = [0] * plan["bank_count"]
    for worker in plan["workers"]:
        for route in worker["bank_routes"]:
            bank_tiles[route["bank"]] += tiles_per_item * route["work_item_count"]
    return dict(
        weight_layout=f"worker_work_items_v{plan['schema_version']}", plan_digest=plan_digest(plan),
        worker_count=plan["worker_count"], requested_worker_count=plan["requested_worker_count"],
        block_k=plan["block_k"], block_n=plan["block_n"], total_work_items=plan["total_work_items"],
        work_items_per_bank=plan["work_items_per_bank"],
        per_core_work_items=[worker["work_item_count"] for worker in plan["workers"]],
        k_partitions=max(task["rank_count"] for task in tasks),
        n_group_tiles=[group["n_count"] for group in plan["groups"]],
        k_tile_counts=sorted({min(task["work_item_count"] * plan["block_k"], plan["k"] // 32 - task["k_first"])
                             for task in tasks}),
        bank_payload_tiles=bank_tiles, ownership=plan)


# Record compile-time Dst policy and the actual per-output stream lengths.
def update_program_metadata(configuration, program):
    lanes = []
    plan = configuration["ownership"]
    blocks = max(task["work_item_count"] for worker in plan["workers"] for task in worker["tasks"])
    for kernel in program.kernels:
        if not kernel.kernel_source.endswith("/compute_gemm.cpp"):
            continue
        args = kernel.compile_time_args
        resident, children = bool(args[4]), bool(args[5])
        lanes.append(dict(lane_tiles=args[1], k_tiles=args[2], k_blocks=blocks,
            resident_dst=resident, has_reduction_children=children,
            compile_time_args=list(args), core_count=kernel.core_ranges.num_cores(),
            fp32_dest_acc_en=kernel.config.fp32_dest_acc_en,
            remote_unpack_fp32=children and len(kernel.config.unpack_to_dest_mode) > 16 and
                kernel.config.unpack_to_dest_mode[16] == ttnn.UnpackToDestMode.UnpackToDestFp32,
            dst_full_sync_en=kernel.config.dst_full_sync_en,
            dst_capacity_tiles=(4 if kernel.config.fp32_dest_acc_en else 8) * (2 if kernel.config.dst_full_sync_en else 1),
            final_packer_l1_acc=False, packer_l1_acc=not resident and blocks > 2))
    compute_config = configuration["compute_kernel_config"]
    configuration.update(k_blocks=max(lane["k_blocks"] for lane in lanes),
        resident_dst_lane_tiles=sorted({lane["lane_tiles"] for lane in lanes if lane["resident_dst"]}),
        resident_dst_all_lanes=all(lane["resident_dst"] for lane in lanes), final_packer_l1_acc=False,
        packer_l1_acc=any(lane["packer_l1_acc"] for lane in lanes),
        requested_dst_full_sync_en=compute_config["dst_full_sync_en"], compute_lane_modes=lanes,
        dst_full_sync_lane_tiles=sorted({lane["lane_tiles"] for lane in lanes if lane["dst_full_sync_en"]}),
        dst_full_sync_all_lanes=all(lane["dst_full_sync_en"] for lane in lanes))
    actual_sync = {lane["dst_full_sync_en"] for lane in lanes}
    compute_config["dst_full_sync_en"] = actual_sync.pop() if len(actual_sync) == 1 else None
