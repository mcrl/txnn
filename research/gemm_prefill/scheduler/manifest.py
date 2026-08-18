"""Read registered schedules and their ordered worker placements."""

from functools import cache
from hashlib import sha256
import json
from pathlib import Path


# Resolve the device table shared by every mask using the same sparse ownership source.
def schedule_header(entry):
    stem = f"{Path(entry['source_file']).stem}_schedule" if entry.get("worker_cores") else entry["artifact_stem"]
    return Path(__file__).with_name("artifacts") / f"{stem}.hpp"


# Index one manifest snapshot by artifact name and exact ordered worker placement.
@cache
def load_schedule_manifest():
    path = Path(__file__).with_suffix(".json")
    raw = path.read_bytes()
    manifest = json.loads(raw)
    schedules, placements = {}, {}
    for entry in manifest["artifacts"]:
        if "worker_placement" in entry:
            entry["worker_cores"] = manifest["worker_placements"][entry["worker_placement"]]
        stem = entry["artifact_stem"]
        workers = entry.get("worker_cores") or [
            [x, y] for y in range(entry["grid_h"]) for x in range(entry["grid_w"])]
        key = (entry["arch"], entry["grid_w"], entry["grid_h"], int(entry["harvest_mask"], 0),
               tuple(map(tuple, workers)))
        if stem in schedules:
            raise ValueError(f"Duplicate registered prefill schedule: {stem}")
        if key in placements:
            raise ValueError(f"Duplicate registered prefill worker placement: {key}")
        schedules[stem] = placements[key] = entry
    source = dict(file=str(path.resolve()), sha256=sha256(raw).hexdigest())
    return schedules, placements, source
