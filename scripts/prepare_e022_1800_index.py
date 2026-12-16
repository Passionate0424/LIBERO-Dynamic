#!/usr/bin/env python3
"""Prepare compact index & action/state arrays for all 1,800 fastwam_gripperfixed episodes.

Runs under Fast-WAM/env/bin/python (has pyarrow) so the MuJoCo replay exporter
under LIBERO-Dynamic/env/bin/python has zero pyarrow dependency.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def parse_tid(item_id: str) -> int:
    m = re.search(r"_task(\d+)__", item_id)
    if not m:
        raise ValueError(f"Cannot parse task_id from item_id={item_id}")
    return int(m.group(1))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path.home() / "project/VLA/LIBERO-Dynamic/runs/E006-asymmetric-dual-loop/data/fastwam_gripperfixed",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path.home() / "project/VLA/LIBERO-Dynamic/runs/E022-physical-gt-dataset",
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    sel_all = json.loads((args.dataset_root / "libero_spatial/provenance/selection_1800.json").read_text())["episodes"]
    by_item = {e["item_id"]: e for e in sel_all}

    records: list[dict] = []
    arrays: dict[str, np.ndarray] = {}
    for suite in ("libero_spatial", "libero_object", "libero_goal", "libero_10"):
        pqs = sorted((args.dataset_root / suite / "data/chunk-000").glob("*.parquet"))
        for pq_path in pqs:
            t = pq.read_table(pq_path)
            item_id = str(t["source.item_id"][0].as_py())
            ep_num = int(t["episode_index"][0].as_py())
            se = by_item[item_id]
            rpc = se.get("raw_phase_catalog") or {}
            rec = {
                "suite": suite,
                "episode_index": ep_num,
                "item_id": item_id,
                "task_id": parse_tid(item_id),
                "language": str(se.get("language", "")),
                "static_demo_key": str(t["source.static_demo_key"][0].as_py()),
                "speed_mps": float(t["dynamic.speed_mps"][0].as_py()[0]),
                "level": int(t["dynamic.level"][0].as_py()[0]),
                "trajectory_index": int(t["dynamic.trajectory_index"][0].as_py()[0]),
                "phase_offset_ratio": float(t["dynamic.phase_offset_ratio"][0].as_py()[0]),
                "phase_prime_steps": int(rpc.get("phase_prime_steps") or 0),
                "dynamic_eval_route": str(rpc.get("dynamic_eval_route") or "preview_compatible"),
                "n_steps": len(t),
                "video_relpath": f"{suite}/videos/chunk-000/observation.images.image/episode_{ep_num:06d}.mp4",
            }
            records.append(rec)
            arrays[f"{item_id}__states"] = np.asarray(t["observation.state"].to_pylist(), dtype=np.float32)
            arrays[f"{item_id}__actions"] = np.asarray(t["action"].to_pylist(), dtype=np.float32)

    assert len(records) == 1800, f"Expected 1800 episodes, got {len(records)}"
    idx_path = args.out_dir / "e022_1800_index.json"
    npz_path = args.out_dir / "e022_1800_inputs.npz"
    idx_path.write_text(json.dumps(records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    np.savez_compressed(npz_path, **arrays)
    print(f"Prepared {len(records)} episodes -> {idx_path} & {npz_path} ({npz_path.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
