#!/usr/bin/env python3
"""Build immutable 1,710 preview_compatible reuse manifest and 90 env_wrapper paired manifest."""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-run-dir", type=Path, default=Path.home() / "project/VLA/LIBERO-Dynamic/runs/E022-physical-gt-dataset/resume8_20261217_182911")
    parser.add_argument("--split-json", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    index_rows = json.loads((args.source_run_dir / "e022_1800_index.json").read_text(encoding="utf-8"))
    manifest_rows = [json.loads(line) for line in (args.source_run_dir / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    sp = json.loads(args.split_json.read_text(encoding="utf-8"))

    assert len(index_rows) == 1800 and len(manifest_rows) == 1800
    idx_map = {r["item_id"]: r for r in index_rows}
    man_map = {r["item_id"]: r for r in manifest_rows}
    assert set(idx_map) == set(man_map)

    split_map: dict[str, dict] = {}
    for fold in ("train", "val"):
        for r in sp[fold]:
            assert r["item"] not in split_map
            split_map[r["item"]] = {"fold": fold, "source": r["source"], "windows": int(r["windows"])}
    assert len({v["source"] for v in split_map.values() if v["fold"] == "train"} & {v["source"] for v in split_map.values() if v["fold"] == "val"}) == 0

    reuse_rows = []
    paired_rows = []
    for item_id in sorted(man_map):
        m = man_map[item_id]
        x = idx_map[item_id]
        sinfo = split_map.get(item_id)
        v_old = int(m["valid_until_frame"])
        t_len = int(m["T"])
        win_old = int(len(np.arange(4, min(t_len, v_old) - 4, 4)))
        row = {
            "item_id": item_id,
            "suite": m["suite"],
            "task_id": int(m["task_id"]),
            "episode_index": int(m["episode_index"]),
            "route": m["route"],
            "static_demo_key": x["static_demo_key"],
            "T": t_len,
            "orig_aligned_ok": bool(m["aligned_ok"]),
            "orig_replay_success": bool(m["replay_success"]),
            "orig_strict_aligned_success": bool(m["strict_aligned_success"]),
            "orig_valid_until_frame": v_old,
            "orig_f1_windows": win_old,
            "orig_split_fold": sinfo["fold"] if sinfo else "excluded",
            "orig_split_group": sinfo["source"] if sinfo else f"{m['suite']}/{m['task_id']}/{x['static_demo_key']}",
            "orig_npz_relpath": f"episodes/{m['suite']}/{item_id}.npz",
            "orig_json_relpath": f"episodes/{m['suite']}/{item_id}.json",
        }
        if sinfo is not None:
            assert m["aligned_ok"] and sinfo["windows"] == win_old, (item_id, sinfo, win_old)
        if m["route"] == "preview_compatible":
            reuse_rows.append(row)
        elif m["route"] == "env_wrapper":
            paired_rows.append(row)
        else:
            raise ValueError(f"Unexpected route {m['route']} for {item_id}")

    assert len(reuse_rows) == 1710 and len(paired_rows) == 90
    (args.out_dir / "reuse_preview_1710.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in reuse_rows) + "\n", encoding="utf-8")
    (args.out_dir / "paired_env_wrapper_90.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in paired_rows) + "\n", encoding="utf-8")

    summary = {
        "source_run_dir": str(args.source_run_dir),
        "total": len(reuse_rows) + len(paired_rows),
        "reuse_preview_1710": {
            "episodes": len(reuse_rows),
            "aligned_ok": sum(1 for r in reuse_rows if r["orig_aligned_ok"]),
            "by_suite": dict(sorted(collections.Counter(r["suite"] for r in reuse_rows).items())),
            "split_episodes": dict(sorted(collections.Counter(r["orig_split_fold"] for r in reuse_rows).items())),
            "split_windows": {f: sum(r["orig_f1_windows"] for r in reuse_rows if r["orig_split_fold"] == f) for f in ("train", "val")},
        },
        "paired_env_wrapper_90": {
            "episodes": len(paired_rows),
            "aligned_ok": sum(1 for r in paired_rows if r["orig_aligned_ok"]),
            "by_task": dict(sorted(collections.Counter(f"{r['suite']}_task{r['task_id']:02d}" for r in paired_rows).items())),
            "split_episodes": dict(sorted(collections.Counter(r["orig_split_fold"] for r in paired_rows).items())),
            "split_windows": {f: sum(r["orig_f1_windows"] for r in paired_rows if r["orig_split_fold"] == f) for f in ("train", "val")},
        },
    }
    (args.out_dir / "manifests_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
