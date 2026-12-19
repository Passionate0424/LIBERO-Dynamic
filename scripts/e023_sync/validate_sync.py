"""核对同步采集的来源、数据精度和任务区域可见性。"""
import json
from pathlib import Path
import sys

import h5py
import numpy as np

root = Path.home() / "project/VLA/LIBERO-Dynamic/runs/E023-forward-dynamic-collection"
key, output = sys.argv[1], Path(sys.argv[2])
source = root / "official_manifest_grid" / key
old, = [json.loads(line) for line in (source / "manifest.jsonl").read_text().splitlines()]
new, = [json.loads(line) for line in (output / "manifest.jsonl").read_text().splitlines()]
assert old["strict_physical_success"] and new["strict_physical_success"]
assert new["controller"]["dynamic_eval_route"] == "env_wrapper"
assert old["item_id"] == new["item_id"] and old["language"] == new["language"]
assert old["static_template"]["demo_key"] == new["static_template"]["demo_key"]
assert old["static_template"]["demo_path"] == new["static_template"]["demo_path"]
assert old["dynamic_config"]["augmentation"]["dynamic_speed_mps"] == new["dynamic_config"]["augmentation"]["dynamic_speed_mps"]
assert old["dynamic_config"]["augmentation"]["phase_offset_ratio"] == new["dynamic_config"]["augmentation"]["phase_offset_ratio"]
with h5py.File(output / "final_600.hdf5") as handle, np.load(output / "sync_roi.npz", allow_pickle=False) as roi:
    group = handle["data"][new["packed_hdf5_demo_key"]]
    t = len(group["actions"])
    assert t == new["steps"] == len(group["states"]) == len(group["obs/agentview_rgb"]) == len(roi["masks"])
    expected = np.column_stack([group["obs/ee_states"][:], group["obs/gripper_states"][:]]).astype(np.float32)
    assert roi["proprio"].dtype == np.float32 and np.isfinite(expected).all()
    np.testing.assert_array_equal(roi["proprio"], expected)
    actions = group["actions"][:].astype(np.float32)
    actions[:, 6] = (1 - actions[:, 6]) / 2
    np.testing.assert_array_equal(roi["next_actions"], actions[1:])
    np.testing.assert_array_equal(roi["sensor_states"][:, 1:8], group["obs/joint_states"][:])
    assert roi["language"].item() == new["language"] and roi["demo_key"].item() == new["static_template"]["demo_key"]
    masks = roi["masks"]
    assert masks.shape[0] == t and masks.shape[1] == len(roi["objects"]) and masks.shape[2:] == (56, 56)
    print(key, "帧数", t, "物体", roi["objects"].tolist(), "可见帧", masks.any((2, 3)).sum(0).tolist(),
          "传感器到步末时间差", np.unique(np.round(group["states"][:, 0] - roi["sensor_states"][:, 0], 8)).tolist(), flush=True)
