"""回读补采样本的四相位特征、F1 特征及同步 ROI 窗口。"""
import json
from pathlib import Path
import sys

sys.path.append(str(Path.home() / "project/VLA/LIBERO-Dynamic/env/lib/python3.10/site-packages"))
import h5py
import numpy as np
import torch

root = Path.home() / "project/VLA/LIBERO-Dynamic/runs/E023-forward-dynamic-collection/sync_obs"
features = root / "features_pilot_v2"
rows = [json.loads(line) for line in (root / "audit90/manifest.jsonl").read_text().splitlines()]
for row in rows:
    key, suite, t = row["item_id"], row["suite"], row["steps"]
    with h5py.File(root / "grid" / key / "final_600.hdf5") as h5, np.load(root / "grid" / key / "sync_roi.npz", allow_pickle=False) as roi:
        g, = h5["data"].values()
        expected = np.column_stack([g["obs/ee_states"][:], g["obs/gripper_states"][:]]).astype(np.float32)
        np.testing.assert_array_equal(roi["proprio"], expected)
        actions = g["actions"][:].astype(np.float32)
        actions[:, 6] = (1 - actions[:, 6]) / 2
        np.testing.assert_array_equal(roi["next_actions"], actions[1:])
        mask = roi["masks"].max(axis=1)
    indices, stats = [], {}
    for name in ("latents", "latents_phases", "flow_14"):
        data = torch.load(features / name / suite / f"{key}.pt", map_location="cpu", weights_only=True)
        assert data["num_frames"] == t
        if name == "flow_14":
            for field in ("raw_14", "exo_14"):
                values = data[field].float()
                assert values.shape == (t - 4, 2, 14, 14) and torch.isfinite(values).all()
                stats[field] = [float(values.min()), float(values.max()), float(values.mean()), float(values.std())]
            continue
        phases = data["phases"] if name == "latents_phases" else {0: data}
        for offset, phase in phases.items():
            idx = torch.arange(4 + offset, t, 4)
            assert torch.equal(idx, phase["frame_indices"])
            values = phase["latents"].float()
            assert values.shape == (len(idx), 48, 14, 28) and torch.isfinite(values).all()
            indices.extend(idx.tolist())
            stats[f"phase_{offset}"] = [float(values.min()), float(values.max()), float(values.mean()), float(values.std())]
    assert sorted(indices) == list(range(4, t))
    steps = np.arange(4, t - 16)
    slots = steps[:, None] + [4, 8, 12, 16]
    assert actions[1:][steps[:, None] + np.arange(16)].shape == (len(steps), 16, 7)
    assert mask[slots].shape == (len(steps), 4, 56, 56)
    assert mask[slots].any((2, 3)).all()
    print(json.dumps({"item_id": key, "frames": t, "windows": len(steps), "feature_stats_min_max_mean_std": stats}), flush=True)
