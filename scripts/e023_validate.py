"""从 E023 已生成的文件重组训练窗口，核查输入与监督的时间边界。"""
from pathlib import Path
import json
import sys
sys.path.append(str(Path.home() / "project/VLA/LIBERO-Dynamic/env/lib/python3.10/site-packages"))
import h5py
import numpy as np
import torch

root = Path.home() / "project/VLA/LIBERO-Dynamic/runs/E023-forward-dynamic-collection"
cache = root / "slow_data"
total = 0
for raw in (cache / "pilot.jsonl").read_text().splitlines():
    record = json.loads(raw)
    key, suite, t = record["item_id"], record["suite"], record["steps"]
    with np.load(cache / f"{key}.npz", allow_pickle=False) as saved:
        mask = saved["masks"].max(axis=1)
        actions = saved["next_actions"].copy()
        state = saved["proprio"]
    with h5py.File(root / "official_manifest_grid" / key / "final_600.hdf5") as f:
        g, = f["data"].values()
        actions[:, 6] = 1 - 2 * actions[:, 6]
        np.testing.assert_allclose(actions, g["actions"][1:], atol=1e-7, rtol=0)
        np.testing.assert_allclose(state, np.column_stack([g["obs/ee_states"][:], g["obs/gripper_states"][:]]),
                                   atol=2e-7, rtol=0)
    frames = []
    for name in ("latents", "latents_phases", "flow_14"):
        data = torch.load(cache / name / suite / f"{key}.pt", map_location="cpu", weights_only=True)
        assert data["num_frames"] == t
        if name == "flow_14":
            for field in ("raw_14", "exo_14"):
                flow = data[field]
                assert flow.shape == (t - 4, 2, 14, 14) and torch.isfinite(flow).all()
            continue
        phases = data["phases"] if name == "latents_phases" else {0: data}
        for offset, phase in phases.items():
            idx = torch.arange(4 + offset, t, 4)
            assert torch.equal(idx, phase["frame_indices"])
            assert phase["latents"].shape == (len(idx), 48, 14, 28)
            assert torch.isfinite(phase["latents"]).all()
            frames.extend(idx.tolist())
    assert sorted(frames) == list(range(4, t))
    steps = np.arange(4, t - 16)
    slots = steps[:, None] + [4, 8, 12, 16]
    assert actions[steps[:, None] + np.arange(16)].shape == (len(steps), 16, 7)
    assert mask[slots].shape == (len(steps), 4, 56, 56)
    print(key, len(steps), "四槽均可见", int(mask[slots].any((2, 3)).all(1).sum()))
    total += len(steps)
print("全部通过，窗口数", total)
