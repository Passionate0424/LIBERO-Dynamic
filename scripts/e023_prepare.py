"""从官方清单选取严格成功的示范，按同帧物理状态导出任务区域。"""
from pathlib import Path
import argparse
import json
import re

import cv2
import h5py
import numpy as np

ROOT = Path.home() / "project/VLA/LIBERO-Dynamic/runs/E023-forward-dynamic-collection"
GRID = ROOT / "official_manifest_grid"
BDDL = ROOT.parents[1] / "worktrees/e022/libero/libero/bddl_files"
PILOT = [
    "libero_spatial_task00__l1__traj00__s003__p000",
    "libero_goal_task08__l3__traj00__s009__p045",
    "libero_object_task00__l1__traj00__s003__p000",
    "libero_10_task03__l1__traj00__s003__p000",
    "libero_10_task08__l1__traj03__s003__p013",
]


def manifest(pilot):
    candidates = json.loads((ROOT / "candidate_conditions_9000.json").read_text())
    seen = set()
    records = []
    counts = dict(pending=0, static_failure=0, rejected=0, accepted=0)
    for request in candidates:
        key = request["item_id"]
        if pilot and key not in PILOT:
            continue
        assert key not in seen
        seen.add(key)
        folder = GRID / key
        path = folder / "result.json"
        if not path.is_file():
            counts["static_failure" if (folder/"static_failure.json").exists() else "pending"] += 1
            continue
        result = json.loads(path.read_text())
        assert result["requested"] == request
        if not result["strict_success"]:
            counts["rejected"] += 1
            continue
        assert result["returncode"] == 0 and (folder/"final_600.hdf5").is_file()
        records.append(dict(item_id=key, suite=request["suite"], steps=result["steps"]))
        counts["accepted"] += 1
    assert sum(counts.values()) == len(seen)
    if pilot:
        assert len(records) == len(PILOT)
    print(counts, flush=True)
    return records


def goal_geoms(model, bddl):
    # 使用目标谓词，避免将仅存在于初始场景的容器混入监督。
    goal = bddl.read_text().split("(:goal", 1)[1]
    refs = set(re.findall(r"[a-zA-Z_]+_[0-9]+", goal))
    geoms = {}
    for obj in sorted(refs):
        ids = [i for i, b in enumerate(model.geom_bodyid)
               if model.body(b).name.startswith(obj + "_")]
        if not ids:
            raise ValueError(f"{bddl} 找不到目标实例 {obj}")
        geoms[obj] = ids
    if not geoms:
        raise ValueError(f"{bddl} 未解析出任务目标")
    return geoms


def export(row, out):
    import mujoco
    from robosuite.utils.binding_utils import MjSim, MjRenderContextOffscreen

    key, T = row["item_id"], row["steps"]
    with h5py.File(GRID/key/"final_600.hdf5") as f:
        g, = f["data"].values()
        assert g.attrs["item_id"] == key.split("__s0")[0]
        meta = json.loads(g.attrs["metadata_json"])
        template = meta["static_template"]
        bddl = BDDL / row["suite"] / (Path(template["demo_path"]).name.removesuffix("_demo.hdf5") + ".bddl")
        model = mujoco.MjModel.from_xml_string(g.attrs["model_file"])
        objects = goal_geoms(model, bddl)
        states, actions = g["states"][:], g["actions"][:].astype(np.float32)
        obs = g["obs"]
        q = np.column_stack([obs["ee_states"][:], obs["gripper_states"][:]]).astype(np.float32)
        assert T == len(obs["agentview_rgb"]) == len(obs["eye_in_hand_rgb"])
        assert states.shape == (T, 1+model.nq+model.nv) and q.shape == (T, 8)
        assert actions.shape == (T, 7) and np.isin(actions[:, 6], [-1, 1]).all()
        assert np.isfinite(q).all() and np.isfinite(actions).all()
        np.testing.assert_allclose(states[:,1:8], obs["joint_states"][:], atol=1e-8, rtol=0)
        # 第 t 帧已经执行原动作 t，预测目标从原动作 t+1 开始。
        actions[:, 6] = (1-actions[:, 6])/2
        masks = np.empty((T, len(objects), 56, 56), np.uint8)
        checks = []
        sim = MjSim(model)
        ctx = MjRenderContextOffscreen(sim, device_id=-1)
        ctx.vopt.geomgroup[:2] = [0, 1]
        for t, state in enumerate(states):
            sim.set_state_from_flattened(state)
            sim.forward()
            seg = sim.render(256, 256, camera_name="agentview", segmentation=True)[::-1, ::-1]
            for j, ids in enumerate(objects.values()):
                mask = (seg[..., 0] == 5) & np.isin(seg[..., 1], ids)
                masks[t,j] = cv2.resize(mask.astype(np.uint8)*255, (56,56), interpolation=cv2.INTER_AREA)
            if t in (0, T//2, T-1):
                rgb = sim.render(256, 256, camera_name="agentview")[::-1, ::-1]
                checks.append(float(cv2.absdiff(rgb, obs["agentview_rgb"][t]).mean()))
        del ctx
        sim.free()
    target = out / f"{key}.npz"
    part = target.with_suffix(".part.npz")
    np.savez_compressed(part, proprio=q, next_actions=actions[1:], masks=masks,
                        objects=list(objects), language=meta["language"], demo_key=template["demo_key"],
                        rgb_mae=checks)
    with np.load(part, allow_pickle=False) as saved:
        assert np.array_equal(saved["masks"], masks)
        assert np.array_equal(saved["next_actions"], actions[1:])
        assert np.array_equal(saved["proprio"], q)
    part.replace(target)
    print(key, T, list(objects), "可见帧", masks.any((2,3)).sum(0), "RGB MAE", checks, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("job", choices=["inventory", "pilot", "matched"])
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    out = ROOT / "slow_data"
    out.mkdir(exist_ok=True)
    if args.job == "matched":
        assert 0 <= args.shard < args.shards
        rows = list(map(json.loads, (out / "official_train_matched.jsonl").read_text().splitlines()))
        assert len({r["item_id"] for r in rows}) == len(rows)
        rows = rows[args.shard::args.shards]
    else:
        rows = manifest(args.job == "pilot")
        path = out / (args.job + ".jsonl")
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    if args.job != "inventory":
        import fcntl
        import subprocess
        with open("/tmp/ictgpu_gpu0_vram_admission.lock", "a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            free = int(subprocess.check_output(["nvidia-smi","-i","0","--query-gpu=memory.free","--format=csv,noheader,nounits"],text=True))
            if free < 2048:
                raise RuntimeError("可用显存不足")
            pending = [r for r in rows if not (out / (r["item_id"] + ".npz")).exists()]
            for index, sample in enumerate(pending):
                export(sample, out)
                if index == 0:
                    fcntl.flock(lock, fcntl.LOCK_UN)
            print("完成", len(pending), "复用", len(rows)-len(pending))
