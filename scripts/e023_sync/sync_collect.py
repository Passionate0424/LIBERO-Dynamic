"""在官方采集的相机回调中同步记录任务区域与物理状态。"""
import importlib.util
import json
import os
from pathlib import Path
import sys

import cv2
import h5py
import numpy as np

from e023_prepare import goal_geoms

repository = Path(os.environ["LIBERO_DYNAMIC_REPO_ROOT"])
spec = importlib.util.spec_from_file_location("official_forward_generator", repository / "supplementary/data_generation/generate_dynamic_demos.py")
generator = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = generator
spec.loader.exec_module(generator)
make_env = generator.make_env
record_obs = generator.official_obs_record
groups = []
active = None


def make_capture_env(bddl, camera_size, control_freq):
    env = make_env(bddl, camera_size, control_freq)
    if camera_size != 256:
        return env
    group = {"objects": None, "records": [], "latest": None}
    groups.append(group)
    reset = env.reset

    def reset_with_capture():
        result = reset()
        group["objects"] = goal_geoms(env.sim.model, bddl)
        camera = env.env._observables["agentview_image"]
        original = camera._sensor

        def observe(cache):
            global active
            image = original(cache)
            segmentation = env.sim.render(256, 256, camera_name="agentview", segmentation=True)[::-1, ::-1]
            masks = []
            for ids in group["objects"].values():
                mask = (segmentation[..., 0] == 5) & np.isin(segmentation[..., 1], ids)
                masks.append(cv2.resize(mask.astype(np.uint8) * 255, (56, 56), interpolation=cv2.INTER_AREA))
            group["latest"] = (np.asarray(image).copy(), env.get_sim_state().copy(), np.asarray(masks))
            active = group
            return image

        observe.__modality__ = original.__modality__
        camera._sensor = observe
        return result

    env.reset = reset_with_capture
    return env


def capture_observation(obs, size=None):
    result = record_obs(obs, size)
    image, state, masks = active["latest"]
    np.testing.assert_array_equal(image, obs["agentview_image"])
    np.testing.assert_array_equal(state[1:8], result["joint_states"])
    active["records"].append((result["agentview_rgb"].copy(), state, masks))
    return result


generator.make_env = make_capture_env
generator.official_obs_record = capture_observation
exit_code = generator.main()
destination = Path(sys.argv[sys.argv.index("--output-dir") + 1])
rows = [json.loads(line) for line in (destination / "manifest.jsonl").read_text().splitlines()]
if len(rows) != 1 or not rows[0]["strict_physical_success"]:
    raise RuntimeError(f"官方严格成功条件未通过：{rows}")
with h5py.File(destination / "final_600.hdf5") as handle:
    g = handle["data"][rows[0]["packed_hdf5_demo_key"]]
    rgb = g["obs/agentview_rgb"][:]
    candidates = [group for group in groups if len(group["records"]) >= len(rgb)
                  and np.array_equal(np.asarray([r[0] for r in group["records"][:len(rgb)]]), rgb)]
    if len(candidates) != 1:
        raise RuntimeError(f"无法唯一匹配官方轨迹：{len(candidates)}")
    group = candidates[0]
    states = np.asarray([r[1] for r in group["records"][:len(rgb)]])
    masks = np.asarray([r[2] for r in group["records"][:len(rgb)]])
    np.testing.assert_array_equal(states[:, 1:8], g["obs/joint_states"][:])
    actions = g["actions"][:].astype(np.float32)
    actions[:, 6] = (1-actions[:, 6])/2
    meta = json.loads(g.attrs["metadata_json"])
    proprio = np.column_stack([g["obs/ee_states"][:], g["obs/gripper_states"][:]]).astype(np.float32)
    np.savez_compressed(destination / "sync_roi.npz", proprio=proprio, next_actions=actions[1:], masks=masks,
                        objects=list(group["objects"]), language=meta["language"],
                        demo_key=meta["static_template"]["demo_key"], sensor_states=states)
    print("同步验收", len(rgb), list(group["objects"]), masks.any((2, 3)).sum(0), flush=True)
raise SystemExit(exit_code)
