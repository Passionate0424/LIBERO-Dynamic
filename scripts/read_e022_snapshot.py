"""直接读取指定帧快照，导出位姿、相机图像、深度和分割。"""

import argparse
import gzip
from pathlib import Path
import pickle

import mujoco
import numpy as np
from robosuite.utils.binding_utils import MjSim, MjRenderContextOffscreen


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("snapshot", type=Path)
parser.add_argument("frame", type=int)
parser.add_argument("output", type=Path)
args = parser.parse_args()
with gzip.open(args.snapshot, "rb") as handle:
    payload = pickle.load(handle)
if payload["mujoco_version"] != mujoco.__version__:
    raise RuntimeError(f"快照使用 MuJoCo {payload['mujoco_version']}，当前为 {mujoco.__version__}")
frame = payload["snapshots"][args.frame]
with gzip.open(args.snapshot.parent.parent / payload["model_file"], "rb") as handle:
    native = mujoco.MjModel.from_binary_path("snapshot.mjb", {"snapshot.mjb": handle.read()})
for key, value in payload["model_delta"].items():
    getattr(native, key)[:] = value
sim = MjSim(native)
try:
    for key, value in frame["model"].items():
        getattr(sim.model, key)[:] = value
    mujoco.mj_setState(sim.model._model, sim.data._data, frame["integration"],
                       mujoco.mjtState.mjSTATE_INTEGRATION)
    sim.forward()
    context = MjRenderContextOffscreen(sim, device_id=-1)
    for key, value in frame["render_cache"].items():
        getattr(sim.data._data, key)[:] = value
    context.vopt.geomgroup[:] = payload["render_geomgroup"]
    context.vopt.flags[:] = payload["render_flags"]
    rgb, depth = sim.render(256, 256, camera_name="agentview", depth=True)
    segmentation = sim.render(256, 256, camera_name="agentview", segmentation=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, rgb_mp4=rgb[::-1, ::-1], depth_buffer_mp4=depth[::-1, ::-1],
                        segmentation_mp4=segmentation[::-1, ::-1], integration_qpos=sim.data.qpos,
                        integration_qvel=sim.data.qvel, observed_body_xpos=sim.data.body_xpos,
                        observed_body_xquat=sim.data.body_xquat)
    print(f"直接恢复第 {args.frame} 帧，已写出 {args.output}")
finally:
    sim.free()
