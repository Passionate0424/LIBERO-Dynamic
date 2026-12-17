"""逐帧保存 MuJoCo 快照，随机访问恢复并验证渲染与后续物理步骤。"""

import argparse
import copy
import fcntl
import gzip
import json
import os
from pathlib import Path
import pickle
import random
import shutil
import traceback
import xml.etree.ElementTree as ET
from time import perf_counter

import mujoco
import numpy as np
from robosuite.utils.binding_utils import MjSim, MjRenderContextOffscreen

import export_e022_1800_gt as original
from realtime_eval.runtime import _DYNAMIC_ATTR_SNAPSHOT_KEYS


MODEL_FIELDS = ("body_pos", "body_quat", "geom_pos", "geom_quat", "geom_rgba", "geom_friction",
                "geom_contype", "geom_conaffinity", "site_pos", "site_quat", "cam_pos", "cam_quat", "eq_active")
RENDER_FIELDS = ("xpos", "xquat", "xmat", "xipos", "ximat", "xanchor", "xaxis", "geom_xpos", "geom_xmat",
                 "site_xpos", "site_xmat", "cam_xpos", "cam_xmat", "light_xpos", "light_xdir")


def simple(value):
    if value is None or isinstance(value, (str, int, float, bool, np.generic)):
        return True
    if isinstance(value, np.ndarray):
        return value.dtype != object
    if isinstance(value, (list, tuple)):
        return all(simple(v) for v in value)
    if isinstance(value, dict):
        return all(simple(k) and simple(v) for k, v in value.items())
    return False


def plain_attrs(obj):
    return {key: copy.deepcopy(value) for key, value in vars(obj).items() if simple(value)}


def integration(sim):
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    result = np.empty(mujoco.mj_stateSize(sim.model._model, spec), dtype=np.float64)
    mujoco.mj_getState(sim.model._model, sim.data._data, result, spec)
    return result


def contact_records(sim):
    records = []
    for index, contact in enumerate(sim.data.contact[:sim.data.ncon]):
        force = np.empty(6, dtype=np.float64)
        mujoco.mj_contactForce(sim.model._model, sim.data._data, index, force)
        records.append({"geom1": int(contact.geom1), "geom2": int(contact.geom2),
                        "dist": float(contact.dist), "pos": contact.pos.copy(), "frame": contact.frame.copy(),
                        "friction": contact.friction.copy(), "dim": int(contact.dim),
                        "efc_address": int(contact.efc_address), "force_contact_frame": force})
    return records


def capture(env, states, elapsed):
    robot = env.env.robots[0]
    attrs = {key: copy.deepcopy(getattr(env, key)) for key in _DYNAMIC_ATTR_SNAPSHOT_KEYS if hasattr(env, key)}
    return {"integration": integration(env.sim),
            "render_cache": {key: np.asarray(getattr(env.sim.data._data, key)).copy() for key in RENDER_FIELDS},
            "qpos": np.asarray(env.sim.data.qpos).copy(),
            "body_xpos": np.asarray(env.sim.data.body_xpos).copy(),
            "contacts": contact_records(env.sim),
            "efc_force": np.asarray(env.sim.data.efc_force).copy(),
            "model": {key: np.asarray(getattr(env.sim.model, key)).copy() for key in MODEL_FIELDS},
            "preview_states": copy.deepcopy(states), "preview_elapsed": elapsed,
            "dynamic_attrs": attrs, "env_attrs": {key: copy.deepcopy(getattr(env.env, key))
                for key in ("timestep", "cur_time", "done") if hasattr(env.env, key)},
            "controller": plain_attrs(robot.controller), "gripper": plain_attrs(robot.gripper),
            "robot_history": {key: plain_attrs(value) for key, value in vars(robot).items()
                              if key.startswith("recent_") and hasattr(value, "__dict__")},
            "obs_cache": {key: copy.deepcopy(value) for key, value in env.env._obs_cache.items()
                          if not (isinstance(value, np.ndarray) and value.ndim >= 3)},
            "observables": {name: {key: copy.deepcopy(getattr(observable, key)) for key in
                            ("_time_since_last_sample", "_current_delay", "_current_observed_value", "_sampled")}
                            for name, observable in env.env._observables.items()
                            if not isinstance(observable._current_observed_value, np.ndarray)
                            or observable._current_observed_value.ndim < 3},
            "dynamic_controller": plain_attrs(env.dynamic_controller) if getattr(env, "dynamic_controller", None) is not None else None,
            "interpolators": {key: plain_attrs(value) for key, value in vars(robot.controller).items()
                              if key.startswith("interpolator") and value is not None},
            "numpy_rng": np.random.get_state(), "python_rng": random.getstate()}


def restore_physics(sim, snapshot):
    for key, value in snapshot["model"].items():
        getattr(sim.model, key)[:] = value
    mujoco.mj_setState(sim.model._model, sim.data._data, snapshot["integration"],
                       mujoco.mjtState.mjSTATE_INTEGRATION)
    sim.forward()
    for key, value in snapshot["render_cache"].items():
        getattr(sim.data._data, key)[:] = value


def restore_environment(env, snapshot):
    restore_physics(env.sim, snapshot)
    for key, value in snapshot["dynamic_attrs"].items():
        setattr(env, key, copy.deepcopy(value))
    for key, value in snapshot["env_attrs"].items():
        setattr(env.env, key, copy.deepcopy(value))
    robot = env.env.robots[0]
    env.env._update_observables(force=True)
    env.env._obs_cache = copy.deepcopy(snapshot["obs_cache"])
    for name, attrs in snapshot["observables"].items():
        for key, value in attrs.items():
            setattr(env.env._observables[name], key, copy.deepcopy(value))
    for name, attrs in snapshot["robot_history"].items():
        for key, value in attrs.items():
            setattr(getattr(robot, name), key, copy.deepcopy(value))
    if snapshot["dynamic_controller"] is not None:
        for key, value in snapshot["dynamic_controller"].items():
            setattr(env.dynamic_controller, key, copy.deepcopy(value))
    for obj, name in ((robot.controller, "controller"), (robot.gripper, "gripper")):
        for key, value in snapshot[name].items():
            setattr(obj, key, copy.deepcopy(value))
    for name, attrs in snapshot["interpolators"].items():
        for key, value in attrs.items():
            setattr(getattr(robot.controller, name), key, copy.deepcopy(value))
    np.random.set_state(snapshot["numpy_rng"])
    random.setstate(snapshot["python_rng"])


def render_checks(sim):
    rgb, depth = sim.render(256, 256, camera_name="agentview", depth=True)
    return {"rgb": rgb, "depth": depth,
            "seg": sim.render(256, 256, camera_name="agentview", segmentation=True)}


def _bundle_assets(xml, output):
    tree = ET.fromstring(xml)
    compiler = tree.find("compiler")
    for node in tree.iter():
        filename = node.get("file")
        if filename is None:
            continue
        source = Path(filename)
        if not source.is_absolute():
            directory = compiler.get("meshdir" if node.tag == "mesh" else "texturedir", "") if compiler is not None else ""
            source = Path(directory) / source
        source = source.resolve(strict=True)
        destination = output / "assets" / source.relative_to(source.anchor)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists() or destination.stat().st_size != source.stat().st_size:
            temporary = destination.with_name(destination.name + ".part")
            shutil.copy2(source, temporary)
            os.replace(temporary, destination)
        node.set("file", str(destination))
    return ET.tostring(tree, encoding="unicode")


def bundle_assets(xml, output):
    with (output / "shared_assets.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _bundle_assets(xml, output)


def _save_model(sim, root, rec):
    directory = root / "models"
    directory.mkdir(exist_ok=True)
    current = sim.model._model
    arrays = {name: getattr(current, name) for name in dir(current)
              if isinstance(getattr(current, name), np.ndarray)}
    stem = f"{rec['suite']}_task{rec['task_id']}_{rec['dynamic_eval_route']}"
    variant = 0
    while True:
        path = directory / f"{stem}_{variant}.mjb.gz"
        if not path.exists():
            binary = np.empty(mujoco.mj_sizeModel(current), dtype=np.uint8)
            mujoco.mj_saveModel(current, None, binary)
            temporary = path.with_suffix(".part")
            with gzip.open(temporary, "wb", compresslevel=3) as handle:
                handle.write(binary.tobytes())
            os.replace(temporary, path)
            return str(path.relative_to(root)), {}
        with gzip.open(path, "rb") as handle:
            native = mujoco.MjModel.from_binary_path("snapshot.mjb", {"snapshot.mjb": handle.read()})
        same_structure = native.names == current.names and all(getattr(native, name).shape == value.shape
                                                               for name, value in arrays.items())
        if same_structure:
            delta = {name: value.copy() for name, value in arrays.items()
                     if not np.array_equal(value, getattr(native, name))}
            return str(path.relative_to(root)), delta
        variant += 1


def save_model(sim, root, rec):
    with (root / "shared_models.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _save_model(sim, root, rec)


def load_model(payload, root):
    with gzip.open(root / payload["model_file"], "rb") as handle:
        native = mujoco.MjModel.from_binary_path("snapshot.mjb", {"snapshot.mjb": handle.read()})
    for key, value in payload["model_delta"].items():
        getattr(native, key)[:] = value
    return native


def export_episode(rec, gt_states, actions, init_state, template, cfg_dir, worker_cfg_dir,
                   dataset_root, out_ep_dir, overwrite):
    directory = out_ep_dir / rec["suite"]
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{rec['item_id']}.pkl.gz"
    marker = path.with_suffix(".json")
    if marker.exists() and path.exists():
        return json.loads(marker.read_text())
    started = perf_counter()
    item = copy.deepcopy(template)
    preview = rec["dynamic_eval_route"] == "preview_compatible"
    level = f"l{int(rec['level'])}"
    if preview:
        item["task_cfg"] = original.set_dynamic_speed_mps(item.get("task_cfg", {}), float(rec["speed_mps"]))
        os.environ["LIBERO_DYNAMIC_CONFIG"] = str(original.NO_DYNAMIC_CONFIG)
    else:
        folder = worker_cfg_dir / f"snapshot_{level}_{rec['speed_mps']}"
        folder.mkdir(exist_ok=True)
        config = original.write_effective_config_files(cfg_dir, folder, [level], original.make_dummy_args(float(rec["speed_mps"])))
        original.normalize_stable_platform_contact_in_config_files(config)
        os.environ["LIBERO_DYNAMIC_CONFIG"] = str(config[level])
    os.environ["LIBERO_DYNAMIC_TRAJ_INDEX"] = str(item["traj_index"])
    os.environ["LIBERO_DYNAMIC_VARIANT_ID"] = str(item["variant_id"])
    os.environ["LIBERO_DYNAMIC_AUTO_FINALIZE"] = "false"
    _, _, bddl = original.task_bddl(rec["suite"], int(rec["task_id"]))
    env = original.OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=256, camera_widths=256, control_freq=20)
    try:
        np.random.seed(0)
        random.seed(0)
        env.seed(0)
        env.reset()
        states, elapsed, dt = [], 0.0, 0.05
        if preview:
            _, states, _ = original.setup_preview_compatible_dynamic(env, item, original.make_dummy_args(None), init_state)
            for _ in range(int(rec["phase_prime_steps"] or 0)):
                original.preview_step_with_physical_dynamic(env, np.zeros(7, np.float32), states, elapsed, dt)
                elapsed += dt
                original.update_preview_state_offsets(states, elapsed)
                env.dynamic_multi_target_states = states
            if int(rec["phase_prime_steps"] or 0):
                original.reanchor_preview_targets_to_current_phase(env, states)
        else:
            env.set_init_state(init_state)
        xml = bundle_assets(env.sim.model.get_xml(), out_ep_dir)
        snapshots, eef = [], []
        checks = {}
        indices = sorted(set((0, len(actions) // 2, len(actions) - 1)))
        for t, action in enumerate(actions):
            act = action.copy()
            act[-1] = 1 - 2 * act[-1]
            if preview:
                obs, _, _, _ = original.preview_step_with_physical_dynamic(env, act, states, elapsed, dt)
                elapsed += dt
                original.update_preview_state_offsets(states, elapsed)
                env.dynamic_multi_target_states = states
            else:
                obs, _, _, _ = env.step(act)
            snapshots.append(capture(env, states, elapsed))
            eef.append(np.asarray(obs["robot0_eef_pos"]).copy())
            if t in indices:
                checks[t] = render_checks(env.sim)
        payload = {"record": rec, "model_xml": xml, "snapshots": snapshots, "actions_train": actions,
                   "render_geomgroup": env.sim._render_context_offscreen.vopt.geomgroup.copy(),
                   "render_flags": env.sim._render_context_offscreen.vopt.flags.copy(),
                   "frame_boundary": "after_action", "mujoco_version": mujoco.__version__,
                   "render_boundary": "original_mj_step_derived_cache_before_final_integration",
                   "integration_spec": int(mujoco.mjtState.mjSTATE_INTEGRATION),
                   "bddl": Path(bddl).read_text(), "item": item, "eef_pos": np.stack(eef)}
        replay_success = bool(env.check_success())
        payload["model_file"], payload["model_delta"] = save_model(env.sim, out_ep_dir, rec)
        temporary = path.with_suffix(".part")
        with gzip.open(temporary, "wb", compresslevel=3) as handle:
            pickle.dump(payload, handle, protocol=5)
        with gzip.open(temporary, "rb") as handle:
            loaded = pickle.load(handle)
        native = load_model(loaded, out_ep_dir)
        verifier = MjSim(native)
        context = MjRenderContextOffscreen(verifier, device_id=-1)
        context.vopt.geomgroup[:] = loaded["render_geomgroup"]
        context.vopt.flags[:] = loaded["render_flags"]
        verified = []
        for t in indices:
            restore_physics(verifier, loaded["snapshots"][t])
            rendered = render_checks(verifier)
            np.testing.assert_allclose(verifier.data.body_xpos, snapshots[t]["body_xpos"], atol=1e-10, rtol=0)
            for name in checks[t]:
                np.testing.assert_array_equal(rendered[name], checks[t][name])
            verified.append(t)
        verifier.free()
        # 中间帧直接恢复后执行一个相同动作，检查外层控制状态。
        t = len(actions) // 2
        if t + 1 < len(actions):
            snap = loaded["snapshots"][t]
            restore_environment(env, snap)
            restored_states, restored_elapsed = copy.deepcopy(snap["preview_states"]), snap["preview_elapsed"]
            env.dynamic_multi_target_states = restored_states
            act = actions[t + 1].copy()
            act[-1] = 1 - 2 * act[-1]
            if preview:
                original.preview_step_with_physical_dynamic(env, act, restored_states, restored_elapsed, dt)
            else:
                env.step(act)
            np.testing.assert_allclose(env.sim.data.qpos, loaded["snapshots"][t + 1]["qpos"], atol=1e-9, rtol=0)
        os.replace(temporary, path)
        error = np.abs(np.stack(eef) - gt_states[:, :3]).max(axis=1)
        bad = np.flatnonzero(error >= 0.015)
        valid_until = int(bad[0]) if len(bad) else len(actions)
        meta = {"item_id": rec["item_id"], "suite": rec["suite"], "frames": len(actions),
                "bytes": path.stat().st_size, "seconds": perf_counter() - started, "verified_frames": verified,
                "max_eef_original_m": float(error.max()), "passed": True,
                "f0_pos_max_m": float(error[0]), "all_pos_mean_m": float(error.mean()),
                "valid_until_frame": valid_until,
                "aligned_ok": bool(error[0] < .005 and error.mean() < .01 and valid_until >= int(.8 * len(actions))),
                "replay_success": replay_success}
        tmp_marker = marker.with_suffix(".part")
        tmp_marker.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        os.replace(tmp_marker, marker)
        print(json.dumps(meta), flush=True)
        return meta
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output-name", default="snapshots")
    parser.add_argument("--worker-index", type=int, default=0)
    parser.add_argument("--worker-count", type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.worker_index < args.worker_count:
        parser.error("worker-index 必须位于 worker-count 范围内")
    root = Path.home() / "project/VLA/LIBERO-Dynamic/runs/E022-physical-gt-dataset"
    output = root / args.output_name
    output.mkdir(exist_ok=True)
    records = json.loads((root / "e022_1800_index.json").read_text())
    if args.limit:
        records = records[:args.limit]
    records = records[args.worker_index::args.worker_count]
    def guarded_export(*inputs):
        try:
            return export_episode(*inputs)
        except Exception as error:
            if args.limit:
                raise
            rec = inputs[0]
            failure = {"item_id": rec["item_id"], "suite": rec["suite"], "passed": False,
                       "error": repr(error), "traceback": traceback.format_exc(),
                       "aligned_ok": False, "f0_pos_max_m": 0.0, "all_pos_mean_m": 0.0,
                       "replay_success": False}
            with (output / f"failures_worker{args.worker_index:02d}.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(failure) + "\n")
            print(json.dumps(failure), flush=True)
            return failure

    original.process_one_episode = guarded_export
    data = root.parent / "E006-asymmetric-dual-loop/data/fastwam_gripperfixed"
    result = original.worker_entry((args.worker_index, records, root / "e022_1800_inputs.npz", data / "static_init_states_69.npz",
                                    data, output, False))
    summary = "summary.json" if args.worker_count == 1 else f"summary_worker{args.worker_index:02d}.json"
    (output / summary).write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
