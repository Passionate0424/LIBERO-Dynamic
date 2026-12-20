#!/usr/bin/env python3
"""Synchronized MuJoCo GT exporter for E022 S1 (review fixes for ctx_4efbb0693a86).

Fixes relative to initial pilot:
1. Seeds Python random and NumPy RNG BEFORE OffScreenRenderEnv(...) construction so
   env_wrapper.py:204 _initialize_dynamic_fixture_body_state() caches a deterministic
   canonical_pos (eliminating cross-process cabinet/stove drift).
2. Resolves tracked objects AFTER setup_preview_compatible_dynamic / set_init_state.
3. Captures BOTH t_sensor (inside agentview_image._sensor callback) AND t_end (after
   step() returns) labels in the same physics run. Writes primary synchronized labels
   to <out-dir>/episodes/ (schema-compatible with e022_train_f1_gt.py) and step-end
   reference labels to <out-dir>/episodes_step_end_ref/ for unconfounded pairing.
4. Enforces hard assertions on callback count (==1), monotonic sensor/end time and
   50ms control interval, zero state perturbation across sim.render (time/qpos/qvel/
   body_xpos), obs-vs-sensor alignment (image exact, eef/joint/grip <=1e-6), dt=4
   valid window bounds, unit-norm finite quaternions, and finite causal velocities.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import time
from typing import Any

import cv2
import numpy as np
from libero.libero import benchmark
from libero.libero.envs import OffScreenRenderEnv
from robosuite.utils import camera_utils as CU
from robosuite.utils import transform_utils as T

from eval_dynamic_dummy_policy import build_items, task_bddl, write_effective_config_files
from eval_dynamic_libero_style import (
    preview_step_with_physical_dynamic,
    setup_preview_compatible_dynamic,
    update_preview_state_offsets,
)
from generate_dynamic_demos import (
    NO_DYNAMIC_CONFIG,
    ensure_no_dynamic_config,
    normalize_stable_platform_contact_in_config_files,
    reanchor_preview_targets_to_current_phase,
    set_dynamic_speed_mps,
)
from export_e022_1800_gt import (
    GRID_56_IDX,
    compute_robot_ego_flow_56,
    compute_stage_labels,
    get_mp4_camera_matrices,
    make_dummy_args,
    project_world_to_mp4,
    read_3_mp4_frames,
    resolve_tracked_objects,
)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else "MISSING"


def extract_contacts(
    contacts: list[tuple[int, int]],
    M: int,
    gripper_gids: set[int],
    left_finger_gids: set[int],
    right_finger_gids: set[int],
    gid_to_obj_idxs: dict[int, list[int]],
) -> tuple[np.ndarray, np.ndarray]:
    gcon = np.zeros((M,), dtype=bool)
    left_hit = np.zeros((M,), dtype=bool)
    right_hit = np.zeros((M,), dtype=bool)
    for g1, g2 in contacts:
        if g1 in gripper_gids and g2 in gid_to_obj_idxs:
            for mi in gid_to_obj_idxs[g2]:
                gcon[mi] = True
                if g1 in left_finger_gids:
                    left_hit[mi] = True
                if g1 in right_finger_gids:
                    right_hit[mi] = True
        elif g2 in gripper_gids and g1 in gid_to_obj_idxs:
            for mi in gid_to_obj_idxs[g1]:
                gcon[mi] = True
                if g2 in left_finger_gids:
                    left_hit[mi] = True
                if g2 in right_finger_gids:
                    right_hit[mi] = True
    return gcon, left_hit & right_hit


def extract_robot_grid(
    m_rob: np.ndarray,
    g_map: np.ndarray,
    real_d_mp4: np.ndarray,
    geom_to_body: np.ndarray,
    rays_56: np.ndarray,
    c2w: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    bid = np.full((56, 56), -1, dtype=np.int16)
    pw = np.zeros((56, 56, 3), dtype=np.float32)
    m_rob_56 = m_rob[np.ix_(GRID_56_IDX, GRID_56_IDX)]
    if np.any(m_rob_56):
        g_56 = g_map[np.ix_(GRID_56_IDX, GRID_56_IDX)][m_rob_56]
        bid[m_rob_56] = geom_to_body[g_56].astype(np.int16)
        d_56 = real_d_mp4[np.ix_(GRID_56_IDX, GRID_56_IDX)][m_rob_56]
        p_cam = rays_56[m_rob_56] * d_56[:, None]
        pw[m_rob_56] = (p_cam @ c2w[:3, :3].T + c2w[:3, 3]).astype(np.float32)
    return bid, pw


def check_quat_and_vel(
    label: str,
    item_id: str,
    obj_quat: np.ndarray,
    obj_pos: np.ndarray,
    obj_vel: np.ndarray,
    obj_vel_valid: np.ndarray,
    v_end: int,
) -> float:
    if obj_pos.shape[1] == 0:
        return 0.0
    if not np.isfinite(obj_quat).all():
        raise RuntimeError(f"{item_id} [{label}]: non-finite obj_quat_wxyz")
    q_err = float(np.abs(np.linalg.norm(obj_quat, axis=-1) - 1.0).max())
    if q_err > 1e-4:
        raise RuntimeError(f"{item_id} [{label}]: non-unit quaternion max err={q_err:.3e}")
    if not np.isfinite(obj_vel).all():
        raise RuntimeError(f"{item_id} [{label}]: non-finite obj_vel_3d")
    if obj_vel_valid[0] or obj_vel_valid[v_end:].any():
        raise RuntimeError(f"{item_id} [{label}]: obj_vel_valid outside [1, {v_end})")
    if v_end > 1:
        if not obj_vel_valid[1:v_end].all():
            raise RuntimeError(f"{item_id} [{label}]: obj_vel_valid missing inside [1, {v_end})")
        expected = (obj_pos[1:v_end] - obj_pos[0 : v_end - 1]) * 20.0
        np.testing.assert_allclose(obj_vel[1:v_end], expected, rtol=0.0, atol=1e-5)
    return q_err


def check_dt4_flow(label: str, item_id: str, flow: np.ndarray, valid: np.ndarray, T_len: int, valid_until: int) -> None:
    if not np.isfinite(flow.astype(np.float32)).all():
        raise RuntimeError(f"{item_id} [{label}]: non-finite ego_flow_dt4_56")
    max_t = max(0, min(T_len - 4, valid_until - 4))
    if valid[max_t:].any():
        raise RuntimeError(f"{item_id} [{label}]: dt=4 valid pixels exist at t >= {max_t}")
    if int(valid.sum()) == 0:
        raise RuntimeError(f"{item_id} [{label}]: zero valid dt=4 flow pixels")


def fill_flicker(grasped: np.ndarray, M: int, T_len: int) -> None:
    for m_idx in range(M):
        for t in range(1, T_len - 1):
            if (not grasped[t, m_idx]) and grasped[t - 1, m_idx] and grasped[t + 1, m_idx]:
                grasped[t, m_idx] = True


def process_one_episode_sync(
    rec: dict[str, Any],
    gt_states: np.ndarray,
    gt_actions: np.ndarray,
    init_st: np.ndarray,
    item_template: dict[str, Any],
    cfg_dir: Path,
    worker_cfg_dir: Path,
    dataset_root: Path,
    out_ep_dir: Path,
    out_ref_dir: Path,
    overwrite: bool,
    seed: int = 0,
) -> dict[str, Any]:
    suite = rec["suite"]
    item_id = rec["item_id"]
    npz_out = out_ep_dir / suite / f"{item_id}.npz"
    ref_out = out_ref_dir / suite / f"{item_id}.npz"
    json_out = out_ep_dir / suite / f"{item_id}.json"
    if (not overwrite) and npz_out.is_file() and ref_out.is_file() and json_out.is_file():
        return json.loads(json_out.read_text(encoding="utf-8"))
    if json_out.is_file():
        json_out.unlink()

    npz_out.parent.mkdir(parents=True, exist_ok=True)
    ref_out.parent.mkdir(parents=True, exist_ok=True)
    task_id = int(rec["task_id"])
    lvl = f"l{int(rec['level'])}"
    spd = float(rec["speed_mps"])
    route = str(rec["dynamic_eval_route"])
    use_prev = route == "preview_compatible"
    prime_steps = int(rec["phase_prime_steps"] or 0)
    T_len = len(gt_actions)

    item = dict(item_template)
    if use_prev:
        item["task_cfg"] = set_dynamic_speed_mps(item.get("task_cfg", {}) or {}, spd)
        cfg_path = Path(NO_DYNAMIC_CONFIG)
        os.environ["LIBERO_DYNAMIC_CONFIG"] = str(NO_DYNAMIC_CONFIG)
    else:
        spd_dir = worker_cfg_dir / f"spd_{spd:.4f}_{lvl}"
        spd_dir.mkdir(parents=True, exist_ok=True)
        cfg_map = write_effective_config_files(cfg_dir, spd_dir, [lvl], make_dummy_args(speed_mps=spd))
        normalize_stable_platform_contact_in_config_files(cfg_map)
        cfg_path = Path(cfg_map[lvl])
        os.environ["LIBERO_DYNAMIC_CONFIG"] = str(cfg_path)

    os.environ["LIBERO_DYNAMIC_TRAJ_INDEX"] = str(item["traj_index"])
    os.environ["LIBERO_DYNAMIC_VARIANT_ID"] = str(item["variant_id"])
    os.environ["LIBERO_DYNAMIC_AUTO_FINALIZE"] = "false"
    yaml_sha = sha256_file(cfg_path)

    _s, _t, bddl = task_bddl(suite, task_id)
    check_idx = [0, T_len // 2, T_len - 1]
    mp4_frames = read_3_mp4_frames(dataset_root / rec["video_relpath"], check_idx)

    # Fix: seed Python random + NumPy RNG BEFORE OffScreenRenderEnv.__init__
    # so env_wrapper.py:204 caches a deterministic canonical_pos.
    random.seed(seed)
    np.random.seed(seed)
    env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=256, camera_widths=256, control_freq=20)
    try:
        random.seed(seed)
        np.random.seed(seed)
        env.seed(seed)
        env.reset()

        fix_state = getattr(env, "dynamic_fixture_body_state", None)
        fix_info: dict[str, Any] = {}
        if fix_state is not None:
            fbid = int(fix_state["body_id"])
            fix_info = {
                "body_name": str(fix_state["body_name"]),
                "canonical_pos": np.asarray(fix_state["canonical_pos"], dtype=np.float64).tolist(),
                "after_reset_pos": np.asarray(env.sim.data.body_xpos[fbid], dtype=np.float64).tolist(),
            }

        preview_states, preview_elapsed, preview_dt = [], 0.0, 1.0 / 20.0
        if use_prev:
            obs, preview_states, _ = setup_preview_compatible_dynamic(env, item, make_dummy_args(None), init_st)
            if prime_steps > 0:
                zact = np.zeros(7, dtype=np.float32)
                for _ in range(prime_steps):
                    obs, _, _, _ = preview_step_with_physical_dynamic(env, zact, preview_states, preview_elapsed, preview_dt)
                    preview_elapsed += preview_dt
                    update_preview_state_offsets(preview_states, preview_elapsed)
                    env.dynamic_multi_target_states = preview_states
                reanchor_preview_targets_to_current_phase(env, preview_states)
                obs = env.env._get_observations()
        else:
            obs = env.set_init_state(init_st)

        # Refresh sim/model and resolve tracked objects AFTER dynamic setup
        sim = env.sim
        model = sim.model
        if fix_state is not None:
            fbid = int(fix_state["body_id"])
            after_init = np.asarray(sim.data.body_xpos[fbid], dtype=np.float64)
            fix_info["after_init_pos"] = after_init.tolist()
            fix_info["canon_vs_reset_max_m"] = float(np.abs(np.asarray(fix_info["canonical_pos"]) - np.asarray(fix_info["after_reset_pos"])).max())
            fix_info["after_init_vs_reset_max_m"] = float(np.abs(after_init - np.asarray(fix_info["after_reset_pos"])).max())

        k_mp4, w2c, c2w = get_mp4_camera_matrices(sim, 256, 256)
        k_mp4_inv = np.linalg.inv(k_mp4)
        uu_56, vv_56 = np.meshgrid(GRID_56_IDX.astype(np.float64), GRID_56_IDX.astype(np.float64))
        rays_56 = np.stack([uu_56, vv_56, np.ones_like(uu_56)], axis=-1) @ k_mp4_inv.T

        robot_gids = {i for i in range(model.ngeom) if (model.geom_id2name(i) or "").startswith(("robot0_", "gripper0_"))}
        gripper_gids = {i for i in range(model.ngeom) if (model.geom_id2name(i) or "").startswith("gripper0_")}
        left_finger_gids = {g for g in gripper_gids if any(k in (model.geom_id2name(g) or "").lower() for k in ("finger1", "left"))}
        right_finger_gids = {g for g in gripper_gids if any(k in (model.geom_id2name(g) or "").lower() for k in ("finger2", "right"))}
        geom_to_body = np.asarray(model.geom_bodyid, dtype=np.int32)
        robot_gid_arr = np.asarray(sorted(robot_gids), dtype=np.int32)

        tracked = resolve_tracked_objects(model, item, bddl, rec["language"])
        M = len(tracked)
        obj_bids = np.asarray([o["body_id"] for o in tracked], dtype=np.int32)
        obj_roles = np.asarray([o["role"] for o in tracked], dtype=np.uint8)
        obj_is_dyn = np.asarray([o["is_dynamic"] for o in tracked], dtype=bool)
        obj_gid_arrs = [np.asarray(o["geom_ids"], dtype=np.int32) for o in tracked]
        gid_to_obj_idxs: dict[int, list[int]] = {}
        for m_idx, o in enumerate(tracked):
            for g in o["geom_ids"]:
                gid_to_obj_idxs.setdefault(g, []).append(m_idx)

        robot_obj = env.env.robots[0]
        camera_obs = env.env._observables["agentview_image"]
        orig_sensor = camera_obs._sensor
        capture_box: dict[str, Any] = {"snap": None, "calls": 0}
        step_armed = {"enabled": False}

        def sync_sensor(cache: Any) -> Any:
            image = orig_sensor(cache)
            if not step_armed["enabled"]:
                return image
            t_b = float(sim.data.time)
            qpos_b = sim.data.qpos.copy()
            qvel_b = sim.data.qvel.copy()
            bxpos_b = sim.data.body_xpos.copy()
            seg_mp4 = sim.render(256, 256, camera_name="agentview", segmentation=True)[::-1, ::-1].copy()
            _rgb_d, depth_raw = sim.render(256, 256, camera_name="agentview", depth=True)
            real_d_mp4 = CU.get_real_depth_map(sim, depth_raw)[::-1, ::-1].copy()
            if float(sim.data.time) != t_b:
                raise RuntimeError(f"{item_id}: sim.render mutated sim.data.time")
            np.testing.assert_array_equal(sim.data.qpos, qpos_b)
            np.testing.assert_array_equal(sim.data.qvel, qvel_b)
            np.testing.assert_array_equal(sim.data.body_xpos, bxpos_b)
            contacts = [(int(sim.data.contact[i].geom1), int(sim.data.contact[i].geom2)) for i in range(int(sim.data.ncon))]
            capture_box["snap"] = {
                "image": np.asarray(image).copy(),
                "sim_time": t_b,
                "seg_mp4": seg_mp4,
                "real_d_mp4": real_d_mp4,
                "body_xpos": bxpos_b,
                "body_xmat": sim.data.body_xmat.reshape(model.nbody, 3, 3).copy(),
                "body_xquat": sim.data.body_xquat.copy(),
                "contacts": contacts,
                "sim_eef_pos": np.asarray(sim.data.site_xpos[robot_obj.eef_site_id], dtype=np.float64).copy(),
                "sim_joint_pos": np.asarray(sim.data.qpos[robot_obj._ref_joint_pos_indexes], dtype=np.float64).copy(),
                "sim_grip_qpos": np.asarray(sim.data.qpos[robot_obj._ref_gripper_joint_pos_indexes], dtype=np.float64).copy(),
            }
            capture_box["calls"] += 1
            return image

        sync_sensor.__modality__ = orig_sensor.__modality__
        camera_obs._sensor = sync_sensor

        # Primary (synchronized t_sensor) buffers
        robot_mask_56 = np.zeros((T_len, 56, 56), dtype=np.uint8)
        target_mask_56 = np.zeros((T_len, 56, 56), dtype=np.uint8)
        receptacle_mask_56 = np.zeros((T_len, 56, 56), dtype=np.uint8)
        moving_mask_56 = np.zeros((T_len, 56, 56), dtype=np.uint8)
        obj_masks_56 = np.zeros((T_len, M, 56, 56), dtype=np.uint8)
        masks_256_pb = np.zeros((T_len, 4, 8192), dtype=np.uint8)
        robot_bid_grid = np.full((T_len, 56, 56), -1, dtype=np.int16)
        robot_pw_grid = np.zeros((T_len, 56, 56, 3), dtype=np.float32)
        body_xpos_seq = np.zeros((T_len, model.nbody, 3), dtype=np.float64)
        body_xmat_seq = np.zeros((T_len, model.nbody, 3, 3), dtype=np.float64)
        obj_pos_3d = np.zeros((T_len, M, 3), dtype=np.float32)
        obj_quat_wxyz = np.zeros((T_len, M, 4), dtype=np.float32)
        obj_vel_3d = np.zeros((T_len, M, 3), dtype=np.float32)
        obj_uv_mp4 = np.zeros((T_len, M, 2), dtype=np.float32)
        obj_depth_m = np.zeros((T_len, M), dtype=np.float32)
        gripper_contact = np.zeros((T_len, M), dtype=bool)
        bilateral_contact = np.zeros((T_len, M), dtype=bool)
        grasped = np.zeros((T_len, M), dtype=bool)

        # Reference (step-end t_end) buffers captured in the SAME physics step
        end_robot_mask_56 = np.zeros((T_len, 56, 56), dtype=np.uint8)
        end_bid_grid = np.full((T_len, 56, 56), -1, dtype=np.int16)
        end_pw_grid = np.zeros((T_len, 56, 56, 3), dtype=np.float32)
        end_bxpos_seq = np.zeros((T_len, model.nbody, 3), dtype=np.float64)
        end_bxmat_seq = np.zeros((T_len, model.nbody, 3, 3), dtype=np.float64)
        end_obj_pos_3d = np.zeros((T_len, M, 3), dtype=np.float32)
        end_obj_quat_wxyz = np.zeros((T_len, M, 4), dtype=np.float32)
        end_obj_vel_3d = np.zeros((T_len, M, 3), dtype=np.float32)
        end_gripper_contact = np.zeros((T_len, M), dtype=bool)
        end_bilateral_contact = np.zeros((T_len, M), dtype=bool)
        end_grasped = np.zeros((T_len, M), dtype=bool)

        joint_qpos = np.zeros((T_len, 7), dtype=np.float32)
        joint_qvel = np.zeros((T_len, 7), dtype=np.float32)
        eef_state_8d = np.zeros((T_len, 8), dtype=np.float32)
        sim_time_sensor_s = np.zeros((T_len,), dtype=np.float64)
        sim_time_step_end_s = np.zeros((T_len,), dtype=np.float64)
        sensor_lead_ms = np.zeros((T_len,), dtype=np.float64)
        callback_counts = np.zeros((T_len,), dtype=np.int32)
        obs_sensor_eef_diff_max = 0.0
        obs_sensor_joint_diff_max = 0.0
        obs_sensor_grip_diff_max = 0.0
        rgb_check_frames: list[dict[str, Any]] = []

        step_armed["enabled"] = True
        for t in range(T_len):
            capture_box["snap"] = None
            capture_box["calls"] = 0
            act_env = gt_actions[t].copy()
            act_env[-1] = 1.0 - 2.0 * act_env[-1]
            if use_prev:
                obs, _, _, _ = preview_step_with_physical_dynamic(env, act_env, preview_states, preview_elapsed, preview_dt)
                preview_elapsed += preview_dt
                update_preview_state_offsets(preview_states, preview_elapsed)
                env.dynamic_multi_target_states = preview_states
            else:
                obs, _, _, _ = env.step(act_env)

            # Capture step-end state right after step() returns (before any extra rendering)
            t_end = float(sim.data.time)
            qpos_end_b = sim.data.qpos.copy()
            qvel_end_b = sim.data.qvel.copy()
            bxpos_end_b = sim.data.body_xpos.copy()
            bxmat_end_b = sim.data.body_xmat.reshape(model.nbody, 3, 3).copy()
            bxquat_end_b = sim.data.body_xquat.copy()
            contacts_end = [(int(sim.data.contact[i].geom1), int(sim.data.contact[i].geom2)) for i in range(int(sim.data.ncon))]
            seg_end = sim.render(256, 256, camera_name="agentview", segmentation=True)[::-1, ::-1].copy()
            _rd_e, depth_end = sim.render(256, 256, camera_name="agentview", depth=True)
            real_d_end = CU.get_real_depth_map(sim, depth_end)[::-1, ::-1].copy()
            if float(sim.data.time) != t_end:
                raise RuntimeError(f"{item_id} step {t}: end sim.render mutated time")
            np.testing.assert_array_equal(sim.data.qpos, qpos_end_b)
            np.testing.assert_array_equal(sim.data.qvel, qvel_end_b)
            np.testing.assert_array_equal(sim.data.body_xpos, bxpos_end_b)

            # Callback assertions
            snap = capture_box["snap"]
            callback_counts[t] = int(capture_box["calls"])
            if snap is None or capture_box["calls"] != 1:
                raise RuntimeError(f"{item_id} step {t}: expected exactly 1 camera callback, got {capture_box['calls']}")
            np.testing.assert_array_equal(snap["image"], obs["agentview_image"])

            ee_pos = np.asarray(obs["robot0_eef_pos"], dtype=np.float64)
            ee_ori = T.quat2axisangle(np.asarray(obs["robot0_eef_quat"], dtype=np.float64))
            grip = np.asarray(obs["robot0_gripper_qpos"], dtype=np.float64)
            jpos = np.asarray(obs["robot0_joint_pos"], dtype=np.float64)[:7]

            eef_diff = float(np.abs(ee_pos - snap["sim_eef_pos"]).max())
            jpos_diff = float(np.abs(jpos - snap["sim_joint_pos"][:7]).max())
            grip_diff = float(np.abs(grip - snap["sim_grip_qpos"]).max())
            if eef_diff > 1e-6 or jpos_diff > 1e-6 or grip_diff > 1e-6:
                raise RuntimeError(f"{item_id} step {t}: obs/sensor mismatch eef={eef_diff:.3e} jnt={jpos_diff:.3e} grip={grip_diff:.3e}")
            obs_sensor_eef_diff_max = max(obs_sensor_eef_diff_max, eef_diff)
            obs_sensor_joint_diff_max = max(obs_sensor_joint_diff_max, jpos_diff)
            obs_sensor_grip_diff_max = max(obs_sensor_grip_diff_max, grip_diff)

            t_sen = float(snap["sim_time"])
            if t_end < t_sen - 1e-12:
                raise RuntimeError(f"{item_id} step {t}: step-end time {t_end} < sensor time {t_sen}")
            if t > 0:
                if t_sen <= sim_time_sensor_s[t - 1] or t_end <= sim_time_step_end_s[t - 1]:
                    raise RuntimeError(f"{item_id} step {t}: non-monotonic simulation timestamps")
                dt_end_ms = (t_end - sim_time_step_end_s[t - 1]) * 1000.0
                if abs(dt_end_ms - 50.0) > 1e-2:
                    raise RuntimeError(f"{item_id} step {t}: unexpected control dt_end={dt_end_ms:.4f} ms")
            sim_time_sensor_s[t] = t_sen
            sim_time_step_end_s[t] = t_end
            sensor_lead_ms[t] = (t_end - t_sen) * 1000.0

            eef_state_8d[t] = np.concatenate([ee_pos, ee_ori, grip]).astype(np.float32)
            joint_qpos[t] = np.asarray(obs["robot0_joint_pos"], dtype=np.float32)[:7]
            joint_qvel[t] = np.asarray(obs["robot0_joint_vel"], dtype=np.float32)[:7]

            if t in mp4_frames:
                img_mp4 = np.asarray(obs["agentview_image"], dtype=np.float32)[::-1, ::-1]
                rgb_check_frames.append({"frame": int(t), "decoded": True, "rgb_mae": round(float(np.abs(img_mp4 - mp4_frames[t].astype(np.float32)).mean()), 3)})

            # Primary synchronized labels
            seg_mp4 = snap["seg_mp4"]
            is_geom = seg_mp4[..., 0] == 5
            g_map = seg_mp4[..., 1]
            m_rob = is_geom & np.isin(g_map, robot_gid_arr)
            robot_mask_56[t] = cv2.resize(m_rob.astype(np.uint8) * 255, (56, 56), interpolation=cv2.INTER_AREA)
            masks_256_pb[t, 0] = np.packbits(m_rob.reshape(-1))
            m_tgt = np.zeros((256, 256), dtype=bool)
            m_rec = np.zeros((256, 256), dtype=bool)
            m_mov = np.zeros((256, 256), dtype=bool)
            for m_idx in range(M):
                m_obj = is_geom & np.isin(g_map, obj_gid_arrs[m_idx])
                obj_masks_56[t, m_idx] = cv2.resize(m_obj.astype(np.uint8) * 255, (56, 56), interpolation=cv2.INTER_AREA)
                if obj_roles[m_idx] == 1:
                    m_tgt |= m_obj
                elif obj_roles[m_idx] == 2:
                    m_rec |= m_obj
                if obj_is_dyn[m_idx]:
                    m_mov |= m_obj
            target_mask_56[t] = cv2.resize(m_tgt.astype(np.uint8) * 255, (56, 56), interpolation=cv2.INTER_AREA)
            receptacle_mask_56[t] = cv2.resize(m_rec.astype(np.uint8) * 255, (56, 56), interpolation=cv2.INTER_AREA)
            moving_mask_56[t] = cv2.resize(m_mov.astype(np.uint8) * 255, (56, 56), interpolation=cv2.INTER_AREA)
            masks_256_pb[t, 1] = np.packbits(m_tgt.reshape(-1))
            masks_256_pb[t, 2] = np.packbits(m_rec.reshape(-1))
            masks_256_pb[t, 3] = np.packbits(m_mov.reshape(-1))
            robot_bid_grid[t], robot_pw_grid[t] = extract_robot_grid(m_rob, g_map, snap["real_d_mp4"], geom_to_body, rays_56, c2w)
            body_xpos_seq[t] = snap["body_xpos"]
            body_xmat_seq[t] = snap["body_xmat"]

            # Reference step-end labels
            is_geom_e = seg_end[..., 0] == 5
            g_map_e = seg_end[..., 1]
            m_rob_e = is_geom_e & np.isin(g_map_e, robot_gid_arr)
            end_robot_mask_56[t] = cv2.resize(m_rob_e.astype(np.uint8) * 255, (56, 56), interpolation=cv2.INTER_AREA)
            end_bid_grid[t], end_pw_grid[t] = extract_robot_grid(m_rob_e, g_map_e, real_d_end, geom_to_body, rays_56, c2w)
            end_bxpos_seq[t] = bxpos_end_b
            end_bxmat_seq[t] = bxmat_end_b

            if M > 0:
                grip_closed = float(grip[0] - grip[1]) < 0.068
                not_fixture = obj_roles != 2

                pos_m = snap["body_xpos"][obj_bids]
                quat_m = snap["body_xquat"][obj_bids]
                uv_m, dep_m = project_world_to_mp4(pos_m, k_mp4, w2c)
                obj_pos_3d[t] = pos_m.astype(np.float32)
                obj_quat_wxyz[t] = quat_m.astype(np.float32)
                obj_uv_mp4[t] = uv_m.astype(np.float32)
                obj_depth_m[t] = dep_m.astype(np.float32)
                gripper_contact[t], bilateral_contact[t] = extract_contacts(snap["contacts"], M, gripper_gids, left_finger_gids, right_finger_gids, gid_to_obj_idxs)
                dists = np.linalg.norm(pos_m - ee_pos[None, :], axis=-1)
                lifted = (pos_m[:, 2] - obj_pos_3d[0, :, 2]) > 0.015 if t > 0 else np.zeros((M,), dtype=bool)
                grasped[t] = not_fixture & (dists < 0.16) & (bilateral_contact[t] | (gripper_contact[t] & grip_closed & lifted))

                pos_e = bxpos_end_b[obj_bids]
                quat_e = bxquat_end_b[obj_bids]
                end_obj_pos_3d[t] = pos_e.astype(np.float32)
                end_obj_quat_wxyz[t] = quat_e.astype(np.float32)
                end_gripper_contact[t], end_bilateral_contact[t] = extract_contacts(contacts_end, M, gripper_gids, left_finger_gids, right_finger_gids, gid_to_obj_idxs)
                dists_e = np.linalg.norm(pos_e - ee_pos[None, :], axis=-1)
                lifted_e = (pos_e[:, 2] - end_obj_pos_3d[0, :, 2]) > 0.015 if t > 0 else np.zeros((M,), dtype=bool)
                end_grasped[t] = not_fixture & (dists_e < 0.16) & (end_bilateral_contact[t] | (end_gripper_contact[t] & grip_closed & lifted_e))

        step_armed["enabled"] = False
        camera_obs._sensor = orig_sensor
        replay_success = bool(env.check_success())
    finally:
        env.close()

    fill_flicker(grasped, M, T_len)
    fill_flicker(end_grasped, M, T_len)

    diff = np.abs(eef_state_8d.astype(np.float64) - gt_states.astype(np.float64))
    pos_err_m = diff[:, :3].max(axis=1).astype(np.float32)
    state_err_max = diff.max(axis=1).astype(np.float32)
    bad = np.where(pos_err_m >= 0.015)[0]
    valid_until = int(bad[0]) if len(bad) > 0 else T_len
    f0_pos_max = float(pos_err_m[0])
    all_pos_mean = float(pos_err_m.mean())
    all_pos_max = float(pos_err_m.max())
    aligned_ok = (f0_pos_max < 0.005) and (all_pos_mean < 0.010) and (valid_until >= int(0.8 * T_len))
    strict_aligned_success = bool(aligned_ok and replay_success)

    obj_vel_valid = np.zeros((T_len,), dtype=bool)
    v_end = min(T_len, valid_until)
    if M > 0 and v_end > 1:
        obj_vel_3d[1:v_end] = (obj_pos_3d[1:v_end] - obj_pos_3d[0 : v_end - 1]) * 20.0
        end_obj_vel_3d[1:v_end] = (end_obj_pos_3d[1:v_end] - end_obj_pos_3d[0 : v_end - 1]) * 20.0
        obj_vel_valid[1:v_end] = True

    quat_err_sen = check_quat_and_vel("sensor", item_id, obj_quat_wxyz, obj_pos_3d, obj_vel_3d, obj_vel_valid, v_end)
    quat_err_end = check_quat_and_vel("step_end", item_id, end_obj_quat_wxyz, end_obj_pos_3d, end_obj_vel_3d, obj_vel_valid, v_end)

    is_free_moving = obj_is_dyn[None, :] & (~gripper_contact) & (~grasped)
    free_moving_4slot = np.zeros_like(is_free_moving)
    for t in range(max(0, min(T_len, valid_until) - 16)):
        free_moving_4slot[t] = is_free_moving[t : t + 17].all(axis=0)
    stage_id = compute_stage_labels(gripper_contact, grasped, obj_roles)
    end_stage_id = compute_stage_labels(end_gripper_contact, end_grasped, obj_roles)

    ego_flow_dt1, ego_valid_dt1 = compute_robot_ego_flow_56(robot_bid_grid, robot_pw_grid, body_xpos_seq, body_xmat_seq, k_mp4, w2c, dt=1, valid_until=valid_until)
    ego_flow_dt4, ego_valid_dt4 = compute_robot_ego_flow_56(robot_bid_grid, robot_pw_grid, body_xpos_seq, body_xmat_seq, k_mp4, w2c, dt=4, valid_until=valid_until)
    end_flow_dt4, end_valid_dt4 = compute_robot_ego_flow_56(end_bid_grid, end_pw_grid, end_bxpos_seq, end_bxmat_seq, k_mp4, w2c, dt=4, valid_until=valid_until)

    check_dt4_flow("sensor", item_id, ego_flow_dt4, ego_valid_dt4, T_len, valid_until)
    check_dt4_flow("step_end", item_id, end_flow_dt4, end_valid_dt4, T_len, valid_until)

    tmp_npz = npz_out.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp_npz,
        robot_mask_56=robot_mask_56,
        obj_masks_56=obj_masks_56,
        target_mask_56=target_mask_56,
        receptacle_mask_56=receptacle_mask_56,
        moving_mask_56=moving_mask_56,
        masks_256_packbits=masks_256_pb,
        ego_flow_dt1_56=ego_flow_dt1,
        ego_flow_dt4_56=ego_flow_dt4,
        ego_flow_valid_dt1_56=ego_valid_dt1,
        ego_flow_valid_dt4_56=ego_valid_dt4,
        obj_pos_3d=obj_pos_3d,
        obj_quat_wxyz=obj_quat_wxyz,
        obj_vel_3d=obj_vel_3d,
        obj_vel_valid=obj_vel_valid,
        obj_uv_mp4=obj_uv_mp4,
        obj_depth_m=obj_depth_m,
        obj_role=obj_roles,
        obj_is_dynamic=obj_is_dyn,
        gripper_contact=gripper_contact,
        bilateral_contact=bilateral_contact,
        grasped_by_robot=grasped,
        is_free_moving=is_free_moving,
        free_moving_4slot=free_moving_4slot,
        stage_id=stage_id,
        joint_qpos=joint_qpos,
        joint_qvel=joint_qvel,
        eef_state_8d=eef_state_8d,
        cam_K_mp4=k_mp4,
        cam_W2C=w2c,
        pos_err_m=pos_err_m,
        state_err_max=state_err_max,
        sim_time_sensor_s=sim_time_sensor_s,
        sim_time_step_end_s=sim_time_step_end_s,
        sensor_lead_ms=sensor_lead_ms,
    )
    os.replace(tmp_npz, npz_out)

    tmp_ref = ref_out.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp_ref,
        robot_mask_56=end_robot_mask_56,
        ego_flow_dt4_56=end_flow_dt4,
        ego_flow_valid_dt4_56=end_valid_dt4,
        obj_pos_3d=end_obj_pos_3d,
        obj_quat_wxyz=end_obj_quat_wxyz,
        obj_vel_3d=end_obj_vel_3d,
        obj_vel_valid=obj_vel_valid,
        gripper_contact=end_gripper_contact,
        bilateral_contact=end_bilateral_contact,
        grasped_by_robot=end_grasped,
        stage_id=end_stage_id,
        sim_time_step_end_s=sim_time_step_end_s,
    )
    os.replace(tmp_ref, ref_out)

    ego_dt1_valid_px = int(ego_valid_dt1.sum())
    ego_dt4_valid_px = int(ego_valid_dt4.sum())
    ego_dt1_mean_rob = float(np.abs(ego_flow_dt1).mean(axis=1)[ego_valid_dt1].mean()) if ego_dt1_valid_px > 0 else None
    meta = {
        "suite": suite,
        "episode_index": int(rec["episode_index"]),
        "item_id": item_id,
        "task_id": task_id,
        "route": route,
        "sync_capture": True,
        "dual_ref_relpath": f"episodes_step_end_ref/{suite}/{item_id}.npz",
        "pre_seed": int(seed),
        "yaml_sha256": yaml_sha,
        "fixture_init_check": fix_info,
        "env_seed": int(seed),
        "T": T_len,
        "obj_names": [o["name"] for o in tracked],
        "obj_roles": [int(o["role"]) for o in tracked],
        "obj_is_dynamic": [bool(o["is_dynamic"]) for o in tracked],
        "f0_pos_max_m": round(f0_pos_max, 6),
        "all_pos_mean_m": round(all_pos_mean, 6),
        "all_pos_max_m": round(all_pos_max, 6),
        "rgb_check_frames": rgb_check_frames,
        "replay_success": replay_success,
        "valid_until_frame": valid_until,
        "aligned_ok": aligned_ok,
        "strict_aligned_success": strict_aligned_success,
        "stage_counts": [int((stage_id == k).sum()) for k in range(4)],
        "ego_valid_dt1_pixels": ego_dt1_valid_px,
        "ego_valid_dt4_pixels": ego_dt4_valid_px,
        "ego_flow_dt1_abs_mean_robot_px": round(ego_dt1_mean_rob, 4) if ego_dt1_mean_rob is not None else None,
        "free_4slot_valid_windows": int(free_moving_4slot.any(axis=1).sum()),
        "target_roi_visible_frames": int((target_mask_56 > 0).any(axis=(1, 2)).sum()),
        "receptacle_roi_visible_frames": int((receptacle_mask_56 > 0).any(axis=(1, 2)).sum()),
        "target_roi_visible_aligned_frames": int((target_mask_56[:v_end] > 0).any(axis=(1, 2)).sum()),
        "receptacle_roi_visible_aligned_frames": int((receptacle_mask_56[:v_end] > 0).any(axis=(1, 2)).sum()),
        "callback_count_unique": sorted({int(x) for x in callback_counts}),
        "sensor_lead_ms_unique": sorted({round(float(x), 4) for x in sensor_lead_ms}),
        "obs_sensor_eef_diff_max": round(obs_sensor_eef_diff_max, 9),
        "obs_sensor_joint_diff_max": round(obs_sensor_joint_diff_max, 9),
        "obs_sensor_grip_diff_max": round(obs_sensor_grip_diff_max, 9),
        "quat_unit_err_sensor_max": round(quat_err_sen, 9),
        "quat_unit_err_end_max": round(quat_err_end, 9),
    }
    tmp_json = json_out.with_suffix(".tmp.json")
    tmp_json.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp_json, json_out)
    return meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-run-dir", type=Path, default=Path.home() / "project/VLA/LIBERO-Dynamic/runs/E022-physical-gt-dataset/resume8_20261217_182911")
    parser.add_argument("--dataset-root", type=Path, default=Path.home() / "project/VLA/LIBERO-Dynamic/runs/E006-asymmetric-dual-loop/data/fastwam_gripperfixed")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--items", type=str, default="", help="Comma-separated item_ids")
    parser.add_argument("--manifest-jsonl", type=Path, default=None, help="JSONL containing item_id entries")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.out_dir.resolve() == args.source_run_dir.resolve():
        raise ValueError("Refusing to write into original source-run-dir")
    if bool(args.items.strip()) == (args.manifest_jsonl is not None):
        raise ValueError("Provide exactly one of --items or --manifest-jsonl")

    t0 = time.time()
    ensure_no_dynamic_config()
    if args.manifest_jsonl is not None:
        want = [json.loads(line)["item_id"] for line in args.manifest_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        want = [x.strip() for x in args.items.split(",") if x.strip()]
    if len(want) != len(set(want)):
        raise ValueError("Duplicate item_ids requested")

    index = json.loads((args.source_run_dir / "e022_1800_index.json").read_text(encoding="utf-8"))
    by_id = {r["item_id"]: r for r in index}
    records = [by_id[k] for k in want]

    cfg_dir = Path("libero/libero/dynamic_configs").resolve()
    worker_cfg_dir = Path(f"/tmp/e022_sync_s1_{os.getpid()}")
    worker_cfg_dir.mkdir(parents=True, exist_ok=True)
    cfg_by_level = write_effective_config_files(cfg_dir, worker_cfg_dir, ["l1", "l2", "l3"], make_dummy_args(None))
    normalize_stable_platform_contact_in_config_files(cfg_by_level)
    all_items = build_items(
        cfg_dir, ["l1", "l2", "l3"], [0, 1, 2, 3, 4],
        keep_static_support_contact=True, static_support_clearance_m=0.001,
        config_path_by_level=cfg_by_level,
    )
    by_key = {(it["suite"], int(it["task_id"]), str(it["level"]), int(it["traj_index"])): it for it in all_items}

    bdict = benchmark.get_benchmark_dict()
    suites = {s: bdict[s]() for s in sorted({r["suite"] for r in records})}
    inputs_npz = np.load(args.source_run_dir / "e022_1800_inputs.npz")
    init_npz = np.load(args.dataset_root / "static_init_states_69.npz")

    out_ep_dir = args.out_dir / "episodes"
    out_ref_dir = args.out_dir / "episodes_step_end_ref"
    out_ep_dir.mkdir(parents=True, exist_ok=True)
    out_ref_dir.mkdir(parents=True, exist_ok=True)
    metas = []
    for rec in records:
        suite = rec["suite"]
        item_id = rec["item_id"]
        task_id = int(rec["task_id"])
        lvl = f"l{int(rec['level'])}"
        traj = int(rec["trajectory_index"])
        tname = suites[suite].get_task(task_id).name
        init_st = np.asarray(init_npz[f"{suite}/{tname}__{rec['static_demo_key']}"], dtype=np.float64)
        gt_states = inputs_npz[f"{item_id}__states"]
        gt_actions = inputs_npz[f"{item_id}__actions"]
        item_tpl = by_key[(suite, task_id, lvl, traj)]
        m = process_one_episode_sync(
            rec, gt_states, gt_actions, init_st, item_tpl,
            cfg_dir, worker_cfg_dir, args.dataset_root, out_ep_dir, out_ref_dir,
            args.overwrite, seed=args.seed,
        )
        metas.append(m)
        print(json.dumps({
            "item_id": m["item_id"],
            "route": m["route"],
            "aligned_ok": m["aligned_ok"],
            "valid_until": m["valid_until_frame"],
            "lead_ms": m["sensor_lead_ms_unique"],
            "cb": m["callback_count_unique"],
            "eef_diff_max": m["obs_sensor_eef_diff_max"],
            "joint_diff_max": m["obs_sensor_joint_diff_max"],
            "quat_err_sen": m["quat_unit_err_sensor_max"],
            "fix_init_reset_m": m["fixture_init_check"].get("after_init_vs_reset_max_m") if m["fixture_init_check"] else None,
        }, ensure_ascii=False), flush=True)

    (args.out_dir / "manifest.jsonl").write_text(
        "\n".join(json.dumps(m, ensure_ascii=False) for m in metas) + "\n", encoding="utf-8"
    )
    print(f"DONE {len(metas)} items in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
