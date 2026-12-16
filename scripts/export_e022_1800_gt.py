#!/usr/bin/env python3
"""Export exact MuJoCo physical ground truth for all 1,800 fastwam_gripperfixed episodes.

Runs under LIBERO-Dynamic/env/bin/python with multiprocessing CPU workers (0 GPU VRAM).
All spatial masks, 2D coordinates, and 2D ego-motion optical flows are aligned to the
fastwam_gripperfixed 256x256 MP4 image frame (180-deg flip [::-1, ::-1] of OpenGL render).
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import re
import time
import types
from pathlib import Path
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
    goal_receptacle_map_from_bddl,
    is_receptacle_motion_target,
    item_target_cfgs,
    normalize_stable_platform_contact_in_config_files,
    reanchor_preview_targets_to_current_phase,
    set_dynamic_speed_mps,
)

EXCLUDED_BODY_PREFIXES = ("world", "robot0_", "gripper0_", "mounted_", "table", "floor", "wall", "carrier", "platform", "main_table", "kitchen_table", "living_room_table", "study_table")
RECEPTACLE_KEYWORDS = ("plate", "basket", "cabinet", "drawer", "stove", "microwave", "rack", "caddy")
# Aligned to cv2.INTER_AREA 56x56 cell centers in [0, 255]
GRID_56_IDX = np.floor((np.arange(56) + 0.5) * 256.0 / 56.0).astype(np.int32)


def get_mp4_camera_matrices(sim: Any, height: int = 256, width: int = 256) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (K_mp4, W2C, C2W) aligned to MP4 = obs['agentview_image'][::-1, ::-1]."""
    k_cv = CU.get_camera_intrinsic_matrix(sim, "agentview", height, width).astype(np.float64)
    c2w = CU.get_camera_extrinsic_matrix(sim, "agentview").astype(np.float64)
    w2c = np.linalg.inv(c2w)
    # MP4 is horizontal flip of standard OpenCV flipud: u_mp4 = (W - 1) - u_cv, v_mp4 = v_cv
    k_mp4 = k_cv.copy()
    k_mp4[0, 0] = -k_cv[0, 0]
    k_mp4[0, 2] = float(width - 1) - k_cv[0, 2]
    return k_mp4, w2c, c2w


def project_world_to_mp4(pts_w: np.ndarray, k_mp4: np.ndarray, w2c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project (..., 3) world points to MP4 (u, v) and camera depth z."""
    p_cam = pts_w @ w2c[:3, :3].T + w2c[:3, 3]
    z = p_cam[..., 2]
    z_safe = np.where(np.abs(z) > 1e-6, z, 1e-6)
    uv_h = p_cam @ k_mp4.T
    uv = np.stack([uv_h[..., 0] / z_safe, uv_h[..., 1] / z_safe], axis=-1)
    return uv, z


def build_body_subtree_geoms(model: Any) -> dict[int, list[int]]:
    """Map each body_id to all geom_ids in its kinematic subtree."""
    children: dict[int, list[int]] = {}
    for bid in range(model.nbody):
        pid = int(model.body_parentid[bid])
        if pid != bid:
            children.setdefault(pid, []).append(bid)
    direct: dict[int, list[int]] = {}
    for gid in range(model.ngeom):
        direct.setdefault(int(model.geom_bodyid[gid]), []).append(gid)

    cache: dict[int, list[int]] = {}

    def collect(bid: int) -> list[int]:
        if bid not in cache:
            gids = list(direct.get(bid, []))
            for ch in children.get(bid, []):
                gids.extend(collect(ch))
            cache[bid] = gids
        return cache[bid]

    for bid in range(model.nbody):
        collect(bid)
    return cache


def resolve_tracked_objects(model: Any, item: dict[str, Any], bddl_path: Path, language: str) -> list[dict[str, Any]]:
    """Identify task objects, receptacles, and moving bodies with geom sets and roles."""
    target_cfgs = item_target_cfgs(item)
    dyn_names = {str(c["name"]) for c in target_cfgs}
    dyn_recep = {str(c["name"]) for c in target_cfgs if is_receptacle_motion_target(c)}
    goal_map = goal_receptacle_map_from_bddl(bddl_path)
    bddl_targets = set(goal_map.keys())
    bddl_receps = set(goal_map.values())
    subtree_geoms = build_body_subtree_geoms(model)

    tracked: list[dict[str, Any]] = []
    seen_bids: set[int] = set()
    for bid in range(1, model.nbody):
        bname = str(model.body_id2name(bid) or "")
        if not bname or bname.startswith(EXCLUDED_BODY_PREFIXES):
            continue
        # Only track root-level task objects (parent is world=0 or matches dynamic/bddl name)
        base = bname[:-5] if bname.endswith("_main") else bname
        pid = int(model.body_parentid[bid])
        pname = str(model.body_id2name(pid) or "")
        is_top_obj = (pid == 0) or pname.startswith(("table", "main_table", "kitchen_table", "living_room_table", "study_table"))
        is_match = (bname in dyn_names) or (base in dyn_names) or (bname in bddl_targets) or (base in bddl_targets) or (bname in bddl_receps) or (base in bddl_receps)
        if not (is_top_obj or is_match):
            continue
        gids = subtree_geoms.get(bid, [])
        if not gids or bid in seen_bids:
            continue
        seen_bids.add(bid)

        is_dyn = (bname in dyn_names) or (base in dyn_names)
        if (bname in bddl_targets) or (base in bddl_targets):
            role = 1  # target grasp object (BDDL goal subject takes priority over generic receptacle keywords like 'bowl')
        elif (bname in bddl_receps) or (base in bddl_receps) or (bname in dyn_recep) or (base in dyn_recep):
            role = 2  # receptacle
        elif is_dyn:
            role = 2 if any(k in base.lower() for k in RECEPTACLE_KEYWORDS) else 1
        else:
            role = 0  # other scene object
        tracked.append({
            "body_id": bid,
            "name": bname,
            "base_name": base,
            "role": role,
            "is_dynamic": bool(is_dyn),
            "geom_ids": sorted(set(gids)),
        })
    return tracked


def read_3_mp4_frames(video_path: Path, indices: list[int]) -> dict[int, np.ndarray]:
    """Decode only the requested frame indices from MP4 via OpenCV; fail loudly on decode error."""
    if not video_path.is_file():
        raise FileNotFoundError(f"Missing source MP4: {video_path}")
    out: dict[int, np.ndarray] = {}
    cap = cv2.VideoCapture(str(video_path))
    try:
        for idx in sorted(set(indices)):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, bgr = cap.read()
            if (not ok) or (bgr is None):
                raise RuntimeError(f"Failed to decode frame {idx} from {video_path}")
            out[idx] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()
    return out


def compute_robot_ego_flow_56(
    robot_bid_grid: np.ndarray,
    robot_pw_grid: np.ndarray,
    body_xpos_seq: np.ndarray,
    body_xmat_seq: np.ndarray,
    k_mp4: np.ndarray,
    w2c: np.ndarray,
    dt: int,
    valid_until: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact rigid-body 2D robot optical flow (T, 2, 56, 56) FP16 in 256px MP4 units
    and its exact same-grid supervision valid mask (T, 56, 56) bool."""
    T_len = robot_bid_grid.shape[0]
    flow = np.zeros((T_len, 2, 56, 56), dtype=np.float16)
    valid_mask = np.zeros((T_len, 56, 56), dtype=bool)
    uu, vv = np.meshgrid(GRID_56_IDX.astype(np.float64), GRID_56_IDX.astype(np.float64))
    max_t = min(T_len - dt, valid_until - dt)
    for t in range(max(0, max_t)):
        mask = robot_bid_grid[t] >= 0
        if not np.any(mask):
            continue
        bids = robot_bid_grid[t][mask]
        pw0 = robot_pw_grid[t][mask].astype(np.float64)
        r0 = body_xmat_seq[t, bids]
        t0 = body_xpos_seq[t, bids]
        r1 = body_xmat_seq[t + dt, bids]
        t1 = body_xpos_seq[t + dt, bids]
        p_loc = np.einsum("nji,nj->ni", r0, pw0 - t0)
        pw1 = np.einsum("nij,nj->ni", r1, p_loc) + t1
        uv1, z1 = project_world_to_mp4(pw1, k_mp4, w2c)
        valid = (z1 > 0.05) & np.isfinite(uv1[:, 0]) & np.isfinite(uv1[:, 1])
        du = np.where(valid, uv1[:, 0] - uu[mask], 0.0)
        dv = np.where(valid, uv1[:, 1] - vv[mask], 0.0)
        flow[t, 0, mask] = np.clip(du, -256.0, 256.0).astype(np.float16)
        flow[t, 1, mask] = np.clip(dv, -256.0, 256.0).astype(np.float16)
        valid_mask[t, mask] = valid
    return flow, valid_mask


def compute_stage_labels(gripper_contact: np.ndarray, grasped: np.ndarray, obj_roles: np.ndarray) -> np.ndarray:
    """Assign per-frame stage labels without merging multi-object gaps or mislabeling no-grasp tasks.
    0=approach, 1=grasp/interact, 2=transport (only while actively grasped), 3=place/post-interact.
    """
    T_len = gripper_contact.shape[0]
    stage = np.zeros((T_len,), dtype=np.uint8)
    tgt_idx = np.where(obj_roles == 1)[0]
    if len(tgt_idx) == 0:
        tgt_idx = np.arange(gripper_contact.shape[1])
    if len(tgt_idx) == 0:
        return stage

    any_contact = gripper_contact[:, tgt_idx].any(axis=1)
    any_grasped = grasped[:, tgt_idx].any(axis=1)
    if not any_grasped.any():
        # Articulated / push tasks with no pick-up: 0=approach, 1=active contact, 3=post-contact
        c_steps = np.where(any_contact)[0]
        if len(c_steps) == 0:
            return stage
        last_c = int(c_steps[-1])
        stage[any_contact] = 1
        if last_c + 1 < T_len:
            stage[last_c + 1 :] = 3
        return stage

    # Pick-and-place (supports 1 or 2 objects): transport ONLY when grasped;
    # empty-handed transit between object 1 release and object 2 approach returns to 0 (approach).
    g_steps = np.where(any_grasped)[0]
    last_g = int(g_steps[-1])
    ever_grasped = False
    frames_since_release = 0
    for t in range(T_len):
        if any_grasped[t]:
            if (not ever_grasped) or (t > 0 and not any_grasped[t - 1]):
                stage[t] = 1
            else:
                stage[t] = 2
            ever_grasped = True
            frames_since_release = 0
        elif any_contact[t]:
            stage[t] = 1
            frames_since_release = 0
        elif ever_grasped:
            frames_since_release += 1
            if t > last_g or frames_since_release <= 5:
                stage[t] = 3
            else:
                stage[t] = 0
        else:
            stage[t] = 0
    return stage


def make_dummy_args(speed_mps: float | None = None) -> types.SimpleNamespace:
    return types.SimpleNamespace(
        carrier_mode=None, carrier_friction=None, carrier_surface_friction=None,
        carrier_support_friction=None, carrier_settle_steps=None,
        platform_settle_steps=20, realign_after_platform_settle=True,
        keep_static_support_contact=True, static_support_clearance_m=0.001,
        dynamic_target_speed_mps=speed_mps, dynamic_speed_scale=1.0, dynamic_amplitude_scale=1.0,
        force_stable_platform_contact=True, preview_compatible_settle_steps=80,
        preview_compatible_settle_only_moving=False,
    )


def process_one_episode(
    rec: dict[str, Any],
    gt_states: np.ndarray,
    gt_actions: np.ndarray,
    init_st: np.ndarray,
    item_template: dict[str, Any],
    cfg_dir: Path,
    worker_cfg_dir: Path,
    dataset_root: Path,
    out_ep_dir: Path,
    overwrite: bool,
) -> dict[str, Any]:
    suite = rec["suite"]
    item_id = rec["item_id"]
    npz_out = out_ep_dir / suite / f"{item_id}.npz"
    json_out = out_ep_dir / suite / f"{item_id}.json"
    if (not overwrite) and npz_out.is_file() and json_out.is_file():
        return json.loads(json_out.read_text(encoding="utf-8"))
    # Invalidate old completion marker before overwriting so interrupted runs never pair new NPZ with old JSON
    if json_out.is_file():
        json_out.unlink()

    npz_out.parent.mkdir(parents=True, exist_ok=True)
    task_id = int(rec["task_id"])
    lvl = f"l{int(rec['level'])}"
    spd = float(rec["speed_mps"])
    route = str(rec["dynamic_eval_route"])
    use_prev = (route == "preview_compatible")
    prime_steps = int(rec["phase_prime_steps"] or 0)
    T_len = len(gt_actions)

    item = dict(item_template)
    if use_prev:
        item["task_cfg"] = set_dynamic_speed_mps(item.get("task_cfg", {}) or {}, spd)
        os.environ["LIBERO_DYNAMIC_CONFIG"] = str(NO_DYNAMIC_CONFIG)
    else:
        spd_dir = worker_cfg_dir / f"spd_{spd:.4f}_{lvl}"
        spd_dir.mkdir(parents=True, exist_ok=True)
        w_args = make_dummy_args(speed_mps=spd)
        cfg_map = write_effective_config_files(cfg_dir, spd_dir, [lvl], w_args)
        normalize_stable_platform_contact_in_config_files(cfg_map)
        os.environ["LIBERO_DYNAMIC_CONFIG"] = str(cfg_map[lvl])

    os.environ["LIBERO_DYNAMIC_TRAJ_INDEX"] = str(item["traj_index"])
    os.environ["LIBERO_DYNAMIC_VARIANT_ID"] = str(item["variant_id"])
    os.environ["LIBERO_DYNAMIC_AUTO_FINALIZE"] = "false"

    _s, _t, bddl = task_bddl(suite, task_id)
    check_idx = [0, T_len // 2, T_len - 1]
    mp4_frames = read_3_mp4_frames(dataset_root / rec["video_relpath"], check_idx)

    env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=256, camera_widths=256, control_freq=20)
    try:
        np.random.seed(0)
        env.seed(0)
        env.reset()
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

        sim = env.sim
        model = sim.model
        k_mp4, w2c, c2w = get_mp4_camera_matrices(sim, 256, 256)
        k_mp4_inv = np.linalg.inv(k_mp4)
        uu_56, vv_56 = np.meshgrid(GRID_56_IDX.astype(np.float64), GRID_56_IDX.astype(np.float64))
        rays_56 = np.stack([uu_56, vv_56, np.ones_like(uu_56)], axis=-1) @ k_mp4_inv.T # (56, 56, 3)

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
        # Map each geom to ALL tracked objects whose subtree contains it (no silent overwrite on nested bodies)
        gid_to_obj_idxs: dict[int, list[int]] = {}
        for m_idx, o in enumerate(tracked):
            for g in o["geom_ids"]:
                gid_to_obj_idxs.setdefault(g, []).append(m_idx)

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

        joint_qpos = np.zeros((T_len, 7), dtype=np.float32)
        joint_qvel = np.zeros((T_len, 7), dtype=np.float32)
        eef_state_8d = np.zeros((T_len, 8), dtype=np.float32)
        rgb_check_frames: list[dict[str, Any]] = []

        for t in range(T_len):
            act_env = gt_actions[t].copy()
            act_env[-1] = 1.0 - 2.0 * act_env[-1]
            if use_prev:
                obs, _, _, _ = preview_step_with_physical_dynamic(env, act_env, preview_states, preview_elapsed, preview_dt)
                preview_elapsed += preview_dt
                update_preview_state_offsets(preview_states, preview_elapsed)
                env.dynamic_multi_target_states = preview_states
            else:
                obs, _, _, _ = env.step(act_env)

            # Proprio & 7-DoF joints
            ee_pos = np.asarray(obs["robot0_eef_pos"], dtype=np.float64)
            ee_ori = T.quat2axisangle(np.asarray(obs["robot0_eef_quat"], dtype=np.float64))
            grip = np.asarray(obs["robot0_gripper_qpos"], dtype=np.float64)
            eef_state_8d[t] = np.concatenate([ee_pos, ee_ori, grip]).astype(np.float32)
            joint_qpos[t] = np.asarray(obs["robot0_joint_pos"], dtype=np.float32)[:7]
            joint_qvel[t] = np.asarray(obs["robot0_joint_vel"], dtype=np.float32)[:7]

            if t in mp4_frames:
                img_mp4 = np.asarray(obs["agentview_image"], dtype=np.float32)[::-1, ::-1]
                mae_t = round(float(np.abs(img_mp4 - mp4_frames[t].astype(np.float32)).mean()), 3)
                rgb_check_frames.append({"frame": int(t), "decoded": True, "rgb_mae": mae_t})

            # Segmentation & depth aligned to MP4 [::-1, ::-1]
            seg_mp4 = sim.render(256, 256, camera_name="agentview", segmentation=True)[::-1, ::-1]
            _rgb_d, depth_raw = sim.render(256, 256, camera_name="agentview", depth=True)
            real_d_mp4 = CU.get_real_depth_map(sim, depth_raw)[::-1, ::-1]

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

            # Store 56x56 robot body IDs & 3D world points for analytical ego optical flow
            m_rob_56 = m_rob[np.ix_(GRID_56_IDX, GRID_56_IDX)]
            if np.any(m_rob_56):
                g_56 = g_map[np.ix_(GRID_56_IDX, GRID_56_IDX)][m_rob_56]
                robot_bid_grid[t, m_rob_56] = geom_to_body[g_56].astype(np.int16)
                d_56 = real_d_mp4[np.ix_(GRID_56_IDX, GRID_56_IDX)][m_rob_56]
                p_cam = rays_56[m_rob_56] * d_56[:, None]
                robot_pw_grid[t, m_rob_56] = (p_cam @ c2w[:3, :3].T + c2w[:3, 3]).astype(np.float32)

            body_xpos_seq[t] = sim.data.body_xpos
            body_xmat_seq[t] = sim.data.body_xmat.reshape(model.nbody, 3, 3)

            # Object 3D/2D poses & contacts
            if M > 0:
                pos_m = sim.data.body_xpos[obj_bids]
                quat_m = sim.data.body_xquat[obj_bids]
                uv_m, dep_m = project_world_to_mp4(pos_m, k_mp4, w2c)
                obj_pos_3d[t] = pos_m.astype(np.float32)
                obj_quat_wxyz[t] = quat_m.astype(np.float32)
                obj_uv_mp4[t] = uv_m.astype(np.float32)
                obj_depth_m[t] = dep_m.astype(np.float32)

                left_hit = np.zeros((M,), dtype=bool)
                right_hit = np.zeros((M,), dtype=bool)
                for c_idx in range(int(sim.data.ncon)):
                    con = sim.data.contact[c_idx]
                    g1, g2 = int(con.geom1), int(con.geom2)
                    if g1 in gripper_gids and g2 in gid_to_obj_idxs:
                        for mi in gid_to_obj_idxs[g2]:
                            gripper_contact[t, mi] = True
                            if g1 in left_finger_gids: left_hit[mi] = True
                            if g1 in right_finger_gids: right_hit[mi] = True
                    elif g2 in gripper_gids and g1 in gid_to_obj_idxs:
                        for mi in gid_to_obj_idxs[g1]:
                            gripper_contact[t, mi] = True
                            if g2 in left_finger_gids: left_hit[mi] = True
                            if g2 in right_finger_gids: right_hit[mi] = True
                bilateral_contact[t] = left_hit & right_hit

                grip_closed = (float(grip[0] - grip[1]) < 0.068)
                dists = np.linalg.norm(pos_m - ee_pos[None, :], axis=-1)
                # Require bilateral finger pinch OR (closed gripper contact + lifted above initial z + 0.015m) on non-receptacle objects
                not_fixture = (obj_roles != 2)
                lifted = (pos_m[:, 2] - obj_pos_3d[0, :, 2]) > 0.015 if t > 0 else np.zeros((M,), dtype=bool)
                grasped[t] = not_fixture & (dists < 0.16) & (bilateral_contact[t] | (gripper_contact[t] & grip_closed & lifted))

        replay_success = bool(env.check_success())
    finally:
        env.close()

    # Fill single-frame contact flicker gaps (t-1 and t+1 both grasped)
    for m_idx in range(M):
        for t in range(1, T_len - 1):
            if (not grasped[t, m_idx]) and grasped[t - 1, m_idx] and grasped[t + 1, m_idx]:
                grasped[t, m_idx] = True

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

    # Causal backward 3D velocity [t-1, t] strictly within aligned prefix (1 <= t < valid_until)
    obj_vel_valid = np.zeros((T_len,), dtype=bool)
    v_end = min(T_len, valid_until)
    if M > 0 and v_end > 1:
        obj_vel_3d[1:v_end] = (obj_pos_3d[1:v_end] - obj_pos_3d[0 : v_end - 1]) * 20.0
        obj_vel_valid[1:v_end] = True

    is_free_moving = obj_is_dyn[None, :] & (~gripper_contact) & (~grasped)
    # Full 4-slot (16-step / 800ms) contact-free supervision mask strictly within aligned prefix
    free_moving_4slot = np.zeros_like(is_free_moving)
    for t in range(max(0, min(T_len, valid_until) - 16)):
        free_moving_4slot[t] = is_free_moving[t : t + 17].all(axis=0)
    stage_id = compute_stage_labels(gripper_contact, grasped, obj_roles)

    ego_flow_dt1, ego_valid_dt1 = compute_robot_ego_flow_56(robot_bid_grid, robot_pw_grid, body_xpos_seq, body_xmat_seq, k_mp4, w2c, dt=1, valid_until=valid_until)
    ego_flow_dt4, ego_valid_dt4 = compute_robot_ego_flow_56(robot_bid_grid, robot_pw_grid, body_xpos_seq, body_xmat_seq, k_mp4, w2c, dt=4, valid_until=valid_until)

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
    )
    os.replace(tmp_npz, npz_out)

    ego_dt1_valid_px = int(ego_valid_dt1.sum())
    ego_dt4_valid_px = int(ego_valid_dt4.sum())
    ego_dt1_mean_rob = float(np.abs(ego_flow_dt1).mean(axis=1)[ego_valid_dt1].mean()) if ego_dt1_valid_px > 0 else None
    free_4slot_valid_windows = int(free_moving_4slot.any(axis=1).sum())
    tgt_vis_frames = int((target_mask_56 > 0).any(axis=(1, 2)).sum())
    rec_vis_frames = int((receptacle_mask_56 > 0).any(axis=(1, 2)).sum())
    tgt_vis_aligned_frames = int((target_mask_56[:v_end] > 0).any(axis=(1, 2)).sum())
    rec_vis_aligned_frames = int((receptacle_mask_56[:v_end] > 0).any(axis=(1, 2)).sum())
    meta = {
        "suite": suite,
        "episode_index": int(rec["episode_index"]),
        "item_id": item_id,
        "task_id": task_id,
        "route": route,
        "env_seed": 0,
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
        "free_4slot_valid_windows": free_4slot_valid_windows,
        "target_roi_visible_frames": tgt_vis_frames,
        "receptacle_roi_visible_frames": rec_vis_frames,
        "target_roi_visible_aligned_frames": tgt_vis_aligned_frames,
        "receptacle_roi_visible_aligned_frames": rec_vis_aligned_frames,
    }
    tmp_json = json_out.with_suffix(".tmp.json")
    tmp_json.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp_json, json_out)
    return meta


def worker_entry(args_tuple: tuple) -> list[dict[str, Any]]:
    worker_id, recs, inputs_npz_path, init_npz_path, dataset_root, out_ep_dir, overwrite = args_tuple
    ensure_no_dynamic_config()
    cfg_dir = Path("libero/libero/dynamic_configs").resolve()
    worker_cfg_dir = Path(f"/tmp/e022_cfg_w{worker_id}_{os.getpid()}")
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
    suites = {s: bdict[s]() for s in ("libero_spatial", "libero_object", "libero_goal", "libero_10")}
    inputs_npz = np.load(inputs_npz_path)
    init_npz = np.load(init_npz_path)

    metas: list[dict[str, Any]] = []
    for idx, rec in enumerate(recs):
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
        m = process_one_episode(
            rec, gt_states, gt_actions, init_st, item_tpl,
            cfg_dir, worker_cfg_dir, dataset_root, out_ep_dir, overwrite,
        )
        metas.append(m)
        if (idx + 1) % 10 == 0 or (idx + 1) == len(recs):
            print(f"[W{worker_id:02d}] {idx+1}/{len(recs)} last={item_id} aligned={m['aligned_ok']} f0={m['f0_pos_max_m']:.4f} mean={m['all_pos_mean_m']:.4f} ok={m['replay_success']}", flush=True)
    return metas


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, default=Path.home() / "project/VLA/LIBERO-Dynamic/runs/E006-asymmetric-dual-loop/data/fastwam_gripperfixed")
    parser.add_argument("--run-dir", type=Path, default=Path.home() / "project/VLA/LIBERO-Dynamic/runs/E022-physical-gt-dataset")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--limit-items", type=str, default="", help="Comma-separated item_ids for smoke test")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    records = json.loads((args.run_dir / "e022_1800_index.json").read_text(encoding="utf-8"))
    if args.limit_items.strip():
        want = {x.strip() for x in args.limit_items.split(",") if x.strip()}
        records = [r for r in records if r["item_id"] in want]
        assert len(records) == len(want), f"Matched {len(records)}/{len(want)} requested items"

    is_smoke = bool(args.limit_items.strip())
    inputs_npz_path = args.run_dir / "e022_1800_inputs.npz"
    init_npz_path = args.dataset_root / "static_init_states_69.npz"
    # Isolate smoke outputs from production episodes/ so full export never reuses stale smoke artifacts
    out_ep_dir = args.run_dir / ("smoke_episodes" if is_smoke else "episodes")
    out_ep_dir.mkdir(parents=True, exist_ok=True)

    n_workers = max(1, min(int(args.workers), len(records)))
    shards = [records[i::n_workers] for i in range(n_workers)]
    tasks = [(wid, sh, inputs_npz_path, init_npz_path, args.dataset_root, out_ep_dir, args.overwrite) for wid, sh in enumerate(shards)]

    if n_workers == 1:
        all_metas = worker_entry(tasks[0])
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=n_workers) as pool:
            nested = pool.map(worker_entry, tasks)
        all_metas = [m for sub in nested for m in sub]

    # Write manifest & summary
    all_metas.sort(key=lambda m: (m["suite"], m["episode_index"]))
    mf_name = "smoke_manifest.jsonl" if args.limit_items.strip() else "manifest.jsonl"
    sum_name = "smoke_summary.json" if args.limit_items.strip() else "summary.json"
    (args.run_dir / mf_name).write_text("\n".join(json.dumps(m, ensure_ascii=False) for m in all_metas) + "\n", encoding="utf-8")

    by_suite: dict[str, dict[str, Any]] = {}
    for s in ("libero_spatial", "libero_object", "libero_goal", "libero_10"):
        sm = [m for m in all_metas if m["suite"] == s]
        if not sm:
            continue
        by_suite[s] = {
            "n": len(sm),
            "aligned_ok": sum(1 for m in sm if m["aligned_ok"]),
            "replay_success": sum(1 for m in sm if m["replay_success"]),
            "strict_aligned_success": sum(1 for m in sm if m["strict_aligned_success"]),
            "f0_pos_max_m_p95": round(float(np.percentile([m["f0_pos_max_m"] for m in sm], 95)), 6),
            "all_pos_mean_m_median": round(float(np.median([m["all_pos_mean_m"] for m in sm])), 6),
            "usable_frame_ratio": round(float(sum(m["valid_until_frame"] for m in sm if m["aligned_ok"]) / max(1, sum(m["T"] for m in sm))), 4),
            "usable_strict_frame_ratio": round(float(sum(m["valid_until_frame"] for m in sm if m["strict_aligned_success"]) / max(1, sum(m["T"] for m in sm))), 4),
            "aligned_ego_dt1_valid_ep_count": sum(1 for m in sm if m["aligned_ok"] and m["ego_valid_dt1_pixels"] > 0),
            "aligned_ego_dt4_valid_ep_count": sum(1 for m in sm if m["aligned_ok"] and m["ego_valid_dt4_pixels"] > 0),
            "aligned_free_4slot_valid_ep_count": sum(1 for m in sm if m["aligned_ok"] and m["free_4slot_valid_windows"] > 0),
            "aligned_target_roi_visible_ep_count": sum(1 for m in sm if m["aligned_ok"] and m["target_roi_visible_aligned_frames"] > 0),
            "aligned_receptacle_roi_visible_ep_count": sum(1 for m in sm if m["aligned_ok"] and m["receptacle_roi_visible_aligned_frames"] > 0),
        }
    summary = {
        "total_episodes": len(all_metas),
        "total_frames": sum(m["T"] for m in all_metas),
        "aligned_ok": sum(1 for m in all_metas if m["aligned_ok"]),
        "replay_success": sum(1 for m in all_metas if m["replay_success"]),
        "strict_aligned_success": sum(1 for m in all_metas if m["strict_aligned_success"]),
        "usable_frame_ratio": round(float(sum(m["valid_until_frame"] for m in all_metas if m["aligned_ok"]) / max(1, sum(m["T"] for m in all_metas))), 4),
        "usable_strict_frame_ratio": round(float(sum(m["valid_until_frame"] for m in all_metas if m["strict_aligned_success"]) / max(1, sum(m["T"] for m in all_metas))), 4),
        "elapsed_sec": round(time.time() - t0, 1),
        "by_suite": by_suite,
    }
    (args.run_dir / sum_name).write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("SUMMARY:", json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
