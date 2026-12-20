"""独立导出 E023 224px 3D->2D 投影真值位移包（gt_pack v4），供 recalib_e023_224px_prior.py 使用。

相对 v3 的增量（保留 v3 供复核）：
- 禁止把绕轴旋转轴心静止或偏心原点落背景当作目标刚体运动标签：
  对 fixture_body_yaw_dynamic、fixture_body_translation_dynamic，以及当前帧原点落背景/不在合法源格的样本，
  仅从当前锚点帧 t 的真实分割掩码、真实深度图与合法源格交集（x14 in [0, 12], y14 in [0, 13], z > 0.05）上，
  用 cv2.distanceTransform 确定性选取最大内切圆中心像素（并列取最小 (y, x)，绝不使用未来帧选点）；
  读取该像素真实所属刚体 ID（关节子体严格用自身 body_xpos/body_xmat）与深度反投影至世界坐标，
  硬断言正投影误差 < 1e-3 px 后转为刚体局部坐标 p_local，逐帧刚体追踪同一点至 t-8/t-4/t/t+4k。
- 对表面追踪点同时执行像素分割归属与深度遮挡检查（real_depth + 0.02 >= z_proj），绝不用未来信息回填历史起点。
- 保留原 body_xpos 原点结果于 origin_gt_duv / origin_cell14 / origin_in_mask_at_anchor 单列诊断。
- 主字段完全兼容 e023_gt_pack_224px_v3 契约（gt_duv, gt_mask, visible_mask, free_motion_mask,
  cell14, cell14_tm4, cell14_tm8 无效值置 (-1,-1), hist_tm4_valid, hist_tm8_valid, meta）。
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import h5py
import mujoco
import numpy as np
import torch
from robosuite.utils import camera_utils as CU
from robosuite.utils.binding_utils import MjRenderContextOffscreen, MjSim

VLA = Path.home() / "project/VLA"
DEFAULT_RUN_ROOT = VLA / "LIBERO-Dynamic/runs/E023-forward-dynamic-collection"
DEFAULT_REPO = VLA / "LIBERO-Dynamic/worktrees/e022"
DEFAULT_TRAIN_JSONL = DEFAULT_RUN_ROOT / "sync_obs/split_v1/train.jsonl"
DEFAULT_VAL_JSONL = DEFAULT_RUN_ROOT / "sync_obs/split_v1/val.jsonl"

sys.path.insert(0, str(DEFAULT_RUN_ROOT / "deps"))
sys.path.insert(0, str(DEFAULT_REPO))
sys.path.insert(0, str(DEFAULT_REPO / "supplementary/data_generation/support"))
from render_dynamic_config_previews import movable_offset  # noqa: E402

IMG_SRC = 256.0
IMG_DST = 224.0
SCALE_224 = IMG_DST / IMG_SRC
CELL_SIZE_224 = IMG_DST / 14.0
MIN_DEPTH_M = 0.05
OCC_DEPTH_TOL_M = 0.02
SLOTS_K = (1, 2, 3, 4)
SLOT_STRIDE = 4
MIN_STEP = 8
SLOT_NAMES = ("s1_200ms", "s2_400ms", "s3_600ms", "s4_800ms")
ROBOT_BODY_PREFIXES = ("robot0_", "gripper0_")


def _build_valid_src_grid_256() -> np.ndarray:
    """仅依赖静态画布几何：标记 256x256 中映射到 224px 合法源格 (0<=x14<13, 0<=y14<14) 的像素。"""
    xs = (np.arange(256, dtype=np.float64) + 0.5) * SCALE_224 - 0.5
    ys = (np.arange(256, dtype=np.float64) + 0.5) * SCALE_224 - 0.5
    gx, gy = np.meshgrid(xs, ys)
    x14 = np.floor(gx / CELL_SIZE_224)
    y14 = np.floor(gy / CELL_SIZE_224)
    return (gx >= 0.0) & (gx < IMG_DST) & (gy >= 0.0) & (gy < IMG_DST) & (x14 >= 0) & (x14 < 13) & (y14 >= 0) & (y14 < 14)


VALID_SRC_GRID_256 = _build_valid_src_grid_256()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _validate_zero_leakage(tr_rows: list[dict[str, Any]], va_rows: list[dict[str, Any]]) -> None:
    tr_ids = {str(r["item_id"]) for r in tr_rows}
    va_ids = {str(r["item_id"]) for r in va_rows}
    tr_sgs = {str(r["source_group"]) for r in tr_rows}
    va_sgs = {str(r["source_group"]) for r in va_rows}
    if tr_ids & va_ids:
        raise ValueError(f"train/val 存在 item_id 泄漏：{sorted(tr_ids & va_ids)[:5]}")
    if tr_sgs & va_sgs:
        raise ValueError(f"train/val 存在 source_group 泄漏：{sorted(tr_sgs & va_sgs)[:5]}")
    tr_base = {i.split("__p", 1)[0] for i in tr_ids}
    va_base = {i.split("__p", 1)[0] for i in va_ids}
    if tr_base & va_base:
        raise ValueError(f"train/val 存在 __p 基础条件泄漏：{sorted(tr_base & va_base)[:5]}")


def get_flipped_camera_matrices(sim: MjSim, size: int = 256) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    k_cv = CU.get_camera_intrinsic_matrix(sim, "agentview", size, size).astype(np.float64)
    c2w = CU.get_camera_extrinsic_matrix(sim, "agentview").astype(np.float64)
    w2c = np.linalg.inv(c2w)
    k_flip = k_cv.copy()
    k_flip[0, 0] = -k_cv[0, 0]
    k_flip[0, 2] = float(size - 1) - k_cv[0, 2]
    return k_flip, w2c, c2w


def project_world_to_pixel(pts_w: np.ndarray, k_flip: np.ndarray, w2c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    p_cam = pts_w @ w2c[:3, :3].T + w2c[:3, 3]
    z = p_cam[..., 2]
    z_safe = np.where(np.abs(z) > 1e-6, z, 1e-6)
    uv_h = p_cam @ k_flip.T
    uv = np.stack([uv_h[..., 0] / z_safe, uv_h[..., 1] / z_safe], axis=-1)
    return uv, z


def uv256_to_uv224(uv_256: np.ndarray) -> np.ndarray:
    return (uv_256 + 0.5) * SCALE_224 - 0.5


def resolve_body_id(model: mujoco.MjModel, obj_cfg: dict[str, Any]) -> tuple[int, str]:
    name = str(obj_cfg.get("target_object_name") or obj_cfg.get("object_name") or "")
    candidates = [
        obj_cfg.get("target_body_name"),
        obj_cfg.get("body_name"),
        f"{name}_main" if name else None,
        name if name else None,
    ]
    for cand in candidates:
        if not cand:
            continue
        bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, str(cand)))
        if bid >= 0:
            return bid, str(cand)
    if name:
        for bid in range(model.nbody):
            bn = model.body(bid).name
            if bn.startswith(f"{name}_"):
                return int(bid), bn
    raise KeyError(f"无法解析目标刚体 body_id：{candidates}")


def _body_has_free_joint(model: mujoco.MjModel, bid: int) -> bool:
    jnum = int(model.body_jntnum[bid])
    jadr = int(model.body_jntadr[bid])
    return any(int(model.jnt_type[jadr + k]) == int(mujoco.mjtJoint.mjJNT_FREE) for k in range(jnum))


def _resolve_fixture_trans_list(task_cfg: dict[str, Any], model: mujoco.MjModel) -> list[dict[str, Any]]:
    raw_list = list(task_cfg.get("target_objects") or [task_cfg])
    out = []
    seen_bids: set[int] = set()
    for tc in raw_list:
        if str(tc.get("dynamic_role") or "") == "fixture_body_translation_dynamic":
            bid, bname = resolve_body_id(model, tc)
            if bid not in seen_bids:
                seen_bids.add(bid)
                out.append({"body_id": bid, "body_name": bname, "base_pos": model.body_pos[bid].copy(), "motion": tc["motion"]})
    if not out and str(task_cfg.get("dynamic_role") or "") == "fixture_body_translation_dynamic":
        bid, bname = resolve_body_id(model, task_cfg)
        out.append({"body_id": bid, "body_name": bname, "base_pos": model.body_pos[bid].copy(), "motion": task_cfg["motion"]})
    return out


def _resolve_target_entries(
    task_cfg: dict[str, Any],
    model: mujoco.MjModel,
    fix_bids: set[int],
    primary_only: bool,
) -> list[dict[str, Any]]:
    raw_list = list(task_cfg.get("target_objects") or [])
    primary_name = str(task_cfg.get("target_object_name") or "")
    if not raw_list:
        raw_list = [task_cfg]
    entries = []
    seen_bids: set[int] = set()
    for tc in raw_list:
        tname = str(tc.get("target_object_name") or tc.get("object_name") or primary_name)
        if primary_only and tname != primary_name:
            continue
        bid, bname = resolve_body_id(model, tc)
        if bid in seen_bids:
            continue
        seen_bids.add(bid)
        explicit_role = tc.get("dynamic_role")
        if explicit_role:
            role = str(explicit_role)
        elif bid in fix_bids:
            role = "fixture_body_translation_dynamic"
        elif _body_has_free_joint(model, bid):
            role = "target_object_dynamic"
        else:
            role = str(task_cfg.get("dynamic_role") or "target_object_dynamic")
        entries.append({
            "target_name": tname,
            "body_id": bid,
            "body_name": bname,
            "dynamic_role": role,
            "is_primary": tname == primary_name,
            "is_fixture_translation": role == "fixture_body_translation_dynamic",
            "is_fixture_yaw": role == "fixture_body_yaw_dynamic",
        })
    if not entries:
        raise ValueError(f"未能解析出任何目标物体（primary_only={primary_only}, primary={primary_name!r}）")
    return entries


def _load_sync90_fixture_events(item_dir: Path, model: mujoco.MjModel) -> dict[int, list[dict[str, Any]]]:
    logs = sorted((item_dir / "libero_dynamic_logs").glob("*.json"))
    if len(logs) != 1:
        raise ValueError(f"{item_dir} 期望恰好 1 份 libero_dynamic_logs/*.json，实得 {[p.name for p in logs]}")
    raw = json.loads(logs[0].read_text(encoding="utf-8"))
    events = raw["episodes"][0]["events"]
    by_bid: dict[int, list[dict[str, Any]]] = {}
    for ev in events:
        if ev.get("mode") != "fixture_body_pose":
            continue
        bname = str(ev["target_body_name"])
        bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname))
        if bid < 0:
            raise KeyError(f"{logs[0]} 引用未知刚体：{bname}")
        by_bid.setdefault(bid, []).append(ev)
    if not by_bid:
        raise ValueError(f"{logs[0]} 未找到任何 mode=='fixture_body_pose' 事件。")
    for bid in by_bid:
        by_bid[bid].sort(key=lambda e: int(e["step_idx"]))
    return by_bid


def _body_geoms_subtree(model: mujoco.MjModel, root_bid: int) -> list[int]:
    children: dict[int, list[int]] = {}
    for bid in range(model.nbody):
        pid = int(model.body_parentid[bid])
        if pid != bid:
            children.setdefault(pid, []).append(bid)
    bids = {root_bid}
    stack = [root_bid]
    while stack:
        cur = stack.pop()
        for ch in children.get(cur, []):
            if ch not in bids:
                bids.add(ch)
                stack.append(ch)
    return [gid for gid in range(model.ngeom) if int(model.geom_bodyid[gid]) in bids]


def _robot_geom_sets(model: mujoco.MjModel) -> tuple[set[int], set[int], set[int]]:
    robot_gids, left_gids, right_gids = set(), set(), set()
    for gid in range(model.ngeom):
        bname = model.body(int(model.geom_bodyid[gid])).name
        if bname.startswith(ROBOT_BODY_PREFIXES):
            robot_gids.add(gid)
            bl = bname.lower()
            if "leftfinger" in bl or "finger_joint1" in bl:
                left_gids.add(gid)
            elif "rightfinger" in bl or "finger_joint2" in bl:
                right_gids.add(gid)
    if not robot_gids:
        raise RuntimeError("模型中未找到任何 robot0_/gripper0_ 几何体。")
    return robot_gids, left_gids, right_gids


def _select_surface_dt_point(
    m_obj: np.ndarray,
    gmap: np.ndarray,
    d_real: np.ndarray,
    model: mujoco.MjModel,
    k_flip: np.ndarray,
    k_flip_inv: np.ndarray,
    c2w: np.ndarray,
    w2c: np.ndarray,
    body_xpos_t: np.ndarray,
    body_xmat_t: np.ndarray,
) -> tuple[int, np.ndarray, float, int, int, float] | None:
    """仅从当前帧 t 的可见掩码、真实深度与合法源格交集确定性选出最大内切圆中心点。"""
    m_valid = (m_obj & VALID_SRC_GRID_256 & (d_real > MIN_DEPTH_M)).astype(np.uint8)
    if not m_valid.any():
        return None
    dist = cv2.distanceTransform(m_valid, cv2.DIST_L2, 5)
    best = float(dist.max())
    ys, xs = np.where(dist == best)
    # 并列按最小 (y, x) 确定性打破平局
    ry, rx = int(ys[0]), int(xs[0])
    gid = int(gmap[ry, rx])
    ref_bid = int(model.geom_bodyid[gid])
    z_m = float(d_real[ry, rx])
    p_cam = k_flip_inv @ np.array([float(rx), float(ry), 1.0], dtype=np.float64) * z_m
    p_w = c2w[:3, :3] @ p_cam + c2w[:3, 3]
    uv_re, _ = project_world_to_pixel(p_w[None], k_flip, w2c)
    reproj_err = float(np.hypot(uv_re[0, 0] - rx, uv_re[0, 1] - ry))
    if reproj_err >= 1e-3:
        raise RuntimeError(f"表面代表点正投影误差过大：{reproj_err:.6e} px")
    p_local = body_xmat_t[ref_bid].T @ (p_w - body_xpos_t[ref_bid])
    return ref_bid, p_local, reproj_err, ry, rx, best


def _extract_episode(
    row: dict[str, Any],
    run_root: Path,
    *,
    sample_stride: int,
    primary_only: bool,
    verify_projection: bool,
) -> tuple[list[dict[str, Any]], Counter[str], dict[str, Any] | None]:
    key = str(row["item_id"])
    route = str(row["dynamic_eval_route"])
    is_sync90 = route == "env_wrapper"
    src_dir = run_root / "official_manifest_grid" / key
    task_cfg = json.loads((src_dir / "items.json").read_text(encoding="utf-8"))[0]["task_cfg"]
    h5_path = Path(row["hdf5_path"])
    man, = [json.loads(l) for l in (h5_path.parent / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    p_sec = float(man["dynamic_config"]["augmentation"].get("phase_offset_seconds", 0.0) or 0.0)
    p_steps = int(round(p_sec / 0.05))

    with h5py.File(h5_path, "r") as f:
        g, = f["data"].values()
        model = mujoco.MjModel.from_xml_string(g.attrs["model_file"])
        joint_states = np.asarray(g["obs/joint_states"][:], dtype=np.float64)
        rgbs = np.asarray(g["obs/agentview_rgb"][:], dtype=np.uint8) if verify_projection else None
        if is_sync90:
            with np.load(row["roi_path"], allow_pickle=False) as roi:
                states = np.asarray(roi["sensor_states"][:], dtype=np.float64)
        else:
            states = np.asarray(g["states"][:], dtype=np.float64)
        np.testing.assert_array_equal(states[:, 1:8], joint_states)

    T = int(row["steps"])
    if states.shape != (T, 1 + model.nq + model.nv):
        raise ValueError(f"{key} states 形状异常：{states.shape}, 期望 {(T, 1 + model.nq + model.nv)}")
    if T <= MIN_STEP + SLOT_STRIDE * max(SLOTS_K):
        return [], Counter({"episode_too_short": 1}), None

    if is_sync90:
        sync_events_by_bid = _load_sync90_fixture_events(h5_path.parent, model)
        fix_list = []
        fix_bids = set(sync_events_by_bid.keys())
        restored_names = [model.body(b).name for b in sorted(fix_bids)]
        state_source = "sync90_sensor_states_plus_fixture_body_pose_events"
    else:
        sync_events_by_bid = {}
        fix_list = _resolve_fixture_trans_list(task_cfg, model)
        dt = float(model.opt.timestep)
        for fx in fix_list:
            fx["off_p"] = movable_offset(fx["motion"], max(0.0, p_steps * 0.05 - dt)) if p_steps > 0 else np.zeros(3)
        fix_bids = {fx["body_id"] for fx in fix_list}
        restored_names = [fx["body_name"] for fx in fix_list]
        state_source = "preview_hdf5_states_plus_kdt1_body_pos" if fix_list else "preview_hdf5_states"

    entries = _resolve_target_entries(task_cfg, model, fix_bids, primary_only=primary_only)
    robot_gids, left_gids, right_gids = _robot_geom_sets(model)
    obj_geom_sets = [set(_body_geoms_subtree(model, e["body_id"])) for e in entries]
    obj_geom_arrays = [np.asarray(sorted(gs), dtype=np.int32) for gs in obj_geom_sets]
    gid_to_obj: dict[int, list[int]] = {}
    for j, gs in enumerate(obj_geom_sets):
        for gid in gs:
            gid_to_obj.setdefault(gid, []).append(j)

    sim = MjSim(model)
    ctx = MjRenderContextOffscreen(sim, device_id=-1)
    ctx.vopt.geomgroup[:2] = [0, 1]

    M = len(entries)
    bids = np.array([e["body_id"] for e in entries], dtype=np.int64)
    body_xpos_seq = np.empty((T, model.nbody, 3), dtype=np.float64)
    body_xmat_seq = np.empty((T, model.nbody, 3, 3), dtype=np.float64)
    k_flip_seq = np.empty((T, 3, 3), dtype=np.float64)
    w2c_seq = np.empty((T, 4, 4), dtype=np.float64)
    c2w_seq = np.empty((T, 4, 4), dtype=np.float64)
    seg_type_seq = np.empty((T, 256, 256), dtype=np.int8)
    seg_gid_seq = np.empty((T, 256, 256), dtype=np.int16)
    depth_map_seq = np.empty((T, 256, 256), dtype=np.float32)

    orig_uv256_seq = np.empty((T, M, 2), dtype=np.float64)
    orig_uv224_seq = np.empty((T, M, 2), dtype=np.float64)
    orig_depth_seq = np.empty((T, M), dtype=np.float64)
    mask_pixels_seq = np.zeros((T, M), dtype=np.int32)
    orig_in_mask_seq = np.zeros((T, M), dtype=bool)
    robot_contact_seq = np.zeros((T, M), dtype=bool)
    bilateral_contact_seq = np.zeros((T, M), dtype=bool)

    dt = float(model.opt.timestep)
    ev_ptr = {bid: -1 for bid in sync_events_by_bid}
    uv224_direct_max_diff = 0.0
    rgb_maes: list[float] = []
    check_ts = {0, T // 2, T - 1}
    mask_check: dict[str, list[dict[str, Any]]] = {e["body_name"]: [] for e in entries}

    for t in range(T):
        if is_sync90:
            for bid, evs in sync_events_by_bid.items():
                while ev_ptr[bid] + 1 < len(evs) and int(evs[ev_ptr[bid] + 1]["step_idx"]) <= t:
                    ev_ptr[bid] += 1
                if ev_ptr[bid] < 0:
                    ev = evs[0]
                    sim.model.body_pos[bid] = np.asarray(ev["before_body_pos"], dtype=np.float64)
                    sim.model.body_quat[bid] = np.asarray(ev["before_body_quat"], dtype=np.float64)
                else:
                    ev = evs[ev_ptr[bid]]
                    sim.model.body_pos[bid] = np.asarray(ev["after_body_pos"], dtype=np.float64)
                    sim.model.body_quat[bid] = np.asarray(ev["after_body_quat"], dtype=np.float64)
        else:
            for fx in fix_list:
                sim.model.body_pos[fx["body_id"]] = (
                    fx["base_pos"] + movable_offset(fx["motion"], (p_steps + t + 1) * 0.05 - dt) - fx["off_p"]
                )
        sim.set_state_from_flattened(states[t])
        sim.forward()

        k256, w2c, c2w = get_flipped_camera_matrices(sim, 256)
        body_xpos_seq[t] = sim.data.body_xpos
        body_xmat_seq[t] = sim.data.body_xmat.reshape(model.nbody, 3, 3)
        k_flip_seq[t] = k256
        w2c_seq[t] = w2c
        c2w_seq[t] = c2w

        pts_w = body_xpos_seq[t, bids]
        uv256, dep = project_world_to_pixel(pts_w, k256, w2c)
        orig_uv256_seq[t] = uv256
        orig_uv224_seq[t] = uv256_to_uv224(uv256)
        orig_depth_seq[t] = dep

        # 真实物理接触判定：仅 robot0_/gripper0_ 与目标子树接触
        left_hit = np.zeros(M, dtype=bool)
        right_hit = np.zeros(M, dtype=bool)
        for c_idx in range(int(sim.data.ncon)):
            con = sim.data.contact[c_idx]
            g1, g2 = int(con.geom1), int(con.geom2)
            if g1 in robot_gids and g2 in gid_to_obj:
                for mj in gid_to_obj[g2]:
                    robot_contact_seq[t, mj] = True
                    if g1 in left_gids:
                        left_hit[mj] = True
                    if g1 in right_gids:
                        right_hit[mj] = True
            elif g2 in robot_gids and g1 in gid_to_obj:
                for mj in gid_to_obj[g1]:
                    robot_contact_seq[t, mj] = True
                    if g2 in left_gids:
                        left_hit[mj] = True
                    if g2 in right_gids:
                        right_hit[mj] = True
        bilateral_contact_seq[t] = left_hit & right_hit

        seg = sim.render(256, 256, camera_name="agentview", segmentation=True)[::-1, ::-1]
        _, d_gl = sim.render(256, 256, camera_name="agentview", depth=True)
        d_real = CU.get_real_depth_map(sim, d_gl[::-1, ::-1])
        if d_real.ndim == 3:
            d_real = d_real[..., 0]
        seg_type_seq[t] = seg[..., 0].astype(np.int8)
        seg_gid_seq[t] = seg[..., 1].astype(np.int16)
        depth_map_seq[t] = d_real.astype(np.float32)

        is_geom = seg_type_seq[t] == 5
        gmap = seg_gid_seq[t]
        for j in range(M):
            m = is_geom & np.isin(gmap, obj_geom_arrays[j])
            mpix = int(m.sum())
            mask_pixels_seq[t, j] = mpix
            ry, rx = int(round(uv256[j, 1])), int(round(uv256[j, 0]))
            in_m = bool(0 <= ry < 256 and 0 <= rx < 256 and m[ry, rx])
            orig_in_mask_seq[t, j] = in_m

            if verify_projection and t in check_ts:
                if mpix > 0:
                    ys, xs = np.where(m)
                    cy, cx = float(ys.mean()), float(xs.mean())
                    dist_c = float(np.hypot(uv256[j, 0] - cx, uv256[j, 1] - cy))
                    inside_bbox = bool(ys.min() - 2 <= uv256[j, 1] <= ys.max() + 2 and xs.min() - 2 <= uv256[j, 0] <= xs.max() + 2)
                else:
                    cx = cy = dist_c = -1.0
                    inside_bbox = False
                mask_check[entries[j]["body_name"]].append({
                    "t": int(t),
                    "origin_proj_256": [round(float(uv256[j, 0]), 2), round(float(uv256[j, 1]), 2)],
                    "mask_centroid_256": [round(cx, 2), round(cy, 2)],
                    "origin_dist_to_centroid_px": round(dist_c, 2),
                    "origin_in_mask": in_m,
                    "origin_in_bbox_pad2": inside_bbox,
                    "mask_pixels": mpix,
                    "origin_depth_m": round(float(dep[j]), 4),
                    "robot_contact": bool(robot_contact_seq[t, j]),
                    "bilateral_contact": bool(bilateral_contact_seq[t, j]),
                })

        if verify_projection and t in check_ts:
            k224, _, _ = get_flipped_camera_matrices(sim, 224)
            uv224_dir, _ = project_world_to_pixel(pts_w, k224, w2c)
            uv224_direct_max_diff = max(uv224_direct_max_diff, float(np.abs(orig_uv224_seq[t] - uv224_dir).max()))
            ren = sim.render(256, 256, camera_name="agentview")[::-1, ::-1]
            rgb_maes.append(float(cv2.absdiff(ren, rgbs[t]).mean()))

    del ctx
    sim.free()

    first_rc = []
    first_bc = []
    for j in range(M):
        rc_idx = np.where(robot_contact_seq[:, j])[0]
        bc_idx = np.where(bilateral_contact_seq[:, j])[0]
        first_rc.append(int(rc_idx[0]) if rc_idx.size else None)
        first_bc.append(int(bc_idx[0]) if bc_idx.size else None)

    def _point_obs_at(tau: int, ref_bid: int, p_local: np.ndarray | None, j: int, use_surface_occ: bool):
        if p_local is None:
            pw = body_xpos_seq[tau, ref_bid]
            uv256 = orig_uv256_seq[tau, j]
            z = float(orig_depth_seq[tau, j])
        else:
            pw = body_xpos_seq[tau, ref_bid] + body_xmat_seq[tau, ref_bid] @ p_local
            uv_a, z_a = project_world_to_pixel(pw[None], k_flip_seq[tau], w2c_seq[tau])
            uv256 = uv_a[0]
            z = float(z_a[0])
        uv224 = uv256_to_uv224(uv256)
        u224, v224 = float(uv224[0]), float(uv224[1])
        in_proj = bool(np.isfinite(u224) and np.isfinite(v224) and np.isfinite(z) and z > MIN_DEPTH_M and 0.0 <= u224 < IMG_DST and 0.0 <= v224 < IMG_DST)
        if not in_proj:
            return pw, uv256, uv224, z, False, False, -1, -1
        x14, y14 = int(np.floor(u224 / CELL_SIZE_224)), int(np.floor(v224 / CELL_SIZE_224))
        if use_surface_occ:
            rx = int(np.clip(round(float(uv256[0])), 0, 255))
            ry = int(np.clip(round(float(uv256[1])), 0, 255))
            in_sub = bool(seg_type_seq[tau, ry, rx] == 5 and int(seg_gid_seq[tau, ry, rx]) in obj_geom_sets[j])
            z_ren = float(depth_map_seq[tau, ry, rx])
            is_vis = in_sub and (z_ren + OCC_DEPTH_TOL_M >= z)
        else:
            is_vis = int(mask_pixels_seq[tau, j]) > 0
        return pw, uv256, uv224, z, True, is_vis, y14, x14

    records: list[dict[str, Any]] = []
    skips: Counter[str] = Counter()
    max_step = T - 1 - SLOT_STRIDE * max(SLOTS_K)

    for j, e in enumerate(entries):
        for t in range(MIN_STEP, max_step + 1, sample_stride):
            # 1) 计算原 body_xpos 结果（仅作 origin_* 单列诊断，及判断原点是否在掩码与合法源格内）
            ou0, ov0, od0 = float(orig_uv224_seq[t, j, 0]), float(orig_uv224_seq[t, j, 1]), float(orig_depth_seq[t, j])
            ox14 = int(np.floor(ou0 / CELL_SIZE_224)) if np.isfinite(ou0) else -1
            oy14 = int(np.floor(ov0 / CELL_SIZE_224)) if np.isfinite(ov0) else -1
            orig_valid_cell = bool(
                np.isfinite(ou0) and np.isfinite(ov0) and np.isfinite(od0) and od0 > MIN_DEPTH_M
                and 0.0 <= ou0 < IMG_DST and 0.0 <= ov0 < IMG_DST
                and 0 <= oy14 < 14 and 0 <= ox14 < 13
            )
            origin_cell14 = (oy14, ox14) if orig_valid_cell else (-1, -1)
            origin_in_m = bool(orig_in_mask_seq[t, j])

            origin_duv = np.zeros((4, 2), dtype=np.float32)
            for s_idx, k in enumerate(SLOTS_K):
                tf = t + SLOT_STRIDE * k
                ouf, ovf, odf = float(orig_uv224_seq[tf, j, 0]), float(orig_uv224_seq[tf, j, 1]), float(orig_depth_seq[tf, j])
                if orig_valid_cell and np.isfinite(ouf) and np.isfinite(ovf) and np.isfinite(odf) and odf > MIN_DEPTH_M:
                    origin_duv[s_idx, 0] = ouf - ou0
                    origin_duv[s_idx, 1] = ovf - ov0

            # 2) 确定当前锚点帧 t 的追踪代表点（严禁用未来帧选点！）
            need_surface = bool(e["is_fixture_yaw"] or e["is_fixture_translation"] or (not origin_in_m) or (not orig_valid_cell))
            if need_surface:
                m_obj = (seg_type_seq[t] == 5) & np.isin(seg_gid_seq[t], obj_geom_arrays[j])
                picked = _select_surface_dt_point(
                    m_obj,
                    seg_gid_seq[t],
                    depth_map_seq[t],
                    model,
                    k_flip_seq[t],
                    np.linalg.inv(k_flip_seq[t]),
                    c2w_seq[t],
                    w2c_seq[t],
                    body_xpos_seq[t],
                    body_xmat_seq[t],
                )
                if picked is None:
                    skips["no_visible_surface_in_valid_src_grid"] += 1
                    continue
                ref_bid, p_local, reproj_err, sel_ry, sel_rx, dt_dist = picked
                point_source = "surface_dt_center"
                visibility_mode = "tracked_pixel_seg_and_depth"
                use_surface_occ = True
                anchor_in_m = True
            else:
                ref_bid = e["body_id"]
                p_local = None
                reproj_err = 0.0
                sel_ry = int(round(float(orig_uv256_seq[t, j, 1])))
                sel_rx = int(round(float(orig_uv256_seq[t, j, 0])))
                dt_dist = -1.0
                point_source = "body_origin"
                visibility_mode = "origin_subtree_mask_nonzero"
                use_surface_occ = False
                anchor_in_m = origin_in_m

            pw0, uv256_0, uv224_0, d0, in_p0, vis0, y14, x14 = _point_obs_at(t, ref_bid, p_local, j, use_surface_occ)
            if not in_p0:
                skips["anchor_invalid_depth_or_oob"] += 1
                continue
            if x14 == 13:
                skips["anchor_in_seam_col_x14_13"] += 1
                continue
            if not (0 <= y14 < 14 and 0 <= x14 < 13):
                skips["anchor_cell14_oob"] += 1
                continue

            u0, v0 = float(uv224_0[0]), float(uv224_0[1])
            t_m4, t_m8 = t - 4, t - 8
            _, _, uv224_m4, d_m4, in_p4, vis4, ry4, rx4 = _point_obs_at(t_m4, ref_bid, p_local, j, use_surface_occ)
            _, _, uv224_m8, d_m8, in_p8, vis8, ry8, rx8 = _point_obs_at(t_m8, ref_bid, p_local, j, use_surface_occ)
            hist_tm4_valid = bool(in_p4 and vis4 and 0 <= ry4 < 14 and 0 <= rx4 < 13)
            hist_tm8_valid = bool(in_p8 and vis8 and 0 <= ry8 < 14 and 0 <= rx8 < 13)
            cell14_m4 = (ry4, rx4) if hist_tm4_valid else (-1, -1)
            cell14_m8 = (ry8, rx8) if hist_tm8_valid else (-1, -1)

            duv = np.zeros((4, 2), dtype=np.float32)
            proj_m = np.zeros((4,), dtype=np.float32)
            vis_m = np.zeros((4,), dtype=np.float32)
            free_m = np.zeros((4,), dtype=np.float32)
            free_fut_m = np.zeros((4,), dtype=np.float32)
            gt_m = np.zeros((4,), dtype=np.float32)
            strict_lag_m = np.zeros((4,), dtype=np.float32)

            for s_idx, k in enumerate(SLOTS_K):
                tf = t + SLOT_STRIDE * k
                _, _, uv224_f, df, in_pf, visf, _, _ = _point_obs_at(tf, ref_bid, p_local, j, use_surface_occ)
                if not in_pf:
                    continue
                duv[s_idx, 0] = float(uv224_f[0]) - u0
                duv[s_idx, 1] = float(uv224_f[1]) - v0
                proj_m[s_idx] = 1.0
                is_vis = vis0 and visf
                if is_vis:
                    vis_m[s_idx] = 1.0
                is_free = not bool(robot_contact_seq[t_m8 : tf + 1, j].any())
                is_free_fut = not bool(robot_contact_seq[t : tf + 1, j].any())
                if is_free:
                    free_m[s_idx] = 1.0
                if is_free_fut:
                    free_fut_m[s_idx] = 1.0
                if is_vis and is_free:
                    gt_m[s_idx] = 1.0
                    if hist_tm4_valid and hist_tm8_valid:
                        strict_lag_m[s_idx] = 1.0

            if not proj_m.any():
                skips["all_future_slots_oob"] += 1
                continue

            records.append({
                "gt_duv": duv,
                "gt_mask": gt_m,
                "gt_mask_strict_hist_lagrangian": strict_lag_m,
                "proj_mask": proj_m,
                "visible_mask": vis_m,
                "free_motion_mask": free_m,
                "free_motion_future_only_mask": free_fut_m,
                "cell14": (y14, x14),
                "cell14_tm4": cell14_m4,
                "cell14_tm8": cell14_m8,
                "hist_tm4_valid": hist_tm4_valid,
                "hist_tm8_valid": hist_tm8_valid,
                "in_mask_at_anchor": anchor_in_m,
                "mask_pixels_at_anchor": int(mask_pixels_seq[t, j]),
                "origin_gt_duv": origin_duv,
                "origin_cell14": origin_cell14,
                "origin_in_mask_at_anchor": origin_in_m,
                "meta": {
                    "item_id": key,
                    "suite": str(row["suite"]),
                    "subset": str(row["subset"]),
                    "split": str(row["split"]),
                    "source_group": str(row["source_group"]),
                    "dynamic_eval_route": route,
                    "state_source": state_source,
                    "dynamic_role": e["dynamic_role"],
                    "target_name": e["target_name"],
                    "body_name": e["body_name"],
                    "ref_body_name": model.body(ref_bid).name,
                    "point_source": point_source,
                    "visibility_mode": visibility_mode,
                    "surface_dt_dist_px": round(dt_dist, 3),
                    "surface_reproj_err_px": round(reproj_err, 6),
                    "is_primary": e["is_primary"],
                    "is_fixture_translation": e["is_fixture_translation"],
                    "is_fixture_yaw": e["is_fixture_yaw"],
                    "control_step": int(t),
                    "step": int(t),
                    "first_robot_contact_step": first_rc[j],
                    "first_bilateral_contact_step": first_bc[j],
                    "anchor_uv256": [round(float(uv256_0[0]), 3), round(float(uv256_0[1]), 3)],
                    "anchor_uv224": [round(u0, 3), round(v0, 3)],
                    "anchor_depth_m": round(d0, 4),
                    "anchor_pos3d": [round(float(x), 5) for x in pw0],
                    "hist_tm4_uv224": [round(float(uv224_m4[0]), 3), round(float(uv224_m4[1]), 3)],
                    "hist_tm8_uv224": [round(float(uv224_m8[0]), 3), round(float(uv224_m8[1]), 3)],
                    "p_local": [round(float(x), 5) for x in p_local] if p_local is not None else [0.0, 0.0, 0.0],
                    "selected_px_256": [sel_rx, sel_ry],
                },
            })

    verif = None
    if verify_projection:
        verif = {
            "item_id": key,
            "subset": str(row["subset"]),
            "split": str(row["split"]),
            "dynamic_eval_route": route,
            "state_source": state_source,
            "dynamic_role": str(row["dynamic_role"]),
            "fixture_bodies_restored": restored_names,
            "p_steps": p_steps,
            "steps": T,
            "rgb_mae_t0_mid_end": [round(x, 4) for x in rgb_maes],
            "uv224_vs_k224_max_diff_px": round(uv224_direct_max_diff, 4),
            "first_robot_contact_step": {entries[j]["body_name"]: first_rc[j] for j in range(M)},
            "first_bilateral_contact_step": {entries[j]["body_name"]: first_bc[j] for j in range(M)},
            "mask_check": mask_check,
            "exported_samples": len(records),
            "skipped": dict(skips),
        }
    return records, skips, verif


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-jsonl", type=Path, default=DEFAULT_TRAIN_JSONL)
    p.add_argument("--val-jsonl", type=Path, default=DEFAULT_VAL_JSONL)
    p.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    p.add_argument("--out-pt", type=Path, required=True)
    p.add_argument("--out-report", type=Path, required=True)
    p.add_argument("--item-ids", nargs="*", default=None)
    p.add_argument("--sample-stride", type=int, default=4)
    p.add_argument("--primary-only", action="store_true")
    p.add_argument("--verify-projection", action="store_true")
    args = p.parse_args()

    out_pt = args.out_pt.resolve()
    out_report = args.out_report.resolve()
    if out_pt.exists():
        raise FileExistsError(f"拒绝覆盖已有产物：{out_pt}")
    if out_report.exists():
        raise FileExistsError(f"拒绝覆盖已有报告：{out_report}")

    tr_rows = _read_jsonl(args.train_jsonl.resolve(strict=True))
    va_rows = _read_jsonl(args.val_jsonl.resolve(strict=True))
    _validate_zero_leakage(tr_rows, va_rows)

    all_rows = tr_rows + va_rows
    if args.item_ids:
        want = set(args.item_ids)
        all_rows = [r for r in all_rows if r["item_id"] in want]
        found = {r["item_id"] for r in all_rows}
        if found != want:
            raise ValueError(f"未在 split_v1 中找到指定 item_id：{sorted(want - found)}")

    records: list[dict[str, Any]] = []
    total_skips: Counter[str] = Counter()
    verifications: list[dict[str, Any]] = []

    for row in all_rows:
        recs, skips, verif = _extract_episode(
            row,
            args.run_root.resolve(strict=True),
            sample_stride=args.sample_stride,
            primary_only=args.primary_only,
            verify_projection=args.verify_projection,
        )
        records.extend(recs)
        total_skips.update(skips)
        if verif is not None:
            verifications.append(verif)
            print(f"[verify] {verif['item_id']} ({verif['state_source']}) rgb_mae={verif['rgb_mae_t0_mid_end']} uv224_diff={verif['uv224_vs_k224_max_diff_px']} first_rc={verif['first_robot_contact_step']} samples={verif['exported_samples']} skips={verif['skipped']}", flush=True)

    if not records:
        raise RuntimeError("未导出任何有效 224px gt_pack 样本。")

    gt_duv = torch.from_numpy(np.stack([r["gt_duv"] for r in records], axis=0)).float()
    gt_mask = torch.from_numpy(np.stack([r["gt_mask"] for r in records], axis=0)).float()
    strict_lag = torch.from_numpy(np.stack([r["gt_mask_strict_hist_lagrangian"] for r in records], axis=0)).float()
    proj_mask = torch.from_numpy(np.stack([r["proj_mask"] for r in records], axis=0)).float()
    visible_mask = torch.from_numpy(np.stack([r["visible_mask"] for r in records], axis=0)).float()
    free_mask = torch.from_numpy(np.stack([r["free_motion_mask"] for r in records], axis=0)).float()
    free_fut_mask = torch.from_numpy(np.stack([r["free_motion_future_only_mask"] for r in records], axis=0)).float()
    cell14 = np.asarray([r["cell14"] for r in records], dtype=np.int64)
    cell14_tm4 = np.asarray([r["cell14_tm4"] for r in records], dtype=np.int64)
    cell14_tm8 = np.asarray([r["cell14_tm8"] for r in records], dtype=np.int64)
    hist_tm4_valid = np.asarray([r["hist_tm4_valid"] for r in records], dtype=bool)
    hist_tm8_valid = np.asarray([r["hist_tm8_valid"] for r in records], dtype=bool)
    in_mask_anchor = np.asarray([r["in_mask_at_anchor"] for r in records], dtype=bool)
    mask_px_anchor = np.asarray([r["mask_pixels_at_anchor"] for r in records], dtype=np.int32)
    origin_gt_duv = torch.from_numpy(np.stack([r["origin_gt_duv"] for r in records], axis=0)).float()
    origin_cell14 = np.asarray([r["origin_cell14"] for r in records], dtype=np.int64)
    origin_in_mask_anchor = np.asarray([r["origin_in_mask_at_anchor"] for r in records], dtype=bool)
    meta = [r["meta"] for r in records]

    assert cell14.dtype == cell14_tm4.dtype == cell14_tm8.dtype == origin_cell14.dtype == np.int64
    assert cell14.shape == cell14_tm4.shape == cell14_tm8.shape == origin_cell14.shape == (len(meta), 2)
    assert ((cell14[:, 0] >= 0) & (cell14[:, 0] < 14) & (cell14[:, 1] >= 0) & (cell14[:, 1] < 13)).all()
    assert ((cell14_tm4[~hist_tm4_valid] < 0).all()) and ((cell14_tm8[~hist_tm8_valid] < 0).all())
    assert visible_mask.shape == free_mask.shape == gt_mask.shape == (len(meta), 4)

    tr_m = [m for m in meta if m["split"] == "train"]
    va_m = [m for m in meta if m["split"] == "val"]
    if {m["source_group"] for m in tr_m} & {m["source_group"] for m in va_m}:
        raise RuntimeError("导出样本存在跨折 source_group 泄漏。")

    pack = {
        "schema_version": "e023_gt_pack_224px_v4",
        "pixel_units": 224,
        "calibration_sampling_policy": "formal_fit_uses_fixed_cell14; cell14_tm4/cell14_tm8_and_origin_*_are_diagnostic_only",
        "surface_point_policy": "For fixture yaw/translation or off-mask/invalid-cell origin, pick deterministic distanceTransform center on current frame t visible mask intersected with valid src grid (x14<13, d>0.05m), unproject via K_flip+real_depth, assert reproj_err<1e-3px, track exact ref_body local point across [t-8, t+4k]; no future frame used.",
        "projection_formula": "K_flip(u_cv->255-u_cv) + uv224=(uv256+0.5)*(224/256)-0.5; cell14=(floor(v224/16), floor(u224/16)); x14<13; invalid=(-1,-1)",
        "slot_offsets_steps": [4, 8, 12, 16],
        "slot_names": list(SLOT_NAMES),
        "hist_flow_convention": "exo_14[t-4] is forward flow t-4->t (origin cell14_tm4); exo_14[t-8] is forward flow t-8->t-4 (origin cell14_tm8); invalid hist cells set to (-1,-1), no future fallback/clamping.",
        "free_motion_definition": "No MuJoCo contact between robot0_/gripper0_ geoms and target body subtree geoms over closed interval [t-8, t+4k]; table/floor/platform/mount0 excluded.",
        "visibility_definition": "For body_origin: target subtree mask_pixels>0 at t and t+4k. For surface_dt_center: exact tracked pixel belongs to target subtree AND real_depth + 0.02m >= z_proj.",
        "sync90_recovery": "sync_roi.npz['sensor_states'] + libero_dynamic_logs/*.json mode=='fixture_body_pose' events (target_body_name/step_idx, before/after body_pos & body_quat); no E022 dependency.",
        "source_train_jsonl": str(args.train_jsonl.resolve()),
        "source_val_jsonl": str(args.val_jsonl.resolve()),
        "bodypos_fix_formula": "body_pos(t) = xml_body_pos + movable_offset(motion, (p_steps + t + 1) * 0.05 - dt) - movable_offset(motion, max(0, p_steps * 0.05 - dt))",
        "gt_duv": gt_duv,
        "gt_mask": gt_mask,
        "visible_mask": visible_mask,
        "free_motion_mask": free_mask,
        "cell14": cell14,
        "cell14_tm4": cell14_tm4,
        "cell14_tm8": cell14_tm8,
        "gt_mask_strict_hist_lagrangian": strict_lag,
        "proj_mask": proj_mask,
        "free_motion_future_only_mask": free_fut_mask,
        "hist_tm4_valid": hist_tm4_valid,
        "hist_tm8_valid": hist_tm8_valid,
        "in_mask_at_anchor": in_mask_anchor,
        "mask_pixels_at_anchor": mask_px_anchor,
        "origin_gt_duv": origin_gt_duv,
        "origin_cell14": origin_cell14,
        "origin_in_mask_at_anchor": origin_in_mask_anchor,
        "meta": meta,
    }
    out_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(pack, out_pt)

    pm = proj_mask.numpy() > 0.5
    vm = visible_mask.numpy() > 0.5
    fm = free_mask.numpy() > 0.5
    gm = gt_mask.numpy() > 0.5
    sm = strict_lag.numpy() > 0.5
    hv = (hist_tm4_valid & hist_tm8_valid)[:, None]
    disp_norms = np.linalg.norm(gt_duv.numpy(), axis=-1)

    by_slot = {}
    for j, lbl in enumerate(SLOT_NAMES):
        p_j, v_j, f_j, g_j, s_j = pm[:, j], vm[:, j], fm[:, j], gm[:, j], sm[:, j]
        vals = disp_norms[g_j, j]
        by_slot[lbl] = {
            "proj_valid": int(p_j.sum()),
            "visible_valid": int(v_j.sum()),
            "free_hist_to_slot": int((p_j & f_j).sum()),
            "gt_mask_valid": int(g_j.sum()),
            "strict_hist_lagrangian_valid": int(s_j.sum()),
            "occluded_only": int((p_j & (~v_j) & f_j).sum()),
            "contact_crossed_only": int((p_j & v_j & (~f_j)).sum()),
            "both_occluded_and_contact": int((p_j & (~v_j) & (~f_j)).sum()),
            "hist_tm4_or_tm8_invalid_among_gt": int((g_j & (~hv[:, 0])).sum()),
            "gt_mean_disp_px": round(float(vals.mean()), 4) if vals.size else None,
            "gt_p50_disp_px": round(float(np.percentile(vals, 50)), 4) if vals.size else None,
            "gt_p95_disp_px": round(float(np.percentile(vals, 95)), 4) if vals.size else None,
        }

    # 单列 surface_dt_center 与 body_origin 统计（含旋转与偏心原点案例）
    by_point_source = dict(Counter(m["point_source"] for m in meta))
    by_visibility_mode = dict(Counter(m["visibility_mode"] for m in meta))
    by_ref_body = dict(Counter(f"{m['body_name']}->{m['ref_body_name']}" for m in meta))
    max_reproj_err = max(m["surface_reproj_err_px"] for m in meta)

    surf_vs_origin = {}
    orig_norms = np.linalg.norm(origin_gt_duv.numpy(), axis=-1)
    for role_key in ("fixture_body_yaw_dynamic", "fixture_body_translation_dynamic", "target_object_dynamic"):
        idxs = [i for i, m in enumerate(meta) if m["dynamic_role"] == role_key and m["point_source"] == "surface_dt_center" and gm[i, 3]]
        if idxs:
            s_vals = disp_norms[idxs, 3]
            o_vals = orig_norms[idxs, 3]
            surf_vs_origin[role_key] = {
                "n_s4_valid": len(idxs),
                "surface_s4_mean_px": round(float(s_vals.mean()), 4),
                "surface_s4_p50_px": round(float(np.percentile(s_vals, 50)), 4),
                "surface_s4_max_px": round(float(s_vals.max()), 4),
                "origin_s4_mean_px": round(float(o_vals.mean()), 4),
                "origin_s4_p50_px": round(float(np.percentile(o_vals, 50)), 4),
                "origin_in_mask_count": int(origin_in_mask_anchor[idxs].sum()),
            }

    report = {
        "schema_version": "e023_gt_pack_224px_v4",
        "out_pt": str(out_pt),
        "pixel_units": 224,
        "sample_stride": int(args.sample_stride),
        "primary_only": bool(args.primary_only),
        "requested_episodes": len(all_rows),
        "exported_episodes": len({m["item_id"] for m in meta}),
        "exported_samples": len(meta),
        "train_samples": len(tr_m),
        "val_samples": len(va_m),
        "train_episodes": len({m["item_id"] for m in tr_m}),
        "val_episodes": len({m["item_id"] for m in va_m}),
        "train_source_groups": len({m["source_group"] for m in tr_m}),
        "val_source_groups": len({m["source_group"] for m in va_m}),
        "hist_tm4_valid_count": int(hist_tm4_valid.sum()),
        "hist_tm8_valid_count": int(hist_tm8_valid.sum()),
        "in_mask_at_anchor_count": int(in_mask_anchor.sum()),
        "origin_in_mask_at_anchor_count": int(origin_in_mask_anchor.sum()),
        "max_surface_reproj_err_px": round(max_reproj_err, 6),
        "by_point_source": by_point_source,
        "by_visibility_mode": by_visibility_mode,
        "by_ref_body": by_ref_body,
        "surface_vs_origin_s4": surf_vs_origin,
        "skipped_reasons": dict(total_skips),
        "by_subset": dict(Counter(m["subset"] for m in meta)),
        "by_role": dict(Counter(m["dynamic_role"] for m in meta)),
        "by_slot": by_slot,
        "verifications": verifications,
    }
    out_report.parent.mkdir(parents=True, exist_ok=True)
    out_report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "verifications"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
