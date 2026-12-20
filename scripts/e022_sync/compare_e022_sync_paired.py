#!/usr/bin/env python3
"""Paired comparison for E022 S1 (fixes win_old indexing bug from pilot).

For every item in <new-dir>/manifest.jsonl, computes:
1. Exact independent window coverage: win_old, win_new, win_common, old_only, new_only.
2. Paired comparison hist vs new(sensor) strictly on win_common.
3. Paired comparison hist vs new(step_end_ref) strictly on win_common.
4. Pure same-run comparison new(step_end_ref) vs new(sensor) strictly on win_new.
5. Exact denominators (valid_px_a, valid_px_b, flow_inter_px, flow_union_px, gt2_pct)
   plus quat/vel max differences and original split.json fold impact.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


def compute_mask_flow_metrics(
    mask_a: np.ndarray,
    valid_a: np.ndarray,
    flow_a: np.ndarray,
    mask_b: np.ndarray,
    valid_b: np.ndarray,
    flow_b: np.ndarray,
    windows: np.ndarray,
) -> dict[str, Any]:
    if len(windows) == 0:
        return {"windows": 0}
    ma = mask_a[windows] >= 128
    mb = mask_b[windows] >= 128
    m_inter = int((ma & mb).sum())
    m_union = int((ma | mb).sum())
    m_xor = int((ma ^ mb).sum())
    m_l1 = float(np.abs(mask_a[windows].astype(np.float32) - mask_b[windows].astype(np.float32)).mean() / 255.0)

    va = valid_a[windows].astype(bool)
    vb = valid_b[windows].astype(bool)
    v_inter = va & vb
    v_union = va | vb
    n_inter = int(v_inter.sum())
    n_union = int(v_union.sum())
    fa = flow_a[windows].astype(np.float32)
    fb = flow_b[windows].astype(np.float32)
    if n_inter > 0:
        fa_i = fa.transpose(0, 2, 3, 1)[v_inter]
        fb_i = fb.transpose(0, 2, 3, 1)[v_inter]
        diff = np.abs(fa_i - fb_i)
        gt2 = int((diff.max(axis=-1) > 2.0).sum())
        gt05 = int((diff.max(axis=-1) > 0.5).sum())
        mae = float(diff.mean())
        p95 = float(np.percentile(diff, 95))
        mx = float(diff.max())
        zero_a = float(np.abs(fa_i).mean())
        zero_b = float(np.abs(fb_i).mean())
    else:
        gt2 = gt05 = 0
        mae = p95 = mx = zero_a = zero_b = 0.0
    return {
        "windows": int(len(windows)),
        "mask_inter_px": m_inter,
        "mask_union_px": m_union,
        "mask_xor_px": m_xor,
        "mask_iou": round(m_inter / max(1, m_union), 6),
        "mask_l1_norm_mean": round(m_l1, 6),
        "valid_px_a": int(va.sum()),
        "valid_px_b": int(vb.sum()),
        "flow_inter_px": n_inter,
        "flow_union_px": n_union,
        "valid_iou": round(n_inter / max(1, n_union), 6),
        "diff_mae_px": round(mae, 6),
        "diff_p95_px": round(p95, 6),
        "diff_max_px": round(mx, 6),
        "gt05_px_count": gt05,
        "gt2_px_count": gt2,
        "gt2_px_pct": round(100.0 * gt2 / max(1, n_inter), 4),
        "zero_mae_a_px": round(zero_a, 6),
        "zero_mae_b_px": round(zero_b, 6),
    }


def compare_item(old_dir: Path, new_dir: Path, new_meta: dict[str, Any], split_map: dict[str, str]) -> dict[str, Any]:
    suite = new_meta["suite"]
    item_id = new_meta["item_id"]
    old_meta = json.loads((old_dir / "episodes" / suite / f"{item_id}.json").read_text(encoding="utf-8"))
    with np.load(old_dir / "episodes" / suite / f"{item_id}.npz", allow_pickle=False) as old, \
         np.load(new_dir / "episodes" / suite / f"{item_id}.npz", allow_pickle=False) as sen, \
         np.load(new_dir / new_meta["dual_ref_relpath"], allow_pickle=False) as ref:
        t_len = int(old_meta["T"])
        assert t_len == int(new_meta["T"])
        v_old = int(old_meta["valid_until_frame"])
        v_new = int(new_meta["valid_until_frame"])
        win_old = np.arange(4, min(t_len, v_old) - 4, 4)
        win_new = np.arange(4, min(t_len, v_new) - 4, 4)
        win_common = np.intersect1d(win_old, win_new)
        old_only = sorted(set(win_old.tolist()) - set(win_new.tolist()))
        new_only = sorted(set(win_new.tolist()) - set(win_old.tolist()))

        # Quaternion and velocity checks on same-run sensor vs step_end
        v_end = min(t_len, v_new)
        if sen["obj_pos_3d"].shape[1] > 0:
            same_run_obj_diff_aligned = float(np.abs(sen["obj_pos_3d"][:v_end] - ref["obj_pos_3d"][:v_end]).max())
            same_run_quat_diff_aligned = float(np.abs(sen["obj_quat_wxyz"][:v_end] - ref["obj_quat_wxyz"][:v_end]).max())
            same_run_vel_diff_aligned = float(np.abs(sen["obj_vel_3d"][:v_end] - ref["obj_vel_3d"][:v_end]).max())
        else:
            same_run_obj_diff_aligned = same_run_quat_diff_aligned = same_run_vel_diff_aligned = 0.0
        same_run_grip_mismatch = int((sen["gripper_contact"][:v_end] != ref["gripper_contact"][:v_end]).sum())
        same_run_stage_mismatch = int((sen["stage_id"][:v_end] != ref["stage_id"][:v_end]).sum())

        obj_pos_hist_diff = (
            float(np.abs(old["obj_pos_3d"][0] - ref["obj_pos_3d"][0]).max())
            if old["obj_pos_3d"].shape == ref["obj_pos_3d"].shape and old["obj_pos_3d"].shape[1] > 0
            else None
        )

        return {
            "item_id": item_id,
            "route": new_meta["route"],
            "original_split_fold": split_map.get(item_id, "excluded"),
            "T": t_len,
            "callback_count_unique": new_meta["callback_count_unique"],
            "sensor_lead_ms_unique": new_meta["sensor_lead_ms_unique"],
            "obs_sensor_eef_diff_max": new_meta["obs_sensor_eef_diff_max"],
            "obs_sensor_joint_diff_max": new_meta["obs_sensor_joint_diff_max"],
            "obs_sensor_grip_diff_max": new_meta["obs_sensor_grip_diff_max"],
            "quat_unit_err_sensor_max": new_meta["quat_unit_err_sensor_max"],
            "quat_unit_err_end_max": new_meta["quat_unit_err_end_max"],
            "fixture_init_check": new_meta["fixture_init_check"],
            "coverage": {
                "aligned_ok_old": old_meta["aligned_ok"],
                "aligned_ok_new": new_meta["aligned_ok"],
                "replay_success_old": old_meta["replay_success"],
                "replay_success_new": new_meta["replay_success"],
                "valid_until_old": v_old,
                "valid_until_new": v_new,
                "win_old_count": int(len(win_old)),
                "win_new_count": int(len(win_new)),
                "win_common_count": int(len(win_common)),
                "old_only_windows": old_only,
                "new_only_windows": new_only,
            },
            "input_hist_vs_new": {
                "eef_state_8d_max_abs": float(np.abs(old["eef_state_8d"] - sen["eef_state_8d"]).max()),
                "joint_qpos_max_abs": float(np.abs(old["joint_qpos"] - sen["joint_qpos"]).max()),
                "pos_err_m_max_abs": float(np.abs(old["pos_err_m"] - sen["pos_err_m"]).max()),
                "obj_pos_f0_max_abs_m": obj_pos_hist_diff,
            },
            "rgb_check_old": old_meta["rgb_check_frames"],
            "rgb_check_new": new_meta["rgb_check_frames"],
            "same_run_end_vs_sensor_win_new": compute_mask_flow_metrics(
                ref["robot_mask_56"], ref["ego_flow_valid_dt4_56"], ref["ego_flow_dt4_56"],
                sen["robot_mask_56"], sen["ego_flow_valid_dt4_56"], sen["ego_flow_dt4_56"],
                win_new,
            ),
            "same_run_other_aligned": {
                "obj_pos_max_diff_m": round(same_run_obj_diff_aligned, 7),
                "obj_quat_max_diff": round(same_run_quat_diff_aligned, 7),
                "obj_vel_max_diff_mps": round(same_run_vel_diff_aligned, 7),
                "gripper_contact_mismatch": same_run_grip_mismatch,
                "stage_id_mismatch": same_run_stage_mismatch,
            },
            "hist_vs_new_sensor_win_common": compute_mask_flow_metrics(
                old["robot_mask_56"], old["ego_flow_valid_dt4_56"], old["ego_flow_dt4_56"],
                sen["robot_mask_56"], sen["ego_flow_valid_dt4_56"], sen["ego_flow_dt4_56"],
                win_common,
            ),
            "hist_vs_new_end_win_common": compute_mask_flow_metrics(
                old["robot_mask_56"], old["ego_flow_valid_dt4_56"], old["ego_flow_dt4_56"],
                ref["robot_mask_56"], ref["ego_flow_valid_dt4_56"], ref["ego_flow_dt4_56"],
                win_common,
            ),
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--old-dir", type=Path, required=True)
    parser.add_argument("--new-dir", type=Path, required=True)
    parser.add_argument("--split-json", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()

    split_map: dict[str, str] = {}
    if args.split_json is not None and args.split_json.is_file():
        sp = json.loads(args.split_json.read_text(encoding="utf-8"))
        for fold in ("train", "val"):
            for r in sp[fold]:
                split_map[r["item"]] = fold

    metas = [json.loads(line) for line in (args.new_dir / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    results = [compare_item(args.old_dir, args.new_dir, m, split_map) for m in metas]
    payload = {"old_dir": str(args.old_dir), "new_dir": str(args.new_dir), "count": len(results), "items": results}
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
