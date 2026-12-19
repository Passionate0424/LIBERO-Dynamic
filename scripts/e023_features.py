"""E023 批量特征导出：E021 格式四相位视频潜槽 + 历史运动输入流缓存（按 item_id 命名）。

输入清单为 JSON 行列表，每行 {"item_id", "suite", "steps"}，读取
LIBERO-Dynamic/runs/E023-forward-dynamic-collection/official_manifest_grid/<item_id>/final_600.hdf5。
输出目录布局与 E021 训练缓存一致：
  <out-root>/latents/<suite>/<item_id>.pt           相位 0（num_frames, frame_indices, latents）
  <out-root>/latents_phases/<suite>/<item_id>.pt    相位 1..3（E006Dataset._load_shifted 格式）
  <out-root>/flow_14/<suite>/<item_id>.pt           历史运动输入（num_frames, raw_14, exo_14）

时间索引保留全部原始 T 帧：相位 0 潜槽帧索引 arange(4, T, 4)，相位 offset 为
arange(offset + 4, T, 4)；flow_14 索引 k 对应控制步 t = k + 4（覆盖 t = 4..T-1）。
光流量纲与既有训练/在线管线一致：帧缩放至 224 后 RAFT 输出 224 像素位移，
插值到 56x56 并量化 float16；E022 new_f1 以 256 像素位移为训练目标（input_contract
pixel_units=256），因此其自运动流按 aligned_eval 口径乘 224/256 后再与观测流门控。
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("DIFFSYNTH_SKIP_DOWNLOAD", "true")
VLA = Path.home() / "project/VLA"
# 保持 Fast-WAM 的 CUDA 依赖优先，仅从仿真环境补入 HDF5 读取库。
sys.path.append(str(VLA / "LIBERO-Dynamic/env/lib/python3.10/site-packages"))

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models.optical_flow import Raft_Small_Weights, raft_small
from torchvision.transforms.functional import resize

from fastwam.models.wan22.exo_ego import _ProprioToMap, flow_consistency_gate, pool_flow_to_14x14
from fastwam.models.wan22.helpers.loader import _load_registered_model
from fastwam.models.wan22.streaming_vae import StreamingWanVAE

GRID_ROOT = VLA / "LIBERO-Dynamic/runs/E023-forward-dynamic-collection/official_manifest_grid"
VAE_WEIGHTS = VLA / "Fast-WAM/weights/diffsynth_models/DiffSynth-Studio/Wan-Series-Converted-Safetensors/Wan2.2_VAE.safetensors"
NEW_F1 = VLA / "LIBERO-Dynamic/runs/E022-physical-gt-dataset/f1_gate_evaluation/new_f1.pt"


def load_raft(weights_path: Path, device: torch.device) -> torch.nn.Module:
    if not weights_path.is_file():
        raise FileNotFoundError(f"RAFT 权重不存在（禁止联网下载）：{weights_path}")
    model = raft_small(weights=None).eval()
    model.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
    return model.to(device)


def load_new_f1(path: Path, device: torch.device):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    contract = saved.get("input_contract", {})
    expected = {"suite_id": False, "flow_interval_steps": 4, "pixel_units": 256}
    bad = {k: (contract.get(k), v) for k, v in expected.items() if contract.get(k) != v}
    if bad:
        raise ValueError(f"{path} 的 input_contract 与导出假设不一致：{bad}")
    arm, ego = _ProprioToMap(8, 1).to(device).eval(), _ProprioToMap(24, 2).to(device).eval()
    arm.load_state_dict(saved["arm"])
    ego.load_state_dict(saved["ego"])
    stats = [(a.to(device=device, dtype=torch.float32), b.to(device=device, dtype=torch.float32)) for a, b in saved["stats"]]
    if stats[0][0].shape != (24,) or stats[1][0].shape != (8,):
        raise ValueError(f"{path} 的归一化统计量维度异常：{stats[0][0].shape}, {stats[1][0].shape}")
    return arm, ego, stats


def load_vae(weights_path: Path, device: torch.device) -> torch.nn.Module:
    if not weights_path.is_file():
        raise FileNotFoundError(f"VAE 权重不存在（禁止联网下载）：{weights_path}")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    vae = _load_registered_model(str(weights_path), "wan_video_vae", dtype, str(device)).eval()
    if device.type == "cuda":
        torch.nn.utils.convert_conv3d_weight_memory_format(vae.model.encoder, torch.channels_last_3d)
    return vae


def read_hdf5(path: Path, expected_steps: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(f"缺少 HDF5：{path}")
    with h5py.File(path, "r") as handle:
        root = handle["data"]
        demos = [key for key in root.keys() if key.startswith("demo_")]
        if len(demos) != 1:
            raise ValueError(f"{path} 期望恰好 1 条 demo，实得 {demos}（num_demos={root.attrs.get('num_demos')}）。")
        demo = root[demos[0]]
        main = np.asarray(demo["obs/agentview_rgb"][:], dtype=np.uint8)
        wrist = np.asarray(demo["obs/eye_in_hand_rgb"][:], dtype=np.uint8)
        ee = np.asarray(demo["obs/ee_states"][:], dtype=np.float32)
        gripper = np.asarray(demo["obs/gripper_states"][:], dtype=np.float32)
    T = int(expected_steps)
    if main.shape != (T, 256, 256, 3) or wrist.shape != (T, 256, 256, 3):
        raise ValueError(f"{path} 图像形状与 steps={T} 不符：{main.shape}, {wrist.shape}")
    if ee.shape != (T, 6) or gripper.shape != (T, 2):
        raise ValueError(f"{path} 本体形状异常：ee={ee.shape}, gripper={gripper.shape}")
    state = np.concatenate((ee, gripper), axis=1)
    if not np.isfinite(state).all():
        raise ValueError(f"{path} 本体状态出现非有限值。")
    if T <= 4:
        raise ValueError(f"{path} 帧数 {T} 不足以构造 4 步光流槽。")
    return main, wrist, state


def prepare_canvas(main: np.ndarray, wrist: np.ndarray, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    pixels = torch.from_numpy(np.stack((main, wrist))).permute(0, 3, 1, 2).float() / 255.0
    main_t, wrist_t = resize(pixels, [224, 224], antialias=True)
    return (torch.cat((main_t, wrist_t), dim=-1).unsqueeze(0) * 2.0 - 1.0).to(device=device, dtype=dtype)


@torch.inference_mode()
def encode_phase(vae, main: np.ndarray, wrist: np.ndarray, offset: int, device: torch.device, dtype: torch.dtype) -> dict[str, Any]:
    T = main.shape[0]
    stream = StreamingWanVAE(vae)
    slots = []
    for index in range(offset, T):
        slot = stream.push(prepare_canvas(main[index], wrist[index], device, dtype))
        if slot is not None:
            slots.append(slot[0, :, 0].to(dtype=torch.bfloat16).cpu())
    frame_indices = torch.arange(offset + 4, T, 4, dtype=torch.long)
    if len(slots) != len(frame_indices) or not slots:
        raise RuntimeError(f"相位 {offset} 的帧索引数 {len(frame_indices)} 与潜槽数 {len(slots)} 不一致。")
    latents = torch.stack(slots)
    if latents.shape[1:] != (48, 14, 28) or not torch.isfinite(latents.float()).all():
        raise RuntimeError(f"相位 {offset} 潜槽形状或数值异常：{latents.shape}。")
    return {"frame_indices": frame_indices, "latents": latents}


@torch.inference_mode()
def raft_flow_56(raft: torch.nn.Module, main: np.ndarray, device: torch.device, batch_size: int) -> torch.Tensor:
    T = main.shape[0]
    chunks = []
    for start in range(4, T, batch_size):
        end = min(start + batch_size, T)
        pair = np.stack((main[start - 4:end - 4], main[start:end]))
        pixels = torch.from_numpy(pair).permute(0, 1, 4, 2, 3).float().reshape(-1, 3, 256, 256) / 255.0
        pixels = (resize(pixels, [224, 224], antialias=True) * 2.0 - 1.0).to(device=device, dtype=torch.float32)
        n = end - start
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            flow_224 = raft(pixels[:n], pixels[n:], num_flow_updates=4)[-1]
        flow_56 = F.interpolate(flow_224.float(), size=(56, 56), mode="bilinear", align_corners=False)
        # 与在线服务及 E014 缓存一致：56x56 观测流量化到 float16 后再进入门控。
        chunks.append(flow_56.to(torch.float16).float().cpu())
    flow = torch.cat(chunks, dim=0)
    if flow.shape != (T - 4, 2, 56, 56) or not torch.isfinite(flow).all():
        raise RuntimeError(f"RAFT 流场形状或数值异常：{flow.shape}。")
    return flow


@torch.inference_mode()
def gate_flow_14(raw_56: torch.Tensor, state: np.ndarray, arm, ego, stats, device: torch.device, batch_size: int = 128):
    T = state.shape[0]
    curr_idx = torch.arange(4, T, dtype=torch.long)
    prev_idx = curr_idx - 4
    prev2_idx = (curr_idx - 8).clamp_min(0)
    q = torch.from_numpy(state).to(device=device, dtype=torch.float32)
    mean_x, std_x = stats[0]
    mean_q, std_q = stats[1]
    raw_14, exo_14 = [], []
    for start in range(0, T - 4, batch_size):
        end = min(start + batch_size, T - 4)
        s_prev = q[prev_idx[start:end]]
        new_x = torch.cat((s_prev, q[curr_idx[start:end]] - s_prev, s_prev - q[prev2_idx[start:end]]), dim=-1)
        # new_f1 训练目标为 256 像素位移，观测流为 224 像素尺度，故乘 224/256 对齐（同 aligned_eval）。
        flow_ego = ego((new_x - mean_x) / std_x) * (224.0 / 256.0)
        probability = arm((s_prev - mean_q) / std_q).sigmoid()
        observed = raw_56[start:end].to(device)
        filtered, _ = flow_consistency_gate(observed, flow_ego, probability, sigma=2.0)
        raw_14.append(pool_flow_to_14x14(observed).to(torch.float16).cpu())
        exo_14.append(pool_flow_to_14x14(filtered).to(torch.float16).cpu())
    raw_14_t, exo_14_t = torch.cat(raw_14), torch.cat(exo_14)
    if raw_14_t.shape != (T - 4, 2, 14, 14) or exo_14_t.shape != (T - 4, 2, 14, 14):
        raise RuntimeError(f"14x14 流场形状异常：{raw_14_t.shape}, {exo_14_t.shape}。")
    if not torch.isfinite(raw_14_t.float()).all() or not torch.isfinite(exo_14_t.float()).all():
        raise RuntimeError("14x14 流场出现非有限值。")
    return raw_14_t, exo_14_t


def save_atomic(obj: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def output_paths(out_root: Path, suite: str, item_id: str) -> tuple[Path, Path, Path]:
    latent_root = out_root / "latents"
    return (
        latent_root / suite / f"{item_id}.pt",
        out_root / "latents_phases" / suite / f"{item_id}.pt",
        out_root / "flow_14" / suite / f"{item_id}.pt",
    )


def process_item(item: dict[str, Any], args, model_bundle) -> None:
    item_id, suite, steps = str(item["item_id"]), str(item["suite"]), int(item["steps"])
    phase0_path, phases_path, flow_path = output_paths(args.out_root, suite, item_id)
    if phase0_path.is_file() and phases_path.is_file() and flow_path.is_file():
        print(f"[skip] {suite}/{item_id} 已存在。", flush=True)
        return
    main, wrist, state = read_hdf5(args.grid_root / item_id / "final_600.hdf5", steps)
    T = main.shape[0]
    vae, raft, arm, ego, stats, device = (
        model_bundle["vae"], model_bundle["raft"], model_bundle["arm"],
        model_bundle["ego"], model_bundle["stats"], model_bundle["device"],
    )
    t0 = time.perf_counter()
    phase0 = encode_phase(vae, main, wrist, 0, device, model_bundle["vae_dtype"])
    phases = {offset: encode_phase(vae, main, wrist, offset, device, model_bundle["vae_dtype"]) for offset in (1, 2, 3)}
    raw_56 = raft_flow_56(raft, main, device, args.raft_batch_size)
    raw_14, exo_14 = gate_flow_14(raw_56, state, arm, ego, stats, device)
    save_atomic({"num_frames": T, **phase0}, phase0_path)
    save_atomic({"num_frames": T, "phases": phases}, phases_path)
    save_atomic({"num_frames": T, "raw_14": raw_14, "exo_14": exo_14}, flow_path)
    print(
        f"[done] {suite}/{item_id} T={T} slots={len(phase0['latents'])}+"
        f"{sum(len(p['latents']) for p in phases.values())} flow={len(exo_14)} "
        f"({time.perf_counter() - t0:.1f}s)",
        flush=True,
    )


def load_manifest(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        missing = [key for key in ("item_id", "suite", "steps") if key not in row]
        if missing:
            raise ValueError(f"{path}:{line_no} 缺少字段 {missing}。")
        if int(row["steps"]) <= 4:
            raise ValueError(f"{path}:{line_no} steps={row['steps']} 过小。")
        rows.append(row)
    return rows


def main(lock) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path, help="JSONL，每行 item_id/suite/steps。")
    parser.add_argument("--out-root", required=True, type=Path)
    parser.add_argument("--grid-root", type=Path, default=GRID_ROOT)
    parser.add_argument("--vae-weights", type=Path, default=VAE_WEIGHTS)
    parser.add_argument("--new-f1", type=Path, default=NEW_F1)
    parser.add_argument("--raft-weights", type=Path, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--raft-batch-size", type=int, default=16)
    args = parser.parse_args()

    rows = load_manifest(args.manifest)
    pending = [r for r in rows if not all(p.is_file() for p in output_paths(args.out_root, str(r["suite"]), str(r["item_id"])))]
    if not pending:
        print(f"[skip] 清单 {len(rows)} 条均已完成。", flush=True)
        return

    device = torch.device(args.device)
    raft_weights = args.raft_weights
    if raft_weights is None:
        raft_weights = Path(torch.hub.get_dir()) / "checkpoints" / Path(Raft_Small_Weights.DEFAULT.url).name
    if device.type == "cuda":
        fcntl.flock(lock, fcntl.LOCK_EX)
        free = int(subprocess.check_output(["nvidia-smi", "-i", "0", "--query-gpu=memory.free",
                                            "--format=csv,noheader,nounits"], text=True))
        if free < 12288:
            raise RuntimeError(f"显存不足，当前空闲 {free} MiB")
    arm, ego, stats = load_new_f1(args.new_f1, device)
    bundle = {
        "device": device,
        "vae": load_vae(args.vae_weights, device),
        "vae_dtype": torch.bfloat16 if device.type == "cuda" else torch.float32,
        "raft": load_raft(raft_weights, device),
        "arm": arm,
        "ego": ego,
        "stats": stats,
    }
    for index, item in enumerate(sorted(pending, key=lambda r: r["steps"])):
        process_item(item, args, bundle)
        if index == 0 and device.type == "cuda":
            print("首条峰值显存 GiB", torch.cuda.max_memory_reserved() / 2**30, flush=True)
            fcntl.flock(lock, fcntl.LOCK_UN)
    print(f"[ALL DONE] 处理 {len(pending)}/{len(rows)} 条。", flush=True)


if __name__ == "__main__":
    with open("/tmp/ictgpu_gpu0_vram_admission.lock", "a+") as lock:
        main(lock)
