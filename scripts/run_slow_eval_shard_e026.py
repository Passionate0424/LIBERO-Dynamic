#!/usr/bin/env python3
"""E026 time-axis single-subset closed-loop evaluation shard.

Each shard fixes the 200 ms delay (j=4), starts at step 0 (d=0), runs the
time-axis controller with a single condition group (C/V/P), and verifies the
step-0/first-action/locked-prefix/steady-underfill invariants before writing
shard_summary.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

import numpy as np

VLA = Path.home() / "zph/project/VLA" if (Path.home() / "zph/project/VLA").is_dir() else Path.home() / "project/VLA"
IS_WUMENG = (Path.home() / "zph/project/VLA").is_dir()
FASTWAM = VLA / "Fast-WAM"
FASTWAM_WT = FASTWAM / "worktrees/e026-timeaxis"
LIBERO = VLA / "LIBERO-Dynamic"
EVAL_CLIENT_WT = LIBERO / "worktrees/e026-timeaxis-eval"
E008_CFG = LIBERO / "runs/E008-fullcanvas-dual-loop/config"
E025_EVAL_ROOT = LIBERO / "runs/E025-clean-dual-loop-sota/slow/eval/u1_mid_1228"
TEXT_CACHE = LIBERO / "runs/E006-asymmetric-dual-loop/E6.0/text-cache"
DEFAULT_BASE = FASTWAM / "weights/libero-dynamic/fastwam_joint/original_single_frame/step_034720.pt"
DEFAULT_E8A0 = LIBERO / "runs/E025-clean-dual-loop-sota/slow/train/s_base_off_8k_ictgpu/step_008000.pt"
DEFAULT_STATS = FASTWAM / "weights/libero-dynamic/fastwam_joint/history_frame/dynamic_ft3000/dataset_stats.json"
DEFAULT_F1 = LIBERO / "runs/E022-physical-gt-dataset/f1_gate_evaluation/new_f1.pt"
DEFAULT_MANIFEST = LIBERO / "runs/E025-clean-dual-loop-sota/slow/export/e025_unified/e025_unified_manifest.jsonl"
DEFAULT_PROMPT = "A video recorded from a robot's point of view executing the following instruction: {task}"
ARCHITECTURE_NAME = "fixed_capture_time_axis_progressive_proprio_conditioning"

SUBSET_SPEED: dict[str, str] = {
    "S-09": "0.09",
    "S-06": "0.06",
    "O-06": "0.06",
    "L-06": "0.06",
}
SUBSET_SLICE: dict[str, str] = {
    "S-09": "actnone1000_S09_d4",
    "S-06": "actnone1000_S06_d4",
    "O-06": "actnone1000_O06_d4",
    "L-06": "actnone1000_L06_d4",
}
DELAY_STEPS = 4
LATENCY_SECONDS = 0.2


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_sha(repo: Path) -> str:
    return subprocess.check_output(["git", "-C", str(repo), "rev-parse", "--short", "HEAD"], text=True).strip()


def _wait_server(proc: subprocess.Popen, port: int, meta_path: Path, timeout_sec: int = 900) -> None:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        rc = proc.poll()
        if rc is not None:
            raise RuntimeError(f"time-axis service exited early rc={rc}")
        if meta_path.is_file() and meta_path.stat().st_size > 0:
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=1.0):
                    return
            except OSError:
                pass
        time.sleep(1.0)
    raise TimeoutError(f"timed out waiting for time-axis service ({timeout_sec}s), port={port}")


def _load_frozen_items(source_path: Path, per_subset: int, limit: int) -> tuple[list[str], dict]:
    raw = source_path.read_bytes()
    rows = json.loads(raw.decode("utf-8"))
    if not isinstance(rows, list):
        raise ValueError(f"{source_path} must contain a JSON list")
    ids = []
    for row in rows:
        item_id = row["item_id"] if isinstance(row, dict) else str(row)
        ids.append(str(item_id))
    if len(ids) < per_subset:
        raise ValueError(f"{source_path} has {len(ids)} items < {per_subset}")
    chosen = ids[:per_subset]
    if limit > 0:
        chosen = chosen[:limit]
    if len(chosen) != len(set(chosen)):
        raise ValueError(f"{source_path} contains duplicate item IDs")
    freeze = {
        "source_items_json": str(source_path.resolve(strict=True)),
        "source_items_json_sha256": hashlib.sha256(raw).hexdigest(),
        "all_ids_count": len(ids),
        "selected_ids_count": len(chosen),
        "selected_ids_sha256": hashlib.sha256(json.dumps(chosen).encode("utf-8")).hexdigest(),
    }
    return chosen, freeze


def _assert_text_cache(langs: list[str], text_cache: Path) -> None:
    missing = []
    for lang in langs:
        h = hashlib.sha256(DEFAULT_PROMPT.format(task=lang).encode("utf-8")).hexdigest()
        if not (text_cache / f"{h}.t5_len128.wan22ti2v5b.pt").is_file():
            missing.append(lang)
    if missing:
        raise FileNotFoundError(f"text-cache missing {len(missing)} prompts: {missing}")


def _manifest_languages(ids: list[str], config_dir: Path | None = None) -> list[str]:
    # Need languages only for text-cache existence; read any existing frozen
    # source records if they carry language, otherwise let the service fail
    # explicitly on a missing cache entry. We instead extract via E008 config
    # tasks only when available; callers pass the source rows directly.
    return []


def _verify_outputs(
    manifest_path: Path,
    service_path: Path,
    expected_ids: list[str],
    trained_ckpt: Path,
    condition_group: str,
    frozen: dict,
    expected_step: int = 1500,
) -> dict:
    svc = json.loads(service_path.read_text(encoding="utf-8"))
    if svc.get("handoff_eligible") is not True or svc.get("opening_probe_passed") is not True:
        raise ValueError(f"service handoff/opening probe invalid: {svc.get('handoff_eligible')!r}/{svc.get('opening_probe_passed')!r}")
    if svc.get("start_at_step0") is not True:
        raise ValueError("service.json start_at_step0 != True")
    if svc.get("reset_verified") is not True:
        raise ValueError("service.json reset_verified != True")
    if int(svc.get("action_steps", -1)) != 1:
        raise ValueError(f"service action_steps={svc.get('action_steps')!r} != 1")
    if svc.get("condition_group") != condition_group:
        raise ValueError(f"service condition_group={svc.get('condition_group')!r} != {condition_group}")
    if svc.get("architecture_name") != ARCHITECTURE_NAME:
        raise ValueError(f"service architecture_name mismatch: {svc.get('architecture_name')!r}")
    if Path(svc["trained_checkpoint"]).resolve() != trained_ckpt.resolve():
        raise ValueError(f"service trained_checkpoint mismatch: {svc['trained_checkpoint']} != {trained_ckpt}")
    if int(svc.get("trained_checkpoint_step", -1)) != int(expected_step):
        raise ValueError(f"service trained_checkpoint_step={svc.get('trained_checkpoint_step')!r} != {expected_step}")
    if Path(svc["dataset_stats"]).resolve() != DEFAULT_STATS.resolve():
        raise ValueError(f"service dataset_stats mismatch: {svc['dataset_stats']}")
    base_checkpoint = svc.get("base_checkpoint") or svc.get("checkpoint")
    if not base_checkpoint or Path(base_checkpoint).resolve() != DEFAULT_BASE.resolve():
        raise ValueError(f"service base_checkpoint mismatch: {base_checkpoint!r}")
    contract = svc.get("timeaxis_contract")
    expected_contract = {
        "max_d": 6,
        "d_levels": [0, 2, 4, 6],
        "dual_path_threshold": 4,
        "action_steps_assert": 1,
        "video_seq_layers": 10,
        "condition_group": condition_group,
        "init_seed": 20261229,
    }
    if contract != expected_contract:
        raise ValueError(f"service timeaxis_contract mismatch: {contract!r} != {expected_contract!r}")

    rows = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    got_ids = [str(r["item_id"]) for r in rows]
    if len(got_ids) != len(set(got_ids)) or got_ids != expected_ids:
        raise ValueError(f"manifest item order/set mismatch: got={len(got_ids)} expected={len(expected_ids)}")

    total_uf = 0
    succ = 0
    request_counts = 0
    checked_locked = 0
    for r in rows:
        item_id = str(r["item_id"])
        if r.get("status") != "ok" or not isinstance(r.get("success"), bool):
            raise ValueError(f"invalid episode {item_id}: status={r.get('status')!r}")
        cs = r.get("controller_summary")
        if not isinstance(cs, dict) or not cs:
            raise ValueError(f"{item_id} missing controller_summary")
        if cs.get("controller") != "e026_timeaxis":
            raise ValueError(f"{item_id} controller={cs.get('controller')!r}")
        if cs.get("architecture_name") != ARCHITECTURE_NAME:
            raise ValueError(f"{item_id} architecture_name mismatch")
        if cs.get("condition_group") != condition_group:
            raise ValueError(f"{item_id} condition_group mismatch")
        if cs.get("delay_steps") != DELAY_STEPS:
            raise ValueError(f"{item_id} delay_steps={cs.get('delay_steps')!r} != {DELAY_STEPS}")
        if int(cs.get("action_steps", -1)) != 1 or cs.get("reset_verified") is not True:
            raise ValueError(f"{item_id} action_steps/reset_verified contract mismatch")
        if cs.get("steady_underflow") != 0:
            raise ValueError(f"{item_id} steady_underflow={cs.get('steady_underflow')!r} != 0")
        if cs.get("steady_steps", 0) <= 0:
            raise ValueError(f"{item_id} has no steady steps")
        if cs.get("expired_discarded") != 0:
            raise ValueError(f"{item_id} expired_discarded={cs.get('expired_discarded')!r} != 0")
        if cs.get("startup_prefix_len") != 4:
            raise ValueError(f"{item_id} startup_prefix_len={cs.get('startup_prefix_len')!r} != 4")
        if cs.get("delivered_count") != cs.get("delivered_heads_checked") or cs.get("delivered_count", 0) <= 0:
            raise ValueError(f"{item_id} delivered head checks mismatch")
        if cs.get("undelivered_requests") not in (0, 1):
            raise ValueError(f"{item_id} unexpected undelivered request count: {cs.get('undelivered_requests')!r}")
        fr = cs.get("first_request")
        if not isinstance(fr, dict):
            raise ValueError(f"{item_id} missing first_request")
        for key, expected in (
            ("request_step", 0), ("capture_step", 0), ("d", 0), ("j", 4), ("k", 4),
            ("available_step", 4), ("deliver_step", 4), ("clipped_len", 12),
            ("early_wait", False), ("late", True), ("dual_path", False),
            ("action_steps", 1), ("reset_verified", True), ("delivered", True),
        ):
            if fr.get(key) != expected:
                raise ValueError(f"{item_id} first_request {key}={fr.get(key)!r} != {expected!r}")
        if fr.get("condition_group") != condition_group:
            raise ValueError(f"{item_id} first_request condition_group mismatch")
        if abs(float(fr.get("u_capture", -999.0))) > 1e-9:
            raise ValueError(f"{item_id} first_request u_capture={fr.get('u_capture')!r} != 0")
        if len(fr.get("slot_k_raw", [])) != 7 or len(fr.get("slot_k_action", [])) != 7:
            raise ValueError(f"{item_id} first_request slot_k arrays invalid")
        if not np.isfinite(np.asarray(fr["slot_k_raw"], dtype=np.float64)).all():
            raise ValueError(f"{item_id} first_request slot_k_raw non-finite")
        if abs(float(fr["slot_k_action"][6])) != 1.0:
            raise ValueError(f"{item_id} first_request slot_k_action gripper not +/-1")

        reqs = cs.get("requests")
        if not isinstance(reqs, list) or not reqs:
            raise ValueError(f"{item_id} missing requests trace")
        d_counts = {}
        j_counts = {}
        actual_requests = 0
        delivered_requests = 0
        for rec in reqs:
            if rec.get("status") == "skipped_inflight":
                continue
            if rec.get("status") == "expired_before_send":
                raise ValueError(f"{item_id} unexpected expired request record")
            actual_requests += 1
            step_r = int(rec["capture_step"])
            d_r = int(rec["d"])
            j_r = int(rec["j"])
            k_r = int(rec["k"])
            if d_r not in (0, 2, 4, 6):
                raise ValueError(f"{item_id} request d={d_r} invalid")
            if j_r != 4 or k_r != max(d_r, j_r):
                raise ValueError(f"{item_id} request j/k mismatch: d={d_r} j={j_r} k={k_r}")
            if int(rec["available_step"]) != step_r + j_r or int(rec["deliver_step"]) != step_r + k_r:
                raise ValueError(f"{item_id} request available/deliver step mismatch")
            if int(rec["clipped_len"]) != 16 - k_r:
                raise ValueError(f"{item_id} request clipped_len mismatch")
            if bool(rec["early_wait"]) != (j_r < d_r) or bool(rec["late"]) != (j_r > d_r):
                raise ValueError(f"{item_id} request early/late mismatch")
            if bool(rec["dual_path"]) != (d_r > 4):
                raise ValueError(f"{item_id} request dual_path mismatch")
            if rec.get("condition_group") != condition_group or int(rec.get("action_steps", -1)) != 1:
                raise ValueError(f"{item_id} request condition group/action steps mismatch")
            if rec.get("reset_verified") is not True:
                raise ValueError(f"{item_id} request reset_verified != True")
            if not np.isfinite(np.asarray(rec.get("z_last_effective", []), dtype=np.float64)).all():
                raise ValueError(f"{item_id} request z_last_effective non-finite")
            z_last = np.asarray(rec["z_last_effective"], dtype=np.float64)
            if condition_group == "C" and np.any(z_last != 0.0):
                raise ValueError(f"{item_id} group C nonzero z_last_effective")
            if len(rec.get("slot_k_raw", [])) != 7 or len(rec.get("slot_k_action", [])) != 7:
                raise ValueError(f"{item_id} request slot_k arrays invalid")
            if abs(float(rec["slot_k_action"][6])) != 1.0:
                raise ValueError(f"{item_id} request slot_k_action gripper not +/-1")
            d_counts[str(d_r)] = d_counts.get(str(d_r), 0) + 1
            j_counts[str(j_r)] = j_counts.get(str(j_r), 0) + 1
            if rec.get("delivered") is True:
                delivered_requests += 1
                if int(rec.get("delivered_step_actual", -1)) != int(rec["deliver_step"]):
                    raise ValueError(f"{item_id} request delivered step mismatch")
        if actual_requests != int(cs.get("policy_requests", -1)) or actual_requests != int(cs.get("request_count", -1)):
            raise ValueError(f"{item_id} request count mismatch")
        if delivered_requests != int(cs.get("delivered_count", -1)):
            raise ValueError(f"{item_id} delivered request count mismatch")
        if d_counts != dict(cs.get("request_d_counts", {})):
            raise ValueError(f"{item_id} d_counts mismatch")
        if j_counts != dict(cs.get("request_j_counts", {})) or set(j_counts) != {"4"}:
            raise ValueError(f"{item_id} j_counts mismatch: {j_counts!r}")
        dual = int(cs.get("dual_path_requests", -1))
        if dual != d_counts.get("6", 0):
            raise ValueError(f"{item_id} dual_path_requests mismatch")
        if int(cs.get("early_wait_requests", -1)) != d_counts.get("6", 0):
            raise ValueError(f"{item_id} early_wait_requests mismatch")
        if int(cs.get("late_requests", -1)) != sum(v for k, v in d_counts.items() if int(k) < 4):
            raise ValueError(f"{item_id} late_requests mismatch")
        if int(cs.get("checked_actions", 0)) <= 0:
            raise ValueError(f"{item_id} no locked-prefix action checks")
        if not cs.get("latent_mse"):
            raise ValueError(f"{item_id} missing latent_mse matches")

        tp = r.get("step_trace")
        if not tp or not Path(tp).is_file():
            raise ValueError(f"{item_id} missing step_trace: {tp!r}")
        trace_rows = [json.loads(ln) for ln in Path(tp).read_text(encoding="utf-8").splitlines() if ln.strip()]
        first_exec_step = None
        by_step = {}
        for tr in trace_rows:
            if "action_source" not in tr or "step_idx" not in tr or "executed_action" not in tr:
                raise ValueError(f"{item_id} step_trace missing action_source/step_idx/executed_action")
            by_step[int(tr["step_idx"])] = tr
            if first_exec_step is None and tr["action_source"] == "queue":
                first_exec_step = int(tr["step_idx"])
        if first_exec_step != 4:
            raise ValueError(f"{item_id} first queue execution step={first_exec_step!r} != 4")
        row4 = by_step.get(4)
        if row4 is None:
            raise ValueError(f"{item_id} step_trace missing step 4")
        executed4 = np.asarray(row4["executed_action"], dtype=np.float64)
        first_slot_k_action = np.asarray(fr["slot_k_action"], dtype=np.float64)
        if executed4.shape != (7,) or not np.allclose(executed4, first_slot_k_action, rtol=0.0, atol=1e-6):
            raise ValueError(f"{item_id} executed action at step 4 != first_request slot_k_action")
        first_exec_step_by_req = 0
        for rec in reqs:
            if rec.get("status") == "skipped_inflight" or rec.get("delivered") is not True:
                continue
            dstep = int(rec["deliver_step"])
            if dstep in by_step:
                actual = np.asarray(by_step[dstep]["executed_action"], dtype=np.float64)
                expected = np.asarray(rec["slot_k_action"], dtype=np.float64)
                if not np.allclose(actual, expected, rtol=0.0, atol=1e-6):
                    raise ValueError(f"{item_id} executed action at deliver step {dstep} != request slot_k_action")
                first_exec_step_by_req += 1
        if first_exec_step_by_req <= 0:
            raise ValueError(f"{item_id} no delivered request matched step_trace execution")

        total_uf += int(cs["steady_underflow"])
        checked_locked += int(cs.get("checked_actions", 0))
        request_counts += actual_requests
        succ += int(r["success"])

    return {
        "n": len(rows),
        "success": succ,
        "rate": round(succ / max(len(rows), 1), 4),
        "steady_underflow": total_uf,
        "checked_locked_actions": checked_locked,
        "request_count": request_counts,
        "service_metadata": svc,
        "frozen": frozen,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--condition-group", choices=("C", "V", "P"), required=True)
    p.add_argument("--trained", type=Path, required=True)
    p.add_argument("--subset", choices=tuple(SUBSET_SPEED), required=True)
    p.add_argument("--per-subset", type=int, default=30, choices=(30,))
    p.add_argument("--limit", type=int, default=0, help=">0 runs only the first N items for smoke")
    p.add_argument("--frozen-items", type=Path, default=None)
    p.add_argument("--expected-ids-sha256", default=None)
    p.add_argument("--base-checkpoint", type=Path, default=DEFAULT_BASE)
    p.add_argument("--e8a0-checkpoint", type=Path, default=DEFAULT_E8A0)
    p.add_argument("--new-f1", type=Path, default=DEFAULT_F1)
    p.add_argument("--f1-status", default="original_e022_epoch30_unretrained_verified")
    p.add_argument("--dataset-stats", type=Path, default=DEFAULT_STATS)
    p.add_argument("--text-cache", type=Path, default=TEXT_CACHE)
    p.add_argument("--unified-manifest", type=Path, default=DEFAULT_MANIFEST)
    p.add_argument("--expected-step", type=int, default=1500)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--port", type=int, default=0)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    trained = args.trained.resolve(strict=True)
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.jsonl"
    service_path = out_dir / "service.json"
    summary_path = out_dir / "shard_summary.json"
    frozen_path = out_dir / "frozen_items.json"
    frozen_source = (args.frozen_items or (E025_EVAL_ROOT / SUBSET_SLICE[args.subset] / "items.json")).resolve(strict=True)
    expected_ids, frozen = _load_frozen_items(frozen_source, args.per_subset, args.limit)
    if args.expected_ids_sha256 and frozen["selected_ids_sha256"] != args.expected_ids_sha256:
        raise ValueError(
            f"frozen selected_ids_sha256 mismatch: {frozen['selected_ids_sha256']} != {args.expected_ids_sha256}"
        )

    if not args.force and manifest_path.is_file() and service_path.is_file() and summary_path.is_file():
        res = _verify_outputs(manifest_path, service_path, expected_ids, trained, args.condition_group, frozen, args.expected_step)
        print(f"[REUSE] {args.condition_group} {args.subset}: {res['success']}/{res['n']} (uf={res['steady_underflow']})", flush=True)
        return

    for stale in (out_dir / "worker_00_manifest.jsonl", manifest_path, service_path, summary_path, frozen_path):
        if stale.is_file():
            stale.unlink()

    item_ids_file = out_dir / "frozen_item_ids.json"
    item_ids_file.write_text(json.dumps(expected_ids, indent=2) + "\n", encoding="utf-8")
    frozen_path.write_text(json.dumps({**frozen, "item_ids": expected_ids}, indent=2) + "\n", encoding="utf-8")

    port = args.port or _free_port()
    speed = SUBSET_SPEED[args.subset]

    model_env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="0",
        OMP_NUM_THREADS="4",
        MKL_NUM_THREADS="4",
        DIFFSYNTH_SKIP_DOWNLOAD="true",
        DIFFSYNTH_MODEL_BASE_PATH=str(FASTWAM / "weights/diffsynth_models"),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        PYTHONNOUSERSITE="1",
        PYTORCH_ALLOC_CONF="expandable_segments:True",
        FASTWAM_ROOT=str(FASTWAM_WT),
        PYTHONPATH=f"{FASTWAM_WT}/source/src:{FASTWAM_WT}:{LIBERO}/source/scripts:{VLA}/Pi05-JAX/source/packages/openpi-client/src",
    )
    if IS_WUMENG:
        model_env["TORCH_HOME"] = str(Path.home() / "zph/.cache/torch")
        model_env["XDG_CACHE_HOME"] = str(Path.home() / "zph/.cache")
    eval_env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="0",
        MUJOCO_GL="egl",
        MUJOCO_EGL_DEVICE_ID="0",
        LIBERO_CONFIG_PATH=str(LIBERO / "configs/libero"),
        LIBERO_DYNAMIC_AUTO_FINALIZE="false",
        PYTHONNOUSERSITE="1",
        E026_EXPECTED_CONDITION_GROUP=args.condition_group,
        PYTHONPATH=f"{EVAL_CLIENT_WT}/source:{EVAL_CLIENT_WT}/source/scripts:{VLA}/Pi05-JAX/source/packages/openpi-client/src",
    )
    # Local env python binaries
    fastwam_python = FASTWAM / "env/bin/python"
    libero_python = LIBERO / "env/bin/python"

    srv_cmd = [
        str(fastwam_python), "-u", str(FASTWAM_WT / "scripts/serve/serve_e026_timeaxis.py"),
        "--trained", str(trained),
        "--base-checkpoint", str(args.base_checkpoint.resolve(strict=True)),
        "--e8a0-checkpoint", str(args.e8a0_checkpoint.resolve(strict=True)),
        "--new-f1", str(args.new_f1.resolve(strict=True)),
        "--f1-status", args.f1_status,
        "--dataset-stats", str(args.dataset_stats.resolve(strict=True)),
        "--text-cache", str(args.text_cache.resolve(strict=True)),
        "--condition-group", args.condition_group,
        "--port", str(port),
        "--metadata", str(service_path),
        "--start-at-step0",
        "--reset-verified",
        "--expected-step", str(args.expected_step),
    ]
    if args.unified_manifest is not None and args.unified_manifest.is_file():
        srv_cmd.extend(["--unified-manifest", str(args.unified_manifest.resolve(strict=True))])

    eval_cmd = [
        str(libero_python), "-u", str(EVAL_CLIENT_WT / "source/scripts/run_realtime_eval.py"),
        "--reviewed-old-physics", "--levels", "l1", "l3", "--num-workers", "1",
        "--policy", "openpi_ws", "--openpi-host", "127.0.0.1", "--openpi-port", str(port),
        "--no-per-worker-policy-endpoint", "--control-mode", "e026_timeaxis",
        "--latency-source", "fixed", "--calibrated-latency-seconds", str(LATENCY_SECONDS),
        "--empty-action", "hold", "--seed", "0", "--replan-steps", "16",
        "--camera-size", "256", "--max-steps", "600", "--stop-on-success",
        "--no-save-videos", "--config-dir", str((E008_CFG / speed).resolve(strict=True)),
        "--item-ids-file", str(item_ids_file), "--output-dir", str(out_dir),
        "--save-step-trace",
    ]

    t0 = time.time()
    server = evaluator = None
    try:
        with (out_dir / "server.log").open("w", encoding="utf-8") as slog, (out_dir / "eval.log").open("w", encoding="utf-8") as elog:
            print(f"[START] E026 {args.condition_group} {args.subset} n={len(expected_ids)} port={port}", flush=True)
            server = subprocess.Popen(srv_cmd, env=model_env, stdout=slog, stderr=subprocess.STDOUT)
            _wait_server(server, port, service_path)
            t_ready = time.time()
            print(f"[READY] {args.condition_group} {args.subset} server_load={t_ready - t0:.1f}s", flush=True)
            evaluator = subprocess.Popen(eval_cmd, env=eval_env, stdout=elog, stderr=subprocess.STDOUT)
            rc = evaluator.wait()
            if rc != 0:
                raise RuntimeError(f"E026 {args.condition_group} {args.subset} eval failed rc={rc}, see {out_dir / 'eval.log'}")
    finally:
        for proc in (evaluator, server):
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()

    res = _verify_outputs(manifest_path, service_path, expected_ids, trained, args.condition_group, frozen, args.expected_step)
    summary = {
        "experiment": "E026",
        "condition_group": args.condition_group,
        "architecture_name": ARCHITECTURE_NAME,
        "start_at_step0": True,
        "reset_verified": True,
        "subset": args.subset,
        "delay_steps": DELAY_STEPS,
        "latency_seconds": LATENCY_SECONDS,
        "per_subset": args.per_subset,
        "limit": args.limit,
        "trained_checkpoint": str(trained),
        "trained_checkpoint_sha256": _sha256_file(trained),
        "fastwam_wt_sha": _git_sha(FASTWAM_WT),
        "libero_wt_sha": _git_sha(Path(__file__).resolve().parents[2]),
        "elapsed_sec": round(time.time() - t0, 1),
        **res,
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[DONE] E026 {args.condition_group} {args.subset}: {res['success']}/{res['n']} (uf={res['steady_underflow']}) in {summary['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
