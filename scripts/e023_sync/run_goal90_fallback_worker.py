"""E023 Goal-90（task05/06/09/03）非评测相位定向补采 worker（隔离版）。

严格约束：
- 运行仓库固定为隔离 worktree（默认 ~/project/VLA/LIBERO-Dynamic/worktrees/e023-goal90-fb），
  直接调用 supplementary/data_generation/generate_dynamic_demos.py，不把 docs/assets 放进 PYTHONPATH。
- 启动前校验：清单与分片并集完整、两两零重叠；零 excluded_bench_1800；零 val_frozen 任务；
  零 existing_3045 与 pilot_ok_2 成功条件；零 pilot_v1 已尝试 item_id。
- 运行后按真实 manifest.jsonl 的 static_template 验收 actual_source_group 零 val_frozen 泄漏；
  严守 strict_physical_success、HDF5 完整性、保留全部失败/静态重放失败记录/重复记录。
- 采集 GPU 显存前后差值与 compute-apps，确认不挤占训练显存。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import h5py

DEFAULT_RUN_ROOT = Path.home() / "project/VLA/LIBERO-Dynamic/runs/E023-forward-dynamic-collection"
DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[2]
STATIC_OVERRIDE_RE = re.compile(
    r"^Static demo override (?P<demo_key>demo_\d+) did not replay successfully for (?P<suite>[A-Za-z0-9_]+) task (?P<task_id>\d+)$"
)


def _is_exact_static_override_entry(entry: dict[str, Any]) -> bool:
    return entry.get("status") == "static_replay_failed" and bool(
        STATIC_OVERRIDE_RE.match(str(entry.get("error") or ""))
    )


def classify_manifest_record(m: dict[str, Any]) -> dict[str, Any]:
    """区分物理成功、物理失败、既定精确单模板静态失败与意外异常。

    保留所有尝试与真实来源；任何非精确静态重放失败的 status=error / 非空 error /
    非空 error_traceback / 未知非 ok 状态均归类为 unexpected_errors。
    """
    unexpected: list[dict[str, Any]] = []
    exact_static_skips: list[dict[str, Any]] = []

    def _inspect(entry: dict[str, Any], where: str, check_tb: bool = False) -> None:
        st = entry.get("status")
        err = entry.get("error")
        tb = entry.get("error_traceback") if check_tb else None
        if _is_exact_static_override_entry(entry):
            exact_static_skips.append(
                {
                    "where": where,
                    "attempt_label": entry.get("attempt_label"),
                    "status": st,
                    "error": err,
                }
            )
            return
        if (st not in (None, "ok")) or (err not in (None, "", False)) or (tb not in (None, "")):
            unexpected.append(
                {
                    "where": where,
                    "attempt_label": entry.get("attempt_label"),
                    "status": st,
                    "error": err,
                    "error_traceback_tail": str(tb).splitlines()[-6:] if tb else [],
                }
            )

    _inspect(m, "top_level", check_tb=True)
    for idx, att in enumerate(m.get("fallback_attempts") or []):
        _inspect(att, f"fallback_attempts[{idx}]", check_tb=True)
    for idx, sk in enumerate(m.get("skipped_static_override_errors") or []):
        if not _is_exact_static_override_entry(sk):
            unexpected.append(
                {
                    "where": f"skipped_static_override_errors[{idx}]",
                    "attempt_label": sk.get("attempt_label"),
                    "status": sk.get("status"),
                    "error": sk.get("error"),
                    "error_traceback_tail": [],
                }
            )

    if unexpected:
        outcome_class = "unexpected_error"
    elif bool(m.get("strict_physical_success")):
        outcome_class = "strict_success"
    else:
        outcome_class = "strict_physical_fail"
    return {
        "outcome_class": outcome_class,
        "unexpected_errors": unexpected,
        "verified_static_skips": exact_static_skips,
    }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _gpu_snapshot() -> tuple[int | None, str]:
    used_out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    apps_out = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    used_mib = int(used_out.splitlines()[0].strip()) if used_out else None
    return used_mib, apps_out.replace("\n", "; ")


def _actual_source_group(manifest: dict[str, Any]) -> tuple[str, str, str]:
    st = manifest.get("static_template") or {}
    demo_path = str(st.get("demo_path") or "")
    demo_name = Path(demo_path).name if demo_path else ""
    demo_key = str(st.get("demo_key") or "")
    suite = str(manifest.get("suite") or "")
    return f"{suite}:{demo_name}:{demo_key}", demo_name, demo_key


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _validate_all_inputs(
    rows: list[dict[str, Any]],
    run_root: Path,
    num_shards: int,
    allow_attempted_smoke: bool,
) -> tuple[set[str], dict[str, Any]]:
    if num_shards < 1:
        raise ValueError(f"num_shards 必须 >= 1，实得 {num_shards}")
    sel = json.loads((run_root / "source_selection_1800.json").read_text(encoding="utf-8"))
    excluded_bench_ids = {ep["benchmark_reference"]["excluded_item_id"] for ep in sel["episodes"]}
    val_rows = _read_jsonl(run_root / "sync_obs/split_v1/val.jsonl")
    val_sgs = {str(r["source_group"]) for r in val_rows}
    val_prefixes = {str(r["item_id"]).split("__", 1)[0] for r in val_rows}

    rec_by_id = {
        r["requested"]["item_id"]: r
        for wp in sorted(run_root.glob("manifest_worker*_summary.json"))
        for r in json.loads(wp.read_text(encoding="utf-8"))
    }
    nb_ok_cks = {
        i.split("__p", 1)[0]
        for i, r in rec_by_id.items()
        if i not in excluded_bench_ids and r.get("strict_success") is True
    }
    pilot_ok_cks: set[str] = set()
    pilot_attempted_ids: set[str] = set()
    pilot_ep_root = run_root / "sync_obs/fallback_retry_v1/pilot_v1/episodes"
    if pilot_ep_root.exists():
        for p in sorted(pilot_ep_root.glob("*/worker_result.json")):
            pr = json.loads(p.read_text(encoding="utf-8"))
            pilot_attempted_ids.add(str(pr["item_id"]))
            if pr.get("strict_physical_success") is True:
                pilot_ok_cks.add(str(pr["cond_key"]))

    all_ids = [str(r["item_id"]) for r in rows]
    all_cks = [str(r["cond_key"]) for r in rows]
    if len(all_ids) != len(set(all_ids)):
        raise RuntimeError("清单内存在重复 item_id")
    if len(all_cks) != len(set(all_cks)):
        raise RuntimeError("清单内存在重复 cond_key")

    for r in rows:
        iid = str(r["item_id"])
        ck = str(r["cond_key"])
        if iid in excluded_bench_ids:
            raise RuntimeError(f"拒绝执行：命中 excluded_bench_1800 评测相位：{iid}")
        if iid.split("__", 1)[0] in val_prefixes:
            raise RuntimeError(f"拒绝执行：命中冻结验证任务前缀：{iid}")
        if ck in nb_ok_cks:
            raise RuntimeError(f"拒绝执行：条件已在 existing_3045 中成功：{ck}")
        if ck in pilot_ok_cks:
            raise RuntimeError(f"拒绝执行：条件已在 pilot_v1 中成功：{ck}")
        if (not allow_attempted_smoke) and iid in pilot_attempted_ids:
            raise RuntimeError(f"拒绝执行：同配置已在 pilot_v1 尝试：{iid}")

    # 分片互不重叠与完备性硬断言
    shard_id_sets = [{str(r["item_id"]) for r in rows[s::num_shards]} for s in range(num_shards)]
    union_ids = set().union(*shard_id_sets) if shard_id_sets else set()
    if union_ids != set(all_ids):
        raise RuntimeError(f"分片并集缺失：{len(set(all_ids) - union_ids)}")
    for i in range(num_shards):
        for j in range(i + 1, num_shards):
            inter = shard_id_sets[i] & shard_id_sets[j]
            if inter:
                raise RuntimeError(f"分片 {i} 与 {j} 重叠：{sorted(inter)[:5]}")

    checks = {
        "total_manifest_items": len(rows),
        "unique_conds": len(set(all_cks)),
        "num_shards": num_shards,
        "shard_sizes": [len(s) for s in shard_id_sets],
        "shard_pairwise_overlap": 0,
        "benchmark_overlap": 0,
        "val_task_overlap": 0,
        "existing_3045_cond_overlap": 0,
        "pilot_ok_cond_overlap": 0,
        "pilot_attempted_item_overlap": 0 if not allow_attempted_smoke else len(set(all_ids) & pilot_attempted_ids),
    }
    return val_sgs, checks


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--max-items", type=int, default=0)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--allow-attempted-smoke", action="store_true")
    parser.add_argument("--dry-run-checks", action="store_true")
    args = parser.parse_args()

    if not (0 <= args.shard_index < args.num_shards):
        raise ValueError(f"shard_index={args.shard_index} 越界，num_shards={args.num_shards}")

    run_root = args.run_root.resolve(strict=True)
    repo_root = args.repo_root.resolve(strict=True)
    gen_script = repo_root / "supplementary/data_generation/generate_dynamic_demos.py"
    if not gen_script.is_file():
        raise FileNotFoundError(f"未找到生成器脚本：{gen_script}")

    rows_all = _read_jsonl(args.manifest.resolve(strict=True))
    val_sgs, checks = _validate_all_inputs(rows_all, run_root, args.num_shards, args.allow_attempted_smoke)
    commit_sha = subprocess.check_output(["git", "-C", str(repo_root), "rev-parse", "HEAD"], text=True).strip()
    git_dirty = subprocess.check_output(["git", "-C", str(repo_root), "status", "--porcelain"], text=True).strip()

    shard_rows = rows_all[args.shard_index :: args.num_shards]
    if args.max_items > 0:
        shard_rows = shard_rows[: args.max_items]

    if args.dry_run_checks:
        print(
            json.dumps(
                {
                    "mode": "dry_run_checks",
                    "repo_root": str(repo_root),
                    "repo_commit": commit_sha,
                    "repo_clean": git_dirty == "",
                    "generator_script": str(gen_script),
                    "shard_index": args.shard_index,
                    "shard_item_count": len(shard_rows),
                    "shard_by_task": dict(sorted(Counter(r["task_prefix"] for r in shard_rows).items())),
                    "checks": checks,
                },
                ensure_ascii=False,
                indent=2,
            ),
            flush=True,
        )
        return 0

    if git_dirty:
        raise RuntimeError(f"拒绝正式运行：隔离工作树存在未提交改动：{git_dirty}")

    out_dir = args.out_dir.resolve()
    ep_root = out_dir / "episodes"
    ep_root.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / f"results_shard{args.shard_index:02d}.jsonl"
    summary_path = out_dir / f"summary_shard{args.shard_index:02d}.json"

    # 刻意不把 docs/assets/code/data_generation 放进 PYTHONPATH，仅用 scripts/ 与 repo_root
    env = dict(os.environ)
    env.update(
        {
            "MUJOCO_GL": "egl",
            "LIBERO_DYNAMIC_REPO_ROOT": str(repo_root),
            "LIBERO_DYNAMIC_DATASET_ROOT": str(run_root / "static_demos"),
            "PYTHONPATH": f"{run_root / 'deps'}:{repo_root}:{repo_root / 'scripts'}",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        }
    )
    if env.get("CUDA_VISIBLE_DEVICES") == "":
        env.pop("CUDA_VISIBLE_DEVICES")

    all_records: list[dict[str, Any]] = []
    batch_blocked = False
    block_reason: str | None = None
    for idx, row in enumerate(shard_rows, start=1):
        iid = str(row["item_id"])
        item_dir = ep_root / iid
        done_flag = item_dir / "worker_result.json"
        if done_flag.exists() and not args.no_resume:
            rec = json.loads(done_flag.read_text(encoding="utf-8"))
            all_records.append(rec)
            print(f"[s{args.shard_index}] [{idx}/{len(shard_rows)}] skip_existing {iid} class={rec.get('outcome_class')} strict={rec.get('strict_physical_success')}", flush=True)
            if rec.get("outcome_class") in ("unexpected_error", "process_error") or rec.get("val_sg_leak"):
                batch_blocked = True
                block_reason = f"existing_blocked_record:{iid}:{rec.get('outcome_class') or 'val_sg_leak'}"
                break
            continue

        item_dir.mkdir(parents=True, exist_ok=True)
        (item_dir / "source_condition.json").write_text(
            json.dumps(row, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        cmd = [
            sys.executable,
            "-u",
            str(gen_script),
            "--output-dir",
            str(item_dir),
            "--item-ids",
            iid.split("__s", 1)[0],
            "--levels",
            f"l{int(row['level'])}",
            "--traj-indices",
            str(int(row["trajectory_index"])),
            "--dynamic-speed-mps",
            str(row["speed_mps"]),
            "--phase-offset-ratio",
            str(row["phase_offset_ratio"]),
            "--control-freq",
            "20",
            "--camera-size",
            "256",
            "--fallback-preview-compatible",
            "--fallback-controller-mode",
            "auto",
            "--fallback-cascade",
            "--pack-hdf5",
        ]
        gpu_before, apps_before = _gpu_snapshot()
        t0 = time.time()
        print(f"[s{args.shard_index}] [{idx}/{len(shard_rows)}] start {iid} gpu_before={gpu_before} MiB", flush=True)
        with (item_dir / "collection.log").open("a", encoding="utf-8") as log_f:
            proc = subprocess.run(cmd, cwd=repo_root, env=env, stdout=log_f, stderr=subprocess.STDOUT)
        elapsed_s = round(time.time() - t0, 2)
        gpu_after, apps_after = _gpu_snapshot()

        rec: dict[str, Any] = {
            "item_id": iid,
            "cond_key": str(row["cond_key"]),
            "task_prefix": str(row["task_prefix"]),
            "level": int(row["level"]),
            "speed_mps": float(row["speed_mps"]),
            "phase_offset_ratio": float(row["phase_offset_ratio"]),
            "nonbench_ordinal": row.get("nonbench_ordinal"),
            "repo_commit": commit_sha,
            "generator_script": str(gen_script),
            "shard_index": args.shard_index,
            "returncode": int(proc.returncode),
            "elapsed_s": elapsed_s,
            "gpu_used_before_mib": gpu_before,
            "gpu_used_after_mib": gpu_after,
            "gpu_delta_mib": (gpu_after - gpu_before) if (gpu_before is not None and gpu_after is not None) else None,
            "gpu_apps_before": apps_before,
            "gpu_apps_after": apps_after,
            "strict_physical_success": False,
            "val_sg_leak": False,
        }

        manifest_path = item_dir / "manifest.jsonl"
        if proc.returncode in (0, 2) and manifest_path.exists():
            mlines = [json.loads(l) for l in manifest_path.read_text(encoding="utf-8").splitlines() if l.strip()]
            if len(mlines) != 1:
                rec["outcome_class"] = "process_error"
                rec["error"] = f"manifest_line_count_{len(mlines)}"
                batch_blocked = True
                block_reason = f"{iid}:{rec['error']}"
            else:
                m = mlines[0]
                actual_sg, demo_name, demo_key = _actual_source_group(m)
                ctrl = m.get("controller") or {}
                ap = ctrl.get("phase_prime") or {}
                fb_attempts = m.get("fallback_attempts") or []
                skipped_static = m.get("skipped_static_override_errors") or []
                cls_info = classify_manifest_record(m)
                rec.update(
                    {
                        "outcome_class": cls_info["outcome_class"],
                        "unexpected_error_count": len(cls_info["unexpected_errors"]),
                        "unexpected_errors": cls_info["unexpected_errors"],
                        "status": m.get("status"),
                        "top_level_error": m.get("error"),
                        "top_level_error_traceback_tail": (
                            str(m.get("error_traceback")).splitlines()[-6:] if m.get("error_traceback") else []
                        ),
                        "raw_success": bool(m.get("raw_success")),
                        "strict_physical_success": bool(m.get("strict_physical_success")),
                        "strict_failure_reasons": list(m.get("strict_failure_reasons") or []),
                        "attempt_label": m.get("attempt_label") or ctrl.get("attempt_label"),
                        "fallback_attempt_count": len(fb_attempts),
                        "fallback_attempt_labels": [a.get("attempt_label") for a in fb_attempts],
                        "fallback_attempt_statuses": [a.get("status") for a in fb_attempts],
                        "fallback_attempts": fb_attempts,
                        "skipped_static_override_count": len(skipped_static),
                        "skipped_static_override_labels": [s.get("attempt_label") for s in skipped_static],
                        "skipped_static_override_errors": skipped_static,
                        "actual_route": ctrl.get("dynamic_eval_route"),
                        "actual_source_group": actual_sg,
                        "actual_demo_hdf5": demo_name,
                        "actual_demo_key": demo_key,
                        "steps": int(m.get("steps") or 0),
                        "actual_phase_seconds": ap.get("seconds"),
                        "actual_phase_steps": ap.get("steps"),
                        "hdf5_verified": False,
                    }
                )
                if actual_sg in val_sgs:
                    rec["val_sg_leak"] = True
                    rec["outcome_class"] = "unexpected_error"
                    batch_blocked = True
                    block_reason = f"val_sg_leak:{iid}:{actual_sg}"
                elif rec["outcome_class"] == "unexpected_error":
                    rec["error"] = f"unexpected_manifest_error:{len(cls_info['unexpected_errors'])}"
                    batch_blocked = True
                    block_reason = f"unexpected_error:{iid}:{cls_info['unexpected_errors'][0].get('error')}"
                elif rec["strict_physical_success"]:
                    h5_path = item_dir / "final_600.hdf5"
                    with h5py.File(h5_path, "r") as hf:
                        grp = hf["data"][m["packed_hdf5_demo_key"]]
                        assert all(
                            len(grp[k]) == rec["steps"]
                            for k in ("actions", "states", "obs/agentview_rgb", "obs/eye_in_hand_rgb")
                        )
                    rec["hdf5_verified"] = True
        else:
            rec["outcome_class"] = "process_error"
            rec["error"] = f"nonzero_exit_{proc.returncode}" if proc.returncode not in (0, 2) else "missing_manifest"
            log_tail = (item_dir / "collection.log").read_text(encoding="utf-8", errors="replace").splitlines()[-10:]
            rec["log_tail"] = log_tail
            batch_blocked = True
            block_reason = f"{iid}:{rec['error']}"

        tmp = done_flag.with_suffix(".part")
        tmp.write_text(json.dumps(rec, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(done_flag)
        _append_jsonl(results_path, rec)
        all_records.append(rec)
        print(
            f"[s{args.shard_index}]   done {iid}: rc={rec['returncode']} class={rec.get('outcome_class')} "
            f"strict={rec['strict_physical_success']} att={rec.get('attempt_label')} fb={rec.get('fallback_attempt_count')} "
            f"skip_static={rec.get('skipped_static_override_count')} unexp={rec.get('unexpected_error_count', 0)} "
            f"sg={rec.get('actual_demo_key')} t={rec['elapsed_s']}s gpu_d={rec['gpu_delta_mib']} MiB",
            flush=True,
        )
        if batch_blocked:
            print(f"[s{args.shard_index}]   BATCH BLOCKED: {block_reason}", flush=True)
            break

    summary = {
        "repo_commit": commit_sha,
        "generator_script": str(gen_script),
        "manifest": str(args.manifest.resolve()),
        "out_dir": str(out_dir),
        "shard_index": args.shard_index,
        "num_shards": args.num_shards,
        "input_checks": checks,
        "batch_blocked": batch_blocked,
        "block_reason": block_reason,
        "total_items": len(all_records),
        "strict_success_count": sum(1 for r in all_records if r.get("outcome_class") == "strict_success"),
        "strict_fail_count": sum(1 for r in all_records if r.get("outcome_class") == "strict_physical_fail"),
        "unexpected_error_count": sum(1 for r in all_records if r.get("outcome_class") == "unexpected_error"),
        "process_error_count": sum(1 for r in all_records if r.get("outcome_class") == "process_error"),
        "error_count": sum(1 for r in all_records if r.get("outcome_class") in ("unexpected_error", "process_error")),
        "val_sg_leak_count": sum(1 for r in all_records if r.get("val_sg_leak")),
        "skipped_static_override_episodes": sum(1 for r in all_records if (r.get("skipped_static_override_count") or 0) > 0),
        "unexpected_errors_detail": [
            {
                "item_id": r["item_id"],
                "outcome_class": r.get("outcome_class"),
                "error": r.get("error"),
                "unexpected_errors": r.get("unexpected_errors"),
                "actual_source_group": r.get("actual_source_group"),
            }
            for r in all_records
            if r.get("outcome_class") in ("unexpected_error", "process_error") or r.get("val_sg_leak")
        ],
        "by_task_strict_success": {
            tp: {
                "done": sum(1 for r in all_records if r["task_prefix"] == tp),
                "strict_ok": sum(1 for r in all_records if r["task_prefix"] == tp and r.get("outcome_class") == "strict_success"),
                "strict_fail": sum(1 for r in all_records if r["task_prefix"] == tp and r.get("outcome_class") == "strict_physical_fail"),
                "error": sum(1 for r in all_records if r["task_prefix"] == tp and r.get("outcome_class") in ("unexpected_error", "process_error")),
            }
            for tp in sorted({r["task_prefix"] for r in all_records})
        },
        "by_attempt_label": dict(Counter(str(r.get("attempt_label")) for r in all_records)),
        "by_actual_route": dict(Counter(str(r.get("actual_route")) for r in all_records)),
        "by_actual_source_group": dict(Counter(str(r.get("actual_source_group")) for r in all_records)),
        "total_elapsed_s": round(sum(r.get("elapsed_s", 0.0) for r in all_records), 2),
        "max_gpu_delta_mib": max((r["gpu_delta_mib"] for r in all_records if r.get("gpu_delta_mib") is not None), default=None),
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 1 if batch_blocked else 0


if __name__ == "__main__":
    raise SystemExit(main())
