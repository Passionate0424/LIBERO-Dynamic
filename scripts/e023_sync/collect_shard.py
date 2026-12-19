"""按原清单和条件采集 env_wrapper 同步观测。"""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

root = Path.home() / "project/VLA/LIBERO-Dynamic/runs/E023-forward-dynamic-collection"
repo = Path.home() / "project/VLA/LIBERO-Dynamic/worktrees/e022"
work = root / "sync_obs"
rows = [json.loads(line) for line in (root / "slow_data/batch01/preview_resume/needs_sync.jsonl").read_text().splitlines()]
assert len(rows) == len({r["item_id"] for r in rows}) == 90
shard, count = map(int, sys.argv[1:])
assert 0 <= shard < count
env = dict(os.environ, LIBERO_DYNAMIC_REPO_ROOT=str(repo), LIBERO_DYNAMIC_DATASET_ROOT=str(root / "static_demos"),
           PYTHONPATH=f"{root / 'deps'}:{repo}:{repo / 'scripts'}:{repo / 'docs/assets/code/data_generation'}",
           OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", PYOPENGL_PLATFORM="egl", MUJOCO_GL="egl")
for row in rows[shard::count]:
    key = row["item_id"]
    source = root / "official_manifest_grid" / key
    condition = json.loads((source / "source_condition.json").read_text())
    original, = [json.loads(line) for line in (source / "manifest.jsonl").read_text().splitlines()]
    assert original["strict_physical_success"] and original["controller"]["dynamic_eval_route"] == "env_wrapper"
    assert condition["item_id"] == key
    output = work / "grid" / key
    if (output / "sync_roi.npz").exists():
        subprocess.run([str(repo.parent.parent / "env/bin/python"), str(work / "validate_sync.py"), key, str(output)], check=True, env=env)
        continue
    if output.exists():
        raise RuntimeError(f"已有未完成采集，保留并人工检查：{output}")
    output.parent.mkdir(exist_ok=True)
    command = [str(repo.parent.parent / "env/bin/python"), "-u", str(work / "sync_collect.py"),
               "--output-dir", str(output), "--item-ids", key.split("__s")[0],
               "--levels", f"l{condition['level']}", "--traj-indices", str(condition["trajectory_index"]),
               "--dynamic-speed-mps", str(condition["speed_mps"]), "--phase-offset-ratio", str(condition["phase_offset_ratio"]),
               "--control-freq", "20", "--camera-size", "256", "--pack-hdf5"]
    with (work / f"{key}.log").open("x") as log:
        with open("/tmp/ictgpu_gpu0_vram_admission.lock", "a+") as lock:
            while True:
                fcntl.flock(lock, fcntl.LOCK_EX)
                free = int(subprocess.check_output(["nvidia-smi", "-i", "0", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True))
                if free >= 2048:
                    break
                fcntl.flock(lock, fcntl.LOCK_UN)
                time.sleep(15)
            process = subprocess.Popen(command, cwd=repo, env=env, stdout=log, stderr=subprocess.STDOUT)
            while process.poll() is None:
                processes = subprocess.check_output(["nvidia-smi", "pmon", "-i", "0", "-c", "1", "-s", "m"], text=True)
                if any(len(fields) > 1 and fields[1] == str(process.pid) for fields in (line.split() for line in processes.splitlines())):
                    break
                time.sleep(3)
            fcntl.flock(lock, fcntl.LOCK_UN)
        returncode = process.wait()
    if returncode:
        raise RuntimeError(f"采集失败 {key}，退出码 {returncode}")
    subprocess.run([str(repo.parent.parent / "env/bin/python"), str(work / "validate_sync.py"), key, str(output)], check=True, env=env)
    print("完成", key, flush=True)
