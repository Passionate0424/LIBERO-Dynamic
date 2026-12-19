"""对 E023 增量清单调用已审的 preview ROI 导出器。"""
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time

root = Path.home() / "project/VLA/LIBERO-Dynamic/runs/E023-forward-dynamic-collection"
sys.path.insert(0, str(root.parents[1] / "worktrees/e022/scripts"))
from e023_prepare import export

candidate = root / "sync_obs/candidate_inventory"
rows = [json.loads(line) for line in (candidate / "new_official_train_matched.jsonl").read_text().splitlines()]
shard, count = map(int, sys.argv[1:])
assert 0 <= shard < count and len(rows) == 78
out = candidate / "roi"
out.mkdir(exist_ok=True)
pending = [r for r in rows[shard::count] if not (out / f"{r['item_id']}.npz").exists()]
with open("/tmp/ictgpu_gpu0_vram_admission.lock", "a+") as lock:
    while pending:
        fcntl.flock(lock, fcntl.LOCK_EX)
        free = int(subprocess.check_output(["nvidia-smi", "-i", "0", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True))
        if free >= 2048:
            export(pending.pop(0), out)
            fcntl.flock(lock, fcntl.LOCK_UN)
            break
        fcntl.flock(lock, fcntl.LOCK_UN)
        time.sleep(15)
for row in pending:
    export(row, out)
print("完成分片", shard, count, flush=True)
