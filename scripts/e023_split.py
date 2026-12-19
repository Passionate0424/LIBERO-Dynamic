"""核对 E023 成功轨迹与官方训练及评测相位。"""
import json
from pathlib import Path

root = Path.home() / "project/VLA/LIBERO-Dynamic/runs/E023-forward-dynamic-collection"
out = root / "slow_data"
source = json.loads((root / "source_selection_1800.json").read_text())["episodes"]
ids = {x["item_id"] for x in json.loads((root / "candidate_conditions_9000.json").read_text())}
train = {r["item_id"] for r in source}
benchmark = {r["benchmark_reference"]["excluded_item_id"] for r in source}
assert len(ids) == 9000 and len(train) == len(benchmark) == len(source) == 1800
assert train.isdisjoint(benchmark) and (train | benchmark) <= ids
assert all(r["item_id"].split("__p",1)[0] == r["benchmark_reference"]["excluded_item_id"].split("__p",1)[0] for r in source)

for file in ("pilot", "inventory"):
    manifest = out / (file + ".jsonl")
    if file == "inventory" and not manifest.exists():
        print("采集中，完整盘点清单尚未生成")
        break
    rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    by_id = {r["item_id"]: r for r in rows}
    assert len(by_id) == len(rows) and by_id.keys() <= ids
    selected = [by_id[r["item_id"]] for r in source if r["item_id"] in by_id]
    eligible = [r for r in rows if r["item_id"] not in benchmark]
    groups = {r["item_id"].split("__p", 1)[0] for r in eligible}
    print(file, "严格通过", len(rows), "仅评测", len(rows)-len(eligible),
          "官方训练相位命中", len(selected), "非评测相位覆盖条件", len(groups))
    if file == "inventory":
        assert rows
        for name, data in (("official_train_matched", selected), ("nonbenchmark_success", eligible)):
            (out / (name + ".jsonl")).write_text("".join(json.dumps(r)+"\n" for r in data))
