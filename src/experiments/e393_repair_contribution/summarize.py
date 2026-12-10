"""Summarize the completed dev ablation and paired final outcomes."""
import json
import pickle
from collections import defaultdict
from pathlib import Path

H = Path(__file__).resolve().parent
report = json.loads((H / "report.json").read_text())
cache = pickle.loads((H / "work_cache.pkl").read_bytes())
lines = [
    "# e393 双 dev 选择前修复消融",
    "",
    "冻结模型轨迹，SParC 1,203 轮 / 422 段；CoSQL 1,007 轮 / 293 段。"
    "各臂使用同一选择算法与提交处理。完整臂逐字复现 e358，代表取证保留冻结视图。"
    "三臂有无修复的差别发生在选择入口，生成期取值处理及最终提交改写仍保留。",
    "",
    "| 数据集 | 选择前处理 | QM-EM | QM-TS | QM-EX | IM-EM | IM-TS | IM-EX |",
    "|---|---|---:|---:|---:|---:|---:|---:|",
]
metrics = ("QM-EM", "QM-TS", "QM-EX", "IM-EM", "IM-TS", "IM-EX")
modes = {"no_repair": "无", "join_value_only": "仅连接与取值", "typed_select": "冻结完整"}
details = []
for dataset, result in report["datasets"].items():
    for mode, title in modes.items():
        scores = result[mode]["metrics"]
        lines.append(f"| {dataset} | {title} | " + " | ".join(f"{scores[key]:.2f}" for key in metrics) + " |")
    tag = "s" if dataset == "sparc" else "c"
    rows = json.loads((H.parent / "e273_select_train" / f"cache_dev_e335ng_{tag}.json").read_text())
    def flags(mode):
        predictions = [line for line in (H / f"pred_{dataset}_{mode}.sql").read_text().splitlines()
                       if line.strip()]
        assert len(predictions) == len(rows)
        out = []
        for t, pred in zip(rows, predictions):
            gold = " ".join(t["gold"].strip("\t ;").split())
            entry = cache["label", (dataset, pred, gold, t["db"])]
            assert not entry["error"]
            out.append(entry["value"]["ts"])
        return out
    before, after = flags("no_repair"), flags("typed_select")
    groups = defaultdict(list)
    for t, b, a in zip(rows,before,after):
        groups[str(t["did"])].append((b,a))
    wins = sum(not b and a for b,a in zip(before,after))
    losses = sum(b and not a for b,a in zip(before,after))
    dw = sum(all(a for b,a in ps) and not all(b for b,a in ps) for ps in groups.values())
    dl = sum(all(b for b,a in ps) and not all(a for b,a in ps) for ps in groups.values())
    attrib = result["repair_attribution"]
    coverage = [attrib[m]["covered_turns"] for m in ("no_repair","join_value_only","frozen_full")]
    unique = [sum(attrib[m]["unique_ts_by_slot"]) for m in ("no_repair","join_value_only","frozen_full")]
    changes = json.loads((H / f"candidate_changes_{dataset}.json").read_text())
    cw = sum(not x["before_labels"]["ts"] and x["after_labels"]["ts"] for x in changes)
    cl = sum(x["before_labels"]["ts"] and not x["after_labels"]["ts"] for x in changes)
    details.append(f"- {dataset} 覆盖 {coverage[0]} → {coverage[1]} → {coverage[2]} 轮，独有正确 {unique[0]} → {unique[1]} → {unique[2]} 轮。完整处理相对无修复候选改对 {cw}、改错 {cl} 项，最终 TS 改对/改错 {wins}/{losses} 轮、{dw}/{dl} 段。")
lines += ["", *details, "", "覆盖上升而独有正确减少，可以来自已有正确轮获得第二张正确票。"
          "完整处理与仅连接/取值之间的差还包括冻结 R4 覆盖、CAST 和代表取证输入，不能归到单一规则。"
          "这是已知 dev 上的静态消融，适合证明当前系统中的组件作用。"]
(H / "RESULTS.md").write_text("\n".join(lines)+"\n")
print("\n".join(lines))
