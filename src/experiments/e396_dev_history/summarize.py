"""Paired full-dev estimates; write reproducible tables after validation."""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
KEYS = ["mean_chain", "coverage", "QM-TS", "IM-TS"]


def counts(rows, m):
    by_dialog = defaultdict(list)
    for r in rows:
        by_dialog[(r["did"],r["db"])].append(r["arms"][m])
    sums = []
    for arms in by_dialog.values():
        correct = [a["final"]["ts"] for a in arms]
        sums.append([sum(a["support"]/len(a["slots"]) for a in arms),
                     sum(a["support"] > 0 for a in arms),sum(correct),all(correct),len(arms),1])
    return np.array(sums), list(by_dialog)


def difference(a,b,units):
    # Aggregate before sampling so all turns, chains, and both arms travel together.
    _,inverse = np.unique(units,return_inverse=True)
    diff = a-b
    diff[:,-2:] = a[:,-2:]
    grouped = np.zeros((int(inverse.max())+1,6))
    np.add.at(grouped,inverse,diff)
    rng = np.random.default_rng(396)
    draws = rng.integers(len(grouped),size=(10000,len(grouped)))
    samples = grouped[draws].sum(axis=1)
    point = grouped.sum(axis=0)
    stats = {}
    for i,k in enumerate(KEYS):
        den = 5 if k=="IM-TS" else 4
        stats[k] = [float(100*point[i]/point[den]),*np.percentile(100*samples[:,i]/samples[:,den],[2.5,97.5]).tolist()]
    return stats


def main(experiment):
    out = HERE/experiment
    formal = json.loads((out/"report.json").read_text())
    comparisons = [("reference7",m) for m in ["sc7","sc8","no_lesson","no_shape_value","no_chain_extras"]] if experiment=="sampling" else [("shared_all","independent")]
    if experiment=="scale":
        comparisons=[("q4b","q8b"),("q14b","q8b")]
    titles={"sampling":"同候选数与八次重复采样对照及链内附加证据消融","history":"全 dev 闭环历史对照","scale":"当前七链独立历史跨基座结果"}
    text = ["# "+titles[experiment],"",
            "SParC 422 段 / 1,203 轮，CoSQL 293 段 / 1,007 轮。两集均使用冻结的正式选择与提交处理，TS 按官方比较规则在 SParC 扩充数据库上评估，CoSQL 使用相同 20 个 dev 库的扩充实例。","",
            "| 数据集 | 方案 | 七链或采样链平均 TS | 至少一链正确 | QM-EM | QM-TS | QM-EX | IM-EM | IM-TS | IM-EX |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    paired = {}
    for ds in ["sparc","cosql"]:
        rows = json.loads((out/f"paired_{ds}.json").read_text())
        expected = (1203,422) if ds=="sparc" else (1007,293)
        assert (len(rows),len({r['did'] for r in rows})) == expected
        assert len({(r["did"],r["tid"]) for r in rows}) == len(rows)
        metrics = formal["datasets"][ds]
        paired[ds] = {}
        modes = list(dict.fromkeys(m for pair in comparisons for m in pair))
        for m in modes:
            a,_ = counts(rows,m)
            s = a.sum(axis=0)
            summary = metrics[m]["metrics"]
            assert abs(s[2]*100/s[4]-summary["QM-TS"]) < 1e-8 and abs(s[3]*100/s[5]-summary["IM-TS"]) < 1e-8
            numbers = [s[0]*100/s[4],s[1]*100/s[4],*(summary[k] for k in ["QM-EM","QM-TS","QM-EX","IM-EM","IM-TS","IM-EX"])]
            text.append(f"| {ds} | {m} | "+" | ".join(f"{v:.2f}" for v in numbers)+" |")
        for new,base in comparisons:
            a,ids = counts(rows,new)
            b,_ = counts(rows,base)
            turns = np.array([int(r["arms"][new]["final"]["ts"])-int(r["arms"][base]["final"]["ts"]) for r in rows])
            changes = a[:,3]-b[:,3]
            paired[ds][new+"−"+base] = dict(dialogue=difference(a,b,[i for i,db in ids]),
                database=difference(a,b,[db for i,db in ids]),turn_wins=int(sum(turns==1)),turn_losses=int(sum(turns==-1)),
                dialogue_wins=int(sum(changes==1)),dialogue_losses=int(sum(changes==-1)))
    text.extend(["","括号内为按对话配对重采样 10,000 次的 95% 百分位区间，差值单位为百分点。完整 JSON 另含按数据库整簇重采样的敏感性结果。","",
                 "| 数据集 | 比较 | 平均单链差 | 覆盖差 | QM-TS 差 | IM-TS 差 | 轮赢/输 | 段赢/输 |",
                 "|---|---|---:|---:|---:|---:|---:|---:|"])
    for ds,pairs in paired.items():
        for name,v in pairs.items():
            values = [f"{x:+.2f} [{l:+.2f}, {h:+.2f}]" for x,l,h in v["dialogue"].values()]
            text.append(f"| {ds} | {name} | "+" | ".join(values)+f" | {v['turn_wins']}/{v['turn_losses']} | {v['dialogue_wins']}/{v['dialogue_losses']} |")
    text.extend(["","覆盖率与单链均值在准备好的 core 候选上计算，QM 和 IM 在最终提交 SQL 上计算。开发集历经方法开发。"])
    (out/"paired_report.json").write_text(json.dumps(paired,indent=2))
    (out/"RESULTS.md").write_text("\n".join(text)+"\n")


if __name__=="__main__":
    main(sys.argv[1])
