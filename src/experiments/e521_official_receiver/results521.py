"""Joint dialogue bootstrap for the compactness × sharing interaction."""
import json
from collections import defaultdict
import numpy as np
from roster import HERE, select_slots


def read(path):
    return json.loads(path.read_text())


def summarize(ds):
    grouped = {}
    outputs = {}
    for k in (7,6,5):
        folder = HERE / f"eval{k}"
        rows = read(folder / f"paired_dev_{ds}.json")
        report = read(folder / f"report_dev_{ds}.json")
        plan = read(HERE / f"k{k}" / f"plan_dev_{ds}.json")
        by_dialog = defaultdict(list)
        for r in rows:
            by_dialog[r["did"]].append(r)
        signature = [(r["did"],r["db"],r["tid"],r["sql"]["archive"]) for r in rows]
        if k==7:
            reference = signature
        assert reference == signature
        delta = []
        turns = []
        for group in by_dialog.values():
            turns.append(len(group))
            ctrl,share = [[int(r["labels"][a]["ts"]) for r in group] for a in ("control","pulse")]
            delta.append([sum(share)-sum(ctrl),int(all(share))-int(all(ctrl))])
        grouped[k] = np.array(delta)
        rng = np.random.default_rng(521)
        draw = rng.integers(len(turns),size=(10000,len(turns)))
        denom = np.column_stack((np.array(turns)[draw].sum(axis=1), np.full(len(draw),len(turns))))
        diff = grouped[k]-grouped[7]
        flips = []
        metadata = read(HERE.parent/"e273_select_train"/f"cache_dev_e335ng_{ds[0]}.json")
        for row,meta in zip(rows,metadata):
            assert (row["did"],row["tid"]) == (meta["did"],meta["tid"])
            win = int(row["labels"]["pulse"]["ts"])-int(row["labels"]["control"]["ts"])
            if win:
                first = plan[row["did"]]["first"]
                flips.append(dict(dialogue=row["did"],turn=row["tid"],db=row["db"],question=meta["q"],
                                  later=row["tid"]>first,sign=win,ordinary=row["sql"]["control"],
                                  shared=row["sql"]["pulse"]))
        scores = {a:[round(100*s[n]/d,4) for n,d in (("qm",len(rows)),("im",len(turns)),("covered",len(rows)))]
                  for a,s in report["scores"].items()}
        outputs[k] = dict(slots=[i+1 for i in select_slots(k)], planned_calls=k*len(rows),
                          gates=len(plan), flips=flips, scores_qm_im_coverage_pct=scores,
                          vs_same_budget=report["effects"]["pulse-control"],
                          vs_official_seven=report["effects"]["pulse-archive"],
                          compression_interaction_counts=diff.sum(axis=0).tolist(),
                          compression_interaction_ci_pp=np.percentile(100*diff[draw].sum(axis=1)/denom,[2.5,97.5],axis=0).T.tolist())
    return outputs


if __name__ == "__main__":
    result = {ds:summarize(ds) for ds in ("sparc","cosql")}
    (HERE/"results.json").write_text(json.dumps(result,indent=2))
