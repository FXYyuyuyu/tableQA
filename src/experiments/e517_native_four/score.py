"""Score complete fresh four-chain trajectories with the frozen dev selection stack."""
import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPS = HERE.parent
ROSTER = json.loads((HERE / "protocol.json").read_text())["slots"]
ARMS = ["independent", "shared_all"]
sys.argv = [sys.argv[0], "history"]
sys.path.insert(0, str(EXPS / "e396_dev_history"))
import evaluate as dev


def native_inputs(ds, rows):
    output = {arm: [] for arm in ARMS}
    previous = None
    for r in rows:
        if r["did"] != previous:
            previous = r["did"]
            trace = json.loads((HERE / ds / f"{previous}.json").read_text())
            assert trace["did"] == previous and trace["db"] == r["db"]
        for arm in ARMS:
            chains = trace["turns"][r["tid"]]["arms"][arm]["chains"]
            assert [c["original_slot"] for c in chains] == ROSTER
            assert all(c["question"] == r["q"] for c in chains)
            output[arm].append([c["pred_sql"] or "" for c in chains])
    return output


base_tables = dev.build_tables


def tables(*args):
    result = base_tables(*args)
    for arm in ARMS:
        for view in result[arm]:
            for row in view:
                for c in row["cands"]:
                    c["slot"] = ROSTER[c["slot"]] - 1
    return result


def main():
    from audit_histories import audit
    for ds, expected in (("sparc", (422,1203)), ("cosql", (293,1007))):
        counts = audit(ds)
        assert (counts["dialogues"],counts["turns"]) == expected
    output = HERE / "evaluation"
    output.mkdir(exist_ok=True)
    dev.OUTPUT, dev.ARMS = output, ARMS
    dev.build_tables, dev.frozen_inputs = tables, native_inputs
    os.environ.update(EXPERIMENT_OUT=str(output), EXPERIMENT_MODES=",".join(["baseline", "typed_select", *ARMS]))
    cache = output / "work_cache.pkl"
    if not cache.exists():
        shutil.copy2(EXPS / "e516_peer_messages/evaluation/work_cache.pkl", cache)
    # A terminal chat marker used to retrieve a saved seven-chain submission.
    # Evaluate that turn from its four native candidates in both experimental arms.
    original = (dev.SELECTION / "expanded_evaluator.txt").read_text()
    marker = "if t['q'].strip()=='* I have left the chat *':"
    assert original.count(marker) == 1
    source = original.replace(marker, "if mode not in ARMS and t['q'].strip()=='* I have left the chat *':")
    # Compute the two native submissions on every row, even on exact baseline matches.
    marker = "for i in affected[ds]:\n                literal_groups=[]"
    assert source.count(marker) == 1
    source = source.replace(marker, "d['legacy_affected']=affected[ds]\n            affected[ds]=set(range(len(rows)))\n            " + marker)
    marker = "p=plans[ds][mode][i];ch=p['ch'];mem=p.get('robust_mem')"
    assert source.count(marker) == 1
    source = source.replace(marker, "if mode not in ARMS and i not in d['legacy_affected']:continue\n                    " + marker)
    (output / "expanded_evaluator.txt").write_text(source)
    dev.SELECTION = output
    dev.run()
    path = next(EXPS.glob("e429*/replay.py"))
    spec = importlib.util.spec_from_file_location("guard_reference", path)
    guard = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(guard)
    import pickle
    work = pickle.loads(cache.read_bytes())
    summary = {}
    for ds in ("sparc", "cosql"):
        records = json.loads((output / f"paired_{ds}.json").read_text())
        rows = list(guard.rows("dev", ds))
        assert [(r["did"], r["tid"]) for r in rows] == [(r["did"], r["tid"]) for r in records]
        metrics = {}
        for arm in ARMS:
            state = None
            predictions = guard.predictions(output / f"pred_{ds}_{arm}.sql", rows)
            for r, record, sql in zip(rows, records, predictions):
                if r["tid"] == 0:
                    state = None
                new, state, _ = guard.submit(r["q"], sql, guard.ROOT / "data" / ds / "database" / r["db"] / (r["db"] + ".sqlite"), state)
                a = record["arms"][arm]
                a["sql"] = new
                if new != sql:
                    gold = " ".join(r["gold"].strip("\t ;").split())
                    label = work.get(("label", (ds, new or "SELECT *", gold, r["db"])), {}).get("value")
                    a["final"] = label if label is not None else guard.scoring.label("dev", ds, r["db"], new, r["gold"])
            mat, ids = guard.stats.counts(records, arm)
            s = mat.sum(axis=0)
            metrics[arm] = dict(qm=int(s[2]), im=int(s[3]), covered=int(s[1]), turns=len(rows), dialogues=len(ids))
        independent, shared = [guard.stats.counts(records, arm)[0] for arm in ARMS]
        wins = lambda delta: [int((delta > 0).sum()), int((delta < 0).sum())]
        import numpy as np
        turn_delta = np.array([int(r["arms"][ARMS[1]]["final"]["ts"])-int(r["arms"][ARMS[0]]["final"]["ts"]) for r in records])
        summary[ds] = dict(scores=metrics, turn_win_loss=wins(turn_delta), dialogue_win_loss=wins(shared[:,3]-independent[:,3]), dialogue_bootstrap_pp=guard.stats.difference(shared, independent, [i for i,db in ids]))
        archived = json.loads((EXPS / "e429_final_system" / f"paired_{ds}.json").read_text())
        assert [(r["did"], r["tid"]) for r in archived] == [(r["did"], r["tid"]) for r in records]
        base7, ids7 = guard.stats.counts(archived, "independent")
        shared7, _ = guard.stats.counts(archived, "shared")
        assert ids == ids7
        # Paired difference of sharing effects, using only native rollouts at both K.
        compression = shared - independent - (shared7 - base7)
        compression[:, -2:] = shared[:, -2:]
        summary[ds]["native_K4_minus_K7_sharing_effect_pp"] = guard.stats.difference(compression, np.zeros_like(compression), [i for i, db in ids])
        for arm in ARMS:
            for key in ("ts", "em", "ex"):
                from collections import defaultdict
                grouped = defaultdict(list)
                for r in records:
                    grouped[r["did"]].append(r["arms"][arm]["final"][key])
                metrics[arm]["QM-" + key.upper()] = 100 * sum(map(sum, grouped.values())) / len(records)
                metrics[arm]["IM-" + key.upper()] = 100 * sum(map(all, grouped.values())) / len(grouped)
        (output / f"submitted_{ds}.json").write_text(json.dumps(records))
    (HERE / "results.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
