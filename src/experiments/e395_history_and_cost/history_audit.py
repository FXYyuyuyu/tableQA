"""Paired dialogue bootstrap and matched-recipient first-follow-up diagnostic."""
import json
import pickle
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
SOURCE = OUT.parent / "e392_history_factorial"
MODES = ["independent", "shared_all", "block_prev", "sql_prev", "gated_sql_prev"]
METRICS = ["mean_chain", "coverage", "pair_both_wrong", "selected_qm", "selected_im"]


def summarize(counts, selected):
    wrong = 7 - counts
    return [len(counts), counts.sum()/7, (counts > 0).sum(),
            (wrong * (wrong - 1)).sum()/42, selected.sum(), selected.all()]


def compare(base, alternative, draws, dialog_counts=None):
    diff = alternative - base
    denom = base[:, 0]
    result = {}
    for j, metric in enumerate(METRICS, 1):
        weights = (np.ones_like(denom) if dialog_counts is None else dialog_counts) if metric == "selected_im" else denom
        delta = 100 * diff[:, j].sum() / weights.sum()
        estimates = 100 * diff[draws, j].sum(axis=1) / weights[draws].sum(axis=1)
        result[metric] = [round(float(x), 3) for x in (delta, *np.percentile(estimates, [2.5, 97.5]))]
    return result


def dataset(ds, labels):
    old = OUT.parent / "e383_baseline_interface" / f"pool_{ds}_scoped_values.json"
    inputs = {(t["did"], t["tid"]): t for t in json.loads(old.read_text())}
    systems = {}
    for m in MODES:
        rows = json.loads((SOURCE / f"selected_{ds}_{m}.json").read_text())
        systems[m] = {(r["did"], r["tid"]): r["labels"]["ts"] for r in rows}
        assert len(rows) == len(inputs) and systems[m].keys() == inputs.keys()
    samples = {group: {m: [] for m in MODES} for group in ["all", "followup"]}
    databases = {"all": [], "followup": []}
    bridge = []
    seen = set()
    with (SOURCE / f"dialogs_{ds}.jsonl").open() as stream:
        for dialogue in map(json.loads, stream):
            did = dialogue["did"]
            supports = {m: [] for m in MODES}
            for tid, turn in enumerate(dialogue["turns"]):
                key = did, tid
                t = inputs[key]
                assert key not in seen and t["db"] == dialogue["db"] and tid == turn["tid"]
                seen.add(key)
                correct = {}
                for m, arm in turn["arms"].items():
                    slots = []
                    for k, tr in enumerate(arm["chains"]):
                        assert tr["source_slot"] == k and tr["question"] == t["q"]
                        label = labels[ds, tr["pred_sql"], t["gold"], t["db"]]
                        assert not label["error"]
                        val = label["value"]
                        slots.append(val["labels"][val["sql"]]["normal"]["ts"])
                    assert len(slots) == 7
                    correct[m] = slots
                    supports[m].append(sum(slots))
                if tid == 0:
                    assert all(correct[m] == correct["independent"] for m in MODES)
                if tid == 1:
                    mask = [c["history_intervened"] for c in turn["arms"]["sql_prev"]["chains"]]
                    hybrid = [correct["block_prev"][k] if active else correct["independent"][k]
                              for k, active in enumerate(mask)]
                    bridge.append([sum(mask), sum(hybrid), any(hybrid),
                                   sum(correct["sql_prev"]), any(correct["sql_prev"])])
            databases["all"].append(dialogue["db"])
            if len(dialogue["turns"]) > 1:
                databases["followup"].append(dialogue["db"])
            for m, votes in supports.items():
                selected = np.array([systems[m][did, tid] for tid in range(len(votes))])
                for group, start in [("all", 0), ("followup", 1)]:
                    if len(votes) > start:
                        samples[group][m].append(summarize(np.array(votes[start:]), selected[start:]))
    assert seen == inputs.keys()
    rng = np.random.default_rng(395)
    results = {}
    for group, arms in samples.items():
        base = np.array(arms["independent"])
        draws = rng.integers(len(base), size=(10000, len(base)), dtype=np.int32)
        results[group] = {m: compare(base, np.array(arms[m]), draws) for m in MODES[1:]}
        dbs = np.array(databases[group])
        db_ids, db_counts = np.unique(dbs, return_counts=True)
        db_draws = rng.integers(len(db_ids), size=(10000, len(db_ids)), dtype=np.int32)
        def aggregate(rows):
            return np.array([np.array(rows)[dbs == db].sum(axis=0) for db in db_ids])
        results[group]["by_database"] = {m: compare(aggregate(base), aggregate(arms[m]), db_draws, db_counts)
                                         for m in MODES[1:]}
        results[group]["databases"] = len(db_ids)
        results[group]["turns"] = int(base[:, 0].sum())
    b = np.array(bridge)
    results["first_followup_matched_recipients"] = dict(
        turns=len(b), intervened_slots=int(b[:, 0].sum()), block_slots_correct=int(b[:, 1].sum()),
        sql_slots_correct=int(b[:, 3].sum()), block_only_covered=int(sum((b[:, 2]==1) & (b[:, 4]==0))),
        sql_only_covered=int(sum((b[:, 2]==0) & (b[:, 4]==1))))
    return results


if __name__ == "__main__":
    with (SOURCE / "candidate_cache.pkl").open("rb") as stream:
        labels = pickle.load(stream)
    result = {ds: dataset(ds, labels) for ds in ["sparc", "cosql"]}
    (OUT / "history_report.json").write_text(json.dumps(result, indent=2) + "\n")
