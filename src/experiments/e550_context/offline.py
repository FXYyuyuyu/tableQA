"""Anonymous queries, frozen retrieval, then direction scoring."""

from collections import Counter
from multiprocessing import get_context
from random import Random
from unittest.mock import patch
from decision import HERE, STATUS, GROUPS, aligned, rank, index, r
import pair


def blind(task):
    qid, db, qs, previous, options = task
    result = rank(qs, previous, options, db)
    lexical = r.lexical

    def filtered(query):
        return [i for i in lexical(query) if r.bank[i]["db"] != db]

    with patch.object(r, "lexical", filtered):
        original = pair.retrieve(qs, previous, options, STATUS)
    assert original["old"] == result["old"]
    ids = dict(
        lexical=filtered(" ".join(qs))[3],
        e548b=result["old"][-1],
        e549=original["selected"][-1],
        dual=result["dual"],
        context=result["selected"][-1],
    )
    assert all(r.bank[i]["db"] != db for i in ids.values())
    return qid, dict(ids=ids, decision=result["decision"], rank=result["rank"], db=db)


def evaluate(rows, answers):
    examples, _ = index()
    report = {}
    for group, axes in [("overall", None), *GROUPS.items()]:
        counts = {name: Counter() for name in next(iter(rows.values()))["ids"]}
        for qid, row in rows.items():
            decision = {
                k: v for k, v in row["decision"].items() if axes is None or k in axes
            }
            if axes and not decision:
                continue
            for method, i in row["ids"].items():
                c = counts[method]
                pos, neg, _, _, _ = examples[i]
                c["n"] += 1
                c["hit"] += any(
                    pos.get(k) in v and (not neg or {pos[k], neg.get(k)} == set(v))
                    for k, v in decision.items()
                )
                pred = aligned(decision, pos, neg)
                if pred is None:
                    c["unknown"] += 1
                else:
                    c["correct" if pred == answers[qid] else "conflict"] += 1
                    c["paired"] += int(bool(neg))
                    c["paired_correct"] += int(bool(neg) and pred == answers[qid])
        report[group] = counts
    return report


if __name__ == "__main__":
    from mtsql.data.loader import load_dialogues

    train = load_dialogues("sparc", "train")
    rng = Random(550)
    tasks = []
    answers = {}
    for key, status in STATUS.items():
        if status != "usable":
            continue
        e = r.bank[int(key)]
        d = train[e["di"]]
        qs = [v["utterance"] for v in d["interaction"][: e["j"] + 1]]
        assert d["database_id"] == e["db"] and qs[-2:] == [e["prev_q"], e["cur_q"]]
        options = [e["gold"], e["model_sql"]]
        rng.shuffle(options)
        answers[key] = options.index(e["gold"])
        tasks.append((key, e["db"], qs, e["prev_sql"], options))
    index()
    with get_context("fork").Pool(8) as pool:
        rows = dict(pool.imap(blind, tasks, chunksize=10))
    r.g.write(HERE / "blind.json", rows)
    report = evaluate(rows, answers)
    r.g.write(HERE / "offline.json", report)
    print(report["overall"])
