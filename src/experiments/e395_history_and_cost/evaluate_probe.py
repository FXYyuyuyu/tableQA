"""Score the three raw candidate arms on every official dev suite instance."""
import json
import sys
from functools import lru_cache
from pathlib import Path

OUT = Path(__file__).resolve().parent
REPO = OUT.parents[2]
sys.path[:0] = [str(REPO), str(REPO / "src"), str(OUT.parent / "e350_normalized_history")]
from bounded_match import compare_pair
from eval.exec_eval import postprocess, remove_distinct, replace_cur_year
from mtsql.data.loader import load_dialogues


@lru_cache(None)
def score(db, sql, gold):
    paths = sorted((REPO / "data/sparc/database-testsuite" / db).glob("*.sqlite"))
    assert paths and any(p.stem == db for p in paths)
    normalize = lambda s: replace_cur_year(remove_distinct(postprocess(s)))
    if not sql.strip():
        return False
    pred, target = normalize(sql), normalize(gold)
    return all(compare_pair(p, pred, target, "order by" in target.lower()) is True for p in paths)


def evaluate(ds):
    manifest = json.loads((OUT / f"probe_manifest_{ds}.json").read_text())
    expected = {(t["did"], k) for t in manifest.values() for k in t["dissent"]}
    dialogs = load_dialogues(ds, "dev")
    rows = list(map(json.loads, (OUT / f"probe_{ds}.jsonl").read_text().splitlines()))
    assert len(rows) == len(expected) and {(r["did"], r["slot"]) for r in rows} == expected
    results = []
    for row in rows:
        d = dialogs[row["did"]]
        assert row["db"] == d["database_id"]
        flags = {mode: score(row["db"], arm["sql"], d["interaction"][1]["query"])
                 for mode, arm in row["arms"].items()}
        results.append(dict(did=row["did"], slot=row["slot"], db=row["db"], flags=flags))
    comparisons = {}
    for a, b in [("block_prev", "independent"), ("sql_prev", "independent"), ("sql_prev", "block_prev")]:
        comparisons[f"{a}_vs_{b}"] = dict(
            wins=sum(r["flags"][a] and not r["flags"][b] for r in results),
            losses=sum(r["flags"][b] and not r["flags"][a] for r in results))
    return dict(databases=len(manifest), slots=len(results), correct={
        m: sum(r["flags"][m] for r in results) for m in results[0]["flags"]},
        paired=comparisons, cases=results)


if __name__ == "__main__":
    ds = sys.argv[1]
    (OUT / f"probe_scores_{ds}.json").write_text(json.dumps(evaluate(ds), indent=2) + "\n")
