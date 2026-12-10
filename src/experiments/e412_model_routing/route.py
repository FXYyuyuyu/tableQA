"""Route two frozen seven-chain submissions using only execution support."""
import hashlib
import json
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from contextlib import closing
from functools import lru_cache
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
EXPS = OUT.parent
ROOT = OUT.parents[2]
sys.path.insert(0, str(EXPS / "e404_blind_followup"))
from evaluate import compare, truth


def read(path):
    return json.loads(path.read_text())


@lru_cache(maxsize=50000)
def signature(ds, db, sql):
    if not sql:
        return None
    uri = f"file:{ROOT}/data/{ds}/database/{db}/{db}.sqlite?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as con:
        con.text_factory = lambda value: value.decode(errors="replace")
        deadline = time.monotonic() + 5
        con.set_progress_handler(lambda: int(time.monotonic() > deadline), 10000)
        try:
            cursor = con.execute(sql)
            rows = cursor.fetchmany(20001)
            if len(rows) > 20000 or cursor.description is None:
                return None
            if not rows:
                return tuple(column[0].lower() for column in cursor.description)
            values = sorted(tuple(map(str, row)) for row in rows)
            return len(cursor.description), hashlib.sha256(repr(values).encode()).digest()
        except sqlite3.Error:
            return None


def load_traces(run):
    with (ROOT / "src/runs" / run / "traces.jsonl").open() as handle:
        return {(str(t["dialog_id"]), t["turn_id"]): t for t in map(json.loads, handle)}


def load_sql(path):
    return [sql for sql in path.read_text().splitlines() if sql.strip()]


def switch(ds, db, baseline, alternative, original_chains, alternative_chains):
    def support(chains):
        return Counter(signature(ds, db, tr["pred_sql"]) for tr in chains)
    original = support(original_chains)
    other = support(alternative_chains)
    return (other[alternative] > original[baseline]
            and other[alternative] + original[alternative] > original[baseline] + other[baseline])


def replay(ds, alternative):
    archive = EXPS / "e396_dev_history"
    pool = archive / ("sampling" if alternative == "sc7" else "scale")
    rows = read(pool / f"paired_{ds}.json")
    baseline = load_sql(pool / f"pred_{ds}_typed_select.sql")
    alt = load_sql(pool / f"pred_{ds}_{alternative}.sql")
    assert baseline == load_sql(EXPS / f"e358_select_fullstack/pred_{ds}_typed_select.sql")
    assert len(rows) == len(baseline) == len(alt)
    runs = read(EXPS / "e394_budget_audit/audit_report.json")["datasets"][ds]["runs"]
    original = [load_traces(r["run"]) for r in runs[:7]]
    sampling = [load_traces(r["run"]) for r in runs[7:14]] if alternative == "sc7" else []
    traces = archive if alternative == "q8b" else archive / alternative

    @lru_cache(None)
    def dialogue(did):
        return read(traces / ds / f"{did}.json")

    events = []
    for row, old_sql, new_sql in zip(rows, baseline, alt):
        did, turn, db = row["did"], row["tid"], row["db"]
        old = signature(ds, db, old_sql)
        new = signature(ds, db, new_sql)
        adopt = False
        if old is not None and new is not None and old != new:
            first = [run[did, turn] for run in original]
            second = ([run[did, turn] for run in sampling] if sampling else
                      dialogue(did)["turns"][turn]["arms"]["independent"]["chains"])
            assert len(first) == len(second) == 7
            assert all(t["question"] == first[0]["question"] and t["db_id"] == db for t in first + second)
            adopt = switch(ds, db, old, new, first, second)
        # Look up official labels only after the routing decision.
        before = row["arms"]["typed_select"]["final"]
        after = row["arms"][alternative if adopt else "typed_select"]["final"]
        events.append(dict(did=did, tid=turn, db=db, switched=adopt, sql=new_sql if adopt else old_sql,
                           before=before, after=after))
    return events


def main(alternative="q14b", output_dir=OUT):
    report = {}
    for ds in ("sparc", "cosql"):
        events = replay(ds, alternative)
        groups = defaultdict(list)
        counts = Counter()
        for row in events:
            groups[row["did"]].append(row)
            counts["switched"] += row["switched"]
            counts["won"] += row["after"]["ts"] and not row["before"]["ts"]
            counts["lost"] += row["before"]["ts"] and not row["after"]["ts"]
        after, before = (np.array([truth([row[key] for row in group]) for group in groups.values()])
                         for key in ("after", "before"))
        changes = after[:, 5] - before[:, 5]
        dbs = np.array([group[0]["db"] for group in groups.values()])
        score = compare(after, before, dbs)
        report[ds] = dict(score, counts=dict(counts, dialogue_wins=int((changes > 0).sum()),
                                            dialogue_losses=int((changes < 0).sum())),
                          db_dialogue_net={db: int(changes[dbs == db].sum()) for db in sorted(set(dbs))})
        print(ds, np.round(score["score"], 2), report[ds]["counts"], flush=True)
        (output_dir / f"paired_{ds}.json").write_text(json.dumps(events))
    (output_dir / "report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
