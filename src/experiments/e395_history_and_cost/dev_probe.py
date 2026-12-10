"""Matched one-step interventions on dissenting slots, one eligible dialogue per dev DB."""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent / "e394_budget_audit"))
from measure import G, Meter, make_prompters, module
from generate_full import signature
from mtsql.state.dialogue import TurnCommit


def main(ds):
    repo = OUT.parents[2]
    source = json.loads((OUT.parent / "e394_budget_audit/audit_report.json").read_text())
    runs = [repo / "src/runs" / r["run"] for r in source["datasets"][ds]["runs"][:7]]
    configs = [G.RunConfig.from_yaml(str(r / "config.yaml")) for r in runs]
    histories = []
    for run in runs:
        with (run / "traces.jsonl").open() as stream:
            histories.append({int(t["dialog_id"]): t for t in map(json.loads, stream) if t["turn_id"] == 0})
    dialogs = G.load_dialogues(ds, "dev")
    selected = {}
    tasks = []
    for did, d in enumerate(dialogs):
        db = d["database_id"]
        if db in selected or len(d["interaction"]) < 2:
            continue
        traces = [h[did] for h in histories]
        assert all(t["question"] == d["interaction"][0]["utterance"] and t["db_id"] == db
                   and t["history_mode"] == "response" and t["history_policy"] == "predicted" for t in traces)
        path = repo / "data" / ds / "database" / db / f"{db}.sqlite"
        sigs = [signature(t["pred_sql"], path) for t in traces]
        groups = [[k for k, s in enumerate(sigs) if s == sig] for sig in set(sigs) if sig is not None]
        majority = max(groups, key=len, default=[])
        if not 4 <= len(majority) <= 6:
            continue
        dissent = sorted(set(range(7)) - set(majority))
        selected[db] = dict(did=did, majority=majority, dissent=dissent)
        tasks.extend((did, k, min(majority), len(majority)) for k in dissent)
    (OUT / f"probe_manifest_{ds}.json").write_text(json.dumps(selected, indent=2))
    prompts = make_prompters(configs)
    drops = {c.demo_drop for c in configs}
    assert len(drops) == 1
    drop = drops.pop()
    G.TR._DROP = set(json.loads((repo / drop).read_text())) if drop else set()

    def commit(t):
        return TurnCommit(0, t["question"], t["pred_sql"], t["response"], t["sql_state"])

    def run(task):
        did, k, winner, votes = task
        db = dialogs[did]["database_id"]
        cfg = configs[k]
        G.TR._TLS.exclude_db = db if cfg.retrieval_exclude_same_db else None
        G.TR._TLS.partition = tuple(map(int,cfg.retrieval_partition.split("/"))) if cfg.retrieval_partition else None
        G.TR._TLS.excl = None
        d = dict(database_id=db, interaction=[dict(utterance=t["utterance"], query="")
                                               for t in dialogs[did]["interaction"][:2]])
        client = Meter(cfg.model, f"http://127.0.0.1:{8017+(did+k)%2}/v1", "EMPTY",
                       retries=1, backoff=0, think=cfg.think)
        client._client = client._client.with_options(max_retries=0, timeout=300)
        client.seed = None
        result = {}
        for mode in ["independent", "block_prev", "sql_prev"]:
            client.measurements = []
            state = G.DialogueState(str(did), db, [commit(histories[k][did])])
            module.intervene(state, mode, [commit(histories[winner][did])], winner, k, votes, False)
            tr = G._run_turn(cfg, client, prompts[k], state, did, d, 1)
            assert tr["response"].strip() and client.measurements
            result[mode] = dict(sql=tr["pred_sql"], requests=client.measurements)
        return dict(db=db, did=did, slot=k, arms=result)

    path = OUT / f"probe_{ds}.jsonl"
    completed = set()
    if path.exists():
        completed = {(r["did"], r["slot"]) for r in map(json.loads, path.read_text().splitlines())}
    with ThreadPoolExecutor(8) as pool, path.open("a") as stream:
        for row in pool.map(run, (t for t in tasks if t[:2] not in completed)):
            print(json.dumps(row), file=stream, flush=True)
    rows = list(map(json.loads, path.read_text().splitlines()))
    assert len(rows) == len(tasks) and {(r["did"], r["slot"]) for r in rows} == {t[:2] for t in tasks}


if __name__ == "__main__":
    main(sys.argv[1])
