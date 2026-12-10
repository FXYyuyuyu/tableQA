"""Feed new pools through the frozen dual-view dev evaluator, including e286 and submission rewrites."""
import copy
import json
import os
import shutil
import sys
import types
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
SELECTION = HERE.parent / "e393_repair_contribution"
EXPERIMENT = sys.argv[1]
assert EXPERIMENT in ("sampling","history","scale","parser_replay","rescue","frozen_ref","first_reallocation")
OUTPUT = HERE / EXPERIMENT
OUTPUT.mkdir(exist_ok=True)
ARMS = ["reference7","sc7","sc8","no_lesson","no_shape_value","no_chain_extras"] if EXPERIMENT == "sampling" else ["independent","shared_all"]
if EXPERIMENT == "scale":
    ARMS = ["q4b","q8b","q14b"]
if EXPERIMENT == "parser_replay":
    ARMS = ["compatibility"]
if EXPERIMENT in ("rescue","frozen_ref"):
    ARMS = [EXPERIMENT]
if EXPERIMENT == "first_reallocation":
    ARMS = ["first_reallocation"]
os.environ.update(EXPERIMENT_OUT=str(OUTPUT), EXPERIMENT_MODES=",".join(["baseline","typed_select",*ARMS]))
sys.path.insert(0, str(HERE.parent/"e350_normalized_history"))


def bounded_execution_match(db, prediction, gold, plug_value, keep_distinct, progress):
    from bounded_match import compare_pair
    from eval.exec_eval import postprocess, remove_distinct, replace_cur_year
    assert not plug_value and not keep_distinct
    normalize = lambda s: replace_cur_year(remove_distinct(postprocess(s)))
    prediction, gold = normalize(prediction), normalize(gold)
    paths = [p for p in Path(db).parent.iterdir() if ".sqlite" in p.name]
    assert paths and Path(db) in paths
    # These two projections have three columns; their reference has two.
    # With nonempty gold output no row permutation can make them equal.
    if Path(db).parent.name == "wta_1":
        import sqlite3
        for side, noun in [("loser","loss"),("winner","win")]:
            candidate = f"SELECT {side}_name, COUNT(*) AS {noun}_count, (SELECT ranking_points FROM rankings WHERE player_id = (SELECT player_id FROM players WHERE last_name = {side}_name LIMIT 1)) AS ranking_points FROM matches GROUP BY {side}_name ORDER BY {noun}_count DESC LIMIT 1"
            if prediction.lower() == normalize(candidate).lower():
                with sqlite3.connect(f"file:{db}?mode=ro",uri=True) as conn:
                    reference = conn.execute(gold)
                    if len(reference.description) != 3 and reference.fetchone() is not None:
                        return 0
    return int(all(compare_pair(p,prediction,gold,"order by" in gold.lower()) is True for p in paths))


def frozen_inputs(ds, rows):
    audit = json.loads((HERE.parent/"e394_budget_audit/audit_report.json").read_text())
    source = audit["datasets"][ds]["runs"]
    def read_run(run):
        with (REPO/"src/runs"/run/"traces.jsonl").open() as f:
            traces = {(str(t["dialog_id"]),t["turn_id"]):t for t in map(json.loads,f)}
        assert len(traces) == len(rows)
        out = []
        for t in rows:
            tr = traces[t["did"],t["tid"]]
            assert tr["db_id"] == t["db"] and tr["question"] == t["q"]
            out.append(tr["pred_sql"] or "")
        return out
    result = {"reference7":list(zip(*(read_run(r["run"]) for r in source[:7])))}
    if EXPERIMENT == "first_reallocation":
        pools=[list(pool) for pool in result["reference7"]]
        for slot,run in zip((2,6),source[7:9]):
            for i,sql in enumerate(read_run(run["run"])):
                if rows[i]["tid"] == 0:
                    pools[i][slot]=sql
        return {EXPERIMENT:pools}
    if EXPERIMENT in ("rescue","frozen_ref"):
        dialogs = {did: json.loads((OUTPUT/ds/(did+".json")).read_text()) for did in {r["did"] for r in rows}}
        assert all(dialogs[r["did"]]["db"] == r["db"] for r in rows)
        return {EXPERIMENT: [dialogs[r["did"]]["turns"][r["tid"]]["sql"] for r in rows]}
    if EXPERIMENT == "parser_replay":
        from replay_parser import replay
        return {"compatibility": replay(ds, rows)}
    if EXPERIMENT == "sampling":
        assert len(source[7:]) == 8
        result["sc8"] = list(zip(*(read_run(r["run"]) for r in source[7:])))
        result["sc7"] = [r[:7] for r in result["sc8"]]
        replacements = ["e312d_p0","e312d_p3"] if ds=="sparc" else ["e316c_p0","e316c_p3"]
        import yaml
        cols = {}
        for k,run,allowed in zip([0,3],replacements,[{"lesson_bank"},{"chain_shape_fix","value_hints","answer_shape"}]):
            def config(name):
                return yaml.safe_load((REPO/"src/runs"/name/"config.yaml").read_text())
            a,b = config(source[k]["run"]),config(run)
            assert {key for key in a.keys() | b.keys() if a.get(key)!=b.get(key)}-{"run_name","base_url"} == allowed
            cols[k] = read_run(run)
        for name,slots in [("no_lesson",[0]),("no_shape_value",[3]),("no_chain_extras",[0,3])]:
            modified = [list(r) for r in result["reference7"]]
            for i,r in enumerate(modified):
                for k in slots:
                    r[k] = cols[k][i]
            result[name] = modified
    else:
        for m in ARMS:
            result[m] = []
        for m in ARMS:
            arm = m if EXPERIMENT=="history" else "independent"
            folder = HERE if EXPERIMENT=="history" or m=="q8b" else HERE/m
            previous = None
            for t in rows:
                if t["did"] != previous:
                    dialogue = json.loads((folder/ds/(t["did"]+".json")).read_text())
                    assert dialogue["did"] == t["did"] and dialogue["db"] == t["db"]
                    previous = t["did"]
                c = dialogue["turns"][t["tid"]]["arms"][arm]["chains"]
                assert len(c)==7 and all(tr["question"]==t["q"] for tr in c)
                result[m].append([tr["pred_sql"] or "" for tr in c])
        del result["reference7"]
    return result


def build_tables(rows, formal, ds, S, r4):
    from uncast import uncast
    known = {}
    for t,ft in zip(rows,formal):
        for proxy,core in zip(t["cands"],ft["cands"]):
            key = proxy["raw"],t["db"]
            pair = tuple({k:c[k] for k in ("raw","sql","r4")} for c in (proxy,core))
            if key in known:
                if known[key] != pair:
                    known[key] = None
            else:
                known[key] = pair
    @lru_cache(None)
    def prepare(sql, db):
        if known.get((sql,db)) is not None:
            return known[sql,db]
        repaired = S.rep(sql,db)
        core = uncast(r4.get((repaired,db),repaired))
        _,(proxy,hit) = S._prep_one((sql,db))
        return dict(raw=sql,sql=proxy,r4=hit),dict(raw=repaired,sql=core,r4=(repaired,db) in r4)
    out = {"typed_select": (rows,formal)}
    for mode,raw in frozen_inputs(ds,rows).items():
        proxy,core = copy.deepcopy(rows),copy.deepcopy(rows)
        for i,t in enumerate(rows):
            candidates = [prepare(sql,t["db"]) for sql in raw[i]]
            if mode in ("frozen_ref","first_reallocation"):
                for k,sql in enumerate(raw[i]):
                    if sql == t["cands"][k]["raw"]:
                        candidates[k]=(rows[i]["cands"][k],formal[i]["cands"][k])
            for view,table in enumerate([proxy,core]):
                table[i]["cands"] = [dict(c[view],slot=k) for k,c in enumerate(candidates)]
        if mode == "reference7":
            assert all([c["raw"] for c in a["cands"]] == [c["raw"] for c in b["cands"]] for a,b in zip(proxy,rows))
        out[mode] = (proxy,core)
    return out


def record_results(report,data,work):
    for ds,d in data.items():
        expected = load_predictions(HERE.parent/f"e358_select_fullstack/pred_{ds}_typed_select.sql",d["rows"])
        assert d["final"]["typed_select"] == expected
        results = []
        for i,t in enumerate(d["rows"]):
            def label(sql):
                val = work["label",(ds,sql or "SELECT *",t["gold"],t["db"])]
                assert not val["error"]
                return val["value"]
            arms = {}
            for mode in ["typed_select",*ARMS]:
                flags = [label(c["sql"])["ts"] for c in d["views"][mode][1][i]["cands"]]
                arms[mode] = dict(support=sum(flags),slots=flags,final=label(d["final"][mode][i]))
            results.append(dict(did=t["did"],tid=t["tid"],db=t["db"],arms=arms))
        (OUTPUT/f"paired_{ds}.json").write_text(json.dumps(results))
    report["protocol"] = "e396_full_dev_" + EXPERIMENT


def run(execution_sql=None):
    # Keep the validated selector, pool workers, robust-subcluster logic and frozen rewrites verbatim.
    code = (SELECTION/"expanded_evaluator.txt").read_text()
    def replace(a,b):
        nonlocal code
        assert code.count(a)==1, a
        code = code.replace(a,b)
    replace("ROOT=HERE.parents[2]", "ROOT=HERE.parents[3]")
    replace("if time.monotonic()-start>10:UNKNOWN=", "if time.monotonic()-start>120:UNKNOWN=")
    replace("return rows\n\n\ndef init_worker", "return rows,r4\n\n\ndef init_worker")
    replace("formal=formal_candidates(ds,rows,S)", "formal,r4=formal_candidates(ds,rows,S)")
    replace("raw,rep=variants(rows,formal,ds,S)\n        data[ds].update(raw=raw,rep=rep)\n        tables=[rows,formal,raw,rep]",
            "views=build_tables(rows,formal,ds,S,r4)\n        data[ds]['views']=views\n        tables=[rows,formal]+[table for pair in views.values() for table in pair]")
    replace("if mode in ['no_repair','join_value_only']:\n                    table=copy.deepcopy(d['raw' if mode=='no_repair' else 'rep']);core=copy.deepcopy(table)",
            "if mode in d['views']:\n                    table,core=copy.deepcopy(d['views'][mode])")
    replace("for name in ['raw','rep','formal']:\n                for t in d[name]:",
            "for _,core in d['views'].values():\n                for t in core:")
    # A changed literal outside the winning group can change the perturbation instances.
    replace("p['evidence_cols'])", "p['evidence_cols'],G.sql_literals([c['sql'] for c in p['t']['cands'] if c['sql']]) if p['mem'] else None)")
    replace("extra(report,data,work)", "record_results(report,data,work)")
    if execution_sql is not None:
        replace("except sqlite3.Error:result=None", "except (sqlite3.Error,sqlite3.Warning):result=None")
        replace("except sqlite3.Error as exc:", "except (sqlite3.Error,sqlite3.Warning) as exc:")
        replace("cur.execute(sql);cols=", "cur.execute(execution_sql(db,sql));cols=")
    cache = OUTPUT/"work_cache.pkl"
    if not cache.exists():
        source = HERE/"history" if EXPERIMENT in ("parser_replay","rescue","frozen_ref") else SELECTION
        if EXPERIMENT == "first_reallocation":
            source = HERE/"sampling"
        shutil.copy2(source/"work_cache.pkl", cache)
    frozen = types.ModuleType("frozen_dev_eval")
    sys.modules[frozen.__name__] = frozen
    ns = frozen.__dict__
    ns.update(globals(), __name__="frozen_dev_eval")
    ns["execution_sql"] = execution_sql
    exec(compile(code,str(OUTPUT/"frozen_evaluator.py"),"exec"),ns)
    # Access the frozen helper without overwriting the experiment directory constant.
    globals()["load_predictions"] = ns["load_predictions"]
    ns["main"]()


if __name__ == "__main__":
    run()
