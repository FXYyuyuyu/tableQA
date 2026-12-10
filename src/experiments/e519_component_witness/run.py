"""Paired test of component witnesses from outside both competing execution clusters."""
import importlib.util
import json
import os
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

HERE = Path(__file__).resolve().parent
EXPS = HERE.parent
sys.path.insert(0, str(EXPS / "e498_shared_selector"))
from build import components, exp, parts, signature, sources, sqlglot

spec = importlib.util.spec_from_file_location(
    "fixed_e498_baseline", EXPS / "e501_transition_replay/run.py"
)
baseline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(baseline)


NAMES = ("output", "filters", "grouping", "ordering", "limit", "distinct", "tables", "joins")
ARMS = ("question", "current", "transition")
SYSTEM = (
    "Resolve only the listed SQL component differences for the last user request in the dialogue. "
    "Unlisted components are held equal. Use table and column identifiers literally. "
    "Other query fragments, when given, are fallible hints. They can agree on one component "
    "and disagree on the rest. A previous fragment and its current fragment are from the same "
    "prior interpretation; judge whether that change matches the latest request. "
    "Use the user request to decide which set of components answers it. "
    "Reply with exactly A, B, or U if ambiguous."
)


def fragments(ds, db, sql):
    core = parts(ds, db, sql)
    if core is None:
        return None
    parsed = sqlglot.parse_one(sql, read="sqlite")
    if any(parsed.args.get(name) for name in ("having", "offset", "with_", "with", "qualify", "windows")):
        return None
    relation = components(ds, db, sql)[2][0]
    return (*core, relation)


def prepare(ds, split):
    features = json.loads((EXPS / "e498_shared_selector" / f"features_{split}_{ds}.json").read_text())
    _, base, pool, meta = sources(ds, split)
    assert len(features) == len(base) == len(pool) == len(meta)
    cases = {}
    outcomes = []
    # Keep e498's frozen per-dialogue selection as the common baseline.
    slots = list(baseline.base_slots(ds, split, features))
    for i, (f, b, p, m, slot) in enumerate(zip(features, base, pool, meta, slots)):
        assert (f["did"], f["tid"], f["db"]) == (b["did"], b["tid"], b["db"])
        inc = b["sql"] if slot is None else p["sqls"][slot]
        y = bool(f["base"] if slot is None else f["flags"][slot])
        outcomes.append(dict(did=b["did"], tid=b["tid"], db=b["db"], base=y, **dict.fromkeys(ARMS, y)))
        groups = f["g"]
        if not b["tid"] or len(groups) < 3:
            continue
        first, second = groups[:2]
        if len(first["slots"]) - len(second["slots"]) > 1:
            continue
        db = b["db"]
        inc_sig = signature(ds, db, inc)
        panels = [p["sqls"][g["slots"][0]] for g in (first, second)]
        side = next((k for k, s in enumerate(panels) if inc_sig is not None and signature(ds, db, s) == inc_sig), None)
        if side is None:
            continue
        alternative = (first, second)[1-side]["slots"][0]
        options = [fragments(ds, db, s) for s in (inc, p["sqls"][alternative])]
        if not all(options):
            continue
        jset = [j for j,(a,c) in enumerate(zip(*options)) if a != c]
        if not jset:
            continue
        cards = []
        for group in groups[2:]:
            # One witness per distinct execution cluster and component fragment.
            candidates = set()
            for k in group["slots"]:
                current = fragments(ds, db, p["sqls"][k])
                previous_sql = pool[i-1]["sqls"][k]
                previous = fragments(ds, db, previous_sql)
                if not current:
                    continue
                for j in jset:
                    if current[j] not in (options[0][j], options[1][j]):
                        continue
                    past = previous[j] if previous else None
                    candidates.add((j, current[j], past))
            # For a component, a cluster contributes at most one current interpretation.
            for j in jset:
                witnesses = {(value, past) for feat, value, past in candidates if feat == j}
                if len(witnesses) == 1:
                    value, past = next(iter(witnesses))
                    cards.append(dict(component=NAMES[j], current=value, previous=past))
        if not cards:
            continue
        raw_history = [r["q"] for r in meta[i-b["tid"]:i+1]]
        history = [question.rsplit("|",1)[-1] for question in raw_history]
        common = {NAMES[j]: options[0][j] for j in range(len(NAMES)) if j not in jset}
        contrast = [{NAMES[j]: option[j] for j in jset} for option in options]
        supports = [sum(c["current"] == v.get(c["component"]) for c in cards) for v in contrast]
        cases[i] = dict(did=b["did"],tid=b["tid"],db=db,context=history,full_context=raw_history,common=common,
                        contrast=contrast,cards=cards,supports=supports,
                        alternatives=[inc,p["sqls"][alternative]],alternative_ts=bool(f["flags"][alternative]))
    return cases, outcomes


def request_body(case, arm, swap):
    order = case["contrast"][::-1] if swap else case["contrast"]
    payload = dict(dialogue=case["context"], common=case["common"], A=order[0], B=order[1])
    if arm == "current":
        payload["other_query_fragments"] = [
            {k:v for k,v in card.items() if k!="previous"} for card in case["cards"]
        ]
    if arm == "transition":
        payload["other_query_fragments"] = case["cards"]
    return dict(model="Qwen3-8B",temperature=0,max_tokens=8,
                chat_template_kwargs=dict(enable_thinking=False),
                messages=[dict(role="system",content=SYSTEM),
                          dict(role="user",content=json.dumps(payload,ensure_ascii=False))])


def compare(rows, source, target):
    differences = Counter()
    by_dialogue = defaultdict(list)
    for row in rows:
        differences[int(row[target])-int(row[source])] += 1
        by_dialogue[row["did"]].append(row)
    dialogue_differences = Counter(int(all(r[target] for r in g))-int(all(r[source] for r in g)) for g in by_dialogue.values())
    return dict(QM=[differences[1],differences[-1]],IM=[dialogue_differences[1],dialogue_differences[-1]])


def main(ds, split):
    reasoned = bool(os.environ.get("REASONED"))
    suffix = "_reasoned" if reasoned else ""
    cases, rows = prepare(ds,split)
    print(ds,split,"triggered",len(cases),"dialogues",len({c["did"] for c in cases.values()}),flush=True)
    path = HERE / f"cases_{split}_{ds}{suffix}.json"
    path.write_text(json.dumps(cases, indent=2, ensure_ascii=False))
    if os.environ.get("PREFLIGHT"):
        return
    cases_path = HERE / f"results_{split}_{ds}{suffix}.json"
    jobs = [(i,arm,swap) for i in cases for arm in ARMS for swap in (False,True)]
    with httpx.Client(timeout=120, trust_env=False, transport=httpx.HTTPTransport(retries=2)) as client:
        def ask(job):
            i,arm,swap=job
            port=8017+int(cases[i]["did"])%2
            body = request_body(cases[i],arm,swap)
            if reasoned:
                payload = json.loads(body["messages"][1]["content"])
                payload["dialogue"] = cases[i]["full_context"]
                body["messages"][1]["content"] = json.dumps(payload,ensure_ascii=False)
                body["messages"][0]["content"] = SYSTEM.rsplit("Reply",1)[0] + (
                    "Identify the exact wording that resolves a meaningful difference, or explain why "
                    "it is ambiguous, in at most two short sentences. Finish with DECISION=A, "
                    "DECISION=B, or DECISION=U on a new line.")
                body["max_tokens"] = 192
            response=client.post(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 json=body)
            response.raise_for_status()
            value=(response.json()["choices"][0]["message"]["content"] or "").strip()
            if reasoned:
                match = re.search(r"(?im)^\s*DECISION\s*=\s*([ABU])\b",value)
                return (match[1].upper() if match else "U"),value
            return (value if re.fullmatch("[ABU]\.?",value) else "U").rstrip("."),value
        with ThreadPoolExecutor(max_workers=16) as executor:
            answers = dict(zip(jobs,executor.map(ask,jobs)))
    for i,c in cases.items():
        for arm in ARMS:
            records = [answers[i,arm,swap] for swap in (False,True)]
            pick_pair = [answer for answer,_ in records]
            c[arm] = dict(answers=pick_pair,raw=[raw for _,raw in records],flip=pick_pair==["B","A"])
            if c[arm]["flip"]:
                rows[i][arm] = c["alternative_ts"]
    comparisons = [("base",a) for a in ARMS] + [("question","current"),("current","transition"),("question","transition")]
    report = {f"{b}-{a}":compare(rows,a,b) for a,b in comparisons}
    cases_path.write_text(json.dumps(dict(report=report,cases=cases,outcomes=rows),indent=2,ensure_ascii=False))
    print(ds,split,report,flush=True)


if __name__=="__main__":
    main(*sys.argv[1:])
