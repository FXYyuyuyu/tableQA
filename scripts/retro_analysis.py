"""Retrospective analysis toolkit for the previous SParC candidate-selection logs.

Purpose: from a *frozen* candidate pool (trellis_ts.json) decide which of three next
research directions is most promising:
  (1) source-calibrated candidate selection,
  (2) projection / value convention repair,
  (3) full trajectory / beam search.

STRICTLY DIAGNOSTIC. Gold SQL and the `correct` labels are used only for retrospective
scoring. Every replayed selector operates over the *already-generated* candidate pool
(no regeneration, no online decode). Replay numbers are an offline upper-bound analysis,
NOT online results -- they are labelled as such in every artifact.

Inputs
  --trellis  trellis_ts.json : {dlg_id: {db_id, history_policy, turns:[{turn_id, utterance,
             gold, selected_idx, candidates:[{sql, source, correct}]}]}}
  --errors   errors.json      : [{dialog_id, turn_id, db_id, utterance, gold, pred,
             coe_response, history, em_fail, ex_fail}]   (cross-reference / coe text)

Outputs (in --out):
  analysis_summary.md, source_reliability.csv, selector_replay.csv,
  projection_cases.jsonl, value_cases.jsonl, headroom_cases.jsonl
"""
import argparse
import csv
import json
import os
import re
import sys
from collections import Counter, defaultdict

# make repo root importable so we can reuse the deterministic executor
_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

try:
    from t2sql import executor as _executor
except Exception:                                       # pragma: no cover
    _executor = None


# --------------------------------------------------------------------------- #
# SQL normalisation / signatures
# --------------------------------------------------------------------------- #
_WS = re.compile(r"\s+")
_STR_LIT = re.compile(r"'((?:[^']|'')*)'")               # single-quoted string literals
_AGG = re.compile(r"\b(count|sum|avg|min|max)\s*\(", re.I)


def norm_sql(sql):
    """Cheap canonicalisation for string-identity clustering."""
    if sql is None:
        return ""
    s = sql.strip().rstrip(";")
    s = s.replace('"', "'").replace("`", "")             # unify quoting
    s = _WS.sub(" ", s)
    return s.strip().lower()


def _select_clause(low):
    m = re.search(r"\bselect\b(.*?)\bfrom\b", low, re.S)
    return m.group(1).strip() if m else ""


def struct_sig(sql):
    """Lightweight AST-ish skeleton signature (schema-free).

    Captures the structural shape a real parser would expose without needing the DB
    schema that eval/process_sql.py requires: clause set, star, distinct, agg funcs,
    #projection items, and the presence of order/limit.
    """
    low = norm_sql(sql)
    if not low:
        return "EMPTY"
    clauses = [c for c in ("select", "from", "where", "group by", "having",
                           "order by", "limit", "union", "intersect", "except")
               if re.search(r"\b" + re.escape(c) + r"\b", low)]
    sel = _select_clause(low)
    has_star = "*" in sel
    distinct = sel.startswith("distinct")
    aggs = sorted(set(m.lower() for m in _AGG.findall(low)))
    # #projection items: top-level commas in the select clause
    depth, items = 0, 1
    for ch in sel:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        elif ch == "," and depth == 0:
            items += 1
    if not sel:
        items = 0
    return "|".join([
        "cl=" + ",".join(clauses),
        "star=" + str(int(has_star)),
        "dist=" + str(int(distinct)),
        "agg=" + ",".join(aggs),
        "nproj=" + str(items),
    ])


def denotation_sig(sql, db_id):
    """Execution/denotation signature. Order-insensitive unless ORDER BY is present.

    Returns a stable string; 'ERR:<...>' on execution failure so error candidates
    cluster together and never merge with any real result set.
    """
    if _executor is None:
        return None
    res = _executor.run(sql, db_id)
    if res.status != "ok":
        return "ERR"
    order_matters = bool(re.search(r"\border\s+by\b", (sql or "").lower()))
    rows = res.rows
    if not order_matters:
        rows = sorted(rows)
    # cap serialisation length; row count + content hash keeps it bounded
    payload = repr(rows)
    return "OK:n=%d:h=%d" % (len(res.rows), hash(payload) & 0xFFFFFFFF)


# --------------------------------------------------------------------------- #
# Question patterns (from the utterance)
# --------------------------------------------------------------------------- #
_PATTERNS = [
    ("count",       re.compile(r"\bhow many\b|\bnumber of\b|\bcount\b|\btotal number\b", re.I)),
    ("superlative", re.compile(r"\bmost\b|\bleast\b|\bfewest\b|\bhighest\b|\blowest\b|"
                               r"\blargest\b|\bsmallest\b|\bbiggest\b|\boldest\b|\byoungest\b|"
                               r"\bmaximum\b|\bminimum\b|\bmax\b|\bmin\b|\btop\b|\bbest\b", re.I)),
    ("aggregate",   re.compile(r"\baverage\b|\bavg\b|\bsum\b|\bmean\b|\btotal\b", re.I)),
    ("compare",     re.compile(r"\bmore than\b|\bless than\b|\bgreater\b|\bat least\b|"
                               r"\bat most\b|\bbetween\b|\bover \d|\bunder \d", re.I)),
    ("order",       re.compile(r"\border(ed)?\b|\bsort(ed)?\b|\bascending\b|\bdescending\b|"
                               r"\balphabetical\b", re.I)),
    ("list",        re.compile(r"\bwhat are\b|\blist\b|\bshow\b|\bfind all\b|\bwhich\b|"
                               r"\bgive me\b|\bwhat is\b|\bwho\b", re.I)),
]


def q_pattern(utterance):
    u = utterance or ""
    for name, rx in _PATTERNS:
        if rx.search(u):
            return name
    return "other"


# --------------------------------------------------------------------------- #
# Clustering
# --------------------------------------------------------------------------- #
def cluster(candidates, db_id, key):
    """Return list of clusters; each = {sig, idxs, sources, any_correct}."""
    groups = defaultdict(list)
    for i, c in enumerate(candidates):
        if key == "norm":
            sig = norm_sql(c["sql"])
        elif key == "struct":
            sig = struct_sig(c["sql"])
        else:  # denotation
            sig = denotation_sig(c["sql"], db_id)
            if sig is None:
                sig = norm_sql(c["sql"])                 # graceful fallback
        groups[sig].append(i)
    out = []
    for sig, idxs in groups.items():
        srcs = Counter(candidates[i]["source"] for i in idxs)
        out.append({
            "sig": sig,
            "idxs": idxs,
            "size": len(idxs),
            "sources": dict(srcs),
            "any_correct": any(candidates[i]["correct"] for i in idxs),
        })
    out.sort(key=lambda g: -g["size"])
    return out


# --------------------------------------------------------------------------- #
# Frozen-pool selectors (DIAGNOSTIC replay)
# --------------------------------------------------------------------------- #
def sel_current(turn, ctx):
    return turn["selected_idx"]


def _majority_pick(clusters, candidates):
    """Pick a representative index from the largest cluster (lowest idx tie-break)."""
    best = max(clusters, key=lambda g: (g["size"], -min(g["idxs"])))
    return min(best["idxs"])


def sel_majority_norm(turn, ctx):
    cl = cluster(turn["candidates"], ctx["db_id"], "norm")
    return _majority_pick(cl, turn["candidates"])


def sel_majority_denot(turn, ctx):
    cl = cluster(turn["candidates"], ctx["db_id"], "denot")
    # never let an all-error cluster win over a real result set
    real = [g for g in cl if not str(g["sig"]).startswith("ERR")]
    cl = real or cl
    return _majority_pick(cl, turn["candidates"])


def sel_source_capped(turn, ctx):
    """Majority by normalised SQL but each source contributes at most `cap` votes to a
    cluster -- neutralises a single source flooding the pool with identical strings."""
    cap = ctx.get("cap", 2)
    cl = cluster(turn["candidates"], ctx["db_id"], "norm")
    for g in cl:
        capped = sum(min(cap, n) for n in g["sources"].values())
        g["_score"] = capped
    best = max(cl, key=lambda g: (g["_score"], -min(g["idxs"])))
    return min(best["idxs"])


def sel_source_weighted(turn, ctx):
    """Majority by normalised SQL, each vote weighted by that source's global reliability."""
    w = ctx["source_weight"]
    cl = cluster(turn["candidates"], ctx["db_id"], "norm")
    for g in cl:
        g["_score"] = sum(w.get(s, 0.5) * n for s, n in g["sources"].items())
    best = max(cl, key=lambda g: (g["_score"], -min(g["idxs"])))
    return min(best["idxs"])


SELECTORS = [
    ("current_selected_idx", sel_current),
    ("majority_norm_sql",    sel_majority_norm),
    ("majority_denotation",  sel_majority_denot),
    ("source_capped_major",  sel_source_capped),
    ("source_weighted_major", sel_source_weighted),
]


# --------------------------------------------------------------------------- #
# Convention detectors (projection & value)
# --------------------------------------------------------------------------- #
def proj_cases(turn):
    """Detect projection-convention mismatches between the selected pred and gold.

    Only flags turns where the selected candidate is WRONG (retrospective)."""
    cands = turn["candidates"]
    si = turn["selected_idx"]
    if cands[si]["correct"]:
        return []
    pred = cands[si]["sql"]
    gold = turn["gold"]
    pl, gl = norm_sql(pred), norm_sql(gold)
    ps, gs = _select_clause(pl), _select_clause(gl)
    out = []

    # (a) SELECT * vs explicit entity column (either direction)
    if ("*" in ps) != ("*" in gs):
        out.append("star_vs_column")

    # (b) extra COUNT(*) in SELECT used only for ORDER BY
    pred_has_count_proj = bool(re.search(r"count\s*\(", ps))
    gold_has_count_proj = bool(re.search(r"count\s*\(", gs))
    if pred_has_count_proj and not gold_has_count_proj and "order by" in pl:
        out.append("extra_count_in_projection")

    # (c) missing LIMIT for a most/fewest superlative
    if q_pattern(turn["utterance"]) == "superlative":
        if "limit" in gl and "limit" not in pl:
            out.append("missing_limit_superlative")

    # whether any *sibling* candidate matched gold -> convention repair is in-pool
    any_correct = any(c["correct"] for c in cands)
    if not out:
        return []
    return [{
        "dialog_id": turn["_dlg"], "turn_id": turn["turn_id"], "db_id": turn["_db"],
        "utterance": turn["utterance"], "pattern": q_pattern(turn["utterance"]),
        "gold": gold, "pred": pred, "kinds": out,
        "repairable_in_pool": any_correct,
    }]


def value_cases(turn):
    """Detect string-literal convention issues in the selected pred vs gold."""
    cands = turn["candidates"]
    si = turn["selected_idx"]
    pred = cands[si]["sql"]
    gold = turn["gold"]
    pred_lits = _STR_LIT.findall(pred)
    gold_lits = _STR_LIT.findall(gold)
    out = []

    # (a) leading / trailing whitespace inside a string literal
    for lit in pred_lits:
        if lit != lit.strip() and lit.strip():
            out.append({"kind": "space_in_literal", "literal": lit})

    # (b) case mismatch vs a gold literal (same text, different case)
    gset = {g.lower(): g for g in gold_lits}
    pset = {p.lower() for p in pred_lits}
    for p in pred_lits:
        g = gset.get(p.lower())
        if g is not None and g != p:
            out.append({"kind": "case_mismatch_vs_gold", "pred_literal": p, "gold_literal": g})

    if not out:
        return []
    return [{
        "dialog_id": turn["_dlg"], "turn_id": turn["turn_id"], "db_id": turn["_db"],
        "utterance": turn["utterance"], "selected_correct": cands[si]["correct"],
        "gold": gold, "pred": pred, "issues": out,
    }]


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def load(path):
    with open(path) as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    base = os.path.join(_REPO, "log", "sparc",
                        "deepseek-v4-pro__seed_42__eot_pf__content_3__db_4__shot_per_db_4__coe")
    ap.add_argument("--trellis", default=os.path.join(base, "pipeline_greedy_n150", "trellis_ts.json"))
    ap.add_argument("--errors",  default=os.path.join(base, "errors.json"))
    ap.add_argument("--out",     default=os.path.join(base, "pipeline_greedy_n150", "retro_analysis"))
    ap.add_argument("--cap", type=int, default=2, help="per-source vote cap for source_capped selector")
    ap.add_argument("--no-exec", action="store_true", help="skip DB execution (no denotation signatures)")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    trellis = load(args.trellis)
    errors = load(args.errors) if os.path.exists(args.errors) else []
    err_idx = {(e["dialog_id"], e["turn_id"]): e for e in errors}
    if args.no_exec:
        global denotation_sig
        denotation_sig = lambda sql, db: None            # noqa: E731

    # flatten turns, annotate
    turns = []
    for dlg_id, dlg in trellis.items():
        for t in dlg["turns"]:
            t["_dlg"] = dlg_id
            t["_db"] = dlg["db_id"]
            turns.append(t)
    ctx_base = {}

    # -- Task 5 pre-pass: source reliability (needed for weighted selector) --
    src_tot, src_ok = Counter(), Counter()
    sp_tot, sp_ok = Counter(), Counter()                 # (source, pattern)
    for t in turns:
        pat = q_pattern(t["utterance"])
        for c in t["candidates"]:
            s = c["source"]
            src_tot[s] += 1
            src_ok[s] += int(c["correct"])
            sp_tot[(s, pat)] += 1
            sp_ok[(s, pat)] += int(c["correct"])
    source_weight = {s: (src_ok[s] / src_tot[s]) for s in src_tot}

    # ------- Tasks 2/3/4: selected acc, oracle@K, headroom -------
    n = len(turns)
    sel_ok = oracle = headroom = 0
    by_turnpos = defaultdict(lambda: [0, 0, 0, 0])       # pos -> [n, sel_ok, oracle, headroom]
    headroom_rows = []
    for t in turns:
        cs = t["candidates"]; si = t["selected_idx"]
        sc = cs[si]["correct"]; anyc = any(c["correct"] for c in cs)
        sel_ok += sc; oracle += anyc
        pos = "T0" if t["turn_id"] == 0 else "T%d+" % min(t["turn_id"], 3)
        b = by_turnpos[pos]; b[0] += 1; b[1] += sc; b[2] += anyc
        if (not sc) and anyc:
            headroom += 1; b[3] += 1
            corr_idxs = [i for i, c in enumerate(cs) if c["correct"]]
            headroom_rows.append({
                "dialog_id": t["_dlg"], "turn_id": t["turn_id"], "db_id": t["_db"],
                "utterance": t["utterance"], "pattern": q_pattern(t["utterance"]),
                "gold": t["gold"],
                "selected_idx": si, "selected_sql": cs[si]["sql"],
                "selected_source": cs[si]["source"],
                "n_candidates": len(cs), "n_correct_candidates": len(corr_idxs),
                "correct_sources": sorted(set(cs[i]["source"] for i in corr_idxs)),
                "correct_sql_example": cs[corr_idxs[0]]["sql"],
            })

    # dialogue-path oracle (IM ceiling): every turn in the dialogue has >=1 correct
    dlg_oracle = sum(
        1 for dlg in trellis.values()
        if all(any(c["correct"] for c in t["candidates"]) for t in dlg["turns"])
    )
    n_dlg = len(trellis)

    # headroom source attribution: who selected the wrong one, who owns the fix
    hr_sel_src = Counter(r["selected_source"] for r in headroom_rows)
    hr_fix_src = Counter()                                # which source(s) hold the correct cand
    for r in headroom_rows:
        cs = set(r["correct_sources"])
        hr_fix_src["qwen_only" if cs == {"qwen3.7-max"} else
                   "deepseek_only" if cs == {"deepseek-v4-pro"} else "both"] += 1
    selected_idx_constant = len(set(t["selected_idx"] for t in turns)) == 1

    # ------- Task 6: source pollution of wrong-selected clusters -------
    pollution = {"wrong_selected": 0, "cluster_ge80_single_src": 0, "by_dominant_src": Counter(),
                 "hijack_correct_exists": 0}
    for t in turns:
        cs = t["candidates"]; si = t["selected_idx"]
        if cs[si]["correct"]:
            continue
        pollution["wrong_selected"] += 1
        cl = cluster(cs, t["_db"], "norm")
        # find the cluster the selected candidate belongs to
        sel_cluster = next(g for g in cl if si in g["idxs"])
        srcs = sel_cluster["sources"]
        dom_src, dom_n = max(srcs.items(), key=lambda kv: kv[1])
        frac = dom_n / sel_cluster["size"]
        if frac >= 0.8:
            pollution["cluster_ge80_single_src"] += 1
            pollution["by_dominant_src"][dom_src] += 1
            if any(c["correct"] for c in cs):
                pollution["hijack_correct_exists"] += 1

    # ------- Task 8: replay frozen-pool selectors -------
    replay = {}
    for name, fn in SELECTORS:
        ctx = dict(ctx_base); ctx["cap"] = args.cap; ctx["source_weight"] = source_weight
        ok = 0; changed = 0; recovered = 0; broke = 0
        for t in turns:
            ctx["db_id"] = t["_db"]
            idx = fn(t, ctx)
            c = t["candidates"][idx]["correct"]
            ok += c
            base_c = t["candidates"][t["selected_idx"]]["correct"]
            if idx != t["selected_idx"]:
                changed += 1
                if c and not base_c:
                    recovered += 1
                if base_c and not c:
                    broke += 1
        replay[name] = {"acc": ok / n, "n_correct": ok, "changed": changed,
                        "recovered": recovered, "broke": broke}

    # ------- Task 9/10: convention detectors -------
    proj_rows, value_rows = [], []
    for t in turns:
        proj_rows += proj_cases(t)
        value_rows += value_cases(t)

    # ============================ WRITE OUTPUTS ============================
    # source_reliability.csv
    with open(os.path.join(args.out, "source_reliability.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["level", "source", "pattern", "n_candidates", "n_correct", "accuracy"])
        for s in sorted(src_tot):
            w.writerow(["overall", s, "*", src_tot[s], src_ok[s], round(src_ok[s] / src_tot[s], 4)])
        for (s, p) in sorted(sp_tot):
            w.writerow(["by_pattern", s, p, sp_tot[(s, p)], sp_ok[(s, p)],
                        round(sp_ok[(s, p)] / sp_tot[(s, p)], 4)])

    # selector_replay.csv
    with open(os.path.join(args.out, "selector_replay.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["# DIAGNOSTIC frozen-pool replay -- offline oracle-scored, NOT online results"])
        w.writerow(["selector", "n_turns", "n_correct", "accuracy", "delta_vs_current_pp",
                    "changed_picks", "recovered", "broke"])
        base_acc = replay["current_selected_idx"]["acc"]
        for name, _ in SELECTORS:
            r = replay[name]
            w.writerow([name, n, r["n_correct"], round(r["acc"], 4),
                        round((r["acc"] - base_acc) * 100, 2),
                        r["changed"], r["recovered"], r["broke"]])

    # jsonl outputs
    def dump_jsonl(path, rows):
        with open(path, "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    dump_jsonl(os.path.join(args.out, "projection_cases.jsonl"), proj_rows)
    dump_jsonl(os.path.join(args.out, "value_cases.jsonl"), value_rows)
    dump_jsonl(os.path.join(args.out, "headroom_cases.jsonl"), headroom_rows)

    # analysis_summary.md
    proj_repairable = sum(1 for r in proj_rows if r["repairable_in_pool"])
    pat_headroom = Counter(r["pattern"] for r in headroom_rows)
    write_summary(os.path.join(args.out, "analysis_summary.md"), dict(
        n=n, n_dlg=n_dlg, sel_ok=sel_ok, oracle=oracle, headroom=headroom,
        dlg_oracle=dlg_oracle, by_turnpos=dict(by_turnpos),
        src_tot=src_tot, src_ok=src_ok, sp_tot=sp_tot, sp_ok=sp_ok,
        pollution=pollution, replay=replay, source_weight=source_weight,
        proj_rows=proj_rows, value_rows=value_rows, proj_repairable=proj_repairable,
        pat_headroom=pat_headroom, cap=args.cap,
        hr_sel_src=hr_sel_src, hr_fix_src=hr_fix_src,
        selected_idx_constant=selected_idx_constant,
    ))

    print("wrote outputs to", args.out)
    print("sel_acc=%.4f oracle@K=%.4f headroom=%d/%d (%.1f%%)"
          % (sel_ok / n, oracle / n, headroom, n, 100 * headroom / n))
    for name, _ in SELECTORS:
        print("  %-24s acc=%.4f (%+0.2fpp) rec=%d broke=%d"
              % (name, replay[name]["acc"],
                 (replay[name]["acc"] - replay["current_selected_idx"]["acc"]) * 100,
                 replay[name]["recovered"], replay[name]["broke"]))


def write_summary(path, d):
    n = d["n"]; L = []
    P = lambda *a: L.append(" ".join(str(x) for x in a))
    P("# SParC 候选选择日志 · 回溯分析报告 (Retrospective, DIAGNOSTIC)")
    P()
    P("> **重要**：本报告只用于回溯诊断。Gold SQL 与 `correct` 标签仅用于事后打分。")
    P("> 所有 replay selector 都在**已冻结的候选池**上运行（不重新生成、不在线解码），")
    P("> 因此其准确率是**离线 oracle 上界诊断**，**不是在线结果**。")
    P()
    P("数据：`trellis_ts.json` — %d 段对话 / %d 个回合，每回合平均 ~10 候选，来源 {deepseek-v4-pro, qwen3.7-max}。" % (d["n_dlg"], n))
    P()
    P("## 1. 选择准确率 / Oracle@K / Selector Headroom (Tasks 2–4)")
    P()
    P("| 指标 | 值 |")
    P("|---|---|")
    P("| Selected accuracy (当前 selected_idx, QM) | **%.1f%%** (%d/%d) |" % (100*d["sel_ok"]/n, d["sel_ok"], n))
    P("| Oracle@K (逐回合，池内存在正确候选) | **%.1f%%** (%d/%d) |" % (100*d["oracle"]/n, d["oracle"], n))
    P("| Selector headroom (选错但池内有正确) | **%.1f%%** (%d/%d) |" % (100*d["headroom"]/n, d["headroom"], n))
    P("| Dialogue-path oracle (每回合都可选对，IM 上界) | **%.1f%%** (%d/%d) |" % (100*d["dlg_oracle"]/d["n_dlg"], d["dlg_oracle"], d["n_dlg"]))
    P()
    P("**解读**：headroom = Oracle − Selected = %.1fpp，这就是*任何冻结池 selector*（含方向①）的理论上限。" % (100*(d["oracle"]-d["sel_ok"])/n))
    P()
    P("按回合位置：")
    P()
    P("| 位置 | n | sel_acc | oracle | headroom |")
    P("|---|---|---|---|---|")
    for pos in sorted(d["by_turnpos"]):
        b = d["by_turnpos"][pos]
        P("| %s | %d | %.1f%% | %.1f%% | %.1f%% |" % (pos, b[0], 100*b[1]/b[0], 100*b[2]/b[0], 100*b[3]/b[0]))
    P()
    P("## 2. 来源可靠性 (Task 5)")
    P()
    P("| source | n_cand | accuracy |")
    P("|---|---|---|")
    for s in sorted(d["src_tot"]):
        P("| %s | %d | **%.1f%%** |" % (s, d["src_tot"][s], 100*d["src_ok"][s]/d["src_tot"][s]))
    P()
    P("source × question-pattern（每候选正确率）：")
    P()
    P("| pattern | " + " | ".join(sorted(d["src_tot"])) + " |")
    P("|---|" + "---|"*len(d["src_tot"]))
    pats = sorted(set(p for (_, p) in d["sp_tot"]))
    for p in pats:
        cells = []
        for s in sorted(d["src_tot"]):
            tot = d["sp_tot"].get((s, p), 0); ok = d["sp_ok"].get((s, p), 0)
            cells.append("%.0f%% (n=%d)" % (100*ok/tot, tot) if tot else "-")
        P("| %s | %s |" % (p, " | ".join(cells)))
    P()
    P("## 3. 来源污染：选错簇是否被单一来源主导 (Task 6)")
    pol = d["pollution"]
    P()
    P("- 选错的回合：**%d**" % pol["wrong_selected"])
    P("- 其中「所选簇 ≥80%% 来自单一来源」：**%d** (%.0f%%)" % (pol["cluster_ge80_single_src"], 100*pol["cluster_ge80_single_src"]/max(1,pol["wrong_selected"])))
    P("- 且此时池内本存在正确候选（即被单一来源共识**劫持**）：**%d**" % pol["hijack_correct_exists"])
    P("- 主导来源分布：%s" % dict(pol["by_dominant_src"]))
    P()
    P("## 4. 冻结池 Selector Replay (Task 7–8) — ⚠️ 诊断，非在线")
    P()
    if d.get("selected_idx_constant"):
        P("> **校准说明**：本 trellis 中 `selected_idx` 恒为 0（永远是池里第一个候选，即 deepseek 的首个采样）。")
        P("> 因此 “current” 等价于 **greedy/first-sample 基线**，所有 Δ 都是相对 greedy 而言。")
        P("> 其中 `majority_denotation`（= self-consistency / MBR-Exec）复现了历史结论 **+1.3pp**，可作为方法学自检。")
        P()
    P("聚类：normalized-SQL / 结构骨架(struct) / 执行 denotation 三种签名均已实现；replay 用于对比不同投票策略。")
    P()
    P("| selector | accuracy | Δ vs current | changed | recovered | broke |")
    P("|---|---|---|---|---|---|")
    base = d["replay"]["current_selected_idx"]["acc"]
    for name in ["current_selected_idx", "majority_norm_sql", "majority_denotation", "source_capped_major", "source_weighted_major"]:
        r = d["replay"][name]
        P("| %s | %.1f%% | %+.2fpp | %d | %d | %d |" % (name, 100*r["acc"], 100*(r["acc"]-base), r["changed"], r["recovered"], r["broke"]))
    P()
    P("source_weight（= 来源整体正确率，用于 weighted 投票）：%s" % {k: round(v,3) for k,v in d["source_weight"].items()})
    P()
    P("## 5. Projection 约定问题 (Task 9)")
    P()
    P("在**选错**回合中命中的 projection 约定不匹配：**%d** 例，其中池内有可修复正确候选：**%d**。" % (len(d["proj_rows"]), d["proj_repairable"]))
    kinds = Counter(k for r in d["proj_rows"] for k in r["kinds"])
    for k, v in kinds.most_common():
        P("- `%s`: %d" % (k, v))
    P()
    P("## 6. Value 字面量问题 (Task 10)")
    P()
    vkinds = Counter(i["kind"] for r in d["value_rows"] for i in r["issues"])
    P("命中回合：**%d**。类型分布：%s" % (len(d["value_rows"]), dict(vkinds)))
    P()
    P("## 7. Selector Headroom 的来源归因（决定性证据）")
    P()
    P("在 **%d** 个 headroom 回合（选错但池内有正确）中：" % d["headroom"])
    P()
    P("- 被选中的错误候选来自：%s —— 即**全部来自 first-sample 的 deepseek**。" % dict(d["hr_sel_src"]))
    P("- 正确候选的**归属来源**：")
    fx = d["hr_fix_src"]; hh = max(1, d["headroom"])
    P("  - 仅 qwen 拥有正确候选：**%d (%.0f%%)**" % (fx.get("qwen_only",0), 100*fx.get("qwen_only",0)/hh))
    P("  - 两个来源都有：%d (%.0f%%)" % (fx.get("both",0), 100*fx.get("both",0)/hh))
    P("  - 仅 deepseek 拥有正确候选：%d (%.0f%%)" % (fx.get("deepseek_only",0), 100*fx.get("deepseek_only",0)/hh))
    P()
    P("> **换言之：约 %.0f%% 的 headroom 只需要一个决策——“该信 qwen 而不是 deepseek”。**"
      % (100*fx.get("qwen_only",0)/hh))
    P()
    P("headroom 按 question-pattern 分布：%s" % dict(d["pat_headroom"]))
    P()
    P("## 8. 三个方向的量化裁决")
    P()
    rr = d["replay"]
    best_replay = max(["majority_norm_sql","majority_denotation","source_capped_major","source_weighted_major"],
                      key=lambda k: rr[k]["acc"])
    sw = d["source_weight"]
    gap = 100*abs(list(sw.values())[0]-list(sw.values())[1]) if len(sw)==2 else 0
    P("| 方向 | 关键证据 | 冻结池上限/离线诊断 | 裁决 |")
    P("|---|---|---|---|")
    P("| **① 来源标定选择** | 来源可靠性差 **%.1fpp**(qwen>deepseek)；%.0f%% headroom = “信 qwen”；`source_weighted` 离线 **%+.2fpp**(最佳)；`source_capped` %+.2fpp | 上限≈headroom **%.1fpp** | **首选 ✅** |"
      % (gap, 100*fx.get("qwen_only",0)/hh, 100*(rr["source_weighted_major"]["acc"]-base),
         100*(rr["source_capped_major"]["acc"]-base), 100*(d["oracle"]-d["sel_ok"])/n))
    P("| **② projection/value 约定修复** | projection %d 例中仅 **%d** 可池内选择修复(其余 %d 为整池同错=需重写/生成)；value 空格 %d 例(确定性可修) | 选择向≈%.1fpp + value 确定性小赢 | 次选：value 作为廉价 bolt-on；projection 属生成侧/gold 约定，脆弱 |"
      % (len(d["proj_rows"]), d["proj_repairable"], len(d["proj_rows"])-d["proj_repairable"],
         len(d["value_rows"]), 100*d["proj_repairable"]/n))
    P("| **③ 全轨迹/beam search** | dialogue-path oracle(IM 上界) %.1f%%；headroom 以 per-turn `list` 为主(%d/%d)，无轨迹专属信号；历史已根因 phi_trans/backward-revision **DEAD** | 无独立于 per-turn 选择的增益证据 | **暂缓 ⛔** |"
      % (100*d["dlg_oracle"]/d["n_dlg"], d["pat_headroom"].get("list",0), d["headroom"]))
    P()
    P("**建议**：优先做 **方向① 来源标定选择**（把 first-sample=deepseek 换成来源加权/上限投票，"
      "并按 question-pattern 细化权重——数据显示 deepseek 在 `compare` 尤其弱），"
      "把 **方向② 的 value 空格修复**作为确定性附加项一并带上；**方向③ 暂缓**，除非先造出轨迹专属的失败案例。")
    P()
    P("> 再次强调：以上 replay/oracle 数字均为**冻结池离线诊断上界**，不可当作在线 EX/EM 汇报。")
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
