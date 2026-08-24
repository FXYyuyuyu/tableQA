#!/usr/bin/env python3
"""Compute per-source reliability weights on a CALIBRATION split (gold-permitted).

Source weight = per-source EX-correct rate over calibration turns. These weights are FROZEN and then
used by the online `source_weighted_major` selector at inference. Gold `correct` labels are used here
ONLY for calibration -- never as an inference-time signal, and the calibration dialogs must be
DISJOINT from the eval dialogs (enforced by --cal_ids / --cal_range vs the eval slice you run).

Input : a predicted-history trellis.json (turns[].candidates[].{source,correct}).
Output: source_weights.json  {overall:{src:acc}, by_pattern:{'src|pat':acc}, _counts, _provenance}

Usage:
  # e.g. calibrate on dialogs 100..149, evaluate selectors on 0..99
  python scripts/calibrate_sources.py \
      --trellis log/.../pipeline_greedy_n150/trellis.json \
      --cal_range 100:150 --out log/.../selector_eval/source_weights.json
"""
import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from t2sql import selectors

_PATTERNS = [
    ("count",       re.compile(r"\bhow many\b|\bnumber of\b|\bcount\b|\btotal number\b", re.I)),
    ("superlative", re.compile(r"\bmost\b|\bleast\b|\bfewest\b|\bhighest\b|\blowest\b|\blargest\b|"
                               r"\bsmallest\b|\bbiggest\b|\boldest\b|\byoungest\b|\bmaximum\b|"
                               r"\bminimum\b|\bmax\b|\bmin\b|\btop\b|\bbest\b", re.I)),
    ("aggregate",   re.compile(r"\baverage\b|\bavg\b|\bsum\b|\bmean\b|\btotal\b", re.I)),
    ("compare",     re.compile(r"\bmore than\b|\bless than\b|\bgreater\b|\bat least\b|\bat most\b|"
                               r"\bbetween\b|\bover \d|\bunder \d", re.I)),
    ("order",       re.compile(r"\border(ed)?\b|\bsort(ed)?\b|\bascending\b|\bdescending\b|\balphabetical\b", re.I)),
    ("list",        re.compile(r"\bwhat are\b|\blist\b|\bshow\b|\bfind all\b|\bwhich\b|\bgive me\b|\bwhat is\b|\bwho\b", re.I)),
]


def q_pattern(u):
    for name, rx in _PATTERNS:
        if rx.search(u or ""):
            return name
    return "other"


def _in_range(did, rng, ids):
    if ids is not None:
        return int(did) in ids
    if rng is not None:
        lo, hi = rng
        return lo <= int(did) < hi
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trellis", required=True)
    ap.add_argument("--cal_range", default=None, help="calibration dialog id range 'lo:hi' (hi excl)")
    ap.add_argument("--cal_ids", default=None, help="comma-separated calibration dialog ids")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    rng = tuple(int(x) for x in a.cal_range.split(":")) if a.cal_range else None
    ids = set(int(x) for x in a.cal_ids.split(",")) if a.cal_ids else None

    trellis = json.load(open(a.trellis, encoding="utf-8"))
    turn_cand_lists = []
    n_dlg = n_turn = 0
    for did, dlg in trellis.items():
        if not _in_range(did, rng, ids):
            continue
        n_dlg += 1
        for t in dlg["turns"]:
            pat = q_pattern(t["utterance"])
            cands = [dict(c, _pattern=pat) for c in t["candidates"]]
            turn_cand_lists.append(cands)
            n_turn += 1

    if not turn_cand_lists:
        sys.exit("no calibration turns selected -- check --cal_range/--cal_ids vs the trellis ids")

    w = selectors.compute_source_weights(turn_cand_lists)
    w["_provenance"] = {"trellis": os.path.abspath(a.trellis),
                        "cal_range": a.cal_range, "cal_ids": a.cal_ids,
                        "n_cal_dialogs": n_dlg, "n_cal_turns": n_turn,
                        "note": "gold-derived correct rate; CALIBRATION ONLY"}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(w, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("calibrated on %d dialogs / %d turns" % (n_dlg, n_turn))
    print("overall source weights:", {k: round(v, 4) for k, v in w["overall"].items()})
    print("->", a.out)


if __name__ == "__main__":
    main()
