#!/usr/bin/env python3
"""Evaluate source-corroborated database repairs on the current four-pool stack."""
import copy
import importlib.util
import json
import os
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

ROOT = "/data/fxy/workspace/text2sql-multiturn-GPT"
os.chdir(ROOT)
os.environ.update(
    UNCAST="1",
    UGROUND="1",
    IXPREF="1",
    NOJ2="1",
    NOR4PREF="1",
    R2_PREC="1",
)
sys.path[:0] = [
    ROOT,
    "src",
    "src/experiments/e273_select_train",
    "src/experiments/e278_train_testsuite",
    "src/experiments/e286_em_select",
    "src/experiments/e326_cosql_train_mirror",
    "src/experiments/e325_cosql_errors",
    "src/experiments/e163_first_error",
    "src/experiments/e331_divergence_repair",
]

import sel as S
import tsjudge as TJ
from uncast import uncast

_diag_path = os.path.join(ROOT, "src/experiments/e331_divergence_repair/diag.py")
sys.path.insert(0, os.path.dirname(_diag_path))
sys.path.insert(1, os.path.join(ROOT, "src/experiments/e326_cosql_train_mirror"))
_diag_spec = importlib.util.spec_from_file_location("e331_repair_diag", _diag_path)
if _diag_spec is None or _diag_spec.loader is None:
    raise RuntimeError(f"Unable to load e331 diagnostics from {_diag_path}")
D = importlib.util.module_from_spec(_diag_spec)
sys.modules[_diag_spec.name] = D
_diag_spec.loader.exec_module(D)

OUT = "src/experiments/e332_repair_corroboration"
os.makedirs(OUT, exist_ok=True)
TJ.SUITE = os.path.join(ROOT, "src/experiments/e278_train_testsuite/suite_train")
WORKERS = int(os.environ.get("NP", "12"))
N_BOOT = 5000

POOLS = {
    "CoSQL train": lambda: json.load(open("src/experiments/e273_select_train/cache_train_e326ts_TS.json")),
    "SParC train": lambda: D.CACHES["SParC train"](),
    "CoSQL dev": lambda: json.load(open("src/experiments/e273_select_train/cache_dev_e326cu4.json")),
    "SParC dev": lambda: json.load(open("src/experiments/e273_select_train/cache_dev_e326s4.json")),
}
BASE_LABELS = {
    "CoSQL train": "src/experiments/e331_divergence_repair/ts_labels_e326.json",
    "SParC train": "src/experiments/e278_train_testsuite/ts_labels_train.json",
    "CoSQL dev": "src/experiments/e331_divergence_repair/ts_dev_CoSQL.json",
    "SParC dev": "src/experiments/e331_divergence_repair/ts_dev_SParC.json",
}


def key(sql, gold, db):
    return "\x1f".join((sql or "", gold or "", db or ""))


def active_sources(turn):
    sources = [dict(c) for c in turn["cands"]]
    route = turn.get("route")
    if route and route.get("raw"):
        sources[0] = dict(route, slot=0)
    return sources


def repair(raw, db):
    if not raw:
        return "", False
    sql, r4 = D.prep(raw, db)
    return sql or "", bool(r4)


def raw_sql(raw):
    return uncast(raw or "") if raw else ""


def load_pool(name):
    rows = POOLS[name]()
    for turn in rows:
        turn["cands"] = [dict(c) for c in turn["cands"]]
        if turn.get("route"):
            turn["route"] = dict(turn["route"])
    return S.set_ctx(rows)


def prepare_sources(rows):
    prepared = []
    for turn in rows:
        sources = [dict(c) for c in turn["cands"]]
        if turn.get("route") and turn["route"].get("raw"):
            sources[0] = dict(turn["route"], slot=0)
        for source in sources:
            source["raw_sql"] = raw_sql(source.get("raw", ""))
            source["fixed_sql"], source["fixed_r4"] = repair(source.get("raw", ""), turn["db"])

        raw_signatures = []
        for source in sources:
            result = S.exq(source["raw_sql"], turn["db"])
            raw_signatures.append(result["sig"] if result else None)

        corroborated = []
        support_gain = []
        for index, source in enumerate(sources):
            fixed_result = S.exq(source["fixed_sql"], turn["db"])
            fixed_sig = fixed_result["sig"] if fixed_result else None
            has_corroboration = fixed_sig is not None and any(
                sig == fixed_sig
                for other, sig in enumerate(raw_signatures)
                if other != index
            )
            raw_sig = raw_signatures[index]
            fixed_support = sum(
                sig == fixed_sig
                for other, sig in enumerate(raw_signatures)
                if other != index
            )
            raw_support = sum(
                sig == raw_sig
                for other, sig in enumerate(raw_signatures)
                if other != index
            )
            unchanged = source["fixed_sql"] == source["raw_sql"]
            corroborated.append(has_corroboration or unchanged)
            support_gain.append(
                unchanged or (fixed_sig is not None and fixed_support > raw_support)
            )
        prepared.append((sources, corroborated, support_gain))
    return prepared


def variant_pool(rows, prepared, mode):
    result = copy.deepcopy(rows)
    counts = Counter()
    for turn, target, (sources, corroborated, support_gain) in zip(rows, result, prepared):
        accepted = corroborated if mode == "corroborated" else support_gain
        has_route = bool(target.get("route") and target["route"].get("raw"))
        if has_route:
            route = dict(sources[0])
            use_fix = mode == "all" or (mode in ("corroborated", "support_gain") and accepted[0])
            route["sql"] = route["fixed_sql"] if use_fix else route["raw_sql"]
            route["r4"] = route["fixed_r4"] if use_fix else False
            target["route"] = route

        for index, candidate in enumerate(target["cands"]):
            if has_route and index == 0:
                continue
            source = sources[index]
            use_fix = mode == "all" or (mode in ("corroborated", "support_gain") and accepted[index])
            candidate["sql"] = source["fixed_sql"] if use_fix else source["raw_sql"]
            candidate["r4"] = source["fixed_r4"] if use_fix else False
            if source["fixed_sql"] != source["raw_sql"]:
                counts["changed_sources"] += 1
                counts["accepted_repairs" if use_fix else "rejected_repairs"] += 1
            counts["used_repairs"] += int(use_fix and source["fixed_sql"] != source["raw_sql"])
    return S.set_ctx(result), counts


def train_label_job(job):
    _, values = D.judge_to(job)
    return job, bool(values[1])


def dev_label_job(job):
    _, value = D.ts_dev(job)
    return job, bool(value)


def fill_ts_labels(name, pool, preloaded):
    path = os.path.join(OUT, "ts_labels_" + name.replace(" ", "_") + ".json")
    if os.path.exists(path):
        saved = json.load(open(path))
        preloaded.update({tuple(k.split("\x1f")): bool(v) for k, v in saved.items()})

    jobs = {
        (candidate["sql"], turn["gold"], turn["db"])
        for turn in pool
        for candidate in active_sources(turn)
        if candidate.get("sql")
    }
    missing = sorted(job for job in jobs if job not in preloaded)
    if missing:
        worker = train_label_job if name.endswith("train") else dev_label_job
        with ProcessPoolExecutor(WORKERS) as executor:
            preloaded.update(dict(executor.map(worker, missing, chunksize=8)))
        json.dump(
            {key(*job): int(value) for job, value in preloaded.items()},
            open(path, "w"),
            ensure_ascii=False,
        )
    return preloaded


def load_known_labels(name, rows):
    known = {}
    source_path = BASE_LABELS[name]
    if os.path.exists(source_path):
        source = json.load(open(source_path))
        known.update({tuple(k.split("\x1f")): bool(v) for k, v in source.items()})
    for turn in rows:
        for candidate in turn["cands"] + ([turn["route"]] if turn.get("route") else []):
            sql = candidate.get("sql")
            if sql and "ok" in candidate:
                known[(sql, turn["gold"], turn["db"])] = bool(candidate["ok"])
    return known


def dialogue_metrics(rows, correctness):
    grouped = defaultdict(list)
    for turn, ok in zip(rows, correctness):
        grouped[turn["did"]].append((int(turn["tid"]), bool(ok)))
    dialogs = sorted(grouped)
    values = {
        did: [ok for _, ok in sorted(grouped[did])]
        for did in dialogs
    }
    qm = 100.0 * sum(sum(v) for v in values.values()) / sum(len(v) for v in values.values())
    im = 100.0 * sum(all(v) for v in values.values()) / len(values)
    return qm, im, values


def paired_bootstrap(rows, baseline, candidate, seed=331):
    import random

    rng = random.Random(seed)
    _, _, bdlg = dialogue_metrics(rows, baseline)
    _, _, cdlg = dialogue_metrics(rows, candidate)
    dialogs = sorted(bdlg)
    qm_deltas, im_deltas = [], []
    for _ in range(N_BOOT):
        picked = [dialogs[rng.randrange(len(dialogs))] for _ in dialogs]
        bsum = csum = total = 0
        im_b = im_c = 0
        for did in picked:
            bv, cv = bdlg[did], cdlg[did]
            bsum += sum(bv)
            csum += sum(cv)
            total += len(bv)
            im_b += all(bv)
            im_c += all(cv)
        qm_deltas.append(100.0 * (csum - bsum) / total)
        im_deltas.append(100.0 * (im_c - im_b) / len(picked))
    qm_deltas.sort()
    im_deltas.sort()
    lo, hi = int(0.025 * N_BOOT), int(0.975 * N_BOOT)
    return {
        "qm_ci": [qm_deltas[lo], qm_deltas[hi]],
        "qm_p_positive": sum(x > 0 for x in qm_deltas) / N_BOOT,
        "im_ci": [im_deltas[lo], im_deltas[hi]],
        "im_p_positive": sum(x > 0 for x in im_deltas) / N_BOOT,
    }


def main():
    pools = {}
    selected = {}
    stats = {}
    ts_known = {}

    for name in POOLS:
        rows = load_pool(name)
        known = load_known_labels(name, rows)
        prepared = prepare_sources(rows)
        variants = {}
        for mode in ("none", "all", "corroborated", "support_gain"):
            candidate_pool, counts = variant_pool(rows, prepared, mode)
            variants[mode] = candidate_pool
            stats[(name, mode)] = counts
        # Use all candidate outputs from each arm for TS labels before selection.
        label_pool = []
        for candidate_pool in variants.values():
            label_pool.extend(candidate_pool)
        known = fill_ts_labels(name, label_pool, known)

        for mode, candidate_pool in variants.items():
            for turn in candidate_pool:
                for candidate in turn["cands"] + ([turn["route"]] if turn.get("route") else []):
                    candidate["ok"] = bool(
                        candidate.get("sql")
                        and known.get((candidate["sql"], turn["gold"], turn["db"]), False)
                    )
            chosen = [
                S.select(turn, prune=False, use_route=True)
                for turn in candidate_pool
            ]
            selected[(name, mode)] = [
                (choice.get("sql", ""), turn["gold"], turn["db"])
                for choice, turn in zip(chosen, candidate_pool)
            ]
            pools[name] = rows
            ts_known[name] = known
            stats[(name, mode)]["selected"] = chosen

    ex_jobs = sorted({job for values in selected.values() for job in values if job[0]})
    with ProcessPoolExecutor(WORKERS) as executor:
        ex_results = dict(executor.map(D.ex_orig, ex_jobs, chunksize=8))
    ex_ok = {job: bool(result) for job, result in ex_results.items()}

    summary = {}
    for name, rows in pools.items():
        summary[name] = {}
        outputs = {}
        for mode in ("none", "all", "corroborated", "support_gain"):
            jobs = selected[(name, mode)]
            ts = [
                bool(sql) and ts_known[name].get((sql, gold, db), False)
                for sql, gold, db in jobs
            ]
            ex = [bool(sql) and ex_ok.get((sql, gold, db), False) for sql, gold, db in jobs]
            qm_ts, im_ts, dlg_ts = dialogue_metrics(rows, ts)
            qm_ex, im_ex, dlg_ex = dialogue_metrics(rows, ex)
            outputs[mode] = {"ts": ts, "ex": ex}
            summary[name][mode] = {
                "qm_ts": qm_ts,
                "im_ts": im_ts,
                "qm_ex": qm_ex,
                "im_ex": im_ex,
                "changed_repairs": {
                    k: v
                    for k, v in stats[(name, mode)].items()
                    if k != "selected"
                },
            }

        for metric in ("ts", "ex"):
            base = outputs["all"][metric]
            for mode in ("none", "corroborated", "support_gain"):
                candidate = outputs[mode][metric]
                wins = sum(c and not b for b, c in zip(base, candidate))
                losses = sum(b and not c for b, c in zip(base, candidate))
                summary[name][mode][metric + "_wins_losses_vs_all"] = [wins, losses]
                summary[name][mode][metric + "_bootstrap_vs_all"] = paired_bootstrap(
                    rows, base, candidate, seed=331 + len(name) + int(metric == "ex")
                )

    path = os.path.join(OUT, "results.json")
    json.dump(summary, open(path, "w"), ensure_ascii=False, indent=2)
    for name, modes in summary.items():
        print(f"===== {name} ({len(pools[name])} turns)")
        for mode, values in modes.items():
            print(
                f"{mode:12s} QM-TS {values['qm_ts']:.2f} IM-TS {values['im_ts']:.2f} "
                f"QM-EX {values['qm_ex']:.2f} IM-EX {values['im_ex']:.2f} "
                f"repair={values['changed_repairs']}"
            )
        for mode in ("none", "corroborated", "support_gain"):
            values = modes[mode]
            print(
                f"  {mode} vs all: TS wins/losses={values['ts_wins_losses_vs_all']} "
                f"IM-TS CI={values['ts_bootstrap_vs_all']['im_ci']} "
                f"EX wins/losses={values['ex_wins_losses_vs_all']} "
                f"IM-EX CI={values['ex_bootstrap_vs_all']['im_ci']}"
            )


if __name__ == "__main__":
    main()
