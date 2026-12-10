#!/usr/bin/env python3
"""Compare the same IM failure decomposition on the frozen e320 SParC and CoSQL pools."""
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np

REPO = "/data/fxy/workspace/text2sql-multiturn-GPT"
os.chdir(REPO)
sys.path[:0] = [
    REPO,
    os.path.join(REPO, "src"),
    os.path.join(REPO, "src/experiments/e316_paper_runs"),
]
import p0_core as P


POOLS = {
    "SParC": "cache_dev_e320dss",
    "CoSQL": "cache_dev_e320css",
}


def describe(name, cache_name):
    with open(f"src/experiments/e273_select_train/{cache_name}.json", encoding="utf-8") as f:
        turns = json.load(f)

    chosen = []
    chosen_ok = []
    candidate_ok = []
    selected_groups = []
    group_support = []
    selected_group_correct = []
    for turn in turns:
        details = {}
        selected = P.S.select(turn, prune=False, use_route=False, info=details)
        chosen.append(selected)
        chosen_ok.append(bool(selected.get("ok")))
        candidate_ok.append([bool(candidate["ok"]) for candidate in turn["cands"]])

        by_sig = defaultdict(list)
        for candidate in turn["cands"]:
            result = P.S.exq(candidate["sql"], turn["db"])
            if result is not None:
                by_sig[result["sig"]].append(candidate)
        selected_result = P.S.exq(selected["sql"], turn["db"])
        selected_sig = selected_result["sig"] if selected_result else None
        selected_members = by_sig.get(selected_sig, []) if selected_sig is not None else []
        selected_groups.append(len(selected_members))
        group_support.append(sum(bool(c["ok"]) for c in selected_members))
        selected_group_correct.append(any(bool(c["ok"]) for c in selected_members))

    q = np.asarray(chosen_ok, dtype=bool)
    ok = np.asarray(candidate_ok, dtype=bool)
    tid = np.asarray([turn["tid"] for turn in turns])
    dialogs = P.dlgs(turns)
    dialog_ok = np.asarray([q[dialog].all() for dialog in dialogs], dtype=bool)
    oracle_turn = ok.any(axis=1)
    oracle_dialog = np.asarray([oracle_turn[dialog].all() for dialog in dialogs], dtype=bool)
    misses = (~q) & oracle_turn
    no_candidate = ~oracle_turn
    prev_wrong = np.zeros(len(turns), dtype=bool)
    history_has_error = np.zeros(len(turns), dtype=bool)
    for dialog in dialogs:
        for pos, index in enumerate(dialog[1:], start=1):
            prev_wrong[index] = not q[dialog[pos - 1]]
            history_has_error[index] = not q[dialog[:pos]].all()

    print(f"\n== {name} ({len(turns)} turns, {len(dialogs)} dialogs)")
    print(
        f"core select: QM={100*q.mean():.2f} IM={100*dialog_ok.mean():.2f}; "
        f"turn-wise pass@8={100*oracle_turn.mean():.2f} "
        f"dialog oracle@8={100*oracle_dialog.mean():.2f}"
    )
    print(
        f"wrong turns={int((~q).sum())}; selector misses with a correct candidate="
        f"{int(misses.sum())} ({100*misses.sum()/max(int((~q).sum()),1):.1f}% of wrong turns); "
        f"no correct candidate={int(no_candidate.sum())} "
        f"({100*no_candidate.mean():.2f}% of all turns)"
    )
    print("by turn depth:")
    for label, mask in (
        ("t0", tid == 0),
        ("t1", tid == 1),
        ("t2+", tid >= 2),
    ):
        if not mask.any():
            continue
        wrong = mask & ~q
        available = wrong & oracle_turn
        print(
            f"  {label}: n={int(mask.sum())}, selected={100*q[mask].mean():.2f}%, "
            f"pass@8={100*oracle_turn[mask].mean():.2f}%, "
            f"miss={int(available.sum())}, "
            f"no-correct={int((wrong & no_candidate).sum())} "
            f"({100*(wrong & no_candidate).sum()/mask.sum():.2f}% of depth)"
        )
    followup = tid > 0
    print("follow-up conditioned on selected-history correctness:")
    for label, mask in (
        ("previous selected turn wrong", followup & prev_wrong),
        ("previous selected turn correct", followup & ~prev_wrong),
        ("some earlier selected turn wrong", followup & history_has_error),
        ("all earlier selected turns correct", followup & ~history_has_error),
    ):
        if mask.any():
            print(
                f"  {label}: n={int(mask.sum())}, selected={100*q[mask].mean():.2f}%, "
                f"pass@8={100*oracle_turn[mask].mean():.2f}%, "
                f"no-correct={int((mask & no_candidate).sum())} "
                f"({100*no_candidate[mask].mean():.1f}%)"
            )

    failed = [dialog for dialog, good in zip(dialogs, dialog_ok) if not good]
    fail_counts = Counter(int((~q[dialog]).sum()) for dialog in failed)
    first_error = Counter(
        int(next(i for i, index in enumerate(dialog) if not q[index]))
        for dialog in failed
    )
    recoverable = sum(oracle_turn[dialog].all() for dialog in failed)
    one_error = [
        dialog for dialog in failed if int((~q[dialog]).sum()) == 1
    ]
    one_error_recoverable = sum(
        oracle_turn[dialog][~q[dialog]].all() for dialog in one_error
    )
    print(
        f"failed dialogs={len(failed)}; errors/dialog={dict(sorted(fail_counts.items()))}; "
        f"first-error turn-index={dict(sorted(first_error.items()))}; "
        f"all-turn oracle-recoverable={recoverable}; "
        f"single-error dialogs={len(one_error)}, candidate-recoverable={one_error_recoverable}"
    )

    correct_miss = misses
    if correct_miss.any():
        same_cluster = correct_miss & np.asarray(selected_group_correct, dtype=bool)
        other_cluster = correct_miss & ~np.asarray(selected_group_correct, dtype=bool)
        print(
            f"missed-correct-candidate turns: same selected execution cluster "
            f"{int(same_cluster.sum())} (representative issue); another cluster "
            f"{int(other_cluster.sum())} (cluster-selection issue); "
            "mean correct candidates="
            f"{ok[correct_miss].sum(axis=1).mean():.2f}; "
            f"mean selected-cluster votes={np.asarray(selected_groups)[correct_miss].mean():.2f}; "
            f"mean correct votes inside selected cluster="
            f"{np.asarray(group_support)[correct_miss].mean():.2f}"
        )
    print(
        f"correct candidates / turn: mean={ok.sum(axis=1).mean():.2f}; "
        f"0={int((ok.sum(axis=1)==0).sum())}, "
        f"1={int((ok.sum(axis=1)==1).sum())}, "
        f"2+={int((ok.sum(axis=1)>=2).sum())}"
    )


if __name__ == "__main__":
    for dataset, cache in POOLS.items():
        describe(dataset, cache)
