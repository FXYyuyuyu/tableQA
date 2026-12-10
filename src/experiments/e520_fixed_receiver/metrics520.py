"""Report paired submission effects and identify genuine downstream changes."""
from collections import defaultdict

import numpy as np


def counts(rows, a, b, key="ts"):
    return [sum(x["labels"][a][key] > x["labels"][b][key] for x in rows),
            sum(x["labels"][a][key] < x["labels"][b][key] for x in rows)]


def summarize(rows, plan, traces=None):
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["did"]].append(r)
    arms = tuple(rows[0]["labels"])
    scores = {}
    for a in arms:
        indicators = {did:all(r["labels"][a]["ts"] for r in group) for did,group in grouped.items()}
        scores[a] = dict(qm=sum(r["labels"][a]["ts"] for r in rows),im=sum(indicators.values()),
                         covered=sum(any(r["coverage"][a]) for r in rows), passed=indicators)
    first = [r for r in rows if r["did"] in plan and r["tid"] == plan[r["did"]]["first"]]
    after = [r for r in rows if r["did"] in plan and r["tid"] > plan[r["did"]]["first"]]
    effects = {}
    draw = np.random.default_rng(520).integers(len(grouped),size=(10000,len(grouped)))
    lengths = np.array([len(group) for group in grouped.values()])
    sampled_turns = lengths[draw].sum(axis=1)
    for a,b in (("pulse","control"),("shared","control"),("shared","pulse"),("control","archive"),
                ("pulse","archive"),("shared","archive")):
        if a not in scores or b not in scores:
            continue
        early = {r["did"]:int(r["labels"][a]["ts"])-int(r["labels"][b]["ts"]) for r in first}
        win, loss = [sorted(did for did in grouped if int(scores[a]["passed"][did])-int(scores[b]["passed"][did]) == sign)
                     for sign in (1,-1)]
        receiver_early = {r["did"]:int(r["coverage"][a][-1])-int(r["coverage"][b][-1]) for r in first}
        by_first = {str(s):counts([r for r in after if early[r["did"]]==s],a,b) for s in (1,0,-1)}
        by_receiver = {str(s):counts([r for r in after if receiver_early[r["did"]]==s],a,b) for s in (1,0,-1)}
        direct_only, delta_turns, delta_dialogues, carried_wins = [], [], [], []
        carried_losses = []
        for did,group in grouped.items():
            correct = all(r["labels"][a if did in plan and r["tid"]==plan[did]["first"] else b]["ts"] for r in group)
            direct_only.append(int(correct)-int(scores[b]["passed"][did]))
            delta_turns.append(sum(int(r["labels"][a]["ts"])-int(r["labels"][b]["ts"]) for r in group))
            delta_dialogues.append(int(scores[a]["passed"][did])-int(scores[b]["passed"][did]))
            if scores[a]["passed"][did] and not correct:
                carried_wins.append(did)
            if correct and not scores[a]["passed"][did]:
                carried_losses.append(did)
        out = dict(qm=counts(rows,a,b),im=[len(win),len(loss)],im_win=win,im_loss=loss,
                   first=counts(first,a,b),later=counts(after,a,b),later_by_first=by_first,
                   later_by_first_receiver=by_receiver,
                   direct_only_im=[direct_only.count(1),direct_only.count(-1)],
                   later_im_win=carried_wins,later_im_loss=carried_losses,
                   qm_delta_pp=100*sum(delta_turns)/len(rows),
                   im_delta_pp=100*sum(delta_dialogues)/len(grouped),
                   qm_ci_pp=np.percentile(100*np.array(delta_turns)[draw].sum(axis=1)/sampled_turns,[2.5,97.5]).tolist(),
                   im_ci_pp=np.percentile(100*np.array(delta_dialogues)[draw].mean(axis=1),[2.5,97.5]).tolist())
        if traces is not None and a in ("pulse","shared") and b in ("control","pulse"):
            suffixes = [
                (r,traces[r["did"],r["tid"]]["arms"]) for r in after
            ]
            changed = [
                r for r,arms in suffixes if arms[a]["sqls"][-1] != arms[b]["sqls"][-1]
            ]
            unprompted = [
                r for r,arms in suffixes if not arms[a]["has_message"] and not arms[b]["has_message"]
            ]
            out["later_receiver_sql_changed"] = len(changed)
            out["later_when_receiver_sql_changed"] = counts(changed,a,b)
            out["later_without_shared_message"] = counts(unprompted,a,b)
        effects[f"{a}-{b}"] = out
    for block in scores.values():
        del block["passed"]
    return dict(turns=len(rows),dialogues=len(grouped),trigger=len(first),later_turns=len(after),scores=scores,effects=effects)
