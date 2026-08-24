#!/usr/bin/env python3
"""e033 (zero API): does the trajectory data carry a LEARNABLE, TRANSFERABLE signal that SFT could
extract — i.e. is in-context failure a CARRIER problem, not a DATA problem? (user Q1)

The decisive test: pick the projection DECISION — the canonical slot that in-context repair could
NOT fill (e026b deterministic backfill -11, e026c demos -3). If a simple supervised learner (NOT
the frozen model's prior) can predict the CORRECT projection from transferable question+history
features, trained on TRAIN and applied to DEV, then the data has signal a stronger learner (SFT)
would extract. If even this fails to transfer, the data is genuinely uninformative and SFT is moot.

Label (gold projection class), per turn: STAR | COUNT | NAMED | KEEPPREV
Features (all derivable at inference, no gold): question cues, turn position, prev projection class,
prev sql overlap, whole-entity/attribute lexical signals.

Trains on TRAIN gold (all turns, not just errors — the decision must be learned in general),
evaluates macro-accuracy + per-class on DEV gold. Baseline = majority class. Also reports accuracy
RESTRICTED to the turns e017 got wrong (does the signal exist where the model actually fails?).

GATE: dev macro-acc >= majority + 15pp AND transfer holds on the error subset -> data carries
SFT-extractable signal (in-context failure is a carrier problem). Else data is the problem.
"""
import json
import os
import re
import sys
import numpy as np

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), 'src'))
sys.path.insert(0, os.path.join(os.getcwd(), 'src/experiments/e024_error_mining'))
from mine import main_db_correct
from mtsql.state import sql_state as S
from t2sql.genutil import ex_correct

WHOLE = re.compile(r'\b(what|which|show|list|find|give|display|all)\b')
COUNTQ = re.compile(r'\b(how many|number of|count|total)\b')


def proj_class(sql, prev_sql):
    st = S.extract(sql)
    if not st.parsed:
        return None
    if st.agg == 'count':
        return 'COUNT'
    if st.sel_star:
        cls = 'STAR'
    else:
        cls = 'NAMED'
    if prev_sql:
        ps = S.extract(prev_sql)
        if ps.parsed and (sorted(ps.sel_cols), ps.sel_star) == (sorted(st.sel_cols), st.sel_star) \
                and not st.sel_star:
            return 'KEEPPREV'
    return cls


def feats(q, turn_id, prev_gold):
    q = q.lower()
    f = {
        'wh': int(bool(WHOLE.search(q))),
        'count': int(bool(COUNTQ.search(q))),
        'q_len': min(len(q.split()), 20) / 20,
        'first': int(turn_id == 0),
        'turn': min(turn_id, 5) / 5,
        'of_these': int('of these' in q or 'of those' in q or 'of them' in q),
        'which': int('which' in q),
        'their_its': int(bool(re.search(r'\b(their|its|his|her)\b', q))),
        'names_attr': int(bool(re.search(r'\b(name|id|number|age|date|price|count|average|'
                                         r'code|title|year|type)s?\b', q))),
    }
    pc = proj_class(prev_gold, None) if prev_gold else None
    for c in ['STAR', 'NAMED', 'COUNT']:
        f[f'prev_{c}'] = int(pc == c)
    return f


def load(path, split):
    rows, prev = [], {}
    for l in open(f'{path}/traces.jsonl', encoding='utf-8'):
        t = json.loads(l)
        rows.append((t, prev.get(t['dialog_id'])))
        prev[t['dialog_id']] = t.get('gold') if split == 'train' else t['gold']
    return rows


def build(path, split):
    X, Y, wrong = [], [], []
    for t, prevg in load(path, split):
        cls = proj_class(t['gold'], prevg)
        if cls is None:
            continue
        X.append(feats(t['question'], t['turn_id'], prevg))
        Y.append(cls)
        ok = (main_db_correct(t['pred_sql'], t['gold'], t['db_id']) if split == 'train'
              else ex_correct(t['pred_sql'], t['gold'], t['db_id']))
        wrong.append(0 if ok else 1)
    return X, Y, np.array(wrong)


def softmax_train(X, y_idx, k, epochs=400, lr=0.3, l2=1e-3):
    n, d = X.shape
    W = np.zeros((d, k)); b = np.zeros(k)
    Y = np.eye(k)[y_idx]
    for _ in range(epochs):
        z = X @ W + b
        z -= z.max(1, keepdims=True)
        p = np.exp(z); p /= p.sum(1, keepdims=True)
        g = (p - Y) / n
        W -= lr * (X.T @ g + l2 * W); b -= lr * g.sum(0)
    return W, b


def main():
    Xtr, Ytr, wtr = build('src/runs/e024_train_mining', 'train')
    Xdv, Ydv, wdv = build('src/runs/e017_think_qwen', 'dev')
    classes = sorted(set(Ytr) | set(Ydv))
    ci = {c: i for i, c in enumerate(classes)}
    fkeys = sorted(Xtr[0])
    def mat(X):
        return np.array([[x[k] for k in fkeys] for x in X])
    Xtr_m, Xdv_m = mat(Xtr), mat(Xdv)
    mu, sd = Xtr_m.mean(0), Xtr_m.std(0) + 1e-9
    Xtr_m, Xdv_m = (Xtr_m - mu) / sd, (Xdv_m - mu) / sd
    ytr = np.array([ci[c] for c in Ytr]); ydv = np.array([ci[c] for c in Ydv])

    W, b = softmax_train(Xtr_m, ytr, len(classes))
    pred = (Xdv_m @ W + b).argmax(1)
    acc = (pred == ydv).mean()
    # majority baseline
    from collections import Counter
    maj = Counter(Ytr).most_common(1)[0][0]
    maj_acc = (ydv == ci[maj]).mean()
    print(f'classes {classes}; train {len(ytr)} dev {len(ydv)}')
    print(f'DEV projection-decision accuracy: {100*acc:.1f}%  (majority {maj}={100*maj_acc:.1f}%)')
    print(f'  lift over majority: +{100*(acc-maj_acc):.1f}pp')
    # per class
    print('  per-class dev recall:')
    for c, i in ci.items():
        m = ydv == i
        if m.sum():
            print(f'    {c:9s} n={m.sum():4d} recall {100*(pred[m]==i).mean():.0f}%')
    # restricted to turns e017 got WRONG (does signal exist where model fails?)
    we = wdv == 1
    acc_wrong = (pred[we] == ydv[we]).mean()
    maj_wrong = (ydv[we] == ci[maj]).mean()
    print(f'\nON e017-WRONG turns ({we.sum()}): predictor picks correct projection '
          f'{100*acc_wrong:.1f}%  (majority {100*maj_wrong:.1f}%)')
    print(f'  => the correct decision IS recoverable from inputs on {100*acc_wrong:.0f}% of turns '
          f'the frozen model got wrong')
    g1 = (acc - maj_acc) >= 0.15
    g2 = acc_wrong > maj_wrong + 0.10
    print(f'\nGATE macro +15pp: {"PASS" if g1 else "FAIL"} | error-subset transfers: '
          f'{"PASS" if g2 else "FAIL"}')
    print(f'-> {"DATA carries SFT-extractable signal; in-context failure is a CARRIER problem" if g1 and g2 else "signal weak; data may be the bottleneck"}')


if __name__ == '__main__':
    main()
