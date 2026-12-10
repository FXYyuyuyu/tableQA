#!/usr/bin/env python3
"""e339:cte_nt 单链低的原因。WITH 占比、WITH 与普通写法各自正确率、执行失败率、错因(相对 gold 只差投影 / 其他)。用法:cte_diag.py <sparc|cosql>"""
import os, sys, json, re
from collections import Counter
os.environ.update(UGROUND='1', IXPREF='1', NOJ2='1', NOR4PREF='1')
ds = sys.argv[1]
sys.path[:0] = ['.', 'src', 'src/experiments/e326_cosql_train_mirror', 'src/experiments/e335_flow_paradigms']
from mtsql.common import bootstrap_paths; bootstrap_paths()
from slot_swap import S, labeled
pre = {'sparc': 'e339s_', 'cosql': 'e339t_'}[ds]
T = labeled(ds, [pre + 'cte_nt'] * 8, 'e334_' + pre + 'cte_nt')
T = S.set_ctx([dict(t, cands=[dict(t['cands'][0], slot=0)]) for t in T])
RAW = {(str(t['dialog_id']), int(t['turn_id'])): t for t in map(json.loads, open(f'src/runs/{pre}cte_nt/traces.jsonl'))}
C = Counter(); ex = []
for t in T:
    c = t['cands'][0]; s = (c['sql'] or ''); w = s.lstrip().lower().startswith('with'); f = 'W' if w else 'P'; fu = 'f' if int(t['tid']) else 'u'
    e = S.exq(s, t['db'])
    C[f + fu + 'n'] += 1; C[f + fu + 'ok'] += c['ok']; C[f + fu + 'err'] += e is None
    if w and not c['ok'] and len(ex) < 400: ex.append((t['q'], s, t['gold'], e is None))
print(f'######## {ds}')
for f, nm in (('W', 'WITH'), ('P', '普通')):
    for u, un in (('u', '首轮'), ('f', '追问')):
        n = C[f + u + 'n']
        print(f'  {nm} {un}: n={n} 正确 {100 * C[f + u + "ok"] / max(1, n):.1f} 执行失败 {100 * C[f + u + "err"] / max(1, n):.1f}')
import random
random.seed(0)
for q, s, g, err in random.sample(ex, min(7, len(ex))):
    print(f'  Q: {q[:110]}\n    P[{"执行失败" if err else "可执行"}]: {s[:260]}\n    G: {g[:160]}')
