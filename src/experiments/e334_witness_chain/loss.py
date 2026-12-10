#!/usr/bin/env python3
"""e334 步骤 4:witness 比 plain 单链低 8 点，损失落在哪类：plain 对 / witness 错 的轮按 witness vs gold 主类计，反向同算;另报按轮次与正见证状态。"""
import json, os, sys
from collections import Counter, defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from attrib import S, labeled, kinds, PRI

X = [t['cands'][0] for t in labeled('cosql', ['e334t_witness'] * 8, 'e327_e334t_witness')]
A = labeled('cosql', ['e327t_plain'] * 8, 'e327_e327t_plain'); Y = [t['cands'][0] for t in A]
by = defaultdict(dict)
for i, t in enumerate(A): by[t['did']][t['tid']] = i
prev = {}
for d, v in by.items():
    ks = sorted(v)
    for j, k in enumerate(ks): prev[v[k]] = v[ks[j - 1]] if j else None
tr = {(str(t['dialog_id']), t['turn_id']): t['response'] or '' for t in map(json.loads, open('src/runs/e334t_witness/traces.jsonl'))}
for nm, P, Q in (('plain 对 / witness 错', Y, X), ('witness 对 / plain 错', X, Y)):
    C = Counter(); D = Counter(); n = 0
    for i, t in enumerate(A):
        if not (P[i]['ok'] and not Q[i]['ok']): continue
        n += 1; p = prev[i]
        C[min(kinds(Q[i]['sql'], t['gold'], A[p]['gold'] if p is not None else None, Q[p]['sql'] if p is not None else None), key=PRI.index)] += 1
        D['首轮' if t['tid'] == 0 else '追问'] += 1
    print(f'{nm} {n}:' + ' '.join(f'{k} {C[k]}' for k in PRI if C[k]) + ' | ' + ' '.join(f'{k} {v}' for k, v in D.items()))
for k in (0, 1):
    ii = [i for i, t in enumerate(A) if (t['tid'] == 0) == (k == 0)]
    print(f'{"首轮" if k == 0 else "追问"} {len(ii)}:plain {100*sum(Y[i]["ok"] for i in ii)/len(ii):.1f} witness {100*sum(X[i]["ok"] for i in ii)/len(ii):.1f}')
