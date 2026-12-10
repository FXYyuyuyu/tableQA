#!/usr/bin/env python3
"""e263 诊断:8 链逐链 首轮 / 追问 TS(e241 vs e263),追问按"本轮共识纠偏是否替换了历史 SQL"分层。"""
import json, os, sys
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e163_first_error']
from mtsql.common import bootstrap_paths; bootstrap_paths()
from first_error import ts
CH = ['e215d_e055fp_lessonfirst', 'e139_plan2', 'e139_edit', 'e224d_e170_fix', 'e139_e005', 'e179d_opfirst_a7', 'e142_chainrw_bankv2', 'e224d_compedit_fix']
NEW = {'e224d_e170_fix': 'e263_own_e224d_e170_fix', 'e139_e005': 'e263_own_e139_e005', 'e224d_compedit_fix': 'e263_own_e224d_compedit_fix'}
L = lambda r: {(str(t['dialog_id']), t['turn_id']): t for t in map(json.loads, open(f'src/runs/{r}/traces.jsonl'))}
A = [L(f'e241_{c}') for c in CH]; B = [L(f'e263_{NEW.get(c, c)}') for c in CH]
keys = sorted(A[0]); G = {k: (A[0][k]['gold'], A[0][k]['db_id']) for k in keys}
allq = sorted({(t[k]['pred_sql'] or '', *G[k]) for t in A + B for k in keys})
with ProcessPoolExecutor(20) as ex: R = dict(zip(allq, map(bool, ex.map(ts, allq, chunksize=16))))
ok = lambda t, k: R[(t[k]['pred_sql'] or '', *G[k])]
f0 = [k for k in keys if k[1] == 0]; fu = [k for k in keys if k[1] > 0]
acc = lambda t, K: 100 * sum(ok(t, k) for k in K) / len(K)
print(f'{"链":<28}{"e241 首轮":>10}{"e263 首轮":>10}{"e241 追问":>10}{"e263 追问":>10}   追问 赢/输   e263 纠偏替换率')
for c, a, b in zip(CH, A, B):
    w = sum(ok(b, k) and not ok(a, k) for k in fu); l = sum(ok(a, k) and not ok(b, k) for k in fu)
    rep = 100 * sum(bool(b[k].get('consensus_replaced')) for k in fu) / len(fu); rep0 = 100 * sum(bool(a[k].get('consensus_replaced')) for k in fu) / len(fu)
    print(f'{c:<28}{acc(a, f0):10.2f}{acc(b, f0):10.2f}{acc(a, fu):10.2f}{acc(b, fu):10.2f}   {w:>3}/{l:<3}   {rep0:.1f}% → {rep:.1f}%')
json.dump({f'{r}|{i}': [list(k) for k in keys if ok(t, k)] for r, T in (('e241', A), ('e263', B)) for i, t in enumerate(T)}, open('src/experiments/e263_own_bank_deploy/ok_chains.json', 'w'))
