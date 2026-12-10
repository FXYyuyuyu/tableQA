#!/usr/bin/env python3
"""e327 步骤 5:按池错轮的错误类(胜者 vs gold:集合 / 投影 / 重数 / 排序 / 其他),各链答对数;"独有"= 其余现役链全错。"""
import os, sys
from collections import Counter
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'; os.chdir(REPO)
os.environ.update(UNCAST='1', UGROUND='1', IXPREF='1', NOJ2='1')
sys.path[:0] = [REPO, 'src', 'src/experiments/e273_select_train', 'src/experiments/e278_train_testsuite', 'src/experiments/e286_em_select', 'src/experiments/e326_cosql_train_mirror', 'src/experiments/e323_anchor_infer', 'src/experiments/e327_cosql_followup_gen']
import sel as S
from slot_swap import BASE, labeled
import importlib.util as _u; _s = _u.spec_from_file_location('h327', 'src/experiments/e327_cosql_followup_gen/headroom.py'); _m = _u.module_from_spec(_s); _s.loader.exec_module(_m); kind = _m.kind
runs0, tag0 = BASE['cosql']; A = labeled('cosql', runs0, tag0); W = [S.select(t, prune=False, use_route=False) for t in A]
C = {f'槽{k} {r[11:]}': [t['cands'][k] for t in A] for k, r in enumerate(runs0)}
for rn in ('e327t_anchor', 'e327t_reldrv', 'e327t_plain'): C[rn] = [t['cands'][0] for t in labeled('cosql', [rn] * 8, 'e327_' + rn)]
K = ('集合', '投影', '重数', '排序', '其他(条件/连接)')
tot = Counter(); R = {n: Counter() for n in C}
for i, (t, w) in enumerate(zip(A, W)):
    if w['ok']: continue
    ks = kind(w['sql'], t['gold']); tot.update(ks)
    for n, cs in C.items():
        if cs[i]['ok']:
            uniq = not any(o['ok'] for o in t['cands'] if o is not cs[i])
            for k in ks: R[n][k] += 1; R[n][k + '·独有'] += uniq
print('池错轮 类别数:', ' '.join(f'{k} {tot[k]}' for k in K))
for n, c in R.items(): print(f'{n:22s}', ' | '.join(f'{k[:2]} {c[k]:2d}({c[k + "·独有"]})' for k in K))
