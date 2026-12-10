#!/usr/bin/env python3
"""e340:首轮筛选结果,对照现役 P0 首轮。用法:eval_ft.py <ft_lesson ft_demo ...>"""
import os, sys
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'; os.chdir(REPO); os.environ['UNCAST'] = '1'
sys.path[:0] = [REPO, 'src', 'src/experiments/e273_select_train', 'src/experiments/e278_train_testsuite', 'src/experiments/e286_em_select', 'src/experiments/e326_cosql_train_mirror']
from slot_swap import labeled
V = sys.argv[1:]
for ds, tag, base in (('sparc', 's', 'e216_e055fp_firstA'), ('cosql', 't', 'e326t_e055fp_lesson')):
    BT = {(t['did'], t['tid']): t for t in labeled(ds, [base] * 8, 'e334_' + base) if int(t['tid']) == 0}
    B = {k: t['cands'][0]['ok'] for k, t in BT.items()}
    print(f'#### {ds} 首轮 {len(B)}:P0 {100 * sum(B.values()) / len(B):.2f}', flush=True)
    for v in V:
        rn = f'e340{tag}_{v}'
        if not os.path.exists(f'src/runs/{rn}/traces.jsonl'): continue
        XT = {(t['did'], t['tid']): t for t in labeled(ds, [rn] * 8, 'e340_' + rn)}
        if set(XT) != set(BT): raise RuntimeError(f'{rn}: incomplete first-turn evaluation')
        for k, t in XT.items():
            if (t['db'], t['q'], t['gold']) != (BT[k]['db'], BT[k]['q'], BT[k]['gold']):
                raise RuntimeError(f'{rn}: dialogue order mismatch at {k}')
        X = {k: t['cands'][0]['ok'] for k, t in XT.items()}
        K = sorted(set(X) & set(B))
        print(f'  {v:10s} {100 * sum(X[k] for k in K) / len(K):.2f}(n={len(K)})只它对 {sum(X[k] and not B[k] for k in K)} 只 P0 对 {sum(B[k] and not X[k] for k in K)}', flush=True)
