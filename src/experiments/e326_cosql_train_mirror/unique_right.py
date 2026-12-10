#!/usr/bin/env python3
"""e326 步骤 20:每条链(含候选替换链)在"池投票错"的轮上答对的次数 / 与其余 7 链的两两一致率 / 错时与多数同错率。CoSQL train,TS 口径。"""
import json, os, sys
from collections import Counter
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'; os.chdir(REPO)
os.environ['UNCAST'] = '1'
sys.path[:0] = [REPO, 'src', 'src/experiments/e273_select_train', 'src/experiments/e278_train_testsuite', 'src/experiments/e286_em_select', 'src/experiments/e326_cosql_train_mirror']
import sel as S
from slot_swap import BASE, labeled
if __name__ == '__main__':
    runs0, tag0 = BASE['cosql']; A = labeled('cosql', runs0, tag0)
    B = labeled('cosql', [r if i != 2 else 'e326t_plan1' for i, r in enumerate(runs0)], 'e326ts_sw_2e326t_plan1')
    W = [S.select(t, prune=False, use_route=False) for t in A]
    sig = lambda c, db: (S.exq(c['sql'], db) or {}).get('sig')
    RN = sys.argv[1] if len(sys.argv) > 1 else 'e326t_plan1'; B = labeled('cosql', [r if i != 2 else RN for i, r in enumerate(runs0)], 'e326ts_sw_2' + RN)
    rows = [(f'槽{k}', [t['cands'][k] for t in A]) for k in (2,)] + [('plan1', [t['cands'][2] for t in B])]
    for nm, cs in rows:
        c = Counter()
        for t, w, x in zip(A, W, cs):
            others = [o for o in t['cands'] if o['slot'] != x['slot'] or nm == 'plan1']
            if nm == 'plan1': others = [o for o in t['cands'] if o['slot'] != 2]
            sx = sig(x, t['db']); agree = sum(sig(o, t['db']) == sx for o in others)
            c['一致'] += agree; c['n'] += len(others)
            if not w['ok']:
                c['池错'] += 1; c['池错·本链对'] += x['ok']; c['池错·本链对·支持≥2'] += x['ok'] and agree >= 1
            if not x['ok']: c['本链错'] += 1; c['本链错·与胜者同'] += sx == sig(w, t['db'])
        print(f"{nm:6s} 单链 {100*sum(x['ok'] for x in cs)/len(A):.1f} | 与其余链一致 {100*c['一致']/c['n']:.1f}% | 池错 {c['池错']} 轮中本链对 {c['池错·本链对']}(其中另有 ≥1 链同答 {c['池错·本链对·支持≥2']})| 本链错时与胜者同 {100*c['本链错·与胜者同']/max(1,c['本链错']):.0f}%", flush=True)
