#!/usr/bin/env python3
"""e327 步骤 4:anchor 链自报 ANCHOR 与 gold 锚点类(e323 表+列 Jaccard 口径)的一致;按 gold 类 × 上一轮池提交对错,比较 anchor 链 / 池投票 / 现役最强追问链的 TS 正确率。"""
import json, os, re, sys
from collections import defaultdict, Counter
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'; os.chdir(REPO)
os.environ.update(UNCAST='1', UGROUND='1', IXPREF='1', NOJ2='1')
sys.path[:0] = [REPO, 'src', 'src/experiments/e273_select_train', 'src/experiments/e278_train_testsuite', 'src/experiments/e286_em_select', 'src/experiments/e326_cosql_train_mirror', 'src/experiments/e323_anchor_infer']
import sel as S
from slot_swap import BASE, labeled
from anchor_labels import label
RN = sys.argv[1] if len(sys.argv) > 1 else 'e327t_anchor'
runs0, tag0 = BASE['cosql']; A = labeled('cosql', runs0, tag0); X = labeled('cosql', [RN] * 8, 'e327_' + RN)
W = [S.select(t, prune=False, use_route=False) for t in A]
R = {(str(r['dialog_id']), r['turn_id']): r['response'] or '' for r in map(json.loads, open(f'src/runs/{RN}/traces.jsonl'))}
by = defaultdict(list)
for i, t in enumerate(A): by[t['did']].append(i)
conf = Counter(); st = defaultdict(Counter)
for d, ix in by.items():
    ix.sort(key=lambda i: A[i]['tid']); gs = [A[i]['gold'] for i in ix]
    for p in range(1, len(ix)):
        i = ix[p]; g = label(gs, p)[0]
        m = re.search(r'(?im)^\s*ANCHOR\s*:\s*(\S+)', R[(A[i]['did'], A[i]['tid'])])
        a = m.group(1).strip('.').lower() if m else '?'
        mine = '无依赖' if a.startswith('none') else ('上一轮' if a == str(p) else ('更早轮' if a.isdigit() and int(a) < p else '?'))
        conf[(g, mine)] += 1
        k = (g, '上轮池对' if W[ix[p - 1]]['ok'] else '上轮池错'); c = st[k]
        c['n'] += 1; c['池'] += W[i]['ok']; c['新链'] += X[i]['cands'][0]['ok']; c['槽6'] += A[i]['cands'][6]['ok']
        c['新链·池错时对'] += X[i]['cands'][0]['ok'] and not W[i]['ok']; c['自报=gold'] += mine == g
print(f'== {RN} 自报锚点 vs gold 类(行 gold,列 自报)')
for g in ('上一轮', '更早轮', '无依赖'):
    n = sum(v for (a, b), v in conf.items() if a == g)
    print(f'  {g} {n}: ' + ' '.join(f'{b} {conf[(g, b)]}' for b in ('上一轮', '更早轮', '无依赖', '?')))
for k in sorted(st):
    c = st[k]; n = c['n']
    print(f"  {k[0]}·{k[1]} n {n}: 池 {100*c['池']/n:.0f} 新链 {100*c['新链']/n:.0f} chainrw {100*c['槽6']/n:.0f} | 池错时新链对 {c['新链·池错时对']} | 自报一致 {100*c['自报=gold']/n:.0f}%")
