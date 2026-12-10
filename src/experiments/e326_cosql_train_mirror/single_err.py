#!/usr/bin/env python3
"""e326 步骤 7:只错一轮的段(IM 可收割集)分解:首轮/追问 × 票型(池无 TS 对 / 胜簇有对仅代表错 / 正解簇差 1 票内 / 差 ≥2 票)× EX 对 TS 错。"""
import json, os, sys
from collections import Counter, defaultdict
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'; os.chdir(REPO)
sys.path[:0] = [REPO, 'src', 'src/experiments/e273_select_train', 'src/experiments/e286_em_select', 'src/experiments/e326_cosql_train_mirror']
import sel as S
from repr_gap import CACHES, winners


def vtype(t, ch, mem):
    if not any(c['ok'] for c in t['cands']): return '池无对'
    if any(m['ok'] for m in mem): return '胜簇有对(代表错)'
    g = defaultdict(list)
    for c in t['cands']:
        e = S.exq(c['sql'], t['db'])
        if e: g[e['sig']].append(c)
    ws = (S.exq(ch['sql'], t['db']) or {}).get('sig')
    nw = len(g.get(ws, [])); nok = max((len(v) for v in g.values() if any(c['ok'] for c in v)), default=0)
    if nok == 0: return '池有对但不可执行?'
    return f'正解簇差{"≤1" if nw - nok <= 1 else "≥2"}票'


if __name__ == '__main__':
    for nm, f in CACHES.items():
        T = f(); R = [(t,) + winners(t) for t in T]; D = defaultdict(list)
        for t, ch, mem in R: D[t['did']].append(ch['ok'])
        ne = {d: sum(not x for x in v) for d, v in D.items()}
        c = Counter()
        for t, ch, mem in R:
            if ch['ok'] or ne[t['did']] != 1: continue
            gs = (S.exq(t['gold'], t['db']) or {}).get('sig'); exok = gs is not None and (S.exq(ch['sql'], t['db']) or {}).get('sig') == gs
            pos = '首轮' if t['tid'] == 0 else '追问'
            c[(pos, vtype(t, ch, mem))] += 1; c[(pos, 'EX对TS错')] += exok; c[(pos, '合计')] += 1
        print(f'== {nm} 段 {len(D)} 整段对 {sum(v == 0 for v in ne.values())} 只错一轮 {sum(v == 1 for v in ne.values())}(每段 {100/len(D):.2f}pp)')
        for pos in ('首轮', '追问'):
            print('   ' + pos + ': ' + ', '.join(f'{k[1]} {v}' for k, v in sorted(c.items(), key=lambda x: -x[1]) if k[0] == pos))
