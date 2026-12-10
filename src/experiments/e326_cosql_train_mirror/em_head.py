#!/usr/bin/env python3
"""e326 步骤 18:EM 头寸(复刻栈 + 簇内键)。胜者 EM 错时，胜簇内有 EM 对成员 / 池内有 EM 对候选;只换 EM 的段级上限(TS 不变的换法)。四缓存。"""
import os, sys
from collections import defaultdict, Counter
from concurrent.futures import ProcessPoolExecutor
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'; os.chdir(REPO)
sys.path[:0] = [REPO, 'src', 'src/experiments/e273_select_train', 'src/experiments/e286_em_select', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e326_cosql_train_mirror']
import sel as S
from em_class import emj
from repr_gap import CACHES
if __name__ == '__main__':
    for nm, f in CACHES.items():
        T = f()
        if S.UGROUND: S.set_ctx(T)
        R = []
        for t in T:
            info = {}; ch = S.select(t, prune=False, use_route=False, info=info)
            mem = [t['cands'][j] for j in info['groups'][info['win']]] if 'win' in info else [ch]
            R.append((t, ch, mem))
        jobs = sorted({(c['sql'] or '', t['gold'], t['db']) for t, ch, mem in R for c in t['cands'] + [ch]})
        with ProcessPoolExecutor(16) as ex: EM = dict(ex.map(emj, jobs, chunksize=16))
        em = lambda s, t: EM[(s or '', t['gold'], t['db'])]
        D0, D1, D2 = defaultdict(list), defaultdict(list), defaultdict(list); c = Counter()
        for t, ch, mem in R:
            e0 = em(ch['sql'], t); e1 = e0 or any(em(m['sql'], t) and m['ok'] == ch['ok'] for m in mem); e2 = e0 or any(em(x['sql'], t) for x in t['cands'])
            c['胜者 EM 对'] += e0; c['胜者 TS 对 EM 错'] += ch['ok'] and not e0; c['胜簇内 EM 对'] += e1 and not e0; c['池内 EM 对'] += e2 and not e0
            D0[t['did']].append(e0); D1[t['did']].append(e1); D2[t['did']].append(e2)
        n = len(T); m = len(D0); im = lambda D: 100 * sum(all(v) for v in D.values()) / m
        print(f"== {nm}: QM-EM {100*c['胜者 EM 对']/n:.2f} IM-EM {im(D0):.2f} | TS 对 EM 错 {c['胜者 TS 对 EM 错']} 轮;胜簇内有 EM 对 {c['胜簇内 EM 对']} 轮(IM-EM 上限 {im(D1):.2f});池内 {c['池内 EM 对']}(上限 {im(D2):.2f})", flush=True)
