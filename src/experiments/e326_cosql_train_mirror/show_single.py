#!/usr/bin/env python3
"""e326:打印 CoSQL train 只错一轮段的错轮(随机 40,种子 2),含上一轮问句与 gold、8 链 SQL 的簇票。"""
import json, os, sys, random
from collections import defaultdict, Counter
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'; os.chdir(REPO)
sys.path[:0] = [REPO, 'src', 'src/experiments/e273_select_train', 'src/experiments/e286_em_select', 'src/experiments/e326_cosql_train_mirror']
import sel as S
if __name__ == '__main__':
    T = json.load(open('src/experiments/e273_select_train/cache_train_e326ts_TS.json'))
    W = [S.select(t, prune=False, use_route=False) for t in T]; D = defaultdict(list); by = {}
    for t, w in zip(T, W): D[t['did']].append(w['ok']); by[(t['did'], t['tid'])] = t
    X = [(t, w) for t, w in zip(T, W) if not w['ok'] and sum(not x for x in D[t['did']]) == 1]
    random.seed(int(sys.argv[1]) if len(sys.argv) > 1 else 2)
    for t, w in random.sample(X, 40):
        p = by.get((t['did'], t['tid'] - 1))
        g = Counter((S.exq(c['sql'], t['db']) or {}).get('sig') for c in t['cands'])
        ok = any(c['ok'] for c in t['cands'])
        print(f"\n### {t['db']} d{t['did']} t{t['tid']} 池有对={ok} 胜票={g[(S.exq(w['sql'], t['db']) or {}).get('sig')]}")
        if p: print(f"  prevQ: {p['q'][:160]}\n  prevG: {p['gold']}")
        print(f"  Q: {t['q'][:240]}\n  P: {w['sql']}\n  G: {t['gold']}")
