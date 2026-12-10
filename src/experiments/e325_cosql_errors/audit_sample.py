#!/usr/bin/env python3
"""e325 步骤 5:CoSQL 错轮随机抽样(种子 0,60 轮)供人工判读;打印上一轮问句与 gold、本轮问句 / gold / 胜者(票数)/ 池内正解。"""
import json, os, sys, random
from collections import Counter
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'; os.chdir(REPO)
sys.path[:0] = [REPO, 'src', 'src/experiments/e273_select_train']
import sel as S
T = json.load(open('src/experiments/e273_select_train/cache_dev_e316cfz.json'))
key = {(t['did'], t['tid']): i for i, t in enumerate(T)}
W = [S.select(t, prune=False, use_route=False) for t in T]
bad = [i for i in range(len(T)) if not W[i]['ok']]
random.seed(0); smp = sorted(random.sample(bad, int(sys.argv[1]) if len(sys.argv) > 1 else 60))
for n, i in enumerate(smp):
    t = T[i]; sig = [(S.exq(c['sql'], t['db']) or {}).get('sig') for c in t['cands']]
    ws = (S.exq(W[i]['sql'], t['db']) or {}).get('sig'); v = sum(s == ws for s in sig)
    okc = next((c['sql'] for c in t['cands'] if c['ok']), None); nok = sum(c['ok'] for c in t['cands'])
    s = f'[{n}] #{i} {t["db"]} j={t["tid"]}'
    if t['tid']:
        p = T[key[(t['did'], t['tid'] - 1)]]; s += f'\n  上问 {p["q"][:150]}\n  上gold {p["gold"][:150]}'
    s += f'\n  问 {t["q"][:220]}\n  gold {t["gold"][:200]}\n  胜者({v}票) {W[i]["sql"][:200]}'
    if okc: s += f'\n  池正解({nok}链) {okc[:180]}'
    print(s)
