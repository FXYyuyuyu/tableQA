#!/usr/bin/env python3
"""e324 步骤 0e:CoSQL 追问 8 链全同错轮抽样(人工判读：标注任意 / 真错 / 指称解析错)。"""
import json, os, sys, random
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'; os.chdir(REPO)
sys.path[:0] = [REPO, 'src', 'src/experiments/e273_select_train']
import sel as S
random.seed(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
T = json.load(open('src/experiments/e273_select_train/cache_dev_e316cfz.json'))
key = {(t['did'], t['tid']): i for i, t in enumerate(T)}; ex = []
for i, t in enumerate(T):
    if t['tid'] == 0 or any(c['ok'] for c in t['cands']): continue
    sig = {(S.exq(c['sql'], t['db']) or {}).get('sig') for c in t['cands']}
    if len(sig) == 1: ex.append(i)
print('8 链全同错', len(ex))
for i in random.sample(ex, 16):
    t = T[i]; p = T[key[(t['did'], t['tid'] - 1)]]
    print(f'--- #{i} {t["db"]} j={t["tid"]}\n  上问 {p["q"][:130]}\n  上gold {p["gold"][:140]}\n  本问 {t["q"][:160]}\n  gold {t["gold"][:160]}\n  全体 {t["cands"][0]["sql"][:160]}')
