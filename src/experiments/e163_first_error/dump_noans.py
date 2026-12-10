#!/usr/bin/env python3
"""e163-D:dev 失败对话中"首错轮且池内无正解"的全部轮(不抽样),导出审读材料。"""
import json, os, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e163_first_error']
import anatomy as A
from transform_probe import canon, run
from first_error import change_type, ts
from mtsql.data.loader import load_dialogues

keys, META, SQL, TSL = A.load('dev')
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
by = defaultdict(dict)
for r in R: by[int(r['dialog_id'])][r['turn_id']] = None
lines = [l.rstrip('\n') for l in open('src/experiments/e160_shape_values/out/pred_e160_A.sql', encoding='utf-8')]
it = iter(lines); pred = {}
for i in range(max(by) + 1):
    if i > 0: next(it)
    for j in sorted(by.get(i, {})): pred[(str(i), j)] = next(it)
with ProcessPoolExecutor(max_workers=16) as ex:
    DEP = dict(zip(keys, ex.map(ts, [(pred[k], META[k]['gold'], META[k]['db']) for k in keys], chunksize=8)))
Dv = load_dialogues('sparc', 'dev')
D = defaultdict(list)
for k in keys: D[k[0]].append(k)
S = []
for did, ks in D.items():
    ks = sorted(ks, key=lambda k: k[1]); bad = [k for k in ks if not DEP[k]]
    if os.environ.get('LATER'):
        for k in bad[1:]:
            if not any(TSL[(n, k)] for n in A.NM): S.append((k, False))
    elif bad and not any(TSL[(n, bad[0])] for n in A.NM): S.append((bad[0], len(bad) == 1))
S.sort(key=lambda x: (int(x[0][0]), x[0][1]))
jobs = sorted({(SQL[(n, k)], META[k]['db']) for n in A.NM for k, _ in S} | {(META[k]['gold'], META[k]['db']) for k, _ in S})
with ProcessPoolExecutor(max_workers=20) as ex: RAW = dict(ex.map(run, jobs, chunksize=8))
CAN = {a: canon(r) for a, r in RAW.items()}
head = lambda r: 'ERROR' if r is None else (f'{len(r)}行: ' + '; '.join(str(tuple(x))[:60] for x in r[:2]))
print(f'{"首错之后" if os.environ.get("LATER") else "首错"}轮且池内无正解:{len(S)} 轮')
for i, (k, only) in enumerate(S):
    turns = Dv[int(k[0])]['interaction']; j = k[1]
    ct = change_type(turns[j - 1]['query'] if j else None, META[k]['gold'])
    print(f'\n##### [{i}] {k} db={META[k]["db"]} 类型={ct} 救回即整段对={only}')
    for h in range(j): print(f'  Q{h}: {turns[h]["utterance"]}')
    if j:
        pk = (k[0], j - 1)
        print(f'  上一轮 gold: {turns[j-1]["query"]}')
        print(f'  上一轮部署: {pred[pk]}  [{"对" if DEP[pk] else "错"}]')
    print(f'  Q*: {turns[j]["utterance"]}\n  GOLD: {META[k]["gold"]}\n     → {head(RAW[(META[k]["gold"], META[k]["db"])])}')
    g = defaultdict(list)
    for n in A.NM: g[CAN.get((SQL[(n, k)], META[k]['db']))].append(n)
    for c, ns in sorted(g.items(), key=lambda kv: -len(kv[1]))[:3]:
        s = SQL[(ns[0], k)]
        print(f'  [{len(ns)}票] {s[:230]}\n     → {head(RAW[(s, META[k]["db"])])}')
