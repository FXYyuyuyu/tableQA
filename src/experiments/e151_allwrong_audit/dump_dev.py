#!/usr/bin/env python3
"""e151-dev:dev 上现役 8 条候选(官方 test-suite)全错 194 轮随机抽 40,导出审读材料。"""
import json, os, random, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'e149_oracle_anatomy'))
import anatomy as A
from transform_probe import canon, run
from mtsql.data.loader import load_dialogues

keys, META, SQL, TSL = A.load('dev')
D = load_dialogues('sparc', 'dev')
bad = [k for k in keys if D[int(k[0])]['interaction'][k[1]]['query'].strip() != META[k]['gold'].strip()]
assert not bad, f'dev 对话编号未对齐 {bad[:3]}'
AW = [k for k in keys if not any(TSL[(n, k)] for n in A.NM)]
jobs = sorted({(SQL[(n, k)], META[k]['db']) for n in A.NM for k in AW} | {(META[k]['gold'], META[k]['db']) for k in AW})
with ProcessPoolExecutor(max_workers=20) as ex: RAW = dict(ex.map(run, jobs, chunksize=16))
CAN = {a: canon(r) for a, r in RAW.items()}
random.Random(0).shuffle(AW); S = sorted(AW[:40], key=lambda k: (int(k[0]), k[1]))
head = lambda r: 'ERROR' if r is None else (f'{len(r)} 行: ' + '; '.join(str(tuple(x))[:70] for x in r[:3]))
print(f'dev 全错 {len(AW)} 轮,抽 {len(S)}')
for i, k in enumerate(S):
    turns = D[int(k[0])]['interaction']
    g = defaultdict(list)
    for n in A.NM: g[CAN.get((SQL[(n, k)], META[k]['db']))].append(n)
    print(f'\n##### [{i}] {k} db={META[k]["db"]}')
    for j in range(k[1]): print(f'  Q{j}: {turns[j]["utterance"]}')
    if k[1]: print(f'  上一轮 gold: {turns[k[1]-1]["query"]}')
    print(f'  Q*: {turns[k[1]]["utterance"]}\n  GOLD: {META[k]["gold"]}\n     → {head(RAW[(META[k]["gold"], META[k]["db"])])}')
    for c, ns in sorted(g.items(), key=lambda kv: -len(kv[1]))[:3]:
        s = SQL[(ns[0], k)]
        print(f'  [{len(ns)}票] {s[:220]}\n     → {head(RAW[(s, META[k]["db"])])}')
