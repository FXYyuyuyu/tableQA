#!/usr/bin/env python3
"""e156-B:"只错一轮且池里有答案"的 52 轮:票型、正确簇来自哪些候选、与胜出簇的差异类型。"""
import json, os, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, 'src/experiments/e149_oracle_anatomy'); sys.path.insert(0, 'src/experiments/e153_candidate_refine')
import anatomy as A
from transform_probe import canon, run

keys, META, SQL, TSL = A.load('dev')
OK = {tuple([k.split('|')[0], int(k.split('|')[1])]): v for k, v in json.load(open('src/experiments/e156_im_anatomy/deploy_ts.json')).items()}
D = defaultdict(list)
for k in keys: D[k[0]].append(k)
S = [next(k for k in ks if not OK[k]) for ks in D.values() if sum(not OK[k] for k in ks) == 1]
S = [k for k in S if any(TSL[(n, k)] for n in A.NM)]
jobs = sorted({(SQL[(n, k)], META[k]['db']) for n in A.NM for k in S})
with ProcessPoolExecutor(max_workers=20) as ex: RAW = dict(ex.map(run, jobs, chunksize=8))
CAN = {a: canon(r) for a, r in RAW.items()}
prof = Counter(); src = Counter(); kinds = Counter(); ex_ = defaultdict(list)
for k in S:
    g = defaultdict(list)
    for n in A.NM: g[CAN.get((SQL[(n, k)], META[k]['db']))].append(n)
    win = max(g.values(), key=len)
    cor = max((v for v in g.values() if any(TSL[(n, k)] for n in v)), key=len)
    prof[(len(win), len(cor))] += 1
    for n in cor: src[n] += 1
    f = A.part_f1(SQL[(win[0], k)], SQL[(cor[0], k)], META[k]['db'])
    c = A.classify(f) if f is not None else '无法解析'
    kinds[c] += 1
    if len(ex_[c]) < 3: ex_[c].append((k, len(win), len(cor), SQL[(win[0], k)], SQL[(cor[0], k)]))
print(f'"只错一轮且池里有答案"{len(S)} 轮')
print('  票型(胜出簇票数, 正确簇票数):' + ' / '.join(f'{a}:{b} ×{v}' for (a, b), v in sorted(prof.items(), key=lambda x: -x[1])))
print(f'  正确簇票数 ≥ 胜出簇 − 1 的 {sum(v for (a, b), v in prof.items() if b >= a - 1)} 轮')
print('  正确簇成员来自:' + ' / '.join(f'{n} {v}' for n, v in src.most_common()))
print('  胜出簇 vs 正确簇的部件差:' + ' / '.join(f'{c} {v}' for c, v in kinds.most_common()))
for c, lst in ex_.items():
    for k, a, b, w, r in lst[:2]:
        print(f'   [{c}] {k} {a}:{b}\n      胜: {w[:140]}\n      对: {r[:140]}')
