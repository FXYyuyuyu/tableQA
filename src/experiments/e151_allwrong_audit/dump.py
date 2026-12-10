#!/usr/bin/env python3
"""e151:train 镜像集 8 条全错轮随机抽 40 个,导出人工审读材料(问句历史、gold、池内前 3 个不同答案、原库结果头部)。"""
import json, os, random, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'e149_oracle_anatomy'))
import anatomy as A
from transform_probe import canon, run
from mtsql.data.loader import load_dialogues

keys, META, SQL, _ = A.load('train')
mids = json.load(open(os.path.join(os.path.dirname(HERE), 'e147_train_mirror', 'mirror_ids.json')))
D = load_dialogues('sparc', 'train')
jobs = sorted({(SQL[(n, k)], META[k]['db']) for n in A.NM for k in keys} | {(META[k]['gold'], META[k]['db']) for k in keys})
with ProcessPoolExecutor(max_workers=20) as ex: RAW = dict(ex.map(run, jobs, chunksize=64))
CAN = {a: canon(r) for a, r in RAW.items()}
def ok(s, k):
    g = (META[k]['gold'], META[k]['db']); c = CAN.get((s, META[k]['db']))
    if c is None or c != CAN[g]: return False
    return canon(RAW[(s, META[k]['db'])], True) == canon(RAW[g], True) if 'order by' in META[k]['gold'].lower() else True
AW = [k for k in keys if not any(ok(SQL[(n, k)], k) for n in A.NM)]
random.Random(0).shuffle(AW); S = sorted(AW[:40])
head = lambda r: 'ERROR' if r is None else (f'{len(r)} 行: ' + '; '.join(str(tuple(x))[:70] for x in r[:3]))
out = []
for k in S:
    d = D[mids[int(k[0])]]; turns = d['interaction']
    g = defaultdict(list)
    for n in A.NM: g[CAN.get((SQL[(n, k)], META[k]['db']))].append(n)
    clusters = sorted(g.items(), key=lambda kv: -len(kv[1]))[:3]
    out.append(dict(key=k, db=META[k]['db'], hist=[t['utterance'] for t in turns[:k[1]]], prev_gold=turns[k[1]-1]['query'] if k[1] else '',
                    q=turns[k[1]]['utterance'], gold=META[k]['gold'], gold_res=head(RAW[(META[k]['gold'], META[k]['db'])]),
                    cands=[dict(n=len(ns), sql=SQL[(ns[0], k)], res=head(RAW[(SQL[(ns[0], k)], META[k]['db'])])) for c, ns in clusters]))
json.dump(out, open(os.path.join(HERE, 'sample40.json'), 'w'), ensure_ascii=False, indent=1)
print(f'全错 {len(AW)} 轮,抽 {len(out)}')
for i, x in enumerate(out):
    print(f'\n##### [{i}] {x["key"]} db={x["db"]}')
    for j, h in enumerate(x['hist']): print(f'  Q{j}: {h}')
    if x['prev_gold']: print(f'  上一轮 gold: {x["prev_gold"]}')
    print(f'  Q*: {x["q"]}\n  GOLD: {x["gold"]}\n     → {x["gold_res"]}')
    for c in x['cands']: print(f'  [{c["n"]}票] {c["sql"][:220]}\n     → {c["res"]}')
