#!/usr/bin/env python3
"""e185:承接指代问句上 gold 为什么不满足"当前结果在上一轮结果范围内"——拆原因 + 例子(train 镜像外全量 + dev)。"""
import json, os, re, sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e185_relation_signals', 'src/experiments/e163_first_error']
from mtsql.common import bootstrap_paths; bootstrap_paths()
from transform_probe import run
from j5 import REFINE, COUNTPREV, isnum
from first_error import parts
from mtsql.data.loader import load_dialogues


def reason(cur, prev, csql, psql):
    if cur is None or prev is None: return '执行失败'
    if not cur: return '当前为空'
    pc, pp = parts(csql), parts(psql)
    if pc and pp and not (pc['tabs'] & pp['tabs']): return '换了表(无共同表)'
    ccols, pcols = list(zip(*cur)), list(zip(*prev))
    nonnum = [c for c in ccols if not all(isnum(v) for v in c)]
    hit = any(set(map(str, c)) <= set(map(str, p)) for c in nonnum for p in pcols)
    if hit and len(cur) <= len(prev): return '满足'
    if hit: return '值在范围内但行数更多(连接展开/重复)'
    if not nonnum:
        hitn = any(set(map(str, c)) <= set(map(str, p)) for c in ccols for p in pcols)
        return '只有数值列·数值在范围内' if hitn else '只有数值列·上一轮无可比列'
    if pc and pp and pc['conds'] >= pp['conds']: return '条件是上一轮超集·但投影列上一轮没有'
    return '条件不是上一轮超集(改条件 / 换范围)'


for split in ('train', 'dev'):
    D = load_dialogues('sparc', split)
    if split == 'train':
        mir = set(json.load(open('src/experiments/e147_train_mirror/mirror_ids.json')))
        D = [d for i, d in enumerate(D) if i not in mir][:1200]
    items = []
    for d in D:
        it = d['interaction']
        for j in range(1, len(it)):
            q = it[j]['utterance']
            if REFINE.search(q) and not COUNTPREV.search(q):
                items.append((d['database_id'], q, it[j]['query'], it[j - 1]['query'], it[j - 1]['utterance']))
    jobs = sorted({(x[2], x[0]) for x in items} | {(x[3], x[0]) for x in items})
    with ProcessPoolExecutor(max_workers=20) as ex: RAW = dict(ex.map(run, jobs, chunksize=16))
    c = Counter(); ex_ = {}
    for db, q, g, pg, pq in items:
        r = reason(RAW[(g, db)], RAW[(pg, db)], g, pg); c[r] += 1
        ex_.setdefault(r, []).append((pq, q, pg, g))
    n = sum(c.values())
    print(f'\n## {split}:承接指代追问 {n} 轮(gold)')
    for r, v in c.most_common(): print(f'  {r:<30} {v:>4}({100*v/n:.0f}%)')
    for r in ('条件不是上一轮超集(改条件 / 换范围)', '条件是上一轮超集·但投影列上一轮没有', '只有数值列·上一轮无可比列'):
        for pq, q, pg, g in ex_.get(r, [])[:2]:
            print(f'   [{r[:8]}] 上问: {pq[:60]} | 问: {q[:60]}\n        上 SQL: {pg[:110]}\n        SQL  : {g[:110]}')
