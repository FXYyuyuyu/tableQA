#!/usr/bin/env python3
"""e156-F(J5):"执行结果为空 / 报错"作为生成端重试触发器的先验。按首轮 / 追问分开。
train:gold 结果为空的基率(train 全部 9025 轮);镜像 8 链:答案空/错的比例、P(答错 | 空)。dev:同上(TS 标签)。"""
import json, os, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, 'src/experiments/e149_oracle_anatomy')
import anatomy as A
from transform_probe import canon, run
from mtsql.data.loader import load_dialogues

D = load_dialogues('sparc', 'train')
jobs = sorted({(t['query'], d['database_id']) for d in D for t in d['interaction']})
with ProcessPoolExecutor(max_workers=20) as ex: G = dict(ex.map(run, jobs, chunksize=64))
st = Counter()
for d in D:
    for j, t in enumerate(d['interaction']):
        r = G[(t['query'], d['database_id'])]; p = '首轮' if j == 0 else '追问'
        st[(p, 'n')] += 1; st[(p, 'empty')] += (r is not None and len(r) == 0); st[(p, 'err')] += r is None
for p in ('首轮', '追问'):
    print(f'train gold {p}:结果为空 {100*st[(p,"empty")]/st[(p,"n")]:.1f}% / 执行报错 {100*st[(p,"err")]/st[(p,"n")]:.1f}%')
for split in ('train', 'dev'):
    keys, META, SQL, TSL = A.load(split)
    jobs = sorted({(SQL[(n, k)], META[k]['db']) for n in A.NM for k in keys} | {(META[k]['gold'], META[k]['db']) for k in keys})
    with ProcessPoolExecutor(max_workers=20) as ex: RAW = dict(ex.map(run, jobs, chunksize=64))
    CAN = {a: canon(r) for a, r in RAW.items()}
    if TSL is None:
        def ok(s, k):
            g = (META[k]['gold'], META[k]['db']); c = CAN.get((s, META[k]['db']))
            if c is None or c != CAN[g]: return False
            return canon(RAW[(s, META[k]['db'])], True) == canon(RAW[g], True) if 'order by' in META[k]['gold'].lower() else True
        OK = {(n, k): ok(SQL[(n, k)], k) for n in A.NM for k in keys}
    else: OK = TSL
    print(f'\n{split} 8 链(按首轮 / 追问):')
    for p in ('首轮', '追问'):
        ks = [k for k in keys if (k[1] == 0) == (p == '首轮')]
        c = Counter()
        for n in A.NM:
            for k in ks:
                r = RAW[(SQL[(n, k)], META[k]['db'])]; g = RAW[(META[k]['gold'], META[k]['db'])]
                kind = 'err' if r is None else ('empty' if len(r) == 0 else 'rows')
                c[(kind, 'n')] += 1; c[(kind, 'wrong')] += not OK[(n, k)]
                if kind == 'empty': c[('empty', 'gold_empty')] += (g is not None and len(g) == 0)
        N = len(ks) * len(A.NM)
        for kind, lab in (('empty', '结果为空'), ('err', '执行报错'), ('rows', '有结果')):
            n_ = c[(kind, 'n')]
            extra = f',其中 gold 也为空 {100*c[("empty","gold_empty")]/max(n_,1):.0f}%' if kind == 'empty' else ''
            print(f'  {p} {lab:<6} 占 {100*n_/N:5.1f}%  答错率 {100*c[(kind,"wrong")]/max(n_,1):5.1f}%{extra}')
