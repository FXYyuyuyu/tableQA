#!/usr/bin/env python3
"""e179:GPU 掉线时 A7 只跑完一部分对话;在"已完整生成的对话"上,对比 A7 与 A5 / A5i 的原始输出(都不做 R1/R2 修复,口径一致)。
dev 用测试库 TS(ex_correct),train 用原库官方口径。仅作初步读数,不作决策。"""
import json, os, sys
import numpy as np
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e163_first_error']
from mtsql.common import bootstrap_paths; bootstrap_paths()
from transform_probe import canon, run
from first_error import ts

RUNS = {'train': {'A5': 'e178_opfirst_a5', 'A5i': 'e178_opfirst_a5i', 'A7': 'e179_opfirst_a7'},
        'dev': {'A5': 'e178d_opfirst_a5', 'A5i': 'e178d_opfirst_a5i', 'A7': 'e179d_opfirst_a7'}}


def load(rn):
    d = defaultdict(dict)
    for l in open(f'src/runs/{rn}/traces.jsonl', encoding='utf-8'):
        t = json.loads(l); d[str(t['dialog_id'])][int(t['turn_id'])] = t
    return {k: v for k, v in d.items() if len(v) == next(iter(v.values()))['n_turns']}


def ok_train(a):
    s, g, db = a
    from transform_probe import canon as C
    from anatomy import DD
    r, rg = run((s, db))[1], run((g, db))[1]
    if r is None or rg is None or C(r) != C(rg): return False
    return C(r, True) == C(rg, True) if 'order by' in g.lower() else True


for split, R in RUNS.items():
    T = {v: load(rn) for v, rn in R.items()}
    dl = sorted(set.intersection(*[set(x) for x in T.values()]), key=int)
    items = [(d, j) for d in dl for j in sorted(T['A7'][d])]
    print(f'\n## {split}:A7 已完成 {len(T["A7"])} 段,与 A5 / A5i 共有 {len(dl)} 段、{len(items)} 轮')
    res = {}
    for v in R:
        jobs = [(T[v][d][j]['pred_sql'] or '', T[v][d][j]['gold'], T[v][d][j]['db_id']) for d, j in items]
        with ProcessPoolExecutor(max_workers=16) as ex:
            res[v] = list(ex.map(ts if split == 'dev' else ok_train, jobs, chunksize=8))
    idx = {it: i for i, it in enumerate(items)}
    for v in R:
        okv = res[v]
        fu = [i for i, (d, j) in enumerate(items) if j > 0]
        w = [i for i in fu if not okv[idx[(items[i][0], items[i][1] - 1)]]]
        r = [i for i in fu if okv[idx[(items[i][0], items[i][1] - 1)]]]
        dlg = defaultdict(list)
        for i, (d, j) in enumerate(items): dlg[d].append(okv[i])
        print(f'  {v:<4} 全部 {100*np.mean(okv):.2f};追问 {100*np.mean([okv[i] for i in fu]):.2f};'
              f'上一轮错后 {100*np.mean([okv[i] for i in w]):.1f}%({len(w)})/ 对后 {100*np.mean([okv[i] for i in r]):.1f}%;'
              f'整段对 {100*np.mean([all(x) for x in dlg.values()]):.1f}%')
