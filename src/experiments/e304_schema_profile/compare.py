#!/usr/bin/env python3
"""e304 单链对照(train 镜像,自造测试库口径):列画像 vs 基线(e055fp:e284_base;e005:e147_e005);
另报与现役池其余链(独立运行版)的错时同错率变化。"""
import json, os, sys
import numpy as np
from concurrent.futures import ProcessPoolExecutor
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
sys.path[:0] = [REPO, os.path.join(REPO, 'src'), os.path.join(REPO, 'src/experiments/e278_train_testsuite')]
import tsjudge as TJ
TJ.SUITE = os.path.join(REPO, 'src/experiments/e278_train_testsuite/suite_train')
L = lambda r: {f"{t['dialog_id']}|{t['turn_id']}": t for t in map(json.loads, open(os.path.join(REPO, f'src/runs/{r}/traces.jsonl')))}
OTHERS = ['e147_plan2', 'e147_edit', 'e170_shapefirst_vhfollow', 'e179_opfirst_a7', 'e147_chainrw_v2', 'e147_compedit']


def main():
    pairs = [('e055fp + 列画像', 'e284_base', 'e304t_e055fp_prof'), ('e005 + 列画像', 'e147_e005', 'e304t_e005_prof')]
    runs = {r: L(r) for _, a, b in pairs for r in (a, b) if os.path.exists(os.path.join(REPO, f'src/runs/{r}/traces.jsonl'))}
    for r in OTHERS: runs[r] = L(r)
    keys = sorted(set.intersection(*[set(v) for v in runs.values()]))
    jobs = sorted({(T[k]['pred_sql'] or '', T[k]['gold'], T[k]['db_id']) for T in runs.values() for k in keys})
    with ProcessPoolExecutor(8) as ex: OK = {x: r[1] for x, r in ex.map(TJ.judge, jobs, chunksize=8)}
    ok = lambda r, k: OK[(runs[r][k]['pred_sql'] or '', runs[r][k]['gold'], runs[r][k]['db_id'])]
    O = np.array([[ok(r, k) for k in keys] for r in OTHERS])
    for nm, a, b in pairs:
        if b not in runs: print(nm, '未完成'); continue
        line = f'{nm}:'
        for sc, K in (('全部', keys), ('首轮', [k for k in keys if k.endswith('|0')]), ('追问', [k for k in keys if not k.endswith('|0')])):
            line += f' {sc} {100*np.mean([ok(a, k) for k in K]):.2f}→{100*np.mean([ok(b, k) for k in K]):.2f}({sum(ok(b, k) and not ok(a, k) for k in K)}/{sum(ok(a, k) and not ok(b, k) for k in K)})'
        for r in (a, b):
            x = np.array([ok(r, k) for k in keys]); line += f' | {r} 错时同错 {100*np.mean([np.mean(~x & ~o) / max(np.mean(~x), 1e-9) for o in O]):.1f}%'
        print(line, flush=True)


if __name__ == '__main__':
    main()
