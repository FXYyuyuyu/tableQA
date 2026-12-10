#!/usr/bin/env python3
"""e284 评估:目标轮(池全错)单链测试库口径修好率 —— 基线 / A(结构对口示例 + 反推程式)/ B(同示例不附程式);并报非目标轮变化(下游连带)。"""
import json, os, sys
from concurrent.futures import ProcessPoolExecutor
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
sys.path[:0] = [REPO, os.path.join(REPO, 'src'), os.path.join(REPO, 'src/experiments/e278_train_testsuite')]
import tsjudge as TJ
TJ.SUITE = os.path.join(REPO, 'src/experiments/e278_train_testsuite/suite_train')
E = os.path.join(REPO, 'src/experiments/e284_oracle_hard')
L = lambda r: {f"{t['dialog_id']}|{t['turn_id']}": t for t in map(json.loads, open(os.path.join(REPO, f'src/runs/{r}/traces.jsonl')))}


def main():
    R = {v: L(f'e284_{v}') for v in ('base', 'A', 'B')}
    tg = set(json.load(open(f'{E}/targets.json')))
    keys = sorted(R['base'])
    jobs = sorted({(R[v][k]['pred_sql'] or '', R[v][k]['gold'], R[v][k]['db_id']) for v in R for k in keys})
    with ProcessPoolExecutor(20) as ex: OK = {a: r[1] for a, r in ex.map(TJ.judge, jobs, chunksize=8)}
    ok = lambda v, k: OK[(R[v][k]['pred_sql'] or '', R[v][k]['gold'], R[v][k]['db_id'])]
    for scope, K in (('目标轮', [k for k in keys if k in tg]), ('非目标轮', [k for k in keys if k not in tg])):
        line = f'{scope}({len(K)}):'
        for v in ('base', 'A', 'B'): line += f' {v} {100*sum(ok(v, k) for k in K)/len(K):.2f}'
        for a, b in (('base', 'A'), ('base', 'B'), ('B', 'A')):
            line += f' | {a}→{b} 赢/输 {sum(ok(b, k) and not ok(a, k) for k in K)}/{sum(ok(a, k) and not ok(b, k) for k in K)}'
        print(line)


if __name__ == '__main__':
    main()
