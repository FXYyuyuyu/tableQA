#!/usr/bin/env python3
"""e285 评估:同库示例上界(dialog / strict)vs 基线 e284_base —— 难轮(e284 targets)/ 非难轮 / 全部轮,自造测试库口径。"""
import json, os, sys
from concurrent.futures import ProcessPoolExecutor
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
sys.path[:0] = [REPO, os.path.join(REPO, 'src'), os.path.join(REPO, 'src/experiments/e278_train_testsuite')]
import tsjudge as TJ
TJ.SUITE = os.path.join(REPO, 'src/experiments/e278_train_testsuite/suite_train')
L = lambda r: {f"{t['dialog_id']}|{t['turn_id']}": t for t in map(json.loads, open(os.path.join(REPO, f'src/runs/{r}/traces.jsonl')))}


def main():
    R = {'base': L('e284_base'), 'dialog': L('e285_dialog'), 'strict': L('e285_strict')}
    tg = set(json.load(open(os.path.join(REPO, 'src/experiments/e284_oracle_hard/targets.json'))))
    keys = sorted(R['base'])
    jobs = sorted({(R[v][k]['pred_sql'] or '', R[v][k]['gold'], R[v][k]['db_id']) for v in R for k in keys})
    with ProcessPoolExecutor(20) as ex: OK = {a: r[1] for a, r in ex.map(TJ.judge, jobs, chunksize=8)}
    ok = lambda v, k: OK[(R[v][k]['pred_sql'] or '', R[v][k]['gold'], R[v][k]['db_id'])]
    for scope, K in (('难轮', [k for k in keys if k in tg]), ('非难轮', [k for k in keys if k not in tg]), ('全部轮', keys),
                     ('首轮', [k for k in keys if k.endswith('|0')]), ('追问', [k for k in keys if not k.endswith('|0')])):
        line = f'{scope}({len(K)}):' + ' '.join(f'{v} {100*sum(ok(v, k) for k in K)/len(K):.2f}' for v in R)
        for v in ('dialog', 'strict'): line += f' | base→{v} 赢/输 {sum(ok(v, k) and not ok("base", k) for k in K)}/{sum(ok("base", k) and not ok(v, k) for k in K)}'
        print(line)


if __name__ == '__main__':
    main()
