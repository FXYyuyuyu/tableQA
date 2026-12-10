#!/usr/bin/env python3
"""e289 单链对照(train 镜像,自造测试库口径):V1 e289_e055fp_check vs e284_base;V2 e289_compedit_check vs e147_compedit(独立运行)。"""
import json, os, sys
from concurrent.futures import ProcessPoolExecutor
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
sys.path[:0] = [REPO, os.path.join(REPO, 'src'), os.path.join(REPO, 'src/experiments/e278_train_testsuite')]
import tsjudge as TJ
TJ.SUITE = os.path.join(REPO, 'src/experiments/e278_train_testsuite/suite_train')
L = lambda r: {f"{t['dialog_id']}|{t['turn_id']}": t for t in map(json.loads, open(os.path.join(REPO, f'src/runs/{r}/traces.jsonl')))}


def main():
    for nm, a, b in (('V1 e055fp + 执行核对', 'e284_base', 'e289_e055fp_check'), ('V2 编辑词表 + 执行核对', 'e147_compedit', 'e289_compedit_check')):
        A, B = L(a), L(b); keys = sorted(set(A) & set(B))
        jobs = sorted({(T[k]['pred_sql'] or '', T[k]['gold'], T[k]['db_id']) for T in (A, B) for k in keys})
        with ProcessPoolExecutor(20) as ex: OK = {x: r[1] for x, r in ex.map(TJ.judge, jobs, chunksize=8)}
        ok = lambda T, k: OK[(T[k]['pred_sql'] or '', T[k]['gold'], T[k]['db_id'])]
        line = f'{nm}:'
        for sc, K in (('全部', keys), ('首轮', [k for k in keys if k.endswith('|0')]), ('追问', [k for k in keys if not k.endswith('|0')])):
            line += f' {sc} {100*sum(ok(A, k) for k in K)/len(K):.2f}→{100*sum(ok(B, k) for k in K)/len(K):.2f}({sum(ok(B, k) and not ok(A, k) for k in K)}/{sum(ok(A, k) and not ok(B, k) for k in K)})'
        line += f' | SQL 改变 {sum((A[k]["pred_sql"] or "") != (B[k]["pred_sql"] or "") for k in keys)} 轮'
        print(line, flush=True)


if __name__ == '__main__':
    main()
