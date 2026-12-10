#!/usr/bin/env python3
"""e289 dev 反转诊断(官方测试库口径):逐链比较 e241(8 链同步)与 e289s(7 链同步)单链;槽 0 另比独立运行 e215d vs e289d(核对的单链效应)。"""
import json, os, sys
from concurrent.futures import ProcessPoolExecutor
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
sys.path[:0] = [REPO, os.path.join(REPO, 'src'), os.path.join(REPO, 'src/experiments/e163_first_error')]
from mtsql.common import bootstrap_paths; bootstrap_paths()
from first_error import ts
L = lambda r: {(str(t['dialog_id']), t['turn_id']): t for t in map(json.loads, open(os.path.join(REPO, f'src/runs/{r}/traces.jsonl')))}
PAIRS = [('槽0 独立 e215d→e289d(核对)', 'e215d_e055fp_lessonfirst', 'e289vd_e055fp_check'),
         ('槽0 同步', 'e241_e215d_e055fp_lessonfirst', 'e289v_e289vd_e055fp_check')] + \
        [(f'槽{i} 同步', f'e241_{r}', f'e289v_{r}') for i, r in enumerate(['', 'e139_plan2', 'e139_edit', 'e224d_e170_fix', 'e139_e005', 'e179d_opfirst_a7', 'e142_chainrw_bankv2'][1:], 1)]


def main():
    for nm, a, b in PAIRS:
        A, B = L(a), L(b); ks = sorted(set(A) & set(B))
        jobs = sorted({(T[k]['pred_sql'] or '', T[k]['gold'], T[k]['db_id']) for T in (A, B) for k in ks})
        with ProcessPoolExecutor(16) as ex: OK = dict(zip(jobs, ex.map(ts, jobs, chunksize=8)))
        ok = lambda T, k: bool(OK[(T[k]['pred_sql'] or '', T[k]['gold'], T[k]['db_id'])])
        line = f'{nm:<28}'
        for sc, K in (('全部', ks), ('首轮', [k for k in ks if k[1] == 0]), ('追问', [k for k in ks if k[1] > 0])):
            line += f' {sc} {100*sum(ok(A,k) for k in K)/len(K):.2f}→{100*sum(ok(B,k) for k in K)/len(K):.2f}({sum(ok(B,k) and not ok(A,k) for k in K)}/{sum(ok(A,k) and not ok(B,k) for k in K)})'
        print(line, flush=True)


if __name__ == '__main__':
    main()
