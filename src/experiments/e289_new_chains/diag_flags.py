#!/usr/bin/env python3
"""e289 核对项按划分拆分:旧初稿(未核对运行)在该轮开火的核对项 × 新运行改对 / 改错(train 自造测试库口径;dev 官方)。
只看旧初稿开火、且新旧 SQL 不同的轮(首轮无历史,变化即核对所致;追问另含历史差异)。"""
import json, os, sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
sys.path[:0] = [REPO, os.path.join(REPO, 'src'), os.path.join(REPO, 'src/experiments/e163_first_error'), os.path.join(REPO, 'src/experiments/e278_train_testsuite'),
                os.path.join(REPO, 'src/experiments/e292_exec_veto')]
from mtsql.common import bootstrap_paths; bootstrap_paths()
import j5 as V
L = lambda r: {(str(t['dialog_id']), t['turn_id']): t for t in map(json.loads, open(os.path.join(REPO, f'src/runs/{r}/traces.jsonl')))}


def main():
    import tsjudge as TJ
    from first_error import ts
    TJ.SUITE = os.path.join(REPO, 'src/experiments/e278_train_testsuite/suite_train')
    for sp, a, b in (('train', 'e284_base', 'e289_e055fp_check'), ('dev', 'e215d_e055fp_lessonfirst', 'e289d_e055fp_check')):
        A, B = L(a), L(b); ks = [k for k in A if k in B and (A[k]['pred_sql'] or '') != (B[k]['pred_sql'] or '')]
        with ProcessPoolExecutor(20) as ex: F = dict(ex.map(V.flags, [(A[k]['pred_sql'] or '', A[k]['question'], A[k]['db_id']) for k in ks], chunksize=8))
        jobs = sorted({(T[k]['pred_sql'] or '', T[k]['gold'], T[k]['db_id']) for T in (A, B) for k in ks})
        with ProcessPoolExecutor(20) as ex:
            OK = {x: r[1] for x, r in ex.map(TJ.judge, jobs, chunksize=8)} if sp == 'train' else dict(zip(jobs, map(bool, ex.map(ts, jobs, chunksize=8))))
        c = Counter()
        for k in ks:
            f = F[(A[k]['pred_sql'] or '', A[k]['question'], A[k]['db_id'])]
            if not f: continue
            oa, ob = OK[(A[k]['pred_sql'] or '', A[k]['gold'], A[k]['db_id'])], OK[(B[k]['pred_sql'] or '', B[k]['gold'], B[k]['db_id'])]
            pos = '首轮' if k[1] == 0 else '追问'
            for x in set(f) | {'任一'}: c[(pos, x, 'w')] += ob and not oa; c[(pos, x, 'l')] += oa and not ob; c[(pos, x, 'n')] += 1
        print(f'== {sp}(改变且旧初稿开火的轮;核对项 C 计数多行 / O 单数多行 / V 字面值不在列 / J 连接表未用)')
        for pos in ('首轮', '追问'):
            print('   ' + pos + ':' + ';'.join(f'{x} {c[(pos, x, "n")]} 轮 改对/改错 {c[(pos, x, "w")]}/{c[(pos, x, "l")]}' for x in ('C', 'O', 'V', 'J', '任一') if c[(pos, x, 'n')]))


if __name__ == '__main__':
    main()
