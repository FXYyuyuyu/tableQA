#!/usr/bin/env python3
"""e311 首轮经验在现役系统里的边际作用(零 GPU)。
单链:有经验 vs 无经验(dev e215d vs e139_e055fp;train e216 vs e147_e055fp),首轮 / 追问 / 整段,TS 口径(train 自造测试库,dev 官方)。
池级(复刻栈,不剪枝,投票层近似):槽 0 分别放有经验 / 无经验的独立运行,其余 7 槽为现役同步运行;报 QM / 首轮 / 整段 与 赢 / 输。"""
import json, os, sys
import numpy as np
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
sys.path[:0] = [REPO, os.path.join(REPO, 'src'), os.path.join(REPO, 'src/experiments/e273_select_train'), os.path.join(REPO, 'src/experiments/e289_new_chains'),
                os.path.join(REPO, 'src/experiments/e163_first_error'), os.path.join(REPO, 'src/experiments/e278_train_testsuite')]
L = lambda r: {(str(t['dialog_id']), t['turn_id']): t for t in map(json.loads, open(os.path.join(REPO, f'src/runs/{r}/traces.jsonl')))}


def judge(sp):
    if sp == 'train':
        import tsjudge as TJ
        TJ.SUITE = os.path.join(REPO, 'src/experiments/e278_train_testsuite/suite_train')
        return lambda a: TJ.judge(a)[1][1]
    from first_error import ts
    return lambda a: bool(ts(a))


def _j(a):
    sp, x = a
    return a, judge(sp)(x)


def single(sp, a, b):
    A, B = L(a), L(b); ks = sorted(set(A) & set(B), key=lambda k: (int(k[0]), k[1]))
    jobs = sorted({(sp, (T[k]['pred_sql'] or '', T[k]['gold'], T[k]['db_id'])) for T in (A, B) for k in ks})
    with ProcessPoolExecutor(8) as ex: OK = {x[1]: r for x, r in ex.map(_j, jobs, chunksize=8)}
    ok = lambda T, k: OK[(T[k]['pred_sql'] or '', T[k]['gold'], T[k]['db_id'])]
    D = defaultdict(list)
    for k in ks: D[k[0]].append(k)
    line = f'{sp} 单链 {a} → {b}:'
    for nm, K in (('全部', ks), ('首轮', [k for k in ks if k[1] == 0]), ('追问', [k for k in ks if k[1] > 0])):
        line += f' {nm} {100*np.mean([ok(A, k) for k in K]):.2f}→{100*np.mean([ok(B, k) for k in K]):.2f}({sum(ok(B, k) and not ok(A, k) for k in K)}/{sum(ok(A, k) and not ok(B, k) for k in K)})'
    im = lambda T: 100 * np.mean([all(ok(T, k) for k in v) for v in D.values()])
    print(line + f' 整段 {im(A):.2f}→{im(B):.2f}', flush=True)


def pool(sp, slot0_with, slot0_without):
    import sel as S
    import eval_slot as ES
    base = [('e247t5_' if sp == 'train' else 'e241_') + c for c in S.CH[sp]]
    out = {}
    for nm, r0 in (('有经验', slot0_with), ('无经验', slot0_without)):
        runs = [r0] + base[1:]
        if sp == 'train': T = ES.label(S.prepare('train', runs=runs, tag=f'e311_{r0}'))
        else: T = S.prepare('dev', 'src/runs/e140_route_det/traces.jsonl', runs=runs, tag=f'e311_{r0}')
        q = [S.select(t, prune=False)['ok'] for t in T]
        D = defaultdict(list)
        for i, t in enumerate(T): D[t['did']].append(i)
        f = [q[i] for i, t in enumerate(T) if t['tid'] == 0]
        out[nm] = q
        print(f'{sp} 池(槽 0 {nm} {r0}):QM {100*np.mean(q):.2f} 首轮 {100*np.mean(f):.2f} 整段 {100*np.mean([all(q[i] for i in v) for v in D.values()]):.2f}', flush=True)
    a, b = out['无经验'], out['有经验']
    print(f'   有经验 对 无经验:赢/输 {sum(y and not x for x, y in zip(a, b))}/{sum(x and not y for x, y in zip(a, b))}', flush=True)


def main():
    single('dev', 'e139_e055fp', 'e215d_e055fp_lessonfirst')
    single('train', 'e147_e055fp', 'e216_e055fp_firstA')
    pool('dev', 'e215d_e055fp_lessonfirst', 'e139_e055fp')
    pool('train', 'e216_e055fp_firstA', 'e147_e055fp')


if __name__ == '__main__':
    main()
