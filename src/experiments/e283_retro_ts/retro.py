#!/usr/bin/env python3
"""e283 用户问题 3 之一:以前 "train 正 / dev 负" 的实验,train 改用自造测试库口径重判 —— 方向能否与 dev 对上。
单链(原始 pred_sql,不加修复)比 本身 vs 对照;池级(e253t5 vs e247t5)用 e273 复刻部署栈。"""
import json, os, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
sys.path[:0] = [REPO, os.path.join(REPO, 'src'), os.path.join(REPO, 'src/experiments/e278_train_testsuite'), os.path.join(REPO, 'src/experiments/e273_select_train'),
                os.path.join(REPO, 'src/experiments/e193_baserate'), os.path.join(REPO, 'src/experiments/e149_oracle_anatomy')]
import tsjudge as TJ
import sel as S
TJ.SUITE = os.path.join(REPO, 'src/experiments/e278_train_testsuite/suite_train')
L = lambda r: {(str(t['dialog_id']), t['turn_id']): t for t in map(json.loads, open(os.path.join(REPO, f'src/runs/{r}/traces.jsonl')))}
PAIRS = [  # (名称, 对照运行, 变体运行, 范围, dev 记录)
    ('e246 追问示例附程式(e055fp)', 'e216_e055fp_firstA', 'e246_prog', 'follow', 'dev 追问 63.89→61.59(24/42)'),
    ('e260 首轮示例附程式 e055fp', 'e260t_base_e055fp', 'e260t_prog_e055fp', 'first', 'dev 77.73→76.07(12/19)'),
    ('e260 首轮示例附程式 e170', 'e260t_base_e170', 'e260t_prog_e170', 'first', 'dev 76.07→75.36(14/17)'),
    ('e264 首轮骨架检索 e055fp', 'e260t_base_e055fp', 'e264t_skel_e055fp', 'first', 'dev 77.73→77.01(9/12)'),
    ('e264 首轮骨架检索 e170', 'e260t_base_e170', 'e264t_skel_e170', 'first', 'dev 76.07→75.83(7/8)'),
    ('e266 首轮角色同构 e055fp', 'e260t_base_e055fp', 'e266t_role_e055fp', 'first', 'dev 77.73→75.59(9/18)'),
    ('e266 首轮角色同构 e170', 'e260t_base_e170', 'e266t_role_e170', 'first', 'dev 76.07→77.25(13/8)'),
]


def jtr(a):
    import nodistinct as N
    from transform_probe import canon
    s, g, db = a; p = N.job((s or '', db))[1]; q = N.job((g, db))[1]
    return a, p is not None and q is not None and canon(p) == canon(q)


def main():
    jobs = set(); data = {}
    for nm, a, b, sc, _ in PAIRS:
        A, B = L(a), L(b); keys = [k for k in B if k in A and ((k[1] == 0) if sc == 'first' else (k[1] > 0))]
        data[nm] = (A, B, keys)
        for k in keys:
            for T in (A, B): jobs.add((T[k]['pred_sql'] or '', T[k]['gold'], T[k]['db_id']))
    jobs = sorted(jobs)
    with ProcessPoolExecutor(20) as ex:
        TS = {a: v[1] for a, v in ex.map(TJ.judge, jobs, chunksize=8)}
        EX = dict(ex.map(jtr, jobs, chunksize=8))
    print(f'{"实验":<26} {"范围":<4} {"原库口径 对照→变体(赢/输)":<30} {"测试库口径 对照→变体(赢/输)":<30} dev 记录')
    for nm, a, b, sc, dv in PAIRS:
        A, B, keys = data[nm]
        line = f'{nm:<26} {sc:<6}'
        for M in (EX, TS):
            oa = [M[(A[k]['pred_sql'] or '', A[k]['gold'], A[k]['db_id'])] for k in keys]; ob = [M[(B[k]['pred_sql'] or '', B[k]['gold'], B[k]['db_id'])] for k in keys]
            line += f' {100*sum(oa)/len(keys):.2f}→{100*sum(ob)/len(keys):.2f}({sum(y and not x for x, y in zip(oa, ob))}/{sum(x and not y for x, y in zip(oa, ob))})'.ljust(30)
        print(line, dv, flush=True)
    # 池级 e253t5 vs e247t5(复刻部署栈)
    CH = S.CH['train']
    R253 = ['e253t5_' + c for c in ['e253t_e055fp', 'e147_plan2', 'e147_edit', 'e253t_e170', 'e253t_e005', 'e179_opfirst_a7', 'e147_chainrw_v2', 'e253t_compedit']]
    TA = S.prepare('train'); TB = S.prepare('train', runs=R253, tag='e253t5')
    pj = sorted({(c['sql'], t['gold'], t['db']) for T in (TA, TB) for t in T for c in t['cands'] if c['sql']})
    with ProcessPoolExecutor(20) as ex: PTS = {a: v[1] for a, v in ex.map(TJ.judge, pj, chunksize=8)}
    def score(T, ts):
        ch = [S.select(t) for t in T]
        ok = [(PTS[(c['sql'], t['gold'], t['db'])] if c['sql'] else False) if ts else c['ok'] for t, c in zip(T, ch)]
        D = defaultdict(list)
        for t, o in zip(T, ok): D[t['did']].append(o)
        return ok, 100 * sum(ok) / len(T), 100 * sum(all(v) for v in D.values()) / len(D)
    for ts in (False, True):
        a, qa, ia = score(TA, ts); b, qb, ib = score(TB, ts)
        print(f'e253 形状统一加 4 链(池级){"测试库" if ts else "原库"}口径:QM {qa:.2f}→{qb:.2f}(赢/输 {sum(y and not x for x, y in zip(a, b))}/{sum(x and not y for x, y in zip(a, b))}) 整段 {ia:.2f}→{ib:.2f} | dev 记录 −1.83 / 整段 −2.40')


if __name__ == '__main__':
    main()
