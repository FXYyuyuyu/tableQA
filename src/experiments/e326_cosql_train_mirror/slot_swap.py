#!/usr/bin/env python3
"""e326 步骤 17:换槽筛选(投票层近似:替换链为独立运行，其余链为现役同步运行)。
用法:slot_swap.py <cosql|sparc> <槽> <运行名> [<槽> <运行名> ...];train 自造测试库口径;选择 = 复刻栈 + 环境变量里的簇内键。"""
import json, os, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'; os.chdir(REPO)
os.environ['UNCAST'] = '1'
sys.path[:0] = [REPO, 'src', 'src/experiments/e273_select_train', 'src/experiments/e278_train_testsuite', 'src/experiments/e286_em_select', 'src/experiments/e326_cosql_train_mirror']
import sel as S
import tsjudge as TJ
from repr_rule import metr
TJ.SUITE = os.path.join(REPO, 'src/experiments/e278_train_testsuite/suite_train')
K = ['e055fp_lesson', 'plan2', 'edit', 'e170fix', 'e005', 'a7ng', 'chainrw', 'compedit']
BASE = {'cosql': ([f'e326ts_e326t_{k}' for k in K], 'e326ts'), 'sparc': ([S.PRE['train'] + c for c in S.CH['train']], None)}
LAB = {'cosql': 'src/experiments/e326_cosql_train_mirror/ts_labels_e326.json', 'sparc': 'src/experiments/e278_train_testsuite/ts_labels_train.json'}


def labeled(ds, runs, tag):
    T = S.prepare('train', runs=runs, tag=tag); TS = json.load(open(LAB[ds]))
    miss = sorted({(c['sql'], t['gold'], t['db']) for t in T for c in t['cands'] if c['sql'] and '\x1f'.join((c['sql'], t['gold'], t['db'])) not in TS})
    if miss:
        with ProcessPoolExecutor(16) as ex: TS.update({'\x1f'.join(a): int(v[1]) for a, v in ex.map(TJ.judge, miss, chunksize=8)})
        json.dump(TS, open(LAB[ds], 'w'))
    for t in T:
        for c in t['cands']: c['ok'] = bool(c['sql']) and bool(TS.get('\x1f'.join((c['sql'], t['gold'], t['db'])), 0))
    return S.set_ctx(T) if S.UGROUND else T


if __name__ == '__main__':
    ds = sys.argv[1]; sw = dict(zip(map(int, sys.argv[2::2]), sys.argv[3::2]))
    runs0, tag0 = BASE[ds]; runs1 = [sw.get(i, r) for i, r in enumerate(runs0)]
    A = labeled(ds, runs0, tag0); B = labeled(ds, runs1, (tag0 or 'e247t5') + '_sw_' + '_'.join(f'{k}{v}' for k, v in sw.items()))
    a = [S.select(t, prune=False, use_route=False) for t in A]; b = [S.select(t, prune=False, use_route=False) for t in B]
    qa, ia, DA = metr(A, [c['ok'] for c in a]); qb, ib, DB = metr(B, [c['ok'] for c in b])
    w = sum(y['ok'] and not x['ok'] for x, y in zip(a, b)); l = sum(x['ok'] and not y['ok'] for x, y in zip(a, b))
    dw = sum(all(DB[d]) and not all(DA[d]) for d in DA); dl = sum(all(DA[d]) and not all(DB[d]) for d in DA)
    single = lambda T, k: 100 * sum(t['cands'][k]['ok'] for t in T) / len(T)
    print(f'{ds} train 换槽 {sw}:单链 {" ".join(f"槽{k} {single(A, k):.1f}→{single(B, k):.1f}" for k in sw)} | 池 {qa:.2f}/{ia:.2f} → {qb:.2f}/{ib:.2f}'
          f'(Δ {qb-qa:+.2f}/{ib-ia:+.2f})轮 {w}/{l} 段 {dw}/{dl}', flush=True)
