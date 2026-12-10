#!/usr/bin/env python3
"""e289 候选链替换评估(train 镜像,自造测试库口径;投票层近似 —— 替换链为独立运行,历史未经共识纠偏):
现役 train 池(e247t5)vs 槽 SLOT 换成 RUN vs 槽 SLOT 置空。报 单链准确率、与其余链两两一致 / 同错、pass@8、复刻部署栈 QM / 整段 + 对现役赢输。
用法:eval_slot.py <槽号> <运行名>[,<运行名>...]"""
import itertools, json, os, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
sys.path[:0] = [REPO, os.path.join(REPO, 'src'), os.path.join(REPO, 'src/experiments/e273_select_train'), os.path.join(REPO, 'src/experiments/e278_train_testsuite')]
import sel as S
import tsjudge as TJ
TJ.SUITE = os.path.join(REPO, 'src/experiments/e278_train_testsuite/suite_train')


def label(T):
    jobs = sorted({(c['sql'], t['gold'], t['db']) for t in T for c in t['cands'] if c['sql']})
    with ProcessPoolExecutor(20) as ex: R = {a: r[1] for a, r in ex.map(TJ.judge, jobs, chunksize=8)}
    for t in T:
        for c in t['cands']: c['ok'] = bool(c['sql']) and R[(c['sql'], t['gold'], t['db'])]
    return T


def stats(nm, T, base=None, slot=None):
    ok = np.array([[c['ok'] for c in t['cands']] for t in T])
    ch = [S.select(t) for t in T]; q = [c['ok'] for c in ch]
    D = defaultdict(list)
    for t, o in zip(T, q): D[t['did']].append(o)
    line = f'{nm:<34} QM {100*np.mean(q):.2f} 整段 {100*sum(all(v) for v in D.values())/len(D):.2f} pass@k {100*ok.any(1).mean():.2f}'
    if slot is not None:
        sig = [[(S.exq(c['sql'], t['db']) or {}).get('sig') for c in t['cands']] for t in T]
        others = [j for j in range(len(T[0]['cands'])) if j != slot]
        agr = np.mean([np.mean([s[slot] is not None and s[slot] == s[j] for s in sig]) for j in others])
        coe = np.mean([np.mean(~ok[:, slot] & ~ok[:, j]) / max(np.mean(~ok[:, slot]), 1e-9) for j in others])
        line += f' | 该槽单链 {100*ok[:, slot].mean():.2f} 与其余链一致 {100*agr:.1f}% 错时同错 {100*coe:.1f}%'
    if base is not None:
        line += f' | 对现役 赢/输 {sum(y and not x for x, y in zip(base, q))}/{sum(x and not y for x, y in zip(base, q))}'
    print(line, flush=True); return q


def main():
    slot = int(sys.argv[1]); runs = sys.argv[2].split(',')
    CH = list(S.CH['train']); base_runs = ['e247t5_' + c for c in CH]
    B = label(S.prepare('train')); qb = stats('现役 e247t5', B, slot=slot)
    for r in runs:
        rr = list(base_runs); rr[slot] = r
        T = label(S.prepare('train', runs=rr, tag=f'slot{slot}_{r}')); stats(f'槽{slot} ← {r}', T, base=qb, slot=slot)
    T = json.loads(json.dumps(B))
    for t in T: t['cands'] = [c for c in t['cands'] if c['slot'] != slot]
    stats(f'槽{slot} 置空(7 链)', T, base=qb)
    if os.environ.get('ALSO_DROP7'):                     # e289:替换槽 slot 的同时去掉槽 7(编辑词表)
        for r in runs:
            rr = list(base_runs); rr[slot] = r
            T = label(S.prepare('train', runs=rr, tag=f'slot{slot}_{r}'))
            for t in T: t['cands'] = [c for c in t['cands'] if c['slot'] != 7]
            stats(f'槽{slot} ← {r} 且去槽 7', T, base=qb)


if __name__ == '__main__':
    main()
