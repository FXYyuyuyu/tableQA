#!/usr/bin/env python3
"""e326 步骤 15(合理性门):单槽替换 oracle 上限。新链在目标轮输出 gold(TS 对)、其余轮保持原候选;重投票(复刻栈 + U/NOJ2/IXPREF)。
目标:全部轮 / 池无对的轮 / 首轮 / 追问 / 正解簇差 1 票内。报每槽 ΔIM 与最好槽。"""
import os, sys
from collections import defaultdict
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'; os.chdir(REPO)
sys.path[:0] = [REPO, 'src', 'src/experiments/e273_select_train', 'src/experiments/e286_em_select', 'src/experiments/e326_cosql_train_mirror']
import sel as S
from repr_gap import CACHES
from repr_rule import metr


def votes_gap(t):
    g = defaultdict(list)
    for c in t['cands']:
        e = S.exq(c['sql'], t['db'])
        if e: g[e['sig']].append(c)
    top = max((len(v) for v in g.values()), default=0); ok = max((len(v) for v in g.values() if any(c['ok'] for c in v)), default=-9)
    return top - ok


if __name__ == '__main__':
    for nm, f in CACHES.items():
        T = S.set_ctx(f()); b = [S.select(t, prune=False, use_route=False) for t in T]; bq, bi, _ = metr(T, [c['ok'] for c in b])
        TG = {'全部': lambda t, c: not c['ok'], '池无对': lambda t, c: not any(x['ok'] for x in t['cands']), '首轮': lambda t, c: t['tid'] == 0 and not c['ok'],
              '追问': lambda t, c: t['tid'] > 0 and not c['ok'], '差≤1票': lambda t, c: not c['ok'] and 0 <= votes_gap(t) <= 1}
        line = f'{nm:12s} 基线 {bq:.2f}/{bi:.2f}'
        for tn, tf in TG.items():
            res = []
            for k in range(8):
                T2 = []
                for t, c in zip(T, b):
                    if tf(t, c): T2.append(dict(t, cands=[dict(x, sql=t['gold'], ok=True) if x['slot'] == k else x for x in t['cands']]))
                    else: T2.append(t)
                v = [S.select(t, prune=False, use_route=False) for t in T2]; q, i, _ = metr(T2, [x['ok'] for x in v]); res.append(i - bi)
            line += f' | {tn}({sum(tf(t, c) for t, c in zip(T, b))}轮) 最好 +{max(res):.2f} 均 +{sum(res)/8:.2f}'
        print(line, flush=True)
