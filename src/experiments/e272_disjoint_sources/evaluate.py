#!/usr/bin/env python3
"""e272 评估(train 镜像):现役 e247t5 池 vs 分组池 e272(槽 0/1/3/6/7 的检索来源按库分 5 组互不重叠)。"""
import itertools, json, os, sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, 'src/experiments/e273_select_train')
import sel as S
CH = S.CH['train']; NM = ['e055fp', 'plan2', 'edit', 'e170', 'e005', 'A7', 'chainrw', 'compedit']; REP = [0, 1, 3, 6, 7]
RUNS = {'现役 e247t5': None, '重跑对照(未分组)': ['e272noop_' + ('e272p_' + c if i in REP else c) for i, c in enumerate(CH)], '分组 e272': ['e272_' + ('e272p_' + c if i in REP else c) for i, c in enumerate(CH)]}
for nm, runs in RUNS.items():
    for r in runs or []: assert sum(1 for _ in open(f'src/runs/{r}/traces.jsonl')) == 1233, r
TAGS = {'现役 e247t5': None, '重跑对照(未分组)': 'e272noop', '分组 e272': 'e272'}
P = {nm: S.prepare('train', runs=runs, tag=TAGS[nm]) for nm, runs in RUNS.items()}


def im(T, ok):
    D = defaultdict(list)
    for t, o in zip(T, ok): D[t['did']].append(o)
    return 100 * sum(all(v) for v in D.values()) / len(D)


for nm, T in P.items():
    ok = np.array([[c['ok'] for c in t['cands']] for t in T]); f0 = np.array([t['tid'] == 0 for t in T])
    sig = [[(S.exq(c['sql'], t['db']) or {}).get('sig') for c in t['cands']] for t in T]
    co = lambda idx: np.mean([np.mean(~ok[:, a] & ~ok[:, b]) for a, b in itertools.combinations(idx, 2)])
    ag = lambda idx: np.mean([np.mean([s[a] is not None and s[a] == s[b] for s in sig]) for a, b in itertools.combinations(idx, 2)])
    ch = [S.select(t) for t in T]
    print(f'== {nm}')
    print('   单链(首轮/追问):' + ' '.join(f'{NM[i]} {100*ok[f0, i].mean():.1f}/{100*ok[~f0, i].mean():.1f}' for i in range(8)))
    print(f'   替换 5 链单链均值 {100*ok[:, REP].mean():.2f} | 5 检索链两两同错 {100*co(REP):.2f}% 一致 {100*ag(REP):.1f}% | 8 链两两同错 {100*co(range(8)):.2f}% 一致 {100*ag(range(8)):.1f}%')
    print(f'   pass@8 {100*ok.any(1).mean():.2f}(追问 {100*ok[~f0].any(1).mean():.2f})| 复刻部署栈 QM {100*np.mean([c["ok"] for c in ch]):.2f}(首轮 {100*np.mean([c["ok"] for c, f in zip(ch, f0) if f]):.2f} / 追问 {100*np.mean([c["ok"] for c, f in zip(ch, f0) if not f]):.2f})整段 {im(T, [c["ok"] for c in ch]):.2f}')
A = {nm: [S.select(t)['ok'] for t in T] for nm, T in P.items()}
for x_, y_ in (('现役 e247t5', '分组 e272'), ('重跑对照(未分组)', '分组 e272'), ('现役 e247t5', '重跑对照(未分组)')):
    a, b = A[x_], A[y_]; print(f'{y_} 对 {x_}:赢/输 {sum(y and not x for x, y in zip(a, b))}/{sum(x and not y for x, y in zip(a, b))}')
