#!/usr/bin/env python3
"""e326 步骤 2:簇内代表"少连表优先"变体，四缓存的开火 / 轮赢输 / 段赢输 / ΔQM ΔIM(复刻栈，不剪枝无路由)。"""
import os, re, sys
from collections import defaultdict
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'; os.chdir(REPO)
sys.path[:0] = [REPO, 'src', 'src/experiments/e273_select_train', 'src/experiments/e286_em_select', 'src/experiments/e326_cosql_train_mirror']
import sel as S
from repr_gap import CACHES

nj = lambda s: (' ' + re.sub(r'\s+', ' ', (s or '').lower()) + ' ').count(' join ')
nl = lambda s: (s or '').lower().count('select')
fm = lambda c: float(S.SIGN @ S.form(c['sql']))
V = {'现役': lambda cs, db: max(cs, key=lambda c: (fm(c), -c['slot'])),
     'A 少连表': lambda cs, db: max(cs, key=lambda c: (-nj(c['sql']), fm(c), -c['slot'])),
     'B 少连表且换成嵌套': lambda cs, db: (lambda r: max([c for c in cs if nj(c['sql']) < nj(r['sql']) and nl(c['sql']) > nl(r['sql'])] or [r],
                                                       key=lambda c: (-nj(c['sql']), fm(c), -c['slot'])))(max(cs, key=lambda c: (fm(c), -c['slot']))),
     'C 去掉 ≥2 连接先验': lambda cs, db: max(cs, key=lambda c: (float(S.SIGN[:2] @ S.form(c['sql'])[:2] + S.SIGN[3:] @ S.form(c['sql'])[3:]), -c['slot']))}


def metr(T, ok):
    D = defaultdict(list)
    for t, o in zip(T, ok): D[t['did']].append(o)
    return 100 * sum(ok) / len(T), 100 * sum(all(v) for v in D.values()) / len(D), D


if __name__ == '__main__':
    for nm, f in CACHES.items():
        T = f(); base = [S.select(t, prune=False, use_route=False, rep_mode=V['现役']) for t in T]
        bq, bi, BD = metr(T, [c['ok'] for c in base]); line = f'{nm:12s} 基线 {bq:.2f}/{bi:.2f}'
        for vn, fn in V.items():
            if vn == '现役': continue
            ch = [S.select(t, prune=False, use_route=False, rep_mode=fn) for t in T]
            q, i, VD = metr(T, [c['ok'] for c in ch])
            fire = sum(a['sql'] != b['sql'] for a, b in zip(base, ch)); w = sum(b['ok'] and not a['ok'] for a, b in zip(base, ch)); l = sum(a['ok'] and not b['ok'] for a, b in zip(base, ch))
            dw = sum(all(VD[d]) and not all(BD[d]) for d in BD); dl = sum(all(BD[d]) and not all(VD[d]) for d in BD)
            line += f' | {vn}: 开火 {fire} 轮 {w}/{l} 段 {dw}/{dl} Δ {q-bq:+.2f}/{i-bi:+.2f}'
        print(line, flush=True)
