#!/usr/bin/env python3
"""e326 步骤 3:簇内代表先验逐项扫描(现役 SIGN=[嵌套-1, DISTINCT+1, ≥2连接+1, GROUP-1, 聚合-1, 别名+1])。
每项 删 / 翻转;另试新特征(加在先验最前或最后)。以 CoSQL train + SParC train 合并的轮赢输选，dev 两库只看不选。"""
import os, re, sys
import numpy as np
from collections import defaultdict
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'; os.chdir(REPO)
sys.path[:0] = [REPO, 'src', 'src/experiments/e273_select_train', 'src/experiments/e286_em_select', 'src/experiments/e326_cosql_train_mirror']
import sel as S
from repr_gap import CACHES
from repr_rule import metr

FN = ['嵌套', 'DISTINCT', '≥2连接', 'GROUP', '聚合', '别名']
L = lambda s: ' ' + re.sub(r'\s+', ' ', (s or '').lower()) + ' '
NEW = {'连接数': lambda s: L(s).count(' join '), 'IN子查询': lambda s: int(bool(re.search(r'\bin \( ?select', L(s)))), 'LIKE': lambda s: int(' like ' in L(s)),
       'ORDER+LIMIT': lambda s: int(' order by ' in L(s) and ' limit ' in L(s)), 'MAX/MIN': lambda s: int(bool(re.search(r'\b(max|min) ?\(', L(s)))),
       'COUNT(*)': lambda s: int('count(*)' in L(s).replace(' ', '')), '字面值数': lambda s: len(re.findall(r"'[^']*'|\"[^\"]*\"|\b\d+(?:\.\d+)?\b", s or '')),
       'WHERE条件数': lambda s: (lambda m: (len(re.findall(r'\band\b|\bor\b', m.group(1))) + 1) if m else 0)(re.search(r'\bwhere\b(.*?)(?:\bgroup by\b|\border by\b|\blimit\b|$)', L(s))),
       'NOT IN/EXCEPT': lambda s: int(bool(re.search(r'\bnot in\b|\bexcept\b', L(s)))), '投影列数': lambda s: len(re.split(r',(?![^(]*\))', re.split(r'\bfrom\b', L(s))[0]))}


def mk(sign, extra=None, pos='last'):
    def rep(cs, db):
        def k(c):
            base = float(sign @ S.form(c['sql']))
            if extra is None: return (base, -c['slot'])
            e = extra[1] * extra[0](c['sql'])
            return (e, base, -c['slot']) if pos == 'first' else (base, e, -c['slot'])
        return max(cs, key=k)
    return rep


VAR = {}
for i, n in enumerate(FN):
    s = S.SIGN.copy(); s[i] = 0; VAR[f'删 {n}'] = mk(s)
    s = S.SIGN.copy(); s[i] = -s[i]; VAR[f'翻 {n}'] = mk(s)
for n, f in NEW.items():
    for sg in (1, -1):
        for pos in ('first', 'last'): VAR[f'{n}{"+" if sg > 0 else "-"}@{pos}'] = mk(S.SIGN, (f, sg), pos)

if __name__ == '__main__':
    TT = {nm: f() for nm, f in CACHES.items()}
    BASE = {nm: [S.select(t, prune=False, use_route=False) for t in T] for nm, T in TT.items()}
    rows = []
    for vn, fn in VAR.items():
        r = {}
        for nm, T in TT.items():
            ch = [S.select(t, prune=False, use_route=False, rep_mode=fn) for t in T]; b = BASE[nm]
            _, _, BD = metr(T, [c['ok'] for c in b]); _, _, VD = metr(T, [c['ok'] for c in ch])
            r[nm] = (sum(y['ok'] and not x['ok'] for x, y in zip(b, ch)), sum(x['ok'] and not y['ok'] for x, y in zip(b, ch)),
                     sum(all(VD[d]) and not all(BD[d]) for d in BD), sum(all(BD[d]) and not all(VD[d]) for d in BD))
        net = sum(r[n][0] - r[n][1] for n in ('CoSQL train', 'SParC train'))
        rows.append((net, vn, r))
    for net, vn, r in sorted(rows, key=lambda x: -x[0]):
        print(f'{vn:22s} train 净 {net:+3d} | ' + ' | '.join(f'{n} 轮 {a}/{b} 段 {c}/{d}' for n, (a, b, c, d) in r.items()), flush=True)
