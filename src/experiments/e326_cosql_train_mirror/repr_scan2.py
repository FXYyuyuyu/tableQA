#!/usr/bin/env python3
"""e326 步骤 13:在 U+NOJ2(UGROUND=1 NOJ2=1)之上再扫簇内代表的新特征(放在 U 之后、写法先验之前),四缓存。"""
import os, re, sys
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'; os.chdir(REPO)
assert os.environ.get('UGROUND') == '1' and os.environ.get('NOJ2') == '1'
sys.path[:0] = [REPO, 'src', 'src/experiments/e273_select_train', 'src/experiments/e286_em_select', 'src/experiments/e326_cosql_train_mirror']
import sel as S
import ground_core as GC
from repr_gap import CACHES
from repr_rule import metr
L = lambda s: ' ' + re.sub(r'\s+', ' ', (s or '').lower()) + ' '
NEW = {'BETWEEN': lambda s: int(' between ' in L(s)), 'EXCEPT': lambda s: int(' except ' in L(s)), 'INTERSECT': lambda s: int(' intersect ' in L(s)),
       'NOT IN': lambda s: int(' not in ' in L(s)), 'LEFT JOIN': lambda s: int(' left join ' in L(s)), 'EXISTS': lambda s: int(' exists ' in L(s)),
       'OR': lambda s: L(s).count(' or '), 'FROM 子查询': lambda s: int(bool(re.search(r'\bfrom \( ?select', L(s)))),
       '=MAX/MIN 子查询': lambda s: int(bool(re.search(r'= \( ?select (max|min) ?\(', L(s)))), 'ORDER+LIMIT': lambda s: int(' order by ' in L(s) and ' limit ' in L(s)),
       'SUM': lambda s: int(bool(re.search(r'\bsum ?\(', L(s)))), 'COUNT(DISTINCT': lambda s: int(bool(re.search(r'count ?\( ?distinct', L(s)))),
       '字面值数': lambda s: len(GC.lits(s)), 'ORDER BY': lambda s: int(' order by ' in L(s)), '长度': lambda s: len(L(s)) // 40}


def mk(f, sg):
    def rep(cs, db, ctx):
        return max(cs, key=lambda c: (-GC.UG(c['sql'], ctx)[0], sg * f(c['sql']), float(S.SIGN @ S.form(c['sql'])), -c['slot']))
    return rep


if __name__ == '__main__':
    TT = {nm: S.set_ctx(f()) for nm, f in CACHES.items()}
    BASE = {nm: [S.select(t, prune=False, use_route=False) for t in T] for nm, T in TT.items()}
    rows = []
    for n, f in NEW.items():
        for sg in (1, -1):
            fn = mk(f, sg); r = {}
            for nm, T in TT.items():
                ch = [S.select(t, prune=False, use_route=False, rep_mode=lambda cs, db, ctx=t['ctx']: fn(cs, db, ctx)) for t in T]; b = BASE[nm]
                _, _, BD = metr(T, [c['ok'] for c in b]); _, _, VD = metr(T, [c['ok'] for c in ch])
                r[nm] = (sum(y['ok'] and not x['ok'] for x, y in zip(b, ch)), sum(x['ok'] and not y['ok'] for x, y in zip(b, ch)),
                         sum(all(VD[d]) and not all(BD[d]) for d in BD), sum(all(BD[d]) and not all(VD[d]) for d in BD))
            rows.append((sum(r[k][0] - r[k][1] for k in ('CoSQL train', 'SParC train')), f'{n}{"+" if sg > 0 else "-"}', r))
    for net, vn, r in sorted(rows, key=lambda x: -x[0]):
        print(f'{vn:18s} train 净 {net:+3d} | ' + ' | '.join(f'{k} 轮 {a}/{b} 段 {c}/{d}' for k, (a, b, c, d) in r.items()), flush=True)
