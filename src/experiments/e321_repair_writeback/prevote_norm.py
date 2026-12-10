#!/usr/bin/env python3
"""零 GPU:H1b + W13 放在投票前(逐候选)vs 现状(投票后只改胜出者)。复刻栈 sel.select(不剪枝、无路由),两臂同口径。
用法:prevote_norm.py <cache 名> <dev|train>"""
import copy, json, os, sys
from concurrent.futures import ProcessPoolExecutor
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
os.chdir(REPO)
sys.path[:0] = [REPO, 'src', 'src/experiments/e273_select_train', 'src/experiments/e158_calibration_hints', 'src/experiments/e305_im_em',
                'src/experiments/e316_paper_runs']
import sel as S
import p0_core as P
import numpy as np
from h1_rule import rewrite as h1b
import w_more as WM

name, sp = sys.argv[1], sys.argv[2]
T = json.load(open(f'src/experiments/e273_select_train/{name}.json'))


def norm(sql, q, db):
    s = h1b(sql, q, True) or sql
    try: s = WM.w13(s, db) or s
    except Exception: pass
    return s


J = S.jtrain if sp == 'train' else S.jdev
need = set()
for t in T:
    for c in t['cands']:
        c['n'] = norm(c['sql'], t['q'], t['db'])
        if c['n'] != c['sql']: need.add((c['n'], t['gold'], t['db']))
with ProcessPoolExecutor(8) as ex: OK = dict(zip(sorted(need), ex.map(J, sorted(need), chunksize=4)))
okn = lambda c, t: c['ok'] if c['n'] == c['sql'] else OK[(c['n'], t['gold'], t['db'])]

a, b = [], []; fire = merge = 0
for t in T:
    w = S.select(t, prune=False, use_route=False)                       # 现状:先投票,胜出者再改写
    a.append(okn(w, t))
    t2 = copy.deepcopy(t)
    for c in t2['cands']: c['ok'] = okn(c, t); c['sql'] = c['n']
    fire += any(c['n'] != c['sql'] for c in t['cands'])
    g1 = {S.exq(c['sql'], t['db'])['sig'] for c in t['cands'] if S.exq(c['sql'], t['db'])}
    g2 = {S.exq(c['sql'], t['db'])['sig'] for c in t2['cands'] if S.exq(c['sql'], t['db'])}
    merge += len(g2) < len(g1)
    b.append(bool(S.select(t2, prune=False, use_route=False)['ok']))
a, b = np.array(a, bool), np.array(b, bool)
ma, mb = P.metr(T, a), P.metr(T, b); w = P.wl(T, a, b)
print(f'{name}: 有候选被改写的轮 {fire} / {len(T)},簇数减少(合并)的轮 {merge}')
print(f'  投票后改写(现状) {P.fmt(ma)}')
print(f'  投票前改写       {P.fmt(mb)}')
print(f'  前 − 后 QM {mb["QM"]-ma["QM"]:+.2f} IM {mb["IM"]-ma["IM"]:+.2f};轮 赢/输 {w[0]}/{w[1]},段 {w[2]}/{w[3]}')
