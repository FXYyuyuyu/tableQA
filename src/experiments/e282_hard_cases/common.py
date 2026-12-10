#!/usr/bin/env python3
"""e282 用户问题 2:train 与 dev 上"池无正解"(8 链全错,测试库口径)的轮有无共同点 —— 首轮 / 追问、gold 转移改动成分数、
提交与 gold 的成分差类别、gold 结构特征(集合运算 / 嵌套 / 分组 / 多表)分布;并给出"池有正解"轮作基率对照。"""
import json, os, sys
from collections import Counter, defaultdict
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
sys.path[:0] = [REPO, os.path.join(REPO, 'src'), os.path.join(REPO, 'src/experiments/e273_select_train'), os.path.join(REPO, 'src/experiments/e281_conventions'), os.path.join(REPO, 'src/experiments/e248_ops_check')]
sys.argv = sys.argv[:1] + ['dev']
import sel as S
from j5 import load
import opdiff as O
import sqlglot
from sqlglot import exp


def comps(a, b):
    L = O.diff(O.comp(a), O.comp(b)) or set()
    return {x.rstrip('+-~') for x in L} - {'SAME'}


def gfeat(g):
    try: a = sqlglot.parse_one(g.replace('"', "'"), read='sqlite')
    except Exception: return set()
    f = set()
    if a.find(exp.Intersect) or a.find(exp.Except) or a.find(exp.Union): f.add('集合运算')
    if len(list(a.find_all(exp.Select))) > 1: f.add('嵌套/多查询')
    if a.find(exp.Group): f.add('分组')
    if len({t.name.lower() for t in a.find_all(exp.Table)}) >= 3: f.add('≥3 表')
    if any(isinstance(e, exp.Star) or (isinstance(e, exp.Column) and isinstance(e.this, exp.Star)) for s in a.find_all(exp.Select) for e in s.expressions): f.add('SELECT *')
    return f


for sp in ('train', 'dev'):
    T = load(sp); idx = {(t['did'], t['tid']): t for t in T}
    G = {'无正解': Counter(), '有正解': Counter()}; n = Counter()
    for t in T:
        k = '无正解' if not any(c['ok'] for c in t['cands']) else '有正解'; n[k] += 1; C = G[k]
        C['首轮' if t['tid'] == 0 else '追问'] += 1
        if t['tid'] > 0:
            p = idx[(t['did'], t['tid'] - 1)]; m = len(comps(p['gold'], t['gold']))
            C[f'追问·gold 改动 {min(m, 3)}{"+" if m >= 3 else ""} 处'] += 1
        for f in gfeat(t['gold']): C[f'gold {f}'] += 1
        if k == '无正解':
            ch = S.select(t); d = comps(t['gold'], ch['sql'] or '')
            C['差:只差投影' if d <= {'S', 'A'} else ('差:单一成分 ' + next(iter(d)) if len(d) == 1 else '差:多处')] += 1
    print(f'== {sp}:无正解 {n["无正解"]} 轮 / 有正解 {n["有正解"]} 轮(各项为该组内百分比)')
    keys = sorted(set(G['无正解']) | set(G['有正解']))
    for k in keys:
        a, b = G['无正解'][k], G['有正解'][k]
        print(f'   {k:<22} 无正解 {100*a/n["无正解"]:5.1f}%   有正解 {100*b/n["有正解"]:5.1f}%')
