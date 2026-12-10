#!/usr/bin/env python3
"""e325 步骤 8:指代词追问(these/those/their/it…)错轮细分，上一轮投票对的才算(排除级联)。
集合：胜者丢掉上一轮 gold 的 WHERE/HAVING 条件(丢集合)/ 带了 gold 没有的上一轮条件 / 其他集合差;投影：漏带旧列 / 多带旧列 / 其他;并对照 SParC。"""
import json, os, sys, re
from collections import Counter
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'; os.chdir(REPO)
sys.path[:0] = [REPO, 'src', 'src/experiments/e273_select_train']; sys.path.insert(0, 'src/experiments/e324_result_ref')
import sel as S
from clause_diag import parts
REF = re.compile(r"\b(these|those|them|they|their|it|its|that one|this one|the same|above|previous|this list|that list)\b", re.I)
for name, ds in (('cache_dev_e313b', 'SParC'), ('cache_dev_e316cfz', 'CoSQL')):
    T = json.load(open(f'src/experiments/e273_select_train/{name}.json'))
    W = [S.select(t, prune=False, use_route=False) for t in T]; q = [bool(w['ok']) for w in W]
    key = {(t['did'], t['tid']): i for i, t in enumerate(T)}; c = Counter()
    for i, t in enumerate(T):
        if t['tid'] == 0 or not REF.search(t['q']): continue
        pi = key[(t['did'], t['tid'] - 1)]; c['指代追问'] += 1; c['其中错'] += not q[i]
        if q[i]: continue
        if not q[pi]: c['错·上一轮也错'] += 1; continue
        g, p, gp = parts(t['gold']), parts(W[i]['sql']), parts(T[pi]['gold'])
        if not all((g, p, gp)) or any('compound' in x for x in (g, p, gp)): c['错·复合/解析'] += 1; continue
        cond = lambda x: x['where'] | ({x['hav']} if x['hav'] else set())
        lost = (cond(g) & cond(gp)) - cond(p); extra = (cond(p) & cond(gp)) - cond(g)
        keep = (g['sel'] & gp['sel']) - p['sel']; more = (p['sel'] & gp['sel']) - g['sel']
        k = []
        if lost: k.append('丢上一轮条件')
        if extra: k.append('多带上一轮条件')
        if keep: k.append('漏带旧列')
        if more: k.append('多带旧列')
        c['错·' + ('+'.join(k) or '其他(新内容不同)')] += 1
    print(ds, ' '.join(f'{k} {v}' for k, v in c.most_common()))
