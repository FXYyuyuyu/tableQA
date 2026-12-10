#!/usr/bin/env python3
"""e325 步骤 1(零 GPU):CoSQL 错误画像。冻结池(CoSQL e316cfz / 对照 SParC e313b)复刻栈投票，按问句特征与 gold 结构特征分组：
轮数、投票准确率、pass@8、错轮数(占全部错轮比例),对照 SParC 同组准确率，找 CoSQL 特别差的区域。"""
import json, os, sys, re
import numpy as np
from collections import defaultdict
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'; os.chdir(REPO)
sys.path[:0] = [REPO, 'src', 'src/experiments/e273_select_train']
import sel as S

REF = re.compile(r"\b(these|those|them|they|their|it|its|that one|this one|the same|above|previous)\b", re.I)
GREET = re.compile(r"^\s*(hi|hello|hey|thanks|thank you|great|ok|okay|good|cool|awesome|nice|perfect|wow)\b", re.I)


def feats(t, prevq):
    q = t['q']; g = ' ' + re.sub(r'\s+', ' ', t['gold'].lower()) + ' '
    f = ['首轮' if t['tid'] == 0 else '追问']
    if '|' in q: f.append('问:含澄清拼接')
    if GREET.match(q): f.append('问:寒暄起句')
    if REF.search(q): f.append('问:指代词')
    if len(q.split()) > 25: f.append('问:长(>25词)')
    if re.search(r"\b(and|or)\b.*\?", q) and q.count('?') > 1: f.append('问:多问号')
    if g.count('select') > 1 and not re.search(r'\b(union|intersect|except)\b', g): f.append('gold:嵌套')
    if re.search(r'\b(union|intersect|except)\b', g): f.append('gold:集合运算')
    if ' group by ' in g: f.append('gold:GROUP BY')
    if ' having ' in g: f.append('gold:HAVING')
    if ' order by ' in g and ' limit ' in g: f.append('gold:ORDER+LIMIT')
    elif ' order by ' in g: f.append('gold:ORDER 无 LIMIT')
    if ' distinct ' in g: f.append('gold:DISTINCT')
    if ' like ' in g: f.append('gold:LIKE')
    nj = g.count(' join '); f.append('gold:JOIN 0' if nj == 0 else ('gold:JOIN 1' if nj == 1 else 'gold:JOIN ≥2'))
    if re.search(r'\b(count|sum|avg|min|max)\s*\(', g): f.append('gold:聚合')
    if ' where ' not in g: f.append('gold:无 WHERE')
    ns = len(re.split(r'\bfrom\b', g.split(' from ')[0] if ' from ' in g else g)[0].split(','))
    f.append('gold:投影 1 项' if ns == 1 else ('gold:投影 2 项' if ns == 2 else 'gold:投影 ≥3 项'))
    if ' * ' in g.split(' from ')[0] + ' ': f.append('gold:SELECT *')
    return f


R = {}
for name, ds in (('cache_dev_e313b', 'SParC'), ('cache_dev_e316cfz', 'CoSQL')):
    T = json.load(open(f'src/experiments/e273_select_train/{name}.json'))
    q = [bool(S.select(t, prune=False, use_route=False)['ok']) for t in T]
    key = {(t['did'], t['tid']): i for i, t in enumerate(T)}
    acc = defaultdict(lambda: [0, 0, 0]); nerr = len(q) - sum(q)
    for i, t in enumerate(T):
        pq = T[key[(t['did'], t['tid'] - 1)]]['q'] if t['tid'] else ''
        for f in feats(t, pq) + ['全部']:
            a = acc[f]; a[0] += 1; a[1] += q[i]; a[2] += any(c['ok'] for c in t['cands'])
    R[ds] = (acc, nerr)
acc, nerr = R['CoSQL']; sacc = R['SParC'][0]
print(f'CoSQL 错轮 {nerr}。列：特征 | CoSQL 轮 准确 pass@8 错轮(占比) | SParC 轮 准确 | 差')
rows = []
for f, (n, k, p) in acc.items():
    sn, sk, _ = sacc.get(f, [0, 0, 0])
    rows.append((f, n, 100 * k / n, 100 * p / n, n - k, sn, 100 * sk / sn if sn else float('nan')))
for f, n, a, p, e, sn, sa in sorted(rows, key=lambda r: -r[4]):
    print(f'{f:16s} | {n:4d} {a:5.1f} {p:5.1f} {e:4d}({100*e/nerr:4.1f}%) | {sn:4d} {sa:5.1f} | {a-sa:+5.1f}')
