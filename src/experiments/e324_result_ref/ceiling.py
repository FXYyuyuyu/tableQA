#!/usr/bin/env python3
"""e324 合理性门：单槽替换链的池级上限(复刻栈)。换掉槽 K 的候选：目标轮上假设新链答对(并入正确簇，无则自成 1 票正确簇),
其余轮保留原候选。目标 = (a) 用户假设的错误类(上一轮对、本轮 漏继承上一轮条件 / 漏带旧投影列 / 硬编码历史字面值)的投票错轮;
(b) 全部追问轮(任何单链的绝对上限)。逐槽报 QM / IM 增量。"""
import json, os, sys, re
import numpy as np
from collections import defaultdict
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'; os.chdir(REPO)
sys.path[:0] = [REPO, 'src', 'src/experiments/e273_select_train', 'src/experiments/e316_paper_runs']; sys.path.insert(0, 'src/experiments/e324_result_ref')
import sel as S, p0_core as P
from clause_diag import parts
from literal_ref import lits


def flip(t, K):
    g = defaultdict(list); okc = None
    for c in t['cands']:
        if c['slot'] == K: continue
        e = S.exq(c['sql'], t['db'])
        if e: g[e['sig']].append(c['slot'])
        if e and c['ok']: okc = e['sig']
    key = okc if okc is not None else 'GOLD'; g[key].append(K)
    return max(g, key=lambda s: (len(g[s]), -min(g[s]))) == key


for name, ds in (('cache_dev_e313b', 'SParC'), ('cache_dev_e316cfz', 'CoSQL')):
    T = json.load(open(f'src/experiments/e273_select_train/{name}.json'))
    W = [S.select(t, prune=False, use_route=False) for t in T]; base = np.array([bool(w['ok']) for w in W])
    key = {(t['did'], t['tid']): i for i, t in enumerate(T)}; tgt = np.zeros(len(T), bool)
    for i, t in enumerate(T):
        if t['tid'] == 0 or base[i]: continue
        pi = key[(t['did'], t['tid'] - 1)]
        if not base[pi]: continue
        g, p, gp = parts(t['gold']), parts(W[i]['sql']), parts(T[pi]['gold'])
        hist = ' '.join(T[key[(t['did'], h)]]['q'] for h in range(t['tid'])).lower()
        hard = any(v not in t['q'].lower() and v in hist for v in lits(W[i]['sql']) - lits(t['gold']))
        ok = g and p and gp and not any('compound' in x for x in (g, p, gp))
        tgt[i] = hard or bool(ok and (((g['where'] & gp['where']) - p['where']) or ((g['sel'] & gp['sel']) - p['sel'])))
    fol = np.array([t['tid'] > 0 for t in T]); mb = P.metr(T, base)
    print(f'== {ds}:基线 {P.fmt(mb)};用户假设目标轮 {int(tgt.sum())}')
    for nm, mask in (('假设目标轮', tgt), ('全部追问', fol)):
        row = []
        for K in range(8):
            q = base.copy()
            for i in np.where(mask)[0]: q[i] = flip(T[i], K)
            mq = P.metr(T, q); row.append(f'P{K+1} {mq["QM"]-mb["QM"]:+.2f}/{mq["IM"]-mb["IM"]:+.2f}')
        print(f'  {nm} 全对上限 QM/IM:', ' '.join(row))
