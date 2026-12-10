#!/usr/bin/env python3
"""e323 附:仅问句链(e142_nl_det,无检索)替换六行家族各槽 / 作第 9 条，SParC dev 不同步池(e316ns,各链独立历史)。
另看级联免疫：系统上一轮提交错时，各链本轮正确率。"""
import json, os, sys, copy
import numpy as np
from collections import defaultdict
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'; os.chdir(REPO)
sys.path[:0] = [REPO, 'src', 'src/experiments/e273_select_train', 'src/experiments/e316_paper_runs']
import sel as S, p0_core as P
T = P.load('dev', False)
N = S.prepare('dev', None, runs=['e142_nl_det'] * 8, tag='e323_nl8')
assert [(t['did'], t['tid']) for t in T] == [(t['did'], t['tid']) for t in N]
sel = lambda t: bool(S.select(t, prune=False, use_route=False)['ok'])
base = np.array([sel(t) for t in T])
ok = np.array([[c['ok'] for c in t['cands']] for t in T]); nl = np.array([n['cands'][0]['ok'] for n in N])
print(f'不同步池 {P.fmt(P.metr(T, base))}')
tid = np.array([t['tid'] for t in T]); prev_wrong = np.zeros(len(T), bool)
idx = {(t['did'], t['tid']): i for i, t in enumerate(T)}
for i, t in enumerate(T):
    if t['tid'] > 0: prev_wrong[i] = not base[idx[(t['did'], t['tid'] - 1)]]
NM = ['P1', 'P2', 'P3', 'P4', 'P5', 'P6', 'P7', 'P8']
m = prev_wrong
print(f'系统上一轮提交错的追问 {m.sum()} 轮:各链本轮对 ' + ' '.join(f'{NM[k]} {100*ok[m,k].mean():.0f}' for k in range(8)) + f' | 仅问句 {100*nl[m].mean():.0f};上一轮对的追问:仅问句 {100*nl[(tid>0)&~m].mean():.0f} 链均值 {100*ok[(tid>0)&~m].mean():.0f}')
print(f'仅问句单链 {P.fmt(P.metr(T, nl))}')
for k in (0, 3, 4, 7, 2, 6):
    T2 = copy.deepcopy(T)
    for t, n in zip(T2, N): t['cands'][k] = dict(n['cands'][0], slot=k)
    q = np.array([sel(t) for t in T2]); w = P.wl(T, base, q); mm = P.metr(T, q)
    print(f'  替换 {NM[k]}:{P.fmt(mm)} | Δ QM {mm["QM"]-P.metr(T,base)["QM"]:+.2f} IM {mm["IM"]-P.metr(T,base)["IM"]:+.2f} 轮 {w[0]}/{w[1]} 段 {w[2]}/{w[3]}')
T2 = copy.deepcopy(T)
for t, n in zip(T2, N): t['cands'].append(dict(n['cands'][0], slot=8))
q = np.array([sel(t) for t in T2]); w = P.wl(T, base, q); mm = P.metr(T, q)
print(f'  第 9 条:{P.fmt(mm)} | 轮 {w[0]}/{w[1]} 段 {w[2]}/{w[3]}')
