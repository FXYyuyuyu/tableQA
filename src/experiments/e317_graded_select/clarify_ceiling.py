#!/usr/bin/env python3
"""e317-Q(零 GPU,只算答案端,未计确认答案写回历史的下游收益):共识门控澄清的上限与成本。
门:本轮执行簇最大票 v ≤ τ(τ = 3 / 4 / 5)时向用户展示前 k 个簇(按票数)的执行结果,用户选一个;k = 2 / 3。
用户模型:完美用户(前 k 里有对的就选对的)/ 有噪声用户(以 p 选对,否则在展示的簇里均匀随机,期望值)。
报 QM / IM、提问率(每轮)与每段提问数;另报被问轮里"前 k 含正解"的比例。"""
import sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, '/data/fxy/workspace/text2sql-multiturn-GPT/src/experiments/e317_graded_select')
import lib as L


def turn_info(t):
    cl = L.clusters(t)
    if not cl: return 0, []
    return len(cl[0][1]), [any(t['cands'][j]['ok'] for j in m) for _, m in cl]


for nm in sys.argv[1:]:
    T = L.load(nm); b = np.array([bool(L.base_pick(t)['ok']) for t in T]); mb = L.metr(T, b)
    I = [turn_info(t) for t in T]; nd = len(L.dlgs(T))
    print(f'== {nm} 复刻栈 {L.fmt(mb)}')
    for tau in [int(x) for x in __import__('os').environ.get('TAUS', '3,4,5').split(',')]:
        ask = np.array([0 < v <= tau for v, _ in I])
        for k in (2, 3):
            hit = np.array([a and any(c[:k]) for a, (v, c) in zip(ask, I)])
            perfect = np.where(ask, hit, b)
            mp = L.metr(T, perfect)
            # 噪声用户 p = 0.8:期望正确率 = p·hit + (1−p)·(前 k 中正确簇占比);IM 用蒙特卡洛
            rng = np.random.default_rng(0); ims = []; qms = []
            for _ in range(200):
                q = b.copy()
                for i in np.where(ask)[0]:
                    c = I[i][1][:k]
                    q[i] = (any(c) and rng.random() < 0.8) or bool(c[rng.integers(len(c))])   # 以 0.8 认出正解,否则在展示的簇里随机选
                m = L.metr(T, q); ims.append(m['IM']); qms.append(m['QM'])
            print(f'  τ={tau} k={k}:问 {100 * ask.mean():.1f}% 轮(每段 {ask.sum() / nd:.2f} 问),被问轮前 k 含正解 {100 * hit[ask].mean():.0f}%(复刻栈本已对 {100 * b[ask].mean():.0f}%)'
                  f' | 完美用户 ΔQM {mp["QM"] - mb["QM"]:+.2f} ΔIM {mp["IM"] - mb["IM"]:+.2f} | 用户 p=0.8 ΔQM {np.mean(qms) - mb["QM"]:+.2f} ΔIM {np.mean(ims) - mb["IM"]:+.2f}')
