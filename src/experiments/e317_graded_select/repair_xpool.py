#!/usr/bin/env python3
"""e317-R(零 GPU):数据库确定性修复(R1 连接 / R2 取值 R2_PREC / R4 恒空反连接)跨池核对 —— 候选用原始 SQL vs 修复后 SQL,其余复刻栈不变。
修复只改候选文本、不回写历史,故离线精确。原始 SQL 的判对:与修复后相同者沿用缓存标签,不同者重判(train 自造测试库 / dev 官方 TS)。
用法:repair_xpool.py train dev cosql q4b"""
import copy, sys
import numpy as np
sys.path.insert(0, '/data/fxy/workspace/text2sql-multiturn-GPT/src/experiments/e317_graded_select')
import lib as L


def raw_pool(T, sp):
    jobs = sorted({(c['raw'], t['gold'], t['db']) for t in T for c in t['cands'] if c['raw'] and c['raw'] != c['sql']})
    OK = L.judge_jobs(sp, jobs)
    R = copy.deepcopy(T); n = 0
    for t in R:
        for c in t['cands']:
            if c['raw'] != c['sql']:
                n += 1; c['sql'] = c['raw']; c['r4'] = False; c['ok'] = bool(c['raw']) and OK[(c['raw'], t['gold'], t['db'])]
    return R, n


for nm in sys.argv[1:]:
    T = L.load(nm); sp = L.POOLS[nm][0]
    R, n = raw_pool(T, sp)
    q = np.array([bool(L.base_pick(t)['ok']) for t in T]); r = np.array([bool(L.base_pick(t)['ok']) for t in R])
    mq, mr = L.metr(T, q), L.metr(T, r); w = L.wl(T, r, q)
    print(f'{nm:<6} 改动候选 {n}/{8 * len(T)} | 无修复 {L.fmt(mr)} → 修复 {L.fmt(mq)}  ΔQM {mq["QM"] - mr["QM"]:+.2f} ΔIM {mq["IM"] - mr["IM"]:+.2f}  轮 {w[0]}/{w[1]} 整段 {w[2]}/{w[3]}', flush=True)
