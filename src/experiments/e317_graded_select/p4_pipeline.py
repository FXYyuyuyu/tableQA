#!/usr/bin/env python3
"""e317 用户第 4 条组合流程(组件参数取 train 冻结值,不再选参):执行过滤 + 空结果回退(复刻栈原样)→ 簇分 = 分级共识 G-ast(λ=1, v0=3)
→ 同分依次按 先行后列行组票数(执行口径)、子句多数一致项数、写法更简单、槽号 → 子句合成不加入(train / dev 上多数合成的新答案 4/0、5/0 对)。
用法:p4_pipeline.py train dev cosql q4b"""
import sys
sys.path.insert(0, '/data/fxy/workspace/text2sql-multiturn-GPT/src/experiments/e317_graded_select')
import lib as L, select_lodo as SL
G, B, C = SL.key_graded('ast', 1.0, 3), SL.key_two('exec', False), SL.key_cmaj()


def key(t, g, cands, s):
    return (G(t, g, cands, s)[0], B(t, g, cands, s)[0], C(t, g, cands, s)[0], -min(len(cands[j]['sql']) for j in g[s]), -min(cands[j]['slot'] for j in g[s]))


for nm in sys.argv[1:]:
    T = L.load(nm); b = SL.run(T, 'base', {}); mb = L.metr(T, b)
    import numpy as np
    q = np.array([bool(L.S.select(t, prune=False, use_route=False, cluster_key=key)['ok']) for t in T]); mq = L.metr(T, q); w = L.wl(T, b, q)
    print(f'{nm:<6} 复刻栈 {L.fmt(mb)} → 组合流程 {L.fmt(mq)}  ΔQM {mq["QM"] - mb["QM"]:+.2f} ΔIM {mq["IM"] - mb["IM"]:+.2f}  轮 {w[0]}/{w[1]} 整段 {w[2]}/{w[3]}', flush=True)
