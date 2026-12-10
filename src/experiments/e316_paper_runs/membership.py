#!/usr/bin/env python3
"""e316 成员规则(零 GPU,复刻栈不剪枝;规则只由 train 镜像单链准确率定,不看 dev / CoSQL):
R1 删掉 train 单链 < 均值 − 1 SD 的链;R2 按 train 单链准确率加权投票(簇分 = 成员权重和,平票取小槽号)。
在 SParC dev(重建独立运行)、train 镜像、CoSQL 冻结 / 纯范式、4B 上报 QM / IM 及对 8 链等权的轮 / 整段赢输 —— 检验能否跨划分 / 数据集 / 基座同时成立。"""
import os, sys
import numpy as np
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
os.chdir(REPO); sys.path.insert(0, os.path.join(REPO, 'src/experiments/e316_paper_runs'))
import p0_core as P
S, ES = P.S, P.ES
EMPTY = 'src/experiments/e316_paper_runs/empty_route.jsonl'
Ttr = ES.label(S.prepare('train', runs=list(S.CH['train']), tag='e316n'))
acc = P.okm(Ttr).mean(0); thr = acc.mean() - acc.std()
DROP = tuple(int(k) for k in np.where(acc < thr)[0]); W = {k: float(acc[k]) for k in range(8)}
print(f'train 单链 {np.round(100 * acc, 2).tolist()};阈值 {100 * thr:.2f} ⇒ R1 删槽 {DROP};R2 权重 = train 单链准确率', flush=True)
wkey = lambda t, g, cands, s: (sum(W[cands[j]['slot']] for j in g[s]), -min(cands[j]['slot'] for j in g[s]))
c = ['e316r_' + x for x in P.runs('dev', False)[:7]] + ['e312d_p7']
POOLS = [('train 镜像', Ttr),
         ('SParC dev 重建', S.prepare('dev', P.ROUTE, runs=c, tag='e316dc_all')),
         ('CoSQL 冻结', S.prepare('dev', EMPTY, runs=['e316c_' + x for x in ['e055fp_lesson', 'plan2', 'edit', 'e170fix', 'e005', 'a7', 'chainrw', 'compedit']], tag='e316cns')),
         ('CoSQL 纯范式', S.prepare('dev', EMPTY, runs=['e316c_' + x for x in ['p0', 'plan2', 'edit', 'p3', 'e005', 'p5', 'chainrw', 'compedit']], tag='e316cpn')),
         ('4B SParC dev', S.prepare('dev', EMPTY, runs=['q4bf_' + x for x in P.runs('dev', False)], tag='e316p4_q4b'))]
for lab, T in POOLS:
    q0 = P.pick(T); m0 = P.metr(T, q0); line = f'{lab:<14} 8 链等权 QM {m0["QM"]:.2f} IM {m0["IM"]:.2f}'
    q1 = P.pick(P.variant(T, drop=DROP)); m1 = P.metr(T, q1); w1 = P.wl(T, q0, q1)
    q2 = np.array([bool(S.select(t, prune=False, cluster_key=wkey)['ok']) for t in T]); m2 = P.metr(T, q2); w2 = P.wl(T, q0, q2)
    line += f' | R1 {m1["QM"] - m0["QM"]:+.2f}/{m1["IM"] - m0["IM"]:+.2f}(轮 {w1[0]}/{w1[1]} 段 {w1[2]}/{w1[3]}) | R2 {m2["QM"] - m0["QM"]:+.2f}/{m2["IM"] - m0["IM"]:+.2f}(轮 {w2[0]}/{w2[1]} 段 {w2[2]}/{w2[3]})'
    print(line, flush=True)
