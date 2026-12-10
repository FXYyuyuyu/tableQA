#!/usr/bin/env python3
"""e338(零 GPU):论文"多样性"主张核算。部署 7 链 vs SC 8 样本:两两同结果率、同错率、错同答占比、pass@k;
按"都开 think / 含关 think"拆分;再看已测未入池的上下文/提示方法各自与 7 链的距离。用法:div.py <sparc|cosql>"""
import pickle, sys, itertools, re, numpy as np
ds = sys.argv[1]
L = pickle.load(open(f'src/experiments/e337_dynamic_pool/lib_{ds}_dev.pkl', 'rb'))
R = L['runs']; OK = np.array(L['ok'], bool)
ids = {}; SID = np.array([[(-1 if s is None else ids.setdefault((i, s), len(ids))) for i, s in enumerate(row)] for row in L['sig']], np.int64)
idx = {r: k for k, r in enumerate(R)}
DEP = list(range(7)); NAME = ['P1六行词面', 'P2先规划', 'P3最小修改', 'P4六行语义', 'P5六行不展开', 'P6先定操作', 'P7先改写']
if ds == 'sparc': THINK = [0, 1, 3, 5, 6]
else: THINK = [0, 1, 3, 5, 6]
NOTH = [2, 4]
def agree(a, b):
    v = (SID[a] >= 0) & (SID[b] >= 0); return ((SID[a] == SID[b]) & v).mean()
def stat(sub):
    P = list(itertools.combinations(sub, 2))
    ag = np.mean([agree(a, b) for a, b in P])
    co = np.mean([((~OK[a]) & (~OK[b])).sum() / max(1, ((~OK[a]) | (~OK[b])).sum()) for a, b in P])
    same = np.mean([((~OK[a]) & (~OK[b]) & (SID[a] == SID[b]) & (SID[a] >= 0)).sum() / max(1, ((~OK[a]) | (~OK[b])).sum()) for a, b in P])
    return f'两两同结果 {100 * ag:.1f} 同错/至少一错 {100 * co:.1f} 错同答/至少一错 {100 * same:.1f} pass@{len(sub)} {100 * OK[sub].any(0).mean():.2f} 单链均 {100 * OK[sub].mean():.1f}'
print(f'##### {ds} dev')
print(' 7 链全部     ', stat(DEP))
print(' 只开 think 5 ', stat(THINK))
print(' 含关 think 对', 'P3/P5 与其余', end=' ')
P = [(a, b) for a in NOTH for b in DEP if a != b]
print(f'两两同结果 {100 * np.mean([agree(a, b) for a, b in P]):.1f}')
pre = 'e316sc' if ds == 'sparc' else 'e316csc'
SC = [idx[f'{pre}_s{i}'] for i in range(8) if f'{pre}_s{i}' in idx]
print(' SC 8 样本    ', stat(SC))
print(' SC 前 5 样本 ', stat(SC[:5]))
for a, b in itertools.combinations(DEP, 2):
    print(f'   {NAME[a]}×{NAME[b]}: 同结果 {100 * agree(a, b):.1f} 同错率 {100 * ((~OK[a]) & (~OK[b])).sum() / max(1, ((~OK[a]) | (~OK[b])).sum()):.1f}')
# 已测未入池:单链、与 7 链平均同结果、对 7 链新增正解(pass@ 增量)
base = OK[DEP].any(0)
print(' 已测未入池(单链 / 与 7 链平均同结果 / 新增覆盖轮数 / 其中被某链...):')
pats = sys.argv[2].split(',') if len(sys.argv) > 2 else []
for r in R:
    if r in [R[k] for k in DEP] or not any(re.search(p, r) for p in pats): continue
    k = idx[r]
    print(f'   {r:32s} {100 * OK[k].mean():5.1f}  {100 * np.mean([agree(k, d) for d in DEP]):5.1f}  +{int((OK[k] & ~base).sum())}')
