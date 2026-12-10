#!/usr/bin/env python3
"""e173(用户第 1 点):用已有变体替换槽位来"拉开生成端差异、改变投票格局",能否在 train 内部迁移?
变体库(train 镜像已有运行)按宿主槽分组;每槽可取原链或其任一变体。
A 描述:各变体在可翻盘带上的正确率、与其余 7 链的同错率(全部 / 带内),对比宿主。
B 5 折(按对话)交叉验证:在 4 折上按 QM 选最佳组合(穷举),在留出折上报相对基准的赢 / 输;另报只按"带内净翻盘"选的版本。"""
import itertools, os, sys, zlib
import numpy as np
from collections import Counter, defaultdict
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e164_flip_band', 'src/experiments/e147_train_mirror']
import anatomy as A
import flip_band as F
LIB = {'e057首轮池': ['e160_shape', 'e160_vh', 'e160_both', 'e161_split', 'e170_shapefirst_vhfollow', 'e170b_shapefollow', 'e171_carry', 'e171b_prevshape'],
       'e055首轮池': ['e160_shape_e055fp'], 'e005': ['e160_shape_e005'], 'e007': ['e160_shape_e007'], '编辑词表': ['e160_shape_compedit'],
       '编辑式': ['e167_shape_edit'], '两步规划': ['e167_shape_plan2'], '链式改写v2': ['e167_shape_chainrw']}
F.VARIANTS = {rn: (rn, host, None) for host, rns in LIB.items() for rn in rns if os.path.exists(f'src/runs/{rn}/traces.jsonl')}
keys, OK, SIG, FORM = F.load_train()
base = {k: F.vote(A.NM, k, OK, SIG, FORM) for k in keys}
B = set()
for k in keys:
    c = Counter(SIG[(n, k)] for n in A.NM if SIG[(n, k)] is not None).most_common(2)
    if len(c) >= 2 and c[0][1] - c[1][1] <= 1: B.add(k)

def coerr(n, host, ks):
    others = [m for m in A.NM if m != host]
    pr = [(k, m) for k in ks for m in others if not OK[(n, k)] and not OK[(m, k)]]
    return 100 * sum(SIG[(n, k)] is not None and SIG[(n, k)] == SIG[(m, k)] for k, m in pr) / max(len(pr), 1)

print('## A 变体描述(train)')
print(f'  {"链/变体":<28}{"全部":>7}{"带内":>7}{"同错率 全部":>12}{"同错率 带内":>12}')
for host, rns in LIB.items():
    for n in [host] + [r for r in rns if r in F.VARIANTS]:
        acc = 100 * np.mean([OK[(n, k)] for k in keys]); ab = 100 * np.mean([OK[(n, k)] for k in B])
        print(f'  {("  " if n != host else "") + n:<28}{acc:>7.2f}{ab:>7.2f}{coerr(n, host, keys):>12.1f}{coerr(n, host, B):>12.1f}')

opts = [[h] + [r for r in LIB[h] if r in F.VARIANTS] for h in A.NM]
combos = list(itertools.product(*opts))
fold = {k: zlib.crc32(k[0].encode()) % 5 for k in keys}
# 预先算每个组合在每轮的数票结果太大(1152×1233),按需算:先对每个组合算逐轮对错向量
print(f'\n## B 组合 {len(combos)} 个;按对话 5 折')
V = {}
for cmb in combos:
    V[cmb] = np.array([F.vote(list(cmb), k, OK, SIG, FORM) for k in keys], dtype=bool)
bv = np.array([base[k] for k in keys]); fv = np.array([fold[k] for k in keys]); inB = np.array([k in B for k in keys])
for crit in ('QM', '带内净翻盘'):
    W = L = 0; picks = Counter()
    for f in range(5):
        tr = fv != f; te = fv == f
        if crit == 'QM': score = lambda c: V[c][tr].sum()
        else: score = lambda c: (V[c] & ~bv & inB & tr).sum() - (~V[c] & bv & inB & tr).sum()
        best = max(combos, key=lambda c: (score(c), -sum(a != b for a, b in zip(c, A.NM))))
        w = (V[best] & ~bv & te).sum(); l = (~V[best] & bv & te).sum(); W += w; L += l
        picks[tuple(x for x, h in zip(best, A.NM) if x != h)] += 1
        print(f'  [{crit}] 折{f}:选 {[x for x, h in zip(best, A.NM) if x != h] or "基准"};留出折 赢 {w} / 输 {l}')
    print(f'  [{crit}] 留出合计 赢 {W} / 输 {L}(净 {W-L:+d} 轮 = {100*(W-L)/len(keys):+.2f}pp)')
full = max(combos, key=lambda c: V[c].sum())
print(f'\n全 train 最佳组合:{[x for x, h in zip(full, A.NM) if x != h]} QM {100*V[full].mean():.2f}(基准 {100*bv.mean():.2f})')

# 全 train 按"带内净翻盘"选(并列取改动最少),作为 dev 一次性检验的预注册组合
sc = lambda c: (V[c] & ~bv & inB).sum() - (~V[c] & bv & inB).sum()
fb = max(combos, key=lambda c: (sc(c), -sum(a != b for a, b in zip(c, A.NM))))
w = (V[fb] & ~bv).sum(); l = (~V[fb] & bv).sum()
print(f'全 train 按带内净翻盘选:{[f"{h}←{x}" for x, h in zip(fb, A.NM) if x != h]};带内净 {sc(fb):+d};整体 QM {100*V[fb].mean():.2f}(赢 {w} / 输 {l})')
