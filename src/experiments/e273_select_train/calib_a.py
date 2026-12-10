#!/usr/bin/env python3
"""e273 (a) 只用于选择的校准表:单元格 = (胜出票, 次优票, 两簇分歧类型, 首轮/追问);在 train 上统计胜出簇正确率 vs 次优簇正确率。
改选规则:某格次优簇正确数 − 胜出簇正确数 ≥ MARGIN 且该格样本 ≥ MINN(train 按库留一估计)⇒ 提交次优簇代表;只改提交,不进历史。
dev 用全 train 表一次。另报各格的基率(描述)。"""
import json, os, sys
from collections import Counter, defaultdict
sys.path[:0] = ['src/experiments/e273_select_train', 'src/experiments/e248_ops_check']
import sel as S
sys.argv = sys.argv[:1] + ['train']
import opdiff as O
TT = {'train': S.prepare('train'), 'dev': S.prepare('dev', 'src/runs/e140_route_det/traces.jsonl')}


def dtype(a, b):
    L = O.diff(O.comp(a), O.comp(b)) or {'SAME'}
    L = {x.rstrip('+-~') for x in L} - {'SAME'}
    if not L: return '同构'
    if L <= {'S', 'A'}: return '投影'
    return '+'.join(sorted(L)) if len(L) == 1 else '多处'


def rows(T):
    out = []
    for t in T:
        info = {}; ch = S.select(t, info=info)
        G = info.get('groups', {})
        if 'second' not in info and len(G) >= 2:
            # 次优簇 = 剪枝后除胜簇外票最多(平票按槽号)的簇
            pr = set(info.get('pruned', []))
            rest = [g for g in G if g != info['win'] and g not in pr]
            if not rest: out.append(None); continue
            cands = [dict(c) for c in t['cands']]
            if t.get('route') and t['route']['sql']: cands[0] = dict(t['route'], slot=0)
            g2 = max(rest, key=lambda g: (len(G[g]), -min(cands[j]['slot'] for j in G[g])))
            rep2 = S.stage2([cands[j] for j in G[g2]], t['db'])
            out.append(dict(ch=ch, alt=rep2, cell=(len(G[info['win']]), len(G[g2]), dtype(ch['sql'], rep2['sql']), t['tid'] == 0))); continue
        out.append(None)
    return out


RW = {sp: rows(T) for sp, T in TT.items()}
for sp in TT:
    n = sum(r is not None for r in RW[sp]); print(f'{sp}:有次优簇的轮 {n}')
# 描述:train 各格
C = defaultdict(lambda: [0, 0, 0])
for t, r in zip(TT['train'], RW['train']):
    if r: c = C[r['cell']]; c[0] += 1; c[1] += r['ch']['ok']; c[2] += r['alt']['ok']
print('train 次优簇正确数 ≥ 胜出簇的格(样本 ≥4):')
for k, (n, a, b) in sorted(C.items(), key=lambda kv: -kv[1][0]):
    if n >= 4 and b >= a: print(f'   胜{k[0]} 次{k[1]} {k[2]:<6} {"首轮" if k[3] else "追问"}  n={n} 胜对 {a} 次对 {b}')


def im(T, ok):
    D = defaultdict(list)
    for t, o in zip(T, ok): D[t['did']].append(o)
    return 100 * sum(all(v) for v in D.values()) / len(D)


def table(T, R_, excl=None):
    C = defaultdict(lambda: [0, 0, 0])
    for t, r in zip(T, R_):
        if r and t['db'] != excl: c = C[r['cell']]; c[0] += 1; c[1] += r['ch']['ok']; c[2] += r['alt']['ok']
    return C


for MINN, MARGIN in ((4, 1), (6, 2), (8, 2), (10, 3)):
    line = f'MINN={MINN} MARGIN={MARGIN}'
    for sp, T in TT.items():
        base = [S.select(t)['ok'] for t in T]; new = list(base); fires = 0
        cache = {}
        for i, (t, r) in enumerate(zip(T, RW[sp])):
            if not r: continue
            key = t['db'] if sp == 'train' else None
            if key not in cache: cache[key] = table(TT['train'], RW['train'], key)
            n, a, b = cache[key].get(r['cell'], (0, 0, 0))
            if n >= MINN and b - a >= MARGIN: new[i] = r['alt']['ok']; fires += 1
        w = sum(y and not x for x, y in zip(base, new)); l = sum(x and not y for x, y in zip(base, new))
        line += f' | {sp} 改选 {fires} 赢/输 {w}/{l} QM {100*(sum(new)-sum(base))/len(T):+.2f} 整段 {im(T, new)-im(T, base):+.2f}'
    print(line, flush=True)
