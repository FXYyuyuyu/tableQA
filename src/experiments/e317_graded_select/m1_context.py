#!/usr/bin/env python3
"""e317-M1(零 GPU):"历史用法多样"是否是独立起作用的多轮机制。不同步池(去掉同步的干扰),复刻栈。
历史用法 H(论文表 1):F = 完整历史(槽 0/1/3/4),E = 只给上一轮 SQL 最小编辑(2),G = 支持度门控锚定(5),R = 自足改写(6),S = 结构化状态块(7)。
1. 差中差:链对同错率(两条都错 / 任一条错)按 同 H(F–F)与 异 H(F–非F)分,首轮(无历史,只反映程式与证据差异)vs 追问;
   以及"链 i 自己上一轮错(级联风险)"时链 j 本轮答对率,同 H vs 异 H。
2. 换一条:从纯完整历史池 {0,1,3,4} 出发,把其中一条 F 链换成一条非 F 链(16 种),看池 QM / IM 变化与单链均值变化。
3. 按轮次:池 vs SC@8(同栈)vs Rose(论文图表值,仅 SParC 8B)。"""
import itertools, json, os, sys, copy
from collections import defaultdict
import numpy as np
sys.path.insert(0, '/data/fxy/workspace/text2sql-multiturn-GPT/src/experiments/e317_graded_select')
import lib as L
S = L.S
H = {0: 'F', 1: 'F', 2: 'E', 3: 'F', 4: 'F', 5: 'G', 6: 'R', 7: 'S'}
NOSYNC = {'train': ('train', 'e316n'), 'dev': ('dev', 'e316rbnn'), 'cosql': ('dev', 'e316cpn'), 'q4b': ('dev', 'e316q4bns')}
SC = {'dev': 'e316sci', 'cosql': 'e316csci'}


def load(nm):
    sp, tag = NOSYNC[nm]
    if sp == 'train':
        lab = os.path.join(L.E, 'out', 'train_nosync_labeled.json')
        if os.path.exists(lab): return json.load(open(lab))
        import eval_slot as ES
        T = ES.label(S.prepare('train', runs=list(S.CH['train']), tag=tag)); json.dump(T, open(lab, 'w'), ensure_ascii=False); return T
    return S.prepare('dev', L.EMPTY, tag=tag)


def sub(T, keep):
    T2 = copy.deepcopy(T)
    for t in T2: t['cands'] = [c for c in t['cands'] if c['slot'] in keep]
    return T2


def pick(T): return np.array([bool(L.base_pick(t)['ok']) for t in T])


def depth(T, q):
    tid = np.array([min(t['tid'], 3) for t in T])
    return [100 * q[tid == d].mean() for d in range(4)]


def main(nm):
    T = load(nm); ok = np.array([[c['ok'] for c in t['cands']] for t in T]); tid = np.array([t['tid'] for t in T])
    idx = {(t['did'], t['tid']): i for i, t in enumerate(T)}
    prev = np.array([idx.get((t['did'], t['tid'] - 1), -1) for t in T])
    print(f'== {nm}(不同步池,{len(T)} 轮)单链:' + ' '.join(f'{k}{H[k]} {100 * ok[:, k].mean():.1f}' for k in range(8)))
    # 1 差中差
    F = [k for k in range(8) if H[k] == 'F']; NF = [k for k in range(8) if H[k] != 'F']
    def coerr(pairs, m):
        a = [((~ok[m, i]) & (~ok[m, j])).sum() / max(((~ok[m, i]) | (~ok[m, j])).sum(), 1) for i, j in pairs]
        return 100 * np.mean(a)
    PF = [(i, j) for i, j in itertools.combinations(F, 2)]; PX = [(i, j) for i in F for j in NF]
    for lab, m in (('首轮', tid == 0), ('追问', tid > 0)):
        print(f'  同错率(两错/任一错){lab}:F–F {coerr(PF, m):.1f}%  F–非F {coerr(PX, m):.1f}%  差 {coerr(PF, m) - coerr(PX, m):+.1f}')
    # 级联风险:链 i 自己上一轮错(本链历史错)时,链 j 本轮对率
    fu = prev >= 0
    def rescue(pairs):
        num = den = 0
        for i, j in pairs:
            m = fu & ~ok[np.maximum(prev, 0), i] & ~ok[:, i]       # i 上一轮错且本轮也错
            num += ok[m, j].sum(); den += m.sum()
        return 100 * num / max(den, 1), den
    for lab, pairs in (('F–F', PF + [(j, i) for i, j in PF]), ('F→非F', PX), ('非F→F', [(j, i) for i, j in PX])):
        r, n = rescue(pairs); print(f'  i 上一轮错且本轮错时 j 本轮对:{lab} {r:.1f}%(n={n})')
    # 2 换一条
    base = [0, 1, 3, 4]; qb = pick(sub(T, base)); mb = L.metr(T, qb); sb = ok[:, base].mean() * 100
    rows = []
    for f in base:
        for x in NF:
            keep = [k for k in base if k != f] + [x]; q = pick(sub(T, keep)); m = L.metr(T, q)
            rows.append((m['QM'] - mb['QM'], m['IM'] - mb['IM'], ok[:, keep].mean() * 100 - sb, f, x, L.wl(T, qb, q)))
    d = np.array([r[:3] for r in rows])
    print(f'  纯完整历史池 {{0,1,3,4}} {L.fmt(mb)} 单链均值 {sb:.2f};换一条 F→非F(16 种):ΔQM 均值 {d[:, 0].mean():+.2f}(正 {int((d[:, 0] > 0).sum())}/16)'
          f' ΔIM 均值 {d[:, 1].mean():+.2f}(正 {int((d[:, 1] > 0).sum())}/16)  Δ单链均值 {d[:, 2].mean():+.2f}')
    for x in NF:
        r = [w for w in rows if w[4] == x]
        print(f'    换入 {x}{H[x]}:ΔQM {np.mean([w[0] for w in r]):+.2f} ΔIM {np.mean([w[1] for w in r]):+.2f} Δ单链 {np.mean([w[2] for w in r]):+.2f}')
    # 对照:换一条 F→F 不可能(F 只有 4 条),改用 4 选 3 的 F 池 + 1 条 F 的副本(纯加权)
    # 3 按轮次
    q8 = pick(T)
    line = f'  按轮次 1/2/3/4+:8 链池 ' + '/'.join(f'{x:.1f}' for x in depth(T, q8)) + f' | 纯 F 池 ' + '/'.join(f'{x:.1f}' for x in depth(T, qb))
    if nm in SC:
        Tsc = S.prepare('dev', L.EMPTY, tag=SC[nm]); qs = pick(Tsc)
        line += ' | SC@8 ' + '/'.join(f'{x:.1f}' for x in depth(Tsc, qs)) + f'(SC@8 {L.fmt(L.metr(Tsc, qs))})'
    if nm == 'dev': line += ' | Rose-8B 82.9/69.2/64.1/68.2'
    print(line); print(f'  8 链池 {L.fmt(L.metr(T, q8))}')


if __name__ == '__main__':
    for nm in sys.argv[1:] or ['dev', 'cosql', 'q4b', 'train']: main(nm)
