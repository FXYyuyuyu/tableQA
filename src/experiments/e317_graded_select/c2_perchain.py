#!/usr/bin/env python3
"""e317-C2b(零 GPU):
1. 逐链门控的 oracle 上限(任何"选择性回流"规则的天花板):每轮每条链的本轮候选取 A0(偏离时被换成多数锚点)或 A8(自己历史)版本,
   两版相同的链固定,不同的链枚举 2^m 种组合,池提交(复刻栈)只要有一种组合对就记对。对比整池切换的 G* 与 A0 / A5。
2. 池大小:k = 1..8 的全部子池,同步(τ=5)vs 不同步,平均 QM / IM 与"同步更好"的子池比例(四池)。
   注意:同步运行的锚点来自 8 链共识,子池分析只说明"给定锚点时链级收益能否穿过投票",不等于 k 链自身共识的系统。"""
import itertools, json, os, sys, copy
import numpy as np
sys.path.insert(0, '/data/fxy/workspace/text2sql-multiturn-GPT/src/experiments/e317_graded_select')
import lib as L
import c2_ceiling as C
import m1_context as M
S = L.S


def perchain(sp):
    A0, A5, A8 = C.load(sp, 'A0'), C.load(sp, 'A5'), C.load(sp, 'A8')
    q0 = np.array([bool(L.base_pick(t)['ok']) for t in A0]); q5 = np.array([bool(L.base_pick(t)['ok']) for t in A5])
    q8 = np.array([bool(L.base_pick(t)['ok']) for t in A8])
    qc = np.zeros(len(A0), bool); nm = []
    for i, (a, b) in enumerate(zip(A0, A8)):
        diff = [k for k in range(8) if a['cands'][k]['sql'] != b['cands'][k]['sql']]
        nm.append(len(diff))
        if not diff: qc[i] = q0[i]; continue
        for mask in itertools.product((0, 1), repeat=len(diff)):
            t = dict(a); t['cands'] = [dict(c) for c in a['cands']]
            for k, m in zip(diff, mask):
                if m: t['cands'][k] = dict(b['cands'][k])
            if L.base_pick(t)['ok']: qc[i] = True; break
    Gs = q0 | q8
    print(f'== {sp}:A0 {L.fmt(L.metr(A0, q0))} | A5 {L.fmt(L.metr(A0, q5))} | A8 {L.fmt(L.metr(A0, q8))}')
    print(f'   整池切换天花板 G* {L.fmt(L.metr(A0, Gs))} | 逐链门控天花板 {L.fmt(L.metr(A0, qc))};两臂候选有差异的轮 {np.mean(np.array(nm) > 0) * 100:.1f}%(平均 {np.mean(nm):.2f} 条链)')


POOLS = {'dev': ('dev', 'dev_ns'), 'cosql': ('cosql', 'cosql_ns'), 'q4b': ('q4b', None), 'train': ('train', None)}


def size_curve(nm):
    Ts = L.load(nm); Tn = M.load(nm)
    for t in (Ts, Tn): assert len(t) == len(Ts)
    print(f'== {nm} 子池:k / 同步 QM IM / 不同步 QM IM / Δ / 同步更好的子池比例(QM, IM)')
    for k in range(1, 9):
        rs, rn = [], []
        for keep in itertools.combinations(range(8), k):
            for T, r in ((Ts, rs), (Tn, rn)):
                q = M.pick(M.sub(T, list(keep))); m = L.metr(T, q); r.append((m['QM'], m['IM']))
        rs, rn = np.array(rs), np.array(rn); d = rs - rn
        print(f'   k={k}:{rs[:, 0].mean():.2f} {rs[:, 1].mean():.2f} / {rn[:, 0].mean():.2f} {rn[:, 1].mean():.2f} / ΔQM {d[:, 0].mean():+.2f} ΔIM {d[:, 1].mean():+.2f}'
              f' / {100 * (d[:, 0] > 0).mean():.0f}% {100 * (d[:, 1] > 0).mean():.0f}%(n={len(d)})', flush=True)


if __name__ == '__main__':
    what = sys.argv[1]
    for x in sys.argv[2:]: (perchain if what == 'perchain' else size_curve)(x)
