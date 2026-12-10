#!/usr/bin/env python3
"""e317-C2(零 GPU):选择性回流 vs 统一历史 vs 各自历史 的三方比较与门控上限(复用 e247 阈值曲线运行)。
臂:A0 = 总是把偏离链的上一轮 SQL 换成多数锚点(τ=0,统一历史;e237 / e247t0)、A5 = 过半才换(τ=5,现机制;e241 / e247t5)、A8 = 不换(各自历史;e247d8 / e247t8)。
提交 = 复刻栈 sel.select(不剪枝、无路由);train 自造测试库口径、dev 官方 TS。
1. 三臂 QM / IM 与两两赢输;追问轮按(A5 上一轮提交对 / 错)×(上一轮链输出多数票 v ≥ 5 / < 5)分层看差异落在哪。
2. 门控上限(逐轮在 A0 / A8 的本轮池答案间切换,忽略切换对更晚轮轨迹的影响;替换是暂时的,只作用于紧接一轮):
   G* = 逐轮事后挑对的一臂(任何"换 / 不换"门控的天花板);Ga = 锚点(上一轮链输出多数簇)对才换 = 完美可靠度判断。"""
import json, os, sys
from collections import Counter, defaultdict
import numpy as np
sys.path.insert(0, '/data/fxy/workspace/text2sql-multiturn-GPT/src/experiments/e317_graded_select')
import lib as L
S = L.S
CH = {'train': S.CH['train'], 'dev': S.CH['dev']}
ARMS = {'train': {'A0': 'e247t0_', 'A5': 'e247t5_', 'A8': 'e247t8_'}, 'dev': {'A0': 'e237d_', 'A5': 'e241_', 'A8': 'e247d8_'}}


def load(sp, arm):
    pre = ARMS[sp][arm]; tag = 'c2_' + pre.rstrip('_')
    runs = [pre + c for c in CH[sp]]
    if sp == 'train':
        lab = os.path.join(L.E, 'out', f'train_{tag}.json')
        if os.path.exists(lab): return json.load(open(lab))
        import eval_slot as ES
        T = ES.label(S.prepare('train', runs=runs, tag=tag)); json.dump(T, open(lab, 'w'), ensure_ascii=False); return T
    return S.prepare('dev', L.EMPTY, runs=runs, tag=tag)


def anchor(t):
    """上一轮链输出(原始 SQL)多数簇:(票数, 簇内任一候选是否判对)。用 raw 执行签名,与同步运行器一致(不含部署修复)。"""
    g = defaultdict(list)
    for c in t['cands']:
        r = L.res(c['raw'], t['db'])
        if r is not None: g[r['sig']].append(c)
    if not g: return 0, False
    s = max(g, key=lambda x: (len(g[x]), -min(c['slot'] for c in g[x])))
    m = min(g[s], key=lambda c: c['slot'])
    return len(g[s]), bool(m['ok']) if m['raw'] == m['sql'] else any(c['ok'] for c in g[s] if c['raw'] == c['sql'])


def main(sp):
    A = {a: load(sp, a) for a in ('A0', 'A5', 'A8')}
    key = [(t['did'], t['tid']) for t in A['A5']]
    for a in A: assert [(t['did'], t['tid']) for t in A[a]] == key
    T = A['A5']; Q = {a: np.array([bool(L.base_pick(t)['ok']) for t in A[a]]) for a in A}
    idx = {k: i for i, k in enumerate(key)}
    prev = np.array([idx.get((d, t - 1), -1) for d, t in key])
    fu = prev >= 0
    print(f'== {sp}(复刻栈;{len(T)} 轮,追问 {fu.sum()})')
    for a in A: print(f'  {a} {L.fmt(L.metr(T, Q[a]))}')
    for x, y in (('A8', 'A5'), ('A0', 'A5'), ('A8', 'A0')):
        w = L.wl(T, Q[x], Q[y]); print(f'  {y} 对 {x}:轮 {w[0]}/{w[1]} 整段 {w[2]}/{w[3]}')
    # 分层:A5 的上一轮提交是否对 × 上一轮链输出多数票 v(取 A5 臂的上一轮)
    V = np.zeros(len(T), int); AOK = np.zeros(len(T), bool)
    for i in range(len(T)):
        if prev[i] >= 0: V[i], AOK[i] = anchor(A['A5'][prev[i]])
    print('  追问分层(按 A5 上一轮):轮数 | A8 / A5 / A0 本轮对 | A5−A8 赢/输 | A5−A0 赢/输')
    for pk in (True, False):
        for gate in (True, False):
            m = fu & (Q['A5'][np.maximum(prev, 0)] == pk) & ((V >= 5) == gate)
            if not m.any(): continue
            r = lambda a: int((Q[a] & m).sum())
            w58 = (int((Q['A5'] & ~Q['A8'] & m).sum()), int((~Q['A5'] & Q['A8'] & m).sum()))
            w50 = (int((Q['A5'] & ~Q['A0'] & m).sum()), int((~Q['A5'] & Q['A0'] & m).sum()))
            print(f'    上一轮提交{"对" if pk else "错"} · {"门开 v≥5" if gate else "门关 v<5"}:{m.sum():4d} | {r("A8")} / {r("A5")} / {r("A0")} | {w58[0]}/{w58[1]} | {w50[0]}/{w50[1]}')
    # 门控上限
    Gs = np.where(fu, Q['A0'] | Q['A8'], Q['A5'])
    Ga = np.where(fu & AOK, Q['A0'], np.where(fu, Q['A8'], Q['A5']))
    for nm, q in (('G* 逐轮事后挑对(天花板)', Gs), ('Ga 锚点对才换(完美可靠度门)', Ga)):
        mq = L.metr(T, q); w0 = L.wl(T, Q['A0'], q); w5 = L.wl(T, Q['A5'], q)
        print(f'  {nm}:{L.fmt(mq)} | 对 A0 轮 {w0[0]}/{w0[1]} 整段 {w0[2]}/{w0[3]} | 对 A5 轮 {w5[0]}/{w5[1]} 整段 {w5[2]}/{w5[3]}')
    # 锚点可靠度(上一轮多数票 v → 锚点对率)
    print('  锚点对率按 v:', ', '.join(f'v={v} {100 * AOK[fu & (V == v)].mean():.0f}%(n={(fu & (V == v)).sum()})' for v in range(2, 9) if (fu & (V == v)).any()))


if __name__ == '__main__':
    for sp in sys.argv[1:] or ['train', 'dev']: main(sp)
