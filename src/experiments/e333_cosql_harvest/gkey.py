#!/usr/bin/env python3
"""e333 步骤 3(零 GPU):簇内代表加"有依据字面值多者优先"(G 键;U 的补集:同一原库结果下，带对话里出现过的条件者优先 —— 修漏继承的空转条件)。
位置两种:G1 = U 之后、INTERSECT 之前;G2 = 写法先验之后(仅破平)。四缓存复刻栈，报 QM/IM 与 轮 / 段 赢输。"""
import sys
sys.path.insert(0, '/data/fxy/workspace/text2sql-multiturn-GPT/src/experiments/e331_divergence_repair')
from diag import S, load, metr
import ground_core as GC

CTX = {}


def make(pos):
    def rep(cands, db):
        ctx = CTX['c']
        def k(c):
            u, g = GC.UG(c['sql'], ctx); f = float(S.SIGN @ S.form(c['sql'])); x = S.IXP * GC.ix(c['sql'])
            return (-u, g, x, f, -c['slot']) if pos == 1 else (-u, x, f, g, -c['slot'])
        return max(cands, key=k)
    return rep


def run(T, rep_mode=None):
    ok = []
    for t in T:
        CTX['c'] = t['ctx']
        if rep_mode is None: ok.append(S.select(t, prune=False, use_route=False)['ok'])
        else:
            # 同 stage2 的前置(去 R4 已关、众数列名过滤)再用自定义键
            ok.append(S.select(t, prune=False, use_route=False, rep_mode=rep_mode)['ok'])
    return ok


if __name__ == '__main__':
    for nm in sys.argv[1:] or ['CoSQL train', 'SParC train', 'CoSQL dev', 'SParC dev']:
        T = load(nm); ok0 = run(T); q0, i0, D0 = metr(T, ok0)
        for pos in (1, 2):
            ok = run(T, make(pos)); q, i, D = metr(T, ok)
            w = sum(a and not b for a, b in zip(ok, ok0)); l = sum(b and not a for a, b in zip(ok, ok0))
            dw = sum(all(o for _, o in D[d]) and not all(o for _, o in D0[d]) for d in D0); dl = sum(all(o for _, o in D0[d]) and not all(o for _, o in D[d]) for d in D0)
            print(f'{nm} G{pos}:{q0:.2f}/{i0:.2f} → {q:.2f}/{i:.2f}(轮 {w}/{l} 段 {dw}/{dl})', flush=True)
