#!/usr/bin/env python3
"""e183 J5(零 GPU):选择端的多轮信号(用户第 3 点)。现役 8 链,简化数票按对话逐轮选择(选中答案回流给后续轮的信号)。
信号(都不看 gold):
  R_frac   本对话此前各轮中,链 c 的答案 = 当轮选中答案的比例(链的对话内历史可靠度)
  R_streak 链 c 截至上一轮连续与选中答案一致的轮数
  H_prev   链 c 的上一轮答案 = 上一轮选中答案(站在被选中的历史上)
  C_sql    候选 SQL 与上一轮选中 SQL 的表集合 Jaccard + WHERE 条件键重合(跨轮连续性)
A 区分力:有分歧的追问轮,"正解簇 vs 胜出错簇"的配对上,簇级信号(成员信号之和 / 均值)在票数相同或接近时谁高。
B 模拟(train 设计,dev 只看):
  W1 全程加权数票 w_c = 1 + λ·R(λ 网格);W2 只在不确定轮(票差 ≤ g)加权;
  T1 平票 / 票差 ≤ g 时按 H_prev 计数挑簇;T2 同上按 C_sql 挑簇。
报 QM、相对数票 赢/输、IM。"""
import os, re, sys
import numpy as np
from collections import Counter, defaultdict
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e163_first_error']
import anatomy as A
from blocs import load
from first_error import parts

NM = A.NM


def clusters(k, SIG):
    g = defaultdict(list)
    for n in NM:
        if SIG[(n, k)] is not None: g[SIG[(n, k)]].append(n)
    return g


def rep(g, s, k, FORM):
    return max(g[s], key=lambda n: (FORM[(n, k)], -NM.index(n)))


def run_dialogs(keys, OK, SIG, FORM, SQL, scorer):
    """scorer(k, g, ctx) -> 选中签名;ctx 记录本对话已选答案。返回 {k: 对?}, {k: 选中签名}, {k: 选中代表链}"""
    by = defaultdict(list)
    for k in keys: by[k[0]].append(k)
    ok, sel, rp = {}, {}, {}
    for d, ks in by.items():
        ks = sorted(ks, key=lambda k: k[1]); ctx = dict(sel=[], rep=[], keys=[])
        for k in ks:
            g = clusters(k, SIG)
            if not g:
                ok[k] = OK[(NM[0], k)]; sel[k] = None; rp[k] = NM[0]
            else:
                s = scorer(k, g, ctx); r = rep(g, s, k, FORM)
                ok[k] = OK[(r, k)]; sel[k] = s; rp[k] = r
            ctx['sel'].append(sel[k]); ctx['rep'].append(rp[k]); ctx['keys'].append(k)
    return ok, sel, rp


def base_score(k, g, ctx):
    return max(g, key=lambda s: (len(g[s]), -min(NM.index(n) for n in g[s])))


def chain_rel(n, ctx, SIG, kind):
    prev = list(zip(ctx['keys'], ctx['sel']))
    if not prev: return 0.0
    agree = [SIG[(n, kk)] is not None and SIG[(n, kk)] == s for kk, s in prev]
    if kind == 'frac': return sum(agree) / len(agree)
    st = 0
    for a in reversed(agree):
        if not a: break
        st += 1
    return min(st, 3) / 3.0


def sql_cont(a, b):
    pa, pb = parts(a or ''), parts(b or '')
    if pa is None or pb is None: return 0.0
    jt = len(pa['tabs'] & pb['tabs']) / max(len(pa['tabs'] | pb['tabs']), 1)
    jc = len(pa['conds'] & pb['conds']) / max(len(pa['conds'] | pb['conds']), 1) if (pa['conds'] or pb['conds']) else 0.0
    return jt + jc


def make_scorers(SIG, SQL, FORM):
    def gap_of(g):
        c = sorted((len(v) for v in g.values()), reverse=True)
        return c[0] - (c[1] if len(c) > 1 else 0)

    def W(lam, kind, gmax):
        def f(k, g, ctx):
            if not ctx['keys'] or len(g) < 2 or gap_of(g) > gmax: return base_score(k, g, ctx)
            w = {n: 1 + lam * chain_rel(n, ctx, SIG, kind) for n in NM}
            return max(g, key=lambda s: (sum(w[n] for n in g[s]), len(g[s]), -min(NM.index(n) for n in g[s])))
        return f

    def T_hprev(gmax):
        def f(k, g, ctx):
            if not ctx['keys'] or len(g) < 2 or gap_of(g) > gmax: return base_score(k, g, ctx)
            ps = ctx['sel'][-1]; pk = ctx['keys'][-1]
            top = max(len(v) for v in g.values())
            cand = [s for s in g if len(g[s]) >= top - gmax]
            h = lambda s: sum(SIG[(n, pk)] is not None and SIG[(n, pk)] == ps for n in g[s])
            return max(cand, key=lambda s: (h(s), len(g[s]), -min(NM.index(n) for n in g[s])))
        return f

    def T_csql(gmax):
        def f(k, g, ctx):
            if not ctx['keys'] or len(g) < 2 or gap_of(g) > gmax: return base_score(k, g, ctx)
            pk = ctx['keys'][-1]; pr = ctx['rep'][-1]; psql = SQL[(pr, pk)]
            top = max(len(v) for v in g.values())
            cand = [s for s in g if len(g[s]) >= top - gmax]
            c = lambda s: sql_cont(SQL[(rep(g, s, k, FORM), k)], psql)
            return max(cand, key=lambda s: (round(c(s), 3), len(g[s]), -min(NM.index(n) for n in g[s])))
        return f
    return W, T_hprev, T_csql


def im(keys, ok):
    D = defaultdict(list)
    for k in keys: D[k[0]].append(k)
    return 100 * sum(all(ok[k] for k in ks) for ks in D.values()) / len(D)


def discrim(keys, OK, SIG, SQL, FORM, sel0, rp0):
    """A:有分歧追问轮,正解簇 vs 选中错簇,各信号谁高(只看两簇票数差 ≤1 的对)。"""
    by = defaultdict(list)
    for k in keys: by[k[0]].append(k)
    c = Counter()
    for d, ks in by.items():
        ks = sorted(ks, key=lambda k: k[1]); ctx = dict(sel=[], rep=[], keys=[])
        for k in ks:
            g = clusters(k, SIG)
            if ctx['keys'] and len(g) >= 2:
                win = sel0[k]
                right = [s for s in g if any(OK[(n, k)] for n in g[s])]
                if win is not None and right and not any(OK[(n, k)] for n in g[win]):
                    for s in right:
                        if abs(len(g[s]) - len(g[win])) > 1: continue
                        pk = ctx['keys'][-1]; ps = ctx['sel'][-1]; psql = SQL[(ctx['rep'][-1], pk)]
                        sig = {
                            'R_frac 均值': lambda x: np.mean([chain_rel(n, ctx, SIG, 'frac') for n in g[x]]),
                            'R_streak 均值': lambda x: np.mean([chain_rel(n, ctx, SIG, 'streak') for n in g[x]]),
                            'H_prev 计数': lambda x: sum(SIG[(n, pk)] is not None and SIG[(n, pk)] == ps for n in g[x]),
                            'H_prev 比例': lambda x: np.mean([SIG[(n, pk)] is not None and SIG[(n, pk)] == ps for n in g[x]]),
                            'C_sql': lambda x: sql_cont(SQL[(rep(g, x, k, FORM), k)], psql),
                        }
                        for nm, f in sig.items():
                            a, b = f(s), f(win)
                            c[(nm, '正解簇高' if a > b + 1e-9 else ('错簇高' if b > a + 1e-9 else '相同'))] += 1
                        c['对数'] += 1
            ctx['sel'].append(sel0[k]); ctx['rep'].append(rp0[k]); ctx['keys'].append(k)
    print(f'  A 区分力:追问轮"正解簇 vs 胜出错簇"(票数差 ≤1)共 {c["对数"]} 对')
    for nm in ('R_frac 均值', 'R_streak 均值', 'H_prev 计数', 'H_prev 比例', 'C_sql'):
        print(f'     {nm:<12} 正解簇高 {c[(nm,"正解簇高")]:>3} / 错簇高 {c[(nm,"错簇高")]:>3} / 相同 {c[(nm,"相同")]:>3}')


def main():
    for split in ('train', 'dev'):
        keys, OK, SIG, FORM = load(split)
        _, META, SQL, _ = A.load(split)
        W, T_hprev, T_csql = make_scorers(SIG, SQL, FORM)
        ok0, sel0, rp0 = run_dialogs(keys, OK, SIG, FORM, SQL, base_score)
        print(f'\n######## {split}:简化数票 QM {100*np.mean(list(ok0.values())):.2f} / IM {im(keys, ok0):.2f}')
        discrim(keys, OK, SIG, SQL, FORM, sel0, rp0)
        print('  B 模拟(相对简化数票 赢/输)')
        rows = []
        for kind in ('frac', 'streak'):
            for lam in (0.25, 0.5, 1.0):
                for gmax in (0, 1, 8):
                    rows.append((f'W {kind} λ={lam} 票差≤{gmax}', W(lam, kind, gmax)))
        for gmax in (0, 1):
            rows.append((f'T H_prev 票差≤{gmax}', T_hprev(gmax)))
            rows.append((f'T C_sql 票差≤{gmax}', T_csql(gmax)))
        for name, f in rows:
            ok, _, _ = run_dialogs(keys, OK, SIG, FORM, SQL, f)
            w = sum(ok[k] and not ok0[k] for k in keys); l = sum(ok0[k] and not ok[k] for k in keys)
            print(f'     {name:<26} QM {100*np.mean(list(ok.values())):.2f}({w:>2}/{l:>2})  IM {im(keys, ok):.2f}')


if __name__ == '__main__':
    main()
