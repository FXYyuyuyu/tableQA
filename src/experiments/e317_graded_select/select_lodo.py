#!/usr/bin/env python3
"""e317 选择端方法族 + train 按库留一校准(dev 只在配置冻结后跑一次:--dev 读 frozen.json,不再选参)。
方法(都只改"选哪个簇",空结果回退与簇内代表沿用复刻栈;两簇对决时对称相似度翻不动多数,故只在 ≥3 簇轮可能改选):
  G-cont / G-jac / G-ast:分级共识 score(X) = n_X + λ·Σ_Y n_Y·sim(X,Y),门 v0 = 胜簇票数 ≤ v0 才启用
       cont = 同一批行、投影不同(执行结果投影包含);jac = 行级 Jaccard;ast = 两簇成员子句键相同的比例(簇间平均)
  B-exec / B-ast:先行后列 —— 第一级按行组(执行投影包含连通分量 / AST 去 SELECT 列表的主体)投票,第二级在胜组内按簇票数;scope = 全部 / 只首轮
  C-maj:子句多数作选择器 —— 选与各子句多数取值一致项最多的簇(平票按票数、槽号)
  C-tie:子句多数只作平票裁决(票数相同才比子句一致项数;simple = 再按写法更简单)
用法:select_lodo.py            # train 网格 + 按库留一
      select_lodo.py --dev [池名 ...]  # 冻结配置在 dev(及其他池)上各跑一次"""
import itertools, json, os, sys
from collections import Counter, defaultdict
import numpy as np
sys.path.insert(0, '/data/fxy/workspace/text2sql-multiturn-GPT/src/experiments/e317_graded_select')
import lib as L
import syn as Y
FROZEN = os.path.join(L.E, 'frozen.json')


# ---------- 簇级相似度 ----------
def _reps(t, g):
    return {s: L.res(t['cands'][g[s][0]]['sql'], t['db']) for s in g}


def _keys(t, g):
    P = {j: k for j, a, k in Y.parsed(t)}
    return {s: [P[j] for j in g[s] if j in P] for s in g}


def sim_fn(kind, t, g):
    if kind == 'cont':
        R = _reps(t, g); return lambda x, y: float(L.same_rows(R[x], R[y]))
    if kind == 'jac':
        R = _reps(t, g); return lambda x, y: L.jac(R[x], R[y])
    if kind == 'ast':
        K = _keys(t, g)
        def f(x, y):
            v = [np.mean([a[c] == b[c] for c in ('from',) + Y.CLAUSES if c in a and c in b]) for a in K[x] for b in K[y] if 'sel' in a and 'sel' in b]
            return float(np.mean(v)) if v else 0.0
        return f
    raise ValueError(kind)


def key_graded(kind, lam, v0):
    def key(t, g, cands, s):
        mx = max(len(m) for m in g.values())
        base = (len(g[s]), -min(cands[j]['slot'] for j in g[s]))
        if len(g) < 3 or mx > v0: return (float(len(g[s])),) + base
        memo = t.setdefault('_sim', {}).setdefault(kind, {})
        if not memo:
            f = sim_fn(kind, t, g)
            for x in g:
                for y in g:
                    if x != y: memo[(x, y)] = f(x, y)
        sc = len(g[s]) + lam * sum(len(g[y]) * memo.get((s, y), 0.0) for y in g if y != s)
        return (round(sc, 9),) + base
    return key


def _body(a):
    if a is None: return None
    k = Y.keys(a)
    return (k['from'],) + tuple(k.get(c) for c in ('where', 'group', 'having', 'order', 'limit'))


def key_two(kind, first_only):
    def key(t, g, cands, s):
        base = (len(g[s]), -min(cands[j]['slot'] for j in g[s]))
        if first_only and t['tid'] > 0: return (0,) + base
        memo = t.setdefault('_grp', {}).setdefault(kind, None)
        if memo is None:
            if kind == 'exec':
                R = _reps(t, g); sig = list(g); par = {x: x for x in sig}
                def f(x):
                    while par[x] != x: x = par[x]
                    return x
                for x, y in itertools.combinations(sig, 2):
                    if L.same_rows(R[x], R[y]): par[f(x)] = f(y)
                gv = Counter()
                for x in sig: gv[f(x)] += len(g[x])
                memo = {x: gv[f(x)] for x in sig}
            else:
                B = {j: _body(Y.normalize(cands[j]['sql'], t['db'])) for x in g for j in g[x]}
                bv = Counter(b for b in B.values() if b is not None)
                memo = {x: max([bv[B[j]] for j in g[x] if B[j] is not None] or [0]) for x in g}
            t['_grp'][kind] = memo
        return (memo[s],) + base
    return key


def key_cmaj():
    def key(t, g, cands, s):
        base = (len(g[s]), -min(cands[j]['slot'] for j in g[s]))
        memo = t.setdefault('_cmaj', None)
        if memo is None:
            P = Y.parsed(t); fg = Counter(k['from'] for _, _, k in P)
            memo = {}
            if fg:
                fk = fg.most_common(1)[0][0]; M = [k for _, _, k in P if k['from'] == fk]
                maj = {c: Counter(k[c] for k in M).most_common(1)[0][0] for c in Y.CLAUSES} if fk[0] != 'SETOP' else {}
                KK = {j: k for j, _, k in P}
                for x in g:
                    memo[x] = max([sum([KK[j]['from'] == fk] + [KK[j].get(c) == maj[c] for c in maj]) for j in g[x] if j in KK] or [0])
            t['_cmaj'] = memo
        return (memo.get(s, 0),) + base
    return key


def key_ctie(simple):
    """用户第 4 条的破平:票数相同时依次按子句多数一致项数、(可选)写法更简单(规范化 SQL 更短)、槽号。"""
    cm = key_cmaj()
    def key(t, g, cands, s):
        c = cm(t, g, cands, s)[0]
        ln = -min(len(cands[j]['sql']) for j in g[s]) if simple else 0
        return (len(g[s]), c, ln, -min(cands[j]['slot'] for j in g[s]))
    return key


def grid():
    G = [('base', {})]
    for kind in ('cont', 'jac', 'ast'):
        for lam in (0.1, 0.25, 0.5, 1.0):
            for v0 in (2, 3, 4, 8):
                G.append(('G-' + kind, dict(lam=lam, v0=v0)))
    for kind in ('exec', 'ast'):
        for fo in (False, True): G.append(('B-' + kind, dict(first_only=fo)))
    G.append(('C-maj', {}))
    G.append(('C-tie', dict(simple=False))); G.append(('C-tie', dict(simple=True)))   # 10-26 补:train 上 C-maj 改动拆开后平票轮 6/1(用户第 4 条的破平步骤)
    return G


def run(T, meth, p):
    if meth == 'base': ck = None
    elif meth.startswith('G-'): ck = key_graded(meth[2:], p['lam'], p['v0'])
    elif meth.startswith('B-'): ck = key_two(meth[2:], p['first_only'])
    elif meth == 'C-maj': ck = key_cmaj()
    elif meth == 'C-tie': ck = key_ctie(p['simple'])
    return np.array([bool(L.S.select(t, prune=False, use_route=False, cluster_key=ck)['ok']) for t in T])


def cfg_name(m, p): return m + ('(' + ','.join(f'{k}={v}' for k, v in p.items()) + ')' if p else '')


def lodo(T, R, fam):
    """按库留一:在其余库上选该方法族内 QM 最高的参数(平票取更接近基线 = 改动更少者),用于留出库。"""
    dbs = np.array([t['db'] for t in T]); out = np.zeros(len(T), bool); chosen = Counter()
    base = R['base']
    for d in sorted(set(dbs)):
        m = dbs != d
        best = max(fam, key=lambda c: (R[c][m].sum(), -(R[c][m] != base[m]).sum()))
        out[~m] = R[best][~m]; chosen[best] += 1
    return out, chosen


def main():
    T = L.load('train'); G = grid(); R = {}
    for m, p in G:
        R[cfg_name(m, p)] = run(T, m, p)
    b = R['base']; mb = L.metr(T, b)
    print(f'train 复刻栈 {L.fmt(mb)}')
    print('--- 全 train(样本内,只作形状参考)')
    for c, q in R.items():
        if c == 'base': continue
        w = L.wl(T, b, q)
        if w[0] + w[1]: print(f'  {c:<34} {L.fmt(L.metr(T, q))}  轮 {w[0]}/{w[1]} 整段 {w[2]}/{w[3]}')
    print('--- 按库留一(每个方法族在其余 120 库上选参)')
    fams = defaultdict(list)
    for m, p in G:
        if m != 'base': fams[m].append(cfg_name(m, p))
    fams['G-任意'] = [c for f in ('G-cont', 'G-jac', 'G-ast') for c in fams[f]]
    final = {}
    for f, cs in fams.items():
        q, ch = lodo(T, R, ['base'] + cs)
        w = L.wl(T, b, q); mq = L.metr(T, q)
        print(f'  {f:<8} LODO {L.fmt(mq)}  ΔQM {mq["QM"] - mb["QM"]:+.2f} ΔIM {mq["IM"] - mb["IM"]:+.2f}  轮 {w[0]}/{w[1]} 整段 {w[2]}/{w[3]}  选中 {ch.most_common(3)}')
        best = max(['base'] + cs, key=lambda c: (R[c].sum(), -(R[c] != b).sum()))
        final[f] = best
    json.dump(dict(final=final, grid=[[m, p] for m, p in G]), open(FROZEN, 'w'), ensure_ascii=False, indent=1)
    print('全 train 选定(冻结 → frozen.json):', final)


def dev(pools):
    F = json.load(open(FROZEN)); G = {cfg_name(m, p): (m, p) for m, p in F['grid']}
    for nm in pools:
        T = L.load(nm); b = run(T, 'base', {}); mb = L.metr(T, b)
        print(f'== {nm} 复刻栈 {L.fmt(mb)}')
        for f, c in F['final'].items():
            if c == 'base': print(f'  {f:<8} train 选基线(不改)'); continue
            q = run(T, *G[c]); w = L.wl(T, b, q); mq = L.metr(T, q)
            print(f'  {f:<8} {c:<30} {L.fmt(mq)}  ΔQM {mq["QM"] - mb["QM"]:+.2f} ΔIM {mq["IM"] - mb["IM"]:+.2f}  轮 {w[0]}/{w[1]} 整段 {w[2]}/{w[3]}')


if __name__ == '__main__':
    if '--dev' in sys.argv: dev([a for a in sys.argv[1:] if a != '--dev'] or ['dev'])
    else: main()
