#!/usr/bin/env python3
"""e339 候选评估(部署 7 链,不同步 ⇒ 静态精确复刻选择)。用法:div_eval.py <sparc|cosql> <train|dev> <候选...>
候选名:decomp_th 等 = e339 运行;e335:subgoal_th = e335 旧候选作参照。环境变量 COMBOS='a,b;a,b,c' 追加多条同时入池。
指标:
  单链 全部 / 首轮 / 追问
  同结果 = 与 7 链逐条执行结果相同率的均值(参照行给 7 链内部两两均值)
  错同答 = 与某链同错且结果相同 / 至少一方错,对 7 链取均值(越低错误越不同)
  胜者错时同错 = 7 链胜者错的轮里,候选与胜者结果相同的比例
  新增覆盖 = 7 链全错而候选对;可救 = 胜者错而候选对;差一票 = 可救中 (胜者票 − 与候选同结果的 7 链票) ≤ 1(加一票才可能翻)
  入池 = 第 8 链、替换 P0–P6 的 QM/IM 变化(轮翻对/翻错,整段赢/输)"""
import os, sys, json
from collections import Counter
ds, sp = sys.argv[1], sys.argv[2]; names = sys.argv[3:]
sys.argv = ['x', ds, sp]
src = open('src/experiments/e335_flow_paradigms/multi_dm.py').read().split('FT = [')[0].replace("NEW = {'lf': 'linkfirst', 'sg': 'subgoal'}", "NEW = {}")
exec(src)
PRE = os.environ.get('CAND_PREFIX') or {('sparc', 'train'): 'e339s_', ('cosql', 'train'): 'e339t_', ('sparc', 'dev'): 'e339sd_', ('cosql', 'dev'): 'e339cd_'}[(ds, sp)]
OLD = {('sparc', 'train'): 'e335s_', ('cosql', 'train'): 'e335t_', ('sparc', 'dev'): 'e335sd_', ('cosql', 'dev'): 'e335cd_'}[(ds, sp)]


def load(nm):
    run = OLD + nm[5:] if nm.startswith('e335:') else PRE + nm
    if sp == 'train': return [t['cands'][0] for t in labeled(ds, [run] * 8, 'e334_' + run)]
    return chain(run)


X = {n: load(n) for n in names}
FT = [int(t['tid']) == 0 for t in A]
BASE = [dict(t, cands=[dict(c, slot=k) for k, c in enumerate(t['cands'][:7])]) for t in A]
BASE = S.set_ctx(BASE)
sel = lambda T: [S.select(t, prune=False, use_route=False) for t in T]
okv = lambda v: all((o[1] if isinstance(o, tuple) else o) for o in v)


def score(T):
    W = sel(T); q, im, D = metr(T, [w['ok'] for w in W]); return W, q, im, D


W0, q0, i0, D0 = score(BASE)
sig = lambda c, db: (S.exq(c['sql'], db) or {}).get('sig')
SG = [[sig(c, t['db']) for c in t['cands']] for t in BASE]
n = len(BASE)
pm = []; pw = []
for a in range(7):
    for b in range(a + 1, 7):
        pm.append(sum(s[a] == s[b] and s[a] is not None for s in SG) / n)
        al = sum(not (t['cands'][a]['ok'] and t['cands'][b]['ok']) for t in BASE)
        pw.append(sum(not t['cands'][a]['ok'] and not t['cands'][b]['ok'] and s[a] == s[b] and s[a] is not None for t, s in zip(BASE, SG)) / max(1, al))
print(f'######## {ds} {sp}:7 链 QM/IM {q0:.2f}/{i0:.2f};7 链内部两两 同结果 {100 * sum(pm) / len(pm):.1f} 错同答 {100 * sum(pw) / len(pw):.1f};单链 ' +
      ' '.join(f'{100 * sum(t["cands"][k]["ok"] for t in BASE) / n:.1f}' for k in range(7)), flush=True)
w_sig = [next((s for s, c in zip(SG[i], BASE[i]['cands']) if c['sql'] == W0[i]['sql']), None) for i in range(n)]


def build(c, rep=None):
    T = []
    for i, t in enumerate(BASE):
        cs = list(t['cands'])
        if rep is None: cs = cs + [dict(c[i], slot=7)]
        else: cs[rep] = dict(c[i], slot=rep)
        T.append(dict(t, cands=cs))
    return S.set_ctx(T)


def delta(T):
    W, q, im, D = score(T)
    w = sum(y['ok'] and not x['ok'] for x, y in zip(W0, W)); l = sum(x['ok'] and not y['ok'] for x, y in zip(W0, W))
    dw = sum(okv(D[d]) and not okv(D0[d]) for d in D0); dl = sum(okv(D0[d]) and not okv(D[d]) for d in D0)
    return f'{q - q0:+.2f}/{im - i0:+.2f}({w}/{l},{dw}/{dl})'


for nm in names:
    c = X[nm]; S1 = [sig(x, t['db']) for x, t in zip(c, BASE)]
    F = [i for i in range(n) if FT[i]]; U = [i for i in range(n) if not FT[i]]
    same = sum(S1[i] == s and s is not None for i in range(n) for s in SG[i]) / (7 * n)
    ww = []
    for k in range(7):
        al = sum(not (c[i]['ok'] and BASE[i]['cands'][k]['ok']) for i in range(n))
        ww.append(sum(not c[i]['ok'] and not BASE[i]['cands'][k]['ok'] and S1[i] == SG[i][k] and S1[i] is not None for i in range(n)) / max(1, al))
    wl = [i for i in range(n) if not W0[i]['ok']]
    wsame = sum(S1[i] == w_sig[i] and S1[i] is not None for i in wl) / max(1, len(wl))
    new = sum(c[i]['ok'] and not any(x['ok'] for x in BASE[i]['cands']) for i in range(n))
    rs = [i for i in wl if c[i]['ok']]
    gap = Counter()
    for i in rs:
        v = Counter(s for s in SG[i] if s is not None); g = v[w_sig[i]] - v[S1[i]]
        gap['≤1' if g <= 1 else ('2' if g == 2 else '≥3')] += 1
    print(f'  {nm:14s} 单链 {100 * sum(x["ok"] for x in c) / n:5.1f} 首 {100 * sum(c[i]["ok"] for i in F) / len(F):5.1f} 追 {100 * sum(c[i]["ok"] for i in U) / len(U):5.1f}'
          f' | 同结果 {100 * same:5.1f} 错同答 {100 * sum(ww) / 7:5.1f} 胜者错时同错 {100 * wsame:5.1f} | 新增覆盖 {new:3d} 可救 {len(rs):3d} 票差{dict(gap)}', flush=True)
    print(f'      入池 第8 {delta(build(c))} | ' + ' | '.join(f'→P{k} {delta(build(c, k))}' for k in range(7)), flush=True)
for spec in filter(None, os.environ.get('COMBOS', '').split(';')):
    ns = spec.split(',')
    T = [dict(t, cands=list(t['cands']) + [dict(X[m][i], slot=7 + j) for j, m in enumerate(ns)]) for i, t in enumerate(BASE)]
    print(f'  组合 {spec}: {delta(S.set_ctx(T))}', flush=True)
