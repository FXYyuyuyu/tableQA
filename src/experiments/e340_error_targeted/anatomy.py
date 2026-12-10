#!/usr/bin/env python3
"""e340 第 1 步(零 GPU):部署 7 链的错误结构。用法:anatomy.py <sparc|cosql> <train|dev>
A 每轮对的链数 c × 胜者对错;B Brown–Kuncheva 分解 E = ē − 好差异 + 坏差异;C 各槽:单链、与其他链错同答、留一池变化、关键轮救 / 害;
D 可翻盘轮(胜者错、池有正解)的票差与正解来源;E 胜者错的差异成分与基率;F 现有候选的"关键轮"净值。"""
import os, sys, json, pickle
from collections import Counter, defaultdict
ds, sp = sys.argv[1], sys.argv[2]
sys.argv = ['x', ds, sp]
src = open('src/experiments/e339_diverse_prompts/div_eval.py').read().split('for nm in names:')[0].replace("ds, sp = sys.argv[1], sys.argv[2]; names = sys.argv[3:]\nsys.argv = ['x', ds, sp]\n", "names = []\n")
exec(src, globals())
sys.path.insert(0, 'src/experiments/e335_flow_paradigms')
from delta_parts import parts
OK = [[c['ok'] for c in t['cands']] for t in BASE]; K = len(OK[0])
C = [sum(o) for o in OK]; WOK = [w['ok'] for w in W0]
tab = defaultdict(Counter)
for i in range(n):
    tab['首轮' if FT[i] else '追问'][(C[i], WOK[i])] += 1; tab['全部'][(C[i], WOK[i])] += 1
print('A 每轮对的链数 c:对/错(胜者)')
for lab in ('全部', '首轮', '追问'):
    print(f'  {lab}: ' + ' '.join(f'c={c}:{tab[lab][(c, True)]}/{tab[lab][(c, False)]}' for c in range(K + 1)), flush=True)
wrong = [i for i in range(n) if not WOK[i]]; z = [i for i in wrong if C[i] == 0]; h = [i for i in wrong if C[i] > 0]
print(f'  胜者错 {len(wrong)} 轮 = 池无正解 {len(z)}({100 * len(z) / n:.1f}%)+ 池有正解 {len(h)}({100 * len(h) / n:.1f}%);池有正解中 c≥4 {sum(C[i] >= 4 for i in h)}')
# B:E = ē − 好差异 + 坏差异;d(x)= 与集成不同对错的链比例
eb = sum(K - C[i] for i in range(n)) / (K * n)
good = sum((K - C[i]) / K for i in range(n) if WOK[i]) / n; bad = sum(C[i] / K for i in range(n) if not WOK[i]) / n
print(f'B 分解:集成错 {100 * len(wrong) / n:.2f} = 平均单链错 {100 * eb:.2f} − 好差异(集成对时白错的票){100 * good:.2f} + 坏差异(集成错时白对的票){100 * bad:.2f}')
# C:各槽
same_wrong = [[0] * K for _ in range(K)]
for a in range(K):
    for b in range(K):
        if a == b: continue
        al = sum(not (OK[i][a] and OK[i][b]) for i in range(n))
        same_wrong[a][b] = sum(not OK[i][a] and not OK[i][b] and SG[i][a] == SG[i][b] and SG[i][a] is not None for i in range(n)) / max(1, al)
print('C 两两错同答矩阵(%):')
for a in range(K): print('   P%d ' % a + ' '.join(f'{100 * same_wrong[a][b]:4.0f}' for b in range(K)))
def rm(k):
    T = [dict(t, cands=[c for j, c in enumerate(t['cands']) if j != k]) for t in BASE]
    return delta(S.set_ctx(T))
for k in range(K):
    print(f'  P{k} 单链 {100 * sum(o[k] for o in OK) / n:.1f} 与其余错同答均值 {100 * sum(same_wrong[k]) / (K - 1):.1f} 留一 {rm(k)}', flush=True)
# D:可翻盘轮
gap = Counter(); src_ = Counter(); only = Counter()
for i in h:
    v = Counter(s for s in SG[i] if s is not None); right = {SG[i][k] for k in range(K) if OK[i][k] and SG[i][k] is not None}
    g = v[w_sig[i]] - max((v[s] for s in right), default=0); gap['≤0' if g <= 0 else ('1' if g == 1 else ('2' if g == 2 else '≥3'))] += 1
    for k in range(K):
        if OK[i][k]: src_[k] += 1
    if C[i] == 1: only[[k for k in range(K) if OK[i][k]][0]] += 1
print(f'D 池有正解 {len(h)} 轮,胜者票−正解票:{dict(gap)};各槽在其中答对:{sorted(src_.items())};只一链对时是哪条:{sorted(only.items())}')
# E:胜者错 vs gold 的差异成分
def diff(a, b):
    p, q = parts(a), parts(b)
    if not p or not q: return ('解析失败',)
    return tuple(k for k in ('FROM', 'OUTPUT', 'WHERE', 'GROUP', 'ORDER') if p[k] != q[k]) or ('同成分',)
for lab, I in (('池有正解', h), ('池无正解', z)):
    d = Counter()
    for i in I:
        x = diff(W0[i]['sql'], BASE[i]['gold']); d['+'.join(x) if len(x) <= 1 else ('两成分' if len(x) == 2 else '≥3 成分')] += 1
    print(f'E {lab} {len(I)} 胜者 vs gold 差异:' + ' '.join(f'{k}:{v}({100 * v / len(I):.0f}%)' for k, v in d.most_common()))
    cv = Counter(sum(s == w_sig[i] and s is not None for s in SG[i]) for i in I)
    print(f'    胜者票数分布 {sorted(cv.items())}')
pickle.dump(dict(ds=ds, sp=sp, n=n, FT=FT, OK=OK, SG=SG, w_sig=w_sig, WOK=WOK, turns=[dict(did=t.get('did'), tid=t.get('tid'), db=t['db'], gold=t['gold'], q=t.get('q'), sqls=[c['sql'] for c in t['cands']], win=W0[i]['sql']) for i, t in enumerate(BASE)]), open(f'src/experiments/e340_error_targeted/anat_{ds}_{sp}.pkl', 'wb'))
