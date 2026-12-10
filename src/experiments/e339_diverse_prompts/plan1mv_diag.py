#!/usr/bin/env python3
"""e339:plan1mv / zh_th 的第 8 链收益从哪来。对照 e339 的 7 链基线(静态选择,与 div_eval 同口径)。
看四件事:① 与 P1(plan1)同结果率,换视图改了多少;② 翻对的轮:候选和哪些链站一起(是加票给已有少数派,还是引入新结果);
③ 翻错的轮同样分解;④ 按首轮/追问。"""
import os, sys, json
from collections import Counter
ds, sp = sys.argv[1], sys.argv[2]; names = sys.argv[3:]
sys.argv = ['x', ds, sp]
src = open('src/experiments/e339_diverse_prompts/div_eval.py').read().split('for nm in names:')[0].replace("ds, sp = sys.argv[1], sys.argv[2]; names = sys.argv[3:]\nsys.argv = ['x', ds, sp]\n", '')
exec(src, globals())
for nm in names:
    c = X[nm]; S1 = [sig(x, t['db']) for x, t in zip(c, BASE)]
    W1, q1, i1, D1 = score(build(c))
    idx = list(range(n))
    same_p1 = sum(S1[i] == SG[i][1] and S1[i] is not None for i in idx) / n
    both = sum(c[i]['ok'] and BASE[i]['cands'][1]['ok'] for i in idx); only_c = sum(c[i]['ok'] and not BASE[i]['cands'][1]['ok'] for i in idx); only_p = sum(BASE[i]['cands'][1]['ok'] and not c[i]['ok'] for i in idx)
    print(f'## {nm}:与 P1 同结果 {100 * same_p1:.1f};都对 {both} 只候选对 {only_c} 只 P1 对 {only_p}')
    for lab, f in [('翻对', lambda a, b: b['ok'] and not a['ok']), ('翻错', lambda a, b: a['ok'] and not b['ok'])]:
        I = [i for i in idx if f(W0[i], W1[i])]
        sup = Counter(); ft = sum(FT[i] for i in I); pr = Counter(); gaps = Counter()
        for i in I:
            v = Counter(s for s in SG[i] if s is not None)
            k = v[S1[i]]; sup[k] += 1
            for j in range(7):
                if SG[i][j] == S1[i] and S1[i] is not None: pr[j] += 1
            gaps[v[w_sig[i]] - k] += 1
        print(f'  {lab} {len(I)} 轮(首轮 {ft}):候选结果在 7 链中已有票数 {sorted(sup.items())};和第几链同结果 {sorted(pr.items())};原胜者票−候选结果票 {sorted(gaps.items())}')
