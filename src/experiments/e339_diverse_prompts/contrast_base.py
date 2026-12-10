#!/usr/bin/env python3
"""e339:首轮 无经验(e147_e055fp)/ 规则库(P0)/ 对比库(contrast),只 SParC train 有现成无经验版本。"""
import sys
sys.argv = ['x', 'sparc', 'train']
src = open('src/experiments/e339_diverse_prompts/div_eval.py').read().split('for nm in names:')[0].replace("ds, sp = sys.argv[1], sys.argv[2]; names = sys.argv[3:]\nsys.argv = ['x', ds, sp]\n", "ds, sp = 'sparc', 'train'; names = ['contrast']\n")
exec(src, globals())
nl = [t['cands'][0] for t in labeled(ds, ['e147_e055fp'] * 8, 'e339_e147_e055fp')]
c = X['contrast']; I = [i for i in range(n) if FT[i]]
P = [BASE[i]['cands'][0]['ok'] for i in I]; C = [c[i]['ok'] for i in I]; N = [nl[i]['ok'] for i in I]
f = lambda a, b: f'只前者对 {sum(x and not y for x, y in zip(a, b))} 只后者对 {sum(y and not x for x, y in zip(a, b))}'
print(f'  首轮 {len(I)}:无经验 {100 * sum(N) / len(N):.1f} 规则库 {100 * sum(P) / len(P):.1f} 对比库 {100 * sum(C) / len(C):.1f};规则库 vs 无经验 {f(P, N)};对比库 vs 无经验 {f(C, N)}', flush=True)
