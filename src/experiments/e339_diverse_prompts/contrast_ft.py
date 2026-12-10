#!/usr/bin/env python3
"""e339:contrast 与 P0 的逐轮对比,分首轮/追问。首轮不受历史影响,所以首轮差 = 换规则库→对比库的干净效果。"""
import sys
ds, sp = sys.argv[1], sys.argv[2]
sys.argv = ['x', ds, sp]
src = open('src/experiments/e339_diverse_prompts/div_eval.py').read().split('for nm in names:')[0].replace("ds, sp = sys.argv[1], sys.argv[2]; names = sys.argv[3:]\nsys.argv = ['x', ds, sp]\n", "names = ['contrast']\n")
exec(src, globals())
c = X['contrast']
for lab, I in (('首轮', [i for i in range(n) if FT[i]]), ('追问', [i for i in range(n) if not FT[i]])):
    p = [BASE[i]['cands'][0]['ok'] for i in I]; q = [c[i]['ok'] for i in I]
    only_c = sum(b and not a for a, b in zip(p, q)); only_p = sum(a and not b for a, b in zip(p, q))
    print(f'  {lab} {len(I)} 轮:P0 {100 * sum(p) / len(p):.1f} contrast {100 * sum(q) / len(q):.1f}(只 contrast 对 {only_c},只 P0 对 {only_p})', flush=True)
