#!/usr/bin/env python3
"""e339 对照:用现有第 k 链的复制替换 P2 / P3 / P4 / P6(不引入新结果)。候选换槽的收益要高过它,才能归功于候选本身。用法:rep_placebo.py <sparc|cosql> <train|dev>"""
import sys
ds, sp = sys.argv[1], sys.argv[2]
sys.argv = ['x', ds, sp]
src = open('src/experiments/e339_diverse_prompts/div_eval.py').read().split('for nm in names:')[0].replace("ds, sp = sys.argv[1], sys.argv[2]; names = sys.argv[3:]\nsys.argv = ['x', ds, sp]\n", "names = []\n")
exec(src, globals())
for s in (2, 3, 4, 6):
    print(f'  换 P{s}:' + ' | '.join(f'复制P{k} {delta(build([t["cands"][k] for t in BASE], s))}' for k in range(7) if k != s), flush=True)
